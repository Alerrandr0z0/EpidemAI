"""
EXECUTOR GENÉRICO QUERYSPEC COM K-ANONIMATO E AVISOS (v1.0.0)
=============================================================
Executa consultas epidemiológicas parametrizadas baseadas em QuerySpec
sobre snapshot SQLite do SRAG com garantias estritas de k-anonimato,
rastreabilidade de completude amostral e compatibilidade com ResultadoConsulta.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from epidemai.compilador_generico import compilar_query_spec_sql
from epidemai.db_utils import (
    LIMIAR_DENOMINADOR_PEQUENO,
    LIMIAR_DIAS_DESATUALIZADO,
    LIMIAR_K_ANONIMATO,
    Proveniencia,
    anos_incompletos,
    aviso,
    conectar_readonly,
    obter_proveniencia,
)
from epidemai.query_spec import (
    CONTRATO_VERSAO_QUERY_SPEC,
    Medida,
    QuerySpec,
)
from epidemai.intencao import definicao_de_medida, motivo_denominador_zero
from epidemai.registro_campos import RegistroCampos, obter_registro_campos
from epidemai.vocabulario import CATALOGO_VERSAO


def _eh_territorial(spec: QuerySpec) -> bool:
    """Identifica se a consulta envolve recorte ou agregação territorial sensível."""
    nomes_territorio = {"BAIRRO", "BAIRRO_REF", "_BAIRRO"}
    for d in spec.dimensoes:
        if d.campo.strip().upper() in nomes_territorio:
            return True
    for f in spec.filtros:
        if f.campo.strip().upper() in nomes_territorio:
            return True
    for cond in (spec.medida.condicao, spec.medida.numerador, spec.medida.denominador):
        if cond and cond.campo.strip().upper() in nomes_territorio:
            return True
    return False


def _calcular_valor_metrica(
    medida: Medida, numerador: Any, denominador: Any
) -> float | int | None:
    """Calcula o valor numérico final do indicador ou estatística."""
    tipo = medida.tipo
    if tipo in ("contagem", "contagem_condicional"):
        return int(numerador or 0)

    if tipo == "razao":
        if denominador is None:
            return int(numerador or 0)
        den = float(denominador)
        if den == 0:
            return None
        num = float(numerador or 0)
        if medida.unidade == "razao":
            return round(num / den, 4)
        return round(100.0 * num / den, 2)

    if tipo in ("media", "duracao_media"):
        if numerador is None:
            return None
        return round(float(numerador), 2)

    if tipo in ("minimo", "maximo"):
        if numerador is None:
            return None
        return round(float(numerador), 2) if isinstance(numerador, float) else int(numerador)

    return int(numerador or 0) if numerador is not None else None


def _coletar_anos_filtro_epi(f) -> set[int]:
    anos: set[int] = set()
    if f.operador in ("=", "=="):
        try:
            anos.add(int(f.valor))
        except (ValueError, TypeError):
            pass
    elif f.operador == "em":
        valores = f.valor if isinstance(f.valor, (list, tuple, set)) else [f.valor]
        for v in valores:
            try:
                anos.add(int(v))
            except (ValueError, TypeError):
                pass
    elif f.operador == "entre":
        try:
            v_ini = int(f.valor)
            v_fim = int(f.valor_ate) if f.valor_ate is not None else v_ini
            anos.update(range(v_ini, v_fim + 1))
        except (ValueError, TypeError):
            pass
    return anos


def _coletar_anos_filtro_data(f) -> set[int]:
    anos: set[int] = set()
    for v in (f.valor, f.valor_ate):
        if v is None:
            continue
        try:
            if isinstance(v, dt.date):
                anos.add(v.year)
            elif isinstance(v, str) and len(v) >= 4 and v[:4].isdigit():
                anos.add(int(v[:4]))
        except (ValueError, TypeError):
            pass
    return anos


def _coletar_anos_consultados(spec: QuerySpec) -> set[int]:
    anos_consultados: set[int] = set()
    for f in spec.filtros:
        campo_up = f.campo.strip().upper()
        if campo_up in ("ANO_EPI", "_ANO_EPI", "ANOS_EPI", "ANO", "ANO_NOTIFICACAO"):
            anos_consultados |= _coletar_anos_filtro_epi(f)
        elif campo_up in ("DT_SIN_PRI", "DT_NOTIFIC", "DT_EVOLUCA", "DT_INTERNA", "DT_ENTUTI"):
            anos_consultados |= _coletar_anos_filtro_data(f)
    if spec.tempo:
        if spec.tempo.de:
            ano_ini = spec.tempo.de.year
            ano_fim = spec.tempo.ate.year if spec.tempo.ate else ano_ini
            anos_consultados.update(range(ano_ini, ano_fim + 1))
        elif spec.tempo.ate:
            anos_consultados.add(spec.tempo.ate.year)
    return anos_consultados


def _avaliar_avisos_temporais_spec(
    spec: QuerySpec, prov: Proveniencia, hoje: dt.date
) -> list[dict[str, str]]:
    """Gera avisos de desatualização e anos de borda/incompletos (ex: 2020, 2026)."""
    avisos: list[dict[str, str]] = []
    if prov.snapshot_ate:
        try:
            defasagem = (hoje - dt.date.fromisoformat(prov.snapshot_ate)).days
            if defasagem > LIMIAR_DIAS_DESATUALIZADO:
                avisos.append(
                    aviso("dados_desatualizados", f"snapshot até {prov.snapshot_ate} ({defasagem} dias de defasagem)")
                )
        except ValueError:
            pass

    incompletos = anos_incompletos(prov.snapshot_epi_ate) | {2020, 2026}
    anos_consultados = _coletar_anos_consultados(spec)
    fora_snapshot = sorted(a for a in anos_consultados if a < 2020 or a > 2026)
    if fora_snapshot:
        avisos.append(
            aviso("ano_fora_do_snapshot", f"ano(s) {fora_snapshot} fora da cobertura do snapshot epidemiológico [2020..2026]")
        )
    atingidos = sorted((anos_consultados & incompletos) - set(fora_snapshot))
    if atingidos:
        avisos.append(
            aviso(
                "periodo_incompleto",
                f"ano(s) {atingidos} sem os 12 meses no snapshot (última data de sintomas: {prov.snapshot_epi_ate})",
            )
        )
    return avisos


def _ordenar_e_limitar_serie(
    itens: list[dict[str, Any]],
    spec: QuerySpec,
    dim_aliases: list[str],
) -> list[dict[str, Any]]:
    """Aplica ordenação determinística secundária e filtros de limite em séries."""
    if not dim_aliases:
        return itens

    itens.sort(key=lambda item: tuple(str(item.get(d)) for d in dim_aliases))

    if spec.ordenacao is not None:
        campo = spec.ordenacao.campo
        itens.sort(
            key=lambda item: (item.get(campo) is None, item.get(campo)),
            reverse=spec.ordenacao.direcao == "desc",
        )

    if spec.limite is not None:
        return itens[: spec.limite]
    return itens


def _resultado_base_spec(
    spec: QuerySpec,
    prov: Proveniencia,
    *,
    gerado_em: dt.datetime,
) -> dict[str, Any]:
    defn = definicao_de_medida(spec)
    return {
        "selo": "DADO",
        "contrato_versao": CONTRATO_VERSAO_QUERY_SPEC,
        "consulta": spec.model_dump(mode="json"),
        "spec": spec.model_dump(mode="json"),
        "query_spec": spec.model_dump(mode="json"),
        "metrica": {
            "id": defn.id,
            "rotulo": defn.rotulo,
            "unidade": spec.medida.unidade or defn.unidade,
            "tipo": defn.tipo,
            "fonte_definicao": defn.fonte_definicao,
            "rotulo_numerador": defn.rotulo_numerador,
            "rotulo_denominador": defn.rotulo_denominador,
        },
        "valor": None,
        "numerador": None,
        "denominador": None,
        "serie": None,
        "cobertura": None,
        "motivo": None,
        "metadados": {
            "snapshot": Path(prov.caminho).name,
            "snapshot_sha256": prov.sha256,
            "snapshot_ate": prov.snapshot_ate,
            "snapshot_epi_ate": prov.snapshot_epi_ate,
            "snapshot_registros": prov.total_registros,
            "contrato_versao": CONTRATO_VERSAO_QUERY_SPEC,
            "catalogo_versao": CATALOGO_VERSAO,
            "gerado_em": gerado_em.isoformat(),
        },
        "avisos": [],
    }


def _formatar_numerador_metrica(medida: Any, num_val: Any) -> Any:
    """Formata o valor bruto do numerador respeitando métricas contínuas vs contagens."""
    if medida.tipo in ("media", "duracao_media", "minimo", "maximo") and isinstance(num_val, float):
        return round(num_val, 2)
    if num_val is not None and isinstance(num_val, (int, float)):
        return int(num_val)
    return num_val


def _calcular_cobertura_amostral(
    spec: QuerySpec, total_n: int, total_den: int
) -> dict[str, Any]:
    """Constrói o bloco de cobertura amostral a partir dos totais observados."""
    n_den = (
        spec.cobertura.n_denominador
        if spec.cobertura.n_denominador is not None
        else total_den
    )
    perc = round(100.0 * n_den / total_n, 2) if total_n > 0 else 0.0
    return {
        "denominador": spec.cobertura.denominador,
        "n_denominador": n_den,
        "percentual_completude": perc,
    }


def _finalizar_escalar_zero(
    resultado: dict[str, Any],
    spec: QuerySpec,
    avisos: list[dict[str, Any]],
    *,
    rot_num: str,
    rot_den: str | None,
    serie_vazia: bool = False,
) -> dict[str, Any]:
    """Preenche o payload de resultado escalar quando não há casos retornados."""
    resultado["valor"] = 0 if spec.medida.tipo.startswith("contagem") else None
    resultado["motivo"] = "zero_casos"
    resultado["numerador"] = {"rotulo": rot_num, "valor": 0}
    if rot_den:
        resultado["denominador"] = {"rotulo": rot_den, "valor": 0}
    if spec.medida.tipo == "razao":
        resultado["motivo"] = motivo_denominador_zero(spec)
        resultado["selo"] = "SEM_RESPOSTA"
        avisos.append(aviso("denominador_zero", motivo_denominador_zero(spec)))
    if serie_vazia:
        resultado["cobertura"] = {
            "denominador": spec.cobertura.denominador,
            "n_denominador": 0,
            "percentual_completude": 0.0,
        }
        resultado["avisos"] = avisos + [aviso("serie_vazia")]
        if resultado["selo"] != "SEM_RESPOSTA":
            resultado["selo"] = "DADO_PARCIAL"
        return resultado
    resultado["avisos"] = avisos
    if resultado["selo"] != "SEM_RESPOSTA":
        resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
    return resultado


def _aplicar_denominador_escalar(
    resultado: dict[str, Any],
    spec: QuerySpec,
    avisos: list[dict[str, Any]],
    den_val: Any,
    rot_den: str | None,
) -> None:
    """Registra denominador escalar e eventuais avisos de denominador zero ou pequeno."""
    if den_val is None:
        return
    den_int = int(den_val)
    resultado["denominador"] = {
        "rotulo": rot_den or "denominador",
        "valor": den_int,
    }
    if den_int == 0:
        avisos.append(aviso("denominador_zero", "denominador igual a zero"))
        resultado["motivo"] = motivo_denominador_zero(spec)
        resultado["selo"] = "SEM_RESPOSTA"
    elif den_int < LIMIAR_DENOMINADOR_PEQUENO:
        avisos.append(
            aviso(
                "denominador_pequeno",
                f"denominador {den_int} < {LIMIAR_DENOMINADOR_PEQUENO}; "
                "valor não suprimido por decisão de produto",
            )
        )


def _executar_escalar(
    resultado: dict[str, Any],
    spec: QuerySpec,
    rows: list[dict[str, Any]],
    avisos: list[dict[str, Any]],
    *,
    territorial: bool,
    suprimir_territorial: bool,
    rot_num: str,
    rot_den: str | None,
) -> dict[str, Any]:
    """Consolida o resultado escalar (sem dimensões de agrupamento)."""
    if not rows:
        return _finalizar_escalar_zero(
            resultado, spec, avisos, rot_num=rot_num, rot_den=rot_den, serie_vazia=True
        )

    row = rows[0]
    n_registros = int(row.get("_n") or 0)
    num_val = row.get("numerador")
    den_val = row.get("denominador")
    n_den = int(den_val) if den_val is not None else n_registros
    resultado["cobertura"] = _calcular_cobertura_amostral(spec, n_registros, n_den)

    if n_registros == 0:
        return _finalizar_escalar_zero(
            resultado, spec, avisos, rot_num=rot_num, rot_den=rot_den, serie_vazia=False
        )

    # Avaliação de k-anonimato para territorialidade
    if territorial and n_registros < LIMIAR_K_ANONIMATO:
        if suprimir_territorial:
            resultado["valor"] = None
            resultado["numerador"] = {"rotulo": rot_num, "valor": None}
            if rot_den:
                resultado["denominador"] = {"rotulo": rot_den, "valor": None}
            resultado["selo"] = "SEM_RESPOSTA"
            resultado["motivo"] = "supressao_territorial"
            avisos.append(
                aviso(
                    "supressao_territorial",
                    f"célula com {n_registros} registro(s) < k={LIMIAR_K_ANONIMATO}",
                )
            )
            resultado["avisos"] = avisos
            return resultado
        avisos.append(
            aviso(
                "celula_pequena",
                f"célula com {n_registros} registro(s) < k={LIMIAR_K_ANONIMATO}",
            )
        )

    resultado["valor"] = _calcular_valor_metrica(spec.medida, num_val, den_val)
    resultado["numerador"] = {
        "rotulo": rot_num,
        "valor": _formatar_numerador_metrica(spec.medida, num_val),
    }
    _aplicar_denominador_escalar(resultado, spec, avisos, den_val, rot_den)

    resultado["avisos"] = avisos
    if resultado["selo"] != "SEM_RESPOSTA":
        resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
    return resultado


def _anotar_avisos_dimensao_temporal(
    spec: QuerySpec,
    rows: list[dict[str, Any]],
    prov: Any,
    avisos: list[dict[str, Any]],
) -> None:
    """Avalia anos incompletos ou fora do snapshot presentes nas linhas de dimensão temporal."""
    incompletos_set = anos_incompletos(prov.snapshot_epi_ate) | {2020, 2026}
    for d in spec.dimensoes:
        if d.campo.strip().lower() not in ("ano_epi", "_ano_epi", "ano_notificacao"):
            continue
        anos_linhas = {int(r[d.campo]) for r in rows if r.get(d.campo) is not None}
        fora_linhas = sorted(a for a in anos_linhas if a < 2020 or a > 2026)
        if fora_linhas and not any(a["codigo"] == "ano_fora_do_snapshot" for a in avisos):
            avisos.append(
                aviso(
                    "ano_fora_do_snapshot",
                    f"ano(s) {fora_linhas} fora da cobertura do snapshot epidemiológico [2020..2026]",
                )
            )
        atingidos_linhas = sorted((anos_linhas & incompletos_set) - set(fora_linhas))
        if atingidos_linhas and not any(a["codigo"] == "periodo_incompleto" for a in avisos):
            avisos.append(
                aviso(
                    "periodo_incompleto",
                    f"ano(s) {atingidos_linhas} sem os 12 meses no snapshot "
                    f"(última data de sintomas: {prov.snapshot_epi_ate})",
                )
            )


def _montar_itens_serie(
    rows: list[dict[str, Any]],
    spec: QuerySpec,
    dim_aliases: list[str],
    *,
    territorial: bool,
    suprimir_territorial: bool,
) -> tuple[list[dict[str, Any]], int, int]:
    """Constrói itens da série aplicando k-anonimato territorial."""
    serie: list[dict[str, Any]] = []
    suprimidos = 0
    celulas_pequenas = 0
    for row in rows:
        n_reg = int(row.get("_n") or 0)
        if territorial and n_reg < LIMIAR_K_ANONIMATO:
            if suprimir_territorial:
                suprimidos += 1
                continue
            if n_reg > 0:
                celulas_pequenas += 1

        item: dict[str, Any] = {d: row[d] for d in dim_aliases}
        item["valor"] = _calcular_valor_metrica(
            spec.medida, row.get("numerador"), row.get("denominador")
        )
        item["numerador"] = _formatar_numerador_metrica(spec.medida, row.get("numerador"))
        den = row.get("denominador")
        item["denominador"] = int(den) if (den is not None and isinstance(den, (int, float))) else den
        serie.append(item)
    return serie, suprimidos, celulas_pequenas


def _executar_serie(
    resultado: dict[str, Any],
    spec: QuerySpec,
    rows: list[dict[str, Any]],
    avisos: list[dict[str, Any]],
    dim_aliases: list[str],
    prov: Any,
    *,
    territorial: bool,
    suprimir_territorial: bool,
) -> dict[str, Any]:
    """Consolida o resultado em série (com dimensões de agrupamento)."""
    total_n = sum(int(r.get("_n") or 0) for r in rows)
    if any(r.get("denominador") is not None for r in rows):
        total_den = sum(
            int(r["denominador"]) if r.get("denominador") is not None else 0
            for r in rows
        )
    else:
        total_den = total_n

    resultado["cobertura"] = _calcular_cobertura_amostral(spec, total_n, total_den)
    _anotar_avisos_dimensao_temporal(spec, rows, prov, avisos)

    serie, suprimidos, celulas_pequenas = _montar_itens_serie(
        rows,
        spec,
        dim_aliases,
        territorial=territorial,
        suprimir_territorial=suprimir_territorial,
    )
    if suprimidos:
        avisos.append(
            aviso(
                "supressao_territorial",
                f"{suprimidos} célula(s) de bairro suprimida(s) por k={LIMIAR_K_ANONIMATO}",
            )
        )
    if celulas_pequenas:
        avisos.append(
            aviso(
                "celula_pequena",
                f"{celulas_pequenas} célula(s) com registros < k={LIMIAR_K_ANONIMATO}",
            )
        )

    serie = _ordenar_e_limitar_serie(serie, spec, dim_aliases)
    resultado["serie"] = serie
    resultado["avisos"] = avisos

    if not serie:
        if suprimidos:
            resultado["selo"] = "SEM_RESPOSTA"
            resultado["motivo"] = "supressao_territorial"
            avisos.append(aviso("supressao_territorial", "todas as células foram suprimidas"))
            return resultado
        resultado["valor"] = 0 if spec.medida.tipo.startswith("contagem") else None
        resultado["motivo"] = "zero_casos"
        avisos.append(aviso("serie_vazia"))
        resultado["selo"] = "DADO_PARCIAL"
        return resultado

    resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
    return resultado


def executar_query_spec_local(
    spec: QuerySpec | dict[str, Any],
    db_path: Path | str,
    *,
    suprimir_territorial: bool = False,
    hoje: dt.date | None = None,
    agora: dt.datetime | None = None,
    registro: RegistroCampos | None = None,
) -> dict[str, Any]:
    """
    Executa consulta analítica local baseada no contrato QuerySpec v1.0.0.

    Garante conformidade com k-anonimato (k=5), avaliação de anos incompletos (2020, 2026),
    auditoria de completude amostral (bloco cobertura) e paridade contratual.
    """
    if not isinstance(spec, QuerySpec):
        spec = QuerySpec.model_validate(spec)

    if registro is None:
        registro = obter_registro_campos()

    prov = obter_proveniencia(db_path)
    agora = agora or dt.datetime.now(dt.timezone.utc)
    hoje = hoje or agora.date()

    resultado = _resultado_base_spec(spec, prov, gerado_em=agora)
    avisos = _avaliar_avisos_temporais_spec(spec, prov, hoje)

    if any(a["codigo"] == "ano_fora_do_snapshot" for a in avisos):
        resultado["valor"] = None
        resultado["selo"] = "SEM_RESPOSTA"
        resultado["motivo"] = "ano_fora_do_snapshot"
        resultado["avisos"] = avisos
        if spec.dimensoes:
            resultado["serie"] = []
        return resultado

    if (
        spec.idade is not None
        and spec.idade.operador == "exato"
        and spec.idade.unidade == "meses"
        and spec.idade.valor >= 12
    ):
        anos_equiv = spec.idade.valor // 12
        avisos.append(
            aviso(
                "aproximacao_granularidade_idade",
                f"idade de {spec.idade.valor} meses consolidada para {anos_equiv} ano(s) completo(s) conforme granularidade anual do SIVEP-Gripe",
            )
        )

    data_ancora = prov.snapshot_epi_ate or hoje
    sql, params = compilar_query_spec_sql(
        spec, registro=registro, data_ancora=data_ancora
    )
    with conectar_readonly(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

    dim_aliases = [d.campo for d in spec.dimensoes]
    territorial = _eh_territorial(spec)
    rot_num = resultado["metrica"]["rotulo_numerador"]
    rot_den = resultado["metrica"]["rotulo_denominador"]

    if not dim_aliases:
        return _executar_escalar(
            resultado,
            spec,
            rows,
            avisos,
            territorial=territorial,
            suprimir_territorial=suprimir_territorial,
            rot_num=rot_num,
            rot_den=rot_den,
        )

    return _executar_serie(
        resultado,
        spec,
        rows,
        avisos,
        dim_aliases,
        prov,
        territorial=territorial,
        suprimir_territorial=suprimir_territorial,
    )


__all__ = ["executar_query_spec_local"]
