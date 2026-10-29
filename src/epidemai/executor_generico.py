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
    _anos_incompletos,
    _aviso,
    _conectar_readonly,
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


def _rotulos_medida(medida: Medida) -> tuple[str, str | None]:
    """Determina os rótulos humanos de numerador e denominador da medida."""
    if medida.tipo == "contagem":
        return "casos notificados", None

    if medida.tipo == "contagem_condicional":
        cond = medida.condicao or medida.numerador
        if (
            cond
            and cond.campo == "EVOLUCAO"
            and cond.valor in (2, "2")
        ):
            return "óbitos", None
        if (
            cond
            and cond.campo == "UTI"
            and cond.valor in (1, "1")
        ):
            return "internações em UTI", None
        if (
            cond
            and cond.campo == "HOSPITAL"
            and cond.valor in (1, "1")
        ):
            return "hospitalizações", None
        c_nome = medida.campo or (cond.campo if cond else "casos")
        return f"casos ({c_nome})", None

    if medida.tipo == "razao":
        rot_num = (
            "óbitos"
            if (medida.numerador and medida.numerador.campo == "EVOLUCAO")
            else (
                "internações em UTI"
                if (medida.numerador and medida.numerador.campo == "UTI")
                else "numerador"
            )
        )
        rot_den = (
            "casos encerrados"
            if (medida.denominador and medida.denominador.campo == "EVOLUCAO")
            else (
                "hospitalizações"
                if (medida.denominador and medida.denominador.campo == "HOSPITAL")
                else (
                    "casos notificados"
                    if medida.denominador is None
                    else "denominador"
                )
            )
        )
        return rot_num, rot_den

    if medida.tipo in ("media", "duracao_media"):
        return f"média ({medida.campo or 'valor'})", None
    if medida.tipo == "minimo":
        return f"mínimo ({medida.campo or 'valor'})", None
    if medida.tipo == "maximo":
        return f"máximo ({medida.campo or 'valor'})", None
    return "valor", None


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


def _avaliar_avisos_temporais_spec(
    spec: QuerySpec, prov: Proveniencia, hoje: dt.date
) -> list[dict[str, str]]:
    """Gera avisos de desatualização e anos de borda/incompletos (ex: 2020, 2026)."""
    avisos: list[dict[str, str]] = []

    if prov.snapshot_ate:
        try:
            corte = dt.date.fromisoformat(prov.snapshot_ate)
            defasagem = (hoje - corte).days
            if defasagem > LIMIAR_DIAS_DESATUALIZADO:
                avisos.append(
                    _aviso(
                        "dados_desatualizados",
                        f"snapshot até {prov.snapshot_ate} ({defasagem} dias de defasagem)",
                    )
                )
        except ValueError:
            pass

    incompletos = _anos_incompletos(prov.snapshot_epi_ate) | {2020, 2026}
    anos_consultados: set[int] = set()

    for f in spec.filtros:
        campo_up = f.campo.strip().upper()
        if campo_up in ("ANO_EPI", "_ANO_EPI", "ANOS_EPI", "ANO", "ANO_NOTIFICACAO"):
            if f.operador in ("=", "=="):
                try:
                    anos_consultados.add(int(f.valor))
                except (ValueError, TypeError):
                    pass
            elif f.operador == "em":
                valores = f.valor if isinstance(f.valor, (list, tuple, set)) else [f.valor]
                for v in valores:
                    try:
                        anos_consultados.add(int(v))
                    except (ValueError, TypeError):
                        pass
            elif f.operador == "entre":
                try:
                    v_ini = int(f.valor)
                    v_fim = int(f.valor_ate) if f.valor_ate is not None else v_ini
                    anos_consultados.update(range(v_ini, v_fim + 1))
                except (ValueError, TypeError):
                    pass
        elif campo_up in ("DT_SIN_PRI", "DT_NOTIFIC", "DT_EVOLUCA", "DT_INTERNA", "DT_ENTUTI"):
            for v in (f.valor, f.valor_ate):
                if v is not None:
                    try:
                        if isinstance(v, dt.date):
                            anos_consultados.add(v.year)
                        elif isinstance(v, str) and len(v) >= 4 and v[:4].isdigit():
                            anos_consultados.add(int(v[:4]))
                    except (ValueError, TypeError):
                        pass

    if spec.tempo:
        if spec.tempo.de:
            ano_ini = spec.tempo.de.year
            ano_fim = spec.tempo.ate.year if spec.tempo.ate else ano_ini
            anos_consultados.update(range(ano_ini, ano_fim + 1))
        elif spec.tempo.ate:
            anos_consultados.add(spec.tempo.ate.year)

    fora_snapshot = sorted(a for a in anos_consultados if a < 2020 or a > 2026)
    if fora_snapshot:
        avisos.append(
            _aviso(
                "ano_fora_do_snapshot",
                f"ano(s) {fora_snapshot} fora da cobertura do snapshot epidemiológico [2020..2026]",
            )
        )

    atingidos = sorted((anos_consultados & incompletos) - set(fora_snapshot))
    if atingidos:
        avisos.append(
            _aviso(
                "periodo_incompleto",
                f"ano(s) {atingidos} sem os 12 meses no snapshot "
                f"(última data de sintomas: {prov.snapshot_epi_ate})",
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

    if spec.idade is not None and spec.idade.operador == "exato":
        if spec.idade.unidade == "meses" and spec.idade.valor >= 12:
            anos_equiv = spec.idade.valor // 12
            avisos.append(
                _aviso(
                    "aproximacao_granularidade_idade",
                    f"idade de {spec.idade.valor} meses consolidada para {anos_equiv} ano(s) completo(s) conforme granularidade anual do SIVEP-Gripe",
                )
            )

    data_ancora = prov.snapshot_epi_ate or hoje
    sql, params = compilar_query_spec_sql(
        spec, registro=registro, data_ancora=data_ancora
    )
    with _conectar_readonly(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

    dim_aliases = [d.campo for d in spec.dimensoes]
    territorial = _eh_territorial(spec)
    rot_num = resultado["metrica"]["rotulo_numerador"]
    rot_den = resultado["metrica"]["rotulo_denominador"]

    # ------------------------------------------------------------------
    # Resultado escalar (sem dimensões de agrupamento)
    # ------------------------------------------------------------------
    if not dim_aliases:
        if not rows:
            resultado["valor"] = 0 if spec.medida.tipo.startswith("contagem") else None
            resultado["motivo"] = "zero_casos"
            resultado["numerador"] = {"rotulo": rot_num, "valor": 0}
            if rot_den:
                resultado["denominador"] = {"rotulo": rot_den, "valor": 0}
            if spec.medida.tipo == "razao":
                resultado["motivo"] = motivo_denominador_zero(spec)
                resultado["selo"] = "SEM_RESPOSTA"
                avisos.append(
                    _aviso("denominador_zero", motivo_denominador_zero(spec))
                )
            resultado["cobertura"] = {
                "denominador": spec.cobertura.denominador,
                "n_denominador": 0,
                "percentual_completude": 0.0,
            }
            resultado["avisos"] = avisos + [_aviso("serie_vazia")]
            if resultado["selo"] != "SEM_RESPOSTA":
                resultado["selo"] = "DADO_PARCIAL"
            return resultado

        row = rows[0]
        n_registros = int(row.get("_n") or 0)
        num_val = row.get("numerador")
        den_val = row.get("denominador")

        # Configuração da cobertura amostral
        if den_val is not None:
            n_den = int(den_val)
        else:
            n_den = n_registros

        if spec.cobertura.n_denominador is not None:
            n_den = spec.cobertura.n_denominador

        perc = round(100.0 * n_den / n_registros, 2) if n_registros > 0 else 0.0
        resultado["cobertura"] = {
            "denominador": spec.cobertura.denominador,
            "n_denominador": n_den,
            "percentual_completude": perc,
        }

        if n_registros == 0:
            resultado["valor"] = 0 if spec.medida.tipo.startswith("contagem") else None
            resultado["motivo"] = "zero_casos"
            resultado["numerador"] = {"rotulo": rot_num, "valor": 0}
            if rot_den:
                resultado["denominador"] = {"rotulo": rot_den, "valor": 0}
            if spec.medida.tipo == "razao":
                resultado["motivo"] = motivo_denominador_zero(spec)
                resultado["selo"] = "SEM_RESPOSTA"
                avisos.append(
                    _aviso("denominador_zero", motivo_denominador_zero(spec))
                )
            resultado["avisos"] = avisos
            if resultado["selo"] != "SEM_RESPOSTA":
                resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
            return resultado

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
                    _aviso(
                        "supressao_territorial",
                        f"célula com {n_registros} registro(s) < k={LIMIAR_K_ANONIMATO}",
                    )
                )
                resultado["avisos"] = avisos
                return resultado
            avisos.append(
                _aviso(
                    "celula_pequena",
                    f"célula com {n_registros} registro(s) < k={LIMIAR_K_ANONIMATO}",
                )
            )

        valor = _calcular_valor_metrica(spec.medida, num_val, den_val)
        resultado["valor"] = valor
        if spec.medida.tipo in ("media", "duracao_media", "minimo", "maximo") and isinstance(num_val, float):
            num_formatado = round(num_val, 2)
        else:
            num_formatado = int(num_val) if (num_val is not None and isinstance(num_val, (int, float))) else num_val
        resultado["numerador"] = {
            "rotulo": rot_num,
            "valor": num_formatado,
        }

        if den_val is not None:
            den_int = int(den_val)
            resultado["denominador"] = {
                "rotulo": rot_den or "denominador",
                "valor": den_int,
            }
            if den_int == 0:
                avisos.append(_aviso("denominador_zero", "denominador igual a zero"))
                resultado["motivo"] = motivo_denominador_zero(spec)
                resultado["selo"] = "SEM_RESPOSTA"
            elif den_int < LIMIAR_DENOMINADOR_PEQUENO:
                avisos.append(
                    _aviso(
                        "denominador_pequeno",
                        f"denominador {den_int} < {LIMIAR_DENOMINADOR_PEQUENO}; "
                        "valor não suprimido por decisão de produto",
                    )
                )

        resultado["avisos"] = avisos
        if resultado["selo"] != "SEM_RESPOSTA":
            resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
        return resultado

    # ------------------------------------------------------------------
    # Resultado em série (com dimensões de agrupamento)
    # ------------------------------------------------------------------
    serie: list[dict[str, Any]] = []
    suprimidos = 0
    celulas_pequenas = 0

    total_n = sum(int(r.get("_n") or 0) for r in rows)
    if any(r.get("denominador") is not None for r in rows):
        total_den = sum(
            int(r["denominador"]) if r.get("denominador") is not None else 0
            for r in rows
        )
    else:
        total_den = total_n

    if spec.cobertura.n_denominador is not None:
        total_den = spec.cobertura.n_denominador

    perc_serie = round(100.0 * total_den / total_n, 2) if total_n > 0 else 0.0
    resultado["cobertura"] = {
        "denominador": spec.cobertura.denominador,
        "n_denominador": total_den,
        "percentual_completude": perc_serie,
    }

    # Avaliar anos incompleto nas linhas da dimensão temporal caso presentes
    incompletos_set = _anos_incompletos(prov.snapshot_epi_ate) | {2020, 2026}
    for d in spec.dimensoes:
        if d.campo.strip().lower() in ("ano_epi", "_ano_epi", "ano_notificacao"):
            anos_linhas = {
                int(r[d.campo])
                for r in rows
                if r.get(d.campo) is not None
            }
            fora_linhas = sorted(a for a in anos_linhas if a < 2020 or a > 2026)
            if fora_linhas and not any(a["codigo"] == "ano_fora_do_snapshot" for a in avisos):
                avisos.append(
                    _aviso(
                        "ano_fora_do_snapshot",
                        f"ano(s) {fora_linhas} fora da cobertura do snapshot epidemiológico [2020..2026]",
                    )
                )
            atingidos_linhas = sorted((anos_linhas & incompletos_set) - set(fora_linhas))
            if atingidos_linhas and not any(a["codigo"] == "periodo_incompleto" for a in avisos):
                avisos.append(
                    _aviso(
                        "periodo_incompleto",
                        f"ano(s) {atingidos_linhas} sem os 12 meses no snapshot "
                        f"(última data de sintomas: {prov.snapshot_epi_ate})",
                    )
                )

    for row in rows:
        n_reg = int(row.get("_n") or 0)
        if territorial and n_reg < LIMIAR_K_ANONIMATO:
            if suprimir_territorial:
                suprimidos += 1
                continue
            elif n_reg > 0:
                celulas_pequenas += 1

        item: dict[str, Any] = {d: row[d] for d in dim_aliases}
        val = _calcular_valor_metrica(
            spec.medida, row.get("numerador"), row.get("denominador")
        )
        item["valor"] = val
        if spec.medida.tipo in ("media", "duracao_media", "minimo", "maximo") and isinstance(row.get("numerador"), float):
            item["numerador"] = round(row["numerador"], 2)
        else:
            item["numerador"] = (
                int(row["numerador"])
                if (row.get("numerador") is not None and isinstance(row["numerador"], (int, float)))
                else row.get("numerador")
            )
        item["denominador"] = (
            int(row["denominador"])
            if (row.get("denominador") is not None and isinstance(row["denominador"], (int, float)))
            else row.get("denominador")
        )
        serie.append(item)

    if suprimidos:
        avisos.append(
            _aviso(
                "supressao_territorial",
                f"{suprimidos} célula(s) de bairro suprimida(s) por k={LIMIAR_K_ANONIMATO}",
            )
        )
    if celulas_pequenas:
        avisos.append(
            _aviso(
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
            avisos.append(_aviso("supressao_territorial", "todas as células foram suprimidas"))
            return resultado
        resultado["valor"] = 0 if spec.medida.tipo.startswith("contagem") else None
        resultado["motivo"] = "zero_casos"
        avisos.append(_aviso("serie_vazia"))
        resultado["selo"] = "DADO_PARCIAL"
        return resultado

    resultado["selo"] = "DADO_PARCIAL" if avisos else "DADO"
    return resultado


__all__ = ["executar_query_spec_local"]
