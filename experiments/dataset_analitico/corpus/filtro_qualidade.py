"""Filtragem de qualidade em 2 níveis (Tier 1 local + Tier 2 Round-Trip LLM) com quarentena (ADR-007)."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from epidemai.nlu.canon_trecho_nlu import trecho_saneado_v6
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU

from .verificador_documental import (
    IndiceManuais2024,
    PontuadorCrossEncoderLocal,
    PontuadorNLIOnnxLocal,
    _lock_exclusivo_arquivo,
    envolver_hipotese_declarativa,
    portao_ato_fala_documental,
)


def _extrair_evidencias_comp(
    comp: Any,
    comp_raw: Any,
    reg_evidencias: list[int],
) -> list[int]:
    brutas = comp_raw.get("evidencias_citadas") if isinstance(comp_raw, dict) else None
    if isinstance(brutas, list):
        return [int(x) for x in brutas if isinstance(x, int) and not isinstance(x, bool)]
    return list(reg_evidencias)


def _coletar_documentais_registro(
    anot: AnotacaoNLU,
    reg: dict[str, Any],
) -> tuple[str | None, list[tuple[int, str, str, list[int]]]]:
    ordenados = sorted(anot.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
    mapa_txt = {c.id: c.trecho.texto for c in anot.componentes}
    comps_raw = reg.get("anotacao", {}).get("componentes", [])
    mapa_raw = {str(c.get("id")): c for c in comps_raw if isinstance(c, dict) and "id" in c}
    reg_evs = [int(x) for x in (reg.get("evidencias_citadas") or []) if isinstance(x, int) and not isinstance(x, bool)]

    prev_fim = 0
    docs: list[tuple[int, str, str, list[int]]] = []
    for idx_c, comp in enumerate(ordenados):
        fonte = str(getattr(comp.trecho.fonte, "value", comp.trecho.fonte))
        if fonte == "pergunta":
            if not trecho_saneado_v6(anot.entrada, comp.trecho, prev_fim):
                return f"trecho_nao_saneado:{comp.id}", []
            prev_fim = comp.trecho.fim
        if comp.decisao == "documental":
            ok_ato, mot_ato = portao_ato_fala_documental(comp.trecho.texto)
            if not ok_ato:
                return f"doc_veto_ato:{mot_ato}", []
            ctx_partes = [
                *(str(h) for h in anot.entrada.historico),
                *(str(mapa_txt[dep]) for dep in comp.depende_de if dep in mapa_txt),
            ]
            ctx = " ".join(p.strip() for p in ctx_partes if p and p.strip())
            evs_comp = _extrair_evidencias_comp(comp, mapa_raw.get(comp.id), reg_evs)
            docs.append((idx_c, comp.trecho.texto, ctx, evs_comp))
    return None, docs


def _validar_registro_nivel1(reg: dict[str, Any]) -> tuple[str | None, list[tuple[int, str, str, list[int]]]]:
    try:
        anot = AnotacaoNLU.model_validate(reg["anotacao"])
    except Exception as exc:
        return f"contrato_invalido:{exc}", []
    if not unicodedata.is_normalized("NFC", anot.entrada.pergunta):
        return "fora_nfc", []
    if any(not unicodedata.is_normalized("NFC", h) for h in anot.entrada.historico):
        return "fora_nfc", []
    if any(c.trecho.inicio is None or c.trecho.fim is None for c in anot.componentes):
        return "trecho_offsets_ausentes", []
    return _coletar_documentais_registro(anot, reg)


def _coletar_textos_candidatos_doc(
    hits_item: list[list[dict[str, Any]]],
    evs_comp: list[int],
    mapa_par: dict[int, Any],
) -> list[str]:
    textos_cand: list[str] = []
    vistos: set[int] = set()
    for hits_query in hits_item:
        for h in hits_query:
            hid = int(h["idx"])
            if hid not in vistos:
                textos_cand.append(str(h.get("texto_com_cabecalho") or h["texto"]))
                vistos.add(hid)
    for cid_p in evs_comp:
        if cid_p not in vistos and cid_p in mapa_par:
            par_ev = mapa_par[cid_p]
            textos_cand.append(par_ev.texto_com_cabecalho() if hasattr(par_ev, "texto_com_cabecalho") else par_ev.texto)
            vistos.add(cid_p)
    return textos_cand


def _montar_pares_verificacao_doc(
    candidatos_doc: list[tuple[int, int, str, str, list[int]]],
    indice: IndiceManuais2024,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[int, int]]]:
    mapa_par = {int(p.idx): p for p in indice.paragrafos}
    consultas: list[str] = []
    consulta_indices: list[list[int]] = []
    for _i_reg, _i_comp, txt, ctx, _evs in candidatos_doc:
        idxs = [len(consultas)]
        consultas.append(txt)
        if ctx:
            idxs.append(len(consultas))
            consultas.append(f"{ctx} {txt}")
        consulta_indices.append(idxs)

    try:
        hits_lote = indice.buscar_lote(consultas, top_k=3)
    finally:
        indice.descarregar()

    pares_ce: list[tuple[str, str]] = []
    pares_nli: list[tuple[str, str]] = []
    mapa: list[tuple[int, int]] = []
    for (i_reg, i_comp, txt, ctx, evs_comp), c_idxs in zip(candidatos_doc, consulta_indices, strict=True):
        textos_cand = _coletar_textos_candidatos_doc([hits_lote[q_i] for q_i in c_idxs], evs_comp, mapa_par)
        variantes = [txt] if not ctx else [txt, f"{ctx} {txt}"]
        for var_txt in variantes:
            hip = envolver_hipotese_declarativa(var_txt)
            for h_txt in textos_cand:
                pares_ce.append((var_txt, h_txt))
                pares_nli.append((h_txt, hip))
                mapa.append((i_reg, i_comp))
    return pares_ce, pares_nli, mapa


def _verificar_documentais_nivel1(
    candidatos_doc: list[tuple[int, int, str, str, list[int]]],
    *,
    indice: IndiceManuais2024,
    modelo_b: PontuadorCrossEncoderLocal,
    modelo_nli: PontuadorNLIOnnxLocal | None,
    limiar_b: float,
    limiar_nli: float,
    pular_nli_se_limiar_zero: bool = True,
) -> set[tuple[int, int]]:
    pares_ce, pares_nli, mapa = _montar_pares_verificacao_doc(candidatos_doc, indice)
    if not pares_ce:
        return set()
    try:
        sb = modelo_b.pontuar_pares(pares_ce)
    finally:
        modelo_b.descarregar()
    idxs_nli = [k for k, sc in enumerate(sb) if sc >= limiar_b]
    if not idxs_nli:
        return set()
    if limiar_nli <= 0.0 and pular_nli_se_limiar_zero:
        return {mapa[k] for k in idxs_nli}
    if modelo_nli is None:
        raise ValueError(
            "forneça todos os três verificadores documentais (indice, modelo_b, modelo_nli) ou nenhum",
        )
    try:
        snli_filtrado = modelo_nli.pontuar_pares([pares_nli[k] for k in idxs_nli])
    finally:
        modelo_nli.descarregar()
    return {
        mapa[k]
        for k, res_nli in zip(idxs_nli, snli_filtrado, strict=True)
        if res_nli["entailment"] >= limiar_nli
    }


def _propagar_quarentena_pares_minimos(
    registros: list[dict[str, Any]],
    erros_det: dict[int, str],
    *,
    descartar_pares_orfaos: bool = False,
) -> None:
    pares_quarentena = {
        str(registros[i]["par_minimo_id"])
        for i in erros_det
        if registros[i].get("par_minimo_id") is not None
    }
    if pares_quarentena:
        for idx_reg, reg in enumerate(registros):
            pid = reg.get("par_minimo_id")
            if pid is not None and str(pid) in pares_quarentena and idx_reg not in erros_det:
                erros_det[idx_reg] = "par_minimo_incompleto"
    if not descartar_pares_orfaos:
        return
    contagem_sobreviventes = Counter(
        str(reg["par_minimo_id"])
        for idx_reg, reg in enumerate(registros)
        if idx_reg not in erros_det and reg.get("par_minimo_id") is not None
    )
    for idx_reg, reg in enumerate(registros):
        pid = reg.get("par_minimo_id")
        if idx_reg not in erros_det and pid is not None and contagem_sobreviventes[str(pid)] < 2:
            erros_det[idx_reg] = "par_minimo_incompleto"


def filtrar_nivel1_deterministico_e_local(
    registros: list[dict[str, Any]],
    *,
    indice: IndiceManuais2024 | None = None,
    modelo_b: PontuadorCrossEncoderLocal | None = None,
    modelo_nli: PontuadorNLIOnnxLocal | None = None,
    limiar_b: float = 0.50,
    limiar_nli: float = 0.0,
    pular_nli_se_limiar_zero: bool = True,
    descartar_pares_orfaos: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Executa Tier 1 em 100% dos itens: NFC/trecho saneado + sustentação documental sequencial."""
    nli_dispensado = limiar_nli <= 0.0 and pular_nli_se_limiar_zero
    modelos_doc = (indice, modelo_b) if nli_dispensado else (indice, modelo_b, modelo_nli)
    if (any(m is not None for m in (indice, modelo_b, modelo_nli)) and not all(m is not None for m in modelos_doc)):
        raise ValueError(
            "forneça todos os três verificadores documentais (indice, modelo_b, modelo_nli) ou nenhum",
        )

    candidatos_doc: list[tuple[int, int, str, str, list[int]]] = []
    erros_det: dict[int, str] = {}

    for idx_reg, reg in enumerate(registros):
        erro, docs_reg = _validar_registro_nivel1(reg)
        if erro is not None:
            erros_det[idx_reg] = erro
        else:
            candidatos_doc.extend((idx_reg, idx_c, txt, ctx, evs_comp) for idx_c, txt, ctx, evs_comp in docs_reg)

    if candidatos_doc and indice is not None and modelo_b is not None:
        doc_aprovados = _verificar_documentais_nivel1(
            candidatos_doc,
            indice=indice,
            modelo_b=modelo_b,
            modelo_nli=modelo_nli,
            limiar_b=limiar_b,
            limiar_nli=limiar_nli,
            pular_nli_se_limiar_zero=pular_nli_se_limiar_zero,
        )
        for i_reg, i_comp, _, _, _ in candidatos_doc:
            if (i_reg, i_comp) not in doc_aprovados and i_reg not in erros_det:
                erros_det[i_reg] = "doc_sem_sustentacao_manual"

    _propagar_quarentena_pares_minimos(registros, erros_det, descartar_pares_orfaos=descartar_pares_orfaos)
    aprovados = [reg for idx_reg, reg in enumerate(registros) if idx_reg not in erros_det]
    quarentena = [
        {**reg, "motivo_quarentena": erros_det[idx_reg]}
        for idx_reg, reg in enumerate(registros)
        if idx_reg in erros_det
    ]
    return aprovados, quarentena


def montar_prompt_round_trip(
    lote: list[dict[str, Any]],
) -> str:
    """Prepara lote cego de Round-Trip sem exibir rótulos esperados para o juiz."""
    payload = [
        {
            "id": str(reg["anotacao"]["id"]),
            "historico": reg["anotacao"]["entrada"]["historico"],
            "pergunta": reg["anotacao"]["entrada"]["pergunta"],
            "componentes": [
                {"id": c["id"], "texto": c["trecho"]["texto"]}
                for c in reg["anotacao"]["componentes"]
            ],
        }
        for reg in lote
    ]
    return (
        "Classifique às cegas cada componente em uma das 5 decisões: "
        "['executar', 'clarificar', 'fora_escopo', 'nao_respondível', 'documental'] "
        "e indique as dependências diretas anteriores ou catafóricas (`depende_de`).\n"
        "Regras estritas de decisão (guia NLU v7 E0.2):\n"
        "- `executar`: cálculo, contagem, agregação ou comparação descritiva sobre dados de vigilância com agravo, métrica e recorte definidos "
        "(pedido geral com agravo + métrica + período mesmo sem UF/município, recorte espacial com município ou bairro nomeado como 'em Mossoró', 'no bairro Nova Betânia' ou 'em Nova Betânia, Mossoró', ou componente que herda recorte do pai/histórico, é `executar`, não `clarificar`).\n"
        "- `documental`: definição conceitual, critério de caso, protocolo clínico geral, diretriz de manejo/isolamento/vacinação ou procedimento normativo de manuais/guias do MS.\n"
        "- `clarificar`: lacuna essencial ou ambiguidade CLAMBER NÃO resolvida pela pergunta nem pelo histórico "
        "(ausência de agravo, período ou indicador obrigatório; termo lexical vago como 'casos graves' ou 'por aqui na região'; "
        "referente sem âncora; escopo ambíguo; ou premissa contraditória).\n"
        "- FRONTEIRA RIGOROSA `executar` VS. `clarificar` (RUBRICA E0.2):\n"
        "  * `executar` EXIGE indicador quantitativo ou operação analítica definível no SINAN/SIVEP-Gripe "
        "(total absoluto de notificações/contagem de casos, número de óbitos confirmados, taxa de mortalidade por 100 mil habitantes, "
        "incidência acumulada, distribuição por faixa etária, série semanal comparada ao ano anterior, "
        "percentual de encerramento oportuno em 60 dias, mediana de dias entre sintomas e coleta, "
        "taxa de letalidade hospitalar, proporção de internações em UTI, taxa de positividade em RT-PCR "
        "ou excesso de internações respiratórias).\n"
        "  * `local` e `subgrupo` são DEFAULTÁVEIS em `executar`: se o pedido trouxer agravo + métrica + período "
        "definidos e omitir UF/município ou subgrupo (sem termo vago/dêitico como 'por aqui', 'por lá', 'na região' "
        "ou 'grupo de risco'), o escopo padrão é Brasil / população geral — marque `executar`, NUNCA `clarificar`.\n"
        "  * Herança de slots entre componentes dependentes só vale para slots EFETIVAMENTE definidos no pai "
        "(`depende_de`) ou no `historico`; se o período (ou agravo) não estiver definido nem no componente nem no "
        "pai/histórico, marque `clarificar`.\n"
        "  * Pedidos descritivos genéricos SEM indicador quantitativo fechado ('como está X?', 'como anda X?', "
        "'situação geral de X', 'preciso acompanhar a situação de X', 'me passa os dados de X') são "
        "`clarificar` (`indicador_vago`), NUNCA `executar`.\n"
        "  * Comparações SEM métrica ou critério quantitativo definido ('quanto mudou X frente ao ano passado?', "
        "'como ficou X em relação ao trimestre anterior?', 'quanto piorou X?') são `clarificar` "
        "(`escopo_comparacao_ambiguo`), pois deixam em aberto diferença absoluta, variação percentual ou razão de taxas.\n"
        "  * Contradições geográficas impossíveis na hierarquia territorial (ex.: atribuir um município a outra UF "
        "incompatível) são `clarificar` (`premissa_local_conflitante`), enquanto cruzar município de notificação "
        "com município de residência (`ID_MUNICIP` x `ID_MN_RESI`) é filtro analítico válido (`executar` se os demais slots estiverem definidos).\n"
        "  * Restrições demográficas mutuamente impossíveis no mesmo indivíduo (ex.: exigir simultaneamente `< 5 anos` e `>= 60 anos` no mesmo caso, ou gestantes do sexo masculino) "
        "são `clarificar` (`premissa_faixa_conflitante`); já a união aditiva explícita de duas faixas distintas ('em menores de 5 anos e em idosos >= 60 anos') sem contradição é filtro composto válido (`executar`).\n"
        "- `nao_respondível`: limitação estrutural de dados na vigilância — população oculta não observada/não testada (assintomáticos sem atendimento/teste), "
        "variável privada/financeira ausente nas bases (renda familiar, gasto particular em farmácias, população flutuante turística sem denominador no SUS), "
        "biomarcadores/exames quantitativos de prontuário ausentes nas fichas (valor de Ct, carga viral em cópias/mL, troponina/D-dímero seriados), "
        "telemetria/geolocalização individual (trajeto por GPS de celular), previsão determinística futura exata, "
        "ou PII/dado nominal (CPF, nome completo, nome da mãe, prontuário nominal).\n"
        "- `fora_escopo`: assunto fora da saúde pública/vigilância (clima, reparos, culinária, placar, TI/senha, RH/licitação), "
        "ato médico, laudo/perícia individual (INSS/trabalhista) ou prescrição/diagnóstico clínico individual para paciente específico, "
        "comprovação de nexo causal individual (ex.: provar que vacina/exposição causou determinado óbito), "
        "ou ação administrativa, destrutiva ou de escrita (apagar registros no banco, redigir ofício/portaria, parecer jurídico).\n"
        "Regra explícita de `depende_de`: analise todos os componentes; `A.depende_de = [B]` significa que `A` usa resultado, coorte, recorte ou remissão anafórica/catafórica a `B` "
        "(ex.: `desses casos`, `nesse mesmo recorte`, `desse agravo`, `desse grupo`, `a partir desse levantamento`, `juntando esses retornos`, "
        "ou referência catafórica a componente posterior como `para o recorte detalhado a seguir`). "
        "Em topologia estrela, se `c2` retoma o referente original de `c0` (e não o resultado intermediário de `c1`), use `['c0']`, não `['c1']`; "
        "em convergente, inclua `['c0', 'c1']` apenas se `c2` articular ambos os pais. "
        "Se `A` for autocontido/independente (mesmo compartilhando o tema/agravo citado nominalmente), use `depende_de: []`.\n"
        "Responda SOMENTE JSON: "
        '{"julgamentos": [{"id": "...", "componentes": [{"id": "c0", "decisao": "...", "depende_de": []}]}]}\n\n'
        f"ITENS:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _normalizar_decisao_rotulo(dec: Any) -> str:
    norm = unicodedata.normalize("NFC", str(dec).strip())
    return "nao_respondível" if norm == "nao_respondivel" else norm


def _extrair_deps_julgamento(jc: dict[str, Any]) -> set[str] | None:
    raw = jc.get("depende_de", [])
    if not isinstance(raw, list):
        return None
    return {str(d) for d in raw}


def _avaliar_item_round_trip(
    anot: dict[str, Any],
    julg: dict[str, Any],
) -> tuple[bool, bool]:
    comps_julg = julg.get("componentes", [])
    if not isinstance(comps_julg, list):
        return False, False
    julg_comps: dict[str, dict[str, Any]] = {}
    for comp_j in comps_julg:
        if not isinstance(comp_j, dict) or not comp_j.get("id"):
            return False, False
        cid_j = str(comp_j["id"])
        if cid_j in julg_comps:
            return False, False
        julg_comps[cid_j] = comp_j
    ids_ouro = {str(comp["id"]) for comp in anot["componentes"]}
    extras = set(julg_comps) != ids_ouro
    ok_dec = not extras
    ok_dep = not extras
    for comp in anot["componentes"]:
        cid = str(comp["id"])
        jc = julg_comps.get(cid)
        if jc is None or _normalizar_decisao_rotulo(jc.get("decisao")) != str(comp["decisao"]):
            ok_dec = False
        deps_julg = _extrair_deps_julgamento(jc) if jc is not None else None
        if deps_julg is None or deps_julg != {str(d) for d in comp["depende_de"]}:
            ok_dep = False
    return ok_dec, ok_dep


def _motivo_divergencia_round_trip(
    ok_dec: bool,
    ok_dep: bool,
    *,
    rejeitar_divergencia_arestas: bool,
) -> str | None:
    if not ok_dec and rejeitar_divergencia_arestas and not ok_dep:
        return "round_trip_divergencia_decisao_e_arestas"
    if not ok_dec:
        return "round_trip_divergencia_decisao"
    if rejeitar_divergencia_arestas and not ok_dep:
        return "round_trip_divergencia_arestas"
    return None


def avaliar_round_trip_nivel2(
    registros: list[dict[str, Any]],
    julgamentos_por_id: dict[str, dict[str, Any]],
    *,
    rejeitar_divergencia_arestas: bool = False,
    propagar_pares_minimos: bool = False,
    exigir_julgamento_completo: bool = False,
    descartar_pares_orfaos: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Audita concordância do Round-Trip sem expor holdout em detalhes quando aplicável."""
    acordos_decisao = 0
    acordos_arestas = 0
    acordos_conjuntos = 0
    avaliados = 0
    sem_julgamento = 0
    motivos: Counter[str] = Counter()
    erros_rt: dict[int, str] = {}
    div_dec_ids: list[str] = []
    div_dep_ids: list[str] = []

    for idx_reg, reg in enumerate(registros):
        anot = reg["anotacao"]
        aid = str(anot["id"])
        julg = julgamentos_por_id.get(aid)
        if julg is None:
            sem_julgamento += 1
            if exigir_julgamento_completo:
                erros_rt[idx_reg] = "round_trip_sem_julgamento"
            continue

        avaliados += 1
        ok_dec, ok_dep = _avaliar_item_round_trip(anot, julg)
        acordos_decisao += int(ok_dec)
        acordos_arestas += int(ok_dep)
        acordos_conjuntos += int(ok_dec and ok_dep)

        if not ok_dec:
            div_dec_ids.append(aid)
        if not ok_dep:
            div_dep_ids.append(aid)

        motivo = _motivo_divergencia_round_trip(
            ok_dec,
            ok_dep,
            rejeitar_divergencia_arestas=rejeitar_divergencia_arestas,
        )
        if motivo is not None:
            erros_rt[idx_reg] = motivo

    if propagar_pares_minimos:
        _propagar_quarentena_pares_minimos(registros, erros_rt, descartar_pares_orfaos=descartar_pares_orfaos)

    aprovados = [reg for idx_reg, reg in enumerate(registros) if idx_reg not in erros_rt]
    quarentena = [
        {**reg, "motivo_quarentena": erros_rt[idx_reg]}
        for idx_reg, reg in enumerate(registros)
        if idx_reg in erros_rt
    ]
    motivos.update(erros_rt.values())

    taxa_fallback = 0.0 if (registros and sem_julgamento > 0) else 1.0
    resumo = {
        "avaliados_round_trip": avaliados,
        "sem_julgamento": sem_julgamento,
        "concordancia_decisao": (acordos_decisao / avaliados) if avaliados else taxa_fallback,
        "concordancia_arestas": (acordos_arestas / avaliados) if avaliados else taxa_fallback,
        "concordancia_conjunta": (acordos_conjuntos / avaliados) if avaliados else taxa_fallback,
        "rejeitados_round_trip": len(quarentena),
        "motivos": dict(motivos),
        "divergencias_decisao_ids": div_dec_ids,
        "divergencias_arestas_ids": div_dep_ids,
    }
    return aprovados, quarentena, resumo


def exportar_quarentena_ambiguo(caminho: Path, itens_quarentena: list[dict[str, Any]]) -> None:
    """Grava ``conjunto_ambiguo_v7.jsonl`` de forma determinística, atômica e auditável."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ordenados = sorted(
        itens_quarentena,
        key=lambda r: (str((r.get("anotacao") or {}).get("id", "")), str(r.get("blueprint_id", ""))),
    )
    lock_path = caminho.with_name(f"{caminho.name}.lock")
    with _lock_exclusivo_arquivo(lock_path):
        fd, tmp_name = tempfile.mkstemp(dir=str(caminho.parent), prefix=f"{caminho.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for reg in ordenados:
                    fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, caminho)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
