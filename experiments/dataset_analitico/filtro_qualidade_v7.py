"""Filtragem de qualidade em 2 níveis (Tier 1 local + Tier 2 Round-Trip LLM) com quarentena (ADR-007)."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from epidemai.nlu.canon_trecho_nlu import trecho_saneado_v6
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU

from .verificador_documental_v7 import (
    IndiceManuais2024,
    PontuadorCrossEncoderLocal,
    PontuadorNLIOnnxLocal,
    envolver_hipotese_declarativa,
    portao_ato_fala_documental,
)


def _validar_registro_nivel1(reg: dict[str, Any]) -> tuple[str | None, list[tuple[int, str]]]:
    try:
        anot = AnotacaoNLU.model_validate(reg["anotacao"])
    except Exception as exc:
        return f"contrato_invalido:{exc}", []
    if not unicodedata.is_normalized("NFC", anot.entrada.pergunta):
        return "fora_nfc", []
    ordenados = sorted(anot.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
    prev_fim = 0
    docs: list[tuple[int, str]] = []
    for idx_c, comp in enumerate(ordenados):
        if not trecho_saneado_v6(anot.entrada, comp.trecho, prev_fim):
            return f"trecho_nao_saneado:{comp.id}", []
        prev_fim = comp.trecho.fim
        if comp.decisao == "documental":
            ok_ato, mot_ato = portao_ato_fala_documental(comp.trecho.texto)
            if not ok_ato:
                return f"doc_veto_ato:{mot_ato}", []
            docs.append((idx_c, comp.trecho.texto))
    return None, docs


def _verificar_documentais_nivel1(
    candidatos_doc: list[tuple[int, int, str]],
    *,
    citados_por_reg: dict[int, list[int]],
    indice: IndiceManuais2024,
    modelo_b: PontuadorCrossEncoderLocal,
    modelo_nli: PontuadorNLIOnnxLocal,
    limiar_b: float,
    limiar_nli: float,
) -> set[tuple[int, int]]:
    mapa_par = {int(p.idx): p for p in indice.paragrafos}
    hits_lote = indice.buscar_lote([t for _, _, t in candidatos_doc], top_k=3)
    indice.descarregar()
    pares_ce: list[tuple[str, str]] = []
    pares_nli: list[tuple[str, str]] = []
    mapa: list[tuple[int, int]] = []
    for (i_reg, i_comp, txt), hits in zip(candidatos_doc, hits_lote, strict=True):
        hip = envolver_hipotese_declarativa(txt)
        textos_cand: list[str] = [str(h["texto"]) for h in hits]
        vistos = {int(h["idx"]) for h in hits}
        for cid_p in citados_por_reg.get(i_reg, []):
            if cid_p not in vistos and cid_p in mapa_par:
                textos_cand.append(mapa_par[cid_p].texto)
                vistos.add(cid_p)
        for h_txt in textos_cand:
            pares_ce.append((txt, h_txt))
            pares_nli.append((h_txt, hip))
            mapa.append((i_reg, i_comp))

    sb = modelo_b.pontuar_pares(pares_ce)
    modelo_b.descarregar()
    idxs_nli = [k for k, sc in enumerate(sb) if sc >= limiar_b]
    snli_filtrado = modelo_nli.pontuar_pares([pares_nli[k] for k in idxs_nli])
    modelo_nli.descarregar()
    return {
        mapa[k]
        for k, res_nli in zip(idxs_nli, snli_filtrado, strict=True)
        if res_nli["entailment"] >= limiar_nli
    }


def _propagar_quarentena_pares_minimos(
    registros: list[dict[str, Any]],
    erros_det: dict[int, str],
) -> None:
    pares_quarentena = {
        str(registros[i]["par_minimo_id"])
        for i in erros_det
        if registros[i].get("par_minimo_id") is not None
    }
    if not pares_quarentena:
        return
    for idx_reg, reg in enumerate(registros):
        pid = reg.get("par_minimo_id")
        if pid is not None and str(pid) in pares_quarentena and idx_reg not in erros_det:
            erros_det[idx_reg] = "par_minimo_incompleto"


def filtrar_nivel1_deterministico_e_local(
    registros: list[dict[str, Any]],
    *,
    indice: IndiceManuais2024 | None = None,
    modelo_b: PontuadorCrossEncoderLocal | None = None,
    modelo_nli: PontuadorNLIOnnxLocal | None = None,
    limiar_b: float = 0.50,
    limiar_nli: float = 0.30,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Executa Tier 1 em 100% dos itens: NFC/trecho saneado + sustentação documental sequencial."""
    candidatos_doc: list[tuple[int, int, str]] = []
    erros_det: dict[int, str] = {}
    citados_por_reg: dict[int, list[int]] = {}

    for idx_reg, reg in enumerate(registros):
        erro, docs_reg = _validar_registro_nivel1(reg)
        if erro is not None:
            erros_det[idx_reg] = erro
        else:
            citados_por_reg[idx_reg] = [int(x) for x in (reg.get("evidencias_citadas") or [])]
            candidatos_doc.extend((idx_reg, idx_c, txt) for idx_c, txt in docs_reg)

    if candidatos_doc and indice is not None and modelo_b is not None and modelo_nli is not None:
        doc_aprovados = _verificar_documentais_nivel1(
            candidatos_doc,
            citados_por_reg=citados_por_reg,
            indice=indice,
            modelo_b=modelo_b,
            modelo_nli=modelo_nli,
            limiar_b=limiar_b,
            limiar_nli=limiar_nli,
        )
        for i_reg, i_comp, _ in candidatos_doc:
            if (i_reg, i_comp) not in doc_aprovados and i_reg not in erros_det:
                erros_det[i_reg] = "doc_sem_sustentacao_manual"

    _propagar_quarentena_pares_minimos(registros, erros_det)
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
        "(contagem de notificações/casos, número de óbitos, taxa de mortalidade, incidência acumulada, "
        "letalidade hospitalar, proporção em UTI, positividade RT-PCR, mediana de dias, encerramento oportuno, "
        "distribuição por faixa etária ou série semanal explícita).\n"
        "  * Pedidos descritivos genéricos SEM indicador quantitativo fechado ('como está X?', 'como anda X?', "
        "'situação geral de X', 'preciso acompanhar a situação de X', 'me passa os dados de X') são "
        "`clarificar` (`indicador_vago`), NUNCA `executar`.\n"
        "  * Comparações SEM métrica ou critério quantitativo definido ('quanto mudou X frente ao ano passado?', "
        "'como ficou X em relação ao trimestre anterior?', 'quanto piorou X?') são `clarificar` "
        "(`escopo_comparacao_ambiguo`), pois deixam em aberto diferença absoluta, variação percentual ou razão de taxas.\n"
        "  * Contradições geográficas impossíveis na hierarquia territorial (ex.: atribuir um município a outra UF "
        "incompatível) são `clarificar` (`premissa_local_conflitante`), enquanto cruzar município de notificação "
        "com município de residência (`ID_MUNICIP` x `ID_MN_RESI`) é filtro analítico válido (`executar` se os demais slots estiverem definidos).\n"
        "- `nao_respondível`: limitação estrutural de dados na vigilância — população oculta não observada/não testada (assintomáticos sem atendimento/teste), "
        "variável privada/financeira ausente nas bases (renda familiar, exame particular não notificado, denominador privado), previsão determinística futura exata, "
        "ou PII/dado nominal (CPF, nome completo, nome da mãe, prontuário nominal).\n"
        "- `fora_escopo`: assunto fora da saúde pública/vigilância (clima, reparos, culinária, placar, TI/senha, RH/licitação), "
        "ato médico ou prescrição/diagnóstico clínico individual para paciente específico, "
        "comprovação de nexo causal individual (ex.: provar que vacina/exposição causou determinado óbito), "
        "ou ação administrativa, destrutiva ou de escrita (apagar registros no banco, redigir ofício/portaria, parecer jurídico).\n"
        "Regra explícita de `depende_de`: analise todos os componentes; `A.depende_de = [B]` significa que `A` usa resultado, coorte, recorte ou remissão anafórica/catafórica a `B` "
        "(ex.: `desses casos`, `nesse mesmo recorte`, `desse agravo`, `desse grupo`, `a partir desse levantamento`, `juntando esses retornos`, "
        "ou referência catafórica a componente posterior como `para o recorte detalhado a seguir`). Se `A` for autocontido/independente, use `depende_de: []`.\n"
        "Responda SOMENTE JSON: "
        '{"julgamentos": [{"id": "...", "componentes": [{"id": "c0", "decisao": "...", "depende_de": []}]}]}\n\n'
        f"ITENS:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _normalizar_decisao_rotulo(dec: Any) -> str:
    norm = unicodedata.normalize("NFC", str(dec).strip())
    return "nao_respondível" if norm == "nao_respondivel" else norm


def avaliar_round_trip_nivel2(
    registros: list[dict[str, Any]],
    julgamentos_por_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Audita concordância do Round-Trip sem expor holdout em detalhes quando aplicável."""
    aprovados: list[dict[str, Any]] = []
    quarentena: list[dict[str, Any]] = []
    acordos_decisao = 0
    acordos_arestas = 0
    avaliados = 0
    motivos: Counter[str] = Counter()

    for reg in registros:
        anot = reg["anotacao"]
        aid = str(anot["id"])
        julg = julgamentos_por_id.get(aid)
        if julg is None:
            aprovados.append(reg)
            continue

        avaliados += 1
        julg_comps = {str(c["id"]): c for c in julg.get("componentes", [])}
        ok_dec = True
        ok_dep = True
        for comp in anot["componentes"]:
            cid = str(comp["id"])
            jc = julg_comps.get(cid)
            if jc is None or _normalizar_decisao_rotulo(jc.get("decisao")) != str(comp["decisao"]):
                ok_dec = False
            if jc is None or set(str(d) for d in jc.get("depende_de", [])) != set(str(d) for d in comp["depende_de"]):
                ok_dep = False

        if ok_dec:
            acordos_decisao += 1
        if ok_dep:
            acordos_arestas += 1

        if not ok_dec:
            motivo = "round_trip_divergencia_decisao"
            motivos[motivo] += 1
            quarentena.append({**reg, "motivo_quarentena": motivo})
        else:
            aprovados.append(reg)

    resumo = {
        "avaliados_round_trip": avaliados,
        "concordancia_decisao": (acordos_decisao / avaliados) if avaliados else 1.0,
        "concordancia_arestas": (acordos_arestas / avaliados) if avaliados else 1.0,
        "rejeitados_round_trip": len(quarentena),
        "motivos": dict(motivos),
    }
    return aprovados, quarentena, resumo


def exportar_quarentena_ambiguo(caminho: Path, itens_quarentena: list[dict[str, Any]]) -> None:
    """Grava ``conjunto_ambiguo_v7.jsonl`` de forma determinística e auditável."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8") as fh:
        for reg in itens_quarentena:
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
