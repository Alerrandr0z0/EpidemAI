"""Síntese conversacional e fallback determinista para respostas analíticas."""
from __future__ import annotations

import logging
from typing import Any

from .claims_guard import ClaimsGuard, FactPack

log = logging.getLogger(__name__)


def _nome_dimensao_serie(res: dict[str, Any]) -> str:
    """Extrai o nome canônico da primeira dimensão ativa do resultado."""
    dimensoes = res.get("consulta", {}).get("dimensoes") or []
    dim_item = dimensoes[0] if dimensoes else ""
    return getattr(dim_item, "campo", None) or (
        dim_item.get("campo") if isinstance(dim_item, dict) else str(dim_item)
    )


def _sintetizar_serie_classi_fin(
    fp: FactPack, itens_serie: list[Any], coorte_str: str
) -> str:
    """Formata resposta determinista de série agrupada por classificação etiológica."""
    if len(itens_serie) == 1:
        c0 = itens_serie[0]
        nome_agente = c0.entidade.split(" (")[0]
        return (
            f"No período de {fp.periodo_extenso}, o principal agente etiológico identificado"
            f"{coorte_str} foi {nome_agente}, com {int(c0.valor)} casos."
        )
    partes = [f"{cl.entidade.split(' (')[0]} ({int(cl.valor)} casos)" for cl in itens_serie[:4]]
    return (
        f"No período de {fp.periodo_extenso}, os agentes etiológicos identificados"
        f"{coorte_str} foram: {', '.join(partes)}."
    )


def _sintetizar_serie_bairro(
    fp: FactPack, itens_serie: list[Any], coorte_str: str, res: dict[str, Any]
) -> str:
    """Formata ranking/série de bairros no fallback determinista."""
    partes = []
    for cl in itens_serie[:3]:
        nome_b = cl.entidade.split(" (")[0]
        val_fmt = (
            f"{cl.valor:.2f}".replace(".", ",")
            if isinstance(cl.valor, float) and not cl.valor.is_integer()
            else f"{int(cl.valor):,}".replace(",", ".")
        )
        partes.append(f"{nome_b} ({val_fmt})")
    rotulo_metrica = res.get("metrica", {}).get("rotulo", "registros")
    return (
        f"No período de {fp.periodo_extenso}, os bairros com os maiores valores de "
        f"{rotulo_metrica.lower()}{coorte_str} foram: {', '.join(partes)}."
    )


def _sintetizar_serie_ano_epi(
    itens_serie: list[Any], coorte_str: str, res: dict[str, Any]
) -> str:
    """Formata série histórica anual no fallback determinista."""
    partes = []
    for cl in itens_serie:
        val_fmt = (
            f"{int(cl.valor):,}".replace(",", ".")
            if isinstance(cl.valor, (int, float)) and int(cl.valor) == cl.valor
            else str(cl.valor)
        )
        partes.append(f"{cl.periodo}: {val_fmt}")
    rotulo_metrica = res.get("metrica", {}).get("rotulo", "casos notificados")
    return f"A evolução anual de {rotulo_metrica.lower()}{coorte_str} foi: {', '.join(partes)}."


def _sintetizar_serie_fallback(
    fp: FactPack, serie: list[Any], res: dict[str, Any]
) -> str:
    """Despacha formatação determinista para séries ou rankings conforme a dimensão."""
    dim_nome = _nome_dimensao_serie(res)
    itens_serie = fp.claims[: len(serie)]
    coorte_str = f" para {fp.coorte}" if fp.coorte else ""

    if dim_nome == "classi_fin":
        return _sintetizar_serie_classi_fin(fp, itens_serie, coorte_str)
    if dim_nome == "bairro":
        return _sintetizar_serie_bairro(fp, itens_serie, coorte_str, res)
    if dim_nome == "ano_epi":
        return _sintetizar_serie_ano_epi(itens_serie, coorte_str, res)

    partes = [f"{cl.entidade.split(' (')[0]} ({cl.valor})" for cl in itens_serie[:3]]
    return (
        f"No período de {fp.periodo_extenso}, a apuração"
        f"{coorte_str} registrou: {', '.join(partes)}."
    )


def _sintetizar_escalar_fallback(fp: FactPack, res: dict[str, Any]) -> str:
    """Formata resposta determinista para consultas escalares (zero, razão ou contagem)."""
    c0 = fp.claims[0]
    metrica_dict = res.get("metrica") or {}
    metrica_rotulo = metrica_dict.get("rotulo", "Casos notificados")
    metrica_tipo = metrica_dict.get("tipo", "contagem")
    motivo = res.get("motivo")
    claim_coorte = next((c for c in fp.claims if c.metrica == "total_casos"), None)

    if c0.valor == 0 or motivo in ("zero_casos", "sem_casos_encerrados", "supressao_territorial"):
        if metrica_tipo in ("taxa", "proporcao"):
            texto = f"Confirmando os registros da série histórica ({c0.periodo}), não há casos com desfecho apurado para {c0.entidade}."
        else:
            texto = f"Confirmando os registros da série histórica ({c0.periodo}), não há casos notificados para {c0.entidade}."
        if claim_coorte and claim_coorte.valor:
            texto += f" No total, foram registrados {claim_coorte.valor} casos para {claim_coorte.entidade} no período."
        return texto

    if metrica_tipo in ("taxa", "proporcao"):
        claim_num = next((c for c in fp.claims if c.metrica == "numerador"), None)
        claim_den = next((c for c in fp.claims if c.metrica == "denominador"), None)
        val_fmt = f"{c0.valor:.2f}".replace(".", ",")
        num_rotulo = res.get("numerador", {}).get("rotulo", "óbitos")
        den_rotulo = res.get("denominador", {}).get("rotulo", "casos encerrados")

        if claim_num and claim_den:
            den_fmt = f"{claim_den.valor:,}".replace(",", ".")
            return (
                f"No período de {c0.periodo}, a {metrica_rotulo.lower()} para {c0.entidade} "
                f"foi de {val_fmt}%, com {claim_num.valor} {num_rotulo} em {den_fmt} {den_rotulo}."
            )
        return f"No período de {c0.periodo}, a {metrica_rotulo.lower()} para {c0.entidade} foi de {val_fmt}%."

    val_fmt = (
        f"{int(c0.valor):,}".replace(",", ".")
        if isinstance(c0.valor, (int, float)) and int(c0.valor) == c0.valor
        else str(c0.valor)
    )
    unidade = metrica_dict.get("unidade") or "casos"
    return f"No período de {c0.periodo}, foram registrados {val_fmt} {unidade} para {c0.entidade}."


def gerar_fallback_determinista(
    pack: FactPack | None = None,
    resultado: dict[str, Any] | None = None,
    *,
    fact_pack: FactPack | None = None,
) -> str:
    """Gera síntese em linguagem natural determinística a partir do FactPack."""
    fp = pack if pack is not None else fact_pack
    if fp is None:
        raise ValueError("FactPack é obrigatório")
    res = resultado if resultado is not None else {}

    if not fp.claims:
        return "Consulta processada com base nos registros oficiais de vigilância de Mossoró/RN."

    serie = res.get("serie")
    if serie:
        return _sintetizar_serie_fallback(fp, serie, res)

    return _sintetizar_escalar_fallback(fp, res)


def montar_prompt_sintese(
    pergunta: str,
    fact_pack: FactPack | None = None,
    resultado: dict[str, Any] | None = None,
    *,
    pack: FactPack | None = None,
) -> list[dict[str, str]]:
    """Monta mensagens para síntese estritamente ancorada no FactPack."""
    fp = fact_pack if fact_pack is not None else pack
    if fp is None:
        raise ValueError("FactPack é obrigatório")

    linhas_fatos = []
    itens_serie_len = len(resultado.get("serie", [])) if resultado and resultado.get("serie") else None
    claims_para_prompt = fp.claims[:itens_serie_len] if itens_serie_len else fp.claims

    for c in claims_para_prompt:
        if "total de Mossoró" in c.entidade or "total histórico" in c.entidade:
            continue
        linhas_fatos.append(f"- {c.entidade}: {c.valor} ({c.metrica}, período {c.periodo})")

    fatos_str = "\n".join(linhas_fatos)
    sistema = (
        "Você é o assistente EpidemAI especializado em vigilância epidemiológica de SRAG em Mossoró/RN.\n"
        "Responda à pergunta do usuário de forma concisa, direta e natural (1 a 3 frases), "
        "baseando-se ESTRITAMENTE nos fatos autorizados abaixo.\n"
        "REGRAS INVIOLÁVEIS:\n"
        "1. Nunca invente ou extrapole números. Use APENAS os valores contidos nos fatos autorizados.\n"
        "2. Se o valor for 0, confirme explicitamente que não há registros ou nenhum caso.\n"
        "3. Não mencione o total municipal se a pergunta for sobre um bairro ou coorte específica.\n"
        "4. Não invente faixas de idade, anos, taxas ou porcentagens ausentes dos fatos autorizados.\n"
        "5. Se a pergunta solicitar o 'principal' ou 'maior', destaque o item de maior valor entre os fatos autorizados.\n"
        "6. Não repita cabeçalhos Markdown, tabelas ou o cartão analítico; responda apenas o texto conversacional explicativo."
    )
    return [
        {"role": "system", "content": sistema},
        {"role": "user", "content": f"Fatos autorizados:\n{fatos_str}\n\nPergunta do usuário: {pergunta}"},
    ]


def compor_resposta_analitica(texto_cartao: str, texto_sintese: str | None) -> str:
    """Compõe a resposta analítica unificando o formato síncrono e streaming.

    Ordem determinística-first (paridade com a Fase 1 do streaming SSE):
    cartão determinístico com proveniência primeiro, seguido pela síntese
    explicativa em linguagem natural validada pelo ClaimsGuard.
    """
    if texto_sintese and texto_sintese.strip():
        return f"{texto_cartao}\n\n{texto_sintese.strip()}"
    return texto_cartao


def gerar_sintese_com_guard(
    pergunta: str,
    fact_pack: FactPack | None = None,
    resultado_consulta: dict[str, Any] | None = None,
    cliente_llm: Any | None = None,
    *,
    pack: FactPack | None = None,
    resultado: dict[str, Any] | None = None,
) -> tuple[str, Any]:
    """Gera síntese conversacional via LLM validada pelo ClaimsGuard com fallback determinista."""
    fp = fact_pack if fact_pack is not None else pack
    if fp is None:
        raise ValueError("FactPack é obrigatório")
    res = resultado_consulta if resultado_consulta is not None else (resultado or {})

    guard = ClaimsGuard(fp)
    texto_sintese = None
    guard_verdict = None

    if cliente_llm is not None:
        try:
            mensagens = montar_prompt_sintese(pergunta, fp, res)
            resposta_llm = cliente_llm.chat(mensagens, max_tokens=150).strip()
            verdict = guard.verificar(resposta_llm)
            if verdict.aprovado:
                texto_sintese = resposta_llm
                guard_verdict = verdict
            else:
                log.warning(
                    "Síntese LLM reprovada pelo ClaimsGuard: %s (números sem lastro: %s)",
                    verdict.aviso,
                    verdict.numeros_sem_lastro,
                )
        except Exception as e:
            log.warning("Falha ao executar síntese com cliente_llm: %s", e)

    if not texto_sintese:
        texto_sintese = gerar_fallback_determinista(fp, res)
        guard_verdict = guard.verificar(texto_sintese)

    return texto_sintese, guard_verdict


__all__ = [
    "compor_resposta_analitica",
    "gerar_fallback_determinista",
    "gerar_sintese_com_guard",
    "montar_prompt_sintese",
]
