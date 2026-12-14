"""
MONTAGEM DE CONTEXTO PARA O LLM
================================
Regra dura do §7.1 do plano: *"o LLM nunca produz um número que não veio de
uma tool"*. Aqui só entra texto documental, e cada bloco carrega a citação
(guia, seção) para que a resposta seja auditável — requisito do RNF10.

O selo epistêmico é atribuído aqui, não pelo modelo:

  DOCUMENTAL ....... veio do corpus, com citação. NUNCA contém número do banco.
  SEM RESPOSTA ..... a recuperação não achou nada acima do limiar (RN06).
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from epidemai.rag.recuperacao.retriever import TRECHO_UI, SearchHit

# Abaixo disto o chunk não vale o custo de contexto: é ruído de chunking.
SCORE_MINIMO = 1e-4


@dataclass
class ContextBlock:
    texto: str
    citacao: str
    chunk_id: int
    selo: str = "DOCUMENTAL"
    # Proveniência para a UI: a página do PDF e um trecho do corpo.
    # O trecho não entra no prompt (o prompt usa `texto`); é só auditoria.
    pagina: int | None = None
    trecho: str = ""


def formatar_citacao(hit: SearchHit) -> str:
    # guia > capítulo > seção. O capítulo é o que dá sentido: "AGENTE
    # ETIOLÓGICO" não informa nada, "LEPTOSPIROSE > AGENTE ETIOLÓGICO" informa
    # tudo. Antes entrava o contador de profundidade no lugar dele.
    partes = [p for p in (hit.guia, hit.capitulo, hit.titulo) if p]
    return " › ".join(partes) if partes else f"chunk {hit.chunk_id}"


# Fator caracteres->token medido neste corpus: cada chunk fica entre
# 3,29 e 3,93 chars/token, mediana ~3,6. O orçamento é mantido em caracteres
# porque o LLM é externo e o tokenizer não está no caminho de serviço —
# então a conta é uma aproximação calibrada em tokens reais.
#
# Empacotamento `pula` sem teto por chunk: tenta o próximo chunk quando um
# bloco grande estoura o orçamento, e em segunda passagem preenche a sobra
# residual com frase completa.
ORCAMENTO_CARACTERES = 4800        # ~1330 tokens

# A fração residual só vale se pagar um trecho legível. Abaixo disso o
# fragmento é ruído de chunking e não entra no prompt.
MIN_SOBRA_RESIDUAL = 250
MIN_TRECHO_RESIDUAL = 200
MIN_FRASE_RESIDUAL = 100

# Pontuação seguida de espaço/fim; quebras de linha de PDF não são frases.
# É uma heurística conservadora, não um segmentador clínico completo.
_FIM_DE_FRASE = re.compile(r"[.!?](?=\s|$)")
_ABREVIACAO = re.compile(r"\b(?:dr|dra|sr|sra|prof|profa|etc|ex|pág|nº)\.$", re.I)


def _fechar_na_frase(texto: str, limite: int) -> str:
    r"""Maior prefixo de `texto` (até `limite`) que termina numa frase completa.

    Varre `_FIM_DE_FRASE` sobre o `texto` completo (e não sobre uma fatia
    pré-cortada) para que o lookahead `(?=\s|$)` não transforme um ponto
    decimal no limite do corte ("12.8" -> "12.") em falso fim de frase.

    Devolve "" se não houver fim de frase depois de `MIN_FRASE_RESIDUAL`:
    cortar no meio de uma palavra ou de um número ("24" -> "2") é pior do que
    não incluir o fragmento — o CitationGuard acusaria número sem lastro.
    """
    fim = 0
    for m in _FIM_DE_FRASE.finditer(texto):
        if m.end() > limite:
            break
        if m.group() == "." and _ABREVIACAO.search(texto[:m.end()]):
            continue
        fim = m.end()
    if fim < MIN_FRASE_RESIDUAL:
        return ""
    return texto[:fim].rstrip()



_RE_SENTENCA = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9\-])")
_RE_TOKEN_EXT = re.compile(r"\w{3,}", re.UNICODE)
_RE_LISTA_MD = re.compile(r"(?:^|\n)\s*(?:[-•*]|\d+\.)\s+")


def comprimir_trecho_extrativo(
    corpo: str,
    pergunta: str,
    *,
    max_sentencas: int = 8,
    min_chars: int = 1200,
) -> str:
    """Seleciona sentenças mais relevantes para a pergunta em chunks longos de prosa (< 2 ms)."""
    txt = (corpo or "").strip()
    if (
        not txt
        or len(txt) <= min_chars
        or "|" in txt
        or _RE_LISTA_MD.search(txt)
        or not (pergunta or "").strip()
    ):
        return txt
    sents = [s.strip() for s in _RE_SENTENCA.split(txt) if s.strip()]
    if len(sents) <= max_sentencas:
        return txt
    q_toks = {t.lower() for t in _RE_TOKEN_EXT.findall(pergunta)}
    if not q_toks:
        return txt
    obrigatorios = {0} | {i for i, s in enumerate(sents) if any(ch.isdigit() for ch in s)}
    if len(obrigatorios) >= max_sentencas:
        return txt
    scored = []
    for idx, s in enumerate(sents):
        if idx in obrigatorios:
            continue
        s_toks = {t.lower() for t in _RE_TOKEN_EXT.findall(s)}
        scored.append((len(q_toks & s_toks), -idx, idx))
    scored.sort(reverse=True)
    vagas = max(1, max_sentencas - len(obrigatorios))
    escolhidos = sorted(obrigatorios | {idx for _, _, idx in scored[:vagas]})
    return " ".join(sents[i] for i in escolhidos)


def build_context(hits: list[SearchHit],
                  limite_caracteres: int = ORCAMENTO_CARACTERES,
                  min_sobra_residual: int = MIN_SOBRA_RESIDUAL,
                  max_blocos: int | None = None,
                  adaptive_k_gap: float | None = None,
                  pergunta: str | None = None,
                  comprimir_extrativo: bool = False,
                  ) -> tuple[str, list[ContextBlock]]:
    """Monta o bloco de contexto e devolve também os blocos individuais,
    para a API poder exibir as fontes ao usuário.

    Usa estratégia ``pula``: quando um chunk não cabe no orçamento restante,
    tenta o próximo candidato e, em segunda passagem, preenche eventual sobra
    útil (``min_sobra_residual``) com o início do melhor chunk pulado
    terminando em frase completa.
    """
    blocos: list[ContextBlock] = []
    pulados: list[SearchHit] = []
    usados = 0
    candidatos = hits
    top1_ce = (
        candidatos[0].rerank_score
        if adaptive_k_gap is not None and candidatos and candidatos[0].rerank_score is not None
        else None
    )
    for h in candidatos:
        if max_blocos is not None and len(blocos) >= max_blocos:
            break
        if h.score < SCORE_MINIMO:
            continue
        if top1_ce is not None and len(blocos) >= 1 and h.rerank_score is not None:
            if top1_ce >= 3.0 and h.rerank_score < 0.0:
                break
            if (top1_ce - h.rerank_score) > adaptive_k_gap and not (len(blocos) == 1 and top1_ce < 6.0):
                break
        cit = formatar_citacao(h)
        # o contexto (guia > capitulo > secao) é prefixado no chunk porque
        # Contextual Retrieval; aqui repetimos a citação como cabeçalho para
        # o modelo conseguir citar e o usuário conseguir auditar
        corpo = h.corpo.strip()
        if comprimir_extrativo and pergunta:
            corpo = comprimir_trecho_extrativo(corpo, pergunta)
        # Numeração pela POSIÇÃO no contexto, não pelo índice em `hits`.
        # Se um hit do meio cai abaixo de SCORE_MINIMO, o índice deixaria um
        # buraco: o contexto teria [Fonte 1],[Fonte 3],... enquanto a lista
        # `fontes` da API reporta n=1,2,3. O modelo citaria "[Fonte 3]" e o
        # frontend mostraria o documento errado — falha de auditabilidade.
        numero = len(blocos) + 1
        bloco_texto = f"[Fonte {numero}] {cit}\n{corpo}"
        separador = 7 if blocos else 0
        if usados + separador + len(bloco_texto) > limite_caracteres:
            pulados.append(h)
            continue                     # pula e tenta o próximo
        blocos.append(ContextBlock(texto=bloco_texto, citacao=cit,
                                   chunk_id=h.chunk_id,
                                   pagina=h.pagina, trecho=corpo[:TRECHO_UI]))
        usados += separador + len(bloco_texto)

    # Segunda passagem: se o laço guloso terminou com espaço útil parado e
    # algum chunk foi pulado por tamanho, tenta preencher a sobra com o
    # primeiro pulado que oferecer pelo menos uma frase completa legível.
    # Não roda no `break` (legado) nem quando a sobra não paga um bloco.
    sobra = limite_caracteres - usados
    if (
        pulados
        and sobra >= min_sobra_residual
        and (max_blocos is None or len(blocos) < max_blocos)
    ):
        for h in pulados:
            cit = formatar_citacao(h)
            numero = len(blocos) + 1
            prefixo = f"[Fonte {numero}] {cit}\n"
            separador = 7 if blocos else 0
            espaco = sobra - separador - len(prefixo)
            if espaco < MIN_TRECHO_RESIDUAL:
                continue
            corpo = h.corpo.strip()
            if comprimir_extrativo and pergunta:
                corpo = comprimir_trecho_extrativo(corpo, pergunta)
            trecho = _fechar_na_frase(corpo, espaco)
            if trecho:
                bloco_texto = prefixo + trecho
                blocos.append(ContextBlock(texto=bloco_texto, citacao=cit,
                                           chunk_id=h.chunk_id,
                                           pagina=h.pagina,
                                           trecho=corpo[:TRECHO_UI]))
                usados += separador + len(bloco_texto)
                break

    if not blocos:
        return ("", [])
    contexto = "\n\n---\n\n".join(b.texto for b in blocos)
    return contexto, blocos


SEM_RESPOSTA = (
    "Não encontrei essa informação nos guias de vigilância disponíveis. "
    "O detalhamento solicitado não está no corpus; os guias cobrem definição "
    "de caso, notificação e manejo. Para dados numéricos locais, consulte o "
    "provedor analítico configurado."
)

INSTRUCOES = """Você é um assistente técnico de apoio à vigilância em saúde e epidemiologia do Brasil (SUS).
Responda SEMPRE em português do Brasil, com base EXCLUSIVAMENTE no contexto documental fornecido.

REGRAS:
- Fidelidade estrita: nunca invente número, dose, prazo, data, código (CID-10), critério ou agente etiológico, nem complete lacunas com conhecimento externo.
- Isolamento por agravo: responda apenas sobre o agravo ou tema perguntado; nunca misture critérios, sintomas, prazos ou condutas de outra doença presente no contexto.
- Abstenção segura: se o contexto não responder à pergunta ou trouxer apenas informações de outro agravo, inicie dizendo claramente que não encontrou essa informação nos documentos disponíveis.
- Rastreabilidade: cite apenas as fontes que sustentam a resposta usando [Fonte N]; nunca invente citações.
- Apoio informacional: apresente diretrizes oficiais de forma objetiva, sem substituir a avaliação clínica ou a conduta profissional.
- Formato: responda de forma direta e objetiva em Markdown limpo, sem LaTeX.
"""


def sanitizar_saida_latex(texto: str) -> str:
    """Limpa delimitadores LaTeX matemáticos e converte fórmulas médicas comuns.

    Converte $\\text{O}_2$ -> O2, $\\text{SpO}_2 \\le 94\\%$ -> SpO2 ≤ 94%,
    removendo artefatos gerados por LLMs com priors de fine-tuning em STEM.
    """
    if not texto or ("$" not in texto and "\\" not in texto):
        return texto
    t = re.sub(r"\\text\{([^}]+)\}", r"\1", texto)
    t = t.replace(r"\le", "≤").replace(r"\ge", "≥").replace(r"\pm", "±").replace(r"\times", "×")
    t = t.replace(r"\%", "%")
    t = re.sub(r"_\{?([0-9a-zA-Z]+)\}?", r"\1", t)
    t = re.sub(r"\$\$([^\$]+)\$\$", r"\1", t)
    t = re.sub(r"\$([^\$]+)\$", r"\1", t)
    t = t.replace("\\", "")
    return t

INSTRUCOES_QUOTE_BEFORE_ANSWER = (
    "\n- Ancoragem literal (Quote-Before-Answer): inicie citando um trecho curto "
    "literal do contexto no formato `Evidência: \"...\" [Fonte N]` e, em seguida, "
    "escreva `Resposta:` com a síntese objetiva."
)

GRAMATICA_QUOTE_BEFORE_ANSWER = (
    'root ::= "Evidência: \\"" quote "\\" [Fonte " [1-9] "]\\n\\nResposta: " answer\n'
    'quote ::= [^"\\n]{10,240}\n'
    'answer ::= [^\\x00]{10,1800}\n'
)

INSTRUCOES_CONCISA = """Você é um assistente técnico de apoio à vigilância em saúde e epidemiologia do Brasil (SUS).
Responda SEMPRE em português do Brasil, usando EXCLUSIVAMENTE os trechos fornecidos.

REGRAS:
- Nunca invente número, dose, prazo, data, código (CID-10) ou agente etiológico.
- Responda apenas sobre o agravo perguntado, sem misturar condutas ou critérios de outras doenças.
- Se a resposta não estiver nos trechos, inicie dizendo claramente que não encontrou nos documentos disponíveis.
- Cite apenas as fontes usadas com [Fonte N] e escreva de forma objetiva em Markdown limpo, sem LaTeX.
"""

# Restrição extra só para perguntas que usam um conceito fora do vocabulário do
# corpus (ver `retrieval.consulta_ancora`). O holdout não tem esses gatilhos e
# continua recebendo `INSTRUCOES` byte a byte; por isso a regra não pode ser
# global — medida em 2026-10-22, ela mudou 26/29 respostas do holdout.
INSTRUCOES_ANCORA = """

RESTRIÇÃO PARA ESTA PERGUNTA:
- Use apenas o contexto. Não acrescente mecanismo, justificativa ou detalhe
  que não esteja nele.
- Se o contexto não trouxer a justificativa pedida, diga que o guia não
  detalha em vez de completar com conhecimento externo.
- Quando o contexto trouxer prazo, janela ou condição temporal (por exemplo,
  "até cinco dias"), inclua o valor exato na resposta.
"""
