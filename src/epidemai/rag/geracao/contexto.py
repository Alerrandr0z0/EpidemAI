"""
Montagem de contexto documental para o LLM com citações posicionais e lastro.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from epidemai.rag.recuperacao.retriever import TRECHO_UI, SearchHit

SCORE_MINIMO = 1e-4
ORCAMENTO_CARACTERES = 4800
MIN_SOBRA_RESIDUAL = 250
MIN_TRECHO_RESIDUAL = 200
MIN_FRASE_RESIDUAL = 100

_FIM_DE_FRASE = re.compile(r"[.!?](?=\s|$)")
_ABREVIACAO = re.compile(r"\b(?:dr|dra|sr|sra|prof|profa|etc|ex|pág|nº)\.$", re.I)
_RE_SENTENCA = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9\-])")
_RE_TOKEN_EXT = re.compile(r"\w{3,}", re.UNICODE)
_RE_LISTA_MD = re.compile(r"(?:^|\n)\s*(?:[-•*]|\d+\.)\s+")
_RE_ESPACOS_HORIZ = re.compile(r"[ \t]{2,}")


def _normalizar_tabelas_markdown(texto: str) -> str:
    """Compacta padding excessivo em tabelas Markdown preservando células e separadores."""
    if "|" not in texto:
        return texto
    linhas_out: list[str] = []
    for linha in texto.splitlines():
        s = linha.strip()
        if s.startswith("|") and s.endswith("|") and s.count("|") >= 2:
            celulas = [c.strip() for c in s[1:-1].split("|")]
            if celulas and all(c and set(c) <= {"-", ":"} for c in celulas):
                linhas_out.append("| " + " | ".join("---" for _ in celulas) + " |")
            else:
                limpas = [_RE_ESPACOS_HORIZ.sub(" ", c) for c in celulas]
                linhas_out.append("| " + " | ".join(limpas) + " |")
        else:
            linhas_out.append(linha)
    return "\n".join(linhas_out)


@dataclass
class ContextBlock:
    texto: str
    citacao: str
    chunk_id: int
    selo: str = "DOCUMENTAL"
    pagina: int | None = None
    trecho: str = ""


def formatar_citacao(hit: SearchHit) -> str:
    partes = [p for p in (hit.guia, hit.capitulo, hit.titulo) if p]
    return " › ".join(partes) if partes else f"chunk {hit.chunk_id}"


def _fechar_na_frase(texto: str, limite: int) -> str:
    """Maior prefixo de ``texto`` (até ``limite``) que termina numa frase completa."""
    fim = 0
    for m in _FIM_DE_FRASE.finditer(texto):
        if m.end() > limite:
            break
        if m.group() == "." and _ABREVIACAO.search(texto[: m.end()]):
            continue
        fim = m.end()
    if fim < MIN_FRASE_RESIDUAL:
        return ""
    return texto[:fim].rstrip()


def comprimir_trecho_extrativo(
    corpo: str,
    pergunta: str,
    *,
    max_sentencas: int = 8,
    min_chars: int = 1200,
) -> str:
    """Seleciona sentenças mais relevantes para a pergunta em chunks longos de prosa."""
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


def build_context(
    hits: list[SearchHit],
    limite_caracteres: int = ORCAMENTO_CARACTERES,
    min_sobra_residual: int = MIN_SOBRA_RESIDUAL,
    max_blocos: int | None = None,
    pergunta: str | None = None,
    comprimir_extrativo: bool = False,
) -> tuple[str, list[ContextBlock]]:
    """Empacota blocos com estratégia ``pula`` e numeração posicional contígua."""
    blocos: list[ContextBlock] = []
    pulados: list[SearchHit] = []
    usados = 0

    for h in hits:
        if max_blocos is not None and len(blocos) >= max_blocos:
            break
        if h.score < SCORE_MINIMO:
            continue
        cit = formatar_citacao(h)
        corpo = _normalizar_tabelas_markdown(h.corpo.strip())
        if comprimir_extrativo and pergunta:
            corpo = comprimir_trecho_extrativo(corpo, pergunta)
        numero = len(blocos) + 1
        bloco_texto = f"[Fonte {numero}] {cit}\n{corpo}"
        separador = 7 if blocos else 0
        if usados + separador + len(bloco_texto) > limite_caracteres:
            pulados.append(h)
            continue
        blocos.append(
            ContextBlock(
                texto=bloco_texto,
                citacao=cit,
                chunk_id=h.chunk_id,
                pagina=h.pagina,
                trecho=corpo[:TRECHO_UI],
            )
        )
        usados += separador + len(bloco_texto)

    sobra = limite_caracteres - usados
    if pulados and sobra >= min_sobra_residual and (max_blocos is None or len(blocos) < max_blocos):
        for h in pulados:
            cit = formatar_citacao(h)
            numero = len(blocos) + 1
            prefixo = f"[Fonte {numero}] {cit}\n"
            separador = 7 if blocos else 0
            espaco = sobra - separador - len(prefixo)
            if espaco < MIN_TRECHO_RESIDUAL:
                continue
            corpo = _normalizar_tabelas_markdown(h.corpo.strip())
            if comprimir_extrativo and pergunta:
                corpo = comprimir_trecho_extrativo(corpo, pergunta)
            trecho = _fechar_na_frase(corpo, espaco)
            if trecho:
                bloco_texto = prefixo + trecho
                blocos.append(
                    ContextBlock(
                        texto=bloco_texto,
                        citacao=cit,
                        chunk_id=h.chunk_id,
                        pagina=h.pagina,
                        trecho=corpo[:TRECHO_UI],
                    )
                )
                usados += separador + len(bloco_texto)
                break

    if not blocos:
        return ("", [])
    return "\n\n---\n\n".join(b.texto for b in blocos), blocos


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

INSTRUCOES_ANCORA = """

RESTRIÇÃO PARA ESTA PERGUNTA:
- Use apenas o contexto. Não acrescente mecanismo, justificativa ou detalhe
  que não esteja nele.
- Se o contexto não trouxer a justificativa pedida, diga que o guia não
  detalha em vez de completar com conhecimento externo.
- Quando o contexto trouxer prazo, janela ou condição temporal (por exemplo,
  "até cinco dias"), inclua o valor exato na resposta.
"""


def sanitizar_saida_latex(texto: str) -> str:
    """Limpa delimitadores LaTeX matemáticos e converte fórmulas médicas comuns."""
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
