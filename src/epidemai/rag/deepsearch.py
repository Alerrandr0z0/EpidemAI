"""
DEEPSEARCH — recuperação na WEB, não mais no corpus
===================================================
Fatia §78 (pré-registro §77 em docs/PENDENCIAS.md). O agente aqui não é o
modelo: é o pipeline determinístico abaixo. O LLM fica só no papel que o
holdout valida (sintetizar com lastro num contexto fornecido); as decisões de
"o que abrir" e "o que entra no prompt" são código.

Pipeline por pergunta:

  SearXNG (JSON) → top-N resultados → fetch (HTML bs4 OU PDF pdftotext) →
  extração → chunking com `_fatiar_web` (fatias de frase ≤ 2.300, §83) →
  BM25 em memória (`lexical.BM25Lexical`, parâmetros de produção) →
  rerank CE (o MESMO unicamp mMiniLM-L6-v2-pt-v2, janela de produção) →
  top-K → empacotamento guloso "pula" até o orçamento (numeração POSICIONAL,
  mesmo contrato de `context.build_context`) → prompt na mesma forma de
  `montar_mensagens` com `INSTRUCOES_WEB` → resposta → guard + recusa.

O que NÃO entra no prompt: a marcação de autoridade. A whitelist rotula a
fonte na resposta (`fontes[].autoridade`) — decisão de exibição, não de
ranking; injetá-la no prompt é variável nova que a sonda não mediu.

Contrato do payload (aditivo sobre `/perguntar`):

    selo ......... "WEB" | "SEM_RESPOSTA"  (recusa vira SEM_RESPOSTA, igual)
    fontes[] ..... {n, citacao, pagina: null, trecho, url, dominio,
                    autoridade}            — `pagina` nunca existe na web;
                    o front já omite "p. N" quando null
    guard ........ veredito do CitationGuard sobre o contexto web

Diferença honesta do caminho do corpus: não há página de PDF nem hierarquia
de seção — a citacao é "Título — domínio". Quando a fonte é autoridade
(`who.int`, `gov.br`, `scielo.*`...), `autoridade=True` para o front marcar.
"""
from __future__ import annotations

import ipaddress
import logging
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from epidemai.core.config import Settings, settings
from .contratos import ClienteLLMProtocol
from .geracao.contexto import ORCAMENTO_CARACTERES, sanitizar_saida_latex
from .geracao.guard import CitationGuard, GuardVerdict
from .geracao.llm_client import LlmClient, LlmIndisponivel, montar_mensagens
from .geracao.recusa import eh_recusa
from .recuperacao import reranker
from .recuperacao.lexical import BM25Lexical, STOPWORDS, sem_acento, tokenizar
from .recuperacao.retriever import TRECHO_UI

log = logging.getLogger(__name__)


class BuscaIndisponivel(RuntimeError):
    """SearXNG fora do ar ou não configurado — dependência de serviço, como
    o LLM é. Não herda de LlmIndisponivel: quem trata sabe responder
    diferente (503 vs 502)."""


class PrazoDeepsearchExcedido(TimeoutError):
    """Orçamento de tempo da requisição de deepsearch esgotado."""


class DeepsearchOcupado(RuntimeError):
    """Limite de requisições concorrentes do deepsearch atingido."""


def _tempo_restante(deadline: float | None, limite: float) -> float:
    if deadline is None:
        return limite
    restante = deadline - time.monotonic()
    if restante <= 0:
        raise PrazoDeepsearchExcedido("prazo total do deepsearch excedido")
    return min(restante, limite)

# --- constantes de fetch (medidas são as da sonda; mudar requer medir) -----
MAX_HTML_BYTES = 3_000_000
PDF_MAX_CHARS = 200_000
# §87: teto de timeout no fetch reduzido de 20s para 7s (medida empírica:
# 100% das 96 páginas úteis completam em ≤ 6.0s; elimina cauda de servidores travados).
FETCH_TIMEOUT_S = 7.0
UA = "Mozilla/5.0 (X11; Linux x86_64) EpidemAI/0.1 deepsearch"

# §77.3 — authorities whitelist. `scielo.` casará qualquer TLD nacional.
WHITELIST = (
    "who.int", "paho.org", "cdc.gov", "ecdc.europa.eu", "gov.br",
    "fiocruz.br", "bvsalud.org", "scielo.", "promedmail.org",
    "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
)

# §77.4: INSTRUCOES de produção com DUAS emendas marcadas (fonte = busca na
# web; saem as regras de sigla do corpus: SRAG/SE/letalidade). O resto é a
# mesma disciplina: PT-BR, sem inventar, dizer que não achou, citar [Fonte N].
INSTRUCOES_WEB = """Você é o assistente de vigilância epidemiológica do Brasil.
Responda SEMPRE em português do Brasil, com base EXCLUSIVAMENTE no contexto fornecido,
que são trechos de páginas da web recuperados por uma busca.

REGRAS:
- Nunca invente número, data, código ou nome de agente etiológico.
- Se o contexto não responder à pergunta, diga que não encontrou.
- Cite a fonte no final: [Fonte N].
- O objetivo é RESPONDER com lastro. Se o contexto traz o dado pedido, mas
para um ANO diferente do pedido, responda com o ano correto: comece com o
dado ('O dado mais recente é de 2024: ...') e note que o ano pedido ainda
não está disponível. Só diga que não encontrou quando o TEMA não existir.
"""

# Emenda §80 (evidência, não vai ao prompt): na pergunta "mortalidade
# infantil em 2026?" o contexto tinha 12,6/2024 com citação e a resposta
# crua começava com "Não encontrei" — o detector de recusa (pós-hoc,
# ancorado na frase inicial) descartava o dado com citação. Medido no
# MESMO contexto: base 2/2 recusa descartando o número; emenda 3/3
# respondendo "O dado mais recente é de 2024: ...". Controles: influenza
# responde nas duas; tema inexistente continua recusando. O dado MAIS
# RECENTE nas fontes web é tipicamente 1-2 anos defasado (SIM/SUS); a web
# pública "de hoje" não tem o dado do ano corrente — forçar recusa por
# isso é jogar fora a resposta útil.


def autoridade(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    for d in WHITELIST:
        if d.endswith("."):
            if host.startswith(d) or f".{d}" in host:
                return True
        elif host == d or host.endswith(f".{d}"):
            return True
    return False


_MAX_REDIRECTS_FETCH = 5
_REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})


def _validar_url_publica(url: str) -> tuple[bool, str]:
    """Valida URL sem DNS: aceita apenas HTTP(S) e bloqueia hosts internos/IPs privados."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, "esquema de URL não permitido"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "host ausente na URL"
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return False, "host interno bloqueado"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True, ""
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False, "IP interno bloqueado"
    return True, ""


@dataclass
class ResultadoWeb:
    url: str
    titulo: str
    resumo: str = ""


@dataclass
class PaginaWeb:
    url: str
    titulo: str
    escrito: int = 0            # chars úteis extraídos
    skip: str = ""              # motivo quando não rendeu (http, pdf ilegível…)
    autoridade: bool = False
    chunks: list[str] = field(default_factory=list)

    def como_dict(self) -> dict:
        from urllib.parse import urlparse as _u
        return {"url": self.url, "titulo": self.titulo, "escrito": self.escrito,
                "skip": self.skip, "dominio": _u(self.url).netloc,
                "autoridade": self.autoridade, "chunks": len(self.chunks)}


@dataclass
class BlocoFonte:
    n: int
    titulo: str
    url: str
    texto: str

    def citacao(self) -> str:
        return f"{self.titulo} — {urlparse(self.url).netloc}"

    def como_dict(self) -> dict:
        # Contrato aditivo sobre /perguntar: pagina SEMPRE null na web; url e
        # autoridade são os campos novos. O front não pagado não quebra.
        return {"n": self.n, "citacao": self.citacao(), "pagina": None,
                "url": self.url, "dominio": urlparse(self.url).netloc,
                "autoridade": autoridade(self.url),
                "trecho": self.texto[:TRECHO_UI]}


# ---------------------------------------------------------------- fetch ----

def _pdf_texto(dados: bytes, *, deadline: float | None = None) -> str:
    """pdftotext já é dependência do projeto (SIVEP, `indexar.py`); zero nova
    instalação. `-l 60` limita a páginas — o PDF de boletim tem sumário de
    centenas de páginas não relevantes."""
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(dados)
        tmp.flush()
        r = subprocess.run(["pdftotext", "-layout", "-l", "60", tmp.name, "-"],
                           capture_output=True, check=False,
                           timeout=_tempo_restante(deadline, 60))
    return (r.stdout or b"").decode("utf-8", errors="replace")


def _texto_bs4(html: str) -> str:
    """Largest text block (o mesmo heurístico da sonda §77.2): article/main,
    senão o <div> com mais texto, senão tudo. É heurístico e está por
    atravessar páginas reais — os spans de cookiebanner já saem."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "aside", "nav", "footer",
                     "header", "form", "iframe", "svg", "button", "select"]):
        tag.decompose()
    nucleo = soup.find("article") or soup.find("main")
    if nucleo is None or len(nucleo.get_text(" ") or "") < 500:
        candidatos = soup.find_all("div", recursive=True)
        if candidatos:
            nucleo = max(candidatos,
                         key=lambda d: len(d.get_text(" ") or ""))
    texto = nucleo.get_text(" ") if nucleo is not None else ""
    return re.sub(r"\s+", " ", texto or "").strip()


def fetch(url: str, *, deadline: float | None = None) -> tuple[bool, str, str]:
    """(ok, corpo, motivo). PDF vira texto (`__PDF__` prefixado)."""
    try:
        atual = url
        for _ in range(_MAX_REDIRECTS_FETCH + 1):
            ok_url, motivo_url = _validar_url_publica(atual)
            if not ok_url:
                return False, "", motivo_url
            limite_fetch = time.monotonic() + _tempo_restante(deadline, FETCH_TIMEOUT_S)
            with httpx.stream("GET", atual, headers={"User-Agent": UA},
                              timeout=_tempo_restante(deadline, FETCH_TIMEOUT_S),
                              follow_redirects=False) as r:
                if r.status_code in _REDIRECT_STATUS:
                    destino = r.headers.get("location")
                    if not destino:
                        return False, "", f"http {r.status_code}"
                    atual = urljoin(atual, destino)
                    continue
                if r.status_code != 200:
                    return False, "", f"http {r.status_code}"
                ctype = r.headers.get("content-type", "")
                encoding = r.encoding or "utf-8"
                partes = []
                tamanho = 0
                for parte in r.iter_bytes(chunk_size=65536):
                    if time.monotonic() >= limite_fetch:
                        return False, "", "prazo de download excedido"
                    tamanho += len(parte)
                    if tamanho > MAX_HTML_BYTES:
                        return False, "", "conteúdo excede limite"
                    partes.append(parte)
                corpo_b = b"".join(partes)
            break
        else:
            return False, "", "muitos redirecionamentos"
        if "pdf" in ctype or corpo_b[:5] == b"%PDF-":
            pdf = _pdf_texto(corpo_b, deadline=deadline)[:PDF_MAX_CHARS]
            if len(pdf.strip()) < 200:
                return False, "", "pdf ilegível"
            return True, "__PDF__" + pdf, ""
        return True, corpo_b.decode(encoding, errors="replace"), ""
    except Exception as e:  # noqa: BLE001 — falha de rede é skip registrado
        return False, "", type(e).__name__


def coletar_fontes(resultado: ResultadoWeb, *, deadline: float | None = None) -> PaginaWeb:
    p = PaginaWeb(url=resultado.url, titulo=resultado.titulo[:160],
                  autoridade=autoridade(resultado.url))
    ok, corpo, motivo = fetch(resultado.url, deadline=deadline)
    if not ok:
        p.skip = motivo
        return p
    if corpo.startswith("__PDF__"):
        texto = re.sub(r"\s+", " ", corpo[7:]).strip()
    else:
        texto = _texto_bs4(corpo)
    p.escrito = len(texto)
    if len(texto) < 200:
        p.skip = "texto curto demais"
        return p
    p.chunks = _fatiar_web(texto[:26_000])
    return p


# §87: fatias densas de ~800 chars (em vez de 2300):
# 1) Elimina truncamento cego no CE (janela 512 tokens ≈ 1500 chars).
# 2) CE 3x mais rápido (atenção quadrática sobre 180 tokens em vez de 512).
# 3) Contexto empacota 5–6 blocos de 4–5 domínios distintos em 4600 chars (em vez de 2).
LIMITE_CHUNK_WEB = 800


def _fatiar_web(texto: str, limite: int = LIMITE_CHUNK_WEB) -> list[str]:
    """Fatias web de ≤ `limite` chars, cortando em FRASE (§83).

    Causa raiz do diagnóstico §83.1: o `fatiar` do corpus parte por
    unidade de `\n` (linhas/tabelas do Docling), mas o `_texto_bs4`
    devolve o texto corrido numa ÚNICA linha — unidades de 7k-26k chars
    nunca eram partidas, `empacotar` pulava TODAS (nenhuma cabia no
    orçamento de 4600) e a rodada terminava `blocos=0` com páginas
    perfeitas na mão ("sem match lexical", motivo falso). Com fatias de
    frase: cabem no orçamento e o CE ranqueia PARÁGRAFO, não página.
    """
    frases = [f for f in re.split(r"(?<=[.!?:]) ", texto) if f.strip()]
    chunks: list[str] = []
    atual = ""
    for frase in frases:
        frase = frase.strip()
        # frase maior que o limite inteiro: partida em palavras
        while len(frase) > limite:
            corte = frase.rfind(" ", 0, limite)
            corte = corte if corte > limite // 3 else limite
            chunks.append(frase[:corte].strip())
            frase = frase[corte + 1:].strip()
        if atual and len(atual) + len(frase) + 1 > limite:
            chunks.append(atual)
            atual = ""
        atual = f"{atual} {frase}".strip()
    if atual:
        chunks.append(atual)
    return chunks


# ---------------------------------------------------------- pool + CE -----

def _ajusta_scores(pool: list[int], scores: list[float],
                   paginas: dict[int, PaginaWeb] | None,
                   bonus: float) -> list[float]:
    """Bônus de autoridade na seleção pós-CE (§77, decisão de produto).

    ADITIVO ao logit do CE. Default 0.0 — só liga com A/B medido, como todo
    knob deste projeto. `paginas=None` ou `bonus=0` devolve os scores intactos."""
    if not paginas or not bonus:
        return scores
    return [s + (bonus if paginas[c].autoridade else 0.0)
            for c, s in zip(pool, scores)]


class _Reranker:
    """Cross-encoder de produção, delegado ao cache compartilhado por processo."""
    _ce = None

    def __init__(self, cfg: Settings):
        self.cfg = cfg

    def _modelo(self):
        if self.cfg.rerank_engine == "openvino":
            return reranker.obter_openvino_reranker_compartilhado(self.cfg)
        return reranker.obter_cross_encoder_compartilhado(
            self.cfg.cross_encoder_model,
            trust_remote=self.cfg.rerank_trust_remote,
            max_length=self.cfg.rerank_max_length,
            dtype=self.cfg.rerank_dtype,
            torch_threads=self.cfg.torch_threads,
        )

    def rerank(self, pergunta: str, pool: list[int],
               textos: dict[int, str],
               paginas: dict[int, PaginaWeb] | None = None,
               bonus_autoridade: float = 0.0) -> tuple[list[int], list[float]]:
        ce = self._modelo()
        pares = [(pergunta, textos[c]) for c in pool]
        if hasattr(ce, "pontuar"):
            scores = ce.pontuar(pares)
        else:
            scores = ce.predict(pares, batch_size=self.cfg.rerank_batch, show_progress_bar=False)
        final = _ajusta_scores(pool, [float(s) for s in scores], paginas,
                               bonus_autoridade)
        possiveis = [i for i, _ in sorted(enumerate(final), key=lambda t: -t[1])]
        return ([pool[i] for i in possiveis], [round(final[i], 3)
                                               for i in possiveis])


# ---------------------------------------------------------- empacotar ---

def empacotar(ordem: list[int], textos: dict[int, str],
              paginas: dict[int, PaginaWeb],
              orcamento: int = ORCAMENTO_CARACTERES,
              ) -> tuple[str, list[BlocoFonte]]:
    """Guloso "pula" até o orçamento (§54.7), numeração POSICIONAL: o número
    só é consumido quando o bloco entra no contexto (bug §77.1)."""
    blocos: list[BlocoFonte] = []
    usados = 0
    for cid in ordem:
        pag = paginas[cid]
        n = len(blocos) + 1
        prefixo = f"[Fonte {n}] {pag.titulo} — {urlparse(pag.url).netloc}\n"
        corpo = textos[cid].strip()
        separador = 7 if blocos else 0
        tamanho = len(prefixo) + len(corpo)
        if usados + separador + tamanho > orcamento:
            continue
        blocos.append(BlocoFonte(n=n, titulo=pag.titulo, url=pag.url,
                                 texto=corpo))
        usados += separador + tamanho
    contexto = "\n\n---\n\n".join(
        f"[Fonte {b.n}] {b.titulo} — {urlparse(b.url).netloc}\n"
        f"{b.texto}" for b in blocos)
    return contexto, blocos


# ------------------------------------------------------------ serviço ----

MENSAGEM_SEM_RESPOSTA = (
    "Não encontrei essa informação nas fontes da web pesquisadas. "
    "A busca não trouxe trechos suficientes para responder com lastro; "
    "refine a pergunta ou tente novamente.")

MOTIVO_MOTOR_VAZIO = "o motor de busca não devolveu resultados"

# §85: o motor pode voltar vazio por duas causas distintas — motores
# públicos caídos (transitório, "aguarde") ou termos sem match (repetir
# NUNCA recupera; a saída é reformular). Medida §85.1: o campo
# `unresponsive_engines` fica populado MESMO com motores servindo
# (brave/duckduckgo/wikipedia fora o dia todo, google/bing cobrem) —
# inútil como discriminador. A sonda resolve: uma consulta de domínio
# garantido; se ela também volta vazia, os motores estão caídos de
# verdade; se ela acha, o vazio foi "no match". Sem LLM no meio.
CONSULTA_SONDA_MOTOR = "dengue sintomas"

MOTIVO_NO_MATCH = (
    "os termos da pergunta não bateram com resultados do motor")
MENSAGEM_NO_MATCH = (
    "Não encontramos páginas na web com os termos desta pergunta "
    "(a busca voltou vazia para eles). Tente reformular com nomes "
    "mais comuns ou menos restrições.")

# Tokens de PREGUNTA (quantos/onde/quais...) que não descrevem conteúdo
# nenhum: saem do relato de termos ausentes (§81, o "fora" poluía com
# 'quantos','ocorreram') e das relaxações de busca (§85: prefixo de
# tokens de conteúdo, senão "quantos casos ocorreram..." vira consulta).
# Local ao deepsearch — a STOPWORDS do BM25 fica intocada (holdout).
_QW_RELATO = frozenset(sem_acento(w) for w in (
    "quantos", "quantas", "quanto", "quanta", "quantidade",
    "qual", "quais", "quem", "onde", "quando",
    "ocorreram", "ocorrido", "houve", "notificados", "notificado",
    "informe", "diga", "existe", "existem",))


def _tokens_conteudo(texto: str) -> list[str]:
    """Tokens do BM25 que descrevem conteúdo (sem stopwords nem perguntas)."""
    toks = tokenizar([texto], com_stem=False, com_ids=False)[0]
    return [t for t in toks
            if sem_acento(t) not in STOPWORDS and sem_acento(t) not in _QW_RELATO]


def _relaxacoes(texto_busca: str) -> list[str]:
    """§85: consultas relaxadas determinísticas — prefixo k=4 e k=3 dos
    tokens de conteúdo, dedupe, sem repetir a consulta cheia."""
    toks = _tokens_conteudo(texto_busca)
    cands: list[str] = []
    for k in (4, 3):
        if len(toks) > k:
            cand = " ".join(toks[:k])
            if cand and cand not in cands:
                cands.append(cand)
    return cands


def _termos_da_pergunta(pergunta: str,
                        paginas: list[PaginaWeb]) -> tuple[list[str],
                                                           list[str]]:
    """(fora, presente) — tokenização do BM25 filtrada a tokens de
    conteúdo (§85): o relato das palavras-carga da pergunta que apareceram
    ou não em ALGUM trecho lido. É a dica de reformulação mais honesta
    que o funil tem: mostra ONDE o vocabulário do usuário e o das fontes
    se separam — sem 'quantos'/'onde' no meio (não são conteúdo)."""
    if not pergunta or not paginas:
        return [], []
    corpus = [c for p in paginas for c in p.chunks]
    if not corpus:
        return [], []
    # §85: relato por tokens de CONTEÚDO — stopwords e palavras de
    # pergunta ('quantos','ocorreram') não descrevem o distanciamento
    # vocabular entre usuário e fontes; só atrapalham a leitura.
    toks = _tokens_conteudo(pergunta)
    corpus_toks = {
        t for doc in tokenizar(corpus, com_stem=False, com_ids=False) for t in doc
    }
    fora = [t for t in toks if t not in corpus_toks]
    presente = [t for t in toks if t in corpus_toks]
    return fora, presente


def _fontes_relacionadas(paginas: list[PaginaWeb],
                         blocos: list[BlocoFonte] | None = None,
                         maximo: int = 3) -> list[dict]:
    """Páginas com texto que o modelo NÃO viu — dicas concretas de
    reformulação (o título é lastro: a página foi lida mesmo)."""
    urls_bloco = {b.url for b in blocos} if blocos else set()
    rel: list[dict] = []
    for p in paginas:
        if p.url in urls_bloco or not p.chunks:
            continue
        rel.append({"titulo": p.titulo, "dominio": urlparse(p.url).netloc,
                    "url": p.url})
        if len(rel) >= maximo:
            break
    return rel


def _payload_sem_resposta(motivo: str, passos: dict,
                          paginas: list[PaginaWeb],
                          blocos: list[BlocoFonte] | None = None,
                          pergunta: str = "") -> dict:
    """SEM_RESPOSTA com feedback DETERMINÍSTICO (§81/§81.2): o funil relata
    o que consumiu — páginas lidas, trecho mostrado ao modelo, motor
    indisponível, termos da pergunta ausentes — sem LLM no meio e sem
    número nenhum (não há lastro numa recusa).

    O campo `feedback` é aditivo: quem não o conhece continua recebendo
    `resposta`/`selo`/`fontes`/`guard` como antes.
    """
    resposta = MENSAGEM_SEM_RESPOSTA
    if passos.get("resultados", 0) == 0:
        if passos.get("motor_sonda") != "sem_match":
            # §85: sonda de controle VÁZIA — os motores públicos caíram de
            # verdade (transitório). "Aguarde" é conselho correto aqui.
            motivo = MOTIVO_MOTOR_VAZIO
            resposta = ("O serviço de busca na web não respondeu nesta "
                        "rodada (nenhum resultado do motor; "
                        "indisponibilidade transitória). Aguarde alguns "
                        "instantes e tente novamente.")
            feedback = {"mensagem": resposta, "dominios": [],
                        "fontes_relacionadas": []}
        else:
            # §85: sonda achou → motor vivo, o vazio foi "no match":
            # repetir não recupera; o conselho correto é reformular.
            motivo = MOTIVO_NO_MATCH
            resposta = MENSAGEM_NO_MATCH
            feedback = {"mensagem": resposta, "dominios": [],
                        "fontes_relacionadas": []}
    elif blocos or paginas:
        obs: list[str] = []
        dominios = sorted({urlparse(p.url).netloc for p in paginas})[:5]
        if blocos:
            dominios = sorted({urlparse(b.url).netloc for b in blocos})
            obs.append(
                f"A busca leu {passos.get('paginas', len(paginas))} páginas "
                "e o trecho apresentado ao modelo tratava de "
                f"\"{blocos[0].titulo}\" ({', '.join(dominios)})")
        else:
            obs.append(
                f"A busca leu {len(paginas)} páginas "
                f"({', '.join(dominios)}), mas nenhum trecho trouxe relação "
                "com os termos da pergunta")
        fora, presente = _termos_da_pergunta(pergunta, paginas)
        if fora:
            lista = ", ".join(f"'{t}'" for t in fora[:4])
            obs.append(f"termo(s) {lista} não apareceram em nenhuma "
                       "página lida")
            if presente:
                obs.append(f"'{presente[-1]}' apareceu")
        mensagem = ". ".join(obs) + (". Reformule a pergunta citando a "
                                     "fonte ou o que busca, com mais "
                                     "detalhe.")
        feedback = {"mensagem": mensagem, "dominios": dominios,
                    "fontes_relacionadas":
                        _fontes_relacionadas(paginas, blocos)}
    else:
        feedback = {"mensagem": "", "dominios": [],
                    "fontes_relacionadas": []}
    return {"resposta": resposta,
            "selo": "SEM_RESPOSTA",
            "fontes": [],
            "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
            "feedback": feedback,
            "paginas": [p.como_dict() for p in paginas],
            "passos": passos, "motivo": motivo}


def _payload_web(resposta: str, blocos: list[BlocoFonte],
                 guard: GuardVerdict, passos: dict,
                 paginas: list[PaginaWeb],
                 selo: str = "WEB") -> dict:
    return {"resposta": resposta, "selo": selo,
            "fontes": [b.como_dict() for b in blocos],
            "guard": guard.como_dict(),
            "paginas": [p.como_dict() for p in paginas],
            "passos": passos}


def _recusa_com_dado(texto: str, n_blocos: int) -> bool:
    """Recusa COM conteúdo: citação válida para os blocos do contexto e
    algum número no texto.

    Emenda §80.1: quando o modelo recusa o formato da pergunta ("não há
    dado de 2026") mas traz o dado vizinho com citação ("o mais recente é
    12,6/2024 [Fonte 1]"), trocar tudo pelo texto canônico de
    SEM_RESPOSTA é jogar fora uma resposta com lastro medido. A
    combinação citação válida + guard aprovado garante que o número da
    resposta existe no contexto — é a MESMA regra de parada da sonda §77.
    Só o caminho web; o corpus não consulta esta função.
    """
    if not texto or n_blocos <= 0:
        return False
    citacoes = re.findall(r"\[Fonte\s*(\d+)\]", texto)
    if not any(1 <= int(c) <= n_blocos for c in citacoes):
        return False
    # O "1" de "[Fonte 1]" não é dado: o número precisa existir FORA das
    # citações (lição do próprio rodar os testes).
    fora = re.sub(r"\[Fonte\s*\d+\]", "", texto)
    return bool(re.search(r"\d", fora))


class DeepsearchService:
    """Busca na web e resposta idêntica ao contrato do guard.

    Index DB **não** é dependência — o corpus RAG não entra aqui; a
    dependência real é o SearXNG, e a verificação é `disponivel`."""

    def __init__(self, cfg: Settings | None = None, llm: ClienteLLMProtocol | None = None):
        self.cfg = cfg or settings
        self.llm: ClienteLLMProtocol = llm if llm is not None else LlmClient(self.cfg)
        self.reranker = _Reranker(self.cfg)
        self._admissao = threading.BoundedSemaphore(1)

    def disponivel(self, timeout: float = 2.0) -> tuple[bool, str]:
        if not self.cfg.searxng_url:
            return False, "EPIDEMAI_SEARXNG não configurado"
        try:
            # SearXNG desta imagem não expõe /health; a raiz (200) responde
            # sem tocar nos motores de busca — probe barato de processo vivo.
            r = httpx.get(self.cfg.searxng_url + "/", timeout=timeout)
            return r.status_code == 200, "" if r.status_code == 200 \
                else f"SearXNG respondeu {r.status_code}"
        except Exception as e:  # noqa: BLE001
            return False, f"SearXNG inacessível: {type(e).__name__}"

    def _buscar(self, consulta: str, *, deadline: float | None = None) -> tuple[list[ResultadoWeb], float]:
        t0 = time.perf_counter()
        r = httpx.get(f"{self.cfg.searxng_url}/search",
                      params={"q": consulta, "format": "json"},
                      headers={"User-Agent": UA}, timeout=_tempo_restante(deadline, 30))
        r.raise_for_status()
        res = [ResultadoWeb(url=x.get("url") or "", titulo=x.get("title") or "",
                            resumo=x.get("content") or "")
               for x in (r.json().get("results") or [])
               if (x.get("url") or "").startswith("http")]
        res = res[: self.cfg.deepsearch_top]
        return res, time.perf_counter() - t0

    def _monta_contexto(self, pergunta: str, consulta: str, passos: dict, *, deadline: float | None = None):
        """(paginas, contexto, blocos) — rota JSON (sem passos progressivos)."""
        resultados = self._fase_busca(consulta, passos, deadline=deadline)
        return self._fase_leitura(resultados, pergunta, consulta, passos, deadline=deadline)

    def _fase_busca(self, consulta: str, passos: dict, *,
                    deadline: float | None = None) -> list[ResultadoWeb]:
        """Fase 1: o motor responde (1–3 s) — o `passo` progressivo §84 sai
        logo após, antes do fetch dominante.

        §85: no vazio, classificação sem LLM — relaxação (prefixos 4→3 dos
        tokens de conteúdo) e, se nada recuperar, sonda de controle
        (CONSULTA_SONDA_MOTOR): sonda acha → "sem match" (conselho de
        reformulação); sonda vazia → motores caídos ("aguarde"), a única
        recuperação real é esperar."""
        t0 = time.perf_counter()
        _tempo_restante(deadline, 30)
        resultados, t_busca = (self._buscar(consulta, deadline=deadline)
                               if deadline is not None else self._buscar(consulta))
        if not resultados:
            resultados = self._relaxar_busca(consulta, passos, deadline=deadline)
        passos["busca"] = round(time.perf_counter() - t0, 2)
        passos["resultados"] = len(resultados)
        return resultados

    def _relaxar_busca(self, consulta: str, passos: dict, *,
                       deadline: float | None = None) -> list[ResultadoWeb]:
        """§85.2: vazio do motor → tenta relaxações; se nada, sonda."""
        for k, cand in enumerate(_relaxacoes(consulta), 1):
            _tempo_restante(deadline, 30)
            res, _ = (self._buscar(cand, deadline=deadline)
                      if deadline is not None else self._buscar(cand))
            if res:
                passos["motor_relaxada"] = k
                passos["consulta_relaxada"] = cand
                return res
        _tempo_restante(deadline, 30)
        res, _ = (self._buscar(CONSULTA_SONDA_MOTOR, deadline=deadline)
                  if deadline is not None else self._buscar(CONSULTA_SONDA_MOTOR))
        passos["motor_sonda"] = "sem_match" if res else "vazio"
        return []

    def _fase_leitura(self, resultados: list[ResultadoWeb], pergunta: str,
                      consulta: str, passos: dict, *, deadline: float | None = None):
        """Fase 2: fetch → pool BM25 → CE → empacotar (§54.7/§83)."""
        t0 = time.perf_counter()
        # Fetch PARALELO (§82): o sequencial era o maior custo do funil
        # (9–19 s típicos, 37–74 s nas rodadas ruins), mas o número de
        # páginas NÃO diminui — o top-8 já custou respostas na sonda por
        # loteria do motor (§77: 2 recusas explicadas). Mesmas 12 páginas,
        # 6 por vez; ordem preservada; erro de página vira skip como antes.
        _tempo_restante(deadline, 600)
        with ThreadPoolExecutor(max_workers=6) as ex:
            pags = list(ex.map(lambda r: coletar_fontes(r, deadline=deadline), resultados))
        _tempo_restante(deadline, 600)
        passos["fetch"] = round(time.perf_counter() - t0, 2)
        passos["paginas"] = len(pags)
        uteis = [p for p in pags if p.chunks]

        docs, meta, pid = [], {}, 0
        for p in uteis:
            for c in p.chunks:
                docs.append((pid, c))
                meta[pid] = p
                pid += 1
        t0 = time.perf_counter()
        pool: list[int] = []
        if docs:
            bm25 = BM25Lexical()
            bm25.indexar(docs)
            pool = [c for c, s in bm25.buscar(consulta,
                                              self.cfg.deepsearch_top_pool)]
        passos["pool"] = len(pool)
        ordem, scores = [], []
        textos_por_id = dict(docs)
        if pool:
            _tempo_restante(deadline, 600)
            ordem, scores = self.reranker.rerank(
                pergunta, pool, textos_por_id, paginas=meta,
                bonus_autoridade=self.cfg.deepsearch_bonus_autoridade)
            ordem = ordem[: self.cfg.deepsearch_top_contexto]
            _tempo_restante(deadline, 600)
        passos["pool_ce"] = round(time.perf_counter() - t0, 2)
        passos["blocos"] = None          # preenchido após o empacotamento
        contexto, blocos = empacotar(ordem, textos_por_id, meta)
        passos["blocos"] = len(blocos)
        return pags, contexto, blocos

    def pesquisar(self, pergunta: str, instructions: str = INSTRUCOES_WEB, *,
                  deadline: float | None = None) -> dict:
        if not self._admissao.acquire(blocking=False):
            raise DeepsearchOcupado("deepsearch ocupado")
        try:
            return self._pesquisar(pergunta, instructions, deadline=deadline)
        finally:
            self._admissao.release()

    def _pesquisar(self, pergunta: str, instructions: str = INSTRUCOES_WEB, *,
                   deadline: float | None = None) -> dict:
        if deadline is None:
            deadline = time.monotonic() + self.cfg.deepsearch_timeout
            ok, motivo = self.disponivel(timeout=_tempo_restante(deadline, 2.0))
            if not ok:
                raise BuscaIndisponivel(motivo)
        passos: dict = {}
        pags, contexto, blocos = self._monta_contexto(pergunta, pergunta, passos, deadline=deadline)
        if not blocos:
            return _payload_sem_resposta("sem match lexical na web",
                                         passos, pags, pergunta=pergunta)
        msgs = montar_mensagens(pergunta, contexto, [], instructions, n_historico=0)
        _tempo_restante(deadline, 600)
        resposta = sanitizar_saida_latex(self.llm.chat(msgs, deadline=deadline))
        if eh_recusa(resposta):
            guard = CitationGuard(contexto).verificar(resposta)
            if _recusa_com_dado(resposta, len(blocos)):
                # recusa com lastro: mantém o texto cru com selo PARCIAL —
                # o guard VIAJA, não apaga (§49); eco de ano da pergunta
                # (§77.7) aparece como aviso, não como recusa canônica.
                return _payload_web(resposta, blocos, guard, passos, pags,
                                    selo="PARCIAL")
            return _payload_sem_resposta(
                "o modelo recusou, sem dado citado no texto", passos, pags,
                blocos=blocos, pergunta=pergunta)
        guard = CitationGuard(contexto).verificar(resposta)
        return _payload_web(resposta, blocos, guard, passos, pags)

    def pesquisar_stream(self, pergunta: str,
                         instructions: str = INSTRUCOES_WEB, *,
                         deadline: float | None = None):
        if not self._admissao.acquire(blocking=False):
            raise DeepsearchOcupado("deepsearch ocupado")
        try:
            yield from self._pesquisar_stream(pergunta, instructions, deadline=deadline)
        finally:
            self._admissao.release()

    def _pesquisar_stream(self, pergunta: str,
                          instructions: str = INSTRUCOES_WEB, *,
                          deadline: float | None = None):
        """Mesmo protocolo de `/perguntar-stream` (inicio/delta/aviso_guard/fim)
        mais os eventos `passo`: um CEDO (§84, direto após a busca, antes do
        fetch que domina a espera) e um completo antes do `inicio`."""
        if deadline is None:
            deadline = time.monotonic() + self.cfg.deepsearch_timeout
            ok, motivo = self.disponivel(timeout=_tempo_restante(deadline, 2.0))
            if not ok:
                raise BuscaIndisponivel(motivo)
        passos: dict = {}
        resultados = self._fase_busca(pergunta, passos, deadline=deadline)
        # §84: PASSO aninhado ({"tipo":"passo","passos":{...}}) — o mesmo
        # formato do `fim`. O formato achatado (**passos) era um furo do
        # §78: a frente esperava `evento.passos` e nunca via progresso no
        # meio do stream (só via o `passos` do fim). Cópia defensiva: o
        # dict segue mutando nas fases.
        yield {"tipo": "passo", "passos": {**passos}}
        pags, contexto, blocos = self._fase_leitura(
            resultados, pergunta, pergunta, passos, deadline=deadline)
        if not blocos:
            yield {"tipo": "fim", **_payload_sem_resposta(
                "sem match lexical na web", passos, pags, pergunta=pergunta)}
            return
        yield {"tipo": "passo", "passos": {**passos}}
        yield {"tipo": "inicio", "fontes": [b.como_dict() for b in blocos],
               "contexto_chars": len(contexto)}
        msgs = montar_mensagens(pergunta, contexto, [], instructions, n_historico=0)
        parcial, vistos = "", set()
        guard_parcial = CitationGuard(contexto)
        try:
            _tempo_restante(deadline, 600)
            for pedaco in self.llm.chat_stream(msgs, deadline=deadline):
                parcial += pedaco
                yield {"tipo": "delta", "texto": pedaco}
                novos = set(guard_parcial
                            .verificar_parcial(parcial).numeros_sem_lastro)
                if novos - vistos:
                    vistos |= novos
                    yield {"tipo": "aviso_guard", "provisorio": True,
                           "numeros_sem_lastro": sorted(vistos),
                           "aviso": ("número sem lastro no contexto até aqui; "
                                     "pode completar nos próximos tokens")}
        except LlmIndisponivel:
            if not parcial:
                yield {"tipo": "fim", **_payload_sem_resposta(
                    "LLM indisponível no meio do stream", passos, pags,
                    blocos=blocos, pergunta=pergunta)}
                return
            parcial_limpo = sanitizar_saida_latex(parcial)
            guard = guard_parcial.verificar(parcial_limpo)
            yield {"tipo": "fim", "resposta": parcial_limpo, "selo": "PARCIAL",
                   "fontes": [b.como_dict() for b in blocos],
                   "guard": guard.como_dict(), "passos": passos,
                   "paginas": [p.como_dict() for p in pags]}
            return

        parcial_limpo = sanitizar_saida_latex(parcial)
        if eh_recusa(parcial_limpo):
            guard = guard_parcial.verificar(parcial_limpo)
            if _recusa_com_dado(parcial_limpo, len(blocos)):
                # §49 no caminho da recusa: o guard VIAJA, não apaga —
                # eco de ano da pergunta (§77.7) vira aviso, não recusa.
                yield {"tipo": "fim", **_payload_web(parcial_limpo, blocos, guard,
                                                     passos, pags,
                                                     selo="PARCIAL")}
                return
            yield {"tipo": "fim", **_payload_sem_resposta(
                "o modelo recusou, sem dado citado no texto", passos, pags,
                blocos=blocos, pergunta=pergunta)}
            return
        yield {"tipo": "fim", **_payload_web(parcial_limpo, blocos,
                                             guard_parcial.verificar(parcial_limpo),
                                             passos, pags)}


_service: DeepsearchService | None = None
_lock_service = threading.Lock()


def deepsearch() -> DeepsearchService:
    """Instância única — o CE não pode carregar duas vezes."""
    global _service
    if _service is None:
        with _lock_service:
            if _service is None:
                _service = DeepsearchService()
    return _service
