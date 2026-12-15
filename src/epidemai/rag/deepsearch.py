"""
Deepsearch: pesquisa web via SearXNG com fetch paralelo, BM25, empacotamento e guard.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import ipaddress
import logging
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from epidemai.core.config import Settings, settings
from .contratos import ClienteLLMProtocol
from .geracao.contexto import ORCAMENTO_CARACTERES, sanitizar_saida_latex
from .geracao.guard import CitationGuard, GuardVerdict
from .geracao.llm_client import LlmClient, LlmIndisponivel, montar_mensagens
from .geracao.recusa import eh_recusa
from .recuperacao.lexical import BM25Lexical, STOPWORDS, sem_acento, tokenizar
from .recuperacao.retriever import TRECHO_UI

log = logging.getLogger(__name__)


class BuscaIndisponivel(RuntimeError):
    """SearXNG fora do ar ou não configurado."""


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


MAX_HTML_BYTES = 3_000_000
PDF_MAX_CHARS = 200_000
FETCH_TIMEOUT_S = 7.0
LIMITE_CHUNK_WEB = 800
UA = "Mozilla/5.0 (X11; Linux x86_64) EpidemAI/0.1 deepsearch"

WHITELIST = (
    "who.int",
    "paho.org",
    "cdc.gov",
    "ecdc.europa.eu",
    "gov.br",
    "fiocruz.br",
    "bvsalud.org",
    "scielo.",
    "promedmail.org",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
)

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
    """Aceita apenas HTTP(S) e bloqueia hosts internos e IPs privados."""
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
    escrito: int = 0
    skip: str = ""
    autoridade: bool = False
    chunks: list[str] = field(default_factory=list)

    def como_dict(self) -> dict:
        return {
            "url": self.url,
            "titulo": self.titulo,
            "escrito": self.escrito,
            "skip": self.skip,
            "dominio": urlparse(self.url).netloc,
            "autoridade": self.autoridade,
            "chunks": len(self.chunks),
        }


@dataclass
class BlocoFonte:
    n: int
    titulo: str
    url: str
    texto: str

    def citacao(self) -> str:
        return f"{self.titulo} — {urlparse(self.url).netloc}"

    def como_dict(self) -> dict:
        return {
            "n": self.n,
            "citacao": self.citacao(),
            "pagina": None,
            "url": self.url,
            "dominio": urlparse(self.url).netloc,
            "autoridade": autoridade(self.url),
            "trecho": self.texto[:TRECHO_UI],
        }


def _pdf_texto(dados: bytes, *, deadline: float | None = None) -> str:
    with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
        tmp.write(dados)
        tmp.flush()
        r = subprocess.run(
            ["pdftotext", "-layout", "-l", "60", tmp.name, "-"],
            capture_output=True,
            check=False,
            timeout=_tempo_restante(deadline, 60),
        )
    return (r.stdout or b"").decode("utf-8", errors="replace")


def _texto_bs4(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(
        ["script", "style", "noscript", "aside", "nav", "footer", "header", "form", "iframe", "svg", "button", "select"]
    ):
        tag.decompose()
    nucleo = soup.find("article") or soup.find("main")
    if nucleo is None or len(nucleo.get_text(" ") or "") < 500:
        candidatos = soup.find_all("div", recursive=True)
        if candidatos:
            nucleo = max(candidatos, key=lambda d: len(d.get_text(" ") or ""))
    texto = nucleo.get_text(" ") if nucleo is not None else ""
    return re.sub(r"\s+", " ", texto or "").strip()


def fetch(url: str, *, deadline: float | None = None) -> tuple[bool, str, str]:
    """Baixa HTML ou PDF público com validação SSRF e teto de tamanho/tempo."""
    try:
        atual = url
        for _ in range(_MAX_REDIRECTS_FETCH + 1):
            ok_url, motivo_url = _validar_url_publica(atual)
            if not ok_url:
                return False, "", motivo_url
            limite_fetch = time.monotonic() + _tempo_restante(deadline, FETCH_TIMEOUT_S)
            with httpx.stream(
                "GET",
                atual,
                headers={"User-Agent": UA},
                timeout=_tempo_restante(deadline, FETCH_TIMEOUT_S),
                follow_redirects=False,
            ) as r:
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
    except Exception as e:  # noqa: BLE001
        return False, "", type(e).__name__


def coletar_fontes(resultado: ResultadoWeb, *, deadline: float | None = None) -> PaginaWeb:
    p = PaginaWeb(
        url=resultado.url,
        titulo=resultado.titulo[:160],
        autoridade=autoridade(resultado.url),
    )
    ok, corpo, motivo = fetch(resultado.url, deadline=deadline)
    if not ok:
        p.skip = motivo
        return p
    texto = re.sub(r"\s+", " ", corpo[7:]).strip() if corpo.startswith("__PDF__") else _texto_bs4(corpo)
    p.escrito = len(texto)
    if len(texto) < 200:
        p.skip = "texto curto demais"
        return p
    p.chunks = _fatiar_web(texto[:26_000])
    return p


def _fatiar_web(texto: str, limite: int = LIMITE_CHUNK_WEB) -> list[str]:
    """Fatia texto corrido por fronteira de frase respeitando ``limite`` chars."""
    frases = [f for f in re.split(r"(?<=[.!?:]) ", texto) if f.strip()]
    chunks: list[str] = []
    atual = ""
    for frase in frases:
        frase = frase.strip()
        while len(frase) > limite:
            corte = frase.rfind(" ", 0, limite)
            corte = corte if corte > limite // 3 else limite
            chunks.append(frase[:corte].strip())
            frase = frase[corte + 1 :].strip()
        if atual and len(atual) + len(frase) + 1 > limite:
            chunks.append(atual)
            atual = ""
        atual = f"{atual} {frase}".strip()
    if atual:
        chunks.append(atual)
    return chunks


def _ajusta_scores(
    pool: list[int],
    scores: list[float],
    paginas: dict[int, PaginaWeb] | None,
    bonus: float,
) -> list[float]:
    """Adiciona ``bonus`` aos scores de páginas da whitelist de autoridade."""
    if not paginas or not bonus:
        return scores
    return [s + (bonus if paginas[c].autoridade else 0.0) for c, s in zip(pool, scores)]


def empacotar(
    ordem: list[int],
    textos: dict[int, str],
    paginas: dict[int, PaginaWeb],
    orcamento: int = ORCAMENTO_CARACTERES,
) -> tuple[str, list[BlocoFonte]]:
    """Empacota trechos web com numeração posicional contígua até o orçamento."""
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
        blocos.append(BlocoFonte(n=n, titulo=pag.titulo, url=pag.url, texto=corpo))
        usados += separador + tamanho
    contexto = "\n\n---\n\n".join(
        f"[Fonte {b.n}] {b.titulo} — {urlparse(b.url).netloc}\n{b.texto}" for b in blocos
    )
    return contexto, blocos


MENSAGEM_SEM_RESPOSTA = (
    "Não encontrei essa informação nas fontes da web pesquisadas. "
    "A busca não trouxe trechos suficientes para responder com lastro; "
    "refine a pergunta ou tente novamente."
)
MOTIVO_MOTOR_VAZIO = "o motor de busca não devolveu resultados"
CONSULTA_SONDA_MOTOR = "dengue sintomas"
MOTIVO_NO_MATCH = "os termos da pergunta não bateram com resultados do motor"
MENSAGEM_NO_MATCH = (
    "Não encontramos páginas na web com os termos desta pergunta "
    "(a busca voltou vazia para eles). Tente reformular com nomes "
    "mais comuns ou menos restrições."
)

_QW_RELATO = frozenset(
    sem_acento(w)
    for w in (
        "quantos", "quantas", "quanto", "quanta", "quantidade",
        "qual", "quais", "quem", "onde", "quando",
        "ocorreram", "ocorrido", "houve", "notificados", "notificado",
        "informe", "diga", "existe", "existem",
    )
)


def _tokens_conteudo(texto: str) -> list[str]:
    toks = tokenizar([texto], com_stem=False, com_ids=False)[0]
    return [t for t in toks if sem_acento(t) not in STOPWORDS and sem_acento(t) not in _QW_RELATO]


def _relaxacoes(texto_busca: str) -> list[str]:
    toks = _tokens_conteudo(texto_busca)
    cands: list[str] = []
    for k in (4, 3):
        if len(toks) > k:
            cand = " ".join(toks[:k])
            if cand and cand not in cands:
                cands.append(cand)
    return cands


def _termos_da_pergunta(
    pergunta: str, paginas: list[PaginaWeb]
) -> tuple[list[str], list[str]]:
    if not pergunta or not paginas:
        return [], []
    corpus = [c for p in paginas for c in p.chunks]
    if not corpus:
        return [], []
    toks = _tokens_conteudo(pergunta)
    corpus_toks = {t for doc in tokenizar(corpus, com_stem=False, com_ids=False) for t in doc}
    return [t for t in toks if t not in corpus_toks], [t for t in toks if t in corpus_toks]


def _fontes_relacionadas(
    paginas: list[PaginaWeb],
    blocos: list[BlocoFonte] | None = None,
    maximo: int = 3,
) -> list[dict]:
    urls_bloco = {b.url for b in blocos} if blocos else set()
    rel: list[dict] = []
    for p in paginas:
        if p.url in urls_bloco or not p.chunks:
            continue
        rel.append({"titulo": p.titulo, "dominio": urlparse(p.url).netloc, "url": p.url})
        if len(rel) >= maximo:
            break
    return rel


def _payload_sem_resposta(
    motivo: str,
    passos: dict,
    paginas: list[PaginaWeb],
    blocos: list[BlocoFonte] | None = None,
    pergunta: str = "",
) -> dict:
    resposta = MENSAGEM_SEM_RESPOSTA
    if passos.get("resultados", 0) == 0:
        if passos.get("motor_sonda") != "sem_match":
            motivo = MOTIVO_MOTOR_VAZIO
            resposta = (
                "O serviço de busca na web não respondeu nesta rodada "
                "(nenhum resultado do motor; indisponibilidade transitória). "
                "Aguarde alguns instantes e tente novamente."
            )
        else:
            motivo = MOTIVO_NO_MATCH
            resposta = MENSAGEM_NO_MATCH
        feedback = {"mensagem": resposta, "dominios": [], "fontes_relacionadas": []}
    elif blocos or paginas:
        obs: list[str] = []
        dominios = sorted({urlparse(p.url).netloc for p in paginas})[:5]
        if blocos:
            dominios = sorted({urlparse(b.url).netloc for b in blocos})
            obs.append(
                f"A busca leu {passos.get('paginas', len(paginas))} páginas "
                f"e o trecho apresentado ao modelo tratava de \"{blocos[0].titulo}\" "
                f"({', '.join(dominios)})"
            )
        else:
            obs.append(
                f"A busca leu {len(paginas)} páginas ({', '.join(dominios)}), "
                "mas nenhum trecho trouxe relação com os termos da pergunta"
            )
        fora, presente = _termos_da_pergunta(pergunta, paginas)
        if fora:
            lista = ", ".join(f"'{t}'" for t in fora[:4])
            obs.append(f"termo(s) {lista} não apareceram em nenhuma página lida")
            if presente:
                obs.append(f"'{presente[-1]}' apareceu")
        mensagem = ". ".join(obs) + (
            ". Reformule a pergunta citando a fonte ou o que busca, com mais detalhe."
        )
        feedback = {
            "mensagem": mensagem,
            "dominios": dominios,
            "fontes_relacionadas": _fontes_relacionadas(paginas, blocos),
        }
    else:
        feedback = {"mensagem": "", "dominios": [], "fontes_relacionadas": []}
    return {
        "resposta": resposta,
        "selo": "SEM_RESPOSTA",
        "fontes": [],
        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
        "feedback": feedback,
        "paginas": [p.como_dict() for p in paginas],
        "passos": passos,
        "motivo": motivo,
    }


def _payload_web(
    resposta: str,
    blocos: list[BlocoFonte],
    guard: GuardVerdict,
    passos: dict,
    paginas: list[PaginaWeb],
    selo: str = "WEB",
) -> dict:
    return {
        "resposta": resposta,
        "selo": selo,
        "fontes": [b.como_dict() for b in blocos],
        "guard": guard.como_dict(),
        "paginas": [p.como_dict() for p in paginas],
        "passos": passos,
    }


def _recusa_com_dado(texto: str, n_blocos: int) -> bool:
    if not texto or n_blocos <= 0:
        return False
    citacoes = re.findall(r"\[Fonte\s*(\d+)\]", texto)
    if not any(1 <= int(c) <= n_blocos for c in citacoes):
        return False
    fora = re.sub(r"\[Fonte\s*\d+\]", "", texto)
    return bool(re.search(r"\d", fora))


class DeepsearchService:
    """Pesquisa web via SearXNG com BM25 e verificação de lastro."""

    def __init__(
        self,
        cfg: Settings | None = None,
        llm: ClienteLLMProtocol | None = None,
        *,
        obter_modelo_embedding: Callable[[], Any] | None = None,
    ):
        self.cfg = cfg or settings
        self.llm: ClienteLLMProtocol = llm if llm is not None else LlmClient(self.cfg)
        self._obter_modelo_embedding = obter_modelo_embedding
        self._embedder_local: Any = None
        self._admissao = threading.BoundedSemaphore(1)

    def _obter_embedder(self) -> Any:
        if self._obter_modelo_embedding is not None:
            try:
                emb = self._obter_modelo_embedding()
                if emb is not None:
                    return emb
            except Exception:  # noqa: BLE001
                log.warning("deepsearch: embedder compartilhado indisponível", exc_info=True)
        if self._embedder_local is not None:
            return self._embedder_local
        ov_dir = getattr(self.cfg, "embedding_openvino_dir", None)
        if ov_dir is not None and Path(ov_dir).is_dir() and (Path(ov_dir) / "tokenizer.json").is_file():
            try:
                from epidemai.core.openvino_embedder import OpenVinoEmbedder

                emb = OpenVinoEmbedder(
                    ov_dir,
                    max_length=getattr(self.cfg, "embed_max_length", 1024) or 768,
                    threads=getattr(self.cfg, "torch_threads", 4),
                    batch_size=getattr(self.cfg, "embed_batch", 8),
                )
                emb._localizar_xml()
                self._embedder_local = emb
                return self._embedder_local
            except Exception:  # noqa: BLE001
                log.warning("deepsearch: OpenVinoEmbedder indisponível em %s", ov_dir, exc_info=True)
        return None

    def disponivel(self, timeout: float = 2.0) -> tuple[bool, str]:
        if not self.cfg.searxng_url:
            return False, "EPIDEMAI_SEARXNG não configurado"
        try:
            r = httpx.get(self.cfg.searxng_url + "/", timeout=timeout)
            return r.status_code == 200, "" if r.status_code == 200 else f"SearXNG respondeu {r.status_code}"
        except Exception as e:  # noqa: BLE001
            return False, f"SearXNG inacessível: {type(e).__name__}"

    def _buscar(self, consulta: str, *, deadline: float | None = None) -> tuple[list[ResultadoWeb], float]:
        t0 = time.perf_counter()
        r = httpx.get(
            f"{self.cfg.searxng_url}/search",
            params={"q": consulta, "format": "json"},
            headers={"User-Agent": UA},
            timeout=_tempo_restante(deadline, 30),
        )
        r.raise_for_status()
        res = [
            ResultadoWeb(
                url=x.get("url") or "",
                titulo=x.get("title") or "",
                resumo=x.get("content") or "",
            )
            for x in (r.json().get("results") or [])
            if (x.get("url") or "").startswith("http")
        ][: self.cfg.deepsearch_top]
        return res, time.perf_counter() - t0

    def _monta_contexto(self, pergunta: str, consulta: str, passos: dict, *, deadline: float | None = None):
        resultados = self._fase_busca(consulta, passos, deadline=deadline)
        return self._fase_leitura(resultados, pergunta, consulta, passos, deadline=deadline)

    def _fase_busca(
        self, consulta: str, passos: dict, *, deadline: float | None = None
    ) -> list[ResultadoWeb]:
        t0 = time.perf_counter()
        _tempo_restante(deadline, 30)
        resultados, _ = self._buscar(consulta, deadline=deadline)
        if not resultados:
            resultados = self._relaxar_busca(consulta, passos, deadline=deadline)
        passos["busca"] = round(time.perf_counter() - t0, 2)
        passos["resultados"] = len(resultados)
        return resultados

    def _relaxar_busca(
        self, consulta: str, passos: dict, *, deadline: float | None = None
    ) -> list[ResultadoWeb]:
        for k, cand in enumerate(_relaxacoes(consulta), 1):
            _tempo_restante(deadline, 30)
            res, _ = self._buscar(cand, deadline=deadline)
            if res:
                passos["motor_relaxada"] = k
                passos["consulta_relaxada"] = cand
                return res
        _tempo_restante(deadline, 30)
        res, _ = self._buscar(CONSULTA_SONDA_MOTOR, deadline=deadline)
        passos["motor_sonda"] = "sem_match" if res else "vazio"
        return []

    def _fase_leitura(
        self,
        resultados: list[ResultadoWeb],
        pergunta: str,
        consulta: str,
        passos: dict,
        *,
        deadline: float | None = None,
    ):
        t0 = time.perf_counter()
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
        bm25_resultados: list[tuple[int, float]] = []
        if docs:
            bm25 = BM25Lexical()
            bm25.indexar(docs)
            bm25_resultados = bm25.buscar(consulta, self.cfg.deepsearch_top_pool)
        pool = [c for c, _ in bm25_resultados]
        passos["pool"] = len(pool)
        ordem: list[int] = []
        textos_por_id = dict(docs)
        if bm25_resultados:
            _tempo_restante(deadline, 600)
            bm25_scores = [float(s) for _, s in bm25_resultados]
            scores_base = bm25_scores
            embedder = self._obter_embedder()
            if embedder is not None:
                try:
                    import numpy as np

                    textos_pool = [textos_por_id[c] for c in pool]
                    try:
                        embs_doc = np.asarray(
                            embedder.encode(textos_pool, normalize_embeddings=True, prompt_name="document"),
                            dtype=np.float64,
                        )
                        emb_q = np.asarray(
                            embedder.encode([pergunta], normalize_embeddings=True, prompt_name="query")[0],
                            dtype=np.float64,
                        )
                    except TypeError:
                        embs_doc = np.asarray(
                            embedder.encode(textos_pool, normalize_embeddings=True),
                            dtype=np.float64,
                        )
                        emb_q = np.asarray(
                            embedder.encode([pergunta], normalize_embeddings=True)[0],
                            dtype=np.float64,
                        )
                    d_raw = embs_doc @ emb_q
                    d_min, d_max = float(d_raw.min()), float(d_raw.max())
                    d_norm = (d_raw - d_min) / max(d_max - d_min, 1e-9)
                    b_arr = np.asarray(bm25_scores, dtype=np.float64)
                    b_pos = b_arr[b_arr > 0]
                    b_hi = float(np.percentile(b_pos, 99)) if len(b_pos) > 5 else float(b_arr.max())
                    b_norm = np.clip(b_arr / max(b_hi, 1e-9), 0.0, 1.0)
                    alpha = float(getattr(self.cfg, "fusao_convexa_alpha", 0.65))
                    scores_base = (alpha * d_norm + (1.0 - alpha) * b_norm).tolist()
                except Exception:  # noqa: BLE001
                    log.warning("deepsearch: falha no ranqueamento denso; usando BM25 puro", exc_info=True)
            scores = _ajusta_scores(
                pool,
                scores_base,
                meta,
                self.cfg.deepsearch_bonus_autoridade,
            )
            possiveis = [i for i, _ in sorted(enumerate(scores), key=lambda t: -t[1])]
            ordem = [pool[i] for i in possiveis[: self.cfg.deepsearch_top_contexto]]
            _tempo_restante(deadline, 600)
        passos["pool_rank"] = round(time.perf_counter() - t0, 2)
        passos["rerank"] = passos["pool_rank"]
        passos["blocos"] = None
        contexto, blocos = empacotar(ordem, textos_por_id, meta)
        passos["blocos"] = len(blocos)
        return pags, contexto, blocos

    def _chars_por_token(self) -> float:
        cpt = getattr(self.cfg, "llm_chars_por_token", 2.8)
        return float(cpt) if isinstance(cpt, (int, float)) and not isinstance(cpt, bool) else 2.8

    def _preparar_deadline(self, deadline: float | None) -> float:
        if deadline is not None:
            return deadline
        novo = time.monotonic() + self.cfg.deepsearch_timeout
        ok, motivo = self.disponivel(timeout=_tempo_restante(novo, 2.0))
        if not ok:
            raise BuscaIndisponivel(motivo)
        return novo

    def _finalizar_resposta(
        self,
        texto: str,
        contexto: str,
        blocos: list[BlocoFonte],
        passos: dict,
        pags: list[PaginaWeb],
        pergunta: str,
        guard_obj: CitationGuard | None = None,
    ) -> dict:
        verificador = guard_obj or CitationGuard(contexto)
        if eh_recusa(texto):
            guard = verificador.verificar(texto)
            if _recusa_com_dado(texto, len(blocos)):
                return _payload_web(texto, blocos, guard, passos, pags, selo="PARCIAL")
            return _payload_sem_resposta(
                "o modelo recusou, sem dado citado no texto",
                passos,
                pags,
                blocos=blocos,
                pergunta=pergunta,
            )
        return _payload_web(texto, blocos, verificador.verificar(texto), passos, pags)

    def pesquisar(
        self,
        pergunta: str,
        instructions: str = INSTRUCOES_WEB,
        *,
        deadline: float | None = None,
    ) -> dict:
        if not self._admissao.acquire(blocking=False):
            raise DeepsearchOcupado("deepsearch ocupado")
        try:
            return self._pesquisar(pergunta, instructions, deadline=deadline)
        finally:
            self._admissao.release()

    def _pesquisar(
        self,
        pergunta: str,
        instructions: str = INSTRUCOES_WEB,
        *,
        deadline: float | None = None,
    ) -> dict:
        deadline = self._preparar_deadline(deadline)
        passos: dict = {}
        pags, contexto, blocos = self._monta_contexto(pergunta, pergunta, passos, deadline=deadline)
        if not blocos:
            return _payload_sem_resposta("sem match lexical na web", passos, pags, pergunta=pergunta)
        msgs = montar_mensagens(
            pergunta,
            contexto,
            [],
            instructions,
            n_historico=0,
            chars_por_token=self._chars_por_token(),
        )
        _tempo_restante(deadline, 600)
        resposta = sanitizar_saida_latex(self.llm.chat(msgs, deadline=deadline))
        return self._finalizar_resposta(resposta, contexto, blocos, passos, pags, pergunta)

    def pesquisar_stream(
        self,
        pergunta: str,
        instructions: str = INSTRUCOES_WEB,
        *,
        deadline: float | None = None,
    ):
        if not self._admissao.acquire(blocking=False):
            raise DeepsearchOcupado("deepsearch ocupado")
        try:
            yield from self._pesquisar_stream(pergunta, instructions, deadline=deadline)
        finally:
            self._admissao.release()

    def _pesquisar_stream(
        self,
        pergunta: str,
        instructions: str = INSTRUCOES_WEB,
        *,
        deadline: float | None = None,
    ):
        deadline = self._preparar_deadline(deadline)
        passos: dict = {}
        resultados = self._fase_busca(pergunta, passos, deadline=deadline)
        yield {"tipo": "passo", "passos": {**passos}}
        pags, contexto, blocos = self._fase_leitura(
            resultados, pergunta, pergunta, passos, deadline=deadline
        )
        if not blocos:
            yield {
                "tipo": "fim",
                **_payload_sem_resposta("sem match lexical na web", passos, pags, pergunta=pergunta),
            }
            return
        yield {"tipo": "passo", "passos": {**passos}}
        yield {
            "tipo": "inicio",
            "fontes": [b.como_dict() for b in blocos],
            "contexto_chars": len(contexto),
        }
        msgs = montar_mensagens(
            pergunta,
            contexto,
            [],
            instructions,
            n_historico=0,
            chars_por_token=self._chars_por_token(),
        )
        parcial, vistos = "", set()
        guard_parcial = CitationGuard(contexto)
        try:
            _tempo_restante(deadline, 600)
            for pedaco in self.llm.chat_stream(msgs, deadline=deadline):
                parcial += pedaco
                yield {"tipo": "delta", "texto": pedaco}
                novos = set(guard_parcial.verificar_parcial(parcial).numeros_sem_lastro)
                if novos - vistos:
                    vistos |= novos
                    yield {
                        "tipo": "aviso_guard",
                        "provisorio": True,
                        "numeros_sem_lastro": sorted(vistos),
                        "aviso": "número sem lastro no contexto até aqui; pode completar nos próximos tokens",
                    }
        except LlmIndisponivel:
            if not parcial:
                yield {
                    "tipo": "fim",
                    **_payload_sem_resposta(
                        "LLM indisponível no meio do stream",
                        passos,
                        pags,
                        blocos=blocos,
                        pergunta=pergunta,
                    ),
                }
                return
            parcial_limpo = sanitizar_saida_latex(parcial)
            guard = guard_parcial.verificar(parcial_limpo)
            yield {
                "tipo": "fim",
                "resposta": parcial_limpo,
                "selo": "PARCIAL",
                "fontes": [b.como_dict() for b in blocos],
                "guard": guard.como_dict(),
                "passos": passos,
                "paginas": [p.como_dict() for p in pags],
            }
            return

        parcial_limpo = sanitizar_saida_latex(parcial)
        yield {
            "tipo": "fim",
            **self._finalizar_resposta(
                parcial_limpo,
                contexto,
                blocos,
                passos,
                pags,
                pergunta,
                guard_obj=guard_parcial,
            ),
        }


_service: DeepsearchService | None = None
_lock_service = threading.Lock()


def deepsearch() -> DeepsearchService:
    """Instância única compartilhada de DeepsearchService."""
    global _service
    if _service is None:
        with _lock_service:
            if _service is None:
                _service = DeepsearchService()
    return _service
