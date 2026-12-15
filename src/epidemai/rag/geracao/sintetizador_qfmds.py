"""Sintetizador documental sem LLM (QFMDS + Colibri sentence-scoring + MMR + Realizador Discursivo).

Implementa ``ClienteLLMProtocol`` como substituto drop-in do ``LlmClient`` para
ambientes com CPU/RAM limitados, reutilizando o ``OpenVinoEmbedder`` já carregado
pelo ``Retriever`` (zero RAM extra e zero alucinação numérica).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import re
import sqlite3
import unicodedata
from typing import Any

import numpy as np

from epidemai.core.config import Settings, settings
from epidemai.rag.contratos import ClienteLLMProtocol
from .contexto import SEM_RESPOSTA, _normalizar_tabelas_markdown
from .llm_client import LlmIndisponivel

log = logging.getLogger(__name__)

_MARCA_CONTEXTO = "Contexto:\n"
_MARCA_PERGUNTA = "\n\nPergunta: "
_RE_BLOCO_FONTE = re.compile(r"(?m)^\[Fonte\s+(\d+)\]\s*(.*)$")
_RE_LISTA_ITEM = re.compile(r"^\s*(?:[-•*]|\d+[.)]|[a-z]\))\s+(.+)$")
_RE_SENTENCA = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9\-•(])")
_RE_ABREVIACAO = re.compile(r"\b(?:dr|dra|sr|sra|prof|profa|etc|ex|pág|pag|nº|fig|vol|obs|cap)\.$", re.I)
_RE_TOKEN = re.compile(r"[a-z0-9]{2,}")
_RE_IMAGEM_NOTA = re.compile(r"\n\n\(Imagem anexada pelo usuário;.*?\)$", re.S)

_STOPWORDS = frozenset({
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos", "e",
    "em", "entre", "era", "essa", "esse", "esta", "este", "foi", "ha", "mais",
    "mas", "na", "nas", "no", "nos", "o", "os", "ou", "para", "pela", "pelas",
    "pelo", "pelos", "por", "qual", "quais", "quando", "que", "se", "sem",
    "ser", "seu", "sua", "sao", "sobre", "tem", "um", "uma", "uns", "umas",
})

_RE_INT_NUMERICA = re.compile(
    r"\b(?:prazo|quant[oa]s?|dias?|horas?|meses?|anos?|idade|dose|dosagem|temperatura|quando|periodo|duracao|intervalo)\b"
)
_RE_INT_LISTA = re.compile(
    r"\b(?:quais|sinais|sintomas|criterios|grupos|indicacoes|fatores|exames|medidas|condutas|tratamento|manejo)\b"
)
_RE_INT_MANEJO = re.compile(
    r"\b(?:manejo|tratamento|conduta|condutas|protocolo|abordagem|terapia|antibiotico|medicamento|como deve ser feito)\b"
)
_RE_INT_DEFINICAO = re.compile(
    r"\b(?:o que e|definicao|define|caracteriza|conceito|significa)\b"
)
_RE_LISTA_NUMERADA = re.compile(r"^\s*\d+[.)]\s+")
_RE_TEM_TEMPO_OU_NUM = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:h|hs|hora|horas|dia|dias|semana|semanas|mes|meses|ano|anos|mg|ml|kg|%|°c)?\b",
    re.I,
)
_RE_TEM_VALOR_QUANTITATIVO = re.compile(
    r"(?<![-\w])\d+(?:[.,]\d+)?\s*(?:h|hs|hora|horas|dia|dias|semana|semanas|mes|meses|ano|anos|mg|ml|kg|%|°c)\b",
    re.I,
)
_RE_DEFINIDOR = re.compile(
    r"\b(?:define-se|caracterizad[oa]|individuo com|paciente com|caso suspeito|caso confirmado|e uma?|consiste em)\b"
)
_RE_SO_REFERENCIA_QUADRO = re.compile(
    r"\b(?:destacad[oa]\s+no\s+quadro|apresentad[oa]s?\s+no\s+quadro|ver\s+quadro|conforme\s+quadro|na\s+tabela\s+\d+|no\s+quadro\s+\d+)\b"
)
_AGRAVOS_COMUNS = frozenset({
    "dengue", "chikungunya", "zika", "influenza", "covid", "srag", "leptospirose",
    "tuberculose", "malaria", "sarampo", "rubeola", "meningite", "febre amarela",
    "hepatite", "raiva", "peste", "escorpionismo", "ofidico", "chagas", "hanseniase",
    "sifilis", "mpox", "oropouche", "botulismo", "tetano", "coqueluche", "difteria",
})


@dataclass(frozen=True)
class _Unidade:
    fonte_n: int
    cabecalho: str
    texto: str
    tipo: str  # "prosa" | "item" | "tabela"
    pos_bloco: int
    pos_unidade: int
    lead_in: str = ""
    numerada: bool = False
    grupo_id: int = -1
    texto_scoring: str = ""


def _normalizar_ascii(texto: str) -> str:
    sem = "".join(
        c for c in unicodedata.normalize("NFKD", texto.lower()) if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", sem).strip()


def _tokens_conteudo(texto: str) -> set[str]:
    return {t for t in _RE_TOKEN.findall(_normalizar_ascii(texto)) if t not in _STOPWORDS}


_RE_GRAVE = re.compile(r"\b(?:grave|graves|gravidade|uti|hospitaliz)\w*\b")
_RE_SO_LEVE = re.compile(
    r"\b(?:casos?\s+leves?|leptospirose\s+leve|atendimento\s+ambulatorial|tratamento\s+ambulatorial|fase\s+precoce)\b"
)
_RE_FIGURA_CLINICA = re.compile(
    r"\b(?:algoritmo|conduta|tratamento|antibiotic|internacao|penicilina|ceftriaxona|sinais de alerta)\b"
)
_RE_CITACAO_INLINE = re.compile(
    r"\s*\(\s*[A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-Za-zÀ-ÿ\s.&-]{1,35},\s*\d{4}[a-z]?(?:;\s*p\.\s*\d+)?\s*\)"
)
_RE_REF_CRUZADA = re.compile(
    r"\s*\(\s*(?:ver|conforme|vide)\s+(?:quadro|tabela|figura)\s+\d+[^)]*\)", re.I
)
_RE_MARCADOR_ORFAO = re.compile(
    r"^(?:Por isso|Portanto|Além disso|Ademais|Contudo|Entretanto|Todavia|Dessa forma|Desse modo),\s+",
    re.I,
)
_RE_CONECTOR_FINAL = re.compile(r"\s+(?:OU|E)$")
_TITULOS_GENERICOS = frozenset({
    "indicacao", "notificacao", "observacao", "tratamento",
    "antibioticoterapia", "definicao de caso", "manejo clinico",
})

_STEMMER_PT: Any = False


def _stemmer_pt() -> Any:
    global _STEMMER_PT
    if _STEMMER_PT is False:
        try:
            import Stemmer

            _STEMMER_PT = Stemmer.Stemmer("portuguese")
        except Exception:  # noqa: BLE001
            _STEMMER_PT = None
    return _STEMMER_PT


def _tokens_stem(texto: str) -> set[str]:
    toks = _tokens_conteudo(texto)
    st = _stemmer_pt()
    if st is None or not toks:
        return toks
    return {st.stemWord(t) for t in toks}


def _eh_ruido_ou_cabecalho_solto(texto: str) -> bool:
    t = texto.strip()
    if len(t) < 24:
        return True
    t_norm = _normalizar_ascii(t)
    if t.endswith(":"):
        if not (
            len(t) >= 55
            and (_RE_TEM_VALOR_QUANTITATIVO.search(t) or _RE_DEFINIDOR.search(t_norm))
        ):
            return True
    if re.match(r"^(?:quadro|tabela|figura)\s+\d+\b", t_norm) or t_norm.startswith("guia de vigilancia"):
        return True
    if len(t) < 120 and _RE_SO_REFERENCIA_QUADRO.search(t_norm):
        return True
    # Títulos curtos sem verbo nem pontuação final (ex.: "Categorias de risco clínico e indicações...")
    if len(t) < 110 and not re.search(r"[.!?]", t) and not _RE_TEM_TEMPO_OU_NUM.search(t):
        tem_verbo_e = bool(re.search(r"\bé\b", t.lower()))
        if not tem_verbo_e and not re.search(
            r"\b(?:deve|devem|pode|podem|sao|foi|ocorre|ocorrem|realizada|considerado|caracterizado|solicitar|notificado)\b",
            t_norm,
        ):
            return True
    return False
def _titulo_curto(cabecalho: str) -> str:
    """Extrai o título curto da seção a partir do cabeçalho hierárquico ``Guia › Cap › Seção``."""
    partes = [p.strip() for p in cabecalho.split("›") if p.strip()]
    if not partes:
        return ""
    ultimo = partes[-1]
    ultimo_norm = re.sub(r"^\d+(?:\.\d+)*\s+", "", _normalizar_ascii(ultimo)).strip()
    if (len(ultimo) < 18 or ultimo_norm in _TITULOS_GENERICOS) and len(partes) >= 2:
        ultimo = f"{partes[-2]} — {ultimo}"
    return ultimo[:95]


def _formatar_subtitulo(cabecalho: str) -> str:
    """Formata o subtítulo de seção para exibição coesa (remove numeração inicial e CAPS excessivo)."""
    curto = _titulo_curto(cabecalho)
    if not curto:
        return ""
    limpo = re.sub(r"^\d+(?:\.\d+)*\s+", "", curto).strip()
    if limpo.isupper() and len(limpo) > 6:
        limpo = limpo[0] + limpo[1:].lower()
    return limpo


def _limpar_texto_unidade(texto: str) -> str:
    txt = re.sub(r"::\s*", ": ", texto)
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = re.sub(r"^[-•*]\s+", "", txt).strip()
    return txt


def _extrair_texto_mensagem(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        partes = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(partes)
    return str(content or "")


def _extrair_contexto_e_pergunta(mensagens: list[dict[str, Any]]) -> tuple[str, str]:
    for msg in reversed(mensagens):
        if msg.get("role") != "user":
            continue
        bruto = _extrair_texto_mensagem(msg.get("content", ""))
        bruto = _RE_IMAGEM_NOTA.sub("", bruto).strip()
        if _MARCA_PERGUNTA in bruto:
            antes, pergunta = bruto.rsplit(_MARCA_PERGUNTA, 1)
            contexto = antes[len(_MARCA_CONTEXTO) :] if antes.startswith(_MARCA_CONTEXTO) else antes
            return contexto.strip(), pergunta.strip()
        return "", bruto.strip()
    return "", ""


def _parsear_blocos(contexto: str) -> list[tuple[int, str, str]]:
    if not contexto:
        return []
    partes = re.split(r"\n\s*---\s*\n", contexto)
    blocos: list[tuple[int, str, str]] = []
    for parte in partes:
        parte = parte.strip()
        if not parte:
            continue
        linhas = parte.splitlines()
        m = _RE_BLOCO_FONTE.match(linhas[0].strip())
        if not m:
            continue
        fonte_n = int(m.group(1))
        cabecalho = m.group(2).strip()
        corpo = "\n".join(linhas[1:]).strip()
        if corpo:
            blocos.append((fonte_n, cabecalho, corpo))
    return blocos


def _dividir_sentencas(paragrafo: str) -> list[str]:
    brutas = [s.strip() for s in _RE_SENTENCA.split(paragrafo) if s.strip()]
    if len(brutas) <= 1:
        return brutas
    fundidas: list[str] = [brutas[0]]
    for s in brutas[1:]:
        if _RE_ABREVIACAO.search(fundidas[-1]):
            fundidas[-1] = f"{fundidas[-1]} {s}"
        else:
            fundidas.append(s)
    return fundidas


def _eh_separador_tabela(raw: str) -> bool:
    celulas = [c.strip() for c in raw[1:-1].split("|")]
    return bool(celulas) and all(c and set(c) <= {"-", ":"} for c in celulas)


def _extrair_celulas_tabela(raw: str) -> list[str]:
    return [re.sub(r"\s+", " ", c.strip()) for c in raw[1:-1].split("|")]


def _segmentar_unidades(blocos: list[tuple[int, str, str]]) -> list[_Unidade]:
    unidades: list[_Unidade] = []
    proximo_grupo = 0
    for pos_bloco, (fonte_n, cabecalho, corpo) in enumerate(blocos):
        pos_u = 0
        linhas = corpo.splitlines()
        buf_prosa: list[str] = []
        ultimo_lead_in = ""
        grupo_lista_atual = -1
        grupo_tabela_atual = -1
        cabecalho_tabela: list[str] | None = None

        def _descarregar_prosa() -> None:
            nonlocal pos_u, ultimo_lead_in
            if not buf_prosa:
                return
            paragrafo = " ".join(buf_prosa).strip()
            buf_prosa.clear()
            sents = _dividir_sentencas(paragrafo)
            for idx_s, sent in enumerate(sents):
                limpa = _limpar_texto_unidade(sent)
                if idx_s == len(sents) - 1 and limpa.endswith(":") and len(limpa) >= 10:
                    ultimo_lead_in = limpa
                if not _eh_ruido_ou_cabecalho_solto(limpa):
                    t_curto = _titulo_curto(cabecalho)
                    unidades.append(
                        _Unidade(
                            fonte_n,
                            cabecalho,
                            limpa,
                            "prosa",
                            pos_bloco,
                            pos_u,
                            texto_scoring=f"{limpa} ({t_curto})" if t_curto else limpa,
                        )
                    )
                    pos_u += 1

        n_linhas = len(linhas)
        for idx_l, linha in enumerate(linhas):
            raw = linha.strip()
            if not raw:
                _descarregar_prosa()
                grupo_lista_atual = -1
                grupo_tabela_atual = -1
                cabecalho_tabela = None
                continue
            if raw.startswith("|") and raw.endswith("|") and raw.count("|") >= 2:
                _descarregar_prosa()
                grupo_lista_atual = -1
                if _eh_separador_tabela(raw):
                    continue
                celulas = _extrair_celulas_tabela(raw)
                prox_raw = linhas[idx_l + 1].strip() if idx_l + 1 < n_linhas else ""
                if prox_raw.startswith("|") and prox_raw.endswith("|") and _eh_separador_tabela(prox_raw):
                    cabecalho_tabela = celulas
                    grupo_tabela_atual = proximo_grupo
                    proximo_grupo += 1
                    continue
                if (
                    cabecalho_tabela is None
                    and prox_raw.startswith("|")
                    and prox_raw.endswith("|")
                    and not _eh_separador_tabela(prox_raw)
                    and len(_extrair_celulas_tabela(prox_raw)) == len(celulas)
                    and not any(ch.isdigit() for ch in raw)
                ):
                    cabecalho_tabela = celulas
                    grupo_tabela_atual = proximo_grupo
                    proximo_grupo += 1
                    continue
                if grupo_tabela_atual < 0:
                    grupo_tabela_atual = proximo_grupo
                    proximo_grupo += 1
                if cabecalho_tabela and len(cabecalho_tabela) == len(celulas):
                    pares = [f"{h}: {v}" for h, v in zip(cabecalho_tabela, celulas) if v]
                    limpa = "; ".join(pares)
                else:
                    limpa = " | ".join(c for c in celulas if c)
                limpa = _limpar_texto_unidade(limpa)
                if len(limpa) >= 8:
                    t_curto = _titulo_curto(cabecalho)
                    partes_ctx = [p for p in (ultimo_lead_in, t_curto) if p]
                    scoring = f"{limpa} ({' — '.join(partes_ctx)})" if partes_ctx else limpa
                    unidades.append(
                        _Unidade(
                            fonte_n,
                            cabecalho,
                            limpa,
                            "tabela",
                            pos_bloco,
                            pos_u,
                            lead_in=ultimo_lead_in,
                            grupo_id=grupo_tabela_atual,
                            texto_scoring=scoring,
                        )
                    )
                    pos_u += 1
                continue
            grupo_tabela_atual = -1
            cabecalho_tabela = None
            m_item = _RE_LISTA_ITEM.match(raw)
            if m_item:
                _descarregar_prosa()
                if grupo_lista_atual < 0:
                    grupo_lista_atual = proximo_grupo
                    proximo_grupo += 1
                numerada = bool(_RE_LISTA_NUMERADA.match(raw))
                limpa = _limpar_texto_unidade(m_item.group(1))
                if len(limpa) >= 3:
                    t_curto = _titulo_curto(cabecalho)
                    partes_ctx = [p for p in (ultimo_lead_in, t_curto) if p]
                    scoring = f"{limpa} ({' — '.join(partes_ctx)})" if partes_ctx else limpa
                    unidades.append(
                        _Unidade(
                            fonte_n,
                            cabecalho,
                            limpa,
                            "item",
                            pos_bloco,
                            pos_u,
                            lead_in=ultimo_lead_in,
                            numerada=numerada,
                            grupo_id=grupo_lista_atual,
                            texto_scoring=scoring,
                        )
                    )
                    pos_u += 1
                continue
            grupo_lista_atual = -1
            if not raw.endswith(":"):
                ultimo_lead_in = ""
            buf_prosa.append(raw)
        _descarregar_prosa()
    return unidades


def _bm25_local(q_toks: set[str], u_toks: list[set[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """BM25 leve sobre as unidades do contexto para valorizar termos raros (IDF local)."""
    n_docs = len(u_toks)
    if n_docs == 0 or not q_toks:
        return np.zeros(n_docs, dtype=np.float64)
    avgdl = sum(len(ut) for ut in u_toks) / max(n_docs, 1)
    avgdl = max(avgdl, 1.0)
    df: dict[str, int] = {}
    for t in q_toks:
        df[t] = sum(1 for ut in u_toks if t in ut)
    scores = np.zeros(n_docs, dtype=np.float64)
    for i, ut in enumerate(u_toks):
        dl = len(ut)
        if dl == 0:
            continue
        s = 0.0
        for t in q_toks:
            if t not in ut:
                continue
            idf = np.log((n_docs - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            tf = 1.0
            s += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl))))
        scores[i] = s
    s_max = float(scores.max()) if scores.size else 0.0
    return scores / s_max if s_max > 0 else scores


def _lexrank_query_biased(
    sim_uu: np.ndarray,
    rel_base: np.ndarray,
    *,
    damping: float = 0.25,
    iters: int = 12,
) -> np.ndarray:
    """Centralidade Query-Biased LexRank para promover evidências corroboradas entre fontes."""
    n = sim_uu.shape[0]
    if n < 3:
        return np.zeros(n, dtype=np.float64)
    adj = np.clip(sim_uu.astype(np.float64), 0.0, 1.0).copy()
    np.fill_diagonal(adj, 0.0)
    row_sum = adj.sum(axis=1, keepdims=True)
    trans = np.divide(adj, row_sum, out=np.full_like(adj, 1.0 / n), where=row_sum > 1e-9)
    q_vec = np.clip(rel_base.astype(np.float64), 0.0, None)
    q_sum = float(q_vec.sum())
    q_dist = q_vec / q_sum if q_sum > 1e-9 else np.full(n, 1.0 / n, dtype=np.float64)
    p = q_dist.copy()
    for _ in range(iters):
        p = (1.0 - damping) * (trans.T @ p) + damping * q_dist
    p_min, p_max = float(p.min()), float(p.max())
    if p_max > p_min:
        return (p - p_min) / (p_max - p_min)
    return np.zeros(n, dtype=np.float64)


def _hash_texto_unidade(texto: str) -> str:
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()


def _quantizar_int8(vec: np.ndarray) -> tuple[float, bytes]:
    v = np.asarray(vec, dtype=np.float32)
    max_abs = float(np.max(np.abs(v))) if v.size else 0.0
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    q = np.clip(np.round(v / scale), -127, 127).astype(np.int8)
    return scale, q.tobytes()


def _dequantizar_int8(blob: bytes, scale: float) -> np.ndarray:
    v = np.frombuffer(blob, dtype=np.int8).astype(np.float32) * float(scale)
    norma = float(np.linalg.norm(v))
    if norma > 1e-12:
        v /= norma
    return v


def _serializar_vetor(vec: np.ndarray, *, dtype: str = "float32") -> tuple[float, bytes]:
    v = np.asarray(vec, dtype=np.float32)
    norma = float(np.linalg.norm(v))
    if norma > 1e-12:
        v = v / norma
    if dtype == "int8":
        return _quantizar_int8(v)
    if dtype == "float16":
        return 1.0, v.astype(np.float16).tobytes()
    return 1.0, v.astype(np.float32).tobytes()


def _desserializar_vetor(blob: bytes, scale: float, dim: int) -> np.ndarray:
    n_bytes = len(blob)
    if n_bytes == dim * 4:
        v = np.frombuffer(blob, dtype=np.float32).copy()
    elif n_bytes == dim * 2:
        v = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
    else:
        return _dequantizar_int8(blob, scale)
    norma = float(np.linalg.norm(v))
    if norma > 1e-12:
        v /= norma
    return v


def precomputar_embeddings_unidades(
    db_path: Path,
    embedder: Any,
    *,
    batch_size: int = 32,
    dtype: str = "float32",
    recriar: bool = False,
) -> int:
    """Pré-computa embeddings das unidades segmentadas em ``db_path`` (padrão ``float32`` sem quantização)."""
    conn = sqlite3.connect(str(db_path))
    try:
        if recriar:
            conn.execute("DROP TABLE IF EXISTS unidades_embeddings")
            conn.execute("DROP TABLE IF EXISTS unidades_chunks")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS unidades_embeddings ("
            "texto_hash TEXT PRIMARY KEY, dim INTEGER NOT NULL, "
            "scale REAL NOT NULL, vetor BLOB NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS unidades_chunks ("
            "texto_hash TEXT NOT NULL, chunk_id INTEGER NOT NULL, "
            "PRIMARY KEY (texto_hash, chunk_id))"
        )
        existentes = {
            row[0] for row in conn.execute("SELECT texto_hash FROM unidades_embeddings").fetchall()
        }
        cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)").fetchall()}
        col_guia = "guide" if "guide" in cols else "guia"
        rows = conn.execute(
            f"SELECT id, COALESCE({col_guia}, ''), COALESCE(capitulo, ''), COALESCE(titulo, ''), COALESCE(corpo, '') "  # noqa: S608
            "FROM chunks"
        ).fetchall()
        pendentes: dict[str, str] = {}
        vinculos: list[tuple[str, int]] = []
        for chunk_id, guia, capitulo, titulo, corpo in rows:
            partes = [p for p in (guia, capitulo, titulo) if p]
            cabecalho = " › ".join(partes) if partes else f"chunk {chunk_id}"
            corpo_norm = _normalizar_tabelas_markdown(corpo.strip())
            if not corpo_norm:
                continue
            for u in _segmentar_unidades([(1, cabecalho, corpo_norm)]):
                txt = (u.texto_scoring or u.texto)[:280]
                h = _hash_texto_unidade(txt)
                vinculos.append((h, int(chunk_id)))
                if h not in existentes and h not in pendentes:
                    pendentes[h] = txt
        if vinculos:
            conn.executemany(
                "INSERT OR IGNORE INTO unidades_chunks (texto_hash, chunk_id) VALUES (?, ?)",
                vinculos,
            )
            conn.commit()
        if not pendentes:
            return 0
        hashes = list(pendentes.keys())
        textos = [pendentes[h] for h in hashes]
        inseridos = 0
        for i in range(0, len(textos), batch_size):
            lote_t = textos[i : i + batch_size]
            lote_h = hashes[i : i + batch_size]
            try:
                embs = np.asarray(
                    embedder.encode(lote_t, normalize_embeddings=True, prompt_name="document"),
                    dtype=np.float32,
                )
            except TypeError:
                embs = np.asarray(
                    embedder.encode(lote_t, normalize_embeddings=True),
                    dtype=np.float32,
                )
            registros = []
            for h, vec in zip(lote_h, embs):
                scale, blob = _serializar_vetor(vec, dtype=dtype)
                registros.append((h, int(vec.shape[0]), scale, blob))
            conn.executemany(
                "INSERT OR REPLACE INTO unidades_embeddings (texto_hash, dim, scale, vetor) "
                "VALUES (?, ?, ?, ?)",
                registros,
            )
            conn.commit()
            inseridos += len(registros)
        return inseridos
    finally:
        conn.close()


def _jaccard_tokens(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class SintetizadorQFMDS:
    """Sintetizador Query-Focused Multi-Document Summarization sem LLM."""

    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        obter_modelo_embedding: Callable[[], Any] | None = None,
        max_unidades: int = 5,
        orcamento_resposta_chars: int = 950,
        mmr_lambda: float = 0.72,
    ) -> None:
        self.cfg = cfg or settings
        self._obter_modelo_embedding = obter_modelo_embedding
        self._embedder_local: Any = None
        self._max_unidades = max(1, int(max_unidades))
        self._orcamento_resposta_chars = max(200, int(orcamento_resposta_chars))
        self._mmr_lambda = float(mmr_lambda)

    def disponivel(self, timeout: float = 5.0) -> bool:
        _ = timeout
        return True

    def _obter_embedder(self) -> Any:
        if self._obter_modelo_embedding is not None:
            try:
                emb = self._obter_modelo_embedding()
                if emb is not None:
                    return emb
            except Exception:  # noqa: BLE001
                log.warning("qfmds: embedder compartilhado indisponível", exc_info=True)
        if self._embedder_local is not None:
            return self._embedder_local
        ov_dir = getattr(self.cfg, "embedding_openvino_dir", None)
        if ov_dir is not None and ov_dir.is_dir() and (ov_dir / "tokenizer.json").is_file():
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
                log.warning("qfmds: OpenVinoEmbedder indisponível em %s", ov_dir, exc_info=True)
        return None

    def _buscar_embeddings_precomputados(self, textos: list[str]) -> dict[str, np.ndarray]:
        db_path = getattr(self.cfg, "index_db", None)
        if db_path is None or not Path(db_path).is_file() or not textos:
            return {}
        hashes = [_hash_texto_unidade(t) for t in textos]
        placeholders = ",".join("?" for _ in hashes)
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    f"SELECT texto_hash, dim, scale, vetor FROM unidades_embeddings "  # noqa: S608
                    f"WHERE texto_hash IN ({placeholders})",
                    hashes,
                ).fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            return {}
        return {h: _desserializar_vetor(blob, scale, int(dim)) for h, dim, scale, blob in rows}

    def _pontuar_denso(
        self,
        pergunta: str,
        unidades: list[_Unidade],
        *,
        precomp: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        embedder = self._obter_embedder()
        if embedder is None:
            return None, None
        textos = [(u.texto_scoring or u.texto)[:280] for u in unidades]
        hashes = [_hash_texto_unidade(t) for t in textos]
        cache = precomp if precomp is not None else self._buscar_embeddings_precomputados(textos)
        faltantes_idx = [i for i, h in enumerate(hashes) if h not in cache]
        try:
            embs_faltantes: np.ndarray | None = None
            if faltantes_idx:
                textos_faltantes = [textos[i] for i in faltantes_idx]
                try:
                    embs_faltantes = np.asarray(
                        embedder.encode(textos_faltantes, normalize_embeddings=True, prompt_name="document"),
                        dtype=np.float32,
                    )
                except TypeError:
                    embs_faltantes = np.asarray(
                        embedder.encode(textos_faltantes, normalize_embeddings=True),
                        dtype=np.float32,
                    )
            try:
                emb_q = np.asarray(
                    embedder.encode([pergunta], normalize_embeddings=True, prompt_name="query")[0],
                    dtype=np.float32,
                )
            except TypeError:
                emb_q = np.asarray(
                    embedder.encode([pergunta], normalize_embeddings=True)[0],
                    dtype=np.float32,
                )
            embs_list: list[np.ndarray] = []
            pos_falt = {idx: pos for pos, idx in enumerate(faltantes_idx)}
            for i, h in enumerate(hashes):
                if h in cache:
                    embs_list.append(cache[h])
                elif embs_faltantes is not None:
                    embs_list.append(embs_faltantes[pos_falt[i]])
            embs_u = np.vstack(embs_list).astype(np.float32)
            sim_q = (embs_u @ emb_q).astype(np.float64)
            sim_uu = (embs_u @ embs_u.T).astype(np.float64)
            return sim_q, sim_uu
        except Exception:  # noqa: BLE001
            log.warning("qfmds: falha no scoring denso; usando fallback lexical", exc_info=True)
            return None, None

    def _selecionar_unidades(
        self, pergunta: str, unidades: list[_Unidade]
    ) -> list[tuple[_Unidade, float]]:
        if not unidades:
            return []
        q_norm = _normalizar_ascii(pergunta)
        q_toks = _tokens_stem(pergunta)
        u_toks = [_tokens_stem(u.texto_scoring or u.texto) for u in unidades]
        u_toks_texto = [_tokens_conteudo(u.texto) for u in unidades]

        pede_num = bool(_RE_INT_NUMERICA.search(q_norm))
        pede_lista = bool(_RE_INT_LISTA.search(q_norm))
        pede_manejo = bool(_RE_INT_MANEJO.search(q_norm))
        pede_def = bool(_RE_INT_DEFINICAO.search(q_norm))
        pede_grave = bool(_RE_GRAVE.search(q_norm)) and "leve" not in q_norm
        agravos_q = {ag for ag in _AGRAVOS_COMUNS if re.search(rf"\b{re.escape(ag)}\b", q_norm)}

        # Sinal lexical BM25/IDF local (valoriza termos raros e contexto de lead-in/cabeçalho)
        bm25_norm = _bm25_local(q_toks, u_toks)

        # Busca embeddings pré-computados (int8): se a maioria já existe em disco,
        # não truncamos em max_cand_denso e pontuamos 100% das unidades em < 2 ms!
        textos_u = [(u.texto_scoring or u.texto)[:280] for u in unidades]
        precomp = self._buscar_embeddings_precomputados(textos_u)
        n_faltantes = sum(1 for t in textos_u if _hash_texto_unidade(t) not in precomp)

        # Pré-seleção leve apenas quando há muitas unidades sem embedding pré-computado
        max_cand_denso = 10
        if n_faltantes > max_cand_denso and len(unidades) > max_cand_denso:
            pre_scores = []
            for i, u in enumerate(unidades):
                u_norm = _normalizar_ascii(u.texto_scoring or u.texto)
                prior_b = 1.0 / (1.0 + 0.15 * u.pos_bloco)
                b_pre = 0.0
                if u.pos_unidade == 0:
                    b_pre += 0.12
                if pede_num and _RE_TEM_TEMPO_OU_NUM.search(u.texto):
                    b_pre += 0.15
                if (pede_lista or pede_manejo) and u.tipo == "item":
                    b_pre += 0.14
                if pede_def and _RE_DEFINIDOR.search(u_norm):
                    b_pre += 0.12
                if "[texto extraido da figura]" in u_norm and not _RE_FIGURA_CLINICA.search(u_norm):
                    b_pre -= 0.15
                if pede_grave and _RE_SO_LEVE.search(u_norm) and not _RE_GRAVE.search(u_norm):
                    b_pre -= 0.22
                if agravos_q:
                    agravos_u = {ag for ag in _AGRAVOS_COMUNS if re.search(rf"\b{re.escape(ag)}\b", u_norm)}
                    if agravos_u and not (agravos_u & agravos_q):
                        b_pre -= 0.30
                pre_scores.append((0.70 * float(bm25_norm[i]) + 0.30 * prior_b + b_pre, -i, i))
            pre_scores.sort(reverse=True)
            keep_idx = sorted(i for _, _, i in pre_scores[:max_cand_denso])
            unidades = [unidades[i] for i in keep_idx]
            u_toks = [u_toks[i] for i in keep_idx]
            u_toks_texto = [u_toks_texto[i] for i in keep_idx]
            bm25_norm = bm25_norm[keep_idx]

        # Sinal denso (Colibri): usa vetores float32/int8 pré-computados quando disponíveis
        sim_q, sim_uu = self._pontuar_denso(pergunta, unidades, precomp=precomp)
        sim_q_max = float(sim_q.max()) if (sim_q is not None and sim_q.size) else None
        if sim_q is not None and sim_q_max is not None and sim_q_max < 0.22:
            return []
        if sim_q is not None and sim_q.size:
            d_max = float(sim_q.max())
            d_norm = np.clip(sim_q / d_max, 0.0, 1.0) if d_max > 1e-9 else np.ones_like(sim_q)
        else:
            d_norm = None

        rel_base = np.zeros(len(unidades), dtype=np.float64)
        for i, u in enumerate(unidades):
            prior_bloco = 1.0 / (1.0 + 0.15 * u.pos_bloco)
            if d_norm is not None:
                rel_base[i] = 0.62 * d_norm[i] + 0.30 * bm25_norm[i] + 0.08 * prior_bloco
            else:
                rel_base[i] = 0.80 * bm25_norm[i] + 0.20 * prior_bloco

        lexrank_norm = (
            _lexrank_query_biased(sim_uu, rel_base)
            if sim_uu is not None and len(unidades) >= 3
            else np.zeros(len(unidades), dtype=np.float64)
        )

        relevancias = np.zeros(len(unidades), dtype=np.float64)
        for i, u in enumerate(unidades):
            prior_bloco = 1.0 / (1.0 + 0.15 * u.pos_bloco)
            bonus = 0.0
            u_norm = _normalizar_ascii(u.texto_scoring or u.texto)
            if pede_num and _RE_TEM_TEMPO_OU_NUM.search(u.texto):
                bonus += 0.14
            if (pede_lista or pede_manejo) and u.tipo == "item":
                bonus += 0.12
            if pede_def and _RE_DEFINIDOR.search(u_norm):
                bonus += 0.12
            if "[texto extraido da figura]" in u_norm and not _RE_FIGURA_CLINICA.search(u_norm):
                bonus -= 0.15
            if pede_grave and _RE_SO_LEVE.search(u_norm) and not _RE_GRAVE.search(u_norm):
                bonus -= 0.22
            if agravos_q:
                u_txt_norm = _normalizar_ascii(u.texto)
                agravos_u_txt = {ag for ag in _AGRAVOS_COMUNS if re.search(rf"\b{re.escape(ag)}\b", u_txt_norm)}
                agravos_u = agravos_u_txt or {
                    ag for ag in _AGRAVOS_COMUNS if re.search(rf"\b{re.escape(ag)}\b", u_norm)
                }
                if agravos_u and not (agravos_u & agravos_q):
                    bonus -= 0.35
            if d_norm is not None:
                relevancias[i] = (
                    0.52 * d_norm[i]
                    + 0.28 * bm25_norm[i]
                    + 0.12 * lexrank_norm[i]
                    + 0.08 * prior_bloco
                    + bonus
                )
            else:
                relevancias[i] = 0.78 * bm25_norm[i] + 0.22 * prior_bloco + bonus

        # Orçamento adaptativo por intenção (objetividade: limita blocos distintos)
        if pede_lista or pede_manejo:
            max_u = max(self._max_unidades, 8)
            orcamento_chars = max(self._orcamento_resposta_chars, 1300)
            max_blocos_resp = 3
        elif pede_num or pede_def:
            max_u = min(self._max_unidades, 3)
            orcamento_chars = min(self._orcamento_resposta_chars, 700)
            max_blocos_resp = 2
        else:
            max_u = self._max_unidades
            orcamento_chars = self._orcamento_resposta_chars
            max_blocos_resp = 3

        # Seleção gulosa submodular (Facility Location + Query Coverage) com
        # relaxamento de redundância entre itens irmãos do mesmo grupo (lista/tabela).
        n_u = len(unidades)
        sim_mat = (
            np.clip(sim_uu.astype(np.float64), 0.0, 1.0)
            if sim_uu is not None
            else np.array(
                [[_jaccard_tokens(u_toks_texto[a], u_toks_texto[b]) for b in range(n_u)] for a in range(n_u)],
                dtype=np.float64,
            )
        )
        cobertura_atual = np.zeros(n_u, dtype=np.float64)

        escolhidos: list[int] = []
        usados_chars = 0
        candidatos = list(range(n_u))
        rel_lider: float | None = None
        contagem_bloco: dict[int, int] = {}

        while candidatos and len(escolhidos) < max_u:
            melhor_idx = None
            melhor_ganho = float("-inf")
            for idx in candidatos:
                u_cand = unidades[idx]
                irmao_escolhido = (
                    u_cand.grupo_id >= 0
                    and any(unidades[j].grupo_id == u_cand.grupo_id for j in escolhidos)
                )
                if escolhidos:
                    if (
                        u_cand.pos_bloco not in contagem_bloco
                        and len(contagem_bloco) >= max_blocos_resp
                    ):
                        continue
                    if (
                        pede_num
                        and len(escolhidos) >= 2
                        and _RE_TEM_VALOR_QUANTITATIVO.search(unidades[escolhidos[0]].texto)
                    ):
                        continue
                    limiar_rel = 0.50 if irmao_escolhido else 0.58
                    if rel_lider is not None and float(relevancias[idx]) < max(0.30, limiar_rel * rel_lider):
                        continue
                    if sim_q is not None and sim_q_max is not None:
                        piso_q = max(0.28, sim_q_max - 0.22) if irmao_escolhido else max(0.32, sim_q_max - 0.14)
                        if float(sim_q[idx]) < piso_q:
                            continue
                    max_sim = max(float(sim_mat[idx, j]) for j in escolhidos)
                    jac = max(_jaccard_tokens(u_toks_texto[idx], u_toks_texto[j]) for j in escolhidos)
                    if not irmao_escolhido and (max_sim >= 0.84 or jac >= 0.62):
                        continue
                    if irmao_escolhido and jac >= 0.85:
                        continue
                else:
                    max_sim = 0.0

                ganho_cov = float(np.maximum(cobertura_atual, sim_mat[:, idx]).mean() - cobertura_atual.mean())
                ganho_aspecto = (
                    0.04 / float(np.sqrt(1.0 + contagem_bloco.get(u_cand.pos_bloco, 0)))
                    if u_cand.pos_bloco < 4
                    else 0.0
                )
                # Coerência discursiva conjunta (G-FLOW): favorece continuidade na mesma
                # seção e unidades adjacentes, evitando saltos entre fontes desconexas.
                bonus_coesao = 0.0
                if escolhidos:
                    mesmo_bloco = any(unidades[j].pos_bloco == u_cand.pos_bloco for j in escolhidos)
                    adjacente = any(
                        unidades[j].pos_bloco == u_cand.pos_bloco
                        and abs(unidades[j].pos_unidade - u_cand.pos_unidade) == 1
                        for j in escolhidos
                    )
                    if adjacente:
                        bonus_coesao += 0.10
                    elif mesmo_bloco:
                        bonus_coesao += 0.05
                    elif (pede_num or pede_def) and len({unidades[j].pos_bloco for j in escolhidos}) >= 2:
                        bonus_coesao -= 0.05
                fator_red = 0.35 if irmao_escolhido else 1.0
                ganho_bruto = (
                    self._mmr_lambda * float(relevancias[idx])
                    + 0.20 * ganho_cov
                    + ganho_aspecto
                    + bonus_coesao
                    - (1.0 - self._mmr_lambda) * fator_red * max_sim
                )
                ganho = ganho_bruto / max(1.0, (len(u_cand.texto) / 160.0) ** 0.20)
                if ganho > melhor_ganho:
                    melhor_ganho = ganho
                    melhor_idx = idx
            if melhor_idx is None:
                break
            candidatos.remove(melhor_idx)
            tam = len(unidades[melhor_idx].texto) + 16
            if escolhidos and usados_chars + tam > orcamento_chars:
                continue
            if rel_lider is None:
                rel_lider = float(relevancias[melhor_idx])
            escolhidos.append(melhor_idx)
            pb_m = unidades[melhor_idx].pos_bloco
            contagem_bloco[pb_m] = contagem_bloco.get(pb_m, 0) + 1
            cobertura_atual = np.maximum(cobertura_atual, sim_mat[:, melhor_idx])
            usados_chars += tam

        return [(unidades[i], float(relevancias[i])) for i in escolhidos]

    def _realizar_resposta(
        self, pergunta: str, selecionadas: list[tuple[_Unidade, float]]
    ) -> str:
        if not selecionadas:
            return SEM_RESPOSTA

        q_norm = _normalizar_ascii(pergunta)
        pede_num = bool(_RE_INT_NUMERICA.search(q_norm))

        # Gate de respondibilidade: em perguntas de prazo/valor, se nenhuma unidade
        # selecionada contém número ou unidade temporal, sinaliza explicitamente e
        # reduz texto colateral.
        aviso_sem_num = ""
        if pede_num and not any(_RE_TEM_VALOR_QUANTITATIVO.search(u.texto) for u, _ in selecionadas):
            aviso_sem_num = (
                "Os trechos recuperados não informam explicitamente o prazo ou valor numérico "
                "solicitado. Informações relacionadas encontradas:"
            )
            selecionadas = selecionadas[:2]

        # Agrupamento facetado por seção/fonte com ordenação canônica de facetas
        lider, _ = selecionadas[0]
        grupos: dict[int, list[_Unidade]] = {}
        for u, _ in selecionadas:
            grupos.setdefault(u.pos_bloco, []).append(u)

        pede_def = bool(_RE_INT_DEFINICAO.search(q_norm))
        pede_manejo = bool(_RE_INT_MANEJO.search(q_norm))

        def _prioridade_faceta(pb: int) -> tuple[int, int, int]:
            cab_n = _normalizar_ascii(grupos[pb][0].cabecalho)
            prio = 5
            if pede_def or "criterios" in q_norm:
                if "suspeito" in cab_n:
                    prio = 0
                elif "confirmado" in cab_n and "clinico" not in cab_n:
                    prio = 1
                elif "clinico-epidemiologico" in cab_n or "clinico epidemiologico" in cab_n:
                    prio = 2
                elif "descartado" in cab_n:
                    prio = 3
            elif pede_manejo:
                if any(w in cab_n for w in ("assistencia", "internacao", "algoritmo", "grave", "sinais de alerta")):
                    prio = 0
                elif "antibiotic" in cab_n:
                    prio = 1
                elif any(w in cab_n for w in ("exame", "vigilancia", "monitoramento")):
                    prio = 2
                elif _RE_SO_LEVE.search(cab_n) or "amoxicilina" in cab_n:
                    prio = 4
            return (prio, 0 if pb == lider.pos_bloco else 1, pb)

        ordem_blocos = sorted(grupos.keys(), key=_prioridade_faceta)
        mostrar_subtitulo = len(ordem_blocos) >= 2
        chaves_sel = {(u.pos_bloco, u.pos_unidade) for u, _ in selecionadas}

        def _limpar_ruido_editorial(txt: str) -> str:
            t = _RE_CITACAO_INLINE.sub("", txt)
            t = _RE_REF_CRUZADA.sub("", t)
            t = _RE_CONECTOR_FINAL.sub("", t.rstrip())
            return re.sub(r"\s+", " ", t).strip()

        def _citar(u: _Unidade) -> str:
            txt = _limpar_ruido_editorial(u.texto)
            if (u.pos_bloco, u.pos_unidade - 1) not in chaves_sel:
                m_orf = _RE_MARCADOR_ORFAO.match(txt)
                if m_orf:
                    resto = txt[m_orf.end() :].lstrip()
                    if resto:
                        txt = resto[0].upper() + resto[1:]
            if txt.endswith((".", "!", "?", ";")):
                return f"{txt[:-1]} [Fonte {u.fonte_n}]{txt[-1]}"
            return f"{txt} [Fonte {u.fonte_n}]."

        secoes_renderizadas: list[str] = []
        ultimo_subtitulo = ""
        for pb in ordem_blocos:
            itens_bloco = sorted(grupos[pb], key=lambda u: u.pos_unidade)
            sub = _formatar_subtitulo(itens_bloco[0].cabecalho)
            linhas_bloco: list[str] = []
            if mostrar_subtitulo and sub and sub != ultimo_subtitulo:
                # Evita repetir se o próprio primeiro texto já abre com o título
                if not _normalizar_ascii(itens_bloco[0].texto).startswith(_normalizar_ascii(sub)[:20]):
                    linhas_bloco.append(f"**{sub}**")
            ultimo_subtitulo = sub

            lead_emitido = ""
            textos_emitidos: set[str] = set()
            num_seq = 0
            for u in itens_bloco:
                if u.tipo == "item":
                    lead_norm = _normalizar_ascii(u.lead_in) if u.lead_in else ""
                    if (
                        u.lead_in
                        and u.lead_in != lead_emitido
                        and lead_norm not in textos_emitidos
                    ):
                        linhas_bloco.append(f"{u.lead_in} [Fonte {u.fonte_n}]")
                        lead_emitido = u.lead_in
                        textos_emitidos.add(lead_norm)
                    if u.numerada:
                        num_seq += 1
                        linhas_bloco.append(f"{num_seq}. {_citar(u)}")
                    else:
                        linhas_bloco.append(f"- {_citar(u)}")
                else:
                    num_seq = 0
                    linhas_bloco.append(_citar(u))
                textos_emitidos.add(_normalizar_ascii(u.texto))
            secoes_renderizadas.append("\n".join(linhas_bloco))

        corpo_final = "\n\n".join(secoes_renderizadas)
        if aviso_sem_num:
            return f"{aviso_sem_num}\n\n{corpo_final}"
        return corpo_final

    def sintetizar(self, pergunta: str, contexto: str) -> str:
        blocos = _parsear_blocos(contexto)
        if not blocos:
            return SEM_RESPOSTA
        unidades = _segmentar_unidades(blocos)
        if not unidades:
            return SEM_RESPOSTA
        selecionadas = self._selecionar_unidades(pergunta, unidades)
        return self._realizar_resposta(pergunta, selecionadas)

    def chat(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        deadline: float | None = None,
    ) -> str:
        _ = (max_tokens, deadline)
        contexto, pergunta = _extrair_contexto_e_pergunta(mensagens)
        if not contexto:
            return "ok" if pergunta.lower() == "ok" else SEM_RESPOSTA
        return self.sintetizar(pergunta, contexto)

    def chat_stream(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        deadline: float | None = None,
    ) -> Iterator[str]:
        texto = self.chat(mensagens, max_tokens=max_tokens, deadline=deadline)
        if not texto:
            return
        linhas = texto.splitlines(keepends=True)
        for linha in linhas:
            yield linha


class ClienteGeracaoAuto:
    """Usa o LLM primário quando disponível e cai automaticamente para QFMDS em falha/ausência."""

    def __init__(self, primario: ClienteLLMProtocol, fallback: SintetizadorQFMDS) -> None:
        self._primario = primario
        self._fallback = fallback

    def disponivel(self, timeout: float = 5.0) -> bool:
        _ = timeout
        return True

    def llm_primario_disponivel(self, timeout: float = 2.0) -> bool:
        return self._primario.disponivel(timeout=timeout)

    def chat(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        deadline: float | None = None,
    ) -> str:
        try:
            return self._primario.chat(mensagens, max_tokens=max_tokens, deadline=deadline)
        except LlmIndisponivel as exc:
            log.warning("geracao_modo=auto: LLM indisponível (%s); usando fallback QFMDS.", exc)
            return self._fallback.chat(mensagens, max_tokens=max_tokens, deadline=deadline)

    def chat_stream(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        deadline: float | None = None,
    ) -> Iterator[str]:
        emitiu = False
        try:
            for chunk in self._primario.chat_stream(mensagens, max_tokens=max_tokens, deadline=deadline):
                emitiu = True
                yield chunk
        except LlmIndisponivel as exc:
            if emitiu:
                raise
            log.warning("geracao_modo=auto (stream): LLM indisponível (%s); usando fallback QFMDS.", exc)
            yield from self._fallback.chat_stream(mensagens, max_tokens=max_tokens, deadline=deadline)


__all__ = ["ClienteGeracaoAuto", "SintetizadorQFMDS", "precomputar_embeddings_unidades"]
