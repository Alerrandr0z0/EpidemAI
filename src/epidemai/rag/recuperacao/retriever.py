"""
Recuperação híbrida linearizada: Colibri-32k OV INT8 (denso) + BM25S (lexical) + Fusão Convexa.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from epidemai.core.config import Settings, settings
from .lexical import BM25Lexical, sem_acento
from .openvino_export import sha256_arquivo

log = logging.getLogger(__name__)

TRECHO_UI = 1200


@dataclass
class SearchHit:
    chunk_id: int
    score: float
    titulo: str
    contexto: str
    corpo: str
    guia: str
    capitulo: str
    secao: str
    origens: list[str] = field(default_factory=list)
    pagina: int | None = None

    def como_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "titulo": self.titulo,
            "contexto": self.contexto,
            "guia": self.guia,
            "capitulo": self.capitulo,
            "secao": self.secao,
            "origens": self.origens,
            "pagina": self.pagina,
            "trecho": self.corpo[:TRECHO_UI],
        }


@dataclass
class RetrievalTrace:
    """Observação opcional dos estágios sem alterar as decisões de rank."""

    bm25: list[int] = field(default_factory=list)
    denso: list[int] = field(default_factory=list)
    fundido: list[int] = field(default_factory=list)
    filtrado: list[int] = field(default_factory=list)
    pool: list[int] = field(default_factory=list)
    selecionados: list[int] = field(default_factory=list)
    contexto: list[int] = field(default_factory=list)
    tempos_ms: dict[str, float] = field(default_factory=dict)


_ANCORAS = (
    (("janela de oportunidade",), "benefício terapêutica precoce oseltamivir até cinco dias"),
    (("shift", "rearranjo genomico"), "variações antigênicas influenza pandemia"),
    (("direito a vacina", "grupos de risco devem ser vacinados"), "indicação vacina influenza"),
)


def consulta_ancora(pergunta: str) -> str | None:
    """Consulta lexical extra para gatilhos de vocabulário do domínio, ou None."""
    alvo = sem_acento(pergunta)
    for gatilhos, ancora in _ANCORAS:
        if any(g in alvo for g in gatilhos):
            return ancora
    return None


class Retriever:
    """Busca híbrida: denso (Colibri OV INT8 / ST) + BM25S + fusão convexa."""

    _CITACAO = re.compile(r"\(brasil[^)]*\)")
    _BACKMATTER = frozenset({
        "referencias", "sumario", "lista de siglas", "glossario",
        "bibliografia", "sumario geral", "lista de siglas e abreviaturas",
    })
    _TERMOS_GENERICOS_CAP = frozenset({
        "saude", "vigilancia", "sindrome", "aguda", "grave", "doenca", "doencas",
        "febre", "virus", "outros", "sazonal", "acidental", "humana", "humano",
        "congenita", "importancia", "publica", "integrada", "respiratorios",
        "animais", "peconhentos", "acidentes", "acidente", "cronica", "cronicas",
        "infeccao", "infecciosa", "agravo", "agravos", "brasil", "sobre",
    })
    _SIGLAS_CAP = frozenset({"srag", "vsr", "hiv", "zika", "covid", "peste", "raiva", "aids"})

    def __init__(self, cfg: Settings | None = None, carregar_modelo: bool = True):
        self.cfg = cfg or settings
        if not self.cfg.index_db.exists():
            raise FileNotFoundError(
                f"índice não encontrado: {self.cfg.index_db}\n"
                "Rode: python -m epidemai.rag.indexacao.indexar"
            )
        self.db = sqlite3.connect(
            f"file:{self.cfg.index_db}?mode=ro", uri=True, check_same_thread=False
        )
        from epidemai.rag.contrato_indice import validar_indice

        try:
            self.index_identity = validar_indice(self.db, validar_contexto=False)
        except Exception:
            self.db.close()
            raise
        self._emb_model = None
        self._dedup_cache: dict[int, str] = {}
        self._lex_model: BM25Lexical | None = None
        self._V: np.ndarray | None = None
        self._ids: list[int] = []
        if "torch" in sys.modules:
            try:
                import torch

                torch.set_num_threads(self.cfg.torch_threads)
            except Exception:  # noqa: BLE001
                pass
        if carregar_modelo:
            self.carregar_embeddings()

    # ---------- BM25 ----------
    def _lexical(self) -> BM25Lexical:
        if self._lex_model is None:
            ids, textos = self._corpus()
            lex = BM25Lexical(
                k1=self.cfg.bm25_k1, b=self.cfg.bm25_b, com_stem=self.cfg.bm25_stem
            )
            lex.indexar(list(zip(ids, textos)))
            self._lex_model = lex
        return self._lex_model

    def buscar_bm25(self, pergunta: str, k: int) -> list[int]:
        """Top-k lexical via BM25S."""
        try:
            return [cid for cid, _ in self._lexical().buscar(pergunta, k)]
        except ImportError as exc:
            log.error("bm25s/PyStemmer ausentes (%s) — recuperação lexical desligada.", exc)
            return []

    # ---------- corpus & embeddings ----------
    def _corpus(self) -> tuple[list[int], list[str]]:
        """`(ids, textos)` do corpus em ordem de `id`, congelado por processo."""
        cache = getattr(self, "_corpus_cache", None)
        if cache is None:
            linhas = list(self.db.execute("SELECT id, texto FROM chunks ORDER BY id"))
            cache = self._corpus_cache = ([r[0] for r in linhas], [r[1] for r in linhas])
        return cache

    def _corpus_hash(self) -> str:
        _, docs = self._corpus()
        return hashlib.sha256("\x00".join(docs).encode("utf-8")).hexdigest()[:16]

    def _chave_cache(self, nome: str) -> Path:
        return self.cfg.cache_dir / f"emb_{nome}_{self._corpus_hash()}.npy"

    def _manifesto_embeddings(self) -> dict:
        if hasattr(self._emb_model, "metadados_manifesto"):
            extra = self._emb_model.metadados_manifesto()
            return {
                "corpus_hash": self.index_identity.corpus_hash,
                "embedding_model": self.cfg.embedding_model,
                "embedding_revision": extra.get("embedding_revision", "unknown"),
                "tokenizer_name": extra.get("tokenizer_name", "unknown"),
                "tokenizer_class": extra.get("tokenizer_class", "unknown"),
                "tokenizer_revision": extra.get("tokenizer_revision", "unknown"),
                "embed_max_length": self.cfg.embed_max_length,
                "normalizacao": "l2",
            }
        tokenizer = getattr(self._emb_model, "tokenizer", None)
        init = getattr(tokenizer, "init_kwargs", {}) or {}
        config = getattr(self._emb_model, "_model_config", None)
        return {
            "corpus_hash": self.index_identity.corpus_hash,
            "embedding_model": self.cfg.embedding_model,
            "embedding_revision": getattr(config, "_commit_hash", None) or "unknown",
            "tokenizer_name": getattr(tokenizer, "name_or_path", None) or "unknown",
            "tokenizer_class": type(tokenizer).__name__ if tokenizer is not None else "unknown",
            "tokenizer_revision": init.get("_commit_hash") or "unknown",
            "embed_max_length": self.cfg.embed_max_length,
            "normalizacao": "l2",
        }

    def revisao_embedding(self) -> str:
        """Retorna a revisão efetiva do modelo de embedding carregado."""
        if hasattr(self._emb_model, "metadados_manifesto"):
            return str(self._emb_model.metadados_manifesto().get("embedding_revision") or "unknown")
        config = getattr(self._emb_model, "_model_config", None)
        return str(getattr(config, "_commit_hash", None) or "unknown")

    def _gravar_cache_embeddings(self, cache: Path, manifesto: dict) -> None:
        caminhos: list[Path] = []
        try:
            with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npy.tmp", delete=False) as arq:
                dados_tmp = Path(arq.name)
                caminhos.append(dados_tmp)
                np.save(arq, self._V)
                arq.flush()
                os.fsync(arq.fileno())
            manifesto = {**manifesto, "arquivo_sha256": sha256_arquivo(dados_tmp)}
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=cache.parent, suffix=".json.tmp", delete=False
            ) as arq:
                meta_tmp = Path(arq.name)
                caminhos.append(meta_tmp)
                json.dump(manifesto, arq, sort_keys=True)
                arq.flush()
                os.fsync(arq.fileno())
            os.replace(dados_tmp, cache)
            os.replace(meta_tmp, cache.with_suffix(".json"))
        finally:
            for caminho in caminhos:
                caminho.unlink(missing_ok=True)

    @property
    def embeddings_carregados(self) -> bool:
        return self._V is not None

    def obter_modelo_embedding(self):
        """Retorna o executor de embeddings (OpenVINO zero-torch ou fallback SentenceTransformer)."""
        if self._emb_model is None:
            ov_dir = getattr(self.cfg, "embedding_openvino_dir", None)
            if ov_dir is not None and Path(ov_dir).is_dir() and (Path(ov_dir) / "tokenizer.json").is_file():
                try:
                    from .openvino_embedder import OpenVinoEmbedder

                    embedder = OpenVinoEmbedder(
                        ov_dir,
                        max_length=self.cfg.embed_max_length or 768,
                        threads=self.cfg.torch_threads,
                        batch_size=self.cfg.embed_batch,
                    )
                    embedder._localizar_xml()
                    self._emb_model = embedder
                    return self._emb_model
                except Exception:  # noqa: BLE001
                    log.warning(
                        "OpenVinoEmbedder indisponível em %s; usando SentenceTransformer.",
                        ov_dir,
                        exc_info=True,
                    )
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(self.cfg.torch_threads)
            self._emb_model = SentenceTransformer(self.cfg.embedding_model)
            if self.cfg.embed_max_length:
                self._emb_model.max_seq_length = self.cfg.embed_max_length
        return self._emb_model

    def carregar_embeddings(self, forcar: bool = False) -> None:
        if forcar:
            self._V = None
            self._score_cache = None
            self._sim_cache = None
        self.obter_modelo_embedding()
        ids, docs = self._corpus()
        self._ids = ids
        cache = self._chave_cache(self.cfg.embedding_model.split("/")[-1])
        esperado = self._manifesto_embeddings()
        if cache.exists() and not forcar:
            try:
                manifesto = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
                valido = (
                    all(manifesto.get(k) == v for k, v in esperado.items())
                    and manifesto.get("arquivo_sha256") == sha256_arquivo(cache)
                )
                if valido:
                    V = np.load(cache, allow_pickle=False)
                    if V.ndim == 2 and len(V) == len(ids):
                        self._V = V
                        log.info("embeddings do cache: %s %s", cache.name, V.shape)
            except (OSError, ValueError, TypeError, AttributeError):
                log.warning("manifesto ou cache incompatível: %s", cache.name)
        if self._V is None:
            self._score_cache = None
            self._sim_cache = None
            t0 = time.perf_counter()
            encode_kw: dict[str, object] = {
                "batch_size": self.cfg.embed_batch,
                "normalize_embeddings": True,
                "show_progress_bar": False,
            }
            if getattr(self._emb_model, "prompts", None):
                encode_kw["prompt_name"] = "document"
            self._V = self._emb_model.encode(docs, **encode_kw)
            try:
                self.cfg.garantir_dirs()
                self._gravar_cache_embeddings(cache, esperado)
                log.info("indexado em %.0fs -> %s", time.perf_counter() - t0, cache.name)
            except OSError as exc:
                log.warning(
                    "embedding calculado em %.0fs mas cache NÃO gravado (%s): %s",
                    time.perf_counter() - t0,
                    cache,
                    exc,
                )

    def _vetor_query(self, pergunta: str) -> np.ndarray:
        if self._V is None:
            self.carregar_embeddings()
        if getattr(self._emb_model, "prompts", None):
            return self._emb_model.encode([pergunta], normalize_embeddings=True, prompt_name="query")[0]
        return self._emb_model.encode([pergunta], normalize_embeddings=True)[0]

    def _carregar_unidades_parent_child(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Carrega matriz int8 de unidades pré-computadas (Parent-Child) se disponível no SQLite."""
        cache = getattr(self, "_unidades_pc_cache", False)
        if cache is not False:
            return cache
        if self._V is None or self._V.size == 0 or not self._ids:
            self._unidades_pc_cache = None
            return None
        dim_esperada = int(self._V.shape[1])
        id_para_pos = {cid: pos for pos, cid in enumerate(self._ids)}
        try:
            rows = self.db.execute(
                "SELECT uc.chunk_id, ue.dim, ue.scale, ue.vetor "
                "FROM unidades_chunks uc "
                "JOIN unidades_embeddings ue ON ue.texto_hash = uc.texto_hash"
            ).fetchall()
        except sqlite3.Error:
            self._unidades_pc_cache = None
            return None
        if not rows:
            self._unidades_pc_cache = None
            return None
        vetores: list[np.ndarray] = []
        scales: list[float] = []
        posicoes: list[int] = []
        for cid, dim, scale, blob in rows:
            pos = id_para_pos.get(int(cid))
            dim_i = int(dim)
            if pos is None or dim_i != dim_esperada:
                continue
            n_bytes = len(blob)
            if n_bytes == dim_i * 4:
                arr = np.frombuffer(blob, dtype=np.float32)
                norma = float(np.linalg.norm(arr))
                escala_efetiva = 1.0 / norma if norma > 1e-12 else 1.0
            elif n_bytes == dim_i * 2:
                arr = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
                norma = float(np.linalg.norm(arr))
                escala_efetiva = 1.0 / norma if norma > 1e-12 else 1.0
            elif n_bytes == dim_i:
                arr = np.frombuffer(blob, dtype=np.int8)
                norma = float(np.linalg.norm(arr.astype(np.float32))) * float(scale)
                escala_efetiva = float(scale) / norma if norma > 1e-12 else float(scale)
            else:
                continue
            vetores.append(arr)
            scales.append(escala_efetiva)
            posicoes.append(pos)
        if not vetores:
            self._unidades_pc_cache = None
            return None
        mat_u = np.vstack(vetores)
        arr_scales = np.asarray(scales, dtype=np.float32)
        arr_pos = np.asarray(posicoes, dtype=np.int32)
        self._unidades_pc_cache = (mat_u, arr_scales, arr_pos)
        return self._unidades_pc_cache

    def _scores_unidades_parent_child(self, q_vec: np.ndarray) -> np.ndarray | None:
        dados = self._carregar_unidades_parent_child()
        if dados is None:
            return None
        mat_u, arr_scales, arr_pos = dados
        u_sim = (mat_u.astype(np.float32) @ q_vec.astype(np.float32)) * arr_scales
        chunk_max = np.full(len(self._ids), -1.0, dtype=np.float32)
        np.maximum.at(chunk_max, arr_pos, u_sim)
        return chunk_max

    def _scores_brutos(self, pergunta: str) -> np.ndarray:
        """Cosseno por posição na matriz de embeddings, memoizado por consulta."""
        cache = getattr(self, "_score_cache", None)
        if cache and cache[0] == pergunta:
            return cache[1]
        q_vec = self._vetor_query(pergunta)
        v = self._V @ q_vec
        u_max = self._scores_unidades_parent_child(q_vec)
        if u_max is not None:
            v = np.maximum(v, 0.94 * u_max)
        self._score_cache = (pergunta, v)
        return v

    def _similaridade(self, pergunta: str) -> dict[int, float]:
        cache = getattr(self, "_sim_cache", None)
        if cache and cache[0] == pergunta:
            return cache[1]
        scores = self._scores_brutos(pergunta)
        sim = {self._ids[i]: float(scores[i]) for i in range(len(self._ids))}
        self._sim_cache = (pergunta, sim)
        return sim

    def buscar_denso(self, pergunta: str, k: int) -> list[int]:
        if self._V is None:
            self.carregar_embeddings()
        scores = self._scores_brutos(pergunta)
        top = np.argsort(scores)[::-1][:k]
        return [self._ids[i] for i in top]

    def warmup_embeddings(self) -> None:
        """Carrega embeddings e aquece o modelo no boot."""
        if self._V is None:
            self.carregar_embeddings()
        if self._emb_model is not None:
            self._vetor_query("aquecimento")

    def warmup_lexical(self) -> None:
        """Constrói o índice BM25 em memória no boot."""
        self._lexical()

    # ---------- filtros do pool ----------
    def _eh_backmatter(self, cid: int) -> bool:
        cache = getattr(self, "_backmatter_cache", None)
        if cache is None:
            cache = self._backmatter_cache = {}
        v = cache.get(cid)
        if v is None:
            row = self.db.execute("SELECT titulo FROM chunks WHERE id=?", (cid,)).fetchone()
            v = Retriever._normalizar(row[0] if row else "") in self._BACKMATTER
            cache[cid] = v
        return v

    def _sem_backmatter(self, ordem: list[int]) -> list[int]:
        return [cid for cid in ordem if not self._eh_backmatter(cid)]

    @staticmethod
    def _normalizar(texto: str) -> str:
        t = "".join(
            c for c in unicodedata.normalize("NFKD", texto.lower()) if not unicodedata.combining(c)
        )
        t = Retriever._CITACAO.sub(" ", t)
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t))

    def _chave_dedup(self, cid: int) -> str:
        cache = getattr(self, "_dedup_cache", None)
        if cache is None:
            cache = self._dedup_cache = {}
        k = cache.get(cid)
        if k is None:
            row = self.db.execute("SELECT corpo FROM chunks WHERE id=?", (cid,)).fetchone()
            k = hashlib.md5(self._normalizar(row[0] if row else "").encode()).hexdigest()
            cache[cid] = k
        return k

    def _shingles_dedup(self, cid: int) -> frozenset[tuple[str, ...]]:
        cache = getattr(self, "_shingle_cache", None)
        if cache is None:
            cache = self._shingle_cache = {}
        sh = cache.get(cid)
        if sh is None:
            row = self.db.execute("SELECT corpo FROM chunks WHERE id=?", (cid,)).fetchone()
            palavras = self._normalizar(row[0] if row else "").split()
            sh = (
                frozenset(zip(*(palavras[i:] for i in range(5))))
                if len(palavras) >= 5
                else frozenset()
            )
            cache[cid] = sh
        return sh

    def _eh_quase_duplicata(
        self, cid: int, aceitos: list[frozenset[tuple[str, ...]]], limiar: float
    ) -> bool:
        if not (0.0 < limiar <= 1.0):
            return False
        sh = self._shingles_dedup(cid)
        if len(sh) < 8:
            return False
        for prev in aceitos:
            if len(prev) < 8:
                continue
            uniao = len(sh | prev)
            if uniao and (len(sh & prev) / uniao) >= limiar:
                return True
        return False

    def _sem_duplicatas(self, ordem: list[int]) -> list[int]:
        vistos: set[str] = set()
        shingles_aceitos: list[frozenset[tuple[str, ...]]] = []
        limiar_jac = float(getattr(self.cfg, "pool_dedup_jaccard", 0.65))
        fica: list[int] = []
        for cid in ordem:
            k = self._chave_dedup(cid)
            if k in vistos or self._eh_quase_duplicata(cid, shingles_aceitos, limiar_jac):
                continue
            vistos.add(k)
            sh = self._shingles_dedup(cid) if 0.0 < limiar_jac <= 1.0 else frozenset()
            if len(sh) >= 8:
                shingles_aceitos.append(sh)
            fica.append(cid)
        return fica or list(ordem)

    def _aplicar_filtros_pool(self, ordem: list[int]) -> list[int]:
        if self.cfg.pool_sem_backmatter:
            ordem = self._sem_backmatter(ordem)
        if self.cfg.pool_dedup:
            ordem = self._sem_duplicatas(ordem)
        return ordem

    # ---------- coerência por agravo & vizinhos ----------
    def _indice_capitulos(self) -> dict[str, set[str]]:
        cache = getattr(self, "_cap_termos_cache", None)
        if cache is None:
            rows = list(
                self.db.execute(
                    "SELECT DISTINCT capitulo FROM chunks WHERE capitulo IS NOT NULL AND TRIM(capitulo) != ''"
                )
            )
            cache = {}
            for row in rows:
                cap = row[0] if row and isinstance(row[0], str) else ""
                if not cap:
                    continue
                cap_n = sem_acento(cap).strip()
                termos = {
                    p
                    for p in re.findall(r"[a-z0-9]+", cap_n)
                    if (len(p) >= 5 or p in self._SIGLAS_CAP) and p not in self._TERMOS_GENERICOS_CAP
                }
                if termos:
                    cache[cap_n] = termos
            self._cap_termos_cache = cache
        return cache

    def _capitulos_mencionados(self, pergunta: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9]+", sem_acento(pergunta)))
        if not tokens:
            return set()
        if "srag" in tokens:
            tokens |= {"influenza", "covid", "gripais", "respiratorios"}
        return {cap for cap, termos in self._indice_capitulos().items() if termos & tokens}

    def _aplicar_coerencia_agravo(
        self, pergunta: str, ordem: list[int], scores: dict[int, float]
    ) -> tuple[list[int], dict[int, float]]:
        penalidade = float(getattr(self.cfg, "coerencia_agravo_penalidade_convexo", 0.25) or 0.0)
        if penalidade <= 0.0 or not scores or not ordem:
            return ordem, scores
        caps_alvo = self._capitulos_mencionados(pergunta)
        if not caps_alvo:
            return ordem, scores
        rows = dict(
            list(
                self.db.execute(
                    "SELECT id, LOWER(COALESCE(capitulo, '')) FROM chunks WHERE id IN (%s)"
                    % ",".join("?" * len(ordem)),
                    ordem,
                )
            )
        )
        caps_cand = {cid: sem_acento(rows.get(cid, "")).strip() for cid in ordem}
        if not any(c in caps_alvo for c in caps_cand.values()):
            return ordem, scores
        ajustados = dict(scores)
        for cid in ordem:
            if caps_cand.get(cid) not in caps_alvo:
                ajustados[cid] = ajustados[cid] - penalidade
        nova_ordem = sorted(ordem, key=lambda cid: ajustados.get(cid, float("-inf")), reverse=True)
        return nova_ordem, ajustados

    def _expandir_vizinhos_adjacentes(
        self,
        ordem: list[int],
        scores: dict[int, float] | None,
        denso_top: list[int],
        origens: dict[int, list[str]] | None = None,
        *,
        reordenar: bool = True,
        n_pais: int = 2,
    ) -> list[int]:
        if not getattr(self.cfg, "expandir_vizinhos", True) or self._emb_model is None or not ordem:
            return ordem
        denso_set = set(denso_top)
        presentes = set(ordem)
        expandidos = list(ordem)
        pais = ordem[: max(1, int(n_pais))]
        ids_consulta = list({cid for p in pais for cid in (p - 1, p, p + 1) if cid > 0})
        meta = {
            r[0]: (r[1] or "", r[2] or "", r[3] or "", r[4] or 0)
            for r in self.db.execute(
                "SELECT id, guide, capitulo, titulo, janela FROM chunks WHERE id IN (%s)"
                % ",".join("?" * len(ids_consulta)),
                ids_consulta,
            )
        }
        for pai in pais:
            if pai not in meta:
                continue
            g_p, cap_p, tit_p, jan_p = meta[pai]
            sec_p = tit_p.split("›")[0].strip().casefold()
            for nid in (pai + 1, pai - 1):
                if nid in presentes or nid not in meta:
                    continue
                g_n, cap_n, tit_n, jan_n = meta[nid]
                if g_n != g_p or cap_n != cap_p:
                    continue
                sec_n = tit_n.split("›")[0].strip().casefold()
                mesma_sec = bool(sec_p and sec_p == sec_n)
                cont_jan = tit_n == tit_p and abs(jan_n - jan_p) == 1
                if mesma_sec or cont_jan or nid in denso_set:
                    expandidos.append(nid)
                    presentes.add(nid)
                    if scores is not None and pai in scores and nid not in scores:
                        scores[nid] = max(1e-3, scores[pai] - 0.15)
                    if origens is not None:
                        origens.setdefault(nid, ["vizinho"])
                    break
        if scores and reordenar:
            expandidos.sort(key=lambda cid: scores.get(cid, float("-inf")), reverse=True)
        return expandidos

    # ---------- fusão convexa & busca ----------
    def _buscar_pool_convexo(
        self,
        pergunta: str,
        k1: int,
        trace: RetrievalTrace | None,
        denso: list[int] | None = None,
        *,
        top_k_alvo: int | None = None,
    ) -> tuple[list[int], dict[int, float], dict[int, list[str]]]:
        """Funde Denso + BM25 via combinação convexa com normalização top-50 / P99."""
        alpha = float(getattr(self.cfg, "fusao_convexa_alpha", 0.65))
        ds = self._scores_brutos(pergunta).astype(np.float64)
        if len(ds) > 50:
            top_d = np.partition(ds, -50)[-50:]
            d_min, d_max = float(top_d.min()), float(top_d.max())
            d_norm = np.clip((ds - d_min) / max(d_max - d_min, 1e-9), 0.0, 1.0)
        else:
            d_min, d_max = float(ds.min()), float(ds.max())
            d_norm = (ds - d_min) / max(d_max - d_min, 1e-9)

        inicio = time.perf_counter()
        try:
            bs = self._lexical().buscar_scores(pergunta)
        except ImportError as exc:
            log.error("bm25s/PyStemmer ausentes (%s) — recuperação lexical desligada.", exc)
            bs = None
        bm25_top: list[int] = []
        if bs is not None and len(bs) == len(self._ids) and float(bs.max()) > 0.0:
            pos_b = bs[bs > 0]
            b_hi = float(np.percentile(pos_b, 99)) if len(pos_b) > 5 else float(bs.max())
            b_norm = np.clip(bs.astype(np.float64) / max(b_hi, 1e-9), 0.0, 1.0)
            kk = min(max(k1, 10), len(bs))
            idx_b = np.argpartition(bs, -kk)[-kk:]
            idx_b = idx_b[np.argsort(bs[idx_b])[::-1]]
            bm25_top = [self._ids[i] for i in idx_b if bs[i] > 0]
        else:
            b_norm = np.zeros_like(d_norm)
        if trace is not None:
            trace.bm25 = list(bm25_top)
            trace.tempos_ms["bm25"] = (time.perf_counter() - inicio) * 1000

        comb = alpha * d_norm + (1.0 - alpha) * b_norm
        alvo_exp = int(top_k_alvo or 0)
        n_cand = min(max(k1, 30, alvo_exp * 4), len(comb))
        idx_c = np.argpartition(comb, -n_cand)[-n_cand:]
        idx_c = idx_c[np.argsort(comb[idx_c])[::-1]]

        score: dict[int, float] = {self._ids[i]: float(comb[i]) for i in idx_c}
        id_para_pos = {cid: pos for pos, cid in enumerate(self._ids)}
        for cid in bm25_top[: max(10, alvo_exp)]:
            if cid not in score and cid in id_para_pos:
                score[cid] = float(comb[id_para_pos[cid]])

        denso_set = set(denso) if denso is not None else (set(trace.denso) if trace is not None else set())
        bm25_set = set(bm25_top)
        origens: dict[int, list[str]] = {}
        for cid in score:
            orgs = []
            if cid in denso_set:
                orgs.append("denso")
            if cid in bm25_set:
                orgs.append("bm25")
            origens[cid] = orgs or ["convexo"]

        ordem = sorted(score, key=score.__getitem__, reverse=True)
        if trace is not None:
            trace.fundido = list(ordem)
        inicio_filtros = time.perf_counter()
        ordem = self._aplicar_filtros_pool(ordem)
        if trace is not None:
            trace.filtrado = list(ordem)
            trace.tempos_ms["filtros"] = (time.perf_counter() - inicio_filtros) * 1000

        pool_lim = (
            max(self.cfg.top_k_pool, alvo_exp * 2)
            if alvo_exp > self.cfg.top_k_final
            else self.cfg.top_k_pool
        )
        pool = ordem[:pool_lim] if pool_lim > 0 else ordem
        return pool, score, origens

    def _aplicar_ancora_bm25(
        self,
        ancora: str,
        k1: int,
        top_k: int,
        selecionados: list[int],
        score: dict[int, float],
        origens: dict[int, list[str]],
    ) -> list[int]:
        """Garante vaga lexical ao conceito-âncora se apareceu no top 3 do BM25."""
        for cid in self.buscar_bm25(ancora, k1)[:3]:
            if cid in selecionados:
                continue
            if cid not in score:
                score[cid] = max(score.values(), default=1.0)
                origens[cid] = ["ancora"]
            if len(selecionados) >= top_k:
                return [*selecionados[:-1], cid]
            return [*selecionados, cid]
        return selecionados

    def _montar_hits_ordenados(
        self,
        selecionados: list[int],
        score: dict[int, float],
        origens: dict[int, list[str]],
    ) -> list[SearchHit]:
        if not selecionados:
            return []
        linhas = {
            row[0]: row[1:]
            for row in self.db.execute(
                "SELECT id, titulo, contexto, corpo, guide, capitulo, secao, pagina"
                " FROM chunks WHERE id IN (%s)" % ",".join("?" * len(selecionados)),
                selecionados,
            )
        }
        return [
            SearchHit(
                chunk_id=cid,
                score=score.get(cid, 0.0),
                titulo=linhas[cid][0] or "",
                contexto=linhas[cid][1] or "",
                corpo=linhas[cid][2] or "",
                guia=linhas[cid][3] or "",
                capitulo=linhas[cid][4] or "",
                secao=linhas[cid][5] or "",
                origens=origens.get(cid, []),
                pagina=linhas[cid][6],
            )
            for cid in selecionados
            if cid in linhas
        ]

    def _passou_gate_denso(self, pergunta: str) -> bool:
        """Pré-gate OOD no canal denso: aborta quando max(cos) < limiar."""
        limiar = getattr(self.cfg, "denso_limiar_minimo", None)
        if limiar is None or self._emb_model is None:
            return True
        scores = self._scores_brutos(pergunta)
        return len(scores) > 0 and float(np.max(scores)) >= float(limiar)

    def buscar(
        self,
        pergunta: str,
        top_k: int | None = None,
        topico: str | None = None,
        trace: RetrievalTrace | None = None,
    ) -> list[SearchHit]:
        """Recuperação híbrida linear: denso + BM25S -> fusão convexa -> coerência -> vizinhos."""
        _ = topico
        inicio_total = time.perf_counter()
        top_k = top_k or self.cfg.top_k_final
        k1 = self.cfg.top_k_denso

        inicio = time.perf_counter()
        denso = self.buscar_denso(pergunta, k1)
        if trace is not None:
            trace.denso = list(denso)
            trace.tempos_ms["denso"] = (time.perf_counter() - inicio) * 1000

        if not self._passou_gate_denso(pergunta):
            if trace is not None:
                trace.pool = []
                trace.selecionados = []
                trace.tempos_ms["total"] = (time.perf_counter() - inicio_total) * 1000
            return []

        kwargs_pool: dict = {"denso": denso}
        if top_k > self.cfg.top_k_final:
            kwargs_pool["top_k_alvo"] = top_k
        pool, score, origens = self._buscar_pool_convexo(pergunta, k1, trace, **kwargs_pool)
        if trace is not None:
            trace.pool = list(pool)
        if not pool:
            if trace is not None:
                trace.tempos_ms["total"] = (time.perf_counter() - inicio_total) * 1000
            return []

        pool_adj, score = self._aplicar_coerencia_agravo(pergunta, pool, score)
        selecionados = pool_adj[:top_k]

        ancora = consulta_ancora(pergunta)
        if ancora:
            selecionados = self._aplicar_ancora_bm25(ancora, k1, top_k, selecionados, score, origens)
        if top_k > self.cfg.top_k_final:
            selecionados = self._expandir_vizinhos_adjacentes(
                selecionados, score, denso, origens, reordenar=False, n_pais=4
            )
        else:
            selecionados = self._expandir_vizinhos_adjacentes(selecionados, score, denso, origens)
        if trace is not None:
            trace.selecionados = list(selecionados)

        hits = self._montar_hits_ordenados(selecionados, score, origens)
        if trace is not None:
            trace.tempos_ms["total"] = (time.perf_counter() - inicio_total) * 1000
        return hits

    def fechar(self) -> None:
        self.db.close()
