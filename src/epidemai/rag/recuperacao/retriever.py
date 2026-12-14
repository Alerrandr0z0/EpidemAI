"""
RETRIEVAL HÍBRIDO — denso (bekko) + BM25 + RRF + reranker PT
===========================================================
Por que este arranjo, e não outro (tudo medido em exp_frenteira_hibrida,
data/sweep/hibrido_fronteira.json, 19 perguntas com gabarito verificado):

  BM25 real ......... @1 52,6  @20 89,5  @50 100,0   0,1 ms  (§48)
  denso (bekko) ...... @1 52,6  @20 89,5             83 ms
  mMiniLM-L6-v2-pt-v2  @1 42,1  @3 84,2  @5 89,5     34,1 ms/par  (§49)

BM25 e denso erram diferente: BM25 acerta o termo exato ("prazo",
"notificar", "dt_sin_pri"), o denso acerta a paráfrase ("falecer" ->
"óbito"). A RRF não precisa saber qual é melhor — só intercala as ordens.
O ganho real do BM25 aqui NÃO é @3 (fica em 84,2): é o pool ganhar a
cobertura 17/19 -> 18/19 e o @10 ir de 89,5 para 94,7, por 0,1 ms.

O embedding é cacheado em disco com chave = hash do corpus. Sem isso,
indexar 2.164 chunks em CPU leva ~30 min e acontece a cada execução.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import time
import unicodedata
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from epidemai.core.config import Settings, settings
from .lexical import BM25Lexical, sem_acento
from . import reranker

log = logging.getLogger(__name__)

# Trecho de proveniência enviado à UI. Não entra no prompt (o prompt usa
# `texto` completo); 1.200 chars enchem o painel de fonte sem mandar o chunk
# inteiro no SSE. É só auditoria, então aumentar não muda ranking nem guard.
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
    # de onde veio, para a auditoria (§7.1 do plano exige rastreabilidade)
    origens: list[str] = field(default_factory=list)
    # página do PDF de origem; None quando o chunk veio de frontmatter ou o
    # paginador não conseguiu alinhar. A UI usa "p. N" só quando existe.
    pagina: int | None = None
    rerank_score: float | None = None

    def como_dict(self) -> dict:
        dados = {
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
        if self.rerank_score is not None:
            dados["rerank_score"] = round(self.rerank_score, 4)
        return dados


@dataclass
class RetrievalTrace:
    """Observação opcional dos estágios sem participar das decisões de rank."""

    bm25: list[int] = field(default_factory=list)
    denso: list[int] = field(default_factory=list)
    hippo: list[int] = field(default_factory=list)
    fundido: list[int] = field(default_factory=list)
    filtrado: list[int] = field(default_factory=list)
    pool_rerank: list[int] = field(default_factory=list)
    rerank: list[int] = field(default_factory=list)
    contexto: list[int] = field(default_factory=list)
    tempos_ms: dict[str, float] = field(default_factory=dict)


# Âncoras de domínio: o corpus nomeia o conceito de outro jeito. A consulta
# principal NÃO é alterada — isso mudaria o ranking do holdout. A âncora roda
# só em uma busca lexical separada e entra como última vaga se o reranker
# tiver descartado o termo exato.
_ANCORAS = (
    # "janela de oportunidade" não aparece no guia; o conceito que existe é
    # "benefício da terapêutica precoce" e "até cinco dias" (chunk 462/131).
    (("janela de oportunidade",),
     "benefício terapêutica precoce oseltamivir até cinco dias"),
    # O guia fala em "variações antigênicas" e potencial pandêmico, não em
    # shift/rearranjo (chunk 116); a consulta original não chega nele.
    (("shift", "rearranjo genomico"),
     "variações antigênicas influenza pandemia"),
    # O corpus titula a lista de grupos prioritários como "INDICAÇÃO" e não
    # repete "quem tem direito"/"grupos de risco" no corpo (chunk 164). A
    # âncora usa o vocabulário da seção, não um limiar novo de ranking.
    (("direito a vacina", "grupos de risco devem ser vacinados"),
     "indicação vacina influenza"),
)


def consulta_ancora(pergunta: str) -> str | None:
    """Consulta lexical extra para o gatilho de domínio, ou None.

    É uma consulta **separada**, não um append: a pergunta original continua
    sendo a única que o retrieval principal vê. O holdout não deve ver
    diferença nenhuma.
    """
    alvo = sem_acento(pergunta)
    for gatilhos, ancora in _ANCORAS:
        if any(g in alvo for g in gatilhos):
            return ancora
    return None


class Retriever:
    """Busca híbrida: denso (bekko) + BM25 (lexical.py) + RRF + cross-encoder."""

    def __init__(self, cfg: Settings | None = None, carregar_modelo: bool = True):
        self.cfg = cfg or settings
        if not self.cfg.index_db.exists():
            raise FileNotFoundError(
                f"índice não encontrado: {self.cfg.index_db}\n"
                "Rode: python -m epidemai.indexar"
            )
        # check_same_thread=False e' obrigatorio: o FastAPI atende cada request
        # numa thread do pool, e a conexao nasce na thread que subiu o app.
        # Sem isso o SQLite recusa com "SQLite objects created in a thread can
        # only be used in that same thread" no primeiro POST /api/chat.
        # Seguro porque a conexao e' somente-leitura (mode=ro) e todo acesso
        # passa pelo lock do RagService, que serializa as consultas.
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
        self._ce_models: dict = {}
        self._dedup_cache: dict[int, str] = {}
        self._lex_model: BM25Lexical | None = None
        self._V: np.ndarray | None = None
        self._ids: list[int] = []
        # Threads do torch: medido, não palpite (§62.24). O default desta
        # máquina é 8 e dá 1.400 ms no reranker; com 4 dá 952 ms — **−32%**,
        # com scores idênticos (`allclose` em 8 combinações), ou seja a seleção
        # de chunks e portanto o prompt são os mesmos. A máquina é híbrida
        # (4 P-cores + 4 E-cores) e o torch, com 8 threads, usa os lentos.
        #
        # Onde: aqui, e não em `_ce()`, porque é um global do torch e mudar
        # dentro do laço de request seria efeito colateral por request.
        import sys
        if self.cfg.rerank_engine != "openvino" or "torch" in sys.modules:
            try:
                import torch
                torch.set_num_threads(self.cfg.torch_threads)
            except Exception:  # noqa: BLE001
                pass
        if carregar_modelo:
            self.carregar_embeddings()

    # ---------- BM25 ----------
    def _lexical(self) -> BM25Lexical:
        """Índice lexical preguiçoso: 0,5 s de build que só é pago se a
        fusão estiver ligada. O cache em disco é DESNECESSÁRIO de propósito
        (ver lexical.py)."""
        if self._lex_model is None:
            ids, textos = self._corpus()
            lex = BM25Lexical(k1=self.cfg.bm25_k1, b=self.cfg.bm25_b,
                              com_stem=self.cfg.bm25_stem)
            lex.indexar(list(zip(ids, textos)))
            self._lex_model = lex
        return self._lex_model

    def buscar_bm25(self, pergunta: str, k: int) -> list[int]:
        """Top-k lexical. Nunca falhar em silêncio: um 0% aqui é bug, não
        resultado (a lição do FTS5 engolindo o '?')."""
        try:
            return [cid for cid, _ in self._lexical().buscar(pergunta, k)]
        except ImportError as e:
            log.error("bm25s/PyStemmer ausentes (%s) — recuperação lexical "
                      "desligada; com fusao=rrf o pipeline degrada para "
                      "denso puro. Instale: uv pip install bm25s PyStemmer", e)
            return []

    # ---------- corpus ----------
    def _corpus(self) -> tuple[list[int], list[str]]:
        """`(ids, textos)` do corpus, na ordem de `id`. Lido **uma vez** por
        processo e compartilhado por todo mundo.

        Correção 2026-10-17: o mesmo `SELECT texto FROM chunks ORDER BY id` era
        executado em quatro lugares — `_chave_cache` (via `_corpus_hash`),
        `carregar_embeddings` (duas vezes: uma para o hash, outra para o
        encode), `_lexical` (que ainda trazia o `id` junto) e o `SELECT id`
        que preenche `self._ids`. Quatro fontes de verdade para o mesmo par
        (id, texto) que nada mantinha em sincronia: um `ORDER BY` divergente ou
        uma linha trocada entre dois deles alinharia `self._ids` contra `self._V`
        sem nenhum aviso, e o sintoma seriaSimilaridade de outro chunk.

        O invariante que fica explícito aqui: **o corpus é congelado por
        processo**. Isso já era verdade na prática — `self._V` e o cross-
        encoder também são memos de processo, e o `ORDER BY id` garante que o
        cache em disco não muda de significado. Tornado isso explícito, um
        reindexar precisa reiniciar o serviço, e é o comportamento correto.
        """
        cache = getattr(self, "_corpus_cache", None)
        if cache is None:
            linhas = list(self.db.execute(
                "SELECT id, texto FROM chunks ORDER BY id"))
            cache = self._corpus_cache = (
                [r[0] for r in linhas], [r[1] for r in linhas])
        return cache

    def _corpus_hash(self) -> str:
        """SHA dos textos do corpus, para invalidar o cache de embeddings.

        Espelha `cache_dir/emb_<modelo>_<hash>.npy`: mudar qualquer `texto`
        invalida os embeddings, e mexer em qualquer outro campo não — que é o
        desejado, porque o embed só depende do texto.
        """
        _, docs = self._corpus()
        return hashlib.sha256("\x00".join(docs).encode("utf-8")).hexdigest()[:16]

    def _chave_cache(self, nome: str) -> Path:
        h = self._corpus_hash()
        return self.cfg.cache_dir / f"emb_{nome}_{h}.npy"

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

    @staticmethod
    def _hash_arquivo(caminho: Path) -> str:
        h = hashlib.sha256()
        with caminho.open("rb") as arquivo:
            for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
                h.update(bloco)
        return h.hexdigest()

    def _gravar_cache_embeddings(self, cache: Path, manifesto: dict) -> None:
        """Escreve dados e manifesto separadamente; hash detecta interrupção."""
        caminhos: list[Path] = []
        try:
            with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npy.tmp", delete=False) as arq:
                dados_tmp = Path(arq.name)
                caminhos.append(dados_tmp)
                np.save(arq, self._V)
                arq.flush()
                os.fsync(arq.fileno())
            manifesto = {**manifesto, "arquivo_sha256": self._hash_arquivo(dados_tmp)}
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache.parent,
                                             suffix=".json.tmp", delete=False) as arq:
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
        """Retorna o executor de embeddings compartilhável (OpenVINO zero-torch ou SentenceTransformer)."""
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
                valido = (all(manifesto.get(k) == v for k, v in esperado.items())
                          and manifesto.get("arquivo_sha256") == self._hash_arquivo(cache))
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
            # O cache é otimização, não requisito. Se o diretório for
            # somente-leitura (volume montado :ro), gravar falha — e antes
            # isso derrubava o serviço DEPOIS de 4 min de encode. Melhor
            # seguir sem cache e avisar.
            try:
                self.cfg.garantir_dirs()
                self._gravar_cache_embeddings(cache, esperado)
                log.info("indexado em %.0fs -> %s", time.perf_counter() - t0, cache.name)
            except OSError as e:
                log.warning(
                    "embedding calculado em %.0fs mas o cache NÃO foi gravado "
                    "(%s): %s. O próximo start paga a carga de novo.",
                    time.perf_counter() - t0, cache, e)

    def _vetor_query(self, pergunta: str) -> np.ndarray:
        if self._V is None:
            self.carregar_embeddings()
        if getattr(self._emb_model, "prompts", None):
            return self._emb_model.encode([pergunta], normalize_embeddings=True, prompt_name="query")[0]
        return self._emb_model.encode([pergunta], normalize_embeddings=True)[0]

    def _similaridade(self, pergunta: str) -> dict[int, float]:
        """Cosseno de cada chunk contra a pergunta, por id.

        Chamada UMA vez por `buscar`, só no ramo `fusao != "rrf"`, e memoizada
        porque `buscar` precisa dela logo depois de `buscar_denso` ter feito o
        mesmo encode + o mesmo produto matricial (≈30 ms de inferência que
        seria dobrada sem isso).

        Correção 2026-10-17: o comentário anterior dizia que `buscar_denso`
        "calcula o mesmo vetor e o mesmo produto matricial" e que por isso a
        memoização existia — mas `buscar_denso` **não** consultava a memoização,
        só recalculava. O comentário descrevia uma intenção que o código não
        tinha. Agora as duas funções dividem o mesmo caminho.
        """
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

    def _scores_brutos(self, pergunta: str) -> np.ndarray:
        """Cosseno por posição na matriz de embeddings (não por id).

        Fator comum entre `buscar_denso` e `_similaridade`: uma única
        passagem. Antes cada uma fazia `self._V @ self._vetor_query(...)`,
        que inclui o encode da pergunta (~30 ms em CPU) — dobrado no caminho
        `fusao=rrf`, que é o de produção.
        """
        cache = getattr(self, "_score_cache", None)
        if cache and cache[0] == pergunta:
            return cache[1]
        v = self._V @ self._vetor_query(pergunta)
        self._score_cache = (pergunta, v)
        return v

    # ---------- rerank ----------
    def _ce(self, nome: str, trust: bool, max_len: int, dtype: str | None = None):
        """CrossEncoder por nome, com cache — a cascata (§49) usa dois.

        A janela nunca pode passar de max_position_embeddings-2: o tokenizer
        do mMiniLM-PT-v2 declara 514 e o XLM-R estoura além disso ("index 514
        out of bounds"). A guarda existe porque o default do tokenizer pode
        ser maior que a janela real do modelo; o config já manda 512.

        `dtype` é explícito porque o DEFAULT É ARMADILHA: o torch é fp32, mas o
        `gte-multilingual-reranker-base` declara `torch_dtype: float16` no
        próprio config e sai em meia precisão — nesta CPU (AVX2+VNNI, sem
        FP16 de hardware) isso custa 4,6x (§41). Verificado nos três modelos:
        bekko fp32, pt-v2 fp32, gte fp16. `cfg.rerank_dtype` manda float32.
        """
        cache = getattr(self, "_ce_models", None)
        if cache is None:      # construções manuais (avaliar.py) sem __init__
            cache = self._ce_models = {}
        if nome not in cache:
            cache[nome] = reranker.obter_cross_encoder_compartilhado(
                nome,
                trust_remote=trust,
                max_length=max_len,
                dtype=dtype or getattr(self.cfg, "rerank_dtype", ""),
                torch_threads=getattr(self.cfg, "torch_threads", 0),
            )
        return cache[nome]

    def _pontuar(self, ce, pergunta: str, docs: list[int]) -> np.ndarray:
        textos = dict(self.db.execute(
            "SELECT id, texto FROM chunks WHERE id IN (%s)"
            % ",".join("?" * len(docs)), docs))
        pares = [(pergunta, textos.get(c, "")) for c in docs]
        return np.asarray(ce.predict(pares, batch_size=self.cfg.rerank_batch,
                                     show_progress_bar=False))

    def _openvino(self):
        motor = getattr(self, "_openvino_model", None)
        if motor is None:
            motor = self._openvino_model = reranker.obter_openvino_reranker_compartilhado(self.cfg)
        return motor

    def reranker_status(self) -> dict[str, object]:
        """Inspeciona os caches sem provocar carregamento de modelo."""
        engine = self.cfg.rerank_engine
        if engine == "openvino":
            motor = getattr(self, "_openvino_model", None)
            if motor is not None and hasattr(motor, "status"):
                status = motor.status()
            else:
                status = {"engine": "openvino", "model": self.cfg.cross_encoder_model,
                          "model_dir": str(self.cfg.openvino_model_dir), "experimental": False,
                          "precision": "int8", "loaded": False}
        else:
            status = {"engine": "cross-encoder", "model": self.cfg.cross_encoder_model,
                      "experimental": False, "backend": "unknown", "precision": "unknown",
                      "loaded": self.cfg.cross_encoder_model in getattr(self, "_ce_models", {})}
        status["enabled"] = self.cfg.rerank_enabled
        status["second_stage_loaded"] = bool(
            self.cfg.rerank_2_model
            and self.cfg.rerank_2_model in getattr(self, "_ce_models", {}))
        return status

    def warmup_reranker(self) -> dict[str, object]:
        if not self.cfg.rerank_enabled:
            return self.reranker_status()
        if self.cfg.rerank_engine == "openvino":
            try:
                self._openvino().predict([("aquecimento", "texto de aquecimento")], batch_size=1)
            except (FileNotFoundError, RuntimeError, ModuleNotFoundError) as exc:
                if isinstance(exc, ModuleNotFoundError) and not (
                    exc.name == "openvino" or (exc.name or "").startswith("openvino.")
                ):
                    raise
                log.warning("warmup OpenVINO falhou (%s), fallback para cross-encoder", exc)
                self.cfg = dataclasses.replace(self.cfg, rerank_engine="cross-encoder")
                ce = self._ce(self.cfg.cross_encoder_model, self.cfg.rerank_trust_remote,
                              self.cfg.rerank_max_length)
                ce.predict([("aquecimento", "texto de aquecimento")], batch_size=1, show_progress_bar=False)
        else:
            ce = self._ce(self.cfg.cross_encoder_model, self.cfg.rerank_trust_remote,
                          self.cfg.rerank_max_length)
            ce.predict([("aquecimento", "texto de aquecimento")], batch_size=1,
                       show_progress_bar=False)
        if self.cfg.rerank_2_model and self.cfg.rerank_2_k > 0:
            ce2 = self._ce(self.cfg.rerank_2_model, self.cfg.rerank_2_trust_remote,
                           self.cfg.rerank_2_max_length)
            ce2.predict([("aquecimento", "texto de aquecimento")], batch_size=1,
                        show_progress_bar=False)
        return self.reranker_status()

    def _hippo(self):
        bundle = getattr(self, "_hippo_bundle", None)
        if bundle is None:
            from .hippo import construir_grafo, carregar_lexico
            corpus = list(self.db.execute("SELECT id, corpo FROM chunks ORDER BY id"))
            lex = carregar_lexico()
            W, ents, chunk_ent = construir_grafo(corpus, lex)
            bundle = self._hippo_bundle = (W, ents, chunk_ent, lex)
        return bundle

    def warmup_embeddings(self) -> None:
        """Carrega embeddings e compila o modelo OpenVINO no boot."""
        if self._V is None:
            self.carregar_embeddings()
        if self._emb_model is not None:
            self._vetor_query("aquecimento")

    def warmup_lexical(self) -> None:
        """Constrói o índice BM25 em memória no boot."""
        if getattr(self.cfg, "fusao", "rrf") == "rrf":
            self._lexical()

    def _rerank_com_scores(
        self, pergunta: str, candidatos: list[int], k: int
    ) -> tuple[list[int], dict[int, float]]:
        """Ordena candidatos via Cross-Encoder e devolve (ordem, mapa de scores)."""
        if not self.cfg.rerank_enabled or not candidatos:
            return candidatos[:k], {}
        scores = None
        if getattr(self.cfg, "rerank_engine", "cross-encoder") == "openvino":
            try:
                ov_motor = self._openvino()
                textos = dict(self.db.execute(
                    "SELECT id, texto FROM chunks WHERE id IN (%s)"
                    % ",".join("?" * len(candidatos)), candidatos))
                pares = [(pergunta, textos.get(c, "")) for c in candidatos]
                ov_batch = getattr(self.cfg, "openvino_rerank_batch", self.cfg.rerank_batch)
                scores = ov_motor.predict(pares, batch_size=ov_batch)
            except (FileNotFoundError, RuntimeError, ModuleNotFoundError) as exc:
                if isinstance(exc, ModuleNotFoundError) and not (
                    exc.name == "openvino" or (exc.name or "").startswith("openvino.")
                ):
                    raise
                log.warning("OpenVINO indisponível (%s), utilizando fallback para cross-encoder", exc)
                self.cfg = dataclasses.replace(self.cfg, rerank_engine="cross-encoder")
                scores = None

        if scores is None:
            ce = self._ce(self.cfg.cross_encoder_model,
                          self.cfg.rerank_trust_remote,
                          self.cfg.rerank_max_length)
            scores = self._pontuar(ce, pergunta, candidatos)
        ce_scores = {candidatos[i]: float(scores[i]) for i in range(len(candidatos))}
        ordem = [candidatos[i] for i in np.argsort(scores)[::-1]]

        if self.cfg.rerank_2_model and self.cfg.rerank_2_k > 0:
            k2 = min(self.cfg.rerank_2_k, len(ordem))
            ce2 = self._ce(self.cfg.rerank_2_model,
                           self.cfg.rerank_2_trust_remote,
                           self.cfg.rerank_2_max_length)
            s2 = self._pontuar(ce2, pergunta, ordem[:k2])
            for i in range(k2):
                ce_scores[ordem[i]] = float(s2[i])
            topo = [ordem[:k2][i] for i in np.argsort(s2)[::-1]]
            ordem = topo + ordem[k2:]        # nada é perdido, só atrasado
        ordem, ce_scores = self._aplicar_coerencia_agravo(pergunta, ordem, ce_scores)
        return ordem[:k], ce_scores

    def rerank(self, pergunta: str, candidatos: list[int], k: int) -> list[int]:
        """1º reranker ordena o pool inteiro; 2º (opcional, cascata §49)
        reordena só os K primeiros — o score de um par não depende do
        conjunto, então cortar antes não muda o score de ninguém."""
        ordem, _ = self._rerank_com_scores(pergunta, candidatos, k)
        return ordem

    # ---------- pipeline completo ----------
    _CITACAO = re.compile(r"\(brasil[^)]*\)")

    # Seções de bibliografia/backmatter (§51). O título normalizado é
    # exatamente um destes — é a seção de referências do PDF, não conteúdo.
    # 139 chunks (6,3% do corpus) e ZERO deles é resposta de qualquer uma
    # das 19 perguntas de vigilância. Deixar eles no pool faz o reranker
    # gastar score (e o prompt gastar prefill) com citações.
    _BACKMATTER = frozenset({
        "referencias", "sumario", "lista de siglas", "glossario",
        "bibliografia", "sumario geral", "lista de siglas e abreviaturas",
    })

    def _eh_backmatter(self, cid: int) -> bool:
        cache = getattr(self, "_backmatter_cache", None)
        if cache is None:
            cache = self._backmatter_cache = {}
        v = cache.get(cid)
        if v is None:
            row = self.db.execute("SELECT titulo FROM chunks WHERE id=?",
                                  (cid,)).fetchone()
            v = Retriever._normalizar(row[0] if row else "") in self._BACKMATTER
            cache[cid] = v
        return v

    _AGRAVOS_NAO_RESPIRATORIOS = {
        "dengue", "chikungunya", "zika", "tuberculose", "hanseniase", "meningite",
        "meningococica", "malaria", "leptospirose", "raiva", "peste", "colera",
        "botulismo", "chagas", "leishmaniose", "esporotricose", "histoplasmose",
        "varicela", "sarampo", "rubeola", "tetano", "coqueluche", "difteria",
        "febre amarela", "febre maculosa", "poliomielite", "caxumba", "rotavirose",
        "ofidico", "escorpionismo", "araneismo",
    }

    def _eh_incompativel_com_topico(self, cid: int, topico: str | None) -> bool:
        if not topico:
            return False
        cache = getattr(self, "_capitulo_cache", None)
        if cache is None:
            rows = self.db.execute(
                "SELECT id, LOWER(COALESCE(capitulo, '')) FROM chunks"
            ).fetchall()
            cache = self._capitulo_cache = dict(rows)
        cap = cache.get(cid, "")
        if not cap:
            return False

        topico_u = topico.upper()
        if topico_u in {"SRAG", "COVID-19", "INFLUENZA", "VSR"}:
            return any(a in cap for a in self._AGRAVOS_NAO_RESPIRATORIOS)

        for a in self._AGRAVOS_NAO_RESPIRATORIOS:
            if a in topico.lower():
                if any(r in cap for r in ("influenza", "covid", "sindrome gripal", "respiratorio")):
                    return True
                outros = self._AGRAVOS_NAO_RESPIRATORIOS - {a}
                if a in {"dengue", "chikungunya", "zika"}:
                    outros = outros - {"dengue", "chikungunya", "zika"}
                return any(o in cap for o in outros)
        return False

    def _sem_backmatter(self, ordem: list[int]) -> list[int]:
        return [cid for cid in ordem if not self._eh_backmatter(cid)]

    @staticmethod
    def _normalizar(texto: str) -> str:
        """Identidade textual: minúsculo, sem acento, sem citação
        "(Brasil, 2020o)", sem pontuação, espaços colapsados.

        O corpus INTEIRO, não um prefixo: as definições de caso de dengue,
        chikungunya e Zika começam com a mesma frase ("Indivíduo que resida em
        área onde se registrem casos de...") e uma chave de 300 caracteres
        fundia as três em uma — apagando conteúdo diferente e chegando a
        descartar o próprio ouro da dengue do pool."""
        t = "".join(c for c in unicodedata.normalize("NFKD", texto.lower())
                    if not unicodedata.combining(c))
        t = Retriever._CITACAO.sub(" ", t)
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t))

    def _chave_dedup(self, cid: int) -> str:
        cache = getattr(self, "_dedup_cache", None)
        if cache is None:
            cache = self._dedup_cache = {}
        k = cache.get(cid)
        if k is None:
            row = self.db.execute("SELECT corpo FROM chunks WHERE id=?",
                                  (cid,)).fetchone()
            k = hashlib.md5(self._normalizar(row[0] if row else "").encode()
                            ).hexdigest()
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
        """Mantém o primeiro representante de cada texto idêntico ou quase idêntico."""
        vistos: set[str] = set()
        shingles_aceitos: list[frozenset[tuple[str, ...]]] = []
        limiar_jac = float(getattr(self.cfg, "pool_dedup_jaccard", 0.50))
        fica: list[int] = []
        for cid in ordem:
            k = self._chave_dedup(cid)
            if k in vistos:
                continue
            if self._eh_quase_duplicata(cid, shingles_aceitos, limiar_jac):
                continue
            vistos.add(k)
            sh = self._shingles_dedup(cid) if 0.0 < limiar_jac <= 1.0 else frozenset()
            if len(sh) >= 8:
                shingles_aceitos.append(sh)
            fica.append(cid)
        return fica or list(ordem)

    def _aplicar_filtros_pool(
        self, ordem: list[int], top_k: int, topico: str | None
    ) -> list[int]:
        """Remove backmatter, duplicatas e itens incompatíveis com o tópico ativo."""
        if self.cfg.pool_sem_backmatter:
            ordem = self._sem_backmatter(ordem)
        if self.cfg.pool_dedup:
            ordem = self._sem_duplicatas(ordem)
        if topico:
            ordem_filtrada = [
                cid for cid in ordem if not self._eh_incompativel_com_topico(cid, topico)
            ]
            if len(ordem_filtrada) >= top_k:
                ordem = ordem_filtrada
        return ordem

    def _fundir_hippo(
        self,
        pergunta: str,
        score: dict[int, float],
        origens: dict[int, list[str]],
        trace: RetrievalTrace | None,
    ) -> None:
        """Executa expansão HippoRAG via PageRank personalizado quando habilitada."""
        if not getattr(self.cfg, "hippo_enabled", False):
            return
        from .hippo import sementes_da_pergunta, difundir_pagerank, ranquear_chunks

        W, ents, chunk_ent, lex = self._hippo()
        sem_nomes = sementes_da_pergunta(pergunta, ents, lex)
        if not sem_nomes:
            return
        sem_idx = {ents[k]: w for k, w in sem_nomes.items() if k in ents}
        p = difundir_pagerank(sem_idx, W)
        hippo = ranquear_chunks(
            p, chunk_ent, excluir=set(score), top_k=self.cfg.hippo_top_k
        )
        for pos, (cid, _) in enumerate(hippo, start=1):
            score[cid] = 1.0 / (self.cfg.rrf_k + pos)
            origens[cid] = ["hippo"]
        if trace is not None:
            trace.hippo = [cid for cid, _ in hippo]

    _TERMOS_GENERICOS_CAP = frozenset({
        "saude", "vigilancia", "sindrome", "aguda", "grave", "doenca", "doencas",
        "febre", "virus", "outros", "sazonal", "acidental", "humana", "humano",
        "congenita", "importancia", "publica", "integrada", "respiratorios",
        "animais", "peconhentos", "acidentes", "acidente", "cronica", "cronicas",
        "infeccao", "infecciosa", "agravo", "agravos", "brasil", "sobre",
    })
    _SIGLAS_CAP = frozenset({"srag", "vsr", "hiv", "zika", "covid", "peste", "raiva", "aids"})

    def _indice_capitulos(self) -> dict[str, set[str]]:
        cache = getattr(self, "_cap_termos_cache", None)
        if cache is None:
            rows = list(self.db.execute("SELECT DISTINCT capitulo FROM chunks WHERE capitulo IS NOT NULL AND TRIM(capitulo) != ''"))
            cache = {}
            for row in rows:
                cap = row[0] if row and isinstance(row[0], str) else ""
                if not cap:
                    continue
                cap_n = sem_acento(cap).strip()
                palavras = re.findall(r"[a-z0-9]+", cap_n)
                termos = {
                    p for p in palavras
                    if (len(p) >= 5 or p in self._SIGLAS_CAP) and p not in self._TERMOS_GENERICOS_CAP
                }
                if termos:
                    cache[cap_n] = termos
            self._cap_termos_cache = cache
        return cache

    def _capitulos_mencionados(self, pergunta: str) -> set[str]:
        p_norm = sem_acento(pergunta)
        tokens = set(re.findall(r"[a-z0-9]+", p_norm))
        if not tokens:
            return set()
        return {
            cap for cap, termos in self._indice_capitulos().items()
            if termos & tokens
        }

    def _aplicar_coerencia_agravo(
        self,
        pergunta: str,
        ordem: list[int],
        ce_scores: dict[int, float],
        *,
        penalidade_override: float | None = None,
    ) -> tuple[list[int], dict[int, float]]:
        penalidade = (
            float(penalidade_override)
            if penalidade_override is not None
            else float(getattr(self.cfg, "coerencia_agravo_penalidade", 0.0) or 0.0)
        )
        if penalidade <= 0.0 or not ce_scores or not ordem:
            return ordem, ce_scores
        caps_alvo = self._capitulos_mencionados(pergunta)
        if not caps_alvo:
            return ordem, ce_scores
        rows = dict(list(self.db.execute(
            "SELECT id, LOWER(COALESCE(capitulo, '')) FROM chunks WHERE id IN (%s)" % ",".join("?" * len(ordem)),
            ordem,
        )))
        caps_cand = {cid: sem_acento(rows.get(cid, "")).strip() for cid in ordem}
        if not any(c in caps_alvo for c in caps_cand.values()):
            return ordem, ce_scores
        ajustados = dict(ce_scores)
        for cid in ordem:
            if caps_cand.get(cid) not in caps_alvo:
                ajustados[cid] = ajustados[cid] - penalidade
        nova_ordem = sorted(ordem, key=lambda cid: ajustados.get(cid, float("-inf")), reverse=True)
        return nova_ordem, ajustados

    def _expandir_vizinhos_adjacentes(
        self, ordem: list[int], ce_scores: dict[int, float], denso_top: list[int]
    ) -> list[int]:
        if not getattr(self.cfg, "expandir_vizinhos", True) or self._emb_model is None or not ordem:
            return ordem
        denso_set = set(denso_top)
        presentes = set(ordem)
        expandidos = list(ordem)
        pais = ordem[:2]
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
                cont_jan = (tit_n == tit_p and abs(jan_n - jan_p) == 1)
                if mesma_sec or cont_jan or nid in denso_set:
                    expandidos.append(nid)
                    presentes.add(nid)
                    if pai in ce_scores and nid not in ce_scores:
                        ce_scores[nid] = ce_scores[pai] - 0.15
                    break
        if ce_scores:
            expandidos.sort(
                key=lambda cid: ce_scores.get(cid, float("-inf")),
                reverse=True,
            )
        return expandidos

    def _buscar_pool_convexo(
        self,
        pergunta: str,
        k1: int,
        top_k: int,
        topico: str | None,
        trace: RetrievalTrace | None,
    ) -> tuple[list[int], dict[int, float], dict[int, list[str]]]:
        """Funde Denso + BM25 via Combinação Convexa com normalização top-50 / P99 (Bruch et al., TOIS 2023)."""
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
        bs = self._lexical().buscar_scores(pergunta)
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
        n_cand = min(max(k1, 30), len(comb))
        idx_c = np.argpartition(comb, -n_cand)[-n_cand:]
        idx_c = idx_c[np.argsort(comb[idx_c])[::-1]]

        score: dict[int, float] = {self._ids[i]: float(comb[i]) for i in idx_c}
        for cid in bm25_top[:10]:
            if cid not in score:
                pos_id = self._ids.index(cid)
                score[cid] = float(comb[pos_id])

        denso_set = set(trace.denso) if trace is not None else set()
        bm25_set = set(bm25_top)
        origens: dict[int, list[str]] = {}
        for cid in score:
            orgs = []
            if cid in denso_set:
                orgs.append("denso")
            if cid in bm25_set:
                orgs.append("bm25")
            origens[cid] = orgs or ["convexo"]

        inicio_hippo = time.perf_counter()
        self._fundir_hippo(pergunta, score, origens, trace)
        if trace is not None:
            trace.tempos_ms["hippo"] = (time.perf_counter() - inicio_hippo) * 1000

        ordem = sorted(score, key=score.get, reverse=True)
        if trace is not None:
            trace.fundido = list(ordem)
        inicio_filtros = time.perf_counter()
        ordem = self._aplicar_filtros_pool(ordem, top_k, topico)
        if trace is not None:
            trace.filtrado = list(ordem)
            trace.tempos_ms["filtros"] = (time.perf_counter() - inicio_filtros) * 1000

        pool_max = int(getattr(self.cfg, "rerank_pool_max", 16))
        if self.cfg.rerank_enabled and pool_max > 0:
            pool = ordem[:pool_max]
        elif self.cfg.top_k_pool > 0:
            pool = ordem[:self.cfg.top_k_pool]
        else:
            pool = ordem
        return pool, score, origens

    def _buscar_pool_rrf(
        self,
        pergunta: str,
        denso: list[int],
        k1: int,
        top_k: int,
        topico: str | None,
        trace: RetrievalTrace | None,
    ) -> tuple[list[int], dict[int, float], dict[int, list[str]]]:
        """Funde BM25 + denso (+ HippoRAG opcional) por RRF e filtra o pool para rerank."""
        # Fusão por RANQUE (Cormack 2009): não precisa calibrar escala
        # entre BM25 (ilimitado) e cosseno. k=60 é o default medido como
        # near-optimal; pesos afinados vencem em 20/20 indexações (arXiv
        # 2609.22770) mas com n=19 seria overfitting.
        score: dict[int, float] = {}
        origens: dict[int, list[str]] = {}
        inicio = time.perf_counter()
        bm25 = self.buscar_bm25(pergunta, k1)
        if trace is not None:
            trace.bm25 = list(bm25)
            trace.tempos_ms["bm25"] = (time.perf_counter() - inicio) * 1000
        for lista, nome in ((bm25, "bm25"), (denso, "denso")):
            for pos, cid in enumerate(lista, start=1):
                score[cid] = score.get(cid, 0.0) + 1.0 / (self.cfg.rrf_k + pos)
                origens.setdefault(cid, []).append(nome)

        inicio_hippo = time.perf_counter()
        self._fundir_hippo(pergunta, score, origens, trace)
        if trace is not None:
            trace.tempos_ms["hippo"] = (time.perf_counter() - inicio_hippo) * 1000

        # O prefixo RRF limita candidatos, mas não deve descartar os
        # melhores resultados lexicais que sobreviveram aos filtros:
        # o chunk 1398 (dengue) é BM25-20 e cai fora do prefixo RRF-20.
        # Dedup e filtros permanecem ANTES da seleção de candidatos.
        corte = self.cfg.top_k_pool if self.cfg.top_k_pool > 0 else len(score)
        ordem = sorted(score, key=score.get, reverse=True)
        if trace is not None:
            trace.fundido = list(ordem)
        inicio_filtros = time.perf_counter()
        ordem = self._aplicar_filtros_pool(ordem, top_k, topico)
        if trace is not None:
            trace.filtrado = list(ordem)
            trace.tempos_ms["filtros"] = (time.perf_counter() - inicio_filtros) * 1000
        if self.cfg.top_k_pool > 0:
            selecionados = set(ordem[:corte]) | set(bm25)
            pool = [cid for cid in ordem if cid in selecionados]
        else:
            pool = ordem
        return pool, score, origens

    def _buscar_pool_denso(
        self,
        pergunta: str,
        denso: list[int],
        top_k: int,
        topico: str | None,
        trace: RetrievalTrace | None,
    ) -> tuple[list[int], dict[int, float], dict[int, list[str]]]:
        """Monta pool exclusivamente denso atribuindo scores de similaridade de cosseno."""
        # só denso. O score aqui é a similaridade de cosseno, não RRF.
        # serve para ordenar e para o limiar de contexto em context.py
        # (SCORE_MINIMO=1e-4: passa para os dois tipos de score, mas
        # um limiar futuro precisa saber em que escala está).
        sims = self._similaridade(pergunta)
        pool = self._aplicar_filtros_pool(list(denso), top_k, topico)
        score = {
            cid: float(sims.get(cid, 0.0)) if sims else 1.0
            for cid in denso
        }
        origens = {cid: ["denso"] for cid in denso}
        if trace is not None:
            trace.fundido = list(denso)
            trace.filtrado = list(pool)
        return pool, score, origens

    def _aplicar_ancora_bm25(
        self,
        ancora: str,
        k1: int,
        top_k: int,
        rerank: list[int],
        score: dict[int, float],
        origens: dict[int, list[str]],
    ) -> list[int]:
        """Garante vaga lexical ao conceito-âncora se apareceu no top 3 do BM25."""
        # Garantia lexical da âncora: a consulta separada existe para achar
        # um conceito que o vocabulário do corpus nomeia de outro jeito. Se o
        # BM25 dessa consulta colocou o termo no top 3 e o reranker da
        # pergunta original o descartou, ele volta como última vaga. Sem
        # isso, a Q2 achava o chunk 462/131 no BM25 (#1/#2), mas o reranker o
        # deixava em 15º e o prompt continuava sem o "até cinco dias". Só
        # roda quando o gatilho existe; o holdout não vê diferença.
        for cid in self.buscar_bm25(ancora, k1)[:3]:
            if cid in rerank:
                continue
            if cid not in score:
                # A âncora pode estar fora do pool do RRF; sem um score
                # positivo ela seria descartada por SCORE_MINIMO no
                # empacotamento de contexto.
                score[cid] = max(score.values(), default=1.0)
                origens[cid] = ["ancora"]
            if len(rerank) >= top_k:
                return [*rerank[:-1], cid]
            return [*rerank, cid]
        return rerank

    def _montar_hits_ordenados(
        self,
        rerank: list[int],
        score: dict[int, float],
        origens: dict[int, list[str]],
        rerank_scores: dict[int, float] | None = None,
    ) -> list[SearchHit]:
        """Materializa os objetos SearchHit preservando a ordem final do rerank."""
        if not rerank:
            return []
        # dict() do sqlite exige pares (id, linha). A subquery-seletor de 6
        # colunas quebrava com "length 6; 2 is required" — o SELECT direto
        # numa passagem só é o caminho limpo.
        linhas = {
            row[0]: row[1:]
            for row in self.db.execute(
                "SELECT id, titulo, contexto, corpo, guide, capitulo, secao, pagina"
                " FROM chunks WHERE id IN (%s)" % ",".join("?" * len(rerank)),
                rerank,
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
                rerank_score=rerank_scores.get(cid) if rerank_scores else None,
            )
            for cid in rerank
            if cid in linhas
        ]

    def _passou_gate_denso(self, pergunta: str) -> bool:
        """Pré-gate OOD no canal denso: aborta antes do reranker quando max(cos) < limiar."""
        limiar = getattr(self.cfg, "denso_limiar_minimo", None)
        if limiar is None or self._emb_model is None:
            return True
        scores = self._scores_brutos(pergunta)
        return len(scores) > 0 and float(np.max(scores)) >= float(limiar)

    def buscar(self, pergunta: str, top_k: int | None = None,
               topico: str | None = None,
               trace: RetrievalTrace | None = None) -> list[SearchHit]:
        """BM25-20 + denso-20 -> RRF -> reranker PT -> top_k.

        A ordem é o que foi medido (§49), não a ordem da literatura. Com o
        reranker PT-v2 a fusão dá @3 84,2 / @5 89,5 com o @10 em 94,7; com
        o mmarco ela derruba o @3 para 78,9. top_k_final=5 (e não 3)
        porque @3 < @5 em todos os pipelines com menos de 9,3 s de rerank.
        """
        inicio_total = time.perf_counter()
        top_k = top_k or self.cfg.top_k_final
        k1 = self.cfg.top_k_denso
        ancora = consulta_ancora(pergunta) if self.cfg.expansao_consultas else None

        inicio = time.perf_counter()
        denso = self.buscar_denso(pergunta, k1)
        if trace is not None:
            trace.denso = list(denso)
            trace.tempos_ms["denso"] = (time.perf_counter() - inicio) * 1000

        if not self._passou_gate_denso(pergunta):
            if trace is not None:
                trace.pool_rerank = []
                trace.rerank = []
                trace.tempos_ms["total"] = (time.perf_counter() - inicio_total) * 1000
            return []

        if self.cfg.fusao == "rrf":
            alpha_conv = getattr(self.cfg, "fusao_convexa_alpha", None)
            if alpha_conv is not None and self._emb_model is not None:
                pool, score, origens = self._buscar_pool_convexo(
                    pergunta, k1, top_k, topico, trace
                )
            else:
                pool, score, origens = self._buscar_pool_rrf(
                    pergunta, denso, k1, top_k, topico, trace
                )
        else:
            pool, score, origens = self._buscar_pool_denso(
                pergunta, denso, top_k, topico, trace
            )

        if trace is not None:
            trace.pool_rerank = list(pool)
        if not pool:
            if trace is not None:
                trace.tempos_ms["total"] = (time.perf_counter() - inicio_total) * 1000
            return []

        inicio = time.perf_counter()
        if "rerank" not in self.__dict__ and type(self).rerank is Retriever.rerank:
            if not self.cfg.rerank_enabled:
                if self.cfg.fusao == "rrf" and getattr(self.cfg, "fusao_convexa_alpha", None) is not None and self._emb_model is not None:
                    pen_conv = float(getattr(self.cfg, "coerencia_agravo_penalidade_convexo", 0.25) or 0.0)
                    pool_adj, score = self._aplicar_coerencia_agravo(
                        pergunta, pool, score, penalidade_override=pen_conv
                    )
                    rerank = pool_adj[:top_k]
                else:
                    rerank = pool[:top_k]
                ce_scores = {}
            else:
                rerank, ce_scores = self._rerank_com_scores(pergunta, pool, top_k)
        else:
            rerank = self.rerank(pergunta, pool, top_k)
            ce_scores = {}
        if trace is not None:
            trace.tempos_ms["rerank"] = (time.perf_counter() - inicio) * 1000

        limiar_raw = getattr(self.cfg, "rerank_limiar_minimo", None)
        limiar = (
            float(limiar_raw)
            if isinstance(limiar_raw, (int, float)) and not isinstance(limiar_raw, bool)
            else None
        )
        if self.cfg.rerank_enabled and limiar is not None and ce_scores:
            rerank = [cid for cid in rerank if ce_scores.get(cid, float("-inf")) >= limiar]
            if not rerank:
                if trace is not None:
                    trace.rerank = []
                    trace.tempos_ms["total"] = (time.perf_counter() - inicio_total) * 1000
                return []

        if ancora:
            rerank = self._aplicar_ancora_bm25(
                ancora, k1, top_k, rerank, score, origens
            )
        rerank = self._expandir_vizinhos_adjacentes(rerank, ce_scores, denso)
        if trace is not None:
            trace.rerank = list(rerank)

        hits = self._montar_hits_ordenados(rerank, score, origens, ce_scores)
        if trace is not None:
            trace.tempos_ms["total"] = (time.perf_counter() - inicio_total) * 1000
        return hits

    def fechar(self) -> None:
        self.db.close()
