"""
Configuração — tudo por variável de ambiente, nada hardcoded.

Os defaults vêm das MEDIÇÕES, não de suposição:

  EMBEDDING_MODEL ..... hotchpotch/bekko-embedding-v1-a25m
      Escolhido por recall, não por leaderboard. No índice saneado:
      76,7% recall@5 contra 65,8% do e5-small (§22 do plano).
      O bekko é #4 no MTEB global e o e5-small é #9 — o ranking não previa,
      a medição no corpus sim.

  CROSS_ENCODER ...... cross-encoder/ms-marco-MiniLM-L6-v2
      Medido: 620 ms para 20 pares em CPU, 4% do orçamento de 15 s.
      AINDA NÃO medido em recall — ver RERANK_ENABLED.

  LLM_MAX_TOKENS ..... 6144
      Medido: +17% de decode contra 8192, e cabe o pior caso de
      compactação (3200 tokens de conversa + 2048 de saída = 5248).
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def _bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


@dataclass(frozen=True)
class Settings:
    # --- corpus
    docs_dir: Path = field(default_factory=lambda: Path(
        os.environ.get("EPIDEMAI_DOCS", str(RAIZ / "docs"))))
    index_db: Path = field(default_factory=lambda: Path(
        os.environ.get("EPIDEMAI_INDEX", str(RAIZ / "data" / "epidemai.db"))))
    cache_dir: Path = field(default_factory=lambda: Path(
        os.environ.get("EPIDEMAI_CACHE", str(RAIZ / "data" / "cache"))))
    schema_sivep: Path = field(default_factory=lambda: Path(
        os.environ.get("EPIDEMAI_SCHEMA", str(RAIZ / "data" / "schema_sivep.json"))))

    # --- modelos
    embedding_model: str = os.environ.get(
        "EPIDEMAI_EMBEDDING", "hotchpotch/bekko-embedding-v1-a25m")
    # Cross-encoder MULTILÍNGUE. Medido no corpus, 19 perguntas com gabarito
    # verificado por leitura (data/perguntas_dominio_v2.json):
    #
    #   modelo                                @1     @5
    #   (sem rerank)                          52,6   63,2
    #   ms-marco-MiniLM-L6-v2   (INGLÊS)      41,2   70,6
    #   mmarco-mMiniLMv2-L12-H384 (PT)        52,9   94,1
    #
    # O inglês é PIOR que não reranquear em @1 e @3: o MS MARCO original é
    # um corpus inglês e não tem como ranquear português ecológico. Trocar
    # por ele foi um erro de leitura do nome "ms-marco" como se fosse
    # multilíngue — mMARCO é a versão traduzida.
    cross_encoder_model: str = os.environ.get(
        "EPIDEMAI_CROSS_ENCODER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    rerank_enabled: bool = _bool("EPIDEMAI_RERANK", True)

    # --- recuperação
    # Janela e batch da indexação, medidos neste corpus (ver retrieval.py).
    # 8192 -> 2,1 docs/s; 768 -> 8,1 docs/s com batch 8. Batch pequeno vence
    # porque os chunks são curtos (mediana 302 tokens) e um lote grande só
    # acumula sequências curtas.
    embed_max_length: int = _int("EPIDEMAI_EMBED_MAXLEN", 768)
    embed_batch: int = _int("EPIDEMAI_EMBED_BATCH", 8)
    top_k_denso: int = _int("EPIDEMAI_TOPK_DENSO", 20)
    top_k_final: int = _int("EPIDEMAI_TOPK_FINAL", 5)
    # RRF está DESLIGADO por decisão medida, não por omissão. Fundir BM25 com
    # o denso com pesos iguais consome metade das vagas do top-5 com acertos
    # lexicais fracos:
    #
    #   pool          sem rerank    + reranker PT
    #   rrf-20           @5  63,2      @5  94,1
    #   denso-20         @5  89,5      @5 100,0   <- adotado
    #   denso-20+bm25-10 @5  89,5      @5  94,4
    #   denso-50         @5  89,5      @5  84,2   (mais candidatos = mais ruído)
    #
    # O BM25 continua implementado e testável por EPIDEMAI_FUSAO=rrf. Ele
    # permanece plausível para consulta por código (CID-10, sigla SIVEP),
    # que o embedding pode não pegar — mas isso NÃO foi medido e não deve ser
    # assumido. Lacuna conhecida, não decisão.
    fusao: str = os.environ.get("EPIDEMAI_FUSAO", "denso")
    rrf_k: int = _int("EPIDEMAI_RRF_K", 60)

    # --- LLM (servido pelo backend, apenas o contrato importa aqui)
    llm_url: str = os.environ.get("EPIDEMAI_LLM_URL", "http://127.0.0.1:8081/v1")
    llm_model: str = os.environ.get("EPIDEMAI_LLM_MODEL", "gemma-4-E2B-it.litertlm")
    llm_max_tokens: int = _int("EPIDEMAI_LLM_MAX_TOKENS", 6144)
    llm_timeout: int = _int("EPIDEMAI_LLM_TIMEOUT", 600)

    def garantir_dirs(self) -> None:
        self.index_db.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
