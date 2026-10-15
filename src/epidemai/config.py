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
    cross_encoder_model: str = os.environ.get(
        "EPIDEMAI_CROSS_ENCODER", "cross-encoder/ms-marco-MiniLM-L6-v2")
    rerank_enabled: bool = _bool("EPIDEMAI_RERANK", True)

    # --- recuperação
    top_k_denso: int = _int("EPIDEMAI_TOPK_DENSO", 20)
    top_k_final: int = _int("EPIDEMAI_TOPK_FINAL", 5)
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
