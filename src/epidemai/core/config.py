"""
Configuração central do EpidemAI via variáveis de ambiente.

Defaults respaldados por medição no corpus:
- Embedding padrão: ``colibri-32k-ov-int8`` (OpenVINO INT8) quando presente.
- Recuperação híbrida: denso (Colibri) + BM25S com fusão convexa (alpha=0.65).
"""
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]


def _bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


def _float(name: str, default: float) -> float:
    v = os.environ.get(name)
    return float(v) if v else default


def _int_ou_none(name: str) -> int | None:
    v = os.environ.get(name)
    if v is None:
        return None
    v = v.strip()
    return int(v) if v else None


def _float_ou_none(name: str) -> float | None:
    v = os.environ.get(name)
    if v is None:
        return None
    v = v.strip()
    return float(v) if v else None


def _int_ou_none_default(name: str, default: int | None) -> int | None:
    v = os.environ.get(name)
    if v is None:
        return default
    v = v.strip()
    if v.lower() in ("", "0", "off", "none", "false"):
        return None
    return int(v)


def _float_ou_none_default(
    name: str, default: float | None, *, zero_desliga: bool = True
) -> float | None:
    v = os.environ.get(name)
    if v is None:
        return default
    v = v.strip()
    desligadores = ("", "0", "off", "none", "false") if zero_desliga else ("", "off", "none", "false")
    if v.lower() in desligadores:
        return None
    return float(v)


def _path_ou_none(name: str, default: str) -> Path | None:
    """Caminho por env — aceita '', '0', 'off' ou 'none' para desligar."""
    v = os.environ.get(name)
    if v is None:
        return Path(default) if default.strip() else None
    v = v.strip()
    if v.lower() in ("", "0", "off", "none"):
        return None
    return Path(v)


def _default_openvino_embedding_dir() -> Path | None:
    colibri32k = RAIZ / "data" / "models" / "colibri-32k-ov-int8"
    if (colibri32k / "openvino_model_int8.xml").is_file() and (colibri32k / "tokenizer.json").is_file():
        return colibri32k
    return None


def _default_embedding_model() -> str:
    env_emb = os.environ.get("EPIDEMAI_EMBEDDING", "").strip()
    if env_emb:
        return env_emb
    if _default_openvino_embedding_dir() is not None:
        return "colibri-32k-ov-int8"
    return "hotchpotch/bekko-embedding-v1-a25m"


def _default_gliner2_openvino_xml() -> Path | None:
    xml = RAIZ / "data" / "models" / "gliner2-ov-int8" / "gliner2_encoder_int8.xml"
    return xml if xml.is_file() else None


def _default_nlu_checkpoint() -> Path:
    env_ckpt = os.environ.get("EPIDEMAI_NLU_CHECKPOINT", "").strip()
    if env_ckpt:
        return Path(env_ckpt)
    return RAIZ / "data" / "models" / "nlu-caminho-b-v8" / "melhor_fp16.pt"


def _default_nlu_openvino_xml() -> Path | None:
    ckpt = _default_nlu_checkpoint()
    cand = ckpt.parent / "openvino_int8" / "norberto_encoder_int8.xml"
    default_str = str(cand) if cand.is_file() else ""
    return _path_ou_none("EPIDEMAI_NLU_OPENVINO_XML", default_str)


def _default_nlu_config() -> Path | None:
    ckpt = _default_nlu_checkpoint()
    cand = ckpt.parent / "config_treino.json"
    default_str = str(cand) if cand.is_file() else ""
    return _path_ou_none("EPIDEMAI_NLU_CONFIG", default_str)


def _default_nlu_sha256() -> str:
    env_sha = os.environ.get("EPIDEMAI_NLU_SHA256", "").strip()
    if env_sha:
        return env_sha
    ckpt = _default_nlu_checkpoint()
    meta_path = ckpt.parent / "openvino_int8" / "norberto_meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sha = meta.get("checkpoint_sha256")
            if isinstance(sha, str) and sha.strip():
                return sha.strip()
        except (OSError, ValueError):
            pass
    return ""


@dataclass(frozen=True)
class Settings:
    # --- consultas e NLU
    capacidades_path: Path | None = field(
        default_factory=lambda: (
            Path(os.environ["EPIDEMAI_CAPACIDADES"])
            if os.environ.get("EPIDEMAI_CAPACIDADES")
            else None
        )
    )
    consulta_auto_confirmar: bool = field(
        default_factory=lambda: _bool("EPIDEMAI_CONSULTA_AUTO_CONFIRMAR", False)
    )
    nlu_checkpoint: Path = field(default_factory=_default_nlu_checkpoint)
    nlu_openvino_xml: Path | None = field(default_factory=_default_nlu_openvino_xml)
    nlu_base: str = field(
        default_factory=lambda: os.environ.get("EPIDEMAI_NLU_BASE", "Itau-Unibanco/NorBERTo-base")
    )
    nlu_revisao: str = field(
        default_factory=lambda: os.environ.get(
            "EPIDEMAI_NLU_REVISAO", "db73446f89c96044863ea05a39f680524b84bccb"
        )
    )
    nlu_sha256: str = field(default_factory=_default_nlu_sha256)
    nlu_config: Path | None = field(default_factory=_default_nlu_config)
    nlu_timeout: float = field(default_factory=lambda: _float("EPIDEMAI_NLU_TIMEOUT", 30.0))
    nlu_ativo: bool = field(default_factory=lambda: _bool("EPIDEMAI_NLU_ATIVO", False))
    nlu_multi_ativo: bool = field(default_factory=lambda: _bool("EPIDEMAI_NLU_MULTI_ATIVO", False))
    nlu_limiar_confianca: float | None = field(
        default_factory=lambda: _float_ou_none("EPIDEMAI_NLU_LIMIAR_CONFIANCA")
    )
    planejador_modo: str = field(
        default_factory=lambda: os.environ.get("EPIDEMAI_PLANEJADOR_MODO", "llm").strip().lower()
    )
    planejador_encoder_modelo: str = field(
        default_factory=lambda: os.environ.get(
            "EPIDEMAI_PLANEJADOR_ENCODER_MODELO", "fastino/gliner2-multi-v1"
        )
    )
    planejador_encoder_openvino_xml: Path | None = field(
        default_factory=lambda: _path_ou_none(
            "EPIDEMAI_PLANEJADOR_ENCODER_OPENVINO_XML",
            str(xml) if (xml := _default_gliner2_openvino_xml()) is not None else "",
        )
    )

    # --- servidor HTTP e corpus
    serve_host: str = field(
        default_factory=lambda: os.environ.get("EPIDEMAI_SERVE_HOST", "127.0.0.1")
    )
    serve_port: int = field(default_factory=lambda: _int("EPIDEMAI_SERVE_PORT", 8002))
    docs_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("EPIDEMAI_DOCS", str(RAIZ / "docs")))
    )
    index_db: Path = field(
        default_factory=lambda: Path(os.environ.get("EPIDEMAI_INDEX", str(RAIZ / "data" / "epidemai.db")))
    )
    cache_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("EPIDEMAI_CACHE", str(RAIZ / "data" / "cache")))
    )

    # --- embeddings e recuperação híbrida (Colibri OV INT8 + BM25S + Convexo)
    embedding_model: str = field(default_factory=_default_embedding_model)
    embedding_openvino_dir: Path | None = field(
        default_factory=lambda: _path_ou_none(
            "EPIDEMAI_EMBEDDING_OPENVINO_DIR",
            str(d) if (d := _default_openvino_embedding_dir()) is not None else "",
        )
    )
    torch_threads: int = _int("EPIDEMAI_TORCH_THREADS", 4)
    embed_max_length: int = _int("EPIDEMAI_EMBED_MAXLEN", 1024)
    embed_batch: int = _int("EPIDEMAI_EMBED_BATCH", 8)
    top_k_denso: int = _int("EPIDEMAI_TOPK_DENSO", 20)
    top_k_final: int = _int("EPIDEMAI_TOPK_FINAL", 5)
    top_k_pool: int = _int("EPIDEMAI_TOPK_POOL", 20)
    denso_limiar_minimo: float | None = field(
        default_factory=lambda: _float_ou_none_default("EPIDEMAI_DENSO_LIMIAR", 0.46, zero_desliga=True)
    )
    recuperacao_lock_timeout: float = _float("EPIDEMAI_RECUPERACAO_LOCK_TIMEOUT", 30.0)
    pool_dedup: bool = _bool("EPIDEMAI_POOL_DEDUP", True)
    pool_dedup_jaccard: float = _float("EPIDEMAI_POOL_DEDUP_JACCARD", 0.65)
    pool_sem_backmatter: bool = _bool("EPIDEMAI_POOL_SEM_BACKMATTER", True)
    fusao_convexa_alpha: float = _float("EPIDEMAI_FUSAO_CONVEXA_ALPHA", 0.65)
    coerencia_agravo_penalidade_convexo: float = _float(
        "EPIDEMAI_COERENCIA_AGRAVO_PENALIDADE_CONVEXO", 0.25
    )
    expandir_vizinhos: bool = _bool("EPIDEMAI_EXPANDIR_VIZINHOS", True)
    contexto_compressao_extrativa: bool = _bool("EPIDEMAI_CONTEXTO_COMPRESSAO", True)
    bm25_k1: float = _float("EPIDEMAI_BM25_K1", 1.5)
    bm25_b: float = _float("EPIDEMAI_BM25_B", 0.75)
    bm25_stem: bool = _bool("EPIDEMAI_BM25_STEM", True)

    # --- deepsearch (busca web via SearXNG)
    searxng_url: str = os.environ.get("EPIDEMAI_SEARXNG", "http://127.0.0.1:8888")
    deepsearch_top: int = _int("EPIDEMAI_DEEPSEARCH_TOP", 12)
    deepsearch_timeout: int = _int("EPIDEMAI_DEEPSEARCH_TIMEOUT", 600)
    deepsearch_top_pool: int = _int("EPIDEMAI_DEEPSEARCH_TOP_POOL", 40)
    deepsearch_top_contexto: int = _int("EPIDEMAI_DEEPSEARCH_TOP_K", 8)
    deepsearch_bonus_autoridade: float = float(
        os.environ.get("EPIDEMAI_DEEPSEARCH_BONUS_AUTORIDADE", "0")
    )

    # --- LLM e contexto
    geracao_modo: str = field(
        default_factory=lambda: os.environ.get("EPIDEMAI_GERACAO_MODO", "llm").strip().lower()
    )
    llm_url: str = os.environ.get("EPIDEMAI_LLM_URL", "http://127.0.0.1:8081/v1")
    llm_model: str = os.environ.get("EPIDEMAI_LLM_MODEL", "Qwen3.5-0.8B-Q4_K_M.gguf")
    llm_timeout: int = _int("EPIDEMAI_LLM_TIMEOUT", 600)
    contexto_orcamento_chars: int = _int("EPIDEMAI_CONTEXTO_ORCAMENTO_CHARS", 4800)
    contexto_max_blocos: int | None = field(
        default_factory=lambda: _int_ou_none_default("EPIDEMAI_CONTEXTO_MAX_BLOCOS", 4)
    )
    llm_chars_por_token: float = _float("EPIDEMAI_LLM_CHARS_POR_TOKEN", 2.8)
    llm_n_historico: int = _int("EPIDEMAI_LLM_N_HISTORICO", 2)
    llm_temperature: float = _float("EPIDEMAI_LLM_TEMPERATURE", 0.1)
    llm_top_k: int | None = field(
        default_factory=lambda: _int_ou_none_default("EPIDEMAI_LLM_TOP_K", 20)
    )
    llm_top_p: float | None = field(
        default_factory=lambda: _float_ou_none_default("EPIDEMAI_LLM_TOP_P", 0.8, zero_desliga=True)
    )
    llm_repeat_penalty: float | None = field(
        default_factory=lambda: _float_ou_none_default(
            "EPIDEMAI_LLM_REPEAT_PENALTY", 1.0, zero_desliga=True
        )
    )
    llm_presence_penalty: float | None = field(
        default_factory=lambda: _float_ou_none_default(
            "EPIDEMAI_LLM_PRESENCE_PENALTY", 0.8, zero_desliga=False
        )
    )
    llm_enable_thinking: bool | None = field(
        default_factory=lambda: (
            _bool("EPIDEMAI_LLM_ENABLE_THINKING", False)
            if os.environ.get("EPIDEMAI_LLM_ENABLE_THINKING") is not None
            else False
        )
    )
    warmup_boot: bool = _bool("EPIDEMAI_WARMUP", True)

    # --- cache exato de respostas
    cache_resposta_ativo: bool = _bool("EPIDEMAI_CACHE_RESPOSTA", True)
    cache_resposta_max_itens: int = _int("EPIDEMAI_CACHE_RESPOSTA_MAX", 128)
    cache_resposta_ttl_s: float = _float("EPIDEMAI_CACHE_RESPOSTA_TTL_S", 7200.0)
    cache_resposta_dois_hits: bool = _bool("EPIDEMAI_CACHE_RESPOSTA_DOIS_HITS", True)

    # --- observabilidade
    log_metadados: Path | None = field(
        default_factory=lambda: _path_ou_none(
            "EPIDEMAI_LOG_METADADOS", str(RAIZ / "data" / "logs" / "trafego.jsonl")
        )
    )
    log_sal: str = os.environ.get("EPIDEMAI_LOG_SAL", "")

    def __post_init__(self) -> None:
        if not math.isfinite(self.recuperacao_lock_timeout) or self.recuperacao_lock_timeout < 0:
            raise ValueError("recuperacao_lock_timeout deve ser finito e não negativo")
        if not math.isfinite(self.pool_dedup_jaccard) or not 0.0 <= self.pool_dedup_jaccard <= 1.0:
            raise ValueError("pool_dedup_jaccard deve estar em [0, 1]")
        if self.top_k_pool < 0:
            raise ValueError("top_k_pool não pode ser negativo")
        if self.denso_limiar_minimo is not None and not math.isfinite(self.denso_limiar_minimo):
            raise ValueError("denso_limiar_minimo deve ser finito")
        if self.planejador_modo not in {"llm", "encoder"}:
            raise ValueError(f"planejador_modo inválido: {self.planejador_modo!r}")
        if self.geracao_modo not in {"llm", "qfmds", "auto"}:
            raise ValueError(f"geracao_modo inválido: {self.geracao_modo!r}")
        if self.planejador_modo == "encoder" and not self.nlu_ativo:
            raise ValueError("planejador_modo='encoder' exige nlu_ativo=True")
        if self.nlu_limiar_confianca is not None and (
            not math.isfinite(self.nlu_limiar_confianca)
            or not 0.0 <= self.nlu_limiar_confianca <= 1.0
        ):
            raise ValueError("nlu_limiar_confianca deve ser finito e estar em [0, 1]")
        if self.contexto_orcamento_chars <= 0:
            raise ValueError("contexto_orcamento_chars deve ser positivo")
        if self.contexto_max_blocos is not None and self.contexto_max_blocos <= 0:
            raise ValueError("contexto_max_blocos deve ser positivo")
        if not math.isfinite(self.llm_chars_por_token) or self.llm_chars_por_token <= 0:
            raise ValueError("llm_chars_por_token deve ser finito e positivo")
        if self.llm_n_historico < 0:
            raise ValueError("llm_n_historico não pode ser negativo")
        if not math.isfinite(self.llm_temperature) or self.llm_temperature < 0:
            raise ValueError("llm_temperature deve ser finito e não negativo")
        if self.llm_top_k is not None and self.llm_top_k <= 0:
            raise ValueError("llm_top_k deve ser positivo")
        if self.llm_top_p is not None and (
            not math.isfinite(self.llm_top_p) or not 0.0 < self.llm_top_p <= 1.0
        ):
            raise ValueError("llm_top_p deve estar em (0, 1]")
        if self.llm_repeat_penalty is not None and (
            not math.isfinite(self.llm_repeat_penalty) or self.llm_repeat_penalty <= 0.0
        ):
            raise ValueError("llm_repeat_penalty deve ser finito e positivo")
        if self.llm_presence_penalty is not None and not math.isfinite(self.llm_presence_penalty):
            raise ValueError("llm_presence_penalty deve ser finito")
        if not math.isfinite(self.fusao_convexa_alpha) or not 0.0 <= self.fusao_convexa_alpha <= 1.0:
            raise ValueError("fusao_convexa_alpha deve estar em [0, 1]")
        if (
            not math.isfinite(self.coerencia_agravo_penalidade_convexo)
            or self.coerencia_agravo_penalidade_convexo < 0.0
        ):
            raise ValueError("coerencia_agravo_penalidade_convexo deve ser não negativo")
        if self.cache_resposta_max_itens < 0:
            raise ValueError("cache_resposta_max_itens não pode ser negativo")
        if not math.isfinite(self.cache_resposta_ttl_s) or self.cache_resposta_ttl_s < 0.0:
            raise ValueError("cache_resposta_ttl_s deve ser finito e não negativo")

    def garantir_dirs(self) -> None:
        self.index_db.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
