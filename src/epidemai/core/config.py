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
import json
import os
import math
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


def _float_ou_none_default(name: str, default: float | None) -> float | None:
    v = os.environ.get(name)
    if v is None:
        return default
    v = v.strip()
    if v.lower() in ("", "0", "off", "none", "false"):
        return None
    return float(v)


def _path_ou_none(name: str, default: str) -> Path | None:
    """Caminho por env — com forma de DESLIGAR: "", "0", "off" ou "none"."""
    v = os.environ.get(name)
    if v is None:
        return Path(default)
    v = v.strip()
    if v.lower() in ("", "0", "off", "none"):
        return None
    return Path(v)


def _default_openvino_reranker_dir() -> Path:
    trim64k = RAIZ / "data" / "models" / "mMiniLM-L6-v2-pt-v2-ov-trim64k-int8"
    if (trim64k / "openvino_model_int8.xml").is_file():
        return trim64k
    return RAIZ / "data" / "models" / "unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8"


def _default_openvino_embedding_dir() -> Path | None:
    colibri32k = RAIZ / "data" / "models" / "colibri-32k-ov-int8"
    if (colibri32k / "openvino_model_int8.xml").is_file() and (colibri32k / "tokenizer.json").is_file():
        return colibri32k
    trim64k = RAIZ / "data" / "models" / "bekko-ov-trim64k-int8"
    if (trim64k / "bekko_int8.xml").is_file() and (trim64k / "tokenizer.json").is_file():
        return trim64k
    return None


def _default_embedding_model() -> str:
    env_emb = os.environ.get("EPIDEMAI_EMBEDDING", "").strip()
    if env_emb:
        return env_emb
    d = _default_openvino_embedding_dir()
    if d is not None and d.name == "colibri-32k-ov-int8":
        return "colibri-32k-ov-int8"
    return "hotchpotch/bekko-embedding-v1-a25m"


def _default_gliner2_openvino_xml() -> Path | None:
    xml = RAIZ / "data" / "models" / "gliner2-ov-int8" / "gliner2_encoder_int8.xml"
    return xml if xml.is_file() else None


def _default_nlu_checkpoint() -> Path:
    env_ckpt = os.environ.get("EPIDEMAI_NLU_CHECKPOINT", "").strip()
    if env_ckpt:
        return Path(env_ckpt)
    for nome in ("nlu-caminho-b-v8", "nlu-caminho-b-v7", "nlu-caminho-b-v6"):
        cand = RAIZ / "data" / "models" / nome / "melhor_fp16.pt"
        if cand.is_file():
            return cand
    return RAIZ / "data" / "models" / "nlu-v6" / "melhor_fp16.pt"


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
    return "c39f093c528a5d6090a9d68c87aba98fd84a1e0d9828d673b5675da15c5f8a98"


@dataclass(frozen=True)
class Settings:
    capacidades_path: Path | None = field(default_factory=lambda: (
        Path(os.environ["EPIDEMAI_CAPACIDADES"])
        if os.environ.get("EPIDEMAI_CAPACIDADES") else None))
    consulta_auto_confirmar: bool = field(
        default_factory=lambda: _bool("EPIDEMAI_CONSULTA_AUTO_CONFIRMAR", False)
    )
    nlu_checkpoint: Path = field(default_factory=_default_nlu_checkpoint)
    nlu_openvino_xml: Path | None = field(default_factory=_default_nlu_openvino_xml)
    nlu_base: str = field(default_factory=lambda: os.environ.get(
        "EPIDEMAI_NLU_BASE", "Itau-Unibanco/NorBERTo-base"))
    nlu_revisao: str = field(default_factory=lambda: os.environ.get(
        "EPIDEMAI_NLU_REVISAO", "db73446f89c96044863ea05a39f680524b84bccb"))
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
    serve_host: str = field(
        default_factory=lambda: os.environ.get("EPIDEMAI_SERVE_HOST", "127.0.0.1")
    )
    serve_port: int = field(
        default_factory=lambda: _int("EPIDEMAI_SERVE_PORT", 8002)
    )
    # --- corpus
    docs_dir: Path = field(default_factory=lambda: Path(
        os.environ.get("EPIDEMAI_DOCS", str(RAIZ / "docs"))))
    index_db: Path = field(default_factory=lambda: Path(
        os.environ.get("EPIDEMAI_INDEX", str(RAIZ / "data" / "epidemai.db"))))
    cache_dir: Path = field(default_factory=lambda: Path(
        os.environ.get("EPIDEMAI_CACHE", str(RAIZ / "data" / "cache"))))

    # --- modelos
    embedding_model: str = field(default_factory=_default_embedding_model)
    embedding_openvino_dir: Path | None = field(
        default_factory=lambda: _path_ou_none(
            "EPIDEMAI_EMBEDDING_OPENVINO_DIR",
            str(d) if (d := _default_openvino_embedding_dir()) is not None else "",
        )
    )
    # Cross-encoder: mMiniLM-L6-v2-PT-v2 (Unicamp, reranker do mMARCO-PT v2,
    # tradução Google) — substitui o mMiniLM multilíngue. Medido no corpus em
    # data/sweep/hibrido_fronteira.json (19 perguntas, pool denso-20):
    #
    #   reranker                        @1     @3     @5    ms/par
    #   (sem rerank)                  52,6   63,2   63,2        -
    #   mmarco-mMiniLMv2-L12-H384     47,4   84,2   89,5     87,5
    #   unicamp mMiniLM-L6-v2-pt-v2   42,1   84,2   89,5     34,1   <- adotado
    #
    # O PT-v2 empata no @3/@5 e é 2,6x mais barato por par: 683 ms contra
    # 1751 ms de rerank nos mesmos 20 pares. Perde 1 pergunta no @1 (42,1 vs
    # 47,4) — dentro do ruído de n=19 (Wilson ±20 pp, §43). Os quatro
    # modelos já medidos antes (ms-marco EN, mmarco-v2, gte, jina) estão em
    # PENDENCIAS §22/§39 (docs/PENDENCIAS.md).
    cross_encoder_model: str = os.environ.get(
        "EPIDEMAI_CROSS_ENCODER", "unicamp-dl/mMiniLM-L6-v2-pt-v2")
    rerank_enabled: bool = _bool("EPIDEMAI_RERANK", False)
    openvino_model_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("EPIDEMAI_OPENVINO_MODEL", str(_default_openvino_reranker_dir()))
        )
    )
    openvino_latency_hint: bool = _bool("EPIDEMAI_OPENVINO_LATENCY_HINT", False)
    openvino_cache_dir: Path | None = _path_ou_none("EPIDEMAI_OPENVINO_CACHE_DIR", "")
    # Motor de rerank: "openvino" (OpenVINO INT8, padrão quando presente) ou "cross-encoder" (PyTorch).
    rerank_engine: str = field(
        default_factory=lambda: os.environ.get(
            "EPIDEMAI_RERANK_ENGINE",
            "openvino"
            if (_default_openvino_reranker_dir() / "openvino_model_int8.xml").is_file()
            else "cross-encoder",
        )
    )
    rerank_batch: int = _int("EPIDEMAI_RERANK_BATCH", 20)
    openvino_rerank_batch: int = _int("EPIDEMAI_OPENVINO_RERANK_BATCH", 1)
    rerank_ordenar_comprimento: bool = _bool("EPIDEMAI_RERANK_ORDENAR_COMPRIMENTO", True)
    rerank_limiar_minimo: float | None = field(
        default_factory=lambda: _float_ou_none_default("EPIDEMAI_RERANK_LIMIAR", -0.5)
    )
    denso_limiar_minimo: float | None = field(
        default_factory=lambda: _float_ou_none_default("EPIDEMAI_DENSO_LIMIAR", 0.46)
    )



    # Alguns rerankers (gte-multilingual, jina-v2) trazem código próprio no
    # repositório HF e exigem trust_remote_code. Desligado por padrão porque
    # isso EXECUTA código baixado da internet — o experimento liga de forma
    # explícita, não por herança silenciosa.
    rerank_trust_remote: bool = _bool("EPIDEMAI_RERANK_TRUST_REMOTE", False)
    # Janela do cross-encoder. 512 = janela real do mMiniLM-L6-v2-PT-v2
    # (max_position_embeddings 514). EXPLÍCITA de propósito: o tokenizer do
    # modelo declara 514 e o XLM-R quebra em sequência maior ("index 514 out
    # of bounds"). O retrieval.py ainda tem uma guarda, mas o default não
    # deveria depender dela.
    rerank_max_length: int = _int("EPIDEMAI_RERANK_MAXLEN", 512)
    # Dtype dos cross-encoders. "float32" EXPLÍCITO de propósito: o default do
    # torch é fp32, mas o `gte-multilingual-reranker-base` declara
    # `torch_dtype: float16` no próprio config e sai em meia precisão — nesta
    # CPU (AVX2+VNNI, sem FP16 de hardware) fp32 é 4,6x mais rápido (§41).
    # Verificado nos três modelos em uso (2026-10-16): bekko fp32, pt-v2 fp32,
    # gte fp16. Vazio = deixa o modelo decidir (o que se quiser em GPU).
    rerank_dtype: str = os.environ.get("EPIDEMAI_RERANK_DTYPE", "float32")
    # Segundo estágio OPCIONAL da cascata: reordena só os K primeiros do
    # primeiro reranker (medido em exp_frenteira_hibrida). Vazio = desligado.
    # pt-v2 2->gte sobre o pool RRF: @1 63,2 / @3 84,2 a 1786 ms (o mesmo
    # custo do mmarco solo de antes, @1 47,4). Não é o default porque o @1
    # não entra no prompt (top_k_final=5) e o ganho de 3 perguntas não é
    # estatisticamente significativo (§43) — é o que se liga se o objetivo
    # passar a ser ordenação de topo.
    rerank_2_model: str = os.environ.get("EPIDEMAI_RERANK_2", "")
    rerank_2_k: int = _int("EPIDEMAI_RERANK_2_K", 2)
    # Janela do 2º estágio: 0 = a do modelo. O gte tem 8192 (foi assim que foi
    # medido no §49); herdar os 512 do pt-v2 mudaria a medição.
    rerank_2_max_length: int = _int("EPIDEMAI_RERANK_2_MAXLEN", 0)
    # Código remoto para o 2º estágio: desligado por padrão como o 1º. O gte
    # precisa (compat.py conserta os incompatibilidades do transformers-5),
    # então ligá-lo é uma decisão explícita de quem configura.
    rerank_2_trust_remote: bool = _bool("EPIDEMAI_RERANK_2_TRUST_REMOTE", False)

    # --- recuperação
    # Threads do torch, que é o gargalo da recuperação: o cross-encoder são
    # 1,2 s dos 1,19 s do retrieval inteiro (`exp_recuperacao_fases.py`).
    # Medido em `exp_rerank_batch.py` (mesmos pares, scores `allclose` em
    # todas as configs — logo a seleção, e portanto o prompt, não muda):
    #
    #     threads  batch    ms
    #          4      8   951,9   <- adotado
    #          8      8  1400,2   (o default do torch nesta máquina)
    #          4     16  1356,1
    #          4     64  2293,6
    #
    # Batch MAIOR é pior, e não por acaso: o pool tem 23-32 pares, então
    # batch 64 só paga padding. E 8 threads é pior que 4 porque a máquina é
    # híbrida (4 P-cores + 4 E-cores) e o torch usa os lentos. Durante o
    # retrieval o LLM está ocioso, então 4 threads aqui não disputam com ele.
    torch_threads: int = _int("EPIDEMAI_TORCH_THREADS", 4)
    # Janela e batch da indexação, medidos neste corpus (ver retrieval.py).
    # 8192 -> 2,1 docs/s; 768 -> 8,1 docs/s com batch 8. Batch pequeno vence
    # porque os chunks são curtos (mediana 302 tokens) e um lote grande só
    # acumula sequências curtas.
    embed_max_length: int = _int("EPIDEMAI_EMBED_MAXLEN", 1024)
    embed_batch: int = _int("EPIDEMAI_EMBED_BATCH", 8)
    top_k_denso: int = _int("EPIDEMAI_TOPK_DENSO", 20)
    top_k_final: int = _int("EPIDEMAI_TOPK_FINAL", 5)
    # Prefixo do pool de fusão após filtros. Além dele, os candidatos do
    # BM25 que sobreviveram aos mesmos filtros também chegam ao reranker.
    # Zero mantém a união filtrada completa. Um corte isolado em 20 perdia
    # o chunk ouro 1398 de dengue; ver docs/archive/2026-11/INVESTIGACAO_ENTITY_RAG_2026-11-03.md.
    top_k_pool: int = _int("EPIDEMAI_TOPK_POOL", 20)
    recuperacao_lock_timeout: float = _float("EPIDEMAI_RECUPERACAO_LOCK_TIMEOUT", 30.0)
    # DEDUPLICAÇÃO do pool por texto quase idêntico, antes do corte. Medido
    # (§50.10): o corpus tem chunk repetido entre guias e dentro da mesma
    # seção ("Confirmado por critério laboratorial" duas vezes, "ENCERRAMENTO
    # DE CASOS..." duas vezes), e esses gêmeos disputam vaga no prompt. A
    # chave é o corpo NORMALIZADO INTEIRO (minúsculo, sem acento, sem citação
    # "(Brasil, 2020o)", sem pontuação) — texto idêntico carrega a mesma
    # evidência, então descartar o gêmeo não perde resposta.
    #
    # CORRIGIDO (§51): a chave usava só os 300 PRIMEIROS caracteres, e isso
    # fundia conteúdo diferente: as definições de caso de dengue, chikungunya
    # e Zika começam com a MESMA frase ("Indivíduo que resida em área onde se
    # registrem casos de...") e uma chave de prefixo apagava as três — chegou a
    # descartar o próprio ouro da dengue do pool. Com o corpo inteiro, o
    # dedup tira 1,2 par por consulta e o @4 vai de 84,2 para 89,5. O ganho de
    # "@3 +5,3 pp" que a §50.10 atribuía ao dedup era artefato da chave
    # bugada: com a chave certa o @3 fica em 84,2 e o que sobe é o @4.
    pool_dedup: bool = _bool("EPIDEMAI_POOL_DEDUP", True)
    pool_dedup_jaccard: float = _float("EPIDEMAI_POOL_DEDUP_JACCARD", 0.65)
    fusao_convexa_alpha: float | None = field(
        default_factory=lambda: _float_ou_none_default("EPIDEMAI_FUSAO_CONVEXA_ALPHA", 0.65)
    )
    rerank_pool_max: int = _int("EPIDEMAI_RERANK_POOL_MAX", 16)
    coerencia_agravo_penalidade: float = _float("EPIDEMAI_COERENCIA_AGRAVO_PENALIDADE", 3.5)
    coerencia_agravo_penalidade_convexo: float = _float(
        "EPIDEMAI_COERENCIA_AGRAVO_PENALIDADE_CONVEXO", 0.25
    )
    expandir_vizinhos: bool = _bool("EPIDEMAI_EXPANDIR_VIZINHOS", True)
    contexto_compressao_extrativa: bool = _bool("EPIDEMAI_CONTEXTO_COMPRESSAO", True)
    llm_quote_before_answer: bool = _bool("EPIDEMAI_LLM_QUOTE_BEFORE_ANSWER", False)
    llm_grammar_gbnf: bool = _bool("EPIDEMAI_LLM_GRAMMAR_GBNF", False)
    adaptive_k_gap: float | None = field(
        default_factory=lambda: _float_ou_none_default("EPIDEMAI_ADAPTIVE_K_GAP", 6.0)
    )
    # Chunks de BIBLIOGRAFIA fora do pool (§51.3). São seções de referência
    # ("REFERÊNCIAS", "SUMÁRIO", "LISTA DE SIGLAS"): 141 chunks = 6,4% do
    # corpus, e ZERO delas é gabarito de qualquer uma das 19 perguntas. Elas
    # disputam vaga no prompt com ~2500 chars de citações — o pior tipo de
    # prefill pago — e #1436 era a 4ª vaga do prompt da dengue, segurando o
    # ouro na 5ª posição. Filtro por TÍTULO normalizado, nunca por conteúdo:
    # é metadado estrutural do PDF, não heurística sobre o texto. Combinado
    # com a auditoria da §51.2 fecha o @4 em 100%.
    pool_sem_backmatter: bool = _bool("EPIDEMAI_POOL_SEM_BACKMATTER", True)

    # --- BM25 lexical (§25)
    # k1=1,5 e b=0,75: defaults do Lucene/IR book, NÃO afinados — 19
    # perguntas não sustentam tuning de 2 hiperparâmetros.
    bm25_k1: float = _float("EPIDEMAI_BM25_K1", 1.5)
    bm25_b: float = _float("EPIDEMAI_BM25_B", 0.75)
    # Stemming Snowball PT medido: @1 de 36,8 (sem) para 52,6 (com) — +15,8 pp.
    bm25_stem: bool = _bool("EPIDEMAI_BM25_STEM", True)

    # FUSÃO LIGADA, agora com BM25 REAL (§25/§48/§49). A tabela antiga
    # (rrf desligado) era do FTS5-OR, não de BM25 — não valia. Medido com o
    # pipeline completo (pool 20, top-5 no prompt):
    #
    #   pool/recuperador            @1     @3     @5    @10    rerank
    #   denso-20 + mmarco (antigo)  47,4   84,2   89,5   89,5   1751 ms
    #   denso-20 + pt-v2            42,1   84,2   89,5   89,5    683 ms
    #   rrf-20   + pt-v2            42,1   84,2   89,5   94,7    683 ms
    #   união    + pt-v2            42,1   84,2   94,7  100,0   1044 ms  <- adotado (§50.4,
    #   rrf-20   + mmarco           47,4   78,9   89,5   89,5   1751 ms     anot. corrigida §50.1)
    #
    # O BM25 (0,1 ms) traz o #5 para o pool (rank 10 dele contra 50 do denso):
    # a cobertura de pool vai de 17/19 para 18/19 e o @10 de 89,5 para 94,7,
    # sem tocar no @3/@5 — o reranker põe o #5 na 7ª, não no top-3 (§45 de
    # novo: recall de pool não vira prompt). O pool de fusão PRECISA do reranker
    # PT-v2: com o mmarco o @3 cai para 78,9 (perde a pergunta 3).
    fusao: str = os.environ.get("EPIDEMAI_FUSAO", "rrf")
    rrf_k: int = _int("EPIDEMAI_RRF_K", 60)
    # Expansão de consulta por sinônimos de domínio (retrieval.py). O default
    # é ligado, mas o mapa é estreito de propósito: só dispara em termos que
    # o corpus nomeia de outro jeito ("janela de oportunidade" -> "benefício
    # terapêutica precoce/até 5 dias"; "shift/rearranjo" -> "variações
    # antigênicas/pandemia"). Não é expansão genérica, que mudaria o holdout.
    expansao_consultas: bool = _bool("EPIDEMAI_EXPANSAO", True)

    # --- deepsearch (§78) — busca na web, não mais no corpus
    # SearXNG self-hosted (container `epidemai-searxng`). Vazio DESLIGA
    # deepsearch (a dependência `exige_searxng` responde 503).
    searxng_url: str = os.environ.get("EPIDEMAI_SEARXNG",
                                      "http://127.0.0.1:8888")
    # Números da sonda §77 (roda 3, gates ativados). Mudar = re-medir no
    # gate do §78; `deepsearch_top` é o top-N do SearXNG (a loteria do top-8
    # derrubou duas respostas; 12 fixou), `top_contexto` é o corte pós-CE
    # antes do empacotamento (o mesmo papel de `top_k` no corpus).
    # prioridade pós-CE; `bonus_autoridade` pesa domínios da whitelist no rerank
    # (decisão de produto §77) — default 0.0 DESLIGADO: só liga com A/B medido.
    deepsearch_top: int = _int("EPIDEMAI_DEEPSEARCH_TOP", 12)
    deepsearch_timeout: int = _int("EPIDEMAI_DEEPSEARCH_TIMEOUT", 600)
    deepsearch_top_pool: int = _int("EPIDEMAI_DEEPSEARCH_TOP_POOL", 40)
    # §87: com chunks de 800 chars (em vez de 2300), até 6-8 blocos cabem no orçamento
    deepsearch_top_contexto: int = _int("EPIDEMAI_DEEPSEARCH_TOP_K", 8)
    deepsearch_bonus_autoridade: float = float(os.environ.get(
        "EPIDEMAI_DEEPSEARCH_BONUS_AUTORIDADE", "0"))

    # --- LLM (servido pelo backend, apenas o contrato importa aqui)
    llm_url: str = os.environ.get("EPIDEMAI_LLM_URL", "http://127.0.0.1:8081/v1")
    llm_model: str = os.environ.get("EPIDEMAI_LLM_MODEL", "Qwen3.5-0.8B-Q4_K_M.gguf")
    # `llm_max_tokens` foi REMOVIDO em 2026-10-17. Ele era lido por ninguém e
    # o valor 6144 sugeria um teto de geração que não existe: medido agora,
    # o LiteRT-LM ignora `max_tokens` no corpo do request (8 devolve 189
    # tokens). O único teto real é `max_num_tokens` no llm/config.json, do
    # lado do servidor. Ver llm_client.MAX_TOKENS_NOMINAL.
    llm_timeout: int = _int("EPIDEMAI_LLM_TIMEOUT", 600)
    contexto_orcamento_chars: int = _int("EPIDEMAI_CONTEXTO_ORCAMENTO_CHARS", 4800)
    contexto_max_blocos: int | None = field(
        default_factory=lambda: _int_ou_none("EPIDEMAI_CONTEXTO_MAX_BLOCOS") or 4
    )
    llm_chars_por_token: float = _float("EPIDEMAI_LLM_CHARS_POR_TOKEN", 2.8)
    llm_n_historico: int = _int("EPIDEMAI_LLM_N_HISTORICO", 2)
    llm_prompt_conciso: bool = _bool("EPIDEMAI_LLM_PROMPT_CONCISO", False)
    llm_temperature: float = _float("EPIDEMAI_LLM_TEMPERATURE", 0.1)
    llm_top_k: int | None = field(default_factory=lambda: _int_ou_none("EPIDEMAI_LLM_TOP_K") or 20)
    llm_top_p: float | None = field(default_factory=lambda: _float_ou_none("EPIDEMAI_LLM_TOP_P") or 0.8)
    llm_repeat_penalty: float | None = field(
        default_factory=lambda: _float_ou_none("EPIDEMAI_LLM_REPEAT_PENALTY") or 1.0
    )
    llm_presence_penalty: float | None = field(
        default_factory=lambda: _float_ou_none("EPIDEMAI_LLM_PRESENCE_PENALTY") or 0.8
    )
    llm_enable_thinking: bool | None = field(
        default_factory=lambda: (
            _bool("EPIDEMAI_LLM_ENABLE_THINKING", False)
            if os.environ.get("EPIDEMAI_LLM_ENABLE_THINKING") is not None
            else False
        )
    )

    # Aquecer o motor no BOOT, e não no primeiro request (§62.28). Medido: o
    # primeiro POST pagava 23,2 s de carga de embedding + cross-encoder e mais
    # ~4 s de kernel frio do LLM, enquanto o serviço subia em 4 s. Ligado por
    # default porque a alternativa (usuário esperando 30 s) é pior que CPU
    # ociosa no boot; `EPIDEMAI_WARMUP=off` volta ao comportamento preguiçoso.
    warmup_boot: bool = _bool("EPIDEMAI_WARMUP", True)

    # --- cache exato pós-retrieval com admissão por qualidade e 2-hit/Best-of-2
    cache_resposta_ativo: bool = _bool("EPIDEMAI_CACHE_RESPOSTA", True)
    cache_resposta_max_itens: int = _int("EPIDEMAI_CACHE_RESPOSTA_MAX", 128)
    cache_resposta_ttl_s: float = _float("EPIDEMAI_CACHE_RESPOSTA_TTL_S", 7200.0)
    cache_resposta_dois_hits: bool = _bool("EPIDEMAI_CACHE_RESPOSTA_DOIS_HITS", True)

    # --- observabilidade (§62.25)
    # Log de metadados de FORMA — hash salgado da mensagem, tamanho do
    # histórico, n_hits, chars da resposta e duração por fase. NUNCA payload:
    # ver a regra em telemetria.py. Ligado por default DE PROPÓSITO: o valor
    # dele é não depender de alguém lembrar de ligar antes do tráfego que se
    # quer medir (a suíte de testes desliga, em tests/conftest.py).
    log_metadados: Path | None = field(default_factory=lambda: _path_ou_none(
        "EPIDEMAI_LOG_METADADOS", str(RAIZ / "data" / "logs" / "trafego.jsonl")))
    # Sal do hash. Vazio = `.sal` gerado ao lado do log (0600). Ver telemetria.py.
    log_sal: str = os.environ.get("EPIDEMAI_LOG_SAL", "")

    def __post_init__(self) -> None:
        if not math.isfinite(self.recuperacao_lock_timeout) or self.recuperacao_lock_timeout < 0:
            raise ValueError("recuperacao_lock_timeout deve ser finito e não negativo")
        if self.rerank_engine not in {"cross-encoder", "openvino"}:
            raise ValueError(f"rerank_engine inválido: {self.rerank_engine!r}")
        if self.rerank_batch <= 0:
            raise ValueError("rerank_batch deve ser positivo")
        if self.openvino_rerank_batch <= 0:
            raise ValueError("openvino_rerank_batch deve ser positivo")
        if not math.isfinite(self.pool_dedup_jaccard) or not 0.0 <= self.pool_dedup_jaccard <= 1.0:
            raise ValueError("pool_dedup_jaccard deve estar em [0, 1]")
        if self.top_k_pool < 0:
            raise ValueError("top_k_pool não pode ser negativo")
        if self.planejador_modo not in {"llm", "encoder"}:
            raise ValueError(f"planejador_modo inválido: {self.planejador_modo!r}")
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
        if self.rerank_limiar_minimo is not None and not math.isfinite(self.rerank_limiar_minimo):
            raise ValueError("rerank_limiar_minimo deve ser finito")
        if self.denso_limiar_minimo is not None and not math.isfinite(self.denso_limiar_minimo):
            raise ValueError("denso_limiar_minimo deve ser finito")
        self._validar_fase3()

    def _validar_fase3(self) -> None:
        if self.fusao_convexa_alpha is not None and (
            not math.isfinite(self.fusao_convexa_alpha) or not 0.0 <= self.fusao_convexa_alpha <= 1.0
        ):
            raise ValueError("fusao_convexa_alpha deve estar em [0, 1]")
        if self.rerank_pool_max < 0:
            raise ValueError("rerank_pool_max não pode ser negativo")
        if not math.isfinite(self.coerencia_agravo_penalidade) or self.coerencia_agravo_penalidade < 0.0:
            raise ValueError("coerencia_agravo_penalidade deve ser não negativo")
        if self.adaptive_k_gap is not None and (
            not math.isfinite(self.adaptive_k_gap) or self.adaptive_k_gap <= 0.0
        ):
            raise ValueError("adaptive_k_gap deve ser positivo")
        self._validar_cache_resposta()

    def _validar_cache_resposta(self) -> None:
        if self.cache_resposta_max_itens < 0:
            raise ValueError("cache_resposta_max_itens não pode ser negativo")
        if not math.isfinite(self.cache_resposta_ttl_s) or self.cache_resposta_ttl_s < 0.0:
            raise ValueError("cache_resposta_ttl_s deve ser finito e não negativo")


    def garantir_dirs(self) -> None:
        self.index_db.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
