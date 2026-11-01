# Roadmap de RAG Clínico Avançado em CPU — Plano de Implementação (v2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar o RAG Clínico de 2ª Geração do EpidemAI no Intel Core i5-12450H (AVX2/AVX-VNNI): (1) cabeçalho canônico de Contextual Chunking, (2) reranker ColBERT ultraleve via FastEmbed/ONNX, (3) difusão associativa HippoRAG com Personalized PageRank em SciPy, (4) filtro NLI pré-LLM.

**Architecture:** Cada fase é um deploy independente atrás de feature flag com **default no motor legado**; o gabarito de 24 perguntas (`data/perguntas_dominio_v2.json`) é a régua de aceite de cada fase. A suíte de pytest roda **sem modelo, índice nem LLM** (conftest troca o lado denso por vetor determinístico) — todo teste de comportamento de modelo é feito com mock, e a validação real acontece nos scripts de avaliação fora da suíte.

**Tech Stack:** Python 3.12, SQLite, FastEmbed (Late Interaction) + ONNX Runtime, SciPy (CSR/PPR), mDeBERTa-v3-XNLI (INT8 ONNX), Pytest.

**Spec:** `docs/superpowers/specs/2026-10-31-roadmap-rag-avancado-design.md`

## Estado atual medido (não repetir o erro da v1)

- O prefixo contextual **JÁ EXISTE**: `indexar.py:374-376` grava `texto = f"{ctx}\n\n{jan}"` com `ctx = "{stem}. {' > '.join(trilha)}."`; embeddings/BM25 já rodam sobre esse `texto`. Fase 1 **substitui** o formato, não cria um prefixo do zero.
- Testes do formato de `texto` vivem em `tests/conftest.py:72-75` (`_texto` reproduz o que `indexar.py` grava) — qualquer mudança de formato **tem que** atualizar esse seam na mesma task, ou a suíte quebra.
- Gabarito existente: 24 perguntas com chunk ids esperados em `data/perguntas_dominio_v2.json`. Chunk ids sobrevivem à reindexação (ordem de inserção é estável).
- Rerank atual: `Retriever.rerank()` (`retrieval.py:364-384`) sobre `unicamp-dl/mMiniLM-L6-v2-pt-v2` com flag `EPIDEMAI_RERANK`.
- `guard.py` (CitationGuard) é pós-LLM e **não** recebe o filtro NLI — o filtro fica por conta própria em `nli.py`, acoplado ao `pipeline.py`.

## Global Constraints

- Hardware: Intel Core i5-12450H — AVX2 e AVX-VNNI; sem AVX-512, sem GPU.
- Orçamento de RAM: acréscimo total das fases ≤ 500 MB; contagem real ≈ 415 MB (Fase 2 ≈ 250, Fase 3 ≈ 15, Fase 4 ≈ 150). RSS medido no benchmark de cada fase.
- Integridade de testes: os 521 testes existentes permanecem verdes ao fim de **cada task**, com `pytest tests -q` rodando sem modelo/índice/LLM.
- Auditabilidade: proveniência (Guia, Capítulo, Seção, Página) intacta para o `SRAGFront`; campos estruturados do `SearchHit` não mudam.
- Respostas: 100% lastreadas no contexto, `CitationGuard` aprovado — nenhuma fase remove essa verificação.
- Rollback por fase: toda fase tem feature flag em `config.py` com default = comportamento legado (ou desligado). Desligar = rodar sem a variável de ambiente.
- Commits: `git add` explícito dos arquivos da task (novo arquivo não entra em `commit -am`).

## Revisão — foco 5 + testes de contenção

1. **Reindexação não quebra `gate()` nem infla chunks** → Task 1: teste do cabeçalho exato + suíte integral + `gate()` real na reindexação.
2. **ColBERT INT8: ≤ 150 MB RAM e p50 < 150 ms para 30 candidatos** → Task 2: benchmark (script da Task 0) quando `EPIDEMAI_RERANK_ENGINE=colbert`; na suíte, só o dispatch determinístico com motor falso.
3. **PPR em CSR esparso, < 10 ms** → Task 3: invariantes matemáticos determinísticos na suíte; tempo real só no benchmark fora da suíte.
4. **NLI não descarta chunks legítimos com formulação indireta** → Task 4: 0 descartes dos chunks do gabarito, medidos no script da Task 0; na suíte, mock do classificador.
5. **Rollback para o motor legado sempre disponível** → Tasks 2/3/4: teste de defaults (`Settings()` sem env: `rerank_engine=="cross-encoder"`, `hippo_enabled is False`, `nli_filter is False`).

---

### Task 0: Harness de avaliação com o gabarito existente (`scripts/avaliar_rag.py`)

**Files:**
- Create: `scripts/avaliar_rag.py`

**Interfaces:**
- Consumes: `Retriever` (`src/epidemai/retrieval.py`), `data/perguntas_dominio_v2.json` (lista de `{pergunta, tema, gabarito: list[int]}`).
- Produces: comando `python scripts/avaliar_rag.py [--limite N]` → tabela por pergunta (rank do melhor chunk do gabarito, rank do pior, ausentes) + agregados `@1 @3 @5` (fração de perguntas com ≥1 chunk do gabarito no top-k) + ms p50 de busca e ms p50 de rerank (via `Retriever.rerank` isolado). Reúso nas Tasks 1, 2, 3, 4.

- [ ] **Step 1: Escrever o script** (~60-80 linhas): carrega gabarito, chama `Retriever().buscar(p, top_k=50)` por pergunta, computa ranks de ids do gabarito, imprime agregados.
- [ ] **Step 2: Smoke test fora da suíte**
  Run: `python scripts/avaliar_rag.py --limite 5`
  Expected: tabela com 5 perguntas e agregados numéricos (ex.: `@1 0.6 | @3 0.8 | @5 0.8 | p50 busca 240 ms`). Não é teste de pytest — exige índice real + modelos no ambiente.
- [ ] **Step 3: Baseline antes da Fase 1** — Rodar completo e registrar números no commit:
  ```bash
  python scripts/avaliar_rag.py > data/sweep/baseline_$(date +%F).txt
  git add scripts/avaliar_rag.py data/sweep/baseline_*.txt
  git commit -m "eval(harness): avaliador @1/@3/@5 sobre o gabarito de dominio (24 perguntas) + baseline"
  ```

---

### Task 1 (Fase 1): Cabeçalho canônico de Contextual Chunking (`indexar.py`)

**Files:**
- Modify: `src/epidemai/indexar.py:374` (substituição do `ctx`)
- Create: `tests/test_indexar_contexto.py`
- Modify: `tests/conftest.py:72-75` (seam `_texto`)

**Interfaces:**
- Consumes: `FICHAS` de `src/epidemai/paginas.py` (`data/ficha.json`: stem → `{titulo, ...}`); `parse_markdown` produz `trilha = [cap, titulo]` (len 2) ou `[titulo]`.
- Produces: `montar_contexto(nomemd: str, trilha: list[str], fichas: dict[str, dict] | None = None) -> str` em `indexar.py` (sem `fichas`, usa o `FICHAS` do módulo; o parâmetro existe para o teste não depender do conteúdo real de `ficha.json`). Formato exato, com `Tipo` vindo de `_CONDICAO_POR_CAPITULO` (3 entradas, default ausente):
  ```python
  _CONDICAO_POR_CAPITULO = {
      "INFLUENZA SAZONAL": "SRAG", "Influenza sazonal": "SRAG", "COVID-19": "SRAG",
  }   # demais capítulos: omitir o campo Tipo (default "")
  ```

- [ ] **Step 1: Escrever o teste que falha (RED)** — `tests/test_indexar_contexto.py`:
  ```python
  from epidemai.indexar import montar_contexto

  FICHAS_TESTE = {"guia-covid": {"titulo": "Guia de vigilância integrada da Covid-19 e outros vírus respiratórios"}}

  def test_cabecalho_completo():
      trilha = ["INFLUENZA SAZONAL", "Manifestações clínicas"]
      esperado = ("[Contexto Clínico: Guia: Guia de vigilância integrada da Covid-19 e outros vírus respiratórios"
                  " | Agravo: INFLUENZA SAZONAL | Tipo: SRAG | Seção: Manifestações clínicas]")
      assert montar_contexto("guia-covid", trilha, FICHAS_TESTE) == esperado

  def test_capitulo_sem_trilha_completa_e_sem_tipo():
      assert montar_contexto("stem-qualquer", ["Leptospirose"], {}) == \
          "[Contexto Clínico: Guia: stem-qualquer | Seção: Leptospirose]"
  ```
  Regras fixadas no corpo de `montar_contexto`: guia = `fichas[nomemd]["titulo"]` quando existir, senão `nomemd`; `Tipo` só entra quando `trilha[0]` está no mapa; campos omitidos não deixam `|` pendente.
- [ ] **Step 2: Rodar e validar falha** — Run: `python -m pytest tests/test_indexar_contexto.py -q` — Expected: FAIL com `ImportError: cannot import name 'montar_contexto'`.
- [ ] **Step 3: Implementar `montar_contexto`** em `indexar.py` (função pura, usa `FICHAS` como default do parâmetro `fichas`) e substituir `indexar.py:374`: `ctx = montar_contexto(nome, trilha)`. **Não** mexer no schema (`texto` continua o campo embutido; `corpo`/citação intactos, então o frontend não quebra).
- [ ] **Step 4: Rodar e validar sucesso (GREEN)** — Run: `python -m pytest tests/test_indexar_contexto.py -q` — Expected: PASS (2 testes).
- [ ] **Step 5: Atualizar o seam do conftest** — `tests/conftest.py:72-75`: `texto` = cabeçalho no formato novo com guia fixo `"Guia de vigilância em saúde"`. Run: `python -m pytest tests -q` — Expected: 521 + 2 novos PASS; se algum teste além desses falhar por formato de `texto`, há um acoplador não mapeado — resolver na task antes de prosseguir.
- [ ] **Step 6: Reindexação real + gate + gabarito** (fora da suíte, ~1 h de docling; PDFs de `docs/`):
  ```bash
  python -m epidemai.indexar --forcar        # gate() TEM que aprovar (troca atômica)
  python scripts/avaliar_rag.py              # @1/@3/@5 ≥ baseline da Task 0
  ```
  Expected: gate aprova (`índice vigente preservado` NÃO aparecer); @1/@3/@5 não pioram — é a métrica do Review Focus 1. Se @ cair, reportar no commit e NÃO virar default sem validação.
- [ ] **Step 7: Commit**
  ```bash
  git add src/epidemai/indexar.py tests/test_indexar_contexto.py tests/conftest.py
  git commit -m "feat(indexar): contextual chunking com cabecalho canonico de escopo (Guia|Agravo|Tipo|Secao)"
  ```

---

### Task 2 (Fase 2): Reranker ColBERT ultraleve via FastEmbed (`colbert.py`)

**Files:**
- Modify: `pyproject.toml` (deps), `src/epidemai/config.py`, `src/epidemai/retrieval.py:364-384`
- Create: `src/epidemai/colbert.py`, `tests/test_colbert.py`

**Interfaces:**
- Consumes: `Settings` (`config.py`), `Retriever.rerank` e `Retriever._corpus()` (ids↔textos alinhados).
- Produces:
  ```python
  # colbert.py
  def pontuar_maxsim(emb_q: np.ndarray, emb_d: np.ndarray) -> float:
      """emb (Q, 96) × emb (D, 96) → soma por token de query do máximo cosseno em tokens do doc."""
  class ColBertReranker:
      def __init__(self, modelo: str = "answerai-colbert-small-v1") -> None
      def carregar(self) -> None       # lazy: QueryLateInteraction + TextLateInteraction do fastembed
      def pontuar(self, pergunta: str, documentos: list[str]) -> np.ndarray  # shape (len(documentos),)
  ```
  - **Config:** `rerank_engine: str = os.environ.get("EPIDEMAI_RERANK_ENGINE", "cross-encoder")` e `colbert_model: str = os.environ.get("EPIDEMAI_COLBERT", "answerai-colbert-small-v1")` em `config.py` (junto dos demais campos de rerank, `config.py:95-102`).
  - **Dispatch em `rerank()`** (`retrieval.py:368-374`), antes do caminho do cross-encoder:
    ```python
    if self.cfg.rerank_engine == "colbert":
        textos = [corpo_texto(c) for c in candidatos]   # via self._corpus() (paralelo a self._ids)
        ordem = [candidatos[i] for i in np.argsort(self._colbert().pontuar(pergunta, textos))[::-1]]
    ```
    a cascata 2ª fase (`rerank_2_*`) segue igual; fallback seguro: qualquer outro valor → cross-encoder legado.

- Deps (`pyproject.toml`, bloco `# --- recuperação`): `"fastembed>=0.7"`, `"onnxruntime>=1.19"`.

- [ ] **Step 1: Teste do MaxSim puro (RED)** — `tests/test_colbert.py` (sem fastembed — suíte não baixa modelo):
  ```python
  import numpy as np
  from epidemai.colbert import pontuar_maxsim

  def test_maxsim_soma_maximos_por_token_da_query():
      q = np.array([[1.0, 0.0], [0.0, 1.0]])          # 2 tokens, dim 2
      d = np.array([[0.0, 1.0], [1.0, 0.0]])          # doc: token1 casa exato, token2 ortogonal
      assert pontuar_maxsim(q, d) == np.float32(1.5).item()

  def test_maxsim_deterministico_em_dim_96():
      rng = np.random.default_rng(7)
      a, b = rng.normal(size=(5, 96)).astype("float32"), rng.normal(size=(30, 96)).astype("float32")
      assert pontuar_maxsim(a, b) == pontuar_maxsim(a, b)

  def test_flag_default_e_cross_encoder():
      from epidemai.config import Settings
      assert Settings().rerank_engine == "cross-encoder"   # Review Focus 5
  ```
- [ ] **Step 2: Rodar e validar falha** — Run: `python -m pytest tests/test_colbert.py -q` — Expected: FAIL `ModuleNotFoundError: No module named 'epidemai.colbert'`.
- [ ] **Step 3: Implementar `colbert.py`** — `pontuar_maxsim` (numpy puro, sem torch), `ColBertReranker` com import de fastembed **dentro de `carregar()`** (lazy — o import no topo quebraria a suíte sem fastembed no env de teste).
- [ ] **Step 4: Dispatch no `rerank` + testes GREEN** — modifique `retrieval.py:368-374` com o dispatch; Run: `python -m pytest tests/test_colbert.py tests/test_retrieval.py -q` — Expected: PASS.
- [ ] **Step 5: Suíte integral** — Run: `python -m pytest tests -q` — Expected: 521 + 2 + demais PASS.
- [ ] **Step 6: Gabarito + benchmark (fora da suíte, i5-12450H)**:
  ```bash
  EPIDEMAI_RERANK_ENGINE=colbert python scripts/avaliar_rag.py
  ```
  Aceite (Review Focus 2): @1/@3/@5 **não pioram** vs baseline e p50 de rerank < 150 ms para ≤ 30 candidatos. Se o ColBERT perder em PT (base MS MARCO/EN — risco declarado no spec), o default permanece `cross-encoder` e a conclusão entra no commit; o flag fica como caminho de baixa latência documentado.
- [ ] **Step 7: Commit**
  ```bash
  git add pyproject.toml src/epidemai/config.py src/epidemai/colbert.py src/epidemai/retrieval.py tests/test_colbert.py
  git commit -m "feat(retrieval): reranker ColBERT ultraleve (Late Interaction, fastembed/ONNX) com flag EPIDEMAI_RERANK_ENGINE"
  ```

---

### Task 3 (Fase 3): HippoRAG léxico-determinístico + PPR em SciPy (`hippo.py`)

**Files:**
- Modify: `pyproject.toml` (deps: `"scipy>=1.14"`), `src/epidemai/config.py`, `src/epidemai/retrieval.py` (`buscar`, região `493-585`)
- Create: `src/epidemai/hippo.py`, `tests/test_hippo.py`

**Interfaces:**
- Consumes: corpus `(ids, textos)` já lido pelo `Retriever._corpus()`; pergunta ativada.
- Produces (decisões que a v1 não tomava):
  ```python
  # hippo.py — extração é por LÉXICO exato (sem NER/sem modelo): determinístico e auditável
  def carregar_lexico() -> dict[str, tuple[str, ...]]:
      """4 tipos: agravo | sintoma | fator_risco | medicamento. 24 entradas semente
      ("Dengue", "Leptospirose", "SRAG", "Hantavirose", "COVID-19", "Influenza",
       "Dispneia", "Dor torácica", "Cianose", "Taquicardia", "Tosse seca", "Fadiga",
       "Gestante", "Diabético", "Obesidade", "Tabagista", "Imunossupressão", "Idoso",
       "Oseltamivir", "Nirmatrelvir", "Dexametasona", "Hidratação", "Oxigenoterapia", "Vacinação")
      — matching por substring não-accentuada (lower, sem diacríticos)."""
  def construir_grafo(corpus: list[tuple[int, str]], lexico: dict[str, tuple[str, ...]]) -> tuple[csr_matrix, dict[str, int], dict[int, list[int]]]:
      """(W linhomormalizada n×n, entidade→índice, chunk→[índices de entidade]).
      Entidade-entidade: coocorrência no mesmo chunk, peso 1. W = D^-1·A (CSR)."""
  def difundir_pagerank(sementes: dict[str, float], W: csr_matrix, d: float = 0.85, passos: int = 3) -> np.ndarray:
      """pₜ₊₁ = (1-d)·q + d·(Wᵀ·pₜ); q uniforme sobre sementes. Vetor n com soma ≤ 1+ε."""
  def sementes_da_pergunta(pergunta: str, entidade_idx: dict[str, int], lexico: dict[str, tuple[str, ...]]) -> dict[str, float]  # peso 1.0 por match
  def boost_chunks(ppr: np.ndarray, chunk_ent: dict[int, list[int]]) -> dict[int, float]  # média do ppr das entidades do chunk
  ```
  - **Config:** `hippo_enabled: bool = _bool("EPIDEMAI_HIPPO", False)`, `hippo_alpha: float = float(os.environ.get("EPIDEMAI_HIPPO_ALPHA", "0.5"))`.
  - **Integração em `Retriever.buscar`:** quando `hippo_enabled`, `score[cid] *= (1 + hippo_alpha·boost.get(cid, 0.0))` **do lado do score do RRF da âncora (~`retrieval.py:574`)** — reordena o pool ANTES do rerank; com cross-encoder ligado o efeito real é medido no gabarito, não assumido.

- [ ] **Step 1: Testes (RED)** — `tests/test_hippo.py` (sem modelo; scipy é dep nova):
  ```python
  import numpy as np
  from epidemai.hippo import (construir_grafo, difundir_pagerank,
                               sementes_da_pergunta, boost_chunks, carregar_lexico)

  CORPUS = [
      (1, "SRAG grave exige Oseltamivir em idoso"),
      (2, "Dengue causa Fadiga"),
      (3, "Vacinação anual reduz complicações de SRAG"),
  ]   # chunk 1: {srag, oseltamivir, idoso}; 2: {dengue, fadiga}; 3: {vacinacao, srag}

  def test_coocorrencia_cria_aresta_e_normaliza():
      W, ents, chunk_ent = construir_grafo(CORPUS, carregar_lexico())
      srag, osel = ents["srag"], ents["oseltamivir"]
      assert W[osel, srag] > 0 and W[srag, ents["vacinacao"]] > 0
      assert W[osel, ents["dengue"]] == 0             # nunca coocorrem no CORPUS

  def test_pagerank_difunde_para_vizinhos():
      W, ents, chunk_ent = construir_grafo(CORPUS, carregar_lexico())
      p = difundir_pagerank({ents["srag"]: 1.0}, W)
      assert 0.999 < p.sum() <= 1.001                  # conservação de massa com W col-estocástica
      assert p[ents["oseltamivir"]] > p[ents["dengue"]] # multi-hop: srag→oseltamivir (dengue em componente própria: 0)

  def test_boost_prioriza_chunk_reativo():
      W, ents, chunk_ent = construir_grafo(CORPUS, carregar_lexico())
      p = difundir_pagerank({ents["srag"]: 1.0}, W)
      b = boost_chunks(p, chunk_ent)
      assert b[1] > b[2] >= 0

  def test_sementes_da_pergunta_ativa_so_lexico():
      ents = {"dengue": 0, "srag": 3, "oseltamivir": 4, "idoso": 5}
      sem = sementes_da_pergunta("conduta para SRAG em idoso diabético", ents, carregar_lexico())
      assert set(sem) == {"srag", "idoso"}             # 'diabetico' está no léxico, não é nó -> descartado

  def test_flag_default_desligada():
      from epidemai.config import Settings
      s = Settings()
      assert s.hippo_enabled is False and s.hippo_alpha == 0.5   # Review Focus 5
  ```
  Nós do grafo: só entidades que ocorrem em ≥1 chunk (não há nó pendente/dangling).
- [ ] **Step 2: Rodar e validar falha** — Run: `python -m pytest tests/test_hippo.py -q` — Expected: FAIL `ModuleNotFoundError`.

- [ ] **Step 3: Implementar `hippo.py`** — scipy CSR, PPR iterativo (d, passos fixados acima), normalização própria (`NFKD → ascii → non-word → espaço`) sem importar `retrieval.py` (evita ciclo).
- [ ] **Step 4: Integrar boost + flag** — patch no `buscar` conforme Integração; Run: `python -m pytest tests -q` — Expected: integral PASS (521 + anteriores + novos).
- [ ] **Step 5: Gabarito on/off (fora da suíte)**:
  ```bash
  EPIDEMAI_HIPPO=1 python scripts/avaliar_rag.py > data/sweep/hippo_on.txt
  python scripts/avaliar_rag.py > data/sweep/hippo_off.txt
  ```
  Aceite (Review Focus 3): @ não piora e o passo matricial < 10 ms (medido no benchmark; na suíte só os invariantes). Se não ganhar, **não vira default** — concluído no commit.
- [ ] **Step 6: Commit**
  ```bash
  git add pyproject.toml src/epidemai/config.py src/epidemai/hippo.py src/epidemai/retrieval.py tests/test_hippo.py data/sweep/hippo_*.txt
  git commit -m "feat(hippo): difusao associativa por Personalized PageRank em CSR com lexico deterministico (flag EPIDEMAI_HIPPO)"
  ```

---

### Task 4 (Fase 4): Filtro NLI pré-LLM (`nli.py`, hook no `pipeline.py`)

**Files:**
- Modify: `src/epidemai/config.py`, `src/epidemai/pipeline.py` (~205-225, método que chama `self._retriever.buscar(...)` na linha 211)
- Create: `src/epidemai/nli.py`, `tests/test_nli.py`

**Interfaces:**
- Consumes: `SearchHit.corpo` (premissa), pergunta (hipótese); `settings.cache_dir` para o ONNX quantizado; onnxruntime da Task 2.
- Produces:
  ```python
  # nli.py
  class FiltroNLI:
      def __init__(self, modelo: str, caminho_cache: Path) -> None
      def carregar(self) -> None     # lazy; exporta/quantiza ONNX (INT8 via quantize_dynamic) na 1ª execução
      def classificar(self, premissa: str, hipotese: str) -> str    # 'entailment' | 'neutro' | 'contradicao'
      def filtrar(self, pergunta: str, hits: list[SearchHit]) -> tuple[list[SearchHit], dict]
          # premissa = h.corpo; hipótese = pergunta textual; descarta 'neutro'/'contradicao'
          # dict de relatório: {"avaliados": n, "descartados": n, por_label: {...}}
  ```
  - **Config:** `nli_filter: bool = _bool("EPIDEMAI_NLI_FILTER", False)`; `nli_model: str = os.environ.get("EPIDEMAI_NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")` (PT-capável — correção do spec 2026-11-01).
  - **Hook no `pipeline.py`** logo após `hits = self._retriever.buscar(_ancorar_pergunta(...), topico=topico)`:
    ```python
    if self.cfg.nli_filter:
        hits, _relatorio_nli = self._filtro_nli().filtrar(pergunta, hits)   # singleton lazy como self._ce
    ```
    `guard.py`/CitationGuard intocado (pós-LLM).

- [ ] **Step 1: Testes (RED)** — `tests/test_nli.py` (sem modelo — suíte não baixa pesos; a pureza fica em funções de módulo e o modelo deriva dentro da classe):
  ```python
  from epidemai.retrieval import SearchHit
  from epidemai.nli import filtrar_hits

  def hit(corpo: str) -> SearchHit:
      return SearchHit(chunk_id=7, score=1.0, titulo="T", contexto="C", corpo=corpo,
                       guia="G", capitulo="CAP", secao="S")

  def test_descarta_quando_nao_entailment():
      saida, rel = filtrar_hits("quais critérios definem um caso de SRAG?",
                                [hit("O mosquito Aedes aegypti transmite dengue.")],
                                classificador=lambda p, h: "neutro")
      assert saida == [] and rel["descartados"] == 1

  def test_mantem_entailment_e_relatorio():
      saida, rel = filtrar_hits("qual o agente etiológico da dengue?",
                                 [hit("A dengue é causada pelo mosquito Aedes aegypti.")],
                                 classificador=lambda p, h: "entailment")
      assert len(saida) == 1 and rel["descartados"] == 0

  def test_flag_default_off():
      from epidemai.config import Settings
      s = Settings()
      assert s.nli_filter is False and "mDeBERTa" in s.nli_model   # Review Focus 4/5
  ```
  Assinatura decidida: `filtrar_hits(pergunta: str, hits: list[SearchHit], classificador: Callable[[str, str], str]) -> tuple[list[SearchHit], dict]` (função de módulo pura, testada com classificador injetado) e `hit_pertinente(classificador, corpo, pergunta) -> bool`; `FiltroNLI.filtrar` delega a ela com `self.classificar`. A verificação de zero-falsos-descartes (Review Focus 4) é aceita offline no Step 5.
- [ ] **Step 2: Rodar e validar falha** — Run: `python -m pytest tests/test_nli.py -q` — Expected: FAIL `No module named 'epidemai.nli'`.
- [ ] **Step 3: Implementar `nli.py`** — `hit_pertinente` = `classificar(corpo[:512], pergunta[:128]) == "entailment"` (limites de tokens fixados: premissa 512 chars truncados, hipótese = 128); exportação ONNX em `carregar()` com `torch.onnx.export` + `quantize_dynamic`; labels XNLI mapeados `{0: 'contradicao', 1: 'neutro', 2: 'entailment'}` (ordem do config do modelo).
- [ ] **Step 4: Hook + suíte GREEN** — patch do `pipeline.py` conforme Interfaces; Run: `python -m pytest tests -q` — Expected: integral PASS.
- [ ] **Step 5: Gabarito com filtro (fora da suíte)**:
  ```bash
  EPIDEMAI_NLI_FILTER=1 python scripts/avaliar_rag.py
  ```
  Aceite: **0 chunks do gabarito descartados** (Review Focus 4 — formulação indireta sobrevive) e @1/@3/@5 não pioram. Contrário → flag permanece False e conclusão no commit.
- [ ] **Step 6: Commit**
  ```bash
  git add src/epidemai/config.py src/epidemai/nli.py src/epidemai/pipeline.py tests/test_nli.py
  git commit -m "feat(nli): filtro de implicacao logica pre-LLM em ONNX INT8 (XNLI pt) com flag EPIDEMAI_NLI_FILTER"
  ```

---

## Notas de execução

- Ordem: Task 0 → 1 → 2 → 3 → 4. A Fase 1 antes das demais é pré-requisito do token de escopo; as Fases 3/4 consomem o léxico/mensuração das anteriores.
- `scripts/avaliar_rag.py` e reindexação NÃO entram na suíte de 521 (exigem índice, modelos e ~1 h); são gates manuais com saída registrada em `data/sweep/`.
- Backmatter (139 chunks de referências) e dedup continuam valendo — nenhum filtro novo os substitui.
