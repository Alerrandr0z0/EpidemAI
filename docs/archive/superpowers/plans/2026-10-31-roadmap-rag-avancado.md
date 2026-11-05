# Roadmap de RAG Clínico Avançado em CPU — Plano de Implementação (v3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar o RAG Clínico de 2ª Geração do EpidemAI no Intel Core i5-12450H (AVX2/AVX-VNNI): (1) cabeçalho canônico de Contextual Chunking, (2) reranker ColBERT ultraleve via FastEmbed/ONNX, (3) difusão associativa HippoRAG com Personalized PageRank em SciPy. A Fase 4 (NLI) foi **medida e cancelada** em 2026-11-01 — ver `data/sweep/nli_2026-11-01.md`.

**Architecture:** Cada fase é um deploy independente atrás de feature flag com **default no motor legado**; o gabarito de 24 perguntas (`data/perguntas_dominio_v2.json`) é a régua de aceite de cada fase. A suíte de pytest roda **sem modelo, índice nem LLM** (conftest troca o lado denso por vetor determinístico) — todo teste de comportamento de modelo é feito com mock, e a validação real acontece nos scripts de avaliação fora da suíte.

**Tech Stack:** Python 3.12, SQLite, FastEmbed (Late Interaction) + ONNX Runtime, SciPy (CSR/PPR), Pytest. (Sem mDeBERTa/NLI — fase cancelada.)

**Spec:** `docs/superpowers/specs/2026-10-31-roadmap-rag-avancado-design.md`

## Estado atual medido (não repetir o erro da v1)

- O prefixo contextual **JÁ EXISTE**: `indexar.py:374-376` grava `texto = f"{ctx}\n\n{jan}"` com `ctx = "{stem}. {' > '.join(trilha)}."`; embeddings/BM25 já rodam sobre esse `texto`. Fase 1 **substitui** o formato, não cria um prefixo do zero.
- Testes do formato de `texto` vivem em `tests/conftest.py:72-75` (`_texto` reproduz o que `indexar.py` grava) — qualquer mudança de formato **tem que** atualizar esse seam na mesma task, ou a suíte quebra.
- Gabarito existente: 24 perguntas com chunk ids esperados em `data/perguntas_dominio_v2.json`. Chunk ids sobrevivem à reindexação (ordem de inserção é estável).
- Rerank atual: `Retriever.rerank()` (`retrieval.py:364-384`) sobre `unicamp-dl/mMiniLM-L6-v2-pt-v2` com flag `EPIDEMAI_RERANK`.
- `guard.py` (CitationGuard) é pós-LLM e permanece **intocado**: a alternativa de gate pré-LLM foi medida e descartada (ver Task 4 — NLI cancelado; o cross-encoder de rerank já cobre o caso com 0 MB extra).

## Global Constraints

- Hardware: Intel Core i5-12450H — AVX2 e AVX-VNNI; sem AVX-512, sem GPU.
- Orçamento de RAM: acréscimo total das fases ≤ 500 MB; contagem após medição: Fase 2 ≈ 250 MB + Fase 3 ≈ 15 MB = **≈ 265 MB** (Fase 4 cancelada: NLI custaria +187 a +622 MB por AUC ≤ 0,61). RSS medido no benchmark de cada fase.
- Integridade de testes: os 521 testes existentes permanecem verdes ao fim de **cada task**, com `pytest tests -q` rodando sem modelo/índice/LLM.
- Auditabilidade: proveniência (Guia, Capítulo, Seção, Página) intacta para o `SRAGFront`; campos estruturados do `SearchHit` não mudam.
- Respostas: 100% lastreadas no contexto, `CitationGuard` aprovado — nenhuma fase remove essa verificação.
- Rollback por fase: toda fase tem feature flag em `config.py` com default = comportamento legado (ou desligado). Desligar = rodar sem a variável de ambiente.
- Commits: `git add` explícito dos arquivos da task (novo arquivo não entra em `commit -am`).

## Revisão — foco 5 + testes de contenção

1. **Reindexação não quebra `gate()` nem infla chunks** → Task 1: teste do cabeçalho exato + suíte integral + `gate()` real na reindexação.
2. **ColBERT INT8: ≤ 150 MB RAM e p50 < 150 ms para 30 candidatos** → Task 2: benchmark (script da Task 0) quando `EPIDEMAI_RERANK_ENGINE=colbert`; na suíte, só o dispatch determinístico com motor falso.
3. **PPR em CSR esparso, < 10 ms** → Task 3: invariantes matemáticos determinísticos na suíte; tempo real só no benchmark fora da suíte.
4. **NLI descartado por medição (2026-11-01)** → Task 4 removida: com pergunta como hipótese, NLI tem AUC ≤ 0,61 (MiniLMv2-L6 int8) e o mDeBERTa rejeita 100% dos chunks do gabarito; o cross-encoder de produção já separa melhor (AUC 0,798) a 0 MB extra. Evidência: `data/sweep/nli_2026-11-01.md`.
5. **Rollback para o motor legado sempre disponível** → Tasks 2/3: teste de defaults (`Settings()` sem env: `rerank_engine=="cross-encoder"`, `hippo_enabled is False`).

---

### Task 0: Agregados @1/@3/@5 no harness existente (`experiments/avaliar.py`)

**Files:**
- Modify: `experiments/avaliar.py` (já rodado por `make avaliar`; hoje imprime diagnóstico por pergunta/faixa de rank)

**Interfaces:**
- Consumes: `run(caminho_gabarito, db, cache_dir)` existente; `data/perguntas_dominio_v2.json` (24 perguntas com `gabarito: list[int]`).
- Produces: `run()` passa a imprimir (e devolver no dict) agregados `@1 @3 @5` — fração de perguntas com ≥1 chunk do gabarito no top-k — e `ms p50` de busca e de rerank. Mesmo comando `make avaliar` usado como aceite nas Tasks 1-3.

- [ ] **Step 1: Estender `run()`** com o agregado @k e os p50 (o rank por pergunta já é calculado em `ranquear`; falta agregar e imprimir no bloco final).
- [ ] **Step 2: Baseline fora da suíte**:
  ```bash
  make avaliar | tee data/sweep/baseline_$(date +%F).txt
  ```
  Expected: bloco `AGREGADOS @1 … @3 … @5 … p50 busca … p50 rerank …`. Exige índice + modelos reais (não roda na suíte de 521).
- [ ] **Step 3: Commit**
  ```bash
  git add experiments/avaliar.py data/sweep/baseline_*.txt
  git commit -m "eval(harness): agregados @1/@3/@5 e p50 de busca/rerank no make avaliar + baseline"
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
  make avaliar                               # @1/@3/@5 ≥ baseline da Task 0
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
      d = np.array([[0.0, 1.0], [1.0, 0.0]])          # cada token da query tem um par cosseno 1.0 no doc
      assert pontuar_maxsim(q, d) == 2.0               # soma dos máximos (1.0 + 1.0)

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
  EPIDEMAI_RERANK_ENGINE=colbert make avaliar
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
  EPIDEMAI_HIPPO=1 make avaliar > data/sweep/hippo_on.txt
  make avaliar > data/sweep/hippo_off.txt
  ```
  Aceite (Review Focus 3): @ não piora e o passo matricial < 10 ms (medido no benchmark; na suíte só os invariantes). Se não ganhar, **não vira default** — concluído no commit.
- [ ] **Step 6: Commit**
  ```bash
  git add pyproject.toml src/epidemai/config.py src/epidemai/hippo.py src/epidemai/retrieval.py tests/test_hippo.py data/sweep/hippo_*.txt
  git commit -m "feat(hippo): difusao associativa por Personalized PageRank em CSR com lexico deterministico (flag EPIDEMAI_HIPPO)"
  ```

---

### Task 4 (Fase 4): NLI pré-LLM — CANCELADA por medição (2026-11-01)

Nenhum código entra nesta fase. A decisão tem evidência registrada em `data/sweep/nli_2026-11-01.md` (script `experiments/exp_nli.py`; 24 perguntas do gabarito, 248 pares):

| modelo | disco | RAM pico | lat p50 | mantém positivos do gabarito | AUC |
|---|---:|---:|---:|---:|---:|
| NLI MiniLMv2-L6-mnli-xnli int8 (107M) | 107 MB | +187 MB | 12 ms | 55,4% | 0,607 |
| NLI mDeBERTa-v3-base-xnli int8 (279M) | 338 MB | +622 MB | 144–159 ms | **0,0%** | 0,239–0,531 |
| CE produção `mMiniLM-L6-v2-pt-v2` (já carregado) | 428 MB fp32 | **0 MB marginal** | 24 ms | 60,7% | **0,798** |

- O mDeBERTa rejeita **100% dos chunks do gabarito** (falso-descarte 56/56) — esvaziaria o contexto em produção.
- 4 formulações de hipótese testadas (pergunta verbatim, "Informações sobre…", "Este texto responde…", pergunta na premissa): nenhuma passa de AUC 0,61.
- Modelo menor pesquisado e testado: `multilingual-MiniLMv2-L6-mnli-xnli` (107M) é o menor NLI multilíngue 3-classes credível (o PT `bert-base-portuguese-cased-nli-assin-2` é BertModel/ST sem cabeça). Menor não resolve — a limitação é da tarefa.
- O cross-encoder de produção **já é o melhor gate** e custa 0 MB extra; `Horizon-Labs/multilingual-reranker-small` (AUC 0,864) custa +451 MB e 81 ms — não compensa.
- **Follow-up opcional (fora deste plano):** piso *relativo* no score do rerank existente, calibrado em `make avaliar` — implementar apenas se o harness mostrar ganho de contexto sem falso-descarte.

---

## Notas de execução

- Ordem: Task 0 → 1 → 2 → 3. A Fase 1 antes das demais é pré-requisito do token de escopo; a Fase 3 consome o léxico/mensuração da anterior. A Task 4 é registro da decisão de cancelamento do NLI (sem código).
- `make avaliar` (harness `experiments/avaliar.py`) e reindexação NÃO entram na suíte de 521 (exigem índice, modelos e ~1 h); são gates manuais com saída registrada em `data/sweep/`.
- Backmatter (139 chunks de referências) e dedup continuam valendo — nenhum filtro novo os substitui.
