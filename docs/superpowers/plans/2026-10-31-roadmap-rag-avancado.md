# Roadmap de RAG Clínico Avançado em CPU — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar o roadmap de RAG Clínico de 2ª Geração do EpidemAI no processador Intel Core i5-12450H (AVX2/AVX-VNNI), composto por (1) Contextual Chunking, (2) ColBERT Ultraleve via FastEmbed/ONNX, (3) HippoRAG com PageRank em SciPy e (4) Filtro de Entailment NLI.

**Architecture:** Evolução em 4 fases desacopladas: a Fase 1 ancora o escopo nos dados de indexação com metadados semânticos; a Fase 2 substitui o Cross-Encoder tradicional por Late Interaction (< 50 ms); a Fase 3 introduz difusão por grafo associativo (< 10 ms); e a Fase 4 adiciona rejeição de premissas não implicadas logicamente.

**Tech Stack:** Python 3.12, SQLite FTS5, FastEmbed/ONNX Runtime, SciPy (Sparse CSR / PageRank), Gemma-4-E2B (LiteRT-LM), Pytest.

**Spec:** `docs/superpowers/specs/2026-10-31-roadmap-rag-avancado-design.md`

## Global Constraints

- Hardware: Totalmente compatível com Intel Core i5-12450H (AVX2 e AVX-VNNI, sem exigir AVX-512 ou GPU).
- Orçamento de RAM: O acréscimo total somado das 4 fases não pode ultrapassar 500 MB de RAM.
- Integridade de Testes: Todos os 521 testes existentes devem continuar verdes em cada fase.
- Auditabilidade: Cada chunk recuperado deve preservar sua proveniência estrita (Guia, Capítulo, Seção, Página).
- Respostas: 100% lastreadas no contexto documental, com `CitationGuard` aprovado.

## Review Focus

1. A reindexação com Contextual Chunking (Fase 1) não deve quebrar o threshold do `gate()` nem inflar o tamanho dos chunks além de `MAX_CHARS_CHUNK` (4.000 chars).
2. O modelo ColBERT (Fase 2) deve operar em modo INT8 com ONNX Runtime para não exceder 150 MB de RAM e 100 ms de latência em CPU.
3. A matriz do HippoRAG (Fase 3) deve usar formato esparso CSR em SciPy para convergir em menos de 10 ms em CPU.
4. O filtro NLI (Fase 4) não deve descartar chunks legítimos com formulações indiretas de critérios clínicos.
5. Os comandos de rollback para o motor híbrido legado devem existir via feature flags em `config.py`.

---

### Fase 1: Contextual Chunking na Indexação (`indexar.py`)

#### Task 1.1: Enriquecimento Semântico dos Chunks durante o Parse
**Files:**
- Modify: `src/epidemai/indexar.py:360-388`
- Test: `tests/test_indexar.py`

- [ ] **Step 1: Escrever teste de unidade para o prefixo de contextual chunking**
  - Verificar que o `texto` gerado para o chunk contém o cabeçalho padronizado:
    `[Guia: {guia} | Capítulo: {capitulo} | Título: {titulo}]` antes do corpo.
- [ ] **Step 2: Rodar teste e validar falha (RED)**
- [ ] **Step 3: Implementar a injeção do cabeçalho em `src/epidemai/indexar.py`**
- [ ] **Step 4: Rodar teste e validar sucesso (GREEN)**
- [ ] **Step 5: Executar reindexação controlada do banco temporário e validar o `gate()`**
- [ ] **Step 6: Commit da Task 1.1**
  ```bash
  git commit -am "feat(indexar): implementa contextual chunking com metadados de escopo nos chunks"
  ```

---

### Fase 2: ColBERT Ultraleve via FastEmbed/ONNX (`retrieval.py`)

#### Task 2.1: Wrapper de Late Interaction com `answerai-colbert-small-v1`
**Files:**
- Modify: `src/epidemai/config.py`
- Create: `src/epidemai/colbert.py`
- Test: `tests/test_colbert.py`

- [ ] **Step 1: Escrever teste de unidade para o motor ColBERT em ONNX**
  - Testar pontuação `MaxSim` entre query e candidatos em português.
  - Verificar que a execução em CPU utiliza `AVX2` e leva menos de 80 ms para 30 candidatos.
- [ ] **Step 2: Implementar classe `ColBertReranker` em `src/epidemai/colbert.py` via ONNX Runtime**
- [ ] **Step 3: Integrar `ColBertReranker` como opção em `src/epidemai/retrieval.py`**
  - Flag de configuração: `EPIDEMAI_RERANK_ENGINE="colbert"` (default fallback: `"cross-encoder"`).
- [ ] **Step 4: Validar suíte de testes e benchmark de latência no i5-12450H**
- [ ] **Step 5: Commit da Task 2.1**
  ```bash
  git commit -am "feat(retrieval): adiciona reranker ColBERT ultraleve (33M) acelerado em AVX2"
  ```

---

### Fase 3: HippoRAG — Grafo de Entidades Clínicas e PageRank (`hippo.py`)

#### Task 3.1: Grafo Esparso de Entidades e Algoritmo Personalized PageRank
**Files:**
- Create: `src/epidemai/hippo.py`
- Test: `tests/test_hippo.py`

- [ ] **Step 1: Escrever teste de unidade para difusão PageRank sobre matriz CSR SciPy**
  - Verificar que a ativação de nós de sintomas de SRAG converge em nós de complicações e oseltamivir em < 10 ms.
- [ ] **Step 2: Implementar construtor offline do grafo de coocorrência de entidades**
- [ ] **Step 3: Implementar função `difundir_pagerank(sementes, matriz, top_k)`**
- [ ] **Step 4: Integrar pontuação do HippoRAG como sinal multiplicativo no pool do retrieval**
- [ ] **Step 5: Validar testes de multi-hop semântico**
- [ ] **Step 6: Commit da Task 3.1**
  ```bash
  git commit -am "feat(hippo): implementa travessia associativa via Personalized PageRank em SciPy"
  ```

---

### Fase 4: SURE-RAG — Filtro de Entailment NLI Pré-LLM (`guard.py`)

#### Task 4.1: Classificador Leve de Implicação Lógica
**Files:**
- Modify: `src/epidemai/guard.py`
- Test: `tests/test_guard.py`

- [ ] **Step 1: Escrever teste para descarte de premissas neutras/contraditórias**
  - Dado um chunk de Dengue e uma pergunta de SRAG, verificar que a classificação NLI gera `Neutro` e descarta o chunk.
- [ ] **Step 2: Implementar micro-inferência NLI em ONNX Runtime**
- [ ] **Step 3: Acoplar o filtro na saída do `Retriever.buscar` antes de enviar ao prompt**
- [ ] **Step 4: Validar suíte completa de testes e teste end-to-end**
- [ ] **Step 5: Commit da Task 4.1**
  ```bash
  git commit -am "feat(guard): adiciona filtro de implicacao logica NLI para rejeicao de distratores"
  ```
