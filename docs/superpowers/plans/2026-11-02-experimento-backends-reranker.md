# Experimento isolado de backends do reranker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Comparar o cross-encoder atual em PyTorch FP32, ONNX e OpenVINO, incluindo INT8 quando viável, sem alterar produção.

**Architecture:** Um adaptador exclusivo dos experimentos substitui a criação do cross-encoder no worker de avaliação, preservando o restante do pipeline. Processos separados produzem resultados por variante; um comparador independente verifica qualidade, latência e memória com critérios fixados antes da medição.

**Tech Stack:** Python, Sentence Transformers, PyTorch CPU, ONNX Runtime, OpenVINO, pytest; ferramentas de exportação somente em ambiente experimental.

**Spec:** Design aprovado na conversa em 2026-11-02: experimento isolado, modelo e parâmetros iguais, nenhuma alteração em produção e nenhum relaxamento posterior do gate.

## Global Constraints

- Não modificar `src/epidemai`, defaults, índice ativo ou dependências de produção; artefatos e caches experimentais ficam separados.
- Mesmo modelo, índice, gabarito, pool, batch, comprimento, afinidade e threads nas variantes; registrar valores efetivos e diferenças inevitáveis.
- Não perder nenhum caso em Success@3 ou Success@5; apresentar também evidência no contexto final por caso.
- Gate original: reprovar p50 ou p95 se `min(candidato) > max(controle)` nas duas execuções; nenhuma tolerância adicional.
- Acréscimo de RSS aquecido estritamente inferior a 500 MB decimais; reportar também RSS após workload e pico, sem declarar que o snapshot cobre o serviço inteiro.
- Variantes indisponíveis ou falhas são inconclusivas, não aprovadas; sem mudança de critérios depois de observar resultados.
- Não realizar download, exportação ou benchmark até aprovação deste plano.

## Review Focus

- Exportação ausente ou falha: variante deve constar como indisponível, nunca aprovada (tarefa 1).
- Processo interrompido ou relatório incompleto: não deve receber gate positivo (tarefa 3).
- Um caso perde @3 ou @5 apesar de média igual: gate deve reprovar (tarefa 3).
- Controle ou candidato com afinidade, índice ou configuração diferente: comparação inconclusiva (tarefa 3).
- Contexto sem chunk ouro apesar de hit correto: resultado de contexto deve mostrar falha separada (tarefa 2).

## File Structure

- Create: `experiments/reranker_backends.py` — preparação e construção dos motores experimentais.
- Create: `experiments/avaliar_backends_worker.py` — worker isolado que usa o pipeline existente.
- Create: `experiments/avaliar_backends.py` — orquestração AB/BA e gate original independente.
- Create: `tests/test_reranker_backends.py`, `tests/test_avaliar_backends.py` — testes sem baixar modelos.
- Create: `data/sweep/backend_reranker_2026-11-02.json` — relatório de medições reais, somente após testes.

### Task 1: Preparação dos backends experimentais

**Files:** Create `experiments/reranker_backends.py`; test `tests/test_reranker_backends.py`.

**Interfaces:** Produces `preparar(variante: str, modelo: str, destino: Path) -> dict` and `criar(variante: str, modelo: str, artefato: Path, max_length: int) -> object`; the created object implements `predict` with the existing CrossEncoder arguments.

- [ ] Write tests using mocked export/load APIs: PyTorch does not export; supported ONNX/OpenVINO FP32 and INT8 select the requested backend and artifact; failed export returns an unavailable record with reason and cannot be loaded; unknown variant raises `ValueError`.
- [ ] Run `~/rvenv/bin/python -m pytest tests/test_reranker_backends.py -q` and confirm failures because the module does not exist.
- [ ] Implement the two interfaces. Inspect installed Sentence Transformers/Optimum APIs and model support; use explicit isolated artifact paths and preserve tokenizer, model revision and precision metadata. Never silently fall back to another backend or precision.
- [ ] Rerun the test command and confirm all pass.

### Task 2: Medição isolada com contexto e memória

**Files:** Create `experiments/avaliar_backends_worker.py`; test `tests/test_avaliar_backends.py`.

**Interfaces:** Consumes `criar` from task 1. Produces `executar(db: Path, gabarito: Path, assinaturas: Path, variante: str, artefato: Path, cache: Path) -> dict` and a CLI taking those paths and variant.

- [ ] Write tests with a fake pipeline: verify selected backend is injected only within the worker; warmup uses a distinct query; returned records include per-case hit IDs and packed context IDs, p50/p95, RSS warmed/post-workload/peak, index identity and full effective configuration. A correct hit missing from packed context must be reported as a context miss.
- [ ] Run `~/rvenv/bin/python -m pytest tests/test_avaliar_backends.py -q` and confirm failures because the worker does not exist.
- [ ] Implement `executar`, reusing `experiments/avaliar_worker.py` helpers and the actual `RagPipeline.recuperar` plus `_empacotar`. Inject an adapter for `_ce` only in the experimental process; do not alter source files. Record model revision/hash, package versions, commit and dirty state, CPU affinity and relevant Torch/ORT/BLAS settings. Record unavailable metadata explicitly rather than guessing.
- [ ] Rerun the test command and confirm all pass.

### Task 3: Orquestração, gate e testes de regressão

**Files:** Create `experiments/avaliar_backends.py`; extend `tests/test_avaliar_backends.py`.

**Interfaces:** Consumes task 2 worker output. Produces `comparar(controles: list[dict], candidatos: list[dict]) -> dict` and CLI to execute two controls and two candidates in AB/BA order in fresh processes.

- [ ] Add tests for: per-case losses hidden by equal totals; missing or incomplete runs; mismatched index, settings or affinity; p50 and p95 candidates strictly above both controls; equality at boundary; 500,000,000-byte RSS delta; and unchanged context metrics recorded separately. Assert unavailable/incomparable results cannot pass.
- [ ] Run `~/rvenv/bin/python -m pytest tests/test_avaliar_backends.py -q` and confirm the new tests fail.
- [ ] Implement `comparar` and CLI. Use two independent runs per variant in AB/BA order, paired by case; predeclare the 500 MB comparison as median warmed candidate RSS minus median warmed control RSS, converting KiB to bytes. Apply the original strict latency rule independently to p50 and p95. Record context losses separately without redefining the approved hit-based gate. Write reports atomically to the specified experimental path.
- [ ] Rerun tests and run `~/rvenv/bin/python -m pytest tests -q`; confirm all pass.

### Task 4: Viabilidade e benchmark real

**Files:** Create `data/sweep/backend_reranker_2026-11-02.json`; no production files modified.

**Interfaces:** Use task 1 preparation and task 3 CLI; compare `pytorch-fp32` to `onnx-fp32`, `onnx-int8`, `openvino-fp32`, `openvino-int8` where actually available.

- [ ] Record current model, corpus identity, dependency versions, affinity and exact invocations before running. Fix affinity to the available P-core logical CPUs `0,2,4,6` only after checking the allowed CPU set; if unavailable, record and use the same allowed set for every worker.
- [ ] Prepare each artifact in an isolated experimental directory. Record conversion failures and missing optional dependencies; do not modify the production environment without user approval.
- [ ] Run each viable variant against PyTorch FP32 with AB/BA workers; persist raw outputs, effective settings, per-case outcomes, warmed/post-workload/peak RSS and p50/p95. Keep the same cache policy across runs.
- [ ] Independently recompute original gates from raw data, record inconclusive variants and explain sample-size limitations. Do not change thresholds or claim production improvement without evidence.
- [ ] Run `~/rvenv/bin/python -m pytest tests -q` and `git status --short`; report results, generated paths, limitations and any unmodified production files. Do not publish or switch defaults.
