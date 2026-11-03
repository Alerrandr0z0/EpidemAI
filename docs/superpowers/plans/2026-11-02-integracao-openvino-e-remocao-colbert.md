# Integração do OpenVINO INT8 e Remoção do ColBERT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Integrar o motor de inferência OpenVINO INT8 (NNCF PT-BR) diretamente em `src/epidemai/` e remover completamente o ColBERT da codebase.

**Architecture:** Implementação de `OpenVinoReranker` com runtime C++ nativo e carregamento preguiçoso; atualização de `Settings` e `Retriever` para suportar `rerank_engine = "openvino"`; remoção limpa de `colbert.py` e seus testes; script de exportação determinístico em `openvino_export.py`.

**Tech Stack:** Python 3.12, OpenVINO 2026.4 runtime C++, Transformers (AutoTokenizer), PyTorch CPU, pytest.

**Spec:** `docs/superpowers/specs/2026-11-02-integracao-openvino-e-remocao-colbert-design.md`

## Global Constraints

- Código de produção não deve importar nem depender de `optimum` ou `fastembed`.
- Zero regressão de acurácia nos 19 casos ativos: Success@3 (89,5%), Success@5 (94,7%), Contexto Ouro (84,2%).
- `.gitignore` deve ignorar `data/models/` para evitar commit de binários pesados de pesos.
- Contratos HTTP e schemas de retorno (`SearchHit`) devem permanecer 100% inalterados.

## Review Focus

- `rerank_engine = "colbert"` deve ser rejeitado na validação de `Settings` após a remoção (tarefa 1).
- `OpenVinoReranker` deve lançar `FileNotFoundError` explicativo se o arquivo `.xml` do modelo não existir ao carregar (tarefa 2).
- `OpenVinoReranker.predict` deve retornar array float32 1D com scores para cada par e respeitar a ordem de entrada (tarefa 2).
- `Retriever` com `rerank_engine = "openvino"` deve despachar a pontuação para `OpenVinoReranker` (tarefa 3).
- O script `openvino_export` deve excluir estritamente todos os chunks ouro do gabarito para não vazar dados de teste (tarefa 4).

---

### Task 1: Remoção Completa do ColBERT

**Files:**
- Delete: `src/epidemai/colbert.py`
- Delete: `tests/test_colbert.py`
- Modify: `src/epidemai/config.py:100-110, 280-300`
- Modify: `src/epidemai/retrieval.py:435-515`
- Modify: `experiments/avaliar_worker.py:30-50, 70-115, 135-155`

**Interfaces:**
- Consumes: `Settings`, `Retriever`
- Produces: `Settings.rerank_engine in {"cross-encoder", "openvino"}`

- [ ] **Step 1: Write test verifying rejection of colbert in `tests/test_config.py`**

```python
def test_colbert_rejeitado_como_motor():
    from epidemai.config import Settings
    import pytest
    with pytest.raises(ValueError, match="rerank_engine inválido"):
        Settings(rerank_engine="colbert")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `~/rvenv/bin/python -m pytest tests/test_config.py -k "colbert_rejeitado" -q`
Expected: FAIL (pois "colbert" ainda é aceito em `config.py`)

- [ ] **Step 3: Remove ColBERT from `config.py`, `retrieval.py`, `avaliar_worker.py` and delete files**

Excluir `src/epidemai/colbert.py` e `tests/test_colbert.py`. Em `src/epidemai/config.py`, remover `colbert_model`, `colbert_batch` e restringir `rerank_engine` para `{"cross-encoder", "openvino"}`. Em `src/epidemai/retrieval.py`, remover `_colbert()`, `_colbert_model` e `_pontuar_colbert()`. Em `experiments/avaliar_worker.py`, remover a variante `colbert`.

- [ ] **Step 4: Run test to verify it passes**

Run: `~/rvenv/bin/python -m pytest tests/test_config.py -k "colbert_rejeitado" -q`
Expected: PASS

- [ ] **Step 5: Run existing tests to verify removal broke nothing else**

Run: `~/rvenv/bin/python -m pytest tests -q`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git rm src/epidemai/colbert.py tests/test_colbert.py
git add src/epidemai/config.py src/epidemai/retrieval.py experiments/avaliar_worker.py tests/test_config.py
git commit -m "refactor: remove suporte experimental a ColBERT"
```

---

### Task 2: Implementação do `OpenVinoReranker`

**Files:**
- Create: `src/epidemai/openvino_reranker.py`
- Create: `tests/test_openvino.py`

**Interfaces:**
- Produces: `OpenVinoReranker(modelo_dir, tokenizer_id, threads, max_length, batch_size)` com métodos `status()`, `carregar()`, `predict(pares, batch_size)`.

- [ ] **Step 1: Write the failing tests in `tests/test_openvino.py`**

Testar status antes de carregar (`loaded: False`), erro ao carregar caminho inexistente (`FileNotFoundError`), inferência com mock do modelo compilado OpenVINO (verificando formato da saída 1D float32 e loteamento de pares).

- [ ] **Step 2: Run test to verify it fails**

Run: `~/rvenv/bin/python -m pytest tests/test_openvino.py -q`
Expected: FAIL (módulo inexistente)

- [ ] **Step 3: Implement `OpenVinoReranker` in `src/epidemai/openvino_reranker.py`**

Implementar classe utilizando `openvino.Core()` e `transformers.AutoTokenizer`. O método `carregar()` compila o modelo com `INFERENCE_NUM_THREADS = self.threads`. O método `predict()` tokeniza pares `(pergunta, trecho)`, executa `compiled_model` em lotes e retorna `np.ndarray` 1D float32.

- [ ] **Step 4: Run test to verify it passes**

Run: `~/rvenv/bin/python -m pytest tests/test_openvino.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/openvino_reranker.py tests/test_openvino.py
git commit -m "feat(reranker): implementa OpenVinoReranker nativo para CPU"
```

---

### Task 3: Integração no `Retriever`, `Settings` e `.gitignore`

**Files:**
- Modify: `src/epidemai/config.py`
- Modify: `src/epidemai/retrieval.py`
- Modify: `.gitignore`
- Test: `tests/test_openvino.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `OpenVinoReranker`, `Settings.openvino_model_dir`
- Produces: `Retriever._openvino()` e despacho em `Retriever.rerank` quando `rerank_engine == "openvino"`

- [ ] **Step 1: Write test verifying Retriever dispatch to openvino**

Adicionar teste em `tests/test_openvino.py` mockando `_openvino()` no `Retriever` e verificando que a chamada a `r.rerank()` despacha corretamente e atualiza `reranker_status()`.

- [ ] **Step 2: Run test to verify it fails**

Run: `~/rvenv/bin/python -m pytest tests/test_openvino.py -k "despacha" -q`
Expected: FAIL

- [ ] **Step 3: Update `Settings`, `Retriever` and `.gitignore`**

Em `src/epidemai/config.py`, adicionar `openvino_model_dir: Path` e default `rerank_engine = "openvino"` (com fallback para `cross-encoder` se o arquivo `.xml` não existir). Em `src/epidemai/retrieval.py`, adicionar `_openvino()`, `_pontuar_openvino()` e integrar no `rerank()`, `reranker_status()` e `warmup_reranker()`. Adicionar `data/models/` ao `.gitignore`.

- [ ] **Step 4: Run test to verify it passes**

Run: `~/rvenv/bin/python -m pytest tests/test_openvino.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/config.py src/epidemai/retrieval.py .gitignore tests/test_openvino.py tests/test_config.py
git commit -m "feat(retrieval): integra OpenVINO INT8 no pipeline de rerank"
```

---

### Task 4: Utilitário de Exportação PT-BR e Validação dos 19 Casos

**Files:**
- Create: `src/epidemai/openvino_export.py`
- Artifact: `data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8/`
- Test: `tests/test_openvino.py`

**Interfaces:**
- Produces: `exportar_openvino_int8(db_path, gabarito_path, output_dir, num_samples)` e CLI `python -m epidemai.openvino_export`.

- [ ] **Step 1: Implement `src/epidemai/openvino_export.py`**

Script determinístico que extrai 128 pares de `(pergunta, trecho)` de `data/epidemai.db` excluindo os chunks ouro de `data/perguntas_dominio_v2.json`, instancia `OVQuantizer` e exporta o modelo quantizado INT8 para o diretório de destino.

- [ ] **Step 2: Run export to generate the model artifact**

Run: `PYTHONPATH=/tmp/opencode/reranker-stack:$PWD/src ~/rvenv/bin/python -m epidemai.openvino_export --output data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8`
Expected: Geração de `openvino_model_int8.xml` e `.bin` no diretório ignorado.

- [ ] **Step 3: Run end-to-end regression validation with OpenVINO active**

Adicionar teste em `tests/test_openvino.py` que executa a recuperação com o motor OpenVINO INT8 ativo nos 19 casos e valida `Success@3 >= 17`, `Success@5 >= 18` e latência p50 < 800 ms.

- [ ] **Step 4: Run full project test suite**

Run: `~/rvenv/bin/python -m pytest tests -q`
Expected: PASS (todos os testes verdes)

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/openvino_export.py tests/test_openvino.py
git commit -m "feat(export): adiciona utilitário de calibração PT-BR e validação ponta a ponta do OpenVINO"
```
