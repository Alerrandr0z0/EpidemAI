# Otimização de Pool e Batch do Reranker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Configurar `top_k_pool = 20` e parametrizar `rerank_batch = 20` no pipeline de recuperação, reduzindo latência em ~34% sem perda de acurácia.

**Architecture:** Atualização de defaults em `Settings` (`top_k_pool = 20`, novo `rerank_batch = 20`), propagação do batch configurado para o método `_pontuar` do `Retriever`, com testes unitários de validação e verificação de regressão nos 19 casos ativos.

**Tech Stack:** Python 3.12, PyTorch CPU, Sentence Transformers, pytest.

**Spec:** `docs/superpowers/specs/2026-11-02-otimizacao-pool-batch-reranker-design.md`

## Global Constraints

- Preservar integridade dos 634 testes existentes e dos contratos HTTP / `SearchHit`.
- `rerank_max_length` deve permanecer inalterado em 512.
- Nenhuma perda individual de caso em Success@3 (89,5%), Success@5 (94,7%) ou Contexto Ouro (84,2%).
- `rerank_batch` deve ser obrigatoriamente um inteiro positivo (`> 0`).
- `top_k_pool` aceita inteiros `>= 0` (onde 0 = sem corte).

## Review Focus

- `rerank_batch <= 0` deve levantar `ValueError` na validação de `Settings` (tarefa 1).
- `EPIDEMAI_RERANK_BATCH` via variável de ambiente deve ser respeitado por `Settings` (tarefa 1).
- `_pontuar` deve repassar exatamente `self.cfg.rerank_batch` para `ce.predict(..., batch_size=...)` (tarefa 2).
- `top_k_pool = 20` deve limitar o `trace.pool_rerank` a no máximo 20 candidatos (tarefa 2).
- Nenhum caso ativo dos 19 do gabarito v2 pode sofrer regressão de acurácia (tarefa 3).

---

### Task 1: Configuração e validação de `top_k_pool` e `rerank_batch` em `Settings`

**Files:**
- Modify: `src/epidemai/config.py:170-200, 280-310`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `Settings` dataclass
- Produces: `Settings.top_k_pool: int = 20`, `Settings.rerank_batch: int = 20`

- [ ] **Step 1: Write the failing tests in `tests/test_config.py`**

```python
def test_top_k_pool_default_e_vinte():
    from epidemai.config import Settings
    assert Settings().top_k_pool == 20

def test_rerank_batch_default_e_vinte_e_customizavel(monkeypatch):
    from epidemai.config import Settings
    assert Settings().rerank_batch == 20
    monkeypatch.setenv("EPIDEMAI_RERANK_BATCH", "16")
    assert Settings().rerank_batch == 16

def test_rerank_batch_invalido_rejeitado():
    from epidemai.config import Settings
    import pytest
    with pytest.raises(ValueError, match="rerank_batch deve ser positivo"):
        Settings(rerank_batch=0)
    with pytest.raises(ValueError, match="rerank_batch deve ser positivo"):
        Settings(rerank_batch=-1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `~/rvenv/bin/python -m pytest tests/test_config.py -k "rerank_batch or top_k_pool_default" -q`
Expected: FAIL

- [ ] **Step 3: Implement `top_k_pool = 20` and `rerank_batch` in `src/epidemai/config.py`**

Alterar `top_k_pool` default para 20. Adicionar `rerank_batch: int = _int("EPIDEMAI_RERANK_BATCH", 20)`. No `__post_init__`, adicionar validação `if self.rerank_batch <= 0: raise ValueError("rerank_batch deve ser positivo")`.

- [ ] **Step 4: Run test to verify it passes**

Run: `~/rvenv/bin/python -m pytest tests/test_config.py -k "rerank_batch or top_k_pool_default" -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/config.py tests/test_config.py
git commit -m "feat(config): define top_k_pool=20 e parametriza rerank_batch=20"
```

---

### Task 2: Propagação de `rerank_batch` para `_pontuar()` no `Retriever`

**Files:**
- Modify: `src/epidemai/retrieval.py:427-438`
- Test: `tests/test_retrieval_pool_batch.py`

**Interfaces:**
- Consumes: `Settings.rerank_batch`
- Produces: `Retriever._pontuar(ce, pergunta, docs)` invocando `ce.predict(..., batch_size=self.cfg.rerank_batch)`

- [ ] **Step 1: Write the failing test in `tests/test_retrieval_pool_batch.py`**

```python
from pathlib import Path
from epidemai.config import Settings
from epidemai.retrieval import Retriever

def test_pontuar_repassa_rerank_batch(monkeypatch, tmp_path):
    cfg = Settings(rerank_batch=16, index_db=tmp_path / "mock.db")
    r = Retriever(cfg, carregar_modelo=False)
    monkeypatch.setattr(r, "db", type("MockDB", (), {"execute": lambda *a: [(1, "texto 1"), (2, "texto 2")]})())
    
    captured_batch = None
    class MockCE:
        def predict(self, pares, batch_size=8, show_progress_bar=False):
            nonlocal captured_batch
            captured_batch = batch_size
            return [0.5, 0.8]
            
    r._pontuar(MockCE(), "pergunta", [1, 2])
    assert captured_batch == 16
```

- [ ] **Step 2: Run test to verify it fails**

Run: `~/rvenv/bin/python -m pytest tests/test_retrieval_pool_batch.py -q`
Expected: FAIL (captured_batch == 8 != 16)

- [ ] **Step 3: Update `_pontuar()` in `src/epidemai/retrieval.py`**

Substituir o literal `batch_size=8` por `batch_size=self.cfg.rerank_batch`.

- [ ] **Step 4: Run test to verify it passes**

Run: `~/rvenv/bin/python -m pytest tests/test_retrieval_pool_batch.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/retrieval.py tests/test_retrieval_pool_batch.py
git commit -m "feat(retrieval): utiliza cfg.rerank_batch em _pontuar"
```

---

### Task 3: Verificação de regressão da suíte completa e validação dos 19 casos

**Files:**
- Test: `tests/test_retrieval_pool_batch.py`

**Interfaces:**
- Consumes: Pipeline completo configurado com defaults (`top_k_pool = 20`, `rerank_batch = 20`)
- Produces: Prova de zero regressão nos 19 casos ativos.

- [ ] **Step 1: Add regression test asserting exact accuracy metrics on holdout**

Adicionar teste em `tests/test_retrieval_pool_batch.py` que executa a recuperação dos 19 casos ativos com banco real e valida que `Success@3 >= 17/19` e `Success@5 >= 18/19` e que `trace.pool_rerank` nunca excede 20 candidatos.

- [ ] **Step 2: Run test to verify it passes**

Run: `~/rvenv/bin/python -m pytest tests/test_retrieval_pool_batch.py -q`
Expected: PASS

- [ ] **Step 3: Run full test suite**

Run: `~/rvenv/bin/python -m pytest tests -q`
Expected: PASS (todos os 634+ testes verdes)

- [ ] **Step 4: Commit**

```bash
git add tests/test_retrieval_pool_batch.py
git commit -m "test(retrieval): valida retencao de acuracia e limite de pool com defaults 20"
```
