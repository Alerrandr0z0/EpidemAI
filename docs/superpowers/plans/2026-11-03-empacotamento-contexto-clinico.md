# Empacotamento de Contexto Clínico Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Garantir 100% de presença de evidências ouro no contexto enviado ao LLM nos 19 casos ativos (19/19), eliminando descartes acidentais por orçamento sem violar o CitationGuard.

**Architecture:** Ajuste de `ORCAMENTO_CARACTERES` para 4800 (~1300 tokens) e inclusão de uma segunda passagem de preenchimento residual no `build_context`: se após a tentativa gulosa de chunks inteiros restar espaço útil ($\ge 250$ caracteres), preencher a sobra com o trecho inicial do melhor chunk do top-5 que foi pulado, encerrando na pontuação da última frase completa.

**Tech Stack:** Python 3.12, regex, pytest, Sentence Transformers / OpenVINO.

**Spec:** `docs/archive/2026-11/INVESTIGACAO_CONTEXTUAL_RETRIEVAL_2026-11-03.md` (seções 5, 7.3 e 10).

## Global Constraints

- Manter compatibilidade com os contratos HTTP da API e `ContextBlock`.
- Não violar o `CitationGuard` (números do contexto devem permanecer íntegros).
- Não ultrapassar o limite máximo de 8.000 caracteres de mensagem da API.
- Preservar integridade dos testes de regressão existentes em `tests/test_context.py`.

## Review Focus

- Chunks com tamanho menor que a sobra: continuam entrando 100% inteiros na 1ª passagem.
- Fração residual: nunca deve cortar sentenças no meio (deve fechar em `.` ou `\n`).
- Preservação de números: a fração não pode cortar um número pela metade (ex.: `24` virando `2`).
- Caso sem sobra suficiente (< 250 chars): encerra normalmente sem adicionar fragmentos insignificantes.

---

### Task 1: Ajuste de orçamento e preenchimento de fração residual no `build_context`

**Files:**
- Modify: `src/epidemai/context.py:75-156`
- Modify: `tests/test_context.py:110-153`

**Interfaces:**
- Consumes: `hits: list[SearchHit]`, `limite_caracteres: int`, `min_sobra_residual: int = 250`.
- Produces: `contexto: str, blocos: list[ContextBlock]`.

- [ ] **Step 1: Escrever teste de falha para resgate de fração residual e novo orçamento**

Criar testes em `tests/test_context.py`:
1. `test_default_orcamento_4800`: verifica que o default de `limite_caracteres` é 4800.
2. `test_fracao_residual_preenche_sobra_util`: simula um primeiro chunk de 4000 chars e um segundo de 2000 chars com frases bem delimitadas; verifica que a sobra é preenchida com a frase inicial do segundo chunk respeitando a pontuação final.
3. `test_sobra_insuficiente_nao_cria_fragmento`: verifica que se a sobra for < 250 chars, nenhum fragmento é incluído.

- [ ] **Step 2: Executar os testes para confirmar a falha**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_context.py -k "orcamento or fracao_residual or sobra" -v`
Expected: FAIL (default ainda é 4600 e fração residual não existe).

- [ ] **Step 3: Implementar a lógica em `src/epidemai/context.py`**

1. Definir `ORCAMENTO_CARACTERES = 4800`.
2. Em `build_context`, rastrear `pulados: list[SearchHit]`.
3. Na 1ª passagem, chunks que cabem inteiros entram em `blocos` e `usados` é acumulado.
4. Na 2ª passagem, se `pulados` não for vazio e `sobra = limite_caracteres - usados >= 250`:
   - Selecionar o melhor hit pulado.
   - Calcular espaço disponível para o corpo (`sobra - len(prefixo)`).
   - Se `espaco >= 200`, extrair o trecho do corpo cortando na última frase completa (`[\.\n]`).
   - Adicionar o bloco parcial e encerrar.

- [ ] **Step 4: Executar os testes unitários de contexto**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_context.py -q`
Expected: PASS.

---

### Task 2: Validação E2E nos 19 Casos e Verificação do CitationGuard

**Files:**
- Modify: `tests/test_retrieval_pool_batch.py`
- Modify: `docs/archive/2026-11/INVESTIGACAO_CONTEXTUAL_RETRIEVAL_2026-11-03.md`

**Interfaces:**
- Consumes: `RagPipeline`, `CitationGuard`, gabarito dos 19 casos ativos.
- Produces: Validação de 19/19 (100%) em `ctx_acc` e ausência de falsos alarmes no `CitationGuard`.

- [ ] **Step 1: Atualizar o teste de regressão em `tests/test_retrieval_pool_batch.py`**

No teste `test_regressao_acuracia_19_casos_com_pool_20`:
1. Atualizar a asserção de `ctx_acc >= 16` para `ctx_acc == 19` (100% de presença do ouro no contexto).
2. Adicionar asserção de que os dois casos problemáticos anteriores ("Quando o paciente com SRAG deve ser coletado para teste?" e "Qual a definição de caso de dengue no Brasil?") agora contêm o ouro no contexto empacotado.

- [ ] **Step 2: Executar validação com banco real**

Run: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_retrieval_pool_batch.py -q`
Expected: PASS (19/19 casos com ouro no contexto).

- [ ] **Step 3: Executar a suíte completa de testes**

Run: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src ~/rvenv/bin/python -m pytest tests -q`
Expected: 645+ passed, 0 failures.
