# Recuperação e fallback — primeira entrega Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preservar candidatos lexicais relevantes e garantir fallback OpenVINO quando o runtime não estiver instalado, sem regressão individual de recuperação.

**Architecture:** O pool de rerank mantém os primeiros 20 candidatos filtrados da fusão e acrescenta candidatos BM25 top-20 que também sobreviveram aos filtros, na ordem da fusão e sem duplicatas; com corte zero, mantém-se o pool completo. O fallback trata ausência da dependência OpenVINO sem mascarar exceções de outras dependências; avaliação pareada verifica individualmente os 19 casos contra pool sem corte.

**Tech Stack:** Python 3.12, SQLite, NumPy, pytest, OpenVINO, PyTorch.

**Spec:** `docs/archive/2026-11/INVESTIGACAO_ENTITY_RAG_2026-11-03.md`, seções 4, 9, e decisão do usuário de 2026-11-03 pela união do pool RRF com candidatos BM25.

## Global Constraints

- CPU local Intel i5-12450H; preservar contratos HTTP e fontes.
- Não alterar o empacotador, índice, dados ou modelo nesta entrega.
- Sem perda individual de Success@3 ou Success@5 frente ao controle sem corte nos 19 casos ativos.
- Tratar o custo adicional do reranking como trade-off a medir; não alegar que tem a mesma latência.
- Não criar commits sem autorização explícita.

## Review Focus

- BM25 vazio ou indisponível: usar a fusão filtrada sem falhar.
- Candidato lexical removido por deduplicação, backmatter ou tópico: não reintroduzir após filtros.
- Sem corte (`top_k_pool=0`): conservar exatamente a ordem e o conjunto filtrados.
- Runtime OpenVINO ausente em warmup e em request: selecionar PyTorch e reportar o motor efetivo.
- Falta de outra dependência ou erro de programação: não rotular indevidamente como falta de OpenVINO.

---

### Task 1: Pool híbrido preservando filtros

**Files:**
- Modify: `src/epidemai/retrieval.py`
- Modify: `tests/test_retrieval_pool_batch.py`

**Interfaces:**
- Consumes: lista `ordem` já filtrada, lista `bm25`, `cfg.top_k_pool`.
- Produces: `trace.pool_rerank`, preservando a ordem de `ordem`, contendo o prefixo limitado e os candidatos BM25 presentes no restante filtrado.

- [ ] Escrever testes unitários com fusão e BM25 simulados: BM25 fora das 20 primeiras posições é incluído; a ordem filtrada é preservada; entradas ausentes da lista filtrada não são reinseridas; duplicatas não surgem; BM25 vazio e `top_k_pool=0` mantêm comportamento especificado.
- [ ] Executar os testes e confirmar falha antes da alteração.
- [ ] Alterar `Retriever.buscar` após os filtros: para `top_k_pool > 0`, incluir a união do prefixo e da interseção de BM25 com a lista filtrada, na ordem filtrada; para zero, manter a lista inteira.
- [ ] Executar testes unitários e atualizar a asserção obsoleta de `len(pool_rerank) <= 20`: o limite é `top_k_pool + top_k_denso`, antes de deduplicação da união.

### Task 2: Fallback seguro quando OpenVINO não está instalado

**Files:**
- Modify: `src/epidemai/retrieval.py`
- Modify: `tests/test_openvino.py`

**Interfaces:**
- Consumes: `warmup_reranker()`, `rerank()` e `reranker_status()` existentes.
- Produces: `cfg.rerank_engine == 'cross-encoder'` após ausência real do módulo OpenVINO, tanto em warmup como no primeiro request.

- [ ] Criar testes que simulem `ModuleNotFoundError(name='openvino')` em cada caminho, assegurem a chamada do substituto PyTorch e confirmem status efetivo. Testar também que `ModuleNotFoundError(name='outra_dependencia')` é propagado.
- [ ] Executar os testes e confirmar falha antes da alteração.
- [ ] Adaptar os dois pontos de fallback existentes para tratar somente erro cujo `name` é `openvino` ou seu submódulo; preservar tratamento existente de erros de runtime e arquivos.
- [ ] Executar `pytest tests/test_openvino.py -q` e verificar aprovação; testes que precisam do modelo devem reportar skip se o artefato não estiver disponível.

### Task 3: Gate pareado e caracterização operacional

**Files:**
- Modify: `tests/test_retrieval_pool_batch.py`
- Modify: `docs/archive/2026-11/INVESTIGACAO_ENTITY_RAG_2026-11-03.md`

**Interfaces:**
- Consumes: `RagPipeline`, `RetrievalTrace`, configuração com pool zero e configuração padrão, mesmo motor efetivo e mesmo gabarito.
- Produces: comparação por pergunta das listas top-3 e top-5 e relatório do tamanho de pool e latências por variante.

- [ ] Adicionar teste de integração real que execute 19 casos ativos nas duas configurações e, para cada pergunta e cada k em `(3, 5)`, exija que um acerto do controle também seja um acerto da variante. Checar que o caso dengue recupera o chunk 1398 no top-5 e que o motor efetivo permaneceu OpenVINO quando configurado explicitamente.
- [ ] Executar teste em `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_retrieval_pool_batch.py -q` com timeout adequado. Se houver perdas individuais, parar e investigar; não afrouxar o gate nem alegar sucesso.
- [ ] Medir ambas as variantes com warmup, ordem AB/BA, as mesmas perguntas, número de candidatos, p50/p95 de busca e rerank, versões e afinidade; documentar limitações, inclusive pequena amostra. Não incluir custo de medição externa no tempo de cada fase.
- [ ] Executar suíte completa `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src ~/rvenv/bin/python -m pytest tests -q` com timeout suficiente e relatar testes, skips e falhas de forma fiel.
