# Correção Incremental do RAG Avançado — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Corrigir os contratos de indexação, avaliação e runtime das Tasks 1–3, preservando o cross-encoder padrão e mantendo Hippo/ColBERT experimentais até cumprirem gates mensuráveis.

**Architecture:** Primeiro congelar um baseline reproduzível e adicionar trace sem mudar o ranking. Depois introduzir índice canônico versionado e publicação por candidato, alinhar lifecycle do reranker, transformar Hippo em terceira origem de candidatos RRF e finalizar o workflow que benchmarka antes de publicar. A refatoração ampla para interfaces plugáveis fica fora desta onda.

**Tech Stack:** Python 3.12, SQLite, NumPy, SciPy CSR, Sentence Transformers, FastEmbed/ONNX Runtime, pytest, subprocessos Linux para isolamento de RSS.

**Spec:** `docs/superpowers/specs/2026-11-02-correcao-incremental-rag-avancado-design.md`

## Global Constraints

- Hardware alvo: Intel Core i5-12450H, CPU only.
- Índice novo é somente canônico; ausência ou versão desconhecida de `index_meta` é erro.
- Nenhuma perda de caso em Success@3 ou Success@5 nos 19 casos ativos.
- Nenhuma piora consistente de p50/p95 no motor padrão após comparação AB/BA.
- Configuração final: no máximo +500 MB de RSS versus processo padrão aquecido.
- `SearchHit` e contrato HTTP existente permanecem compatíveis.
- Testes não baixam modelos nem dependem de índice/LLM externos.
- O índice só é publicado após build, validação e benchmark do candidato.
- `cross-encoder` permanece default; Hippo permanece desligado; ColBERT permanece experimental.
- Runner: `~/rvenv/bin/python -m pytest`; comandos de produto usam `PYTHONPATH=src` quando não passam pelo Makefile.

## Review Focus

1. **Dois indexadores concorrentes:** somente um adquire o lock; o segundo falha sem tocar no candidato ou índice vigente — teste na Task 3.
2. **Metadata ausente, duplicada, malformada ou de versão futura:** runtime e publicação recusam com erro de índice explícito — testes na Task 2.
3. **Hippo sem sementes, com scores zero ou empate:** não adiciona lixo e desempata por `chunk_id` — testes na Task 5.
4. **ColBERT primário com segundo estágio CE:** warmup carrega ambos legitimamente, mas status não carrega nada e engine inválido não vira “índice indisponível” — testes na Task 4.
5. **Worker de benchmark interrompido ou gabarito deslocado:** artefato parcial não é aceito e IDs cujo conteúdo mudou abortam a métrica — testes na Task 6.

---

## Estrutura de arquivos

- `src/epidemai/index_contract.py` — identidade, hash, leitura e validação do índice canônico; nenhuma lógica de extração.
- `src/epidemai/indexar.py` — construção do candidato, gate de conteúdo e publicação do SQLite validado.
- `src/epidemai/retrieval.py` — runtime do índice, lifecycle do reranker, trace e fusão Hippo.
- `src/epidemai/hippo.py` — grafo/PPR e ranking determinístico de chunks.
- `src/epidemai/context.py` — identidade interna do chunk empacotado.
- `src/epidemai/pipeline.py` — delegação de lifecycle e propagação opcional do trace.
- `experiments/avaliar.py` — relatório humano e API de avaliação; deixa de construir `Retriever` manualmente.
- `experiments/avaliar_worker.py` — uma variante por processo; métricas, latência e RSS estruturados.
- `experiments/publicar_indice.py` — workflow de desenvolvimento build → validate → benchmark → publish.
- `tests/test_index_contract.py` — contrato SQLite e metadata.
- `tests/test_indexar_publicacao.py` — candidato, lock e publicação.
- `tests/test_avaliar.py` — métricas/manifesto e falhas do worker/orquestrador.
- Testes existentes recebem casos de trace, lifecycle e Hippo sem criar novos módulos de produto.

---

### Task 1: Trace do caminho real e baseline de controle

**Files:**
- Modify: `src/epidemai/retrieval.py:44-72,525-639`
- Modify: `src/epidemai/context.py:24-33,82-154`
- Modify: `src/epidemai/pipeline.py:203-224`
- Modify: `experiments/avaliar.py:117-275`
- Create: `tests/test_avaliar.py`
- Modify: `tests/test_context.py`
- Modify: `tests/test_pipeline.py`
- Create: `data/sweep/baseline_trace_2026-11-02.json`

**Interfaces:**
- Consumes: `Retriever.buscar(pergunta, top_k, topico)` e `RagPipeline.recuperar(pergunta, historico)` existentes.
- Produces:
  - `RetrievalTrace` dataclass em `retrieval.py` com listas `bm25`, `denso`, `hippo`, `fundido`, `filtrado`, `pool_rerank`, `rerank`, `contexto` e `tempos_ms: dict[str, float]`.
  - `Retriever.buscar(..., trace: RetrievalTrace | None = None) -> list[SearchHit]`.
  - `RagPipeline.recuperar(..., trace: RetrievalTrace | None = None) -> list[SearchHit]`.
  - `ContextBlock.chunk_id: int` interno.
  - `avaliar.run(..., saida_json: Path | None = None) -> dict` com métricas numéricas, mantendo impressão humana.

- [ ] **Step 1: Escrever testes RED do trace sem alterar ranking**

Em `tests/test_retrieval.py`, adicionar `test_trace_observa_estagios_sem_mudar_resultado`: executar a mesma consulta com e sem `RetrievalTrace`, afirmar IDs idênticos e `trace.pool_rerank`/`trace.rerank` preenchidos. Em `tests/test_pipeline.py`, afirmar que `RagPipeline.recuperar(..., trace=trace)` repassa o mesmo objeto ao retriever. Em `tests/test_context.py`, afirmar que `ContextBlock.chunk_id` preserva os IDs efetivamente empacotados.

- [ ] **Step 2: Rodar os testes e confirmar RED**

Run: `~/rvenv/bin/python -m pytest tests/test_retrieval.py tests/test_pipeline.py tests/test_context.py -q`  
Expected: FAIL por ausência de `RetrievalTrace`, parâmetro `trace` e `ContextBlock.chunk_id`.

- [ ] **Step 3: Implementar trace opcional no runtime**

Adicionar `RetrievalTrace` e preencher cada estágio em `Retriever.buscar` sem alterar scores, cortes ou ordem. Medir tempos com `time.perf_counter`. Propagar o trace pelo pipeline. Em `_empacotar`, registrar `trace.contexto = [b.chunk_id for b in blocos]` quando fornecido.

- [ ] **Step 4: Rodar testes de runtime GREEN**

Run: `~/rvenv/bin/python -m pytest tests/test_retrieval.py tests/test_pipeline.py tests/test_context.py -q`  
Expected: PASS.

- [ ] **Step 5: Escrever testes RED das métricas estruturadas**

Em `tests/test_avaliar.py`, carregar `experiments/avaliar.py` por `importlib.util` e testar funções puras:

- `calcular_metricas(casos, ranks) -> dict` devolve Success@1/3/5 e Recall@1/3/5 macro numéricos;
- múltiplos chunks relevantes distinguem Success de Recall;
- `validar_gabarito_por_conteudo(db, casos)` falha quando um ID existe, mas sua assinatura de corpo esperada diverge;
- `run(..., saida_json=...)` grava por rename de arquivo temporário, nunca deixando JSON parcial.

- [ ] **Step 6: Rodar testes das métricas e confirmar RED**

Run: `~/rvenv/bin/python -m pytest tests/test_avaliar.py -q`  
Expected: FAIL pelas funções ainda inexistentes.

- [ ] **Step 7: Refatorar `experiments/avaliar.py` para usar `RagPipeline`**

Remover a construção por `Retriever.__new__`. Criar `Settings(index_db=db, cache_dir=cache_dir)` via `dataclasses.replace(Settings(), ...)`, instanciar `RagPipeline(cfg, carregar_modelo=True)` e avaliar por `pipeline.recuperar(..., trace=trace)` com `top_k_final` de produção. O diagnóstico profundo lê o trace; não chama `buscar(top_k=200)`.

O JSON inclui: 24 casos totais, 19 ativos, métricas, mudanças por pergunta, latências p50/p95, configuração resolvida, afinidade de CPU, commit e identidade provisória do índice de controle marcada `pre_contract_control`.

- [ ] **Step 8: Rodar testes da Task 1**

Run: `~/rvenv/bin/python -m pytest tests/test_avaliar.py tests/test_retrieval.py tests/test_pipeline.py tests/test_context.py -q`  
Expected: PASS.

- [ ] **Step 9: Capturar baseline antes de o runtime rejeitar o índice legado**

Run: `taskset -c 0,2,4,6 make avaliar`  
Expected: exit 0 e criação de `data/sweep/baseline_trace_2026-11-02.json` com Success@3=84,2%, Success@5=89,5%, p50/p95 e assinaturas dos gabaritos. Se os valores divergirem, registrar a causa e interromper antes da Task 2.

- [ ] **Step 10: Rodar suíte integral e commit**

Run: `~/rvenv/bin/python -m pytest tests -q`  
Expected: todos os testes passam.

```bash
git add src/epidemai/retrieval.py src/epidemai/context.py src/epidemai/pipeline.py experiments/avaliar.py tests/test_avaliar.py tests/test_retrieval.py tests/test_pipeline.py tests/test_context.py data/sweep/baseline_trace_2026-11-02.json
git commit -m "eval(rag): trace estruturado do caminho real e baseline reproduzível"
```

---

### Task 2: Contrato canônico e gate estruturado do índice

**Files:**
- Create: `src/epidemai/index_contract.py`
- Create: `tests/test_index_contract.py`
- Modify: `src/epidemai/indexar.py:287-339,374-435`
- Modify: `src/epidemai/retrieval.py:108-129`
- Modify: `tests/conftest.py:43-102`
- Modify: `tests/test_indexar_contexto.py`

**Interfaces:**
- Consumes: tabela `chunks` e `montar_contexto(nomemd, trilha, fichas=None)`.
- Produces:
  - `SCHEMA_VERSION = 1`, `CONTEXT_FORMAT_VERSION = 1`.
  - `IndexIdentity(schema_version, context_format_version, created_at_utc, corpus_hash, chunk_count, embedding_model, embedding_revision, embed_max_length)`.
  - `calcular_corpus_hash(rows: Iterable[tuple[int, str]]) -> str`.
  - `gravar_identidade(db: sqlite3.Connection, identity: IndexIdentity) -> None`.
  - `ler_identidade(db: sqlite3.Connection) -> IndexIdentity`.
  - `validar_indice(db: sqlite3.Connection, *, validar_contexto: bool = True) -> IndexIdentity`.

- [ ] **Step 1: Escrever testes RED do singleton e hash**

Em `tests/test_index_contract.py`, testar:

- hash SHA-256 completo com framing distingue `[(1,"ab"),(2,"c")]` de `[(1,"a"),(2,"bc")]`;
- exatamente uma linha `id=1` é aceita;
- ausência, duas linhas, hash malformado e `schema_version=2` são rejeitados com `IndexIncompativel`;
- `PRAGMA quick_check` diferente de `ok` é rejeitado via conexão fake/injetada.

- [ ] **Step 2: Rodar e confirmar RED**

Run: `~/rvenv/bin/python -m pytest tests/test_index_contract.py -q`  
Expected: FAIL com `ModuleNotFoundError: epidemai.index_contract`.

- [ ] **Step 3: Implementar `index_contract.py`**

Usar serialização big-endian de 64 bits para `id` e comprimento UTF-8 antes dos bytes de cada texto. `ler_identidade` valida tipos, singleton, versões exatas e hash hexadecimal de 64 caracteres. `validar_indice` executa `quick_check`, confere contagem e recalcula hash.

- [ ] **Step 4: Escrever testes RED do gate canônico**

Adicionar em `tests/test_indexar_contexto.py`:

- banco mínimo com metadata e contexto reconstruível passa;
- cabeçalho legado com ` > ` reprova;
- `capitulo` divergente do campo `Agravo` reprova;
- cobertura de capítulo abaixo de 99% reprova;
- chunk de trilha simples usa `[titulo]` e pode não ter capítulo.

- [ ] **Step 5: Rodar e confirmar RED do gate**

Run: `~/rvenv/bin/python -m pytest tests/test_indexar_contexto.py tests/test_index_contract.py -q`  
Expected: testes novos FAIL no gate legado.

- [ ] **Step 6: Substituir o gate por validação estruturada**

Em `indexar.py`, reconstruir contexto esperado com `[capitulo, titulo]` quando `capitulo` existe e `[titulo]` quando vazio; exigir igualdade exata. Criar `index_meta` no schema e gravar identidade somente após paginação e todos os commits de conteúdo. O gate chama `validar_indice` e mantém os checks de higiene existentes que não dependem da string legado.

- [ ] **Step 7: Fazer o runtime exigir índice canônico**

No `Retriever.__init__`, abrir read-only, chamar `ler_identidade`/`validar_indice(..., validar_contexto=False)` antes de carregar corpus e armazenar `self.index_identity`. Atualizar a fixture de `tests/conftest.py` para criar metadata válida.

- [ ] **Step 8: Rodar testes da Task 2 e suíte integral**

Run: `~/rvenv/bin/python -m pytest tests/test_index_contract.py tests/test_indexar_contexto.py tests/test_retrieval.py -q`  
Expected: PASS.  
Run: `~/rvenv/bin/python -m pytest tests -q`  
Expected: todos passam.

- [ ] **Step 9: Commit**

```bash
git add src/epidemai/index_contract.py src/epidemai/indexar.py src/epidemai/retrieval.py tests/test_index_contract.py tests/test_indexar_contexto.py tests/conftest.py
git commit -m "feat(index): contrato canônico versionado e gate por metadados"
```

---

### Task 3: Candidato isolado, cache identificado e publicação única

**Files:**
- Modify: `src/epidemai/index_contract.py`
- Modify: `src/epidemai/indexar.py:342-449`
- Modify: `src/epidemai/retrieval.py:198-256`
- Create: `tests/test_indexar_publicacao.py`
- Modify: `Makefile:139-156`

**Interfaces:**
- Consumes: `validar_indice()` e `IndexIdentity` da Task 2.
- Produces:
  - `construir_candidato(docs: Path, candidato: Path, *, precomputar_embeddings: bool = False) -> IndexIdentity`.
  - `publicar_candidato(candidato: Path, destino: Path) -> IndexIdentity`.
  - `IndexBuildLock(destino: Path)` por arquivo `<destino>.lock` com `fcntl.flock(LOCK_EX | LOCK_NB)`.
  - `EmbeddingManifest` em JSON adjacente ao `.npy`, validado por `Retriever.carregar_embeddings`.
  - CLI `indexar build --output ...`, `indexar validate --db ...`, `indexar publish --candidate ... --db ...`.

- [ ] **Step 1: Escrever testes RED do candidato/publicação**

Em `tests/test_indexar_publicacao.py`, usando bancos mínimos e monkeypatch da conversão pesada, testar:

- build usa nome candidato explícito e não altera destino;
- falha de gate remove somente candidato;
- publicação rejeita conexão/WAL/sidecar pendente;
- `publicar_candidato` faz `fsync` do arquivo, um `os.replace` e `fsync` do diretório;
- destino antigo permanece se validação falha;
- segundo `IndexBuildLock` falha sem bloquear e sem tocar arquivos (Review Focus 1).

- [ ] **Step 2: Rodar e confirmar RED**

Run: `~/rvenv/bin/python -m pytest tests/test_indexar_publicacao.py -q`  
Expected: FAIL pelas APIs inexistentes.

- [ ] **Step 3: Implementar lifecycle do candidato**

Separar a construção do `os.replace`. Usar candidato único no mesmo diretório, `journal_mode=DELETE`, fechar SQLite antes de validar sidecars e publicar. O comando `build` nunca publica. O comando `publish` revalida imediatamente antes do replace.

- [ ] **Step 4: Escrever testes RED do manifesto de embeddings**

Testar em `tests/test_retrieval.py`:

- `.npy` sem manifesto é rejeitado e refeito;
- divergência em corpus hash, modelo, revisão, tokenizer, `embed_max_length` ou normalização invalida cache;
- manifesto correspondente permite `np.load` sem encode;
- `_commit_hash` ausente é registrado como `unknown`, nunca inventado.

- [ ] **Step 5: Rodar e confirmar RED do cache**

Run: `~/rvenv/bin/python -m pytest tests/test_retrieval.py -q`  
Expected: testes de manifesto FAIL.

- [ ] **Step 6: Implementar `EmbeddingManifest` e gravação atômica**

Criar JSON adjacente ao `.npy`. Gravar `.npy.tmp` e `.json.tmp`, fazer rename após encode completo. A identidade do tokenizer vem de `tokenizer.name_or_path`, classe e `_commit_hash` quando disponível. O cache não é válido apenas pelo nome do arquivo.

- [ ] **Step 7: Atualizar Makefile com alvos explícitos**

Adicionar `indexar-candidato`, `validar-indice` e `publicar-indice`. Não fazer `make indexar` publicar ainda; o workflow completo entra na Task 7.

- [ ] **Step 8: Rodar testes e commit**

Run: `~/rvenv/bin/python -m pytest tests/test_indexar_publicacao.py tests/test_index_contract.py tests/test_retrieval.py -q`  
Expected: PASS.  
Run: `~/rvenv/bin/python -m pytest tests -q`  
Expected: todos passam.

```bash
git add src/epidemai/index_contract.py src/epidemai/indexar.py src/epidemai/retrieval.py tests/test_indexar_publicacao.py tests/test_retrieval.py Makefile
git commit -m "feat(index): build candidato e publicação atômica após validação"
```

---

### Task 4: Lifecycle e status do reranker selecionado

**Files:**
- Modify: `src/epidemai/config.py:65-141`
- Modify: `src/epidemai/retrieval.py:310-416`
- Modify: `src/epidemai/colbert.py:26-54`
- Modify: `src/epidemai/pipeline.py:180-189,238-288`
- Modify: `tests/test_colbert.py`
- Modify: `tests/test_api.py:392-448`

**Interfaces:**
- Consumes: engines `_ce()` e `_colbert()` existentes.
- Produces:
  - validação `Settings.__post_init__()` para `rerank_engine in {"cross-encoder", "colbert"}` e Hippo/RRF.
  - `Retriever.warmup_reranker() -> dict[str, object]`.
  - `Retriever.reranker_status() -> dict[str, object]`, sem side effects.
  - `ColBertReranker.status() -> dict[str, object]` e `batch_size` configurável por `EPIDEMAI_COLBERT_BATCH`.

- [ ] **Step 1: Escrever testes RED de configuração e status**

Em `tests/test_colbert.py`, testar:

- engine desconhecido levanta `ValueError` ao construir `Settings`;
- `reranker_status()` antes do warmup informa `loaded=False` e não chama `_ce`/`_colbert`;
- status ColBERT informa experimental, modelo, backend CPU e precisão real/`unknown`, sem afirmar INT8;
- batch configurado é repassado para `passage_embed`.

- [ ] **Step 2: Escrever testes RED do warmup correto**

Em `tests/test_api.py`, substituir doubles antigos de `_ce` por `warmup_reranker` e testar:

- cross-encoder primário aquece CE;
- ColBERT primário aquece ColBERT e não CE;
- ColBERT + `rerank_2_model` aquece ColBERT e o CE de segundo estágio;
- duas chamadas não recarregam modelos;
- erro de engine é `config_erro`, não `erro_indice` (Review Focus 4).

- [ ] **Step 3: Rodar e confirmar RED**

Run: `~/rvenv/bin/python -m pytest tests/test_colbert.py tests/test_api.py -q`  
Expected: FAIL pelas APIs/validação ausentes.

- [ ] **Step 4: Implementar lifecycle centralizado**

`warmup_reranker()` pontua um par mínimo pelo engine selecionado e aquece o segundo estágio somente quando configurado. `reranker_status()` inspeciona caches e configuração, sem carregar. `RagPipeline.status` adiciona campos sem remover os existentes; `RagPipeline.warmup` delega.

- [ ] **Step 5: Implementar batch e status honesto do ColBERT**

Passar `batch_size` ao FastEmbed. Detectar dtype/backend do engine quando exposto; caso contrário retornar `unknown`. Não inferir precisão pelo nome do modelo ou tamanho do arquivo.

- [ ] **Step 6: Rodar testes e suíte integral**

Run: `~/rvenv/bin/python -m pytest tests/test_colbert.py tests/test_api.py tests/test_pipeline.py -q`  
Expected: PASS.  
Run: `~/rvenv/bin/python -m pytest tests -q`  
Expected: todos passam.

- [ ] **Step 7: Commit**

```bash
git add src/epidemai/config.py src/epidemai/retrieval.py src/epidemai/colbert.py src/epidemai/pipeline.py tests/test_colbert.py tests/test_api.py
git commit -m "fix(rerank): lifecycle e status seguem o engine selecionado"
```

---

### Task 5: Hippo como terceira origem de candidatos RRF

**Files:**
- Modify: `src/epidemai/config.py:105-107,166-227`
- Modify: `src/epidemai/hippo.py:54-144`
- Modify: `src/epidemai/retrieval.py:382-391,525-602`
- Modify: `tests/test_hippo.py`
- Modify: `tests/test_retrieval.py`

**Interfaces:**
- Consumes: `RetrievalTrace` da Task 1 e RRF existente.
- Produces:
  - `ranquear_chunks(ppr: np.ndarray, chunk_ent: dict[int, list[int]], *, excluir: set[int], top_k: int) -> list[tuple[int, float]]`.
  - `Retriever._hippo()` construído de `SELECT id, corpo ORDER BY id`.
  - `Settings.hippo_top_k: int`, default 5; `hippo_alpha` removido após depreciação testada.

- [ ] **Step 1: Substituir teste de boost por testes RED de candidatos**

Em `tests/test_hippo.py`, remover `test_retriever_hippo_aplica_boost_em_busca` e adicionar:

- chunk relevante ausente de BM25/denso entra via `origens=["hippo"]` e chega ao reranker normal;
- candidatos já presentes não recebem parcela Hippo;
- sem sementes retorna lista vazia;
- score zero é excluído;
- empate ordena por menor `chunk_id`;
- `hippo_top_k=2` limita a dois (Review Focus 3);
- título/cabeçalho com COVID/influenza não contamina grafo quando o corpo não contém essas entidades.

- [ ] **Step 2: Rodar e confirmar RED**

Run: `~/rvenv/bin/python -m pytest tests/test_hippo.py -q`  
Expected: FAIL por ausência de `ranquear_chunks` e integração ainda baseada em boost.

- [ ] **Step 3: Implementar ranking Hippo determinístico**

Usar média PPR por chunk, filtrar `score > 0` e IDs em `excluir`, ordenar por `(-score, chunk_id)`, cortar `top_k`. Sem sementes, não executar PPR nem produzir candidatos.

- [ ] **Step 4: Integrar como terceira lista RRF**

Construir grafo de `corpo`. Em `buscar`, obter lista Hippo depois de BM25/denso, adicionar apenas novos IDs ao `score` com `1/(rrf_k+posição)`, registrar origem e trace, e então aplicar os filtros/corte/reranker existentes. Remover multiplicação por `hippo_alpha`.

- [ ] **Step 5: Testar validação Hippo/RRF e depreciação**

Adicionar teste de `Settings(hippo_enabled=True, fusao="dense")` levantando `ValueError`. Se `EPIDEMAI_HIPPO_ALPHA` estiver presente, emitir `DeprecationWarning` sem alterar score; remover o campo público após um ciclo documentado ou já nesta branch se nenhum consumidor externo existir.

- [ ] **Step 6: Rodar testes e suíte integral**

Run: `~/rvenv/bin/python -m pytest tests/test_hippo.py tests/test_retrieval.py -q`  
Expected: PASS.  
Run: `~/rvenv/bin/python -m pytest tests -q`  
Expected: todos passam.

- [ ] **Step 7: Commit**

```bash
git add src/epidemai/config.py src/epidemai/hippo.py src/epidemai/retrieval.py tests/test_hippo.py tests/test_retrieval.py
git commit -m "fix(hippo): adiciona candidatos associativos pela fusão RRF"
```

---

### Task 6: Worker isolado de benchmark, RSS e gates AB/BA

**Files:**
- Create: `experiments/avaliar_worker.py`
- Modify: `experiments/avaliar.py`
- Modify: `tests/test_avaliar.py`
- Modify: `Makefile:151-156`

**Interfaces:**
- Consumes: `RagPipeline`, `RetrievalTrace`, `IndexIdentity` e baseline JSON da Task 1.
- Produces:
  - worker CLI `avaliar_worker.py --db --gabarito --saida --variant NAME`.
  - `executar_variantes(variantes: list[Variant], repeticoes: int, ordem: str = "abba") -> dict` no orquestrador.
  - `comparar_gate(controle: dict, candidato: dict) -> GateResult`.
  - JSON final gravado atomicamente somente após todos os workers concluírem.

- [ ] **Step 1: Escrever testes RED do worker e gates**

Em `tests/test_avaliar.py`, com subprocess runner falso, testar:

- ordem de quatro repetições é A,B,B,A;
- cada variante recebe processo separado;
- arquivo parcial de worker, exit não zero ou JSON sem `complete=true` aborta e não cria relatório final;
- assinatura de corpo divergente aborta antes da métrica;
- perda de um caso em Success@3 ou @5 reprova;
- p50 menor e p95 maior não é classificado como ganho;
- latência sobreposta/inconclusiva não é chamada de melhoria;
- delta de RSS é calculado contra processo padrão aquecido, não contra import vazio.

- [ ] **Step 2: Rodar e confirmar RED**

Run: `~/rvenv/bin/python -m pytest tests/test_avaliar.py -q`  
Expected: FAIL pelas APIs inexistentes.

- [ ] **Step 3: Implementar worker de uma variante**

O worker registra RSS após imports, embeddings, reranker, Hippo e `VmHWM`; executa warmup explícito; mede busca completa e reranker sobre `trace.pool_rerank`; registra p50/p95, pool e sobrevivência de candidatos por pergunta. O worker não compara variantes nem publica índice.

- [ ] **Step 4: Implementar orquestração AB/BA e gate**

Usar `subprocess.run` com env explícito e arquivos temporários distintos. Agregar somente workers completos. Relatório diferencia `pass`, `fail` e `inconclusive`; somente falhas obrigatórias produzem exit não zero.

- [ ] **Step 5: Adicionar caracterização ColBERT ao manifesto**

No worker, quando engine ColBERT estiver ativo, registrar artefato, dtype conhecido/unknown, batch, distribuição de tokens/truncamento, tempo de `passage_embed` e tempo de MaxSim separadamente. Não criar cache multivetorial nesta task.

- [ ] **Step 6: Atualizar `make avaliar`**

Executar controle padrão em worker isolado e produzir JSON + relatório humano. Permitir variantes por env/argumento sem alterar defaults.

- [ ] **Step 7: Rodar testes e suíte integral**

Run: `~/rvenv/bin/python -m pytest tests/test_avaliar.py -q`  
Expected: PASS.  
Run: `~/rvenv/bin/python -m pytest tests -q`  
Expected: todos passam.

- [ ] **Step 8: Commit**

```bash
git add experiments/avaliar_worker.py experiments/avaliar.py tests/test_avaliar.py Makefile
git commit -m "eval(rag): workers isolados medem qualidade latência e RSS"
```

---

### Task 7: Workflow build → benchmark → publish e aceite real

**Files:**
- Create: `experiments/publicar_indice.py`
- Create: `tests/test_publicar_indice_workflow.py`
- Modify: `Makefile:139-156`
- Modify: `README.md:52-70,104-132`
- Create: `data/sweep/contextual_candidate_2026-11-02.json`
- Create: `data/sweep/hippo_ab_2026-11-02.json`
- Create: `data/sweep/colbert_characterization_2026-11-02.json`

**Interfaces:**
- Consumes: CLI de candidato/publicação da Task 3 e workers/gates da Task 6.
- Produces: `publicar_indice.run(docs, destino, gabarito, cache_dir) -> int`, retornando zero somente após publicação concluída.

- [ ] **Step 1: Escrever teste RED do workflow**

Em `tests/test_publicar_indice_workflow.py`, mockar build/validate/benchmark/publish e afirmar:

- ordem exata build → validate → benchmark → publish;
- benchmark reprovado não chama publish e remove somente candidato;
- exceção/interrupção não deixa relatório final completo;
- publicação só recebe o mesmo `corpus_hash` benchmarkado;
- sucesso exige restart explícito no resultado/log.

- [ ] **Step 2: Rodar e confirmar RED**

Run: `~/rvenv/bin/python -m pytest tests/test_publicar_indice_workflow.py -q`  
Expected: FAIL por módulo inexistente.

- [ ] **Step 3: Implementar orquestrador e Makefile**

`make indexar` passa a executar `experiments/publicar_indice.py`; manter alvos de baixo nível para depuração. O orquestrador nunca importa/carrega dois engines no próprio processo: chama build e workers por subprocesso, valida hashes e publica somente o candidato aprovado.

- [ ] **Step 4: Rodar testes do workflow e suíte integral**

Run: `~/rvenv/bin/python -m pytest tests/test_publicar_indice_workflow.py tests/test_indexar_publicacao.py tests/test_avaliar.py -q`  
Expected: PASS.  
Run: `~/rvenv/bin/python -m pytest tests -q`  
Expected: todos passam.

- [ ] **Step 5: Construir e avaliar o índice canônico real**

Run: `taskset -c 0,2,4,6 make indexar`  
Expected antes de publicar:

- gate canônico e `quick_check` aprovados;
- 2.192 chunks ou mudança explicitamente auditada;
- nenhuma perda de caso em Success@3/@5 contra `baseline_trace_2026-11-02.json`;
- p50/p95 sem piora consistente;
- `data/sweep/contextual_candidate_2026-11-02.json` completo.

Se qualquer gate falhar, índice vigente permanece e esta task não é concluída.

- [ ] **Step 6: Confirmar publicação e restart**

Run: `PYTHONPATH=src ~/rvenv/bin/python -c "from epidemai import Retriever; r=Retriever(carregar_modelo=False); print(r.index_identity)"`  
Expected: `schema_version=1`, `context_format_version=1`, hash igual ao artefato benchmarkado e zero contextos legados.

- [ ] **Step 7: Executar Hippo A/B no índice publicado**

Run: `taskset -c 0,2,4,6 PYTHONPATH=src ~/rvenv/bin/python experiments/avaliar.py --compare default,hippo --saida data/sweep/hippo_ab_2026-11-02.json`  
Expected: artefato lista candidatos novos, sobrevivência no reranker, contexto, PPR `<10 ms` e gate de qualidade. Hippo permanece desligado se não melhorar pelo menos um caso/métrica sem perda em Success@3/@5.

- [ ] **Step 8: Caracterizar ColBERT no mesmo índice**

Run: `taskset -c 0,2,4,6 PYTHONPATH=src ~/rvenv/bin/python experiments/avaliar.py --compare default,colbert --saida data/sweep/colbert_characterization_2026-11-02.json`  
Expected: p50/p95, RSS, dtype real/unknown, truncamento e divisão passage-embed/MaxSim. ColBERT permanece experimental se não for mais rápido e equivalente em Success@3/@5.

- [ ] **Step 9: Atualizar README com estado medido, sem promessas inválidas**

Documentar formato do índice, workflow de desenvolvimento, motores experimentais e resultados reais. Não chamar ColBERT de INT8/ultraleve nem Hippo de ganho enquanto os gates não aprovarem.

- [ ] **Step 10: Verificação final e commit**

Run: `~/rvenv/bin/python -m pytest tests -q`  
Expected: todos os testes passam.  
Run: `git status --short`  
Expected: somente arquivos previstos desta task.

```bash
git add experiments/publicar_indice.py tests/test_publicar_indice_workflow.py Makefile README.md data/sweep/contextual_candidate_2026-11-02.json data/sweep/hippo_ab_2026-11-02.json data/sweep/colbert_characterization_2026-11-02.json
git commit -m "feat(rag): publica índice canônico somente após gates reproduzíveis"
```

---

## Ordem de execução e stop conditions

1. Task 1 deve capturar baseline antes da rejeição do índice legado.
2. Tasks 2–3 tornam o runtime incompatível com o índice ativo antigo; não iniciar o serviço com esse código antes da Task 7 publicar o candidato.
3. Tasks 4–6 podem usar fixtures canônicas e o candidato fechado, sem publicação.
4. Task 7 é o único ponto que altera `data/epidemai.db`.
5. Qualquer perda em Success@3/@5, falha de integridade ou regressão consistente de latência interrompe publicação; não ajustar hiperparâmetros no mesmo ciclo para “fazer passar”.
6. Resultado Hippo/ColBERT negativo é conclusão válida: manter flag experimental/desligada e registrar o achado.
