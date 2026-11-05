# Refatoração Estrutural — Design

**Data:** 2026-11-05
**Status:** proposto (aguardando aprovação)
**Branch:** `chore/refatoracao-estrutural`
**Base:** `main` @ `329cb2d` (higiene integrada; 781 testes verdes)
**Plano:** a ser escrito em `docs/superpowers/plans/2026-11-05-refatoracao-estrutural.md`

## Intenção

A branch de higiene removeu dependências e código mortos, mas não tocou na dívida
estrutural. A medição com `radon` mostra que essa dívida é **concentrada**: 68% dos
blocos são rank A, porém 24 blocos estão em rank D/E/F e existem 9 ciclos de
importação sustentados por imports dentro de funções.

O objetivo é reduzir complexidade e acoplamento **sem alterar comportamento**,
com metas numéricas de antes/depois. Cada fase é revertável isoladamente.

## Diagnóstico (baseline medido em `main`)

Blocos analisados: **430**. Complexidade média: **B (6,61)**.

| Rank | Blocos | % |
|---|---:|---:|
| A (1–5) | 293 | 68% |
| B (6–10) | 72 | 17% |
| C (11–20) | 41 | 10% |
| D (21–30) | 7 | 2% |
| E (31–40) | 6 | 1% |
| F (41+) | 11 | 3% |

Manutenibilidade (MI): média **46,4**; 35 arquivos rank A, 4 rank B, 1 rank C
(`estado_conversacional.py`, MI **6,13**).

Tamanho de funções (376 funções em `src/`):

| Faixa | Funções |
|---|---:|
| < 20 linhas | 244 |
| 20–50 | 85 |
| 50–100 | 28 |
| > 100 | 19 |

Ciclos confirmados:

```
estado_conversacional ↔ roteador ↔ pipeline
index_contract ↔ indexar ↔ retrieval
```

Piores blocos (rank F):

| CC | Bloco | Arquivo |
|---:|---|---|
| 100 | `_extrair_filtros_aplicados` | `cartao.py` |
| 85 | `executar_query_spec_local` | `executor_generico.py` |
| 60 | `_contexto_de_spec` | `estado_conversacional.py` |
| 58 | `Retriever.buscar` | `retrieval.py` |
| 54 | `_montar_consulta_dict` | `analitico.py` |
| 52 | `construir_fact_pack` | `claims_guard.py` |
| 51 | `extrair_slots_fechados` | `extrasor_slots.py` |
| 47 | `Condicao` | `query_spec.py` |
| 46 | `Condicao._valida_condicao` | `query_spec.py` |
| 44 | `avaliar_requisicao` | `roteador.py` |
| 42 | `_extrair_slots_consulta` | `claims_guard.py` |

`Retriever`: **29 métodos, 671 linhas** (referência: 10–15 métodos, < 500 linhas).

## Objetivos (metas mensuráveis)

| Métrica | Antes | Meta |
|---|---:|---:|
| Ciclos de importação | 9 | **0** |
| Blocos rank D/E/F | 24 | **0** |
| Blocos rank C | 41 | **≤ 20** |
| Funções > 100 linhas | 19 | **0** |
| Funções 50–100 linhas | 28 | **≤ 15** |
| `Retriever` — métodos | 29 | **≤ 12** na fachada |
| `Retriever` — linhas da classe | 671 | **≤ 250** |
| Menor MI de arquivo | 6,13 | **≥ 20** |
| Testes rápidos | 781 | **≥ 781** (nenhum removido) |

## Não-objetivos

- Alterar rotas, payloads ou contratos HTTP.
- Alterar defaults clínicos, medições ou comportamento de recuperação.
- Rearquitetar o pacote em `domain/ services/ infrastructure/ api/` (caminho C).
- Unificar os quatro extratores de filtros (`cartao`, `estado_conversacional`,
  `analitico`, `claims_guard`): têm semânticas divergentes comprovadas
  (casing, operadores, wrappers de compat). Consolidação fica para um projeto
  posterior, com modelo canônico e testes de equivalência.
- Renomear API pública (`Retriever`, `SearchHit`, `RetrievalTrace`, `consulta_ancora`)
  sem shim de compatibilidade.
- Reescrever testes para fazer o refactor passar.

## Anti-objetivos

- Big-bang em uma única entrega.
- Mascarar regressão ajustando teste.
- Remover shims usados por `experiments/`, `tests/` ou `Makefile`.
- Misturar refactor e mudança de comportamento no mesmo commit.
- Introduzir dependência de runtime nova (as ferramentas são `dev`).

## Restrições

- Python `>=3.12`; todo comando roda com `uv run --locked --all-extras`.
- Suíte de referência: **781 testes rápidos** + 3 marcados (`slow`/`integration`).
- Um commit por tarefa, Conventional Commits.
- `make lint`, `make type-check`, `make format-check` devem passar em todo commit.
- Ferramentas novas entram em `optional-dependencies.dev` e são chamadas por
  `make`/CI, nunca importadas por `src/`.

## Abordagens consideradas

| Abordagem | O que entrega | Custo/risco | Veredito |
|---|---|---|---|
| **A — Guardrails + ratchet** | freia regressão; corrige só F e ciclos | baixo, ~2–3 dias | insuficiente sozinha |
| **B — Strangler na zona quente** | A + ciclos + funções quentes + `Retriever` | médio, ~1–2 semanas | **escolhida** |
| **C — Rearquitetura em camadas** | reorganização total do pacote | alto, semanas; ganho marginal sobre B | descartada |

B foi escolhida por atacar exatamente a dívida medida, preservar contratos e
terminar com números que provam a melhoria.

## Design

### 1. Grafo de dependências sem ciclos

Regra: dependências apontam de interface → serviços → contrato/base. Módulos-base
não importam camadas superiores. A verificação é automatizada (item 4).

#### 1.1 Novo módulo-folha `padroes_consulta.py`

Mover para ele, sem alteração de conteúdo:

- de `roteador.py`: `_normalizar_texto`, `_OUTROS_AGRAVOS`, `_TERMOS_SRAG`,
  `_PADROES_CONCEITUAIS`, `_PADROES_DOCUMENTAL`, `_PADROES_DADOS`,
  `tem_intencao_conceitual_ou_documental`;
- de `pipeline.py`: `_eh_pergunta_dependente`, `_AGRAVOS_SRAG_NUCLEO`.

`roteador.py` e `pipeline.py` **reexportam** os nomes antigos (compatibilidade com
`tests/test_pipeline.py:102`, que importa `_eh_pergunta_dependente`).

Efeito: remove `pipeline → roteador`, `roteador → pipeline` e
`estado_conversacional → roteador`. A aresta `roteador → estado_conversacional`
permanece e passa a ser de mão única.

Justificativa de nome/local: `vocabulario.py` permanece o contrato de QuerySpec e
do território de Mossoró; padrões de linguagem são comportamento de apoio, não
contrato analítico. O novo módulo importa apenas `re`/`unicodedata`/stdlib.

#### 1.2 `montar_contexto` sai de `indexar.py`

`montar_contexto` (`indexar.py:88-108`) só depende de `FICHAS` e
`_CONDICAO_POR_CAPITULO` (ambos em `paginas.py`). Mover para `paginas.py` e
reexportar em `indexar.py`.

Efeito: remove `index_contract → indexar`. A aresta `indexar → retrieval`
(import preguiçoso de `precomputar_embeddings`) deixa de fechar ciclo, porque
`retrieval → index_contract` é de mão única.

#### 1.3 Resultado esperado do grafo

```
api → pipeline/deepsearch → roteador/estado_conversacional/analitico
    → retrieval/indexar/claims_guard → query_spec/compilador/executor
    → vocabulario/config/padroes_consulta/index_contract/compat/db_utils
```

Nenhum import de camada superior em módulo-base; nenhum ciclo.

### 2. `Retriever` como fachada + colaboradores

`Retriever` continua em `retrieval.py`, com o mesmo construtor
`(cfg=None, carregar_modelo=True)` e a mesma superfície pública. A orquestração
continua nele; o comportamento é extraído para colaboradores coesos.

| Colaborador | Métodos absorvidos | Observação |
|---|---|---|
| `ServicoLexical` | `_lexical`, `buscar_bm25` | `BM25Lexical` já existe em `lexical.py` |
| `IndiceEmbeddings` | `carregar_embeddings`, `_chave_cache`, `_manifesto_embeddings`, `_hash_arquivo`, `_gravar_cache_embeddings`, `_vetor_query`, `_similaridade`, `buscar_denso`, `_scores_brutos` | mantém `_V`, `_ids`, `_emb_model` acessíveis na fachada |
| `ServicoRerank` | `_ce`, `_pontuar`, `_openvino`, `rerank`, `warmup_reranker`, `reranker_status` | preserva fallback OpenVINO que reescreve `cfg` |
| `ExpansaoHippo` | `_hippo` + bloco 681–697 de `buscar` | `hippo.py` já tem as funções puras |
| `HigienePool` | `_eh_backmatter`, `_sem_backmatter`, `_eh_incompativel_com_topico`, `_normalizar`, `_chave_dedup`, `_sem_duplicatas` | `_normalizar` vira função de módulo |

**Restrições críticas (não negociáveis):**

1. `buscar` deve continuar despachando por `self.buscar_bm25`, `self.buscar_denso`
   e `self.rerank` — testes fazem monkeypatch desses atributos de instância
   (`tests/test_hippo.py:68-73`).
2. Colaboradores leem `self.cfg` **dinamicamente**; testes substituem
   `retriever.cfg` depois da construção (`tests/test_openvino.py`,
   `tests/test_retrieval_pool_batch.py`, `tests/test_hippo.py`).
3. Propriedades de compatibilidade para atributos privados externamente usados:
   `_V`, `_ids`, `_vetor_query`, `_emb_model`, `_ce`, `_openvino`,
   `_openvino_model`, `_hippo`, `_hippo_bundle`, `_corpus`, `_corpus_cache`,
   `_normalizar`, `_sem_backmatter`, `_sem_duplicatas`, `_eh_backmatter`,
   `_eh_incompativel_com_topico`, `_capitulo_cache`.
4. O fallback OpenVINO que faz `dataclasses.replace` em `self.cfg` deve continuar
   observável pela fachada.

Se um teste precisar mudar, a mudança só pode ser de import/localização — nunca de
asserção de comportamento.

### 3. Decomposição das funções quentes

Todas as extrações são de funções/helpers nomeados; nenhuma altera ordem de
avaliação, curto-circuito, mensagens ou tipos de retorno.

| Função | Arquivo | Linhas | CC | Extração proposta |
|---|---|---:|---:|---|
| `_extrair_filtros_aplicados` | `cartao.py` | 141 | 100 | `_normalizar_entrada_filtros`, `_campo_e_valor`, `_extrair_bairros`, `_extrair_sexo`, `_extrair_texto_idade`, `_extrair_anos`, `_extrair_etiologia`, `_extrair_gravidade` + orquestrador ~10 linhas |
| `executar_query_spec_local` | `executor_generico.py` | 297 | 85 | `_preparar_execucao`, `_buscar_linhas`, `_calcular_cobertura`, `_aplicar_k_anonimato`, `_executar_escalar`, `_executar_serie`, `_projetar_serie`, `_avisos_*` |
| `_contexto_de_spec` | `estado_conversacional.py` | 111 | 60 | `_filtros_de_spec`, `_condicoes_para_filtros`, `_idade_para_filtros`, `_periodo_de_tempo`, `_metrica_de_spec`, `_dimensoes_de_spec` |
| `construir_fact_pack` | `claims_guard.py` | 232 | 52 | `_montar_entidade_principal`, `_claims_de_serie`, `_claims_escalares`, `_enriquecer_coorte` (+ `_claim_total_coorte`, `_claims_vizinhos_idade`, `_claims_totais_municipais`) |
| `_montar_consulta_dict` | `analitico.py` | 104 | 54 | `_filtros_dict_de_spec`, `_idade_dict_de_spec`, `_periodo_dict_de_tempo`, `_dimensoes_de_spec`, `_anexar_representacoes` |
| `avaliar_requisicao` | `roteador.py` | 185 | 44 | separar por etapa de decisão (escopo → intenção → rota → motivo) |

`Retriever.buscar` (CC 58) **não** é decomposto aqui: ele é feito uma única vez na
fase 3, já contra os colaboradores (item 2). Decompô-lo na fase 2 para depois
mover os pedaços seria retrabalho no caminho mais sensível do sistema.

**Segunda onda — todos os blocos D/E/F restantes (obrigatórios para a meta 0).**
A lista abaixo é a saída fechada do `xenon` em `main`; nenhum bloco D/E/F pode
ficar de fora, ou a meta seria falsa:

| CC | Rank | Bloco | Arquivo |
|---:|---|---|---|
| 47 | F | `Condicao` (classe) | `query_spec.py` |
| 46 | F | `Condicao._valida_condicao` | `query_spec.py` |
| 42 | F | `_extrair_slots_consulta` | `claims_guard.py` |
| 51 | F | `extrair_slots_fechados` | `extrasor_slots.py` |
| 33 | E | `formatar_cartao_analitico` | `cartao.py` |
| 34 | E | `_aplicar_merge` | `estado_conversacional.py` |
| 31 | E | `_compilar_condicao` | `compilador_generico.py` |
| 32 | E | `_avaliar_avisos_temporais_spec` | `executor_generico.py` |
| 34 | E | `classificar_intencao` | `semantica.py` |
| 40 | E | `gerar_fallback_determinista` | `sintetizador.py` |
| 26 | D | `ClaimsGuard.verificar` | `claims_guard.py` |
| 26 | D | `_compilar_medida` | `compilador_generico.py` |
| 21 | D | `extrair_contexto_ativo` | `estado_conversacional.py` |
| 22 | D | `ler_identidade` | `index_contract.py` |
| 22 | D | `spec_de_campos_ativos` | `intencao.py` |
| 21 | D | `resolver_consulta_analitica` | `resolvedor.py` |
| 21 | D | `Handler.do_POST` | `wrapper_litert.py` |

`Condicao` é classe Pydantic central do DSL: a redução vem de mover validadores
para funções de módulo, **sem** mudar schema, campos, mensagens de erro ou
coerções. É o alvo de maior risco da segunda onda e por isso entra depois dos
demais, com suíte de regressão dedicada.

As 19 funções > 100 linhas incluem ainda `_compilar_idade`,
`_executar_analitico_interno`, `responder_stream`, `perguntar_stream`,
`deepsearch_stream` e `build_context`, que entram nesta fase para cumprir a meta
de tamanho (não são rank D/E/F, mas estouram 100 linhas).

Antes de cada extração: teste de caracterização que capture a saída atual
(incluindo casos de borda já documentados pelos testes existentes). Funções puras
recebem testes unitários novos; funções com I/O recebem teste com dublê.

### 4. Guardrails e ratchet

Adicionar ao extra `dev` (nunca runtime):

- `xenon` (gate de complexidade sobre `radon`);
- `import-linter` (contratos de arquitetura).

Alvos no `Makefile`:

- `make complexidade` — `xenon --max-absolute C --max-modules C --max-average B src/epidemai`.
  O limite de módulo é **C**, não B, porque módulos pequenos com uma única função
  de CC 11 (ex.: `reranker.py`) já seriam rank C por média — exigir B ali
  distorceria o alvo. O gate fica em **modo relatório** nas fases 0–2 e vira
  **bloqueante ao fim da fase 3**, quando `buscar` e todos os blocos D/E/F já
  tiverem sido tratados.
- `make arquitetura` — `lint-imports` com:
  - contrato `acyclic_siblings` para `epidemai`;
  - contratos `forbidden` para as arestas que não podem voltar
    (`roteador → pipeline`, `estado_conversacional → roteador`,
    `index_contract → indexar`).
  Este gate entra bloqueante já no fim da fase 1.
- Ruff `C901` (mccabe) entra na fase 4 com `max-complexity = 20`. O mccabe do
  Ruff conta diferente do radon; 20 é conservador e verificado empiricamente
  antes de entrar. Apertar para 15 fica como ratchet posterior, só se todos os
  blocos passarem — o limite 10 é meta de um projeto futuro.

Ratchet complementar: cada módulo que for refatorado e ficar limpo entra no
`[[tool.mypy.overrides]]` estrito (`disallow_untyped_defs = true`), como já foi
feito em `reranker.py`.

## Ordem de execução (fases independentes)

| Fase | Conteúdo | Commits |
|---|---|---:|
| 0 | Testes de caracterização das funções-alvo + gates em modo relatório | 2–3 |
| 1 | Ciclos: `padroes_consulta.py` e `montar_contexto` em `paginas.py`; `import-linter` bloqueante | 3 |
| 2 | Todos os 24 blocos D/E/F (7 do núcleo + 17 da segunda onda) e as funções > 100 linhas | 12–16 |
| 3 | `Retriever` em colaboradores, incluindo `buscar`; `xenon` bloqueante ao fim | 5–6 |
| 4 | Ruff `C901`, mypy estrito nos módulos limpos, README/docs | 2 |

Cada fase termina com `make lint type-check format-check` e a suíte rápida verde.

## Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Comportamento escondido em funções longas | caracterização antes da extração; comparar saída em casos de borda |
| Testes acoplados a atributos privados do `Retriever` | propriedades de compatibilidade; não reescrever asserções |
| Fallback OpenVINO reescrever `cfg` e o colaborador não ver | colaborador lê `self.cfg` a cada uso; teste dedicado do fallback |
| Ciclo "resolvido" por import preguiçoso continuar | `import-linter` acyclic obrigatório na fase 1 |
| Refactor virar mudança de comportamento | commits separados; proibido alterar defaults/rotas |
| Escopo crescer (consolidar filtros, rearquitetar) | lista explícita de não-objetivos; ratchet mede o resto |

## Rollback

Cada fase é um conjunto de commits independentes sobre `main`. Reverter uma fase
não exige reverter as demais (as fases 3 e 4 dependem da 1 apenas para o grafo
acíclico; a 2 é independente).

## Decisões tomadas por mim (conferir na leitura)

1. **`Retriever` permanece como fachada**, não é renomeado — minimiza churn em
   testes, `experiments/` e `Makefile`.
2. **Novo módulo `padroes_consulta.py`** em vez de despejar padrões em
   `vocabulario.py` — mantém `vocabulario.py` como contrato de QuerySpec/território.
3. **`montar_contexto` vai para `paginas.py`** — é o menor movimento que remove o
   ciclo, já que suas duas dependências vivem lá.
4. **Consolidação dos quatro extratores de filtros fica fora** — as semânticas
   divergem e unificar exigiria mudança de comportamento.
5. **Ferramentas novas só em `dev`**; o teste de dependências declaradas continua
   olhando apenas `project.dependencies`.
6. **Testes de caracterização são aditivos**; nenhum teste existente é removido.
7. **Todos os 24 blocos D/E/F entram no escopo**, inclusive `Condicao` e
   `_valida_condicao` em `query_spec.py`. Excluir o DSL central faria a meta
   "0 blocos D/E/F" ser falsa e quebraria o gate `xenon` na fase 3. O custo é
   maior (12–16 commits na fase 2) e está refletido na tabela de fases.
8. **`Retriever.buscar` é decomposto só na fase 3**, junto com os colaboradores,
   e o gate `xenon` vira bloqueante no fim da fase 3 — não no fim da fase 2.
   Assim não há retrabalho no caminho mais sensível do sistema.

## O que fica para quem implementa

- Nomes e ordem exata dos helpers dentro de cada função.
- Organização dos novos testes (arquivo único por módulo refatorado).
- Escolha entre `paginas.py` e um módulo novo para `montar_contexto`, se o
  implementador encontrar acoplamento não previsto.
- Apertar o ratchet além das metas mínimas, se o custo for baixo.
