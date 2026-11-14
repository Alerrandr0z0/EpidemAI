# Refatoração Estrutural — Design

**Data:** 2026-11-05
**Status:** proposto (aguardando aprovação)
**Branch:** `chore/refatoracao-estrutural`
**Base:** `main` @ `329cb2d` (higiene integrada; 781 testes verdes)
**Plano vigente:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md` (backlog de verificação de arquitetura e integração).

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

Manutenibilidade (MI): média **46,4**; 34 arquivos rank A, 5 rank B (`claims_guard.py` 14,95, `executor_generico.py` 15,32, `compilador_generico.py` 17,55, `retrieval.py` 17,79, `cartao.py` 19,28), e 1 rank C (`estado_conversacional.py`, MI **6,13**).

Tamanho de funções (376 funções em `src/`):

| Faixa | Funções |
|---|---:|
| < 20 linhas | 244 |
| 20–50 | 85 |
| 50–100 | 28 |
| > 100 | 19 |

Ciclos de importação confirmados no grafo (Grimp / NetworkX):
Existem **2 componentes fortemente conexos (SCCs)** contendo **5 ciclos elementares**, sustentados por **9 arestas direcionadas** e **16 declarações de import** (em sua maioria lazy):
1. `roteador ↔ pipeline` (comprimento 2)
2. `roteador ↔ estado_conversacional` (comprimento 2)
3. `roteador → pipeline → estado_conversacional → roteador` (comprimento 3)
4. `index_contract ↔ indexar` (comprimento 2)
5. `index_contract → indexar → retrieval → index_contract` (comprimento 3)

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
| Ciclos elementares (Grimp/import-linter) | 5 (9 arestas cíclicas) | **0** |
| Blocos rank D/E/F (radon/xenon) | 24 | **0** |
| Blocos rank C | 41 | **≤ 20** |
| Funções > 100 linhas | 19 | **0** |
| Funções 50–100 linhas | 28 | **≤ 15** |
| `Retriever` — métodos públicos na fachada | 8 | **≤ 8** (sem novos métodos públicos) |
| `Retriever` — linhas da classe | 671 | **≤ 250** |
| Menor MI de arquivo (`estado_conversacional.py`) | 6,13 | **≥ 20** |
| Menor MI dos demais arquivos | 14,95 | **≥ 15** |
| Testes rápidos | 781 | **≥ 781** (nenhuma asserção enfraquecida) |
| Latência de recuperação (p50/p95 benchmark) | baseline | **sem regressão > 5%** |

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

### 1. Grafo de dependências sem ciclos (DAG limpo)

O grafo de `epidemai` é um Grafo Acíclico Dirigido (DAG) com camadas de dependência claras:
- Entrada e transporte: `api` / `wrapper_litert` / `indexar` (CLI)
- Orquestração de chat e RAG: `pipeline`, `deepsearch`, `analitico`
- Resolução e roteamento: `roteador`, `estado_conversacional`, `resolvedor`
- Domínio e motores: `retrieval`, `claims_guard`, `intencao`, `semantica`, `sintetizador`
- Compilação e execução de dados: `compilador_generico`, `executor_generico`
- Contratos e folhas puras: `query_spec`, `vocabulario`, `padroes_consulta`, `config`, `index_contract`, `paginas`, `lexical`, `compat`, `db_utils`, `reranker`, `telemetria`, `guard`

#### 1.1 Novo módulo-folha `padroes_consulta.py`

Mover para ele, sem alteração de lógica ou regex:

- de `roteador.py`: `_normalizar_texto`, `_OUTROS_AGRAVOS`, `_TERMOS_SRAG`,
  `_PADROES_CONCEITUAIS`, `_PADROES_DOCUMENTAL`, `_PADROES_DADOS`,
  `tem_intencao_conceitual_ou_documental`;
- de `pipeline.py`: `_eh_pergunta_dependente`, `_AGRAVOS_SRAG_NUCLEO`;
- primitivas puras de extração de filtros que hoje são duplicadas proceduralmente
  (normalização de strings de bairro, parsing de faixa etária, sanitização de sexo).

`roteador.py` e `pipeline.py` **reexportam** os símbolos antigos (via `import as` / `__all__`
para satisfazer o Ruff F401 sem `# noqa`).

**Repontar imports internos (obrigatório para quebrar as arestas estáticas):**
- `estado_conversacional.py`: linhas 358, 563 (import absoluto `from epidemai.roteador`), 652, 708, 749 repontam para `.padroes_consulta`.
- `pipeline.py`: linhas 43-48 repontam para `.padroes_consulta`.
- `roteador.py`: linha 462 reponta para `.padroes_consulta`.

`padroes_consulta.py` é imediatamente adicionado ao `[[tool.mypy.overrides]]` estrito
(`disallow_untyped_defs = true`) e ao alvo `type-check` do `Makefile`.

#### 1.2 `_CONDICAO_POR_CAPITULO` e `montar_contexto` vão para `paginas.py`

`montar_contexto` (`indexar.py:88-108`) depende exclusivamente de `FICHAS` e
`_CONDICAO_POR_CAPITULO` (`indexar.py:81-85`).
Mover **ambos** para `src/epidemai/paginas.py`, reexportando em `indexar.py`.
`index_contract.py:119` reponta seu import para `from .paginas import montar_contexto`.

Efeito: remove a aresta `index_contract → indexar`. A chamada opcional
`from .retrieval import Retriever` dentro de `publicar_indice` (`indexar.py:482`,
quando `precomputar_embeddings=True`) deixa de fechar ciclo, pois `retrieval → index_contract`
passa a ser folha unidirecional.

#### 1.3 Resultado esperado do grafo

Zero ciclos elementares. Todas as arestas cruzadas entre `roteador ↔ pipeline`,
`estado_conversacional → roteador` e `index_contract → indexar` são eliminadas.
A conformidade é bloqueada via `import-linter` (contrato `acyclic_siblings` + 3 contratos
`forbidden` explícitos).

### 2. `Retriever` como fachada + colaboradores

`Retriever` continua em `src/epidemai/retrieval.py`, com o mesmo construtor
`(cfg=None, carregar_modelo=True)` e a mesma assinatura pública (8 métodos públicos:
`__init__`, `buscar`, `buscar_bm25`, `buscar_denso`, `rerank`, `warmup_reranker`,
`reranker_status`, `fechar`). A orquestração continua nele; o comportamento é
extraído para colaboradores coesos em submódulos dedicados:

| Colaborador | Arquivo | Métodos absorvidos | Observação |
|---|---|---|---|
| `BM25Lexical` | `src/epidemai/lexical.py` | `_lexical`, `buscar_bm25` | Já existe; facade delega |
| `IndiceEmbeddings` | `src/epidemai/retrieval_embeddings.py` | `carregar_embeddings`, `_chave_cache`, `_manifesto_embeddings`, `_hash_arquivo`, `_gravar_cache_embeddings`, `_vetor_query`, `_similaridade`, `buscar_denso`, `_scores_brutos`, `_corpus`, `_corpus_hash` | Imports de `SentenceTransformer` permanecem **estritamente lazy** dentro de métodos |
| `ServicoRerank` | `src/epidemai/retrieval_rerank.py` | `_ce`, `_pontuar`, `_openvino`, `rerank`, `warmup_reranker`, `reranker_status` | Preserva fallback OpenVINO que reescreve `cfg`; `OpenVinoReranker` lazy |
| `ExpansaoHippo` | `src/epidemai/hippo.py` | `_hippo` + bloco 681–697 de `buscar` | `hippo.py` já tem as funções puras |
| `HigienePool` | `src/epidemai/retrieval_pool.py` | `_eh_backmatter`, `_sem_backmatter`, `_eh_incompativel_com_topico`, `_normalizar`, `_chave_dedup`, `_sem_duplicatas` | `_normalizar` vira função pura |

**Restrições críticas e delegação bidirecional (não negociáveis):**

1. **Delegação bidirecional:** Todo colaborador recebe a referência da fachada
   (`self._retriever: Retriever`). Todas as chamadas a métodos monkeypatcháveis
   (`self._retriever.buscar_bm25`, `self._retriever.buscar_denso`,
   `self._retriever.rerank`, `self._retriever._pontuar`, `self._retriever._ce`,
   `self._retriever._openvino`) despacham **obrigatoriamente através de `self._retriever`**.
   Isso garante que `monkeypatch.setattr(r, "_pontuar", ...)` ou `setattr(r, "rerank", ...)`
   em testes continuem tendo efeito pleno.
2. **Configuração dinâmica:** Colaboradores leem `self._retriever.cfg` dinamicamente
   a cada invocação (nunca copiam no `__init__`), pois testes substituem
   `retriever.cfg = replace(...)` pós-construção.
3. **Lista completa de propriedades/métodos de compatibilidade na fachada:**
   - Atributos e matrizes: `_V`, `_ids`, `_vetor_query`, `_emb_model`, `_ce`, `_openvino`,
     `_openvino_model`, `_hippo`, `_hippo_bundle`, `_corpus`, `_corpus_cache`, `_capitulo_cache`.
     Devem permitir leitura e atribuição (`@property` + `@setter` ou `__getattr__/__setattr__`).
   - Métodos privados testados diretamente: `_corpus_hash`, `_chave_cache`, `_pontuar`,
     `_similaridade`, `_scores_brutos`, `_normalizar`, `_sem_backmatter`, `_sem_duplicatas`,
     `_eh_backmatter`, `_eh_incompativel_com_topico`.
4. **Ciclo de vida e memória:** `Retriever.fechar()` deve limpar explicitamente as referências
   circulares (`self._indice = None; self._rerank = None; self._pool = None`) para permitir
   a liberação de tensores e memória do PyTorch/NumPy.
5. **Sem regressão de desempenho:** Latência de recuperação medida por
   `make benchmark-estagios` (p50/p95) não pode regredir mais que 5% em relação a `main`.

### 3. Decomposição das funções quentes

Todas as extrações são de funções/helpers nomeados; nenhuma altera ordem de
avaliação, curto-circuito, mensagens de erro, exceções ou tipos de retorno.
Para evitar duplicação cosmética nos 4 extratores de filtros (`cartao.py`,
`claims_guard.py`, `estado_conversacional.py`, `analitico.py`), primitivas puras
compartilhadas de parsing (normalização de bairro, parsing de idade, mapeamento de sexo)
são concentradas em `padroes_consulta.py`.

#### Fase 2A: 6 Funções-Núcleo de Rank F (6–8 commits)

| Função | Arquivo | Linhas | CC | Extração proposta |
|---|---|---:|---:|---|
| `_extrair_filtros_aplicados` | `cartao.py` | 141 | 100 | `_normalizar_entrada_filtros`, `_campo_e_valor`, `_extrair_bairros`, `_extrair_sexo`, `_extrair_texto_idade`, `_extrair_anos`, `_extrair_etiologia`, `_extrair_gravidade` + orquestrador ~10 linhas |
| `executar_query_spec_local` | `executor_generico.py` | 297 | 85 | `_preparar_execucao`, `_buscar_linhas`, `_calcular_cobertura`, `_aplicar_k_anonimato`, `_executar_escalar`, `_executar_serie`, `_projetar_serie`, `_avisos_*` |
| `_contexto_de_spec` | `estado_conversacional.py` | 111 | 60 | `_filtros_de_spec`, `_condicoes_para_filtros`, `_idade_para_filtros`, `_periodo_de_tempo`, `_metrica_de_spec`, `_dimensoes_de_spec` |
| `construir_fact_pack` | `claims_guard.py` | 232 | 52 | `_montar_entidade_principal`, `_claims_de_serie`, `_claims_escalares`, `_enriquecer_coorte` (+ `_claim_total_coorte`, `_claims_vizinhos_idade`, `_claims_totais_municipais`) |
| `_montar_consulta_dict` | `analitico.py` | 104 | 54 | `_filtros_dict_de_spec`, `_idade_dict_de_spec`, `_periodo_dict_de_tempo`, `_dimensoes_de_spec`, `_anexar_representacoes` |
| `avaliar_requisicao` | `roteador.py` | 185 | 44 | separar por etapa de decisão (escopo → intenção → rota → motivo) |

`Retriever.buscar` (CC 58) **não** é decomposto na Fase 2: ele é feito uma única vez na
fase 3, já contra os colaboradores (item 2).

#### Fase 2B: Blocos D/E/F Restantes + Funções > 100 Linhas (18–22 commits)

A lista abaixo esgota **todos** os blocos D/E/F reportados pelo `xenon` em `main`,
além das funções que ultrapassam 100 linhas:

| CC | Rank | Bloco | Arquivo |
|---:|---|---|---|
| 47 | F | `Condicao` (classe) | `query_spec.py` |
| 46 | F | `Condicao._valida_condicao` | `query_spec.py` |
| 51 | F | `extrair_slots_fechados` | `extrasor_slots.py` |
| 42 | F | `_extrair_slots_consulta` | `claims_guard.py` |
| 40 | E | `gerar_fallback_determinista` | `sintetizador.py` |
| 34 | E | `_aplicar_merge` | `estado_conversacional.py` |
| 34 | E | `classificar_intencao` | `semantica.py` |
| 33 | E | `formatar_cartao_analitico` | `cartao.py` |
| 32 | E | `_avaliar_avisos_temporais_spec` | `executor_generico.py` |
| 31 | E | `_compilar_condicao` | `compilador_generico.py` |
| 26 | D | `ClaimsGuard.verificar` | `claims_guard.py` |
| 26 | D | `_compilar_medida` | `compilador_generico.py` |
| 22 | D | `extrair_contexto_ativo` | `estado_conversacional.py` |
| 22 | D | `ler_identidade` | `index_contract.py` |
| 22 | D | `spec_de_campos_ativos` | `intencao.py` |
| 21 | D | `resolver_consulta_analitica` | `resolvedor.py` |
| 21 | D | `Handler.do_POST` | `wrapper_litert.py` |

Funções > 100 linhas adicionais (para zerar a métrica de tamanho):
- `_compilar_idade` (`compilador_generico.py`, 110 linhas)
- `_executar_analitico_interno` (`analitico.py`, 132 linhas)
- `responder_stream` (`pipeline.py`, 135 linhas)
- `perguntar_stream` (`api.py`, 158 linhas)
- `deepsearch_stream` (`api.py`, 112 linhas)
- `build_context` (`context.py`, 113 linhas)

`Condicao` é classe Pydantic central do DSL: a redução vem de mover validadores
para funções de módulo, **sem** mudar schema, campos, mensagens de erro ou
coerções. Entra com suíte de regressão dedicada.

Antes de cada extração: teste de caracterização que capture a saída atual
(incluindo casos de borda já documentados pelos testes existentes). Funções puras
recebem testes unitários novos; funções com I/O recebem teste com dublê.

### 4. Guardrails e ratchet

Adicionar ao extra `dev` (nunca runtime) na Fase 0:
- `xenon>=0.9.0` (gate de complexidade sobre `radon`);
- `import-linter>=2.1` (contratos de arquitetura).
Comando: `uv add --dev xenon import-linter` e commit de `pyproject.toml` + `uv.lock`.

Configuração `.importlinter` na raiz do projeto:
```ini
[importlinter]
root_package = epidemai

[importlinter:contract:1]
name = Acyclic siblings
type = acyclic_siblings
ancestors =
    epidemai

[importlinter:contract:2]
name = Forbidden edge: roteador -> pipeline
type = forbidden
source_modules = epidemai.roteador
forbidden_modules = epidemai.pipeline

[importlinter:contract:3]
name = Forbidden edge: estado_conversacional -> roteador
type = forbidden
source_modules = epidemai.estado_conversacional
forbidden_modules = epidemai.roteador

[importlinter:contract:4]
name = Forbidden edge: index_contract -> indexar
type = forbidden
source_modules = epidemai.index_contract
forbidden_modules = epidemai.indexar
```

Alvos no `Makefile`:

- `make complexidade` — `uv run --locked --all-extras xenon --max-absolute C --max-modules C --max-average B src/epidemai`.
  Modo relatório nas Fases 0–2; **bloqueante ao fim da Fase 3**.
- `make arquitetura` — `uv run --locked --all-extras lint-imports`.
  **Bloqueante ao fim da Fase 1**.
- Ruff `C901` (mccabe) entra na Fase 4 com `max-complexity = 20` no `pyproject.toml`
  e no alvo `Makefile:lint`.

Guarda contra enfraquecimento de testes (anti-test-masking):
- Comando automatizado em CI/Makefile:
  `git diff --unified=0 main -- tests/ | grep -E "^\-(def test_|assert )" && exit 1 || true`
  Nenhuma asserção ou teste existente pode ser deletado ou enfraquecido;
  mudanças em `tests/` devem ser estritamente aditivas ou de atualização de imports.

Integração com CI (`.github/workflows/ci.yml`):
- Fase 1: adiciona `make arquitetura` no pipeline de CI.
- Fase 3: adiciona `make complexidade` no pipeline de CI.

## Ordem de execução (fases independentes)

| Fase | Conteúdo | Commits estimados |
|---|---|---:|
| 0 | Instalação de `xenon` e `import-linter` em dev + testes de caracterização das 6 funções-núcleo | 3–4 |
| 1 | Ciclos: `padroes_consulta.py`, `paginas.py`, repontar imports; CI + `import-linter` bloqueante; mypy estrito em `padroes_consulta` | 4–5 |
| 2A | 6 Funções-núcleo de Rank F (`_extrair_filtros_aplicados`, `executar_query_spec_local`, etc.) | 6–8 |
| 2B | 17 Blocos D/E/F restantes (incluindo `Condicao`) + 6 funções > 100 linhas | 18–22 |
| 3 | `Retriever` fachada + 5 colaboradores + `buscar`; benchmark de latência; `xenon` bloqueante | 5–6 |
| 4 | Ruff `C901: 20`, mypy estrito nos módulos limpos, atualização do `README.md` | 2–3 |

Total: **38–48 commits atômicos**, cada um com suíte de testes passando integralmente.

## Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Comportamento escondido em funções longas | Caracterização prévia exaustiva; comparar saída em casos de borda |
| Testes acoplados a atributos privados ou monkeypatch do `Retriever` | Delegação bidirecional (colaborador chama `self._retriever.<metodo>`); propriedades completas |
| Fallback OpenVINO reescrever `cfg` e o colaborador não ver | Colaborador lê `self._retriever.cfg` dinamicamente a cada chamada |
| Vazamento de memória no ciclo de vida de modelos | `fechar()` quebra referências circulares explicitamente |
| Regressão de latência de recuperação | Verificação com `make benchmark-estagios` (limite: max 5% de variação) |
| Enfraquecimento silencioso de testes | Guarda de git diff contra remoção de `assert` ou `def test_` |
| Ciclos reaparecerem por imports preguiçosos | `import-linter` analisa AST completa via Grimp, capturando lazy imports |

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
