# Design: Migração Total de Contrato — Eliminação de `Consulta` v0.1 e do Legado

**Data:** 2026-10-29
**Branch alvo:** `feat/agente-conversacional-contextual`
**Substitui:** o design de 2026-10-29 de migração parcial do executor (mantido no histórico do git).

## Intenção e o porquê

O sistema tem **dois contratos de consulta** em paralelo: `Consulta` v0.1
(consulta.py, 1136 linhas — também acumula SQL legado, infra de DB e
vocabulário territorial) e `QuerySpec` v1.0 (query_spec.py — tipado, genérico,
com correções P0 de idade/território/tempo). O executor genérico já está 100%
validado por testes, mas só consome `QuerySpec` via um adaptador de
compatibilidade; a produção ainda executa pela pilha legada.

Estamos em desenvolvimento — não há produção a preservar. A decisão é
**eliminar o contrato v0.1 e a pilha legada por completo**: todo o sistema
conversa em `QuerySpec`, produção e teste exercitam o mesmo executor, e o
papel de `consulta.py` (1136 linhas) se dissolve até desaparecer.

O caminho de paridade 100% prova-se já no código: `adaptador_legado.py`
traduz *todas* as features de `Consulta` para `QuerySpec` com paridade nos 30
perguntas-ouro. A migração gira em torno de 3 superfícies que o
adaptador **não** cobre:

1. **Validações fail-closed** que `Filtros` aplica a nível de modelo (bairro
   fora do catálogo → `ValidationError`; sexo ∈ {M,F,I}; classi_fin sem
   duplicatas; `anos_epi` XOR `periodo`; `limite` 1..1000; ordenação ∈ SELECT)
   — no `QuerySpec` isso hoje vira *filtro que nunca casa* → **0 casos em
   silêncio**, exatamente o antipadrão proibido pelo próprio analitico.
2. **Semântica do envelope** — `metrica.{id,rotulo,unidade,tipo}`,
   taxonomia de `motivo` (ex.: `sem_casos_encerrados`) e `catalogo_versao`
   são consumidos por `formatar_cartao_analitico`, `construir_fact_pack` e
   fallbacks; o executor genérico hoje devolve rótulos de forma nihilista
   (`"casos (CLASSI_FIN)"`), motivo genérico (`"denominador_zero"`) e sem
   versão de catálogo.
3. **O construtor conversacional** (`estado_conversacional.py`, 552 l.) opera
   novamente sobre campos nomeados de `Consulta` em 8 passos de merge e uma
   matriz de herança filtro↔dimensão — reescrever isso diretamente sobre
   `spec.filtros` é alto risco; manter o construtor em vocabulário enums e
   materializar o spec só na fronteira de execução low-cost.

## Objetivos

- Único contrato (`QuerySpec`) e único executor (`executor_generico`).
- `consulta.py` e `adaptador_legado.py` deletados ao final, junto com
  `tests/test_adaptador_legado.py`.
- Kernel de vocabulário extraída num módulo próprio (ver Abordagem).
- Validações fail-closed movidas para `query_spec.py` (model validators) ou
  para o construtor de specs — em nenhum caso perdidas.
- Envelope de resultado mantém `metrica.{id,rotulo,unidade,tipo}`,
  motivo taxonomizado e `catalogo_versao` — sem degradação visível.
- 30 perguntas-ouro rodando o path novo (JSON convertido para
  `spec_esperada`).
- Suíte 444/444 verde em cada estágio (com testes substituídos conforme o
  contrato morre).

## Não-objetivos

- Reescrever o algoritmo de merge dialógico em termos de `spec.filtros`
  (o `ContextoAtivo` continua declarado em vocabulário; o spec é
  materializado no fim do turno).
- Mudar as assinaturas públicas das rotas `/perguntar` e `/stream`.
- Introduzir novas métricas/dimensões ou mensurações (a migração é
  funcionalmente isométrica ao que existe hoje via adaptador).
- Explorar `deepsearch`, `pipeline`, `retrieval` (fora de escopo).

## Anti-objetivos (fracasso)

- Bairro inexistente aceito silenciosamente → 0 casos.
- Prosa visível degradada (rótulos tipo `casos (CLASSI_FIN)` no cartão).
- Qualquer um dos 30 perguntas-ouro recusando ao final.
- Padrão de import privado (`_x`) continuando a atravessar fronteira de
  módulo — os símbolos partilhados viram API pública do kernel.

## Restrições

- Suíte: 444 testes (`PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`).
- Invariantes proibidas de `analitico.py` (docstring no topo) — retorno
  de 0 casos silencioso não pode existir.
- `api.py` mantém a linha `from .analitico import
  processar_requisicao_analitica, responder_analitico_stream` (testes
  monkeypatcham em `api`).
- Import lazy `analitico → estado_conversacional` (analitico.py:584)
  preservado até a eliminação do ciclo.
- `construir_fact_pack` (claims_guard.py) lê
  `resultado["consulta"]["filtros"]/["dimensoes"]` do envelope — o shape
  "consulta" do resultado se mantém (populado a partir do spec).

## Abordagens consideradas

**1. Profundidade da migração: parcial (manter `Consulta` como entrada) vs. total (B)**
- *Parcial* preservava o adaptador para sempre e os 2 contratos.
- *Total (escolhido):* dev, sem produção a preservar; a prova de paridade
  já existe.

**2. Estado do construtor dialógico**
- *Merge reescrito sobre `spec.filtros`:* reescreve ~10 testes multi-turno
  sensíveis e tem risco de colisão campo-medida (ex.: "UTI" filtro vs "UTI"
  na medida) por lista plana de `Condicao`.
- *Construtor em vocabulário, spec materializado no fim (escolhido):*
  `ContextoAtivo` continua com `MetricaID`/`DimensaoID`/campos de merge
  nomeados; só a fronteira do turno monta o `QuerySpec`.

**3. Ordem dos estágios**
- *Execução primeiro, kernel depois:* encolheria `consulta.py` e revelaria
  que o motor depende do morto.
- *Kernel primeiro (escolhido):* extração puramente mecânica passa a
  primeiro estagio, inviabiliza consultas mutuamente dependentes nos
  estágios seguintes.

**4. Onde as validações fail-closed moram**
- *Model validators de `QuerySpec`:* fail-closed no contrato (escolhido p/
  sexo, idade XOR, limite, ordenação, anos XOR, dedup de dims).
- *No construtor (`medida_de` / kernel):* escolhido p/ normalização de
  bairros e `casos_confirmados ⇒ classi_fin ⊆ {1,5}`, pois são regras
  semânticas de construção, não shape do modelo.

## Partes de "como" já decididas

### Kernel compartilhada (extraída de `consulta.py`)

Novo módulo único (não subpacote — estilo plano do projeto):

| Destino | Conteúdo extraído de `consulta.py` |
|---|---|
| `vocabulario.py` | `MetricaID`, `DimensaoID`, `DefinicaoMetrica`, `CATALOGO_METRICAS`, `NOMES_CLASSI_FIN`, `DEATH_OUTCOMES`, `CONFIRMED_CLASSI_FIN`, `VENTILACAO_CODES`, `VALID_CLASSI_FIN`, `OFFICIAL_BAIRROS`, `SUB_BAIRRO_TO_BAIRRO_MAP`, `BAIRRO_LABELS`, `RURAL_*`, `MISSING_*`, `_canonical_bairro` (renomeado `canonical_bairro` — API pública), `_sem_acento` |
| `sql_fragmentos.py` | `_ANO_EPI_SQL`, `_SEMANA_EPI_SQL`, `_BAIRRO_SQL`, `_ZONA_SQL`, `_sql_lista` — renomeados sem underscore, consumidos por `compilador_generico.py` |
| `db_utils.py` | `Proveniencia`, `obter_proveniencia`, `_conectar_readonly` (renomeado `conectar_readonly`), `_aviso` (renomeado `aviso`), `_anos_incompletos` (público `anos_incompletos`), LIMIAR_*, `_sha256`, `_CACHE_PROVENIENCIA` |
| `campos_ativos.py` | `Filtros`, `Periodo` — tipos da camada de parse/merge conversacional (não do contrato de consulta); sobrevivem porque `_extrair_slots_fechados` e o merge dialógico operam neles por campo nomeado |
| `intencao.py` | `medida_de(metrica: MetricaID) -> Medida` (extraída do adaptador), `definicao_de_medida(spec) -> DefinicaoMetrica` (mapeamento reverso), `motivo_denominador_zero(spec) -> str`, `spec_de_campos_ativos(...) -> QuerySpec` — ponte entre vocabulário de intenção e `QuerySpec` |

Mapeamento é re-exportado por `consulta.py` durante a migração até o estágio
de eliminação.

### Fechamento dos gaps de contrato

- `query_spec.py` recebe `model_validator`s: `limite` `ge=1, le=1000`;
  sexo ∈ {M,F,I}; `classi_fin` ∈ {1..5} sem duplicatas; `anos_epi` XOR
  `periodo`; `idade` exato XOR min/max; dedup de `dimensoes`; ordenação:
  o executor passa a falhar (não degrade) se campo da ordenação não é
  dimensão nem `valor`.
- Normalização de bairros vira fail-closed no kernel: bairros fora de
  `OFFICIAL_BAIRROS` após `canonical_bairro` → `ValidationError` (igual
  atual `Filtros._valida_bairros`).
- `medida_de(metrica: MetricaID) -> Medida` (extraída de
  `_mapear_metrica` do adaptador) aplica `casos_confirmados ⇒
  classi_fin ⊆ {1,5}`.
- Mapeamento reverso novo `definicao_de_medida(spec) -> DefinicaoMetrica`
  para reconstruir `metrica.{id,rotulo,unidade,tipo}` canônico no executor.
- Taxonomia de motivo: o executor passa a devolver
  `motivo_denominador_zero(MetricaID)`-equivalente via definição do catálogo
  (`sem_casos_notificados`, `sem_casos_encerrados`,
  `sem_hospitalizacoes`, ...).

### Produtores migram para QuerySpec

- `resolver_consulta_analitica` retorna `QuerySpec` (via `medida_de`,
  `Condicao`, `Tempo`, `IdadeExpressao`) — assinatura pública de
  `processar_requisicao_analitica`/`responder_analitico_stream` inalterada.
- `estado_conversacional._aplicar_merge`/`_herdar_escopo` continuam
  operando em `ContextoAtivo` (definido em
  `src/epidemai/estado_conversacional`)
  — `extrair_contexto_ativo` passa a materializar `QuerySpec` no fim;
  `ResultadoMescla.consulta` → `ResultadoMescla.spec`.
- Roteador: `res.consulta is not None` → `res.spec is not None` (2 linhas).

### Execução e envelope

- `analitico` chama `executar_query_spec_local` diretamente (sem adaptador)
  + kernel para reconstruir `metrica`, motivo taxonomizado e
  `catalogo_versao` no envelope.
- `construir_fact_pack` (claims_guard) inalterado em comportamento —
  lê o mesmo shape de envelope.
- `data/perguntas_ouro_dados.json` convertido uma vez (`consulta_esperada` →
  `spec_esperada`) via o próprio adaptador como ferramenta de conversão
  pontual (o adaptador morre só ao final do estágio 6), com script/etapa no
  plano.

### Divisão do `analitico.py` (do design anterior, mantida)

Extração plana de módulos na ordem de dependência: `extrasor_slots` →
`resolvedor` → `cartao` → `sintetizador` → núcleo
(`processar_requisicao_analitica`, `responder_analitico_stream`,
`_resolver_sentencas`, núcleo comum `_executar_analitico_interno`, builders
`_obter_msg_filtros_nao_suportados`, `_obter_motivo_msg_fora_de_escopo`).
Nomes públicos intactos; re-exports temporários em `analitico` para
`estado_conversacional` e testes privados conforme o estágio.

### Estágios (cada um com suíte verde ao final)

1. **Kernel:** extração de vocabulário/campos-ativos/SQL/DB-utils/intenção +
   re-exports em `consulta.py`. Todos os testes passam inalterados.
2. **Contrato:** model validators em `query_spec.py` +
   `medida_de` + fail-closed de bairros no kernel. Testes fail-closed
   portados de `test_consulta_dados.py`.
3. **Envelope canônico:** executor genérico devolve
   `metrica.{id,rotulo,unidade,tipo}` via `definicao_de_medida`, motivo
   taxonomizado, `catalogo_versao`; testes de envelope no executor.
4. **Produtores:** `resolver_consulta_analitica` e `estado_conversacional`
   produzem/spec materializado; roteador 2 linhas; testes
   estado/api/fallback/linguística atualizados; 30 perguntas-ouro via path
   novo (tests atualizados rodando spec novo, JSON ainda legado é
   convertido nesta etapa ao que é necessário).
5. **Divisão do analitico:** extração dos 4 módulos + núcleo comum;
   testes de unificação das gêmeas.
6. **Eliminação:** deletar `consulta.py`, `adaptador_legado.py`,
   `tests/test_adaptador_legado.py`; reescrever
   `obter_tool_definition_srag` sobre `QuerySpec.model_json_schema()`;
   converter `data/perguntas_ouro_dados.json` p/ `spec_esperada`;
   atualizar `docs/archive/2026-11/FATIA2_CONTRATO.md`.

## O que fica para o implementador

- Assinatura exata do `_executar_analitico_interno` e alocação de
  parâmetros (pipeline, sessão, histórico).
- Se `extrasor_slots` e `resolvedor` se fundem num módulo só quando a
  extração revelar que `_extrair_slots_fechados` só serve ao `resolvedor`.
- Nome final dos módulos da kernel (sugestão: `vocabulario.py`,
  `sql_fragmentos.py`, `db_utils.py` — podem ser renomeados se obvios).
- Como serializar o campo `consulta` no envelope a partir do `QuerySpec`
  sem reapresentar o objeto v0.1 (aplicativo no construtor determinístico
  para recriar o shape atual de filtros/dimensões à partir do spec).
- Detalhes do `obter_tool_definition_srag` novo semântico à API.

## Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Bairro inexistente aceito e vira 0 casos silencioso | Fail-closed no kernel desde o estágio 2; testes de regressão portados de `Filtros._valida_bairros` |
| Rótulos/motivos no cartão degradados | Estágio 3 introduz `definicao_de_medida` e motivo taxonomizado; testes de envelope; 30 perguntas-ouro verificam prosa |
| Merge dialógico quebrado por colisão filtro↔medida | `ContextoAtivo` permanece em vocabulário; spec materializado só no fim do turno |
| Avisos de anos de borda mudam (2020/2026 sempre incompletos) | Já é a regra do motor genérico; comportamento novo documentado como correção |
| Ciclos de import entre kernel/sql/executor/claims_guard | Ordem de extração: kernel → sql → db; claims_guard e executor passam a depender só da kernel |
| `construir_fact_pack` quebra com o novo envelope | Shape `resultado["consulta"]` preservado; test_claims_guard roda em cada estágio |
