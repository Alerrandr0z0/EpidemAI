# Design: Refatoração do `analitico.py` com Migração para o Executor Genérico

**Data:** 2026-10-29
**Branch alvo:** `feat/agente-conversacional-contextual`

## Intenção e o porquê

`analitico.py` (938 linhas) acumula seis responsabilidades distintas e contém
duas funções públicas gêmeas (~80% de código duplicado). Além disso, produção
executa pelo compilador legado (`executar_consulta_local`) enquanto o executor
genérico (`executor_generico`) — já validado por testes e com correções P0 de
idade, território e tempo — nunca recebe tráfego real. Os dois executores
divergem silenciosamente na avaliação de avisos de anos incompletos.

Esta refatoração divide o módulo em responsabilidades únicas, unifica as duas
funções gêmeas num único núcleo orquestrador e **migra a produção para o
executor genérico**, de modo que produção e testes exercitem o mesmo caminho.

## Objetivos

- Dividir `analitico.py` em módulos planos de responsabilidade única.
- Unificar `processar_requisicao_analitica` e `responder_analitico_stream`
  num núcleo comum (`_executar_analitico_interno`), com as duas funções
  públicas como empacotadores finais.
- Migração do caminho de execução: `analitico` → `adaptador_legado` →
  `executor_generico` (via `QuerySpec`).
- Manter a API pública existente: mesmas rotas da `api.py`, mesmos formatos
  de envelope JSON e SSE, sem alteração de contrato externo.
- 444 testes passando ao final de cada etapa (nenhuma regressão).

## Não-objetivos

- Restruturação de `consulta.py` (Fase 2, virá depois).
- Criação de subpacotes (`nlp/`, `formatacao/`) — projeto usa módulos planos.
- Mudança de comportamento visível além do que migração do executor implica
  (avisos de anos incompletos passam a seguir a regra do executor genérico:
  2020 e 2026 sempre marcados como incompletos).
- Mudanças em `api.py` além dos imports, se necessário.

## Anti-objetivos (o que tornaria isso um fracasso)

- Quebrar qualquer um dos 30 testes-ouro (`data/perguntas_ouro_dados.json`).
- Dividir o módulo e deixar as duas funções públicas continuando duplicadas.
- Migração "pela metade": produção executando por um path e telemetria/cartão
  lendo de outro.

## Restrições

- Suíte atual: 444 testes (`PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`).
- 30 testes-ouro em `test_consulta_dados.py` consultam DB real via
  `executar_consulta_local` — continuam inequivocamente verdes.
- `DublePipeline` nos testes de API (`test_api_analitico.py`) deve continuar
  funcionando: os pontos de injeção de pipeline precisam ser preservados nos
  módulos que carregarem orquestração.
- Divergência conhecida de avisos temporais: `adaptador_legado` chama
  `_avaliar_avisos_temporais` do legado e `executor_generico` tem
  `_avaliar_avisos_temporais_spec` com regra de `{2020, 2026}`. Na migração,
  os avisos passam a vir do executor genérico; os testes de paridade
  (`test_adaptador_legado.py`) são a válvula de segurança.

## Abordagens consideradas

**1. Estrutura: módulos planos irmãos vs. subpacote `analitico/`**
- *Subpacote* agruparia tudo com `__init__.py` re-exportando, mas cria uma
  exceção nova no estilo do projeto (que usa módulos planos) e adiciona
  cerimônia.
- *Planos (escolhido):* módulos irmãos no mesmo nível, sem pacote novo.
  Menos arquivos implícitos, coerente com o repositório.

**2. Migração do executor: agora vs. depois**
- *Depois* manteria o legado em produção e empurraria a decisão; o path
  genérico continuaria "só de teste" e a divergência de avisos persistiria.
- *Agora (escolhido):* cada módulo novo já nasce consumindo o executor
  certo; suíte de paridade garante equivalência numérica.

**3. Ordem: dividir primeiro vs. migrar primeiro**
- *Dividir primeiro* migraria 938 linhas intactas e espalharia o legado por
  TODOS os módulos novos, duplicando o trabalho depois.
- *Migrar primeiro (escolhido):* o módulo encolhe/limpa o acoplamento com
  `consulta.py` antes da divisão; os módulos extraídos já nascem apontando
  ao executor genérico. Cada etapa validada pela suíte.

## Partes de "como" já decididas

- **Sequência interna:** (1) trocar o caminho de execução dentro do
  `analitico.py` atual → (2) extrair módulos planos → (3) unificar as duas
  funções gêmeas no núcleo comum.
- **Módulos alvo (extraídos de `analitico.py`):**

| Módulo novo | Conteúdo (hoje em `analitico.py`) |
|---|---|
| `extrasor_slots.py` | `_norm`, `MESES_MAP`, `_extrair_slots_fechados` (NLP/slots) |
| `resolvedor.py` | `resolver_consulta_analitica`, `dividir_oracoes` (intenção → `Consulta`) |
| `cartao.py` | `formatar_cartao_analitico` + uso de `NOMES_CLASSI_FIN` |
| `sintetizador.py` | `_gerar_fallback_determinista`, `_montar_prompt_sintese`, `_gerar_sintese_com_guard`, `_compor_resposta_analitica` |
| `analitico.py` (encolhido) | `processar_requisicao_analitica`, `responder_analitico_stream`, `_resolver_sentencas`, `_obter_msg_filtros_nao_suportados`, `_obter_motivo_msg_fora_de_escopo`, núcleo comum `_*_interno` |

- **Caminho de execução pós-refatoração:**
  `analitico` → `executar_consulta_via_query_spec` (`adaptador_legado`) →
  `executor_generico`. `executar_consulta_local` não é mais chamado por
  produção (continua vivo para o legado/testes da Fase 2).
- **Nomenclatura:** manter nomes públicos existentes exatamente
  (`processar_requisicao_analitica`, `responder_analitico_stream`,
  `formatar_cartao_analitico`, `resolver_consulta_analitica`), para que
  `api.py` e testes não precisem de mudança semântica.
- **Compatibilidade de imports pós-divisão (verificado pelo builder-check):**
  - `estado_conversacional.py:13` importa de `epidemai.analitico` os nomes
    `_norm`, `dividir_oracoes`, `obter_classificador_semantico`,
    `resolver_consulta_analitica` — `analitico.py` encolhido mantém
    re-exports desses nomes (ou o import é atualizado, decisão do
    implementador, desde que não haja mudança de comportamento).
  - `api.py` mantém a linha `from .analitico import
    processar_requisicao_analitica, responder_analitico_stream` — o teste
    `test_api_analitico.py:274` monkeypatcha esses nomes dentro do namespace
    do `api`.
  - `analitico.py:584` tem import lazy de `estado_conversacional`
    (`resolver_turno_com_historico` dentro de `_resolver_sentencas`) que
    quebra o ciclo `estado_conversacional ↔ analitico` — o padrão lazy é
    preservado no núcleo.
  - Testes que importam nomes privados (`test_fallback_analitico.py`:
    `_gerar_fallback_determinista`, `_montar_prompt_sintese`,
    `_extrair_slots_fechados`) podem ter os imports atualizados para os
    módulos novos; testes de contrato/API não mudam.
- **Injeção de pipeline:** a injeção vive inteira em `api.py`
  (`Depends(exige_indice)` + kwarg `cliente_llm`); os módulos extraídos não
  precisam de hook de injeção.
- **Envelope do adaptador (verificado):**
  `executar_consulta_via_query_spec(consulta, db_path, *,
  suprimir_territorial=True, hoje=None, agora=None)` é drop-in no lugar de
  `executar_consulta_local(consulta, db_path, suprimir_territorial=...)`;
  o resultado fornece todas as chaves que `formatar_cartao_analitico` lê
  (`metrica`, `metadados`, `snapshot_*`, `avisos`, `serie`, `valor`,
  `numerador`, `denominador`, `motivo`, `consulta`).
- **Ordem de extração:** slots → resolvedor → cartão → sintetizador →
  núcleo (é a ordem real de dependência; sem ciclos).

## O que fica para o implementador (o construtor decide)

- Assinatura exata do núcleo comum (`_executar_analitico_interno`) e onde
  aloca os parâmetros (pipeline, sessão, histórico).
- Se `extrasor_slots` e `resolvedor` devem se fundir num módulo só caso a
  extração revele que `_extrair_slots_fechados` só serve ao `resolvedor`.
- Casos de teste novos se necessário: pelo menos um teste de unificação das
  funções gêmeas (mesma entrada → mesmo resultado, formatos diferentes) e um
  guard de paridade dos 30 testes-ouro passando via novo caminho.
- Empacotamento de erros: manter motivos e códigos idênticos ao atual.

## Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Migração muda avisos de anos incompletos em produção | Suíte de paridade `test_adaptador_legado.py` + revisão dos 30 testes-ouro; comportamento novo é considerado correção |
| `DublePipeline` quebra nos testes de API | Preservar pontos de injeção do pipeline; rodar `test_api_analitico.py` isoladamente a cada etapa |
| Funções gêmeas divergem em detalhe SSE vs JSON | Teste novo comparando os empacotadores com mesma entrada |
| `estado_conversacional` importa nomes de `analitico` (incl. privados) | Re-exports mantidos em `analitico.py` encolhido; import lazy de `analitico.py:584` preservado |
| `api.py` monkeypatch nos testes aponta para nomes importados em `api` | Linha de import em `api.py` inalterada |
| Metadados novos (`spec`/`query_spec`) vazam em `resultado_consulta` do payload `/perguntar` | Aceito como parte da migração; verificar que não quebram serialização |
