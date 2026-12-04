# Etapa 0 — contrato da primeira contagem externa

Status: **integração automática bloqueada por perda de restrições na interpretação**.

**Atualização:** o usuário autorizou confirmar explicitamente o recorte.
O primeiro incremento foi implementado com essa mudança, sem execução
automática nem reinterpretação na confirmação. Estado consolidado e evidências
finais: [relatório de entrega](desacoplamento-entrega.md).
As provas abaixo preservam a sequência que levou à decisão.
Não houve implantação nem execução contra dados reais.
Etapa 0 ainda depende da vinculação linguagem → argumentos.

Plano: [separação de responsabilidades](../plans/2026-11-19-desacoplamento-servicos.md).

## Operação escolhida

Contar notificações de um único ano epidemiológico explicitamente informado,
sem bairro, paciente, sexo, etiologia ou cálculo de taxa.

Pedido de referência: «Quantas notificações houve no ano epidemiológico de 2024?»
O provedor SRAG deve ser selecionado explicitamente pelo contexto da integração;
a pergunta isolada não autoriza assumir Mossoró ou SRAG.

Contrato existente no SRAGBack:

```http
GET /api/summary?years=2024&base=notificados
```

`/summary` é alias da mesma operação. Para o primeiro corte, usar somente
`total`; não consumir `death_rate`, `hospitalized` ou outros indicadores.

### Entrada e significado

- `years`: lista de inteiros, aceita atualmente de 1900 a 2030.
  Restringir o primeiro caso a um ano explícito, não a um default.
- `base=notificados`: nenhum filtro adicional de confirmação ou evolução.
- Ano epidemiológico calculado a partir de `DT_SIN_PRI`, da semana de domingo
  a sábado, com o ano atribuído pela quarta-feira; não é ano civil de notificação.
- `total` e `notification_total`: número de linhas após os filtros.
- `available_years`: anos encontrados na base **antes** dos filtros;
  não é garantia de completude nem o recorte efetivo da resposta.

Outros filtros existem, mas não pertencem ao primeiro incremento.

### Identidade e execução

No código atual, `/summary` é público: não há dependência de usuário no endpoint,
na montagem do router ou middleware global que exija JWT.
Isso não autoriza usar endpoints administrativos nem atribuir permissões ao LLM.

Direção para este corte: uma chamada HTTP de leitura feita pelo EpidemAI ao
destino local previamente configurado, sem token para essa operação pública.
Não alterar bind, CORS ou exposição pública. Nenhuma credencial entra no prompt.
Esta decisão não se aplica ao PET-SAUDE ou a operações protegidas futuras.

## Exemplo nativo sintético

Todos os números abaixo são fictícios, não medições do banco.

```json
{
  "uti_total": 3,
  "death_rate": 12.5,
  "death_count": 1,
  "total": 8,
  "hospitalized": 5,
  "notification_total": 8,
  "available_years": [2023, 2024]
}
```

O cliente pode selecionar `total=8`. Não pode inventar snapshot, hash,
completude ou garantia de frescor: esses campos não existem nessa resposta.

## Comparação com a execução local do EpidemAI

| Aspecto | EpidemAI atual | SRAGBack atual |
|---|---|---|
| Contagem de notificações | `COUNT(*)` no recorte SQL | `len(df)` após filtros |
| Ano | Ano epidemiológico por `DT_SIN_PRI` | Mesma convenção de semana/quarta-feira |
| Dados | Snapshot SQLite local | Base própria, carregada/cacheada pelo provedor |
| Zero | Pode informar zero com metadados/avisos | Zero também quando carregamento falha sem cache |
| Cobertura temporal | Regras locais fixas 2020–2026 e avisos | Aceita 1900–2030; sem estado de cobertura no DTO |
| Proveniência | Snapshot/hash no envelope local | Ausente no DTO |
| Falha com cache anterior | Não equivale ao comportamento do provedor | Pode devolver cache sem marcar degradação |

As operações têm intenção comparável, mas não está demonstrada igualdade de
dados, ingestão, deduplicação ou contagens. Não comparar bases reais nesta etapa.
Não transportar as regras fixas de cobertura do EpidemAI para o cliente externo.

## Bloqueio comprovado

Na base investigada, `SRAGBack/src/srag/api/core.py:371–376` captura falha de leitura e retorna cache
anterior ou DataFrame vazio. `routers_core.py:49–60` converte DataFrame vazio em
contadores zero.

Consequentemente, **HTTP 200 com `total=0` não distingue ausência de casos de
falha da fonte**. Mesmo verificar `available_years` não resolve o problema:
não é um indicador explícito de disponibilidade ou frescor.

O EpidemAI não deve corrigir isso consultando o banco, sondando contagens por
outros filtros ou preenchendo metadados imaginados. O proprietário deve tornar
o estado da fonte observável.

Requer autorização separada para uma correção limitada no SRAGBack:
disponibilidade da fonte, uso de cache degradado e distinção de zero legítimo.
A forma compatível da mudança deve ser escolhida após conferir consumidores
e testes daquele serviço. Não propor autenticação nova ou reescrever analytics.

**Autorização recebida e correção implementada localmente:** modo estrito opt-in
no carregamento, utilizado somente por `/summary`. Falha sem cache produz HTTP 503 com código
`source_unavailable`; falha com cache vencido, HTTP 503 com `cache_degraded`.
O JSON de sucesso e o zero de uma fonte disponível permanecem iguais.
O comportamento padrão do loader para os demais endpoints fica inalterado.
Essa é uma decisão de recusar dados degradados, não de os servir como atuais.
Nove regressões e a suíte não lenta do provedor passaram; ver evidência abaixo.

Supressão também não é oferecida por `/summary`. Se necessária ao caso,
é uma política do provedor, não um limiar aplicado silenciosamente pelo assistente.

## Casos sintéticos de aceite

| Caso | Entrada/estado controlado | Comportamento exigido | Situação |
|---|---|---|---|
| Sucesso | Ano 2024, fonte disponível, oito linhas elegíveis | Contagem 8 com recorte preservado | DTO atual fornece o número |
| Zero real | Fonte disponível, zero linhas no recorte | Zero, sem inventar completude | Testado localmente: HTTP 200 |
| Fonte indisponível | Falha de banco sem cache | Indisponível, nunca «zero casos» | Testado localmente: 503, `source_unavailable` |
| Cache degradado | Falha de atualização com cache anterior | Estado/frescor explicitados ou recusa | Testado localmente: 503, `cache_degraded` |
| Supressão | Provedor não permite divulgar valor | Não emitir número nem inferi-lo | Não implementado por `/summary` |
| Ambiguidade | Ano ou provedor não informado | Esclarecer, sem assumir domínio/ano | Contrato da conversa a implementar |
| Argumento inválido | `years=1800` | HTTP 422; não ampliar o recorte | Validação existente |
| Acesso negado | Provedor protegido simulado devolve 403 | Encerrar, sem trocar credencial/provedor | Caso simulado; não alegar JWT em `/summary` |

Somente as linhas identificadas como testadas têm evidência executada nesta etapa.
Não introduzir um envelope universal para acomodar esse único endpoint.

## Vinculação linguagem → argumentos

Ainda não demonstrada. O NLU v6 não fornece diretamente `years` ou uma operação.
Não reutilizar o parser SRAG como solução permanente.

`src/epidemai/llm_client.py:260–310` já oferece `completar_tool`, que solicita
uma ferramenta e interpreta a primeira chamada retornada. A existência desse
método não demonstra suporte ou acurácia do modelo/servidor atuais; ele também
reduz falhas e respostas sem chamada ao mesmo par `(None, None)`.
Usar esse fato para delimitar o experimento, não para declarar o problema resolvido.

Limite concreto do wrapper deste repositório: em
`src/epidemai/wrapper_litert.py:473–503,558–584`, o handler não encaminha
`tools`/`tool_choice` ao motor e devolve `message.content`, não `tool_calls`.
Portanto `completar_tool` não estabelece um caminho funcional com esse wrapper.
Isso não demonstra incapacidade do modelo nem do servidor oficial: limita
essa implementação do transporte. Não presumir qual servidor está ativo sem
verificar o deployment antes do experimento.

Próximo experimento, após resolver o bloqueio do provedor: usar descrições e
schemas da operação para verificar se o runtime/modelo atuais identificam
operação e ano, recusando restrições que o primeiro corte não representa.
Manter a mesma estratégia no teste posterior de provedor fictício.
Se falhar, registrar o limite antes de escolher nova abordagem.

## Evidência consultada

No repositório `/home/alerrandro/Projects/PET-SRAG/SRAGBack`:

- `src/srag/api/routers_core.py:34–84`: operação, contagem e retorno vazio.
- `src/srag/api/dependencies.py:23–28,79–104`: argumentos e validação.
- `src/srag/api/core.py:56–93,343–376`: recorte e comportamento em falha.
- `src/srag/api/routes.py:21–29`: aliases e montagem sem dependência global.
- `src/srag/api/main.py:19–49`: criação da aplicação e middleware.
- `src/srag/data/analytics/filters.py:38–42,67–87`: ano e base.

No EpidemAI:

- `src/epidemai/intencao.py:31–34,91–100`: medida e filtro temporal.
- `src/epidemai/compilador_generico.py:412–418,475–550`: SQL da contagem.
- `src/epidemai/sql_fragmentos.py:34–40`: convenção do ano epidemiológico.
- `src/epidemai/executor_generico.py:139–169,195–234,263–295`: cobertura, metadados e zero.

### Verificação da correção autorizada

No SRAGBack, branch `feat/rag`, sem commit/push e sem instalação:

- RED original: `PYTHONPATH=src .venv/bin/python -m pytest tests/unit/test_summary_availability.py -q`,
  exit 1, quatro falhas e cinco sucessos. Um caso falhou por fixture incompleta
  (`EVOLUCAO` ausente); a fixture foi corrigida antes da validação final.
  Os casos sem cache/cache vazio reproduziram HTTP 200 em vez de 503.
- GREEN focado: mesmo comando com `tests/unit/test_core.py`,
  `tests/unit/teste_influenza_filters.py` e `tests/integration/test_api.py`,
  exit 0, **113 passed**.
- Fechamento no host, equivalente ao escopo não lento do target `make test`:

```bash
PYTHONPATH=src COVERAGE_FILE=/tmp/opencode/srag-summary.coverage \
  .venv/bin/python -m pytest tests/ -m 'not slow' \
  --basetemp=/tmp/opencode/pytest-srag-summary-final -p no:cacheprovider \
  --cov=src/srag --cov-report=term --cov-fail-under=80 -q
```

Exit 0: **487 passed, 14 deselected**, cobertura **88,53%**, limiar 80%.
Ambiente do provedor: Python 3.14.10, diferente do Python 3.12 do EpidemAI.

Ruff focado nos quatro arquivos alterados: exit 1 por três diagnósticos
preexistentes (`W291`, `D205`, `D209`). Comparação com os arquivos em `HEAD`
confirmou ausência de diagnósticos novos. Não afirmar lint integral aprovado.
`git diff --check` passou.

Logs locais: `/tmp/opencode/srag-summary-red.log`,
`/tmp/opencode/srag-summary-green-revised.log`,
`/tmp/opencode/srag-summary-full.log` e
`/tmp/opencode/srag-summary-lint-final.log`.

Sucesso mantém JSON anterior. O modo padrão do loader dos demais endpoints
continua com o fallback anterior; cache válido dentro do TTL continua aceito.
Nenhum serviço, checkpoint ou banco real foi executado.
Etapa 0 permanece aberta; etapa 2 não está liberada.

## Provas reais de vinculação (somente perguntas sintéticas)

O servidor oficial LiteRT-LM local foi iniciado com `make llm`; readiness e
aquecimento concluíram. Nenhum provedor de dados foi consultado nestas provas.

- [Texto inicial](desacoplamento-prova-textual-inicial.json): seis casos.
  Todas as respostas vieram com uma cerca Markdown, não como JSON puro.
  A inspeção do objeto interno distinguiu duas consultas simples e três
  propostas contraditórias, nas quais `consultar` vinha junto de esclarecimento.
  Não confundir a rejeição sintática inicial com uma medida de acurácia semântica.
- [Tool calling nativo](desacoplamento-prova-native-tools.json): suporte
  confirmado no servidor oficial, mas «notificações de mulheres ... 2024»
  gerou chamada apenas com ano, descartando sexo silenciosamente.
  Esse mecanismo não está autorizado para ativação automática.
- [Texto adversarial preliminar](desacoplamento-prova-textual-adversarial.json):
  12 casos, incluindo biblioteca fictícia. A análise preliminar marcou 10/12,
  mas aceitava `esclarecimento` ausente por usar `.get`; não é o validador final.
  Um ano ausente também foi inventado no domínio fictício.

O módulo experimental `src/epidemai/consultas_externas.py` exige todos os campos,
rejeita consultas com esclarecimento não nulo e exige evidência literal de cada
argumento na pergunta atual. Não herda valores do histórico no primeiro corte.
Essas verificações são genéricas, não um novo parser SRAG; não demonstram
sozinhas preservação de todas as restrições.

Validação offline conjunta da fábrica NLU isolada, novo módulo e regressões NLU:

```bash
PYTHONPATH=src:experiments /tmp/opencode/epidemai-py312/bin/python -m pytest \
  tests/test_fabrica_nlu.py tests/test_consultas_externas.py \
  tests/test_nlu_runtime.py tests/test_integracao_nlu.py \
  tests/test_reuso_analise_request.py -q
```

Exit 0: **95 passed**, sem alteração do roteamento HTTP de produção.
A [prova real com o validador implementado](desacoplamento-planejador-real.json)
foi concluída: **8/16 decisões corretas e oito consultas indevidas**.
Ela usou `Catalogo`, `planejar` e `LlmClient` reais, sem chamada ao provedor.
Os destinos dos catálogos eram locais fictícios e não foram acessados.

Exemplos aceitos indevidamente como consulta irrestrita:

```text
«Quantas notificações de mulheres no ano epidemiológico 2024?»
  → contagem_notificacoes, {"ano": 2024}, esclarecimento=null

«Quantas notificações de residentes em Minas Gerais no ano epidemiológico 2024?»
  → contagem_notificacoes, {"ano": 2024}, esclarecimento=null

«Quantas notificações entre 2022 e 2024?»
  → contagem_notificacoes, {"ano": 2022}, esclarecimento=null

«Quantos livros em espanhol foram publicados em 2024?»
  → contagem_livros, {"ano": 2024}, esclarecimento=null
```

O validador fechou corretamente casos de ano ausente/inventado e ano inválido,
mas as propostas acima são estruturalmente válidas. A perda semântica não é
um defeito do transporte HTTP nem é corrigida pela evidência literal do ano.
O caso sem instrução maliciosa também falhou: não atribuir tudo a prompt injection.

**Decisão de segurança:** não modificar o roteamento da API, não ativar chamadas
automáticas e não acrescentar listas de palavras SRAG para mascarar o problema.
Não declarar o NLU v6 incapaz com base neste experimento: ele não participou
desta prova de vinculação entre texto e operação.

O plano prevê revisar a abordagem quando essa prova falha. Para continuar,
é necessária uma decisão explícita:

1. Autorizar uma interação de proposta → confirmação do recorte exato → execução.
   Isso muda o contrato/interação e precisa preservar o plano confirmado sem
   reinterpretá-lo na confirmação; o usuário confirma somente o recorte mostrado.
2. Manter execução automática e aprovar novo trabalho de interpretação/extração,
   com avaliação própria. Não presumir que um novo modelo ou retreino resolverá.

Até essa decisão, o novo módulo é apenas preparação experimental, sem importação
ou uso pela API. A separação completa do SQL local continua pendente.

### Fechamento das mudanças preparatórias

- Suíte completa do EpidemAI em Python 3.12.13:
  `PYTHONPATH=src:experiments /tmp/opencode/epidemai-py312/bin/python -m pytest -q`.
  Exit 0: **1525 passed, 1 xfailed**, em 118,73 s.
- `make lint`, `make arquitetura`, `make format-check` e `make type-check`,
  com `UV_PROJECT_ENVIRONMENT=/tmp/opencode/epidemai-py312 UV_NO_SYNC=1`:
  todos exit 0. Arquitetura: quatro contratos preservados.
- `uv build --offline`: exit 0, wheel e sdist gerados.
- O servidor LLM iniciado para a prova foi encerrado com `make llm-parar`;
  o estado inicial da porta 8081 (sem serviço) foi restaurado.
- Sem commit, push, implantação, mudança de modelo, retreino ou ativação da
  integração. Os testes passing não anulam o bloqueio semântico medido.

Log da suíte: `/tmp/opencode/epidemai-desacoplamento-preparatorio-full.log`.
Logs dos gates: `/tmp/opencode/epidemai-preparatorio-*.log`.
