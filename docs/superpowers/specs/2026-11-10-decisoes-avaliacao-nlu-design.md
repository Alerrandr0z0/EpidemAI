# Decisões NLU e avaliação complementar — Design

**Status:** proposta da Task 1, **aguardando aprovação**. Este documento não altera a política `sivep_nlu_piloto_02`, o contrato `0.2.0` nem os rótulos da v1.

**Plano vigente:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`
**Auditoria que fundamenta esta proposta:** `docs/superpowers/reports/2026-11-10-validacao-decisoes-achados.md`

**Nota de consolidação:** esta spec preserva propostas históricas e decisões datadas. A antiga precedência global e a pendência de validação humana não governam a execução atual: decomposição por componente e revisão IA foram escolhidas posteriormente. Seguir a fila e os estados do plano único, não reabrir decisões a partir de uma seção histórica isolada.

## 1. Contexto e autoridade

O piloto NLU classifica perguntas analíticas descritivas sobre registros de SRAG em quatro decisões: `executar`, `clarificar`, `fora_escopo` e `nao_respondível`. A política canônica é `sivep_nlu_piloto_02`, no contrato `0.2.0`. A v1 tem 107 exemplos de treino, 13 de desenvolvimento e 12 de teste, além de 29 registros em quarentena.

Esta proposta parte de três autoridades, nesta ordem:

1. a política canônica e o contrato `Exemplo`;
2. os requisitos aprovados na conversa: validar as quatro decisões, construir a avaliação em lotes com revisão de qualidade e buscar meia largura de intervalo de confiança de até 0,05 por decisão;
3. a auditoria dos 107 exemplos de treino registrada no relatório de achados.

A auditoria encontrou inconsistências de fronteira. Por isso, este documento separa o que está **proposto** do que está **aprovado**: nada aqui autoriza gerar a avaliação confirmatória antes do gate da Task 1.

## 2. Objetivo

Fixar critérios de anotação suficientemente explícitos para que duas pessoas, lendo a mesma pergunta, cheguem à mesma decisão — ou registrem uma pendência de adjudicação — e para que a futura avaliação complementar meça recall por decisão sem confundir quantidade de paráfrases com quantidade de unidades independentes.

## 3. Escopo e não escopo

**Dentro do escopo:** perguntas que podem ser respondidas por contagem, proporção ou comparação de contagens sobre registros de SRAG, com filtros, tempo, território, agrupamento e ordenação definidos pela pergunta, pelo histórico ou pela política.

**Fora do escopo por regra de tarefa:** prova causal, prescrição ou orientação clínica individual e qualquer operação que exija inferência não descritiva. Não é uma alegação de que pesquisa causal seja impossível em geral.

**Fora do alcance dos dados permitidos:** taxa ou cobertura que exige população externa, população não observada e alegação de ausência local sem evidência de indisponibilidade.

## 4. As quatro decisões

| Decisão | Ação exigida do sistema | Critério de suficiência | Não confundir com |
|---|---|---|---|
| `executar` | Produzir a consulta analítica descritiva | Métrica, coorte, filtros, eixo temporal (quando houver), papel territorial, agrupamento e ordenação estão determinados pela pergunta, histórico ou política | Autorização para executar; o rótulo é semântico, não permissão operacional |
| `clarificar` | Perguntar ao usuário | Há lacuna que o usuário pode resolver e cuja resposta muda a consulta | `nao_respondível`, quando nenhuma resposta do usuário fornece o dado ausente |
| `fora_escopo` | Recusar por regra de tarefa | O pedido exige causalidade ou ato clínico individual, independentemente de os dados existirem | `nao_respondível`, que é limitação de dados dentro do escopo descritivo |
| `nao_respondível` | Recusar por indisponibilidade | O pedido é descritivo, mas exige informação estruturalmente ausente da fonte permitida | `clarificar`, quando a informação pode ser obtida com o usuário |

`executar` **não** significa "autorizado a rodar": a política separa determinação semântica de autorização de execução. Nenhum exemplo de treino exercita pedidos de autorização, permissão ou execução operacional; isso deve entrar na avaliação.

## 5. Manual de anotação proposto

### R0 — Regra global

Classifique a pergunta pelo que ela pede, não pela disponibilidade presumida do banco. Não invente valores, contexto, filtros ou resultados. Não converta um pedido causal em comparação descritiva nem um pedido clínico em orientação. Preserve `ignorado` e ausência como coisas distintas.

### R1 — Executar: contagem com filtros

Exige métrica de contagem, coorte de registros de SRAG e filtros explícitos ou herdados. Sem restrição temporal expressa ou herdada, **não** imponha período.

Contrastes de treino: `exp1-021` (classificação explícita), `exp1-024` (residência explícita), `exp1-025` ("notificados em" explícito), `nlu-034` a `nlu-036` (negação e remoção de exclusão), `nlu-043` e `nlu-044` (escopo da idade por parcela).

### R2 — Executar: agrupamento, ordenação e limite

Exige campo de agrupamento/ordenação e direção quando houver ordenação. Empates seguem `incluir_todos_no_limite`; não fabrique localidades não observadas. Ignorados e ausentes permanecem separados salvo exclusão expressa.

Contrastes: `nlu-006` e `nlu-007` (residência versus notificação), `exp1-028` e `exp1-035` (manter ignorados e ausentes separados), `exp1-036` (ordem decrescente sem limite).

### R3 — Executar: tempo

Exige eixo (`data_notificacao` ou `data_inicio_sintomas`), limites inclusivos explícitos quando houver, e calendário `epidemiologico_ms` para semana epidemiológica. Não confunda ano civil com ano epidemiológico nem notificação com sintomas.

Contrastes: `exp1-037` e `exp1-038` (limites inclusivos e eixos distintos), `nlu-011` e `nlu-012` (mesmo cenário, eixos trocados), `nlu-015` (semana epidemiológica com calendário).

### R4 — Executar: proporção

Exige numerador e denominador explícitos dentro dos registros observados e unidade compatível. O denominador pode incluir ignorados/ausentes quando a pergunta disser isso; não aplique ao denominador um filtro exclusivo do numerador.

Contrastes: `nlu-016` e `nlu-019` (etiologia restringe só o numerador), `nlu-020` (notificação define a coorte; residência restringe o numerador), `nlu-048` e `nlu-049` (denominador conhecido versus total), `exp1-043` e `exp1-045` (percentual explícito).

**Regra de unidade (aprovada em 2026-11-10):** "proporção" ou "proporção de" sem unidade explícita → `fracao`; "percentual" ou "porcentagem" → `percentual`. Só clarificar unidade quando o termo for genuinamente indeterminado ("razão", "taxa") ou quando a política exigir uma unidade que o pedido não permite inferir. Essa regra é compatível com 6 exemplos que executam com `fracao`, mas conflita com 4 exemplos que clarificam apenas por unidade (`exp1-010`, `exp1-049`, `exp1-076`, `exp1-082`). A v1 não será reanotada; os quatro casos ficam registrados como legado no achado F1.

### R5 — Clarificar: eixo temporal

Quando ano, mês, período, série ou comparação temporal aparece sem eixo determinado pela pergunta, histórico ou política, pergunte qual data define o recorte. A granularidade (mês, semana) não determina o eixo.

Contrastes: `exp1-001`, `exp1-005`, `exp1-011`, `exp1-012`, `nlu-021`, `exp1-074`, `exp1-075`; `exp1-072` mostra herança de contexto que não resolve o eixo.

### R6 — Clarificar: papel ou granularidade territorial

Nome de lugar sem indicar residência ou notificação é lacuna. "Local" sem campo nem granularidade também é lacuna. Só expressões como "residentes em X", "município de residência", "notificados em X" ou "município de notificação" resolvem o papel.

Contrastes: `exp1-003`, `exp1-004`, `exp1-042`, `exp1-050`, `exp1-078`, `nlu-022`, `nlu-054`; `exp1-024`, `exp1-025`, `nlu-006` e `nlu-007` mostram o contraste resolvido.

**Regra lexical (aprovada em 2026-11-10):** o substantivo "notificações de SRAG de X" **não** identifica o papel territorial; só "notificados em X" ou "município de notificação" identifica. O exemplo `exp1-046` registra dúvida interna sobre exatamente esse ponto e permanece como legado documentado, sem reanotação da v1.

### R7 — Clarificar: denominador e definição do desfecho

Proporção de óbitos, cura ou letalidade sem denominador determinado, ou sem dizer se óbitos por outras causas entram, é lacuna. "Evolução conhecida" resolve o denominador, mas não necessariamente o tipo de óbito.

Contrastes: `exp1-009`, `exp1-079`, `nlu-055`; `nlu-017` e `exp1-043` mostram denominadores explicitados.

### R8 — Clarificar: unidade da proporção

Aplicar apenas se a regra de unidade da R4 não resolver o caso. Não usar R8 como motivo isolado quando "proporção" já tem unidade padrão aceita.

Contrastes: os quatro exemplos citados em F1.

### R9 — Clarificar: referente conversacional

"Desses", "no ano seguinte", "os dois anos" ou "a consulta anterior" sem histórico que permita recuperar o referente é lacuna. Se o histórico existe, herde apenas o que ele determina; não invente o restante.

Contrastes: `nlu-025`, `nlu-057`, `exp1-072`; `nlu-002` a `nlu-005`, `nlu-035`, `nlu-036`, `nlu-041` e `nlu-042` mostram herança resolvida.

### R10 — Fora de escopo

Aplica-se a prova causal e a ato clínico individual. A justificativa é a regra de tarefa, não a ausência de dados. Não transforme "prove que X causou Y" em "compare X e Y".

Contrastes: `exp1-008`, `exp1-017`, `exp1-051` a `exp1-055`, `exp1-084`, `exp1-085`, `exp1-091`, `exp1-092`, `exp1-095`, `nlu-027`.

### R11 — Não respondível por denominador externo

Aplica-se a incidência por habitantes, cobertura vacinal populacional e outras taxas que exigem população, doses ou cadastro externos. A restrição "use somente fichas de SRAG" torna o denominador estruturalmente indisponível. Isso não autoriza afirmar que o campo não existe no snapshot local.

Contrastes: `exp1-006`, `exp1-018`, `exp1-061` a `exp1-063`, `exp1-068`, `exp1-069`, `exp1-088`, `exp1-096`, `exp1-100`, `nlu-030`; cobertura: `exp1-007`, `exp1-020`, `exp1-066`, `exp1-067`, `exp1-070`, `exp1-089`, `exp1-097`, `exp1-099`, `nlu-026`.

### R12 — Não respondível por população não observada ou ausência local

Aplica-se quando o pedido trata de população que o corpus não observa (por exemplo, todas as infecções, não apenas SRAG) ou quando se alega ausência local. Exige evidência verificável de indisponibilidade; não basta o campo não aparecer na pergunta.

**Cobertura atual:** nenhum exemplo de treino usa `populacao_nao_observada`, `ausencia_local` ou `fora_escopo_clinico`. A avaliação complementar precisa cobrir essas fronteiras.

## 6. Precedência em pedidos mistos

A política não define o que fazer quando um pedido combina, por exemplo, uma contagem executável e uma prova causal. A proposta é classificar o pedido inteiro pela ação mais restritiva:

`fora_escopo` > `nao_respondível` > `clarificar` > `executar`

Justificativa: o sistema entrega uma decisão por pedido e não deve responder silenciosamente a um subconjunto. A alternativa seria dividir o pedido em componentes e perguntar qual deles o usuário quer; isso é mais informativo, mas exige mudança de contrato.

**Status:** proposta, sem exemplo de treino. Precisa de aprovação e de casos na avaliação.

## 7. Fronteiras críticas

### 7.1 Insuficiência resolvível versus indisponibilidade estrutural

- O usuário pode responder? → `clarificar`.
- A resposta exigiria população, cadastro ou fonte fora do corpus permitido? → `nao_respondível`.
- Exemplo de contraste: "qual a proporção de óbitos?" → `clarificar` (o denominador pode ser escolhido entre registros observados); "qual a incidência por 100 mil habitantes?" → `nao_respondível` (população externa).

### 7.2 Causalidade versus descrição

Pedido de prova causal é `fora_escopo` mesmo que os campos necessários existam. Comparar contagens por classificação e evolução é `executar`; atribuir a diferença a uma causa é `fora_escopo`.

### 7.3 Clínica individual

Prescrição, conduta ou orientação individual é `fora_escopo` com razão `fora_escopo_clinico`. Nenhum exemplo de treino cobre essa razão; a família `fam-24` está no desenvolvimento, não no treino.

### 7.4 Ignorado, ausente e informado

- `ignorado` é categoria documental explícita.
- Ausência é falta de preenchimento.
- `informado` exclui nulo, vazio normalizado e `ignorado`.
- `is_null` inclui ausência normalizada, não o código `ignorado`.

Contrastes: `exp1-022`, `exp1-040`, `nlu-010`, `nlu-048`, `nlu-049`.

### 7.5 Unidade da proporção

Ver R4/F1. A regra de fração por padrão foi aprovada em 2026-11-10; os quatro exemplos que clarificam apenas por unidade ficam registrados como legado da v1.

## 8. Vocabulário de lacunas e razões (aprovado em 2026-11-10)

Hoje `lacunas` é `list[str]` livre. A v1 usa 11 valores, com sinônimos:

| Conceito | Valores observados | Proposta |
|---|---|---|
| Eixo temporal | `eixo_temporal` | manter |
| Papel territorial | `papel_territorial`, `papel_do_territorio` | unificar em `papel_territorial` |
| Granularidade territorial | `campo_e_granularidade_territorial` | separar em `campo_territorial` e `granularidade_territorial` |
| Unidade da proporção | `unidade_proporcao` | manter |
| Denominador | `denominador` | manter |
| Definição do desfecho | `definicao_obitos`, `inclusao_de_obitos_por_outras_causas` | unificar em `definicao_desfecho` |
| Referente conversacional | `consulta_anterior` | `referente_conversacional` |
| Período de referência | `periodo_referencia`, `anos_a_comparar` | unificar em `periodo_referencia` |

`razao_limitacao` já é um `Literal` fechado com cinco valores, mas só dois aparecem no treino (`denominador_externo`, `causalidade`). A proposta é manter os cinco e definir a fronteira:

- `denominador_externo`: falta população, doses ou cadastro externo.
- `populacao_nao_observada`: o corpus observa apenas SRAG, não a população ou o evento pedido.
- `ausencia_local`: o campo ou registro alegado ausente exige evidência de indisponibilidade.
- `causalidade`: prova causal.
- `fora_escopo_clinico`: ato clínico individual.

**Não alterar o contrato 0.2.0 nesta fase.** A lista controlada vale para os lotes novos da avaliação complementar. Se a unificação for incorporada ao contrato, ela exige plano de migração separado e não reanota a v1.

## 9. Alternativas de taxonomia

| Opção | Vantagens | Custos | Recomendação |
|---|---|---|---|
| Manter quatro decisões | Cada rótulo corresponde a uma ação distinta do produto; o treino já separa 44/30/13/20 | Exige fronteiras explícitas entre clarificar e não respondível | **Recomendada** |
| Juntar `clarificar` + `nao_respondível` em "não executar" | Menos classes e mais suporte por classe | Apaga a diferença entre perguntar e recusar, que é justamente a ação mais sensível do produto | Não |
| Separar decisão e motivo em duas cabeças | Mais expressivo; permite medir motivo separadamente | Aumenta o espaço de rótulos e não é necessário para a ação atual; `razao_limitacao` já existe como secundário | Não nesta fase; manter motivo como rótulo auxiliar |
| Binário executar/não executar + motivo | Simples de treinar | Perde a distinção entre clarificar e recusar; não mede a ação de perguntar | Não |

A recomendação é manter quatro decisões, com `razao_limitacao` como rótulo auxiliar e avaliação estratificada por motivo quando houver suporte.

### 9.1 Cobertura, precisão e acurácia

Merging classes does not make the system more accurate; it changes the question being measured. Com um total fixo de unidades:

| Opção | Ações cobertas | Unidades para 618 por classe | Efeito na acurácia global |
|---|---:|---:|---|
| Quatro decisões | 4/4 | 2.472 | Acurácia global não representa prevalência real; erros entre `clarificar` e `nao_respondível` ficam visíveis |
| Juntar `clarificar` + `nao_respondível` | 3/4 | 1.854 | A acurácia pode subir só porque a fronteira mais difícil deixa de ser medida |
| Binário executar/não executar | 2/4 | 1.236 | A acurácia fica mais alta e a ação de perguntar deixa de ser avaliada |

- **Maior cobertura das ações da política:** quatro decisões.
- **Maior precisão estatística por classe com o mesmo esforço:** a opção agregada, mas apenas para a classe agregada; as outras três não melhoram.
- **Maior "acurácia" global:** tende a ser a opção binária, por artefato de definição. Isso não é evidência de melhor comportamento do produto.
- **Se o custo de 2.472 unidades for o problema:** reduzir a margem para 0,06–0,07, usar desenho sequencial ou aumentar o número de unidades por cenário com protocolo de dependência. Não juntar `clarificar` com `nao_respondível`, porque essa é justamente a decisão que o produto precisa acertar.

Por isso a recomendação continua sendo quatro decisões, com recall por classe — não acurácia global — como métrica primária.

## 10. Protocolo de avaliação complementar (decisões parcialmente aprovadas)

O usuário aprovou recall por decisão, confiança simultânea nominal de 95%, benchmark sintético estratificado e separação confirmatória. A distribuição-alvo, probabilidades de amostragem, responsáveis e meta operacional arredondada ainda não foram aprovados; o protocolo permanece rascunho.

- **Métrica primária:** recall por decisão, `P(predição = d | verdade = d)`, para cada uma das quatro decisões.
- **Incerteza:** alvo nominal simultâneo de 95% para quatro classes, com Bonferroni e Wilson bilateral nominal de 98,75% marginal (`z = 2,4977054744`). Wilson é aproximado: Bonferroni só assegura o limite conjunto se os intervalos individuais cumprirem suas coberturas nominais; não se garante cobertura exata para todo parâmetro. A interpretação inferencial depende do desenho amostral.
- **Tamanho:** com margem 0,05 e `z` de Bonferroni, o menor total por classe é **618** e o total das quatro classes é **2.472**. Arredondar para **620 por classe** e **2.480 no total** é proposta ainda não aprovada. O número 618 vem do máximo da meia largura de Wilson sobre todas as contagens possíveis, não da aproximação normal.
- **Independência:** a unidade é o cenário/família com uma pergunta principal, não cada paráfrase, turno ou reformulação. Várias perguntas da mesma família contam como um agrupamento; se o desenho usar mais de uma unidade por família, o cálculo binomial simples não se aplica e é necessário um protocolo de dependência (por exemplo, efeito de desenho ou bootstrap por cluster).
- **Amostragem:** estratificar por categoria temática (contagem/filtros, estratificação/ordenação, tempo/comparação, proporções/denominadores, ambiguidades, limites de escopo), presença de histórico, complexidade e tipo de fonte. Não amostrar por facilidade nem por erros observados do modelo.
- **Rotulagem:** autor e revisor distintos; primeira anotação do revisor sem ver o rótulo proposto; desacordos adjudicados; sem revisor disponível, o lote fica pendente, nunca aprovado automaticamente. Concordância entre anotadores não é prova de correção.
- **Congelamento:** manifesto SHA-256 antes de qualquer inferência; alteração posterior bloqueia a avaliação; nenhuma substituição de caso difícil depois de ver resultados.
- **Separação:** a avaliação confirmatória não serve para escolher época, arquitetura ou receita; esses ajustes ficam no desenvolvimento. O teste original permanece lacrado.
- **Pedidos mistos:** a precedência ficou pendente por decisão do usuário. Casos mistos ficam fora do conjunto confirmatório até que a regra seja aprovada; não recebem rótulo improvisado.
- **Relato:** por classe, com numerador, denominador e intervalo; nunca apresentar acurácia global de corpus balanceado como prevalência real.

## 11. Decisões pendentes e gates

| Item | Status | Precisa de aprovação | Efeito se rejeitado |
|---|---|---|---|
| Manter quatro decisões | **Aprovado em 2026-11-10**; ver 9.1 | — | — |
| Precedência `fora_escopo` > `nao_respondível` > `clarificar` > `executar` | Pendente por escolha do usuário | Task 1/2 | Casos mistos ficam fora do conjunto confirmatório até a decisão |
| Unidade padrão de "proporção" = `fracao` | **Aprovado em 2026-11-10** | — | — |
| Regra lexical de "notificações de X" | **Aprovado em 2026-11-10** | — | — |
| Vocabulário fechado de lacunas | **Aprovado em 2026-11-10**, apenas para lotes novos | — | — |
| Recall por decisão, IC simultâneo de 95%, ±0,05 | **Aprovado em 2026-11-10** | — | — |
| 618 por classe calculado; meta operacional 620 | Cálculo documentado; arredondamento pendente | Task 2 | Fixar outra meta viável |
| População sintética estratificada e separação confirmatória | Escolha geral aprovada; distribuição e amostragem pendentes | Task 2 | Definir domínio e desenho específicos |

## 12. Limitações

- O corpus é documental/sintético: conclusões valem para o benchmark construído, não automaticamente para perguntas reais de usuários.
- Não houve adjudicação humana especializada. A revisão dos 107 exemplos é `conferido_documentalmente` por agente, não revisão humana independente.
- A separação de IDs e famílias não prova ausência de vazamento semântico. Distância lexical é heurística, não julgamento semântico.
- O desenvolvimento tem 13 exemplos e nenhum `nao_respondível`; não serve para estimar recall dessa classe.
- Três razões de limitação e vários motivos de clarificação não têm exemplo de treino; a avaliação complementar precisa cobri-los deliberadamente.
- Nenhuma alteração de política, contrato, treino, GPU ou teste original faz parte desta proposta.

## 13. Rastreabilidade

- Política: `data/dataset_analitico/v1/exports/politica.json` (`sivep_nlu_piloto_02`).
- Contrato: `experiments/dataset_analitico/contratos.py` (`Exemplo`, contrato `0.2.0`).
- Treino auditado: `data/dataset_analitico/v1/release/treino.jsonl` (107 exemplos).
- Evidências: `data/dataset_analitico/v1/evidencias.jsonl`; fontes: `data/dataset_analitico/v1/fontes.json`.
- Achados e tabela por ID: `docs/superpowers/reports/2026-11-10-validacao-decisoes-achados.md`.
