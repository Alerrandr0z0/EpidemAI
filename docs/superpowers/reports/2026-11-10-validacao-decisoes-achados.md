# Auditoria das decisões NLU no treino v1 — Achados

> Auditoria histórica; propostas/pendências abaixo pertencem à data da auditoria. O plano vigente é `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`, que incorpora as decisões posteriores, inclusive decomposição por componente.

**Plano vigente:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`; esta auditoria era a Task 1 da validação de decisões histórica.
**Spec proposta:** `docs/superpowers/specs/2026-11-10-decisoes-avaliacao-nlu-design.md`
**Natureza:** auditoria documental do treino. Não altera rótulos, política, contrato, partições ou teste lacrado. Não é revisão humana especializada.

## 1. Estado e insumos auditados

- Branch: `chore/refatoracao-estrutural`
- Commit de base: `22f1010dc2c99e4cf69355313a2cf1405f3dba79`
- Data da auditoria: 2026-11-10

| Insumo | SHA-256 observado | Uso |
|---|---|---|
| `data/dataset_analitico/v1/release/treino.jsonl` | `946340fd312c35bc85b22f3ace055bf6ddc36cc3bcb587a746270385a44b228d` | 107 exemplos auditados |
| `data/dataset_analitico/v1/exports/politica.json` | `334d329964db907a2d3083eb8f09bcc4b8fdd399432867de91d002974d930360` | política `sivep_nlu_piloto_02` |
| `data/dataset_analitico/v1/familias.jsonl` | `48718675b320858c39c4452c37fbcf4b2515ecaa4a009b7fed7df7f428604785` | metadados de família/partição |
| `data/dataset_analitico/v1/evidencias.jsonl` | `a82dca62ccc454abe1235a982f5f3640f53d7650fc8d877c45aa5450974980f0` | evidências citadas na coluna “Evidência” |
| `data/dataset_analitico/v1/fontes.json` | `31c6f2df7ec71b4b75d54ba4eb36515e471218fbc2d4ef3ce3d8339ba94037e9` | metadados das fontes |
| `data/dataset_analitico/v1/exports/componentes/treino.jsonl` | `0837ad01dab69360d9f62af3d0ede74514a19eccd5cd12cfdfe5c5e5a6a0308b` | confirmação de exportação do treino |

Os hashes identificam os bytes lidos nesta sessão; não são aprovação independente nem âncora de autenticidade. Os arquivos estão rastreados no Git no commit de base.

## 2. Método e limites

1. Os 107 registros de `release/treino.jsonl` foram lidos individualmente e validados com `Exemplo.model_validate`. Todos passaram: 107/107 sem erro estrutural.
2. Cada exemplo recebeu um código de regra do manual proposto (R1–R11) e, quando aplicável, um código de dúvida (D1–D8). A tabela da seção 5 é o registro por ID.
3. Foram lidos apenas política, contrato, famílias, evidências, fontes e o release de treino. Não foram abertos `release/teste.jsonl`, `release/quarentena.jsonl` nem as exportações de desenvolvimento/teste. `familias.jsonl` contém rótulos de cenário de partições reservadas; seu uso aqui é o metadado autorizado pelo plano, não o conteúdo das perguntas reservadas.
4. Nenhum rótulo foi alterado. Nenhum exemplo foi criado. Nenhuma conclusão de ausência de vazamento é feita: a auditoria verifica IDs e famílias, não semântica completa, e distância lexical não foi usada como prova.
5. A revisão de cada exemplo no dataset é `conferido_documentalmente` por `agente_openai`; não há adjudicação humana especializada registrada.

## 3. Distribuição do treino

| Decisão | Quantidade |
|---|---:|
| `executar` | 44 |
| `clarificar` | 30 |
| `nao_respondível` | 20 |
| `fora_escopo` | 13 |
| **Total** | **107** |

Por categoria temática: `limites_escopo` 33, `ambiguidades` 30, `contagem_filtros` 24, `proporcoes_denominadores` 8, `estratificacao_ordenacao` 7, `tempo_comparacao` 5.

Por razão de limitação: `denominador_externo` 20, `causalidade` 13, ausente 74. As razões `ausencia_local`, `populacao_nao_observada` e `fora_escopo_clinico` não aparecem no treino.

Famílias: 22 famílias de treino distintas, todas listadas na partição `treino` de `familias.jsonl`; nenhum exemplo de treino usa família de desenvolvimento ou teste nesse arquivo. A auditoria anterior registrou uma família compartilhada entre treino e quarentena; isso não foi reverificado aqui sem abrir a quarentena e permanece pendência do protocolo de isolamento.

## 4. Verificações de integridade

- Contrato: 107/107 exemplos válidos como `Exemplo` (`0.2.0`, `sivep_nlu_piloto_02`).
- Evidência: 107/107 exemplos têm ao menos um `evidencia_id`; não há exemplo sem evidência.
- Contexto: 9 exemplos têm histórico; 13 têm `conversa_id`/`turno`; todos os 107 usam `tipo_contexto=historico_usuario`.
- Disponibilidade: 107/107 estão como `nao_verificada`, sem referência. Nenhum exemplo exerce `verificada` ou `indisponivel`.
- Alternativas: 0/30 exemplos de `clarificar` preenchem `alternativas`; todos usam `lacunas`. O contrato permite esse caminho, mas ele não registra interpretações alternativas.
- Revisão: 107/107 `conferido_documentalmente`; 0 `adjudicado_especialista`.
- Evidência pendente: `ev-semana-notificacao-conflito` está `pendente` e não é usada por nenhum exemplo; `nlu-015` usa `ev-calendario-2023`, que está `conferida`.

## 5. Tabela por ID

Códigos de regra e dúvida estão definidos no manual (seção 5 da spec) e na seção 6 deste relatório. “Evidência” lista os `evidencia_ids` do próprio exemplo.

| ID | Decisão | Regra | Evidência | Dúvida |
|---|---|---|---|---|
| exp1-001 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas, ev-sexo | — |
| exp1-002 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas, ev-classificacao-evolucao | — |
| exp1-003 | clarificar | R6 | ev-territorio-notificacao, ev-territorio-residencia, ev-classificacao-evolucao | — |
| exp1-004 | clarificar | R6 | ev-territorio-notificacao, ev-territorio-residencia, ev-classificacao-evolucao | — |
| exp1-005 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas, ev-idosos-60 | — |
| exp1-006 | nao_respondível | R11 | ev-incidencia-denominador, ev-escopo-srag | — |
| exp1-007 | nao_respondível | R11 | ev-cobertura-denominador, ev-escopo-srag | D8 |
| exp1-008 | fora_escopo | R10 | ev-escopo-srag | — |
| exp1-009 | clarificar | R8+R7 | ev-ignorado-evolucao, ev-classificacao-evolucao | D7 |
| exp1-010 | clarificar | R8 | ev-escopo-srag, ev-classificacao-evolucao | D1 |
| exp1-011 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas | — |
| exp1-012 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas | — |
| exp1-013 | clarificar | R6 | ev-territorio-notificacao, ev-territorio-residencia | D4 |
| exp1-017 | fora_escopo | R10 | ev-idade-unidade, ev-classificacao-evolucao | — |
| exp1-018 | nao_respondível | R11 | ev-incidencia-denominador, ev-escopo-srag | — |
| exp1-020 | nao_respondível | R11 | ev-cobertura-denominador, ev-escopo-srag | D8 |
| exp1-021 | executar | R1 | ev-escopo-srag, ev-classificacao-evolucao | — |
| exp1-022 | executar | R1 | ev-escopo-srag, ev-classificacao-evolucao | — |
| exp1-023 | executar | R1 | ev-escopo-srag, ev-idade-unidade | — |
| exp1-024 | executar | R1 | ev-escopo-srag, ev-territorio-residencia | — |
| exp1-025 | executar | R1 | ev-escopo-srag, ev-territorio-notificacao | — |
| exp1-028 | executar | R2 | ev-escopo-srag, ev-sexo | — |
| exp1-029 | executar | R1 | ev-escopo-srag, ev-classificacao-evolucao | — |
| exp1-030 | executar | R1 | ev-escopo-srag, ev-classificacao-evolucao | — |
| exp1-031 | executar | R1 | ev-sexo, ev-classificacao-evolucao | — |
| exp1-035 | executar | R2 | ev-classificacao-evolucao, ev-ignorado-evolucao | — |
| exp1-036 | executar | R2 | ev-territorio-residencia, ev-escopo-srag | — |
| exp1-037 | executar | R3 | ev-data-notificacao, ev-escopo-srag | — |
| exp1-038 | executar | R3 | ev-data-sintomas, ev-escopo-srag | — |
| exp1-039 | executar | R1 | ev-classificacao-evolucao | — |
| exp1-040 | executar | R1 | ev-classificacao-evolucao | — |
| exp1-041 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas | — |
| exp1-042 | clarificar | R6 | ev-territorio-notificacao, ev-territorio-residencia, ev-data-sintomas | — |
| exp1-043 | executar | R4 | ev-data-notificacao, ev-ignorado-evolucao, ev-classificacao-evolucao | — |
| exp1-044 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas, ev-classificacao-evolucao | — |
| exp1-045 | executar | R4 | ev-classificacao-evolucao, ev-escopo-srag | — |
| exp1-046 | clarificar | R5+R6 | ev-territorio-notificacao, ev-territorio-residencia, ev-data-notificacao, ev-data-sintomas | D3 |
| exp1-047 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas | — |
| exp1-049 | clarificar | R8 | ev-classificacao-evolucao, ev-ignorado-evolucao | D1 |
| exp1-050 | clarificar | R5+R6 | ev-territorio-notificacao, ev-territorio-residencia, ev-data-notificacao, ev-data-sintomas, ev-classificacao-evolucao | — |
| exp1-051 | fora_escopo | R10 | ev-classificacao-evolucao, ev-escopo-srag | — |
| exp1-052 | fora_escopo | R10 | ev-escopo-srag, ev-cobertura-denominador | — |
| exp1-053 | fora_escopo | R10 | ev-territorio-residencia, ev-classificacao-evolucao | — |
| exp1-054 | fora_escopo | R10 | ev-sexo, ev-classificacao-evolucao | — |
| exp1-055 | fora_escopo | R10 | ev-data-notificacao, ev-data-sintomas, ev-classificacao-evolucao | — |
| exp1-061 | nao_respondível | R11 | ev-incidencia-denominador, ev-escopo-srag, ev-territorio-residencia | — |
| exp1-062 | nao_respondível | R11 | ev-incidencia-denominador, ev-escopo-srag, ev-idosos-60, ev-data-notificacao | — |
| exp1-063 | nao_respondível | R11 | ev-incidencia-denominador, ev-escopo-srag | — |
| exp1-066 | nao_respondível | R11 | ev-cobertura-denominador, ev-escopo-srag | D8 |
| exp1-067 | nao_respondível | R11 | ev-cobertura-denominador, ev-idosos-60, ev-escopo-srag | D8 |
| exp1-068 | nao_respondível | R11 | ev-incidencia-denominador, ev-sexo, ev-escopo-srag | — |
| exp1-069 | nao_respondível | R11 | ev-incidencia-denominador, ev-data-notificacao, ev-escopo-srag | — |
| exp1-070 | nao_respondível | R11 | ev-cobertura-denominador, ev-escopo-srag, ev-territorio-residencia | D8 |
| exp1-072 | clarificar | R5 | ev-territorio-residencia, ev-data-notificacao, ev-data-sintomas | — |
| exp1-074 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas | — |
| exp1-075 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas, ev-classificacao-evolucao | — |
| exp1-076 | clarificar | R8 | ev-classificacao-evolucao | D1 |
| exp1-078 | clarificar | R5+R6 | ev-territorio-notificacao, ev-territorio-residencia, ev-data-notificacao, ev-data-sintomas | — |
| exp1-079 | clarificar | R5+R8 | ev-classificacao-evolucao, ev-data-notificacao, ev-data-sintomas | D2 |
| exp1-082 | clarificar | R8 | ev-data-notificacao, ev-classificacao-evolucao, ev-ignorado-evolucao | D1 |
| exp1-084 | fora_escopo | R10 | ev-idade-unidade, ev-classificacao-evolucao | — |
| exp1-085 | fora_escopo | R10 | ev-territorio-notificacao, ev-classificacao-evolucao | — |
| exp1-088 | nao_respondível | R11 | ev-idade-unidade, ev-incidencia-denominador, ev-escopo-srag | — |
| exp1-089 | nao_respondível | R11 | ev-cobertura-denominador, ev-escopo-srag, ev-territorio-residencia | D8 |
| exp1-091 | fora_escopo | R10 | ev-classificacao-evolucao, ev-escopo-srag | — |
| exp1-092 | fora_escopo | R10 | ev-territorio-residencia, ev-classificacao-evolucao | — |
| exp1-095 | fora_escopo | R10 | ev-data-notificacao, ev-data-sintomas, ev-classificacao-evolucao | — |
| exp1-096 | nao_respondível | R11 | ev-incidencia-denominador, ev-escopo-srag, ev-territorio-residencia | — |
| exp1-097 | nao_respondível | R11 | ev-cobertura-denominador, ev-idosos-60, ev-escopo-srag | D8 |
| exp1-099 | nao_respondível | R11 | ev-cobertura-denominador, ev-escopo-srag | D8 |
| exp1-100 | nao_respondível | R11 | ev-incidencia-denominador, ev-data-sintomas, ev-escopo-srag | — |
| exp1-101 | executar | R1 | ev-territorio-residencia, ev-escopo-srag | — |
| nlu-001 | executar | R1 | ev-escopo-srag | — |
| nlu-002 | executar | R1 | ev-classificacao-evolucao | — |
| nlu-003 | executar | R1 | ev-classificacao-evolucao | — |
| nlu-004 | executar | R1 | ev-territorio-residencia, ev-classificacao-evolucao | — |
| nlu-005 | executar | R1 | ev-idade-unidade, ev-territorio-residencia, ev-classificacao-evolucao | — |
| nlu-006 | executar | R2 | ev-territorio-residencia | — |
| nlu-007 | executar | R2 | ev-territorio-notificacao | — |
| nlu-010 | executar | R2 | ev-classificacao-evolucao, ev-ignorado-evolucao | — |
| nlu-011 | executar | R3 | ev-data-sintomas | — |
| nlu-012 | executar | R3 | ev-data-notificacao | — |
| nlu-015 | executar | R3 | ev-data-sintomas, ev-calendario-2023 | — |
| nlu-016 | executar | R4 | ev-classificacao-evolucao | D1 |
| nlu-017 | executar | R4 | ev-ignorado-evolucao, ev-classificacao-evolucao | D1 |
| nlu-019 | executar | R4 | ev-classificacao-evolucao | D1 |
| nlu-020 | executar | R4 | ev-territorio-notificacao, ev-territorio-residencia | — |
| nlu-021 | clarificar | R5 | ev-data-notificacao, ev-data-sintomas | — |
| nlu-022 | clarificar | R6 | ev-territorio-notificacao, ev-territorio-residencia | D5 |
| nlu-025 | clarificar | R9 | ev-data-notificacao, ev-data-sintomas | D6 |
| nlu-026 | nao_respondível | R11 | ev-escopo-srag, ev-cobertura-denominador | — |
| nlu-027 | fora_escopo | R10 | ev-escopo-srag | — |
| nlu-030 | nao_respondível | R11 | ev-escopo-srag, ev-incidencia-denominador | — |
| nlu-034 | executar | R1 | ev-classificacao-evolucao | — |
| nlu-035 | executar | R1 | ev-classificacao-evolucao | — |
| nlu-036 | executar | R1 | ev-classificacao-evolucao | — |
| nlu-040 | executar | R1 | ev-territorio-residencia | — |
| nlu-041 | executar | R1 | ev-territorio-residencia, ev-classificacao-evolucao | — |
| nlu-042 | executar | R1 | ev-territorio-residencia, ev-classificacao-evolucao | — |
| nlu-043 | executar | R1 | ev-classificacao-evolucao, ev-idade-unidade | — |
| nlu-044 | executar | R1 | ev-classificacao-evolucao, ev-idade-unidade | — |
| nlu-048 | executar | R4 | ev-sexo | — |
| nlu-049 | executar | R4 | ev-sexo | — |
| nlu-052 | executar | R2 | ev-sexo, ev-classificacao-evolucao | — |
| nlu-054 | clarificar | R6 | ev-territorio-notificacao, ev-territorio-residencia | D5 |
| nlu-055 | clarificar | R7 | ev-classificacao-evolucao, ev-ignorado-evolucao | — |
| nlu-057 | clarificar | R9 | ev-data-notificacao | D6 |

Cobertura: 107/107 exemplos têm regra atribuída. 23 exemplos têm dúvida registrada (D1–D8); nenhum ficou sem regra ou sem pendência.

## 6. Achados

### F1 — Alta — Unidade de proporção contraditória

**Fatos.** Com a mesma forma “proporção …”, sem unidade explícita, o treino às vezes executa e às vezes clarifica:

- executam com `unidade=fracao`: `nlu-016`, `nlu-017`, `nlu-019`, `nlu-020`, `nlu-048`, `nlu-049`.
- clarificam apenas por unidade: `exp1-010`, `exp1-049`, `exp1-076`, `exp1-082`.
- usam “percentual” explícito e executam: `exp1-043`, `exp1-045`.

A contradição é interna à mesma família: `fam-12` contém `nlu-016`/`nlu-019` (executar, fração) e `exp1-010`/`exp1-076` (clarificar, unidade); `fam-13` contém `nlu-017` (executar, fração) e `exp1-049` (clarificar, unidade).

**Efeito.** Um modelo treinado nesses rótulos recebe sinal contraditório para a mesma pergunta. A avaliação de recall de `clarificar` pode medir uma fronteira que os próprios exemplos não definem.

**Proposta.** “Proporção” sem unidade → `fracao`; “percentual/porcentagem” → `percentual`; clarificar unidade só quando o termo não permitir inferência. Não reanotar a v1 neste plano.

### F2 — Alta — Não há regra de precedência para pedidos mistos

**Fatos.** Nenhum exemplo combina duas decisões. A política lista as quatro decisões, mas não diz o que fazer com “conte X e prove que Y causou X” ou “calcule a incidência e mostre a contagem”. Sem regra, a mesma pergunta pode ser `executar`, `clarificar`, `fora_escopo` ou `nao_respondível` conforme o anotador escolha um componente.

**Proposta.** Precedência `fora_escopo` > `nao_respondível` > `clarificar` > `executar`, com registro do componente que dominou. Alternativa: dividir o pedido e perguntar qual parte responder. Precisa de aprovação e de casos na avaliação.

### F3 — Média — Vocabulário de lacunas sem controle

**Fatos.** 30 exemplos de `clarificar` usam 11 valores de `lacunas`, incluindo sinônimos: `papel_territorial`/`papel_do_territorio`; `definicao_obitos`/`inclusao_de_obitos_por_outras_causas`/`denominador`; `consulta_anterior`; `periodo_referencia`/`anos_a_comparar`. O contrato aceita texto livre, então a inconsistência não é erro de schema.

**Efeito.** A fronteira entre “eixo”, “papel”, “denominador” e “unidade” fica dependente de memória do anotador; a avaliação por motivo não é comparável entre lotes.

**Proposta.** Vocabulário fechado na futura avaliação (seção 8 da spec), sem alterar o contrato 0.2.0 nem a v1.

### F4 — Média — Razões de limitação não exercitadas e sobrepostas

**Fatos.** `ausencia_local`, `populacao_nao_observada` e `fora_escopo_clinico` têm zero exemplos de treino. Oito pedidos de cobertura vacinal usam `denominador_externo`, embora também possam ser descritos como população não observada (`exp1-007`, `exp1-020`, `exp1-066`, `exp1-067`, `exp1-070`, `exp1-089`, `exp1-097`, `exp1-099`). A fronteira entre os dois motivos não está definida.

**Efeito.** A avaliação pode medir `nao_respondível` sem cobrir três razões tipadas e sem distinguir “falta denominador” de “população não observada”.

**Proposta.** Definir a fronteira na spec e incluir casos deliberados na avaliação; não reclassificar a v1.

### F5 — Média — `exp1-046` tem rótulo explicitamente provisório

**Fato.** O motivo do próprio exemplo diz: “revisar se o termo notificações resolve alguma lacuna sob a política”. O exemplo clarifica papel territorial e eixo mesmo com a palavra “notificações”.

**Efeito.** É a única evidência de treino sobre “notificações de X” versus “notificados em X”; se a leitura mudar, muda a regra R6 e o exemplo fica inconsistente.

**Proposta.** Fixar a regra lexical na spec e tratar `exp1-046` como caso de dúvida documentada, não como fundamento único.

### F6 — Baixa — `exp1-079` não registra a definição de óbitos

**Fato.** `exp1-079` pede “proporção de óbitos … com evolução conhecida, em 2021” e registra lacunas de eixo e unidade, mas não `definicao_obitos`. `exp1-009` e `nlu-055` registram a inclusão de óbitos por outras causas como lacuna.

**Efeito.** Pode ser omissão de vocabulário ou diferença real de fronteira; não está documentado.

**Proposta.** Explicitar em R7 que “óbitos” inclui ou não outras causas e revisar o caso na adjudicação, sem alterar o arquivo agora.

### F7 — Baixa — `exp1-013` clarifica território, mas não o limite do ranking

**Fato.** “Liste os municípios com mais registros de SRAG, incluindo empates” clarifica apenas residência versus notificação. Não define quantos municípios nem se “com mais” implica limite. `exp1-036` ordena sem limite, o que sugere que a ausência de limite é intencional.

**Efeito.** A decisão `clarificar` pode estar correta por território e incompleta por limite; a fronteira com `executar` fica ambígua.

**Proposta.** Registrar a leitura “sem limite explícito = ordenar todos” e testá-la na avaliação.

### F8 — Baixa — Nenhum `clarificar` registra alternativas

**Fato.** 0/30 exemplos de `clarificar` preenchem `alternativas`; todos usam `lacunas`. O contrato permite ambos.

**Efeito.** Não é possível distinguir “faltou um valor” de “há duas interpretações executáveis”. A avaliação pode herdar essa simplificação.

**Proposta.** Nos novos lotes, registrar alternativas quando existirem duas interpretações plausíveis, sem exigir mudança de contrato.

### F9 — Média — Disponibilidade nunca é verificada

**Fato.** 107/107 exemplos têm `disponibilidade.estado=nao_verificada` e referência nula. Nenhum exemplo demonstra `verificada` ou `indisponivel`, e não há exemplo de `ausencia_local` com evidência.

**Efeito.** A política exige evidência para alegar ausência local, mas o treino não ensina nem testa essa fronteira. A avaliação não deve tratar “campo não mencionado” como indisponibilidade.

**Proposta.** Criar casos específicos na avaliação, com referência de disponibilidade e revisão separada; não inferir ausência por distância lexical ou por ausência de span.

### F10 — Informativo — Evidência de semana epidemiológica pendente

**Fato.** `ev-semana-notificacao-conflito` está `pendente` e não é usada por nenhum exemplo. `nlu-015` usa `ev-calendario-2023` (`conferida`) e explicita o intervalo.

**Efeito.** Não bloqueia a decisão atual, mas a base de evidências ainda tem item pendente que não deve ser tratado como conferido.

### F11 — Informativo — Revisão é documental, não humana independente

**Fato.** 107/107 exemplos estão `conferido_documentalmente` por `agente_openai`; nenhum está `adjudicado_especialista`.

**Efeito.** A auditoria e a futura avaliação não podem alegar adjudicação humana especializada. O gate de revisão por revisor distinto continua obrigatório para os lotes novos.

### F12 — Informativo — Isolamento de famílias

**Fato.** As 22 famílias usadas no treino estão na partição `treino` de `familias.jsonl`; não há família de treino atribuída a desenvolvimento/teste nesse arquivo. A auditoria anterior registrou uma família compartilhada entre treino e quarentena.

**Efeito.** A separação por ID/família é condição necessária, não prova de ausência de sobreposição semântica. O caso de quarentena precisa ser tratado no protocolo de isolamento dos lotes novos, sem abrir a quarentena para redigir exemplos.

## 7. O que está consistente

- Eixo temporal: todos os 16 casos de `eixo_temporal` clarificam quando o eixo não está determinado; os casos com eixo explícito executam (`exp1-037`, `exp1-038`, `nlu-011`, `nlu-012`, `nlu-015`).
- Território resolvido: “residentes em”, “município de residência”, “notificados em” e “município de notificação” executam (`exp1-024`, `exp1-025`, `nlu-006`, `nlu-007`); nomes de lugar sem papel clarificam.
- Causalidade: 13/13 exemplos de prova causal são `fora_escopo` com razão `causalidade`; nenhum foi convertido em comparação descritiva.
- Denominador externo: os 20 casos de incidência/cobertura restrita às fichas são `nao_respondível`, com a ressalva de que a razão específica é sobreposta (F4).
- Negação e histórico: `nlu-034` a `nlu-036`, `nlu-040` a `nlu-042` e `nlu-048`/`nlu-049` mantêm a distinção entre exclusão, união e substituição de filtros.
- Ignorado versus ausente: `exp1-022`, `exp1-040`, `nlu-010`, `nlu-048`, `nlu-049` preservam a separação exigida pela política.
- Semana epidemiológica: `nlu-015` exige calendário e intervalo explícito.

## 8. Efeito no manual e na avaliação

1. O manual da spec incorpora R1–R12 e marca F1, F2, F5 e o vocabulário de F3 como propostas pendentes.
2. A avaliação complementar deve incluir, além dos cenários já cobertos:
   - unidade de proporção nos dois sentidos (fração e percentual) e o caso “proporção” sem unidade;
   - pedidos mistos com precedência;
   - `ausencia_local`, `populacao_nao_observada` e `fora_escopo_clinico`;
   - disponibilidade `verificada`/`indisponivel` com referência;
   - “notificações de X” versus “notificados em X”;
   - clarificar com alternativas executáveis;
   - limites de ranking.
3. A avaliação não deve usar os casos de dúvida como se fossem rótulos definitivos. Casos com D1–D8 precisam de adjudicação explícita antes de entrar no denominador confirmatório.
4. O treino permanece intocado. Não há reanotação, treinamento, GPU, merge, push ou abertura do teste nesta auditoria.

## 9. Gate da Task 1

**Pendente de aprovação do usuário:**

- manter as quatro decisões — **aprovado em 2026-11-10**; a comparação está na seção 9.1 da spec;
- precedência de pedidos mistos — o usuário optou por deixar pendente; casos mistos ficam fora do conjunto confirmatório até a decisão.

**Aprovado em 2026-11-10:**

- unidade de proporção: “proporção” sem unidade → `fracao`; “percentual/porcentagem” → `percentual`;
- regra lexical: “notificações de X” não identifica papel territorial; só “notificados em X” ou “município de notificação” identifica;
- vocabulário fechado de lacunas e fronteira das razões, aplicável apenas aos lotes novos.

Se qualquer item mudar a política ou o contrato, será necessário um plano de migração separado. A avaliação complementar não começa antes do gate da taxonomia; a precedência pendente restringe o escopo do conjunto confirmatório, não autoriza inventar uma regra.
