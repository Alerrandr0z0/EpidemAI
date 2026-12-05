# Etapa 5 — fechamento e congelamento da dose v2

## Decisão e proveniência

O primeiro pacote cego continha 260 exemplos e tem SHA-256 `37894766eb132fc9adf2b92ae150c1777ac265737dbe06d60dee4ad27ec645e7`. O arquivo canônico local (`bf415f60c53b6cf49c57d3c84996d297c66feadeab48aa88f53bbfa2f627fbe4`) divergia dele em **80 enunciados**, embora os 5.000 itens-base fossem byte a byte idênticos. Hydrogen medium revisou os 80 textos divergentes na tarefa Synapse A2A `9065c029-e144-41f2-8c42-c642809a365e`; preservo esse resultado completo no recibo.

Na checagem de consistência com os critérios já testados do gerador, as variantes divergentes falharam: exemplos incluem consultas de total sem agravo definido, flags técnicas literais e clarificações com parênteses/explicações artificiais. A versão inicial revisada passa esses critérios e contém as correções explícitas (por exemplo, “média” em `cb_trn2_0194`). Portanto, **não incorporei nenhuma das 80 variantes delta**: mantive a versão originalmente revisada, e removi somente as dez equivalências semânticas integrais.

## Revisão da versão selecionada

| Classificação dos 260 itens originalmente revisados | Itens |
|---|---:|
| Equivalência integral com item-base — removidos | 10 |
| Sobreposição parcial — mantidos | 209 |
| Nenhum equivalente encontrado — mantidos | 41 |

Os dez removidos são `cb_trn2_0040`–`cb_trn2_0049`. “Nenhum equivalente encontrado” não prova novidade; sobreposição parcial continua sendo exposição conceitual potencial. As 80 variantes não selecionadas tiveram 51 sobreposições parciais e 29 sem equivalente encontrado; suas decisões, justificativas, dimensões e referências reais estão no JSON de reconciliação.

Hydrogen medium revisou os textos sem receber rótulos ou famílias. Os 5.000 IDs cegos e enunciados foram conferidos em ordem contra o prefixo comum do treino. Cada citação T é ligada a um ID de treino. Trata-se de adjudicação textual por um juiz: não valida rótulos, qualidade clínica/epidemiológica, disjunção em outros corpora, disponibilidade operacional ou ganho do modelo.

## Snapshot imutável para avaliação posterior

O snapshot separado em `experiments/nlu_caminho_b/dados_etapa5/dose_v2_corrigida_semantica_20261205` contém os 5.000 itens-base preservados e 250 itens da versão revisada (5.250 no total). O arquivo canônico divergente e o dev de transferência não foram alterados.

- Dose corrigida SHA-256: `e4eaa4a129ca7eaceda4feba5c7aab6dac1fae4fa064de36bd828d56e4c4687c`
- Treino corrigido SHA-256: `6c898db2700535ee3be5b22900a1424b241ca52e507bd82152f83fe2b295c76f`
- Reconciliação (260 decisões + 80 variantes) SHA-256: `9f774f0bf41258dbbfcc32a9b4c56f1803f40cf7130a194c9b63716bff223b23`

`_gerar_dose_v2()` carrega o snapshot, valida SHA-256, IDs e famílias do manifesto. O teste de paridade garante que a função reproduz exatamente os 250 registros; testes de qualidade cobrem os casos de ambiguidade e pistas artificiais.

**Estado: congelado para avaliação posterior; não autoriza treino/GPU nem declaração de ganho.**
