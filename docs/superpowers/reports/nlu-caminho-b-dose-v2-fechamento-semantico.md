# Etapa 5 — fechamento da revisão semântica da dose v2

## Decisão

A revisão cega cobre agora **todos os 260 itens** da dose v2 efetivamente presente no treino candidato `treino_caminho_b.jsonl` (SHA-256 `bf415f60c53b6cf49c57d3c84996d297c66feadeab48aa88f53bbfa2f627fbe4`). O primeiro pacote revisado tinha 260 itens, mas divergia do arquivo canônico em 80 enunciados. Esses 80 foram isolados e submetidos a uma revisão delta; a comparação confirma que correspondem exatamente a todas as 80 diferenças, sem itens faltantes ou extras.

| Classificação reconciliada | Itens |
|---|---:|
| Equivalência integral com item-base | 10 |
| Sobreposição parcial | 194 |
| Nenhum equivalente encontrado | 56 |
| Incerto | 0 |

Os dez equivalentes integrais são `cb_trn2_0040`–`cb_trn2_0049`. O snapshot remove somente esses dez, preservando as 194 sobreposições parciais e os 56 itens sem equivalente encontrado. **Ausência de equivalente encontrado não prova novidade**; sobreposição parcial continua sendo exposição conceitual potencial.

## Método e limites

Hydrogen medium revisou os textos sem receber rótulos ou famílias em duas rodadas Synapse A2A: `a298738f-3646-4744-a03b-e1302c606dc6` (lote inicial) e `9065c029-e144-41f2-8c42-c642809a365e` (delta). Ambas usaram os mesmos 5.000 itens-base. Os 5.000 IDs cegos e enunciados foram conferidos em ordem contra o prefixo correspondente do treino canônico. A reconciliação resolve cada citação T para um ID real e preserva dimensões e justificativas.

É adjudicação textual por um único juiz. Não valida rótulos, qualidade clínica/epidemiológica, disjunção em outros corpora, disponibilidade operacional ou ganho do modelo. Esta revisão não transforma painéis observados em confirmação independente.

## Snapshot e preservação

Snapshot separado: `experiments/nlu_caminho_b/dados_etapa5/dose_v2_corrigida_semantica_20261205`. Treino canônico e dev de transferência permaneceram intocados. O snapshot contém os 5.000 itens-base originais e 250 itens da dose (5.250 no total), manifestos com IDs/famílias/hashes e as 260 decisões reconciliadas.

- Treino corrigido SHA-256: `9c1cde33c20eec0e80ef2d70defa3351b40f56163dfed03676e152d34a2a13ab`
- Dose corrigida SHA-256: `c3d0cb975d7a1c76335075c1790a8d30942d137ef321df846a829f22709b37a2`
- Reconciliação SHA-256: `48cd724af97a916537f30283611db9ee6ceb14ba65c5dc58d2cbc2f7f4cead5a`
- Origem preservada SHA-256: `bf415f60c53b6cf49c57d3c84996d297c66feadeab48aa88f53bbfa2f627fbe4`

**Estado: congelado para avaliação posterior; não autoriza treino/GPU nem declaração de ganho.** A rotina atual `_gerar_dose_v2()` não reproduz os 80 textos substituídos no arquivo canônico. Use este snapshot exato por hash; não regenere a dose pelo gerador antes de sincronizá-lo e testar paridade.
