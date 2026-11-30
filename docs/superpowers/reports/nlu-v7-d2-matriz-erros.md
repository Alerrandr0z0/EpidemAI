# D2 — matriz inicial de erros para desenho da correção

## Método e limites

Agregação offline de `por_id.jsonl` das ablações descritas em
`nlu-v7-d2-ablacao.md`, sem nova inferência. A matriz abaixo usa **spans
de referência** e argmax bruto; não é a matriz operacional com spans
previstos nem inclui a política seletiva. Componentes não são pedidos:
pedidos podem contribuir com mais de um componente. Painéis foram observados
repetidamente e não são confirmação independente.

| Ouro → argmax | Holdout | Reserva diagnóstica |
|---|---:|---:|
| não respondível → não respondível | 19/89 | 196/486 |
| não respondível → clarificar | 54/89 | 51/486 |
| não respondível → documental | 11/89 | 187/486 |
| não respondível → fora de escopo | 2/89 | 45/486 |
| não respondível → executar | 3/89 | 7/486 |
| executar → não respondível | 5/67 | 0/497 |
| clarificar → executar | 4/74 | 26/473 |
| fora de escopo → documental | 1/87 | 13/499 |

Na reserva, dos 196 NR com argmax correto, 191 continuaram NR, quatro
terminaram em clarificar e um ficou ausente. Portanto há efeito mensurável
do decoder, mas ele não explica os outros 290 erros brutos NR. No holdout,
os 89 destinos NR não mudaram entre argmax e decoder com spans ouro.

## Erros de pedidos sem componente NR

No holdout, 13 pedidos sem NR estavam errados; spans ouro corrigiram um e
spans mais decisões ouro corrigiram sete. Na reserva, eram 103 pedidos; spans
ouro corrigiram 35 e spans mais decisões ouro corrigiram 63. Esses conjuntos
de correções não são necessariamente aninhados; não somar os números.
Oito pedidos do holdout e 75 da reserva permanecem errados mesmo com ambos
os oráculos, em toda a população dos respectivos painéis.

## Hipóteses, não mecanismos comprovados

Amostras exploratórias pequenas incluíram solicitações de carga viral exata
e população flutuante entre os NR→clarificar no holdout; na reserva,
trajetos individuais por GPS aparecem entre NR→documental e NR→clarificar.
Isso mostra sobreposição de temas nos destinos, não valida os gabaritos,
nem demonstra quais atributos causam a confusão. São observações de painéis
já utilizados: não converter esses textos, IDs ou temas em exemplos de treino
ou critérios de escolha da candidata.

As hipóteses a testar em desenvolvimento independente são distinção entre
parâmetro esclarecível e informação não identificável; e distinção entre
solicitação de explicação e dado não identificável. A matriz não estabelece
se os erros se devem a anotações, ausência de cobertura ou aprendizagem.

## Gate anterior à intervenção

Antes de fixar tamanho, fontes ou composição, auditar capacidade de treino
e de desenvolvimento disjunto, e a possibilidade de controles semanticamente
válidos para cada contraste. Não presumir que D1-A1 passou: 15/48 pares
falharam Tier 1. Não reaproveitar os painéis já observados para seleção,
não alterar limiares e não criar novo conjunto confirmatório até haver
protocolo prospectivo. O projeto mantém limite prévio de duas candidatas:
verificar formalmente como a próxima proposta se enquadra antes de treiná-la.
