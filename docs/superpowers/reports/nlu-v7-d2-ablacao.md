# D2 — diagnóstico offline após treino

## Escopo e custódia

Diagnóstico de engenharia, sem promoção, novo treino, textos ou alteração de
limiares. D2 usa smoothing de decisão zero e paciência 2, selecionando época 8;
o baseline selecionou época 5. Não atribuir o efeito exclusivamente ao smoothing.
Os painéis externos já observados não constituem confirmação independente.

Checkpoint D2 FP16 SHA-256:
`a01d17b9d1add1a4e238a678dbcd14545249e6cf145f48ad834ed969397202f1`.

Artefatos privados sob `~/.local/state/epidemai/e41-d2c.N8w4LqRz/`:
`oracle_d2.py`, `holdout_150.9bibl4r1/` e `reserva_970.2es9gzli/`.
Cada execução contém `por_id.jsonl` e `agregado.json`; a execução parcial
`reserva_970.mnb3mm16/` foi interrompida por timeout e não integra os resultados.
O runner reutiliza o auditor baseline selado, verifica o checkpoint D2 e
substitui somente config/checkpoint de entrada. Testes sintéticos e piloto
de dois exemplos passaram. Execuções CPU serializadas: RAM máxima 2500M,
swap máxima 512M, lote 2.

## Resultados de ablação

As intervenções oracle são diagnósticas: não representam desempenho atingível
automaticamente nem isolam efeitos causais aditivos.

| Condição | Holdout (150) | Reserva diagnóstica (970) |
|---|---:|---:|
| D2 normal, cadeia exata | 76 (50,67%) | 581 (59,90%) |
| Spans ouro, cadeia exata | 78 (52,00%) | 622 (64,12%) |
| Spans e decisões ouro, cadeia exata | 142 (94,67%) | 895 (92,27%) |
| F1 arestas normal | 90,51% | 78,79% |
| F1 arestas com spans ouro | 95,92% | 91,85% |

As cadeias normais reproduziram os agregados Colab D2. Corrigir apenas spans
não resolve o déficit. Decisões permanecem o principal gargalo; dependências
ainda deixam 8 e 75 pedidos sem cadeia exata mesmo com spans/decisões ouro.
Na reserva, o cenário oracle supera 90% por apenas 2,27 p.p.; melhorias
imperfeitas em várias partes não garantem atingir a meta.

## Cabeça bruta versus decoder (spans ouro)

| Destino argmax de ouro `não respondível` | Holdout (89) | Reserva (486) |
|---|---:|---:|
| não respondível | 19 | 196 |
| clarificar | 54 | 51 |
| documental | 11 | 187 |
| fora_escopo | 2 | 45 |
| executar | 3 | 7 |

No holdout, 19 acertos NR brutos e 19 após decoder. Na reserva, 196 brutos e
191 após decoder. O agregado não prova que cada componente ficou inalterado.
O erro já existe na cabeça: retirar fallback sozinho não recupera a maioria.
A confusão dominante difere entre painéis; não reduzir o diagnóstico à
fronteira NR/documental nem presumir um único mecanismo sem inspeção estratificada.

## Comparação pareada e limites da meta

IDs e gabaritos coincidiram integralmente com o replay CPU histórico:
150/150 e 970/970. D2 corrigiu 22 cadeias e regrediu 2 no holdout; corrigiu
245 e regrediu 17 na reserva. Na reserva, essa comparação usa os 353 acertos
do replay CPU baseline, não os 354 do Colab histórico; a divergência antiga
de uma cadeia continua sem explicação e não foi apagada.

Mesmo corrigindo perfeitamente todos os pedidos contendo NR e preservando
os demais acertos D2, o teto favorável seria 137/150 (91,33%) no holdout e
867/970 (89,38%) na reserva. Portanto, uma intervenção restrita a esses pedidos
não basta para 90% nos dois painéis; há erros relevantes fora dessa classe.

## Encaminhamento

Priorizar diagnóstico estratificado das decisões NR/clarificar e NR/documental,
incluindo mecanismos de respondibilidade e erros sem NR; acompanhar dependências.
Não iniciar terceira candidata nesta rodada, escolher limiares nos painéis externos
ou tratar os cenários oracle como promessa de 90%. Qualquer nova intervenção exige
protocolo prospectivo e confirmação limpa. Runtime, corpus e limiares permanecem
inalterados; GPU encerrada após download do checkpoint.
