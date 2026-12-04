# Retentativa do holdout sem revisão humana

Baseline: [fechamento candidato 148/150](../fechamento_holdout/RELATORIO.md). Esta
retentativa isolada mirou os dois itens restantes e acrescentou **2**,
total candidato **150/150**, sem promoção. Pendentes: nenhum.
Não é medida de primeira passada; não há estimativa global de primeira passada
comparável. O histórico e as taxas anteriores estão no relatório vinculado.

`00066` tinha ambiguidade entre operação distinta e comparação já pedida,
além de retomada com dois antecedentes plausíveis. Em `00070`, o texto
podia herdar o filtro vago de gravidade além do recorte geotemporal.
Não se alteraram blueprints, gabaritos, rubrica ou gates. A única alteração
ao estímulo do redator foi a [instrução geral](orientacao.txt), registrada
no prompt e no sidecar antes da chamada; o juiz recebeu apenas o prompt cego.

Redator Sol 6.1 Low e juiz Sol 6.2 Low, portanto avaliação intrafamília.
Processamento: 2/2; Tier 1: 2/2; RT: 2/2.
Gate de 85% no processamento: True; gate agregado RT
de 90%: True. Os erros estão em `batch-0008/result.json`.
Não houve fallback ou outra retentativa. O mapa de origem canônica é
indexado por ID de anotação.

## Shortcut Probe oficial — NÃO_PROMOVIDO

No commit `0ae9c60`, o probe oficial avaliou 150 anotações com 150 origens
válidas, em duas categorias. Com `incluir_origem=True`, o V de Cramér de
Pearson sem correção foi **0,1667**, acima do teto fixo de **0,15**.
Superfície (0,2267) e último componente (0,1583) passaram no teto de 0,28.
O probe reprovou e o candidato não foi promovido. Configuração, hashes
de entrada e tabela origem × decisão: `shortcut_probe_oficial.json`.
Os primeiros 148 registros foram preservados byte a byte.
