# D2 — ficha consolidada da linha de base (Etapa 0)

**Escopo:** consolidação de artefatos já existentes, **sem nova inferência**,
sem geração de corpus, sem alteração de runtime, limiares ou rótulos e sem
decisão de promoção. Complementa [a ablação](nlu-v7-d2-ablacao.md) e
[a matriz de erros](nlu-v7-d2-matriz-erros.md); não as substitui.

## Checkpoint e configuração

| Campo | Valor verificado |
|---|---|
| Checkpoint D2 FP16 SHA-256 | `a01d17b9d1add1a4e238a678dbcd14545249e6cf145f48ad834ed969397202f1` |
| `label_smoothing_decisao` | `0.0` |
| `paciencia_epocas` | `2` |
| Época selecionada | `8` (baseline histórico: época `5`) |
| Limiares de inferência | `bio=0,55`, `decisao=0,40`, `dependencia=0,55`, `margem_dependencia=0,05` |
| Execução | CPU serializada, lote 2, RAM máxima 2500M, swap máxima 512M |

D2 alterou smoothing **e** paciência, com época diferente. Não atribuir o
ganho observado apenas ao `label_smoothing_decisao`.

Diretório privado: `~/.local/state/epidemai/e41-d2c.N8w4LqRz/`. Os cinco
scripts verificados em `SHA256SUMS` passaram em `sha256sum -c`. O diretório
`reserva_970.mnb3mm16/` foi interrompido por timeout e **não** integra os
resultados.

## Agregados por painel

Valores lidos diretamente de `agregado.json`, sem reexecução:

| Condição | Holdout (150) | Reserva diagnóstica (970) |
|---|---:|---:|
| Cadeia exata — D2 normal | 76 (50,67%) | 581 (59,90%) |
| DAG exato — D2 normal | 137 | 820 |
| F1 arestas — D2 normal | 0,9051 | 0,7879 |
| Cadeia exata — spans ouro | 78 (52,00%) | 622 (64,12%) |
| DAG exato — spans ouro | 142 | 894 |
| F1 arestas — spans ouro | 0,9592 | 0,9185 |
| Cadeia exata — spans e decisões ouro | 142 (94,67%) | 895 (92,27%) |
| DAG exato — spans e decisões ouro | 142 | 895 |
| F1 arestas — spans e decisões ouro | 0,9565 | 0,9201 |

As condições oracle são diagnósticas: não são desempenho atingível
automaticamente nem efeitos causais aditivos. Mesmo com spans e decisões
perfeitos, restam 8 pedidos no holdout e 75 na reserva sem cadeia exata;
isso localiza perda de dependências.

## Cabeça de decisão `não respondível` (spans ouro)

| Painel | Ouro NR | Argmax TP/FP/FN | Destinos dos erros |
|---|---:|---|---|
| Holdout | 89 | 19 / 5 / 70 | clarificar 54, documental 11, executar 3, fora_escopo 2 |
| Reserva | 486 | 196 / 0 / 290 | documental 187, clarificar 51, fora_escopo 45, executar 7 |

No holdout, 19 acertos brutos e 19 após decoder. Na reserva, 196 brutos
e 191 após decoder; o agregado não prova que cada componente ficou
inalterado. Retirar o fallback sozinho não recupera a maioria dos erros.

## Comparação pareada e limites

IDs e gabaritos coincidiram com o replay CPU histórico em 150/150 e
970/970. D2 corrigiu 22 cadeias e regrediu 2 no holdout; corrigiu 245 e
regrediu 17 na reserva. A comparação na reserva usa os 353 acertos do
replay CPU baseline, não os 354 do Colab histórico: a divergência de uma
cadeia permanece sem explicação e **não foi apagada**.

Corrigir perfeitamente todos os pedidos que contêm `não respondível`,
preservando os demais acertos D2, daria no máximo 137/150 (91,33%) no
holdout e 867/970 (89,38%) na reserva. Esses são tetos contrafactuais
sobre previsões já observadas, não estimativas populacionais nem promessa
de que uma intervenção restrita a essa classe atinja 90%.

## Integridade dos artefatos

| Diretório | Arquivo | SHA-256 |
|---|---|---|
| `holdout_150.9bibl4r1` | `agregado.json` | `cea9f1a36ca1716d` (prefixo) |
| `holdout_150.9bibl4r1` | `por_id.jsonl` | `20faf862f2e0e1b8` (prefixo) |
| `reserva_970.2es9gzli` | `agregado.json` | `4681d49e45390d5a` (prefixo) |
| `reserva_970.2es9gzli` | `por_id.jsonl` | `24fb2836f5e525f4` (prefixo) |

Os prefixos acima servem apenas para conferência rápida; as execuções
devem recalcular o SHA-256 completo a partir dos arquivos privados antes
de qualquer uso. Nenhum painel externo foi reescoreado nesta etapa.

## Estado

Rodada D1/D2 encerrada sem promoção. Esta ficha é a linha de base da
[retomada objetiva](../plans/nlu-v7-retomada-objetiva.md). Não autoriza
treino, geração de dados, mudança de limiares ou nova seleção nos painéis
já observados.
