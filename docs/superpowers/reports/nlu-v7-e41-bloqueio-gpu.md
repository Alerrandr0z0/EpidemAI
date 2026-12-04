# NLU v7 E4.1 — bloqueio de execução e entrega manual

**Objetivo aberto:** F1 de trechos/arestas ≥90%, recall ≥90% por decisão,
cadeia exata/operacional ≥90% e cobertura ≥90% com erro indevido estrito
≤5%, sem alterar o fluxo da aplicação. **Não atingido.** Nenhuma métrica
foi reescrita ou limiar relaxado para acomodar a meta.

## 1. Por que o trabalho local chegou ao fim

- Replay em CPU reproduziu calibração e holdout; na reserva de 970, a
  política em `τ=0,75` reproduziu 328 aceitos e 72 erros estritos. A cadeia
  exata ficou 353/970 em CPU contra 354/970 no Colab histórico; a origem
  de um item não foi demonstrada e não foi perseguida.
- A ablação oracle fixa tetos contrafactuais: mesmo corrigindo todos os
  pedidos com `não respondível`, cadeia exata ≤80,7% no holdout e ≤76,9%
  na reserva. Com spans **e** decisões oráculo, os valores chegam a
  141/150 e 888/970 — logo o gargalo é a cabeça de decisão, não a
  segmentação nem o limiar seletivo.
- A candidata de dado D1/A1 foi integralmente verificada (revisão cega
  88/88 em rótulos, spans e DAG), mas o Tier 1 da candidata aprovou apenas
  33/48 pares. O pré-registro proíbe descarte, redução da cota e nova
  rodada de paráfrases; a candidata não foi promovida
  (`docs/superpowers/reports/nlu-v7-d1-a1-fechamento.md`).
- B1 não foi selecionada: há 402 pares mínimos, nenhum nas três
  fronteiras prioritárias, e reordenar lotes não acrescenta supervisão
  contrastiva à perda atual.
- Não há dispositivo NVIDIA local (`nvidia-smi -L` → sem dispositivo).
  Treino em CPU como substituto foi explicitamente descartado no plano.

Não resta, portanto, intervenção admissível que possa ser executada e
medida neste host sem (a) novo desenho de perda/arquitetura ou (b) novos
dados, ambos fora da autorização desta rodada.

## 2. Artefatos verificados para execução manual em GPU

Diretório: `/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/`

| Artefato | SHA-256 |
| --- | --- |
| `config_v7_s42.json` | `1cb70f3c8ad2297a1332af7c1c270fb85de783f46ff5fdbe512ba78411a7f5d6` |
| `pacote_v7_s42/config_treino.json` | `1cb70f3c8ad2297a1332af7c1c270fb85de783f46ff5fdbe512ba78411a7f5d6` |
| `pacote_v7_s42_lite.zip` | `d1092f4efe4373b2a779cc4bb362c2e83d6350cdf0abf354024cb1609d4a5047` |
| `run_v7.py` | `245930c32188133ba2aeb710034be00e05c538ade706be430870a1eb32a500da` |
| `eval_cross.py` | `85fca20ae37bd1a3a550861c9a6b55f14948208a526f9e01b1699c7a8713c727` |
| `run_eval_cross.py` | `caad31f6b364d2e49d072bb8ff7e931b7c026cd55695051049ae91487b10d82c` |

`inventario_sha256.txt` = `17a37f344fcdc3dcdbd6cea7aaa687629797091c434a77959118dda92163bdc7`.
O zip exclui `model.safetensors` (598 MB); o executor baixa o backbone
`Itau-Unibanco/NorBERTo-base`, revisão `db73446f89c96044863ea05a39f680524b84bccb`,
e valida o inventário antes de treinar. Config congela seed 42, 15 épocas,
lote 16, acumulação 1, taxa 3e-05, limite 384, orçamento 4096 e contrato 2.0.0.
Não usar o bundle antigo `colab-k5-s42`: ele troca peso de `documental` e
omite campos da calibração.

Passos manuais em Colab (GPU, sem mudança de código):

1. Fazer upload dos seis arquivos da tabela para `/content/`.
2. `!python run_v7.py` — produz `/content/resultados_v7/v7_s42/`.
3. Conferir os hashes de `config_v7_s42.json` e do inventário dentro do
   pacote antes de aceitar qualquer resultado.
4. Rodar `!python run_eval_cross.py` para os painéis de comparação.
5. Devolver `status.json`, `metricas.json`, `calibracao*.json` e os logs.

A época deve ser escolhida somente em `dev_interno`; holdout, reserva e
painéis de reparo continuam sendo diagnóstico de engenharia, não
confirmação. Nenhum checkpoint foi treinado, promovido ou calibrado nesta
etapa.

## 3. O que só o usuário pode decidir

É necessário um dos seguintes, com registro prévio no plano:

1. executar o pacote acima em Colab/GPU e devolver os artefatos; ou
2. autorizar explicitamente um novo desenho de perda/arquitetura para a
   cabeça de decisão, com pré-registro e gates próprios; ou
3. autorizar nova fonte de dado, com revisão cega e custódia equivalentes
   às que a D1 não conseguiu passar no Tier 1.

Até lá, a rodada está encerrada por bloqueio de recurso, não por falha
silenciosa: não houve treino, inferência `s42` adicional, mudança de
limiar, decoder, política seletiva ou fluxo de aplicação.
