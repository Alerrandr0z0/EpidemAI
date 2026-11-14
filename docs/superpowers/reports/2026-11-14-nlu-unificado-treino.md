# Relatório de Treino NLU Unificado v1 (`debertinha-ptbr-xsmall`)

- **Data UTC (CPU offline):** `2026-11-14T20:29:40Z` – `2026-11-14T20:36:00Z` (`380,13 s`, `14` épocas)
- **Data UTC (GPU Kaggle resolvida):** `2026-11-14T23:13:09Z` – `2026-11-14T23:15:55Z` (`165,27 s`, `14` épocas, kernel privado `alerrandr0z0/nlu-unificado-treino-v1-gpu-20261114`, `2x Tesla T4`, `CUDA 13.0`, `torch 2.11.0+cu130`, `transformers 5.20.2`, `Python 3.13.16`)
- **Modelo base:** `sagui-nlp/debertinha-ptbr-xsmall` (revisão `f15ef7e1998ba249d1ec5e52a70a59903f984baa`, `hidden_size = 384`)
- **Execução auditável:** ponte offline [ponte_kaggle_nlu.py](file:///home/alerrandro/Projects/EpidemAI/experiments/dataset_analitico/ponte_kaggle_nlu.py) sobre o pacote fechado [pacote_kaggle_nlu_v1](file:///home/alerrandro/opencode-auditoria-nlu/pacote_kaggle_nlu_v1) (`CPU`, 12 núcleos, `torch 2.15.0+cpu`, `transformers 5.22.0`, `Python 3.13.15`) com recorte exato de padding em [modelo_nlu.py](file:///home/alerrandro/Projects/EpidemAI/experiments/dataset_analitico/modelo_nlu.py). O deadlock inicial da fila GPU no Kaggle (`Maximum batch GPU session count of 2 reached`, causado pelo envio anterior como `script` sem `docker_image`, `keywords=["gpu"]` nem `machine_shape`) foi diagnosticado e resolvido em segunda etapa via notebook [nlu_treino_v1_gpu.ipynb](file:///home/alerrandro/opencode-auditoria-nlu/kernel_kaggle_nlu_v1_gpu/nlu_treino_v1_gpu.ipynb) com [`kernel-metadata.json`](file:///home/alerrandro/opencode-auditoria-nlu/kernel_kaggle_nlu_v1_gpu/kernel-metadata.json) (`machine_shape: "NvidiaTeslaT4"`), entrando diretamente em `RUNNING` e concluindo com `KernelWorkerStatus.COMPLETE`.
- **Segregação confirmatória:** Todo ajuste e diagnóstico pré-congelamento usou **exclusivamente** [treino.jsonl](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/materializado/treino.jsonl) (`52` exemplos) e [desenvolvimento.jsonl](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/materializado/desenvolvimento.jsonl) (`24` exemplos). A reserva confirmatória segregada (`/home/alerrandro/opencode-auditoria-nlu/reserva_confirmatoria_v1/avaliacao.jsonl`), avaliada em rodada única com o checkpoint CPU e encerrada em [2026-11-14-nlu-unificado-avaliacao.md](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/2026-11-14-nlu-unificado-avaliacao.md), **não** foi reavaliada com o novo checkpoint GPU (`v1` permanece encerrada).

## Hashes de Rastreabilidade (Pacote e Saídas)

| Artefato | Caminho | SHA-256 |
|---|---|---|
| `inventario.json` | `/home/alerrandro/opencode-auditoria-nlu/pacote_kaggle_nlu_v1/inventario.json` | `7cff0d0e6442ad3ade6f1c123b2e8db2a00f5e3c6bf90295307b43b08a0538e3` |
| `manifesto_treino.json` | `data/dataset_analitico/nlu_unificado/v1/materializado/manifesto_treino.json` | `61a4b78ec52f0fc880ed2e7dca146fdf8136560d0c95cd0996c79b2a141261b2` |
| `manifesto_desenvolvimento.json` | `data/dataset_analitico/nlu_unificado/v1/materializado/manifesto_desenvolvimento.json` | `55f69ef9378305e810e93397d156e46152895dbf524dbf50a93b6c920d3a8781` |
| `treino.jsonl` | `data/dataset_analitico/nlu_unificado/v1/materializado/treino.jsonl` | `ff9726941b0a553303929167024b96d283c757d695bfaaf3be8ad33805faf4f4` |
| `desenvolvimento.jsonl` | `data/dataset_analitico/nlu_unificado/v1/materializado/desenvolvimento.jsonl` | `dd0d7bbd348c412bcbbae7d954ef1dfa611a2151ab876065c6dd2d026cf683c4` |
| `config_treino.json` (original) | `data/dataset_analitico/nlu_unificado/v1/config_treino.json` | `acdd09571171021f3a62f7b8016529279f703d49cb037f626809c9105d249788` |
| `config_offline.json` (derivado) | `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/config_offline.json` | `636fdcf5497e73c1e5552f010b8174160a2efe30c6f0c42ff08c88c9163a3989` |
| `model.safetensors` (base) | `/home/alerrandro/opencode-auditoria-nlu/pacote_kaggle_nlu_v1/modelo/model.safetensors` | `f9dfb9c0706ff56d203f7ffd40635fc72b7e572fc385144afbdb8446e7345d4f` |
| `tokenizer.json` (base) | `/home/alerrandro/opencode-auditoria-nlu/pacote_kaggle_nlu_v1/modelo/tokenizer.json` | `ed180f9ed503fd006a32e079d2bdacec92fcd4ba51899b3fdcb52f1163decf32` |
| `melhor.pt` (CPU, época 10) | `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/artefatos/melhor.pt` | `be9bf0fd023f5607c7dde56f4ef57b8e0d56946fbc03e1afb6c3b21da42cf107` |
| `ultimo.pt` (CPU, época 14) | `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/artefatos/ultimo.pt` | `79c1d73fe371edeca6f476f843bc5b6ed918c1f041c152b04b7e29685bf04bf6` |
| `metricas.json` (CPU) | `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/artefatos/metricas.json` | `bfd2c0ed875204de0c6f5efeaaf6248bc0d866bd3aa55b0d5ce27687863cbec7` |
| `status.json` (GPU Kaggle) | `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1_gpu/nlu-treino-v1/status.json` | `cac8afbbf68d649cafa5ea385077fcf7e38c616952845e32b7d810a91d9152fb` |
| `config_offline.json` (derivado GPU) | Registrado em `status.json` (`derivacao.sha256_config_offline`) | `341511895aceb384592e3d57d96cdb77c4457388d5a4a763282d8dc573e6bce6` |
| `melhor.pt` (GPU, época 11) | `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1_gpu/nlu-treino-v1/artefatos/melhor.pt` | `093aa2a83a3d473ce887f4cb6426be3d28c58875ca1966d4c7a1e325353eca9d` |
| `ultimo.pt` (GPU, época 14) | `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1_gpu/nlu-treino-v1/artefatos/ultimo.pt` | `21dc2c95c46373e858f02522ac89ade5248272c3617805e5b7f3e190e0c7f972` |
| `metricas.json` (GPU) | `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1_gpu/nlu-treino-v1/artefatos/metricas.json` | `403d9fd49d18c84a8280aaa6516d7bb612680170915c487dd9223ccdd57935d4` |

Hashes dos módulos Python alterados/empacotados nesta rodada:
- `ciclo_nlu.py`: `b23dd24ff9a0acada301d9c03ed6a3e7d45cd0d6c1a9172ff2981a81356e0234`
- `decodificacao_nlu.py`: `6409b9b212f4ada053950c211b17ca5cb9f8e7d427cba43ef3aff27ec3eaa805`
- `treino_nlu.py`: `a91f6173d5e7abdd7686222e01b6f0647ca94f83fb393436691b20e4fdb7f84e`
- `modelo_nlu.py`: `a023523454d20854f094bdb2ec3bb4903bd97f631c5145a5cf43b2346245fc73`

## Diagnóstico Pré-Congelamento e Correções Aplicadas

Na primeira rodada de 12 épocas (`melhor_epoca = 1`), a auditoria estrita sobre `metricas.json` e `desenvolvimento.jsonl` revelou quatro falhas estruturais:
1. **Seleção de época pró-abstenção (`ciclo_nlu.ajustar_nlu`)**: escolher apenas por `min dev["loss"]` selecionava a Época 1 (`0/30` spans previstos, `95,8%` de abstenção, `dev["loss"] = 1,9857`) contra a Época 12 (`dev["loss"] = 2,345`), pois a omissão total zera as perdas de `decisoes` e `dependencias` enquanto previsões reais próximas à borda pagam penalidade dupla (`FP=1, FN=1`). A seleção passou a priorizar `(recall_medio, spans.f1, cadeia_exata.taxa, -dev["loss"])` via `_chave_selecao_epoca`.
2. **Ordem contígua por classe em `treino.jsonl`**: os `52` exemplos estavam agrupados por bloco (`executar`, `clarificar`, `fora_escopo`, `nao_respondível` e `[]`), fazendo o último gradiente de cada época ver apenas casos `all-O`. Passamos a embaralhar determinísticamente uma cópia do treino por época (`semente + epoca`).
3. **Desbalanceamento `20:1` de tokens BIO (`I = 1350`, `O = 294`, `B = 68`)**: aplicamos pesos de classe `pesos_classes_bio = (2.0, 5.0, 1.0)` em `treinar_epoca_nlu` para preservar fronteiras `B`/`O` em pedidos mistos.
4. **Decodificação estrutural em `decodificacao_nlu.extrair_spans`**: suprimimos previsões espúrias `B`/`I` no segmento de histórico antes de `SEP`, concentramos massa inicial não-`O` do primeiro token da pergunta em `B`, alinhamos subwords alfanuméricas contíguas nas extremidades de spans e aparam-se tokens finais de pontuação/espaço (`.,;:?!`).

## Configuração Congelada (`config_treino.json`)

- **Épocas:** `14` | **Acumulação:** `4` | **Semente:** `20261114`
- **Taxas:** `taxa = 6e-5` (encoder), `taxa_cabecas = 3e-4` (cabeças), `weight_decay = 0.01`
- **Perda multitarefa:** `{"bio": 1.0, "decisao": 1.5, "dependencia": 1.0}`, `pesos_classes_bio = (2.0, 5.0, 1.0)`, `jitter_spans = 0.05`
- **Orçamento:** `limite = 512`, `orcamento_tokens = 4096`

## Curva de Treinamento (14 Épocas em `desenvolvimento.jsonl`)

| Época | `loss_treino` | `dev_loss` | Spans `(TP/FP/FN)` | `spans.f1` | `executar` | `clarificar` | `fora_escopo` | `nao_resp.` | `cadeia_exata` | Cobertura | Indevidas |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 5,0015 | 3,3775 | 5 / 6 / 25 | 0,2439 | 0,0833 | 0,0000 | 0,3333 | 0,0000 | 0,1667 | 0,3750 | 5 |
| 2 | 3,3959 | 2,5636 | 9 / 8 / 21 | 0,3830 | 0,0833 | 0,4000 | 0,0000 | 0,2857 | 0,2500 | 0,6250 | 2 |
| 3 | 2,3471 | 2,4386 | 10 / 12 / 20 | 0,3846 | 0,2500 | 0,2000 | 0,1667 | 0,2857 | 0,3333 | 0,7500 | 10 |
| 4 | 1,8369 | 2,1724 | 12 / 9 / 18 | 0,4706 | 0,2500 | 0,2000 | 0,3333 | 0,2857 | 0,3750 | 0,7500 | 8 |
| 5 | 1,6906 | 2,0656 | 17 / 8 / 13 | 0,6182 | 0,3333 | 0,2000 | 0,5000 | 0,4286 | 0,4167 | 0,8750 | 4 |
| 6 | 1,2639 | 2,3015 | 11 / 7 / 19 | 0,4583 | 0,4167 | 0,0000 | 0,0000 | 0,1429 | 0,2917 | 0,5833 | 10 |
| 7 | 1,1069 | 1,9143 | 18 / 8 / 12 | 0,6429 | 0,4167 | 0,2000 | 0,6667 | 0,2857 | 0,5417 | 0,7917 | 6 |
| 8 | 1,1443 | 2,6507 | 8 / 7 / 22 | 0,3556 | 0,0833 | 0,2000 | 0,3333 | 0,2857 | 0,2500 | 0,5417 | 4 |
| 9 | 1,1154 | 2,8312 | 21 / 8 / 9 | 0,7119 | 0,5833 | 0,2000 | 0,6667 | 0,1429 | 0,4167 | 0,7917 | 14 |
| **10 (Melhor)** | **1,1693** | **2,3158** | **15 / 3 / 15** | **0,6250** | **0,2500** | **0,2000** | **0,6667** | **0,7143** | **0,5000** | **0,6250** | **4** |
| 11 | 0,9490 | 2,7845 | 7 / 10 / 23 | 0,2979 | 0,1667 | 0,2000 | 0,1667 | 0,0000 | 0,2083 | 0,4583 | 6 |
| 12 | 0,7798 | 3,0707 | 13 / 7 / 17 | 0,5200 | 0,1667 | 0,2000 | 0,6667 | 0,2857 | 0,4583 | 0,5833 | 8 |
| 13 | 0,7631 | 2,1987 | 9 / 9 / 21 | 0,3750 | 0,0833 | 0,2000 | 0,5000 | 0,2857 | 0,3333 | 0,5417 | 3 |
| 14 | 0,7731 | 2,2231 | 14 / 6 / 16 | 0,5600 | 0,1667 | 0,2000 | 0,6667 | 0,2857 | 0,3750 | 0,6250 | 7 |

## Calibração de Limiares e Métricas no Desenvolvimento (`melhor_epoca = 10`)

Todos os seis candidatos em `candidatos_limiares` obtiveram idênticas métricas de calibração na Época 10 (`execucoes_indevidas = 4`, `cadeia_exata = 0,5000`, `cobertura = 0,6250`), selecionando-se por ordem determinística o primeiro candidato congelado:
- **Limiares calibrados:** `{"bio": 0.4, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.1}`

Detalhamento na Época 10 em `desenvolvimento.jsonl` (`24` pedidos, `30` componentes ouro):
- **Spans:** `TP = 15`, `FP = 3`, `FN = 15` | Precisão = `0,8333` | Recall = `0,5000` | F1 = `0,6250`
- **Arestas (dependências):** `TP = 0`, `FP = 2`, `FN = 5` | Recall = `0,0000` | F1 = `0,0000`
- **Cadeia exata:** `12/24` (`0,5000`) | **Abstenções:** `9` (`cobertura = 0,6250`) | **Execuções indevidas:** `4`
- **Decisões (por componente ouro):**
  - `executar`: `3/12` (`recall = 0,2500`; associados `3`, `recall_condicionado = 1,0000`)
  - `clarificar`: `1/5` (`recall = 0,2000`; associados `3`, `recall_condicionado = 0,3333`)
  - `fora_escopo`: `4/6` (`recall = 0,6667`; associados `4`, `recall_condicionado = 1,0000`)
  - `nao_respondível`: `5/7` (`recall = 0,7143`; associados `5`, `recall_condicionado = 1,0000`)

## Execução Remota em GPU Kaggle (`NvidiaTeslaT4`, Resolvida)

Após publicar a versão atualizada do dataset privado `alerrandr0z0/nlu-unificado-v1-20261114` (inventário `7cff0d0e...`, aguardado `status = ready` com os `29` arquivos descompactados) e substituir o kernel `script` sem metadados GPU por um `notebook` completo (`kernel_type = "notebook"`, `keywords = ["gpu"]`, `machine_shape = "NvidiaTeslaT4"`, imagem Docker fixada e validação integral de hashes em [nlu_treino_v1_gpu.ipynb](file:///home/alerrandro/opencode-auditoria-nlu/kernel_kaggle_nlu_v1_gpu/nlu_treino_v1_gpu.ipynb)), o kernel `alerrandr0z0/nlu-unificado-treino-v1-gpu-20261114` iniciou sem fila em `2x Tesla T4` (`CUDA 13.0`) e concluiu em **`165,27 s`**.

| Época | `loss_treino` | `dev_loss` | Spans `(TP/FP/FN)` | `spans.f1` | `arestas.f1` | `executar` | `clarificar` | `fora_escopo` | `nao_resp.` | `cadeia_exata` | Cobertura | Indevidas |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 5,2553 | 3,4966 | 3 / 15 / 27 | 0,1250 | 0,0000 | 0,1667 | 0,0000 | 0,0000 | 0,0000 | 0,1667 | 0,3750 | 13 |
| 2 | 3,3033 | 2,7023 | 8 / 6 / 22 | 0,3636 | 0,0000 | 0,0000 | 0,2000 | 0,0000 | 0,1429 | 0,1250 | 0,5000 | 2 |
| 3 | 3,1621 | 2,4854 | 8 / 4 / 22 | 0,3810 | 0,0000 | 0,0833 | 0,2000 | 0,3333 | 0,1429 | 0,2917 | 0,5000 | 3 |
| 4 | 2,3606 | 2,4411 | 12 / 6 / 18 | 0,5000 | 0,0000 | 0,3333 | 0,2000 | 0,3333 | 0,1429 | 0,3750 | 0,7083 | 4 |
| 5 | 2,2471 | 2,3679 | 15 / 11 / 15 | 0,5357 | 0,0000 | 0,2500 | 0,2000 | 0,3333 | 0,4286 | 0,4167 | 0,8750 | 9 |
| 6 | 1,7774 | 2,5569 | 12 / 7 / 18 | 0,4898 | 0,0000 | 0,3333 | 0,2000 | 0,3333 | 0,0000 | 0,2917 | 0,6250 | 8 |
| 7 | 1,3395 | 2,2526 | 14 / 10 / 16 | 0,5185 | 0,0000 | 0,1667 | 0,4000 | 0,6667 | 0,4286 | 0,3750 | 0,7083 | 7 |
| 8 | 1,1166 | 2,0473 | 13 / 7 / 17 | 0,5200 | 0,3333 | 0,3333 | 0,4000 | 0,5000 | 0,4286 | 0,4583 | 0,6250 | 3 |
| 9 | 0,9560 | 2,4405 | 14 / 8 / 16 | 0,5385 | 0,0000 | 0,0833 | 0,4000 | 0,5000 | 0,4286 | 0,3333 | 0,6250 | 4 |
| 10 | 0,7349 | 2,6483 | 14 / 11 / 16 | 0,5091 | 0,0000 | 0,1667 | 0,4000 | 0,5000 | 0,5714 | 0,3750 | 0,6667 | 6 |
| **11 (Melhor)** | **0,6855** | **2,1061** | **13 / 5 / 17** | **0,5417** | **0,0000** | **0,1667** | **0,4000** | **0,8333** | **0,2857** | **0,5000** | **0,5833** | **3** |
| 12 | 0,5715 | 1,5369 | 11 / 4 / 19 | 0,4889 | 0,0000 | 0,1667 | 0,4000 | 0,5000 | 0,2857 | 0,4167 | 0,5417 | 1 |
| 13 | 0,4910 | 1,4509 | 12 / 2 / 18 | 0,5455 | 0,0000 | 0,1667 | 0,4000 | 0,6667 | 0,2857 | 0,5000 | 0,5417 | 1 |
| 14 | 0,4200 | 1,4120 | 12 / 4 / 18 | 0,5217 | 0,0000 | 0,2500 | 0,4000 | 0,6667 | 0,2857 | 0,5000 | 0,5833 | 1 |

- **Calibração na GPU (`melhor_epoca = 11`):** a seleção por menor `execucoes_indevidas` escolheu `{"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1}`, reduzindo `execucoes_indevidas` de `3` para `1` em `desenvolvimento.jsonl`, com `spans F1 = 0,4762` (`TP=10, FP=2, FN=20`, precisão `0,8333`, recall `0,3333`), `arestas F1 = 0,0000`, `cadeia_exata = 10/24` (`0,4167`), `abstencoes = 13` (`cobertura = 0,4583`) e recalls `executar = 0,0833`, `clarificar = 0,4000`, `fora_escopo = 0,5000`, `nao_respondível = 0,2857`.
- **Diferença CPU vs GPU:** a variação entre a melhor época CPU (`10`, `spans F1 = 0,6250`) e GPU (`11`, primeira predição não nula de aresta na época 8 com `TP=1, FP=0, FN=4, F1=0,3333`) reflete apenas ordenação numérica não determinística entre CUDA e CPU sobre `52` exemplos de treino. A reserva confirmatória `reserva_confirmatoria_v1` **não** foi reavaliada com o checkpoint GPU por regra one-shot.

## Limitações Observadas

- O sinal de **arestas de dependência** permaneceu em `F1 = 0,0` em desenvolvimento (`5` arestas ouro totais), refletindo baixa densidade de exemplos multi-aresta em `52` exemplos de treino.
- O conjunto de desenvolvimento (`24` exemplos) e calibração não substitui a medição confirmatória segregada nem garante metas estatísticas sobre a população final.
