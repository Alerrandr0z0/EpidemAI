# Caminho B — Preparação da Etapa 5 `v3` (`dev_b_v2`, `dev_calibracao_misto` e `dose_v3`)

**Estado:** pacotes `controle` e `candidata` gerados e validados offline em `experiments/nlu_caminho_b/dados_etapa5_v3/` (0 erros em `preflight_dados --estrito`, 0 colisões de disjunção e aprovação em `_validar_transferencia`). Pronto para treino pareado na GPU (`Par 1`, `seed 42`).

## 1. Artefatos e Hashes (`dados_etapa5_v3/`)

| Split | `n` | SHA-256 | Observação |
|---|---:|---|---|
| `treino_caminho_b.jsonl` | `5.490` | `a51554dff75071c89b5f4b0cb1c2a059e90c4a2b004eb34f514846c17561e702` | `4.000` base `v7` + `1.000` adicionais saneados + `490` `dose_v3` (`320` multis limpos, `160` arestas) |
| `treino_controle.jsonl` | `4.000` | `0cb50de409ad31661bebe42001bfd04a7b40f0e31e27ee2e3b6bfc147121c6f9` | Base `v7` inalterada |
| `dev_epoca.jsonl` | `150` | `4f5771642b4619a64836fd394443b04004926ea9ff69bc8d6b5792fb259558b5` | Seleção de época (`v7`) |
| `dev_calibracao.jsonl` | `300` | `01982961a1d02f667190aaadc40b619bdfed38a9c3f435696ce2e5ca69c17bc0` | `dev_calibracao_misto`: `150` `v7` + `150` *cross-family* (`30` arestas) |
| `dev_transferencia_b.jsonl` | `200` | `a0eed1389a1ca158bc1a3011be0bb33ed8ff9b53c5a7f8408c67fbbd6d8582ff` | `dev_transferencia_b_v2`: `40` inéditos + `100` 1-comp + `60` multi (`30` arestas) |

- **Pacotes Colab gerados:**
  - `pacote_cb_etapa5_controle.zip`: `941.903 bytes`, SHA-256 `5ef78a77c95d8c5ebfeef1f9cadb6a1dcfcb519c018facfbf1e9c7dfa4cfe602`
  - `pacote_cb_etapa5_candidata.zip`: `991.268 bytes`, SHA-256 `2a263e4d4dcc1412b6eecb2bd4a1afa3a4a6a7708d80eeac3bbc16f09b0b4278`

## 2. Baselines CPU em `dev_transferencia_b_v2` (`n = 200`, `a0eed138…`)

| Modelo | Cadeia exata | Spans F1 | Arestas F1 | Recall `executar` / `clarificar` / `fe` / `nr` / `doc` | `R1` (`n=40`) | Recibo |
|---|---:|---:|---:|---|---:|---|
| `d3_controle` | `59,00%` | `84,44%` | `40,91%` | `58,3 / 65,0 / 60,0 / 85,0 / 100,0%` | `22,50%` (`9/40`) | [baseline_d3_dev_b_v2.json](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/dados_etapa5_v3/baseline_d3_dev_b_v2.json) |
| `v1` (ep 9) | `78,50%` | `85,43%` | `60,87%` | `90,0 / 80,0 / 95,0 / 95,0 / 100,0%` | `5,00%` (`2/40`) | [resultado_v1_dev_b_v2.json](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/dados_etapa5_v3/resultado_v1_dev_b_v2.json) |
| `v2` (ep 13) | **`83,00%`** | **`88,80%`** | **`65,22%`** | `100,0 / 70,0 / 95,0 / 100,0 / 100,0%` | **`0,00%` (`0/40`)** | [resultado_v2_dev_b_v2.json](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/dados_etapa5_v3/resultado_v2_dev_b_v2.json) |

- `d3_controle` confirmado **não saturado** (`59,00%` cadeia exata, `40,91%` arestas F1, `22,50%` R1).
