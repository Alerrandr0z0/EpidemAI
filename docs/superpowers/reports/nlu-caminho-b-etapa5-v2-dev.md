# Caminho B — Etapa 5 (`v2` em modo `dev`)

**Estado:** `NorBERTo` candidata `v2` (época 13/15, `seed 42`) avaliada localmente em `dev`. **Não promovida**: falhou nos gates estruturais da Etapa 5 (`arestas_f1 >= 90%`, `spans_f1 >= 95%`, `clarificar >= 90%`), além de pendente a segunda semente (`seed 1337`) e a redução de RAM/latência da Etapa 6.

## Artefato instalado em `dev` (não versionado)

- Checkpoint enxuto (`fp16`): `data/models/nlu-caminho-b-v2/melhor_fp16.pt`
  - SHA-256: `439eeca80d900b424dfdcb28e6ff4845eb7b79a366b2aed35ffd498bde911b3c`
- Configuração: `data/models/nlu-caminho-b-v2/config_treino.json`
  - SHA-256: `21475e1246fa915cc80e5de488b6cd1f2a35f01e303dad086d12846c496e8ff4`
- Manifesto de treino utilizado (`5.250` exemplos): SHA-256 `28f1387e210a484f5c8d4779d21119bc611790f7dcfc733c535162ff4f6f7ff7`

## Resultados medidos

### 1. `dev_transferencia_b.jsonl` (`n = 150`, `sha256_split = edd1e42afed367fc87cf95b1fea66922c5aaac134316da5459f8640f3b6226fa`)

| Métrica | `d3_controle` | `v1` (ep 9) | **`v2` (ep 13)** | Recibo |
|---|---:|---:|---:|---|
| Cadeia exata | `58,67%` | `84,00%` | **`88,00%`** | [resultado_v2_dev_transferencia_b.json](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/dados_etapa5/resultado_v2_dev_transferencia_b.json) |
| Spans F1 | `88,17%` | `90,27%` | **`90,48%`** | [resultado_v1_dev_transferencia_b.json](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/dados_etapa5/resultado_v1_dev_transferencia_b.json) |
| Arestas F1 | `22,22%` | **`66,67%`** | `54,55%` | [baseline_d3_dev_transferencia_b.json](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/dados_etapa5/baseline_d3_dev_transferencia_b.json) |
| Recall `executar` | `55,00%` | `90,00%` | **`100,00%`** | — |
| Recall `clarificar` | `66,67%` | **`93,33%`** | `86,67%` | — |
| `R1` (`inédito → documental`, `n=40`) | `22,50%` (`9/40`) | `5,00%` (`2/40`) | **`0,00%` (`0/40`)** | — |

- **Diagnóstico com spans oráculo (gold spans fornecidos à cabeça de dependência):** `v2` atingiu **`71,43%`** (`TP=5, FP=1, FN=3`) contra **`66,67%`** (`TP=5, FP=2, FN=3`) da `v1`, mostrando que a queda de `arestas_f1` ponta a ponta decorreu do colapso de segmentação BIO em composições coordenadas, não de regressão isolada da cabeça de arestas.

### 2. Ponta a ponta em `benchmark_180.jsonl` (`NLU + RoteadorHibridoNLU + PlanejadorEncoder + Scope Gate`)

Arquivo: [resultado_etapa5_cb_norberto_v2_benchmark180.json](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/resultado_etapa5_cb_norberto_v2_benchmark180.json).

- **Acurácia global (`tau = 0.0`):** **`97,22%`** (`175/180`), `R1 = 0,00%` (`0/30`), `R2 = 0,00%` (`0/90`).
- **Seletivo (`tau = 0,65`):** `95,00%` cobertura (`171/180`), **`100,00%`** acurácia entre aceitos, **`0,00%`** erro crítico.
- **Latência CPU (`p50 / p95`):** NLU **`44,91 / 54,99 ms`**, planner analítico `325,47 / 353,85 ms`.
- **Memória (`ΔRSS`):** `1.631,29 MB` (acima do teto de `1,2 GB` previsto para a Etapa 6).
