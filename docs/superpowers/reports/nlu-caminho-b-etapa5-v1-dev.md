# Caminho B — Etapa 5 (v1 em modo `dev`)

**Estado:** `NorBERTo` candidata v1 (época 9, `seed 42`) instalada para testes locais em `dev` (`data/models/nlu-caminho-b-v1/`). Promoção para produção continua bloqueada até fechamento da calibração mista e confirmação ponta a ponta (Etapa 6).

## Artefato instalado em `dev` (não versionado)

- Checkpoint enxuto (`fp16`, sem estado de otimizador/RNG): `data/models/nlu-caminho-b-v1/melhor_fp16.pt` (`316,12 MB`)
  - SHA-256: `eb50b4e1e35eade501808ce60b6fbc835de5c5dd076b07f8afd26a04eee5e36b`
  - Origem (com otimizador, `1,58 GB`): `/tmp/opencode/etapa5-avaliacao-candidata/melhor_fp16.pt` (SHA-256 `69fec8333992c4c45bb5964f4f26e8a5d3a5891309df8741f8036c0010c5df1b`)
- Configuração: `data/models/nlu-caminho-b-v1/config_treino.json` (SHA-256 `dc001eb36367dd65ce59c682c56bb608acfa7a5e1372b87c520f861fe567bebe`)

## Resultados medidos da v1

### 1. `dev_transferencia_b.jsonl` (150 itens, 40 variáveis inéditas)

| Métrica | Baseline `d3_controle` | **Candidata v1 (`NorBERTo` ep 9)** | Delta |
|---|---:|---:|---:|
| Cadeia exata | `58,67%` | **`84,00%`** | `+25,33 p.p.` |
| Spans F1 | `88,17%` | **`90,27%`** | `+2,10 p.p.` |
| Arestas F1 | `22,22%` | **`66,67%`** | `+44,45 p.p.` |
| Recall `executar` / `clarificar` / `fora_escopo` / `nao_respondível` / `documental` | `55,0 / 66,7 / 60,0 / 80,0 / 100,0%` | **`90,0 / 93,3 / 93,3 / 100,0 / 100,0%`** | todos `≥ 90%` |
| `R1` (inédito → `documental`, n=40) | `22,50%` (`9/40`) | **`5,00%` (`2/40`)** | `-17,50 p.p.` |

### 2. Ponta a ponta em `benchmark_180.jsonl` (`NLU + RoteadorHibridoNLU + PlanejadorEncoder + Scope Gate`)

Arquivo: `experiments/nlu_caminho_b/resultado_etapa5_cb_norberto_v1_benchmark180.json`.

| Métrica | Etapa 4 (`d3_controle`) | **Candidata v1 (`NorBERTo` ep 9)** | Delta |
|---|---:|---:|---:|
| **Acurácia global** | `76,11%` | **`90,00%`** | **`+13,89 p.p.`** |
| `E1_documental → RAG` | `100,00%` | `96,67%` | `-3,33 p.p.` |
| `E2_executavel → CONFIRMAR` exato | `33,33%` | **`66,67%`** | `+33,34 p.p.` |
| `E3_clarificar → CLARIFICAR` | `70,00%` | **`93,33%`** | `+23,33 p.p.` |
| `E4_fora_catalogo → NAO_RESPONDIVEL` | `86,67%` | **`96,67%`** | `+10,00 p.p.` |
| `E5_epistemico_nr → NAO_RESPONDIVEL` | `83,33%` | **`90,00%`** | `+6,67 p.p.` |
| `E6_fora_escopo → FORA_ESCOPO` | `83,33%` | **`96,67%`** | `+13,34 p.p.` |
| `R1` (`E4 → RAG`) | `13,33%` (`4/30`) | **`3,33%` (`1/30`)** | `-10,00 p.p.` |
| `R2` (`E4/E5/E6 → CONFIRMAR`) | `0,00%` (`0/90`) | `2,22%` (`2/90`) | `+2,22 p.p.` |
| NLU CPU `p50 / p95` | `47,13 / 57,38 ms` | **`53,38 / 130,89 ms`** | dentro do teto |
| ΔRSS total | `1699,44 MB` | **`925,76 MB`** | `< 1,2 GB` |

## Como subir em `dev` (flags explícitas, default de produção inalterado)

```bash
export EPIDEMAI_NLU_ATIVO=true
export EPIDEMAI_PLANEJADOR_MODO=encoder
export EPIDEMAI_NLU_CHECKPOINT=data/models/nlu-caminho-b-v1/melhor_fp16.pt
export EPIDEMAI_NLU_CONFIG=data/models/nlu-caminho-b-v1/config_treino.json
export EPIDEMAI_NLU_SHA256=eb50b4e1e35eade501808ce60b6fbc835de5c5dd076b07f8afd26a04eee5e36b
export EPIDEMAI_NLU_BASE=/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/pacote_v7_s42/modelo
export EPIDEMAI_NLU_REVISAO=db73446f89c96044863ea05a39f680524b84bccb
export EPIDEMAI_NLU_LIMIAR_CONFIANCA=0.65
# Aponte EPIDEMAI_CAPACIDADES para o catálogo do provedor ao testar consultas:
# export EPIDEMAI_CAPACIDADES=/caminho/para/capacidades.json
make subir   # ou: make serve
```
