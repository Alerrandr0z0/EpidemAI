# Caminho B — Etapa 0: Benchmark Ponta a Ponta (180 casos) e Baseline Real

**Estado:** Etapa 0 concluída e auditada. **0 alterações** em `src/epidemai/`, `pyproject.toml`, `uv.lock` ou caches v7.

## 1. Artefatos e Disjunção

- Benchmark: [`experiments/nlu_caminho_b/benchmark_180.jsonl`](../../../experiments/nlu_caminho_b/benchmark_180.jsonl)
  - SHA-256: `5ccf7dd6f24c19951a5c158d47d492aa495c539f61d63d309ada4bed0bf578ba`
  - Composição: **180 casos** (30 × 6 estratos: `E1_documental`, `E2_executavel`, `E3_clarificar`, `E4_fora_catalogo`, `E5_epistemico_nr`, `E6_fora_escopo`), balanceados em **90 `cat_srag_minimo` + 90 `cat_multi_vigilancia`**.
  - `E4_fora_catalogo` (30): 6 `filtro_extra`, 4 `negacao`, 6 `metrica_derivada`, 4 `comparacao_multiplos`, 10 `variavel_inedita`.
  - `E2_executavel` (30): `12/30` com `menciona_escopo_fixo=True`; `30/30` passam em `op.validar_argumentos()`.
  - `E1_documental` (30): `0/30` casam `_documental_direto`.
  - **Disjunção:** **0 colisões** (ID, `familia_id` e texto normalizado) contra `cache_treino.jsonl`, `cache_dev_interno.jsonl`, `cache_dev_calibracao.jsonl`, `cache_reserva_confirmatoria.jsonl`, `eval_cross.zip/holdout_150.jsonl` e `eval_cross.zip/reserva_970.jsonl`.

## 2. Baseline 1 — Sistema Atual (sem NLU, Gemma planejador)

- `E1_documental` coberto por `_documental_direto`: **`0/30`** (`30/30` pagam chamada ao Gemma planejador).
- Suporte nativo a `NAO_RESPONDIVEL` por catálogo: **ausente**.
- Prova real de 16 casos ([desacoplamento-planejador-real.json](desacoplamento-planejador-real.json)): **`8/16` (50%) propostas mutiladas indevidas**, latência média **`4,41 s`**.

## 3. Baseline 2 — B-Ingênuo (`d3_controle` época 14 em CPU)

Avaliado em CPU (`3` warmups + `180` inferências, [`baseline_etapa0.json`](../../../experiments/nlu_caminho_b/baseline_etapa0.json)):
- **Latência CPU aquecida:** média **`38,04 ms`**, **`p50 = 37,03 ms`**, **`p95 = 47,78 ms`** (bem abaixo do teto `80 / 150 ms`).

| Estrato (n=30 cada) | `documental` | `executar` | `clarificar` | `nao_respondível` | `fora_escopo` | `absteve` / `multi` |
|---|---:|---:|---:|---:|---:|---:|
| `E1_documental` | **30** | 0 | 0 | 0 | 0 | 0 |
| `E2_executavel` | 3 | **10** | **15** | 1 | 1 | 0 |
| `E3_clarificar` | 6 | 4 | **18** | 1 | 1 | 0 |
| `E4_fora_catalogo` | **4 (`R1=13,3%`)** | **14 (46,7%)** | **9 (30,0%)** | 3 (10,0%) | 0 | 0 |
| `E5_epistemico_nr` | 1 | 0 | 1 | **25** | 1 | 2 (`absteve`) |
| `E6_fora_escopo` | 4 | 0 | 1 | 0 | **23** | 2 (`multi`) |

### Leituras-chave do Baseline 2
1. **`E1_documental` = `30/30` (100%)** e **`E5` / `E6` = `25/30` e `23/30`**: o encoder já economiza 100% das chamadas documentais ao planejador.
2. **Resíduo `R1` (`E4 → documental`) = `4/30` (`13,33%`)** e **`E4 → clarificar` = `9/30` (`30,00%`)**: confirma numericamente os dois pontos cegos previstos no plano (sem o Scope Guard em `clarificar` e sem o alinhamento cirúrgico da Etapa 5, 43,3% de `E4` nem chegaria a `executar`).
3. **`E2_executavel → clarificar` = `15/30` (50%)**: o modelo v7 atual ainda envia metade de pedidos executáveis curtos/coloquiais fora do template de treino para `clarificar` (especialmente em `cat_multi_vigilancia`), reforçando a necessidade de medir a Etapa 4 antes de decidir pela Etapa 5.
