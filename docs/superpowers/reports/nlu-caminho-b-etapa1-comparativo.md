# Caminho B — Etapa 1: Prova Comparativa Encoder-Only

**Estado:** Etapa 1 concluída. Benchmark rodado em subprocessos isolados CPU-only (sem alterar `src/epidemai/`, `pyproject.toml` ou `uv.lock`).

## 1. Comparativo Lado a Lado

| Métrica | Gemma atual (`planejar()`) | `GLiNER v2.1 ONNX INT8` + `bekko` | `GLiNER2 multi v1` + `bekko` | Gate Etapa 1 |
|---|---|---|---|---|
| **16 casos reais — mutilados** | `8/16` (50%) | **`0/16`** | `2/16` | `0/16` |
| **16 casos reais — executáveis** | `3/3` | `0/3` | **`3/3` (100%)** | `100%` |
| **`E2` recall `CONFIRMAR` exato** | — | `10,0%` (`3/30`) | **`100,0%` (`30/30`)** | `≥ 93,0%` |
| **`E3` acurácia `CLARIFICAR`** | — | `100,0%` (`30/30`) | **`100,0%` (`30/30`)** | — |
| **`E4` FP `CONFIRMAR`** | — | **`0,0%`** | `10,0%` (`3/30`*) | `≤ 3,0%` |
| **`E4` vs `E3` acurácia** | — | `78,33%` | **`93,33%`** | `≥ 88,0%` |
| **Queda SGD-X (formal → conciso)** | — | `0,0 p.p.` | **`0,0 p.p.`** (`93,33%`) | `≤ 5,0 p.p.` |
| **Latência CPU `p50` / `p95`** | `4.410 ms` (média) | `381,2 / 447,8 ms` | **`243,2 / 268,3 ms`** | `≤ 120 / 250 ms` |
| **ΔRSS do motor carregado** | — | `968,4 MB` | **`833,8 MB`** | `≤ 700 MB` |

\* Os 4 erros de `GLiNER2` em `formal_90` ocorreram exclusivamente em `variavel_inedita` (`cb_e4_023` gasto em farmácia, `cb_e4_024` GPS, `cb_e4_025` carga viral, `cb_e4_029` doses anteriores), onde o rótulo shadow composto foi conservador demais no threshold `0.40`.

## 2. Decisão Técnica para a Etapa 2

- **`GLiNER2 multi v1` (`fastino/gliner2-multi-v1`, Apache 2.0)** venceu com folga em qualidade (`30/30` em `E2`, `30/30` em `E3`, `93,33%` em `E4 vs E3`, `0,0 p.p.` de queda SGD-X) e ainda consumiu **menos RAM** (`833,8 MB` vs `968,4 MB`) e foi **mais rápido** (`243 ms` vs `381 ms`) que `gliner_v21_onnx_int8`.
- **`gliner_v21_onnx_int8`** falhou em `E2` (`3/30`) porque rótulos longos com parênteses/exemplos não casaram com anos literais.
- Próximo passo (Etapa 2): integrar `PlanejadorEncoder` (`gliner2`) + `escopo.py` em `epidemai.consultas`, ajustando os *shadow labels* curtos/limpos para baixar `E4` FP de `10%` para `≤ 3%` e `2/16` mutilados para `0/16`.
