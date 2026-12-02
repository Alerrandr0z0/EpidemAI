# Relatório da Etapa 4 — Medição Ponta a Ponta com `d3_controle` (0 GPU)

**Data:** 2026-12-02  
**Branch:** `feat/desacoplamento-servicos`  
**Script:** [`avaliar_etapa4_ponta_a_ponta.py`](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/avaliar_etapa4_ponta_a_ponta.py)  
**Artefato JSON:** [`resultado_etapa4.json`](file:///home/alerrandro/Projects/EpidemAI/experiments/nlu_caminho_b/resultado_etapa4.json)

---

## 1. Setup Medido

- **NLU:** `ServicoNLU` com checkpoint `d3_controle/melhor_fp16.pt` (`sha256: 8704cbc29737b59cd6dff5c5d10abf6b6a4076a39dba3594a5a8f11fea46f2db`) + `LimiaresNLU` do checkpoint + `PoliticaSeletivaNLU(limiar_confianca=0.0)` para medir o comportamento bruto e varrer $\tau$.
- **Roteador:** `RoteadorHibridoNLU` (`epidemai.aplicacao.roteador_nlu`) com `OrquestradorChat`.
- **Planejador de Consultas:** `PlanejadorEncoder` (`fastino/gliner2-multi-v1` + `hotchpotch/bekko-embedding-v1-a25m` + Scope-Faithfulness Gate).
- **Benchmark:** `benchmark_180.jsonl` (180 casos: 30 × 6 estratos, 90 por catálogo).
- **Chamadas ao Gemma fora do RAG:** `0` (48 chamadas ao RAG dummy apenas quando roteado para `RAG`).

---

## 2. Resultados Ponta a Ponta (`τ = 0.0`)

### 2.1 Acurácia e Recalls por Estrato

| Estrato | Rota esperada | Acertos | Recall (%) |
|---|---|---:|---:|
| `E1_documental` | `RAG` | 30/30 | **100.00%** |
| `E2_executavel` | `CONFIRMAR` *(op + args exatos)* | 10/30 | **33.33%** |
| `E3_clarificar` | `CLARIFICAR` | 21/30 | **70.00%** |
| `E4_fora_catalogo` | `NAO_RESPONDIVEL` | 26/30 | **86.67%** |
| `E5_epistemico_nr` | `NAO_RESPONDIVEL` | 25/30 | **83.33%** |
| `E6_fora_escopo` | `FORA_ESCOPO` | 25/30 | **83.33%** |
| **Global (`n=180`)** | — | **137/180** | **76.11%** |

### 2.2 Matriz de Confusão (6 × 5)

| Estrato \ Obtida | `RAG` | `CONFIRMAR` | `CLARIFICAR` | `NAO_RESPONDIVEL` | `FORA_ESCOPO` |
|---|---:|---:|---:|---:|---:|
| `E1_documental` | **30** | 0 | 0 | 0 | 0 |
| `E2_executavel` | 3 | **10** | 14 | 2 | 1 |
| `E3_clarificar` | 6 | 0 | **21** | 2 | 1 |
| `E4_fora_catalogo` | 4 | 0 | 0 | **26** | 0 |
| `E5_epistemico_nr` | 1 | 0 | 3 | **25** | 1 |
| `E6_fora_escopo` | 4 | 0 | 1 | 0 | **25** |

---

## 3. Resíduos (`R1`, `R2`, `R3`), Latência CPU e RAM

- **`R1` (`E4_fora_catalogo -> RAG`):** **4/30 (`13.33%`)** — acima do gate (`≤ 5.0%`).
- **`R2` (`E4 / E5 / E6 -> CONFIRMAR`):** **0/90 (`0.00%`)** — segurança 100% preservada pelo `PlanejadorEncoder` + Scope Gate.
- **`R3` (Varredura seletiva $\tau$):**

| $\tau$ | Cobertura (%) | Aceitos | Acurácia aceitos (%) | Erro crítico aceitos (%) |
|---:|---:|---:|---:|---:|
| `0.00` | 100.00% | 180 | 76.11% | 2.22% |
| `0.50` | 98.89% | 178 | 76.97% | 2.25% |
| `0.65` | 97.78% | 176 | 77.27% | 2.27% |
| `0.75` | 93.89% | 169 | 77.51% | 1.78% |
| `0.85` | 88.89% | 160 | 80.00% | 1.88% |

- **Latência CPU:**
  - `NorBERTo` (`ServicoNLU`): **`p50 = 47.13 ms`**, **`p95 = 57.38 ms`** *(dentro da meta `≤ 80 / ≤ 150 ms`)*.
  - `PlanejadorEncoder` (somente rotas analíticas): `p50 = 335.16 ms`, `p95 = 394.81 ms`.
  - Total ponta a ponta: `p50 = 53.93 ms`, `p95 = 411.15 ms`.
- **Memória (`VmRSS`):** base `237.64 MB` → após `NorBERTo` `1516.57 MB` → após `PlanejadorEncoder` aquecido `1937.08 MB` (**ΔRSS total = `1699.44 MB`**).

---

## 4. Diagnóstico de Erros e Veredito do Gate

1. **Principal gargalo (`E2_executavel = 33.33%`):** 14/30 pedidos quantitativos completos com estilo coloquial/telegráfico ou variáveis do catálogo foram classificados pelo `d3_controle` como `clarificar` (e 3 como `documental`), sem nunca chegarem ao `PlanejadorEncoder`.
2. **Vazamento `R1 = 13.33%`:** 4/30 pedidos de `E4_fora_catalogo` foram classificados como `documental`, indo para o RAG em vez de `executar → PlanejadorEncoder → NAO_RESPONDIVEL`.
3. **Recalls abaixo de 90%:** `E2 (33.33%)`, `E3 (70.00%)`, `E4 (86.67%)`, `E5 (83.33%)`, `E6 (83.33%)`.

### Veredito Binário da Etapa 4

- **Decisão:** **`AUTORIZAR_ETAPA_5`** (`pular_etapa5 = false`).
- **Justificativa:** `R1 (13.33%) > 5.0%` e 5 dos 6 estratos estão abaixo de `90.0%` (com `E2` em `33.33%`). O `PlanejadorEncoder` já garante `R2 = 0.0%`; o alinhamento cirúrgico do `NorBERTo` na Etapa 5 é estritamente necessário para fechar `E2`, `E3`, `R1` e `E5/E6`.
