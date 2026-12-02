# Fechamento Formal da Rodada D3 (`nlu-v7`)

**Estado:** rodada **encerrada sem promoção** e **sem execução do Par 2 (`seed 1337`)**.
Nenhuma alteração foi feita em `src/epidemai/`, caches de treino, `τ` ou limiares de produção.

## 1. Resultados no Google Drive (`e41-d3-retomada-20261201/`)

| Braço (`seed 42`, paciência 3) | GPU / Época escolhida | `dev_interno` (n=150) | `dev_calibracao` (n=150) | `dev_aprendizagem` (n=40) | NR recall (`dev_aprendizagem`) | Política seletiva (`τ` / cob. em `dev_cal`) |
|---|---|---:|---:|---:|---:|---|
| **D3 Controle** (`pesos_perda.decisao = 1.0`) | 7.707,7s T4 / **ep 14** (de 15) | 145/150 (96,67%) | 136/150 (90,67%) | **38/40 (95,00%)** | **23/23 (100,0%)** | `τ = 0,90` / 56,67% |
| **D3 Candidata** (`pesos_perda.decisao = 1.3`) | 6.195,5s T4 / **ep 6** (parou ep 9) | 142/150 (94,67%) | 137/150 (91,33%) | **37/40 (92,50%)** | **23/23 (100,0%)** | `τ = 0,50` / 97,33% |

- **Spans / Arestas em `dev_aprendizagem` (n=40):** Controle `98,45% / 98,73%`; Candidata `98,45% / 96,30%`.
- **Comparação pareada (`dev_aprendizagem`, n=40):** `both_ok = 37`, `controle_only = 1` (`v7_bp_dev_interno_00145`, aresta extra `c1 -> c0` na candidata), `candidata_only = 0`, `both_bad = 2` (`00130`, `00139`).
- **Deltas nos gates pré-registrados:**
  - Cadeia exata: **`-2,50 p.p.`** (gate exigia `≥ +5,0 p.p.`) → **REPROVADO**;
  - Recall `nao_respondível`: **`0,00 p.p.`** (gate exigia `≥ +10,0 p.p.`) → **REPROVADO**.

## 2. Diagnóstico Crítico

1. **Sensor saturado no teto:** `dev_aprendizagem` (40 IDs fatiados de `dev_interno`) já tinha **`38/40 (95,00%)`** de cadeia exata e **`23/23 (100,0%)`** de recall `nao_respondível` no próprio `D2` antes do pré-registro de `D3`. Exigir `+10 p.p.` sobre `100,0%` era matematicamente impossível.
2. **Inferência diagnóstica rápida `D2 (ep 8)` vs `d3_controle (ep 14)` em `holdout_150_cross` (CPU):**
   - `D2 (ep 8, limiares D2)`: cadeia `76/150 (50,67%)`, spans `96,90%`, arestas `90,51%`, `nao_respondível` `18/89 (20,2%)`, `taxa_indevidas_aceitos` `9,72%`.
   - `d3_controle (ep 14, limiares próprios)`: cadeia `76/150 (50,67%)`, spans `98,40%`, arestas `90,12%`, `clarificar` `94,6%`, `fora_escopo` `97,7%`, `documental` `96,6%`, `nao_respondível` **`19/89 (21,3%)`**, `taxa_indevidas_aceitos` `4,48%`.
   - `d3_controle (ep 14, limiares D2)`: cadeia `78/150 (52,00%)`, spans `98,68%`, arestas `88,96%`, `nao_respondível` **`22/89 (24,7%)`**, `documental` `98,3%`.

## 3. Encaminhamento

- A rodada `D3` está encerrada definitivamente sem Par 2 (`seed 1337`).
- O projeto segue para o **Caminho B** ([nlu-caminho-b-hibrido.md](../plans/nlu-caminho-b-hibrido.md)): o `NorBERTo` assume intenção, estrutura e impossíveis epistêmicos universais (onde já opera em `94%–98%`), enquanto a disponibilidade de variáveis/filtros/fontes passa para o binding encoder-only e o Scope-Faithfulness Gate em `epidemai.consultas`.
