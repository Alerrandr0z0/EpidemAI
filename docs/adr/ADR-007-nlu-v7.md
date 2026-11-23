# ADR-007 / RFC: Arquitetura do Pipeline de Construção e Auditoria do Corpus NLU v7 (K5)

| Campo | Valor |
| --- | --- |
| **Arquivo alvo** | `docs/adr/ADR-007-nlu-v7.md` |
| **Versão** | `1.1.7` (Endurecimento Pré-Piloto v7.1.7: Concorrência com flock, Pares Mínimos no Topo, Piloto de 100 itens) |
| **Status** | Aceito — parâmetros numéricos calibrados/congelados na Fase 1b |
| **Data** | 2026-11-21 |
| **Escopo** | Migração `v6 (K4 → K5)`, síntese, auditoria e protocolo de avaliação do corpus `v7` |
| **Contrato de dados** | `AnotacaoNLU 2.0.0` (normalização **Unicode NFC** obrigatória; offsets em **Unicode code points** sobre `str` Python; preserva `"nao_respondível"` — normalização ASCII adiada para bump `2.1.0`) |
| **Regime de validação** | **100% automatizado / 0% revisão humana** (`"revisao_humana_pct": 0.0` declarado em manifestos e relatórios) |

---

## 1. Contexto e Decisão Arquitetural

O construtor posicional anterior apresentava defeitos estruturais que enfraqueciam a medição de generalização: alocação gulosa de topologias gerando correlação entre classe e aridade, concentração sintética por classe/origem, conectivos repetitivos em spans posicionais e triagem `K4 → K5` limitada por cortes intra-classe inflados e ausência de leitura universal em `executar`.

**Decisão:** Adotar a **arquitetura híbrida orientada por contrato** do `ADR-007`, operacionalizada para o ambiente local disponível:

* **Governança determinística (Python + HiGHS):** contrato Pydantic em `desenho_experimental.json`, plano testemunha persistido via `scipy.optimize.milp`, alinhamento de marcadores inline `[[c0|...]]` em Unicode NFC (code points), integridade SHA-256, proveniência ortogonal (`origem_dado`, `metodo_validacao`, `revisao_humana`), quarentena e gates de auditoria/descontaminação.
* **Sinais locais densos e Cross-Encoder/NLI (zero quota de rede, perfil 8 GB RAM):**
  * Recuperação densa nos 4 manuais 2024: `hotchpotch/bekko-embedding-v1-a25m` com `max_seq_length=384` (Pico RSS ~`0,86 GB`);
  * Verificação semântica e pertinência/sustentação sequencial (carregamento e descarga um a um com `gc.collect()`, Pico RSS <= `1,4 GB`): `unicamp-dl/mMiniLM-L6-v2-pt-v2` (XLM-R `bfloat16`) e `onnx-community/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX` (`model_int8.onnx` com hipótese declarativa), mais `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` como consenso auxiliar;
  * Backbone do NLU treinado separadamente (Colab/Kaggle GPU): `Itau-Unibanco/NorBERTo-base`.
* **Realização e julgamento LLM em lotes com disciplina de quota:** execução por subagentes em baixa concorrência (`<= 2` em paralelo), 10–20 itens por lote e persistência imediata em caches imutáveis em disco.

---

## 2. Correções Obrigatórias Integradas (Versão `1.1.5`)

1. **Viabilidade do MILP em partições de 150 itens e separação de `dev_cal_limiares`:**
   * `dev_calibracao.jsonl` (`150` itens inteiros) **não** é fatiado ao meio; permanece integral para calibração de abstenção/ablação.
   * `dev_cal_limiares.jsonl` é gerado como artefato auxiliar separado (fora de `PAPEIS_V7`, usado apenas na Fase 1b e excluído da avaliação final).
   * Piso de `familia_id` nas agregações reportáveis: `>= 30` em `treino` (`4.000`) e `reserva_confirmatoria` (`1.000`); **`>= 24` por decisão e `>= 20` por aridade** nas partições de `150` itens (`dev_interno`, `dev_calibracao`, `holdout_externo`), emitindo aviso diagnóstico (`aviso_amostra_pequena`) e IC bootstrap agrupado para topologias raras (`misto`, `reversa`) e sub-estratos.
2. **Varredura limpa de 100% dos 9.517 componentes `v6` (sem `__sem_hist__` e incluindo `executar`):**
   * `migracao_semantica_v7.py` executa a varredura densa local (`bekko-embedding-v1-a25m` + `bge-reranker-v2-m3` + `LogisticRegression` OOF com `StratifiedGroupKFold(groups=familia_id)`) sobre todos os **9.517 componentes**, reaproveitando os julgamentos cegos já em cache e enviando aos subagentes em lote apenas os remanescentes + o delta recém-descoberto.
3. **Disciplina anti-`429` e *Round-Trip* em 2 níveis:**
   * Concorrência máxima `<= 2`, `15–25` itens por lote, gravação incremental em cache JSONL imutável.
   * Nível 1 (`100%` dos itens, `0` quota): alinhador NFC/code-point + `trecho_saneado_v6` + consenso Cross-Encoder local.
   * Nível 2 (*Round-Trip* por LLM em lote): `100%` das partições críticas pequenas (`dev_interno`, `dev_calibracao`, `holdout_externo` = `450` itens) + amostra estratificada de pares mínimos e topologias raras do `treino`.
4. **Honestidade de linhagem única LLM + validação empírica da camada `c` na Fase 1a:**
   * Os manifestos registram `"natureza_holdout": "sintetico_mono_familia_llm_verificado_local_v7"` e declaram nos riscos residuais que a geração textual compartilha a família fundacional do harness, mitigada por registros/blueprints disjuntos por partição, verificação local por modelos independentes (`mMiniLM-L6-v2-pt-v2`, `mDeBERTa-v3-base-xnli-ONNX`) e backbone discriminativo `NorBERTo-base`.
   * Na Fase 1a, avalia-se o controle negativo documental (`100` fáceis + `100` difíceis) por **IC Wilson (95%)**, congelando na Fase 1b o verificador vencedor.
5. **Cinco alavancas + quatro métricas de diversidade anti-mode-collapse (`v1.1.6`):**
   * *Alavancas:* Blueprints enxutos com densidade variável de slots (`minima`, `media`, `completa`, `eliptica_historico`); contraste forçado intra-lote (`15–20` itens por chamada com aberturas, comprimentos e canais distintos); lista rolante de aberturas proibidas (`> 2%` bigramas/trigramas iniciais); ancoragem em parágrafos distintos reais dos `8.141` blocos dos manuais 2024; e quotas explícitas de `25%` por estilo (`telegrafico_chat`, `coloquial_tecnico`, `formal_institucional`, `indireto_eliptico_historico`) com auditoria de taxa de rejeição por estilo (limite `3x`).
   * *Métricas automáticas (em `auditoria_vazamento_v7.py`):* `Distinct-2 / Distinct-3` (e razão últimos 100 vs primeiros 30), concentração dos `top-5` trigramas iniciais (`<= 20%`), percentis de comprimento `p10/p50/p90` e similaridade média ao vizinho mais próximo (`NN-cosseno`).

---

## 3. Política de 4 Estratos (`v6 -> v7`) e Módulos

* **Estrato 1 (`consenso K4`):** mantido no `treino`.
* **Estrato 2 (`descoberta documental`):** intenção documental cega + evidência literal $\varnothing \neq E_{\text{citadas}} \subseteq E_{\text{recuperadas}}$ + camadas `b`/`c` sustentadas → promovido ao `treino`.
* **Estrato 3 (`reclassificação intra-K4`):** quarentena por padrão; entra via plano testemunha alternativo `plano_testemunha_estrato3.json` se aprovado em `dev_calibracao` pela regra de bootstrap agrupado.
* **Estrato 4 (`ambiguidade / falha`):** isolado em `conjunto_ambiguo_v6.jsonl` (nunca no `treino`).

### Módulos Entregues neste Pipeline
1. `experiments/dataset_analitico/schema_desenho_v7.py` — schema Pydantic + solver `scipy.optimize.milp` 3D com planos testemunha persistidos + Cramér's $V$.
2. `experiments/dataset_analitico/particoes_nlu_v7.py` — invariância NFC/code-point, checagem pré-`pos[dep]` de DAG, proveniência ortogonal compatível e auditoria de manifestos.
3. `experiments/dataset_analitico/cobertura_nlu_v7.py` — cobertura 3D pós-filtros/descontaminação, pisos de `familia_id` (`30` / `24`/`20`) e Cramér's $V$.
4. `experiments/dataset_analitico/auditoria_vazamento_v7.py` — IC Wilson 95%, *Shortcut Probe* (`StratifiedGroupKFold`), descontaminação densa cega contra o holdout com pool de reserva e dedup por esqueleto mascarado com teto $k$.
5. `experiments/dataset_analitico/alinhador_spans_v7.py` — normalização NFC + parse determinístico de `[[c0|...]]` em code points + validação `trecho_saneado_v6`.
6. `experiments/dataset_analitico/migracao_semantica_v7.py` — varredura densa local sobre 100% dos 9.517 componentes `v6`, intenção cega + 3 camadas verificadas, controle negativo `100+100`, 4 estratos e `conjunto_ambiguo_v6.jsonl`.
7. `experiments/dataset_analitico/recursos_blueprint_v7.py`, `planejador_blueprints_v7.py`, `realizador_llm_v7.py`, `filtro_qualidade_v7.py` e `construir_corpus_v7.py` — planejamento testemunha MILP, ordem reversa preservada, dependência anafórica, pares mínimos contrafactuais, realização inline e filtragem em 2 níveis com `conjunto_ambiguo_v7.jsonl`.
8. `experiments/dataset_analitico/tempo_canonico_v7.py` — calendário CDC MMWR em `stdlib`, envelopes temporais disjuntos com folga e DCT por papel, renderização multi-formato e validação temporal pós-LLM.

---

## 4. Adendo v1.1.7 — Endurecimento Pré-Piloto (Aprovado)

* **Contrato `AnotacaoNLU 2.0.0` e regime de validação:** preserva `"nao_respondível"` no contrato canonizado (normalização tolerante de `"nao_respondivel"` ASCII apenas na leitura de saídas LLM/juízes em `filtro_qualidade_v7.py`) e mantém **100% automatizado / 0% revisão humana (`"revisao_humana_pct": 0.0`)**.
* **Tempo canônico CDC MMWR (`stdlib`) e envelopes disjuntos:** implementação pura em `datetime.date` (`Week(2026, 1).startdate() == date(2026, 1, 4)`, `Week(2025, 1).startdate() == date(2024, 12, 29)`, SE 53/2020 terminando em `2021-01-02`), sem alterar `uv.lock`; cada um dos 6 papéis opera em envelope ISO-8601 fechado com folga $\ge 7$ dias e `data_referencia` (DCT) própria em 6 formatos (`se_faixa`, `trimestre_semestre`, `faixa_meses`, `mes_isolado`, `dd_mm`, `relativo`).
* **Geografia IBGE oficial com lazy loading:** mantém o snapshot oficial (`27` UFs, `5.571` municípios, `17.462` bairros Censo 2022) com carregamento preguiçoso via PEP 562 (**zero leitura de disco no `import`**), move `PA` para `treino` (cobertura da Região Norte mantendo disjunção das 27 UFs) e endurece `detectar_vazamento_local_texto` com normalização sem acento, case-insensitive e checagem do par `(bairro, municipio)` sem falsos positivos em prosa médica ou preposição `"para"`.
* **Rótulos K5, CLAMBER, Fatorial Discursivo e OOD:** adiciona matriz de compatibilidade `combinacao_executar_compativel` (`agravo × métrica × subgrupo × granularidade`, bloqueando redundâncias como UTI×UTI e taxas sem denominador populacional), taxonomia CLAMBER de `clarificar` com unicidade cross-density (`ausencia_slot` restrita a slots obrigatórios; `n_interpretacoes >= 2` e `leituras_possiveis` apenas nos tipos não baseados em ausência), desenho fatorial balanceado `(dependente | independente) × (explicita | implicita)` com `canal`/`modo_relacao` idênticos em pares mínimos, e `distancia_ood` (`near` vs `far`) com famílias disjuntas sem quase-sinônimos.
* **Verificação determinística 100% pós-LLM:** valida em todos os splits vazamento local (normalizado), vazamento temporal contra o envelope do papel, proibição de conectivo explícito no modo `implicita`, presença/omissão coerente de slots textuais, `.split("\n")` em leitores JSONL e descarte atômico de pares mínimos incompletos.
