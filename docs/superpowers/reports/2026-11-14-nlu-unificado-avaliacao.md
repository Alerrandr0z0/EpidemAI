# Relatório de Avaliação Confirmatória Segregada — NLU Unificado v1

- **Data UTC da execução única:** `2026-11-14T20:40:29Z` – `2026-11-14T20:40:39Z` (`liberação: 2026-11-14T20:40:00Z`)
- **Executor sob custódia segregada:** subagente `5d5859ff-3205-4201-8844-3b174a45e3dc` via [avaliar_nlu_cli.py](file:///home/alerrandro/Projects/EpidemAI/experiments/dataset_analitico/avaliar_nlu_cli.py) (`modo_avaliacao = checkpoint_congelado_offline`, `tokenizer_snapshot_completo = true`, `falhas_tecnicas = 0`)
- **Checkpoint congelado:** `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/artefatos/melhor.pt` (`melhor_epoca_checkpoint = 10`, SHA-256 `be9bf0fd023f5607c7dde56f4ef57b8e0d56946fbc03e1afb6c3b21da42cf107`)
- **Limiares congelados:** `{"bio": 0.4, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.1}` (`sha256_limiares = b482c49e016c18fdba454026d1f26718e6d0c51b49e5cda88f11b3223432340c` conferido pelo protocolo)
- **Protocolo v1.2.0:** [protocolo_avaliacao_confirmatoria.json](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/protocolo_avaliacao_confirmatoria.json) (`SHA-256 = 4b3ab6fd8fcda8758c13b37d630732a11b8f1e78d0a6a6c6ecf747a25060a46f`)
- **Resultado agregado JSON:** [resultado_avaliacao_confirmatoria.json](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/resultado_avaliacao_confirmatoria.json) (`SHA-256 = cb45f99203c979137c08c1910f6d7cee8b53883807a0e83edc1c3407bdf88bb4`)
- **Custódia verificada:** `/home/alerrandro/opencode-auditoria-nlu/reserva_confirmatoria_v1/registro_custodia.json` (`SHA-256 = 64f118d5b71fc9cb9aa2edc44f295ef48bd2788b471c3456428753e633055d02`), contendo **36 exemplos** (`32` primários sorteados com semente `20261114` + `4` globais secundários `av-033..av-036`), sem qualquer leitura ou ajuste posterior à execução.

## 1. Desenho Estatístico vs. Desempenho Empírico (Separação Obrigatória)

É essencial distinguir **precisão estatística da estimativa sob o desenho adotado** de **desempenho empírico do modelo**:

1. **Precisão estatística (`finito`):** sob o desenho finito estratificado pré-registrado em [catalogo_confirmatorio.json](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/catalogo_confirmatorio.json) (`SHA-256 canônico = 8d7b52e30d2ac121b20dbb0fc33fac45783d9327b3a5e4e9529c06d4d4d16f27`), com censo exaustivo dos estratos elegíveis ($N_d = n_d = 8$ por decisão) e limite simultâneo `hoeffding_serfling_bonferroni` ($\alpha = 0,05$), a meia-largura finita em `resultado_avaliacao_confirmatoria.json["finito"]` é exatamente $0,0000 \le 0,05$ nas quatro classes (`meta_meia_largura_finita_atingida = true` em `plano_dimensionamento.json`). Em contraste, para a referência binomial infinita IID com meia-largura $\le 0,05$ (`n = 618` por classe), `meta_618_atingida = false` em `resultado_avaliacao_confirmatoria.json` (`referencia_618_atingida = false` em `protocolo.json`) nas quatro classes.
2. **Desempenho empírico do modelo:** **insuficiente e não apto para uso em produção**, com alto índice de abstenção/desalinhamento de borda (`21/32` índices primários sem correspondência exata) e colapso na predição de dependências (`arestas F1 = 0,0`). O modelo não deve ser promovido para integração nem reajustado usando esta reserva.

## 2. Resultado Primário por Classe (`32` Índices Elegíveis)

| Decisão | $N_d$ | $n_d$ | Acertos | Recall | IC 95% simultâneo (`finito`) | Meia-largura (`finito`) | Meta finita $\le 0,05$ | Referência `n=618` |
|---|---:|---:|---:|---:|---|---:|---|---|
| `executar` | 8 | 8 | 0 | 0,0000 | `[0,0000, 0,0000]` | 0,0000 | Sim (censo $n=N$) | `False` |
| `clarificar` | 8 | 8 | 1 | 0,1250 | `[0,1250, 0,1250]` | 0,0000 | Sim (censo $n=N$) | `False` |
| `fora_escopo` | 8 | 8 | 0 | 0,0000 | `[0,0000, 0,0000]` | 0,0000 | Sim (censo $n=N$) | `False` |
| `nao_respondível` | 8 | 8 | 1 | 0,1250 | `[0,1250, 0,1250]` | 0,0000 | Sim (censo $n=N$) | `False` |

- **Abstenções/omissões no índice primário (`decisao_prevista = None`):** `21 / 32` (`65,63%`).
- **Matriz resumida dos 11 índices primários com span associado (`decisao_ouro -> decisao_prevista`):**
  - `executar` (`8`): `None` (6), `clarificar` (1), `nao_respondível` (1)
  - `clarificar` (`8`): `None` (5), `clarificar` (1), `executar` (2)
  - `fora_escopo` (`8`): `None` (5), `nao_respondível` (3)
  - `nao_respondível` (`8`): `None` (5), `nao_respondível` (1), `executar` (2)

## 3. Métricas Secundárias Separadas (`36` Pedidos, `60` Componentes, `18` Arestas)

As métricas abaixo **não** herdam a margem de $\pm 0,05$:

- **Spans exatos (`fonte/início/fim`):** `TP = 20`, `FP = 30`, `FN = 40` | **Precisão:** `0,4000` | **Recall:** `0,3333` | **F1:** `0,3636`
- **Arestas de dependência (`depende_de`):** `TP = 0`, `FP = 8`, `FN = 18` | **Precisão:** `0,0000` | **Recall:** `0,0000` | **F1:** `0,0000`
- **Pedido completo (`cadeia_exata`):** `5 / 36` (`0,1389` = `13,89%`)
- **Abstenções no pedido completo:** `13 / 36` | **Cobertura (`1 - abstenções/36`):** `0,6389` (`63,89%`)
- **Decisões sobre todos os `60` componentes ouro (`20` associados por span exato):**
  - `executar`: `3 / 17` (`recall = 0,1765`, `associados = 5`, `recall_condicionado = 0,6000`)
  - `clarificar`: `1 / 12` (`recall = 0,0833`, `associados = 5`, `recall_condicionado = 0,2000`)
  - `fora_escopo`: `0 / 16` (`recall = 0,0000`, `associados = 4`, `recall_condicionado = 0,0000`)
  - `nao_respondível`: `3 / 15` (`recall = 0,2000`, `associados = 6`, `recall_condicionado = 0,5000`)
- **Falhas técnicas:** `0`.

## 4. Diagnóstico dos Resultados e Próximos Passos Recomendados

1. **Gargalo principal em segmentação e tamanho amostral de treino:** entre `desenvolvimento.jsonl` (`spans F1 = 0,625`) e `avaliacao.jsonl` (`spans F1 = 0,3636`), a generalização de segmentação BIO degradou fortemente em pedidos compostos e famílias inéditas (`40 FN`, `30 FP` e `13` abstenções), derrubando o matching estrito do índice primário `c1` (`21/32` sem correspondência exata). Quando associado, o modelo ainda confunde `fora_escopo` com `nao_respondível` (`3/3` dos associados em primário).
2. **Inviabilidade da reserva atual para novo ajuste:** conforme pré-registro de custódia, `reserva_confirmatoria_v1` está encerrada após esta avaliação única e não pode ser usada para novo ajuste nem calibração.
3. **Caminho técnico se houver nova rodada v2:** expandir o corpus de treino (`52` exemplos é pequeno para aprender decomposição BIO multicláusula + 4 classes + grafos com `DeBERTinha-xsmall`), incluir mais exemplos mistos com grafos não-triviais e casos específicos diferenciando `fora_escopo` vs `nao_respondível`, avaliar ajuste em GPU (`LoRA`/encolhimento de sequência/loss focal em fronteiras) apenas em `treino`/`desenvolvimento` v2 e construir **nova reserva confirmatória segregada** com catálogo ampliado antes de nova rodada.

## 5. Limitações Declaradas

- Rótulos gerados/revisados por IA sob dispensa explícita de validação humana exploratória (`confirmatorio_humano = false`); resultados medem concordância com a referência IA anotada, não adjudicação clínica humana.
- A meia-largura `0,0` do estimador finito vale exclusivamente para o censo das `32` famílias primárias catalogadas em `catalogo_confirmatorio.json`, não para perguntas abertas de usuários reais nem para o desenho binomial `n = 618`.
- Métricas estruturais não avaliam SQL, dados reais de pacientes ou veracidade epidemiológica.
