# Revisão cega e adjudicação do piloto NLU (40 pedidos)

**Data:** 2026-11-14  
**Escopo:** primeira leitura cega, conciliação e adjudicação em terceiro contexto do piloto exploratório de 40 pedidos em [revisao-cega-casos.jsonl](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/piloto/revisao-cega-casos.jsonl). Nenhum item do piloto integra o corpus de treino nem qualquer reserva confirmatória; `v0/` e `v1/` históricos não foram abertos.

## 1. Segregação de contextos e proveniência (revisão IA exploratória)

| Papel | Identificador / Contexto | Modelo / Executor | Observação |
|---|---|---|---|
| Autor (`rascunho-pedidos.md`) | `ia-autor-piloto` / `contexto_de_ajuste_atual` | `openai/gpt-6.1-terra` | Hipóteses originais em `anotacoes-autor.jsonl` |
| Revisor cego (1ª leitura) | `ia-revisor-575c0b98` / `575c0b98-0be3-4433-8713-28342a7d2943` | `antigravity-research-subagent` | Leu apenas `instrucoes-revisao-cega.md`, `revisao-cega-casos.jsonl` e specs |
| Adjudicador (3º contexto) | `ia-adjudicador-0b1837f8` / `0b1837f8-fe4e-415b-b916-48aa330258d1` | `antigravity-research-subagent` | Decidiu 2 desacordos anônimos e emitiu parecer sobre `piloto-030` |

### Artefatos gerados e hashes SHA-256

| Artefato | SHA-256 |
|---|---|
| `revisao-cega-leitura1.jsonl` | `d2f4a5681889e1eed0efc81b4627aed75109813370ea8a68fcab40a74cb75c25` |
| `anotacoes-adjudicadas.jsonl` | `425d4da3971660449e57e19cc265929c1ef7191ae700a8ba6dd756344b25c8ea` |
| `revisoes-piloto.json` | `458019f043d57dfb8505998c9ff97ba4596398c6632b3a741a37dfe3b793f624` |

*(Os arquivos de origem [rascunho-pedidos.md](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/piloto/rascunho-pedidos.md), [anotacoes-autor.jsonl](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/piloto/anotacoes-autor.jsonl), [revisao-cega-casos.jsonl](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/piloto/revisao-cega-casos.jsonl) e [mapeamento-revisao-autor.json](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/piloto/mapeamento-revisao-autor.json) foram preservados intactos.)*

## 2. Concordância cega na 1ª leitura (diagnóstico de anotação)

- **Componente-índice (`c1` / ausência no caso global):** `40/40` (100%)
- **Spans exatos (`fonte`, `inicio`, `fim`, `texto`):** `40/40` (100%)
- **Arestas de dependência (`depende_de`):** `40/40` (100%)
- **Decisões em todos os componentes (incluindo dependentes `c2`, `c3`):** `38/40` (95%)
- **Concordância estrutural completa (spans + decisões + arestas + global):** `38/40` (95%)

Nota de interpretação: concordância entre leituras por IA mede estabilidade de aplicação das regras experimentais, não verdade clínica ou validação humana.

## 3. Divergências e parecer adjudicados

| Caso | Origem | Propostas (Autor vs. Revisor Cego) | Decisão Final Adjudicada | Fundamento nas Specs |
|---|---|---|---|---|
| `piloto-019` | Desacordo real em `c2` | Autor: `c2 = executar`; Revisor: `c2 = clarificar` | **Escolha B (`c1=clarificar`, `c2=clarificar`, `depende_de=["c1"]`)** | `2026-11-10-pedidos-mistos-em-cadeia-design.md` (Comportamento proposto 1–3) + `2026-11-10-decisoes-avaliacao-nlu-design.md` (§4, R0, R2): anáfora (`essa proporção`) liga `depende_de`, mas não isenta `c2` de cumprir R2 (omite direção da ordenação). |
| `piloto-040` | Desacordo real em `c2` | Autor: `c2 = executar`; Revisor: `c2 = clarificar` | **Escolha B (`c1=nao_respondível`, `c2=clarificar`, `depende_de=["c1"]`)** | R11 em `c1`; em `c2`, R2 (omite direção) e R6 (omite papel territorial em "municípios", pois SIVEP-Gripe distingue `CO_MUN_NOT`, `CO_MUN_RES`, `CO_MU_INTE`). |
| `piloto-030` | Alerta de auditoria sintática (Autor = Revisor = 2 comps) | Questão entre manter 2 componentes ou converter em esclarecimento global | **Manter decomposição (`c1=fora_escopo <- ["c2"]`, `c2=executar`) + regra no manual** | O marcador explícito `"usando primeiro"` torna inequívoca a etapa prévia `c2`. Nos novos lotes, exigir cláusulas verbais autônomas; sintagma nominal sem marcador explícito deve virar esclarecimento global ou `fora_escopo` único. |

## 4. Verificações técnicas pós-adjudicação

- `reserva_nlu.validar_revisoes(adjudicadas, revisoes, modo="ia_exploratoria", finalidade="corpus", particoes={...: "piloto"})`: **`0` erros**, **`0` pendentes**, **`40` exploratorios**, **`40` revisões de cadeia**.
- Alinhamento com tokenizer real `sagui-nlp/debertinha-ptbr-xsmall` (revisão `f15ef7e1998ba249d1ec5e52a70a59903f984baa`, offline, snapshot `/home/alerrandro/opencode-auditoria-nlu/poc-debertinha-2026-11-09/modelo`): **`40/40` exemplos válidos** por `montar_exemplo(..., limite=512, orcamento_tokens=2048)`, `max_tokens = 39`.

## 5. Regras fechadas do manual para geração do corpus (`treino`, `desenvolvimento`, avaliação)

1. **Zero marcadores metalinguísticos artificiais:** não usar expressões como *"sem indicar o eixo"*, *"sem definir o denominador"* ou *"sem dizer se..."* em `clarificar`. As lacunas devem surgir naturalmente de perguntas realistas (ex.: *"Quantos casos de SRAG ocorreram em 2023?"*).
2. **Cláusulas verbais autônomas para componentes:** evitar fragmentos nominais introduzidos por gerúndio/preposição (*"usando primeiro a contagem..."*). Cada componente representável deve ser uma oração verbal completa e contígua na pergunta.
3. **Avaliação local independente das anáforas em componentes dependentes:** referências anafóricas (`essa proporção`, `essa incidência`, `com essas contagens`) definem `depende_de`, mas o componente dependente ainda deve ser julgado localmente por R1–R12 quanto a papel territorial, eixo temporal, direção de ordenação, causalidade ou fonte externa.
4. **Proibição estrita de multiplicação artificial de famílias:** variações de município, ano, agravo, idade ou paráfrases superficiais mantêm a mesma `chave_semantica` (permitidas apenas como variantes dentro do mesmo `treino` ou `desenvolvimento`, jamais como unidades primárias independentes na amostra de avaliação).
