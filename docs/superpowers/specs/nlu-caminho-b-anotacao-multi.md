# Spec — Anotação e Validação Estrutural Multi-Componente (Caminho B)

## 1. Fronteira BIO e Conectores

- Cada intenção distinta do pedido corresponde a um span contínuo na `pergunta`.
- Conectores (`e`, `e também`, `e depois`, `, e`) e pontuação terminal (`.`, `?`, `;`, `:`, `!`) permanecem **sempre fora** dos spans (`O`), alinhados à normalização de bordas em `src/epidemai/nlu/decodificacao_nlu.py` (`_normalizar_bordas_spans`).
- **Proibido nos dados:**
  - Conectores duplicados (ex.: `"e e"`, `", e e"`, `"e depois e"`).
  - Spans iniciando por conector (ex.: `"e quais os sintomas"`).
  - Pontuação forte seguida de conector minúsculo (`"? e "`, `". e "`, `"; e "`, `"! e "`).
  - Pontuação terminal dentro de componentes não-finais ou na borda inicial de qualquer componente.

## 2. Regra Binária de `depende_de=["c0"]`

- **`depende_de = ["c0"]`:** obrigatório apenas quando `c1` é **semanticamente incompleto sem `c0`**:
  1. Anáfora lexical explícita (*"dele"*, *"dela"*, *"desse agravo"*, *"dessa vacina"*, *"nesses casos"*);
  2. Elipse de tema, agravo ou métrica (*"e quantas em idosos?"*, *"e quais os sinais de alarme?"*);
  3. Referência operacional direta a `c0` (*"compare com o protocolo"*, *"e qual a conduta após exposição?"* sem nomear a doença).
- **`depende_de = []`:** quando `c1` é autocontido (nomeia seu próprio tema/agravo ou formula pergunta conceitual independente).

## 3. Requisitos Estatísticos dos Splits de Etapa 5

- **`dev_transferencia_b_v2`:** mínimo de **`25` arestas reais** (`depende_de`), com separadores balanceados em português natural (sem `"? e "`).
- **`dev_calibracao_misto`:** `n >= 300` itens combinando exemplos *in-family* e *cross-family*, disjunto do treino, do `dev_transferencia_b_v2` e do painel confirmatório, dedicado à calibração de limiares.
