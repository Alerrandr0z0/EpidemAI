# Design Doc: Desambiguação Hierárquica Clínica SG vs SRAG no EpidemAI

**Data:** 2026-10-31  
**Autor:** Antigravity (Pair Programming)  
**Status:** Proposto / Em Avaliação  
**Alvo:** `src/epidemai/pipeline.py`, `src/epidemai/context.py`, `tests/test_pipeline.py`, `tests/test_context.py`

---

## 1. Contexto e Motivação

Durante diálogos sobre Síndrome Respiratória Aguda Grave (SRAG), a continuidade conversacional gerou respostas clinicamente ambíguas ao responder sobre manifestações e faixas etárias:
- **Turno 1:** Usuário pergunta os critérios de definição de SRAG. O sistema define SG e os critérios adicionais de SRAG.
- **Turno 2:** Usuário pergunta se há mais sintomas além dos apresentados ou sintomas específicos para faixas etárias.
- **Sintoma:** O sistema respondeu descrevendo a definição de **Síndrome Gripal (SG) leve em crianças menores de 2 anos** (febre, tosse, coriza e obstrução nasal), sem citar os **sinais de agravamento e esforço respiratório** da SRAG infantil (tiragem intercostal, batimento de asa de nariz, gemência, hipoxemia SpO₂ ≤ 94%).

Isso decorre do **"Flat Search Blindspot"** da recuperação plana e da relação de subsunção clínica nos guias do Ministério da Saúde: a palavra genérica *"sintomas"* atrai chunks de SG leve ambulatorial, enquanto os critérios de SRAG utilizam a nomenclatura técnica de *"sinais de agravamento / piora clínica"*.

---

## 2. Objetivos e Limites

### Objetivos
1. **Recuperação Guiada por Gravidade:** Garantir que consultas clínicas em contexto de SRAG recuperem com prioridade os chunks de gravidade (`ID 125 - SINAIS DE AGRAVAMENTO NA CRIANÇA` e `ID 453 - MANIFESTAÇÕES E COMPLICAÇÕES POR FAIXA ETÁRIA`).
2. **Clareza Taxonômica na Síntese:** Instruir o modelo (Gemma-4-E2B) a manter a distinção clínica explícita entre SG (quadro leve) e SRAG (quadro grave hospitalar), evitando falsas equivalências.
3. **Desempenho Estrito em CPU:** Zero chamadas adicionais a LLMs para reescrita (< 0,5 ms de processamento em memória).
4. **Preservação de Testes:** Manter 100% da suíte de testes (513/513) verde.

### Não-Objetivos e Anti-Objetivos
- **Não-Objetivo:** Reindexar ou reprocessar os embeddings do corpus de 2.164 chunks.
- **Anti-Objetivo:** Generalizar de forma desordenada a expansão léxica para outras doenças sem necessidade comprovada, arriscando degradar a precisão de outros agravos.

---

## 3. Abordagens Consideradas

### Abordagem 1: Ajuste Exclusivo no Prompt (Prompting Puro)
- **Descrição:** Inserir apenas uma instrução no prompt de sistema alertando o modelo para não confundir SG e SRAG.
- **Trade-off:** Insuficiente. Como o chunk de gravidade infantil (`125`) fica em 15º lugar no ranking léxico plano, o modelo não recebe os dados de esforço respiratório no contexto e o `CitationGuard` impede que ele os alucine.

### Abordagem 2: Expansão Exclusiva no Retrieval (Busca Pura)
- **Descrição:** Expandir deterministamente a consulta de busca para incluir termos de gravidade.
- **Trade-off:** Parcial. Traz os chunks corretos, mas o modelo pequeno (Gemma-4-E2B) pode misturar os parágrafos sem educar o usuário sobre a relação pai-filho entre SG e SRAG.

### Abordagem 3: Abordagem Dual — Retrieval Anchor + Prompt Guardrail (Escolhida)
- **Descrição:** 
  1. No retrieval (`pipeline.py`), quando o tópico ativo for `SRAG` e a pergunta envolver manifestações clínicas/sintomas/critérios/faixas etárias, expandir a busca léxica determinística com os termos de vigilância hospitalar: `sinais de agravamento alerta complicacoes`.
  2. No prompt de sistema (`context.py`), incluir a diretriz clínica explícita sobre a hierarquia SG vs SRAG.
- **Trade-off:** Custo de engenharia equilibrado, resolve o problema na fonte dos dados e na síntese, com latência zero.

---

## 4. Arquitetura da Solução

### 4.1. Camada de Retrieval (`src/epidemai/pipeline.py`)
Na função `_ancorar_pergunta(pergunta, historico)`:
- Identificar se o tópico ativo extraído do histórico é `"SRAG"`.
- Se a pergunta do usuário contiver termos clínicos de manifestação (`sintoma`, `sintomas`, `sinal`, `sinais`, `manifestac`, `quadro clinico`, `faixa etaria`, `crianca`, `gravidade`, `alerta`), a âncora anexada é enriquecida:
  ```python
  # Exemplo de expansão para perguntas clínicas sobre SRAG
  f"{pergunta} SRAG sinais de agravamento alerta complicacoes"
  ```
- Para perguntas não clínicas sobre SRAG (ex.: *"E quando coletar?"* ou *"Qual o prazo de notificação?"*), mantém-se a ancoragem padrão `f"{pergunta} SRAG"`.

### 4.2. Camada de Instruções do Sistema (`src/epidemai/context.py`)
Adicionar em `INSTRUCOES` um princípio de precisão taxonômica respiratória:
```text
Diferenciação Clínica SG vs SRAG:
- Síndrome Gripal (SG): quadro respiratório leve/moderado ambulatorial (febre, tosse, dor de garganta, coriza). Em crianças < 2 anos: febre + sintomas respiratórios.
- Síndrome Respiratória Aguda Grave (SRAG): complicação grave da SG com insuficiência respiratória ou disfunção orgânica (dispneia, SpO2 <= 94% / < 95%, tiragem intercostal, batimento de asa de nariz, cianose, descompensação clínica).
- Ao responder sobre SRAG, evidencie os sinais de piora e gravidade, destacando com clareza a evolução de SG para SRAG.
```

---

## 5. Plano de Validação e Testes

1. **Testes Unitários:**
   - Testar em `test_pipeline.py` se `_ancorar_pergunta` anexa a expansão clínica de gravidade para perguntas sobre sintomas de SRAG.
   - Testar se perguntas procedimentais de SRAG mantêm a âncora limpa `SRAG`.
   - Testar em `test_context.py` a presença da diretriz clínica nas instruções.
2. **Teste de Recuperação Real:**
   - Verificar se `pipe.recuperar(...)` posiciona o chunk `125` (*Sinais de agravamento na criança*) e/ou `453` no Top 5 de busca.
3. **Teste End-to-End no Chat:**
   - Executar o Turno 2 no endpoint `/perguntar-stream` e comprovar que a resposta detalha explicitamente os sinais de desconforto respiratório infantil da SRAG (tiragem, batimento de asa de nariz, SpO₂ ≤ 94%) e clarifica a relação com a SG.
