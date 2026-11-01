# Design Doc: Roadmap de RAG Clínico Avançado em CPU para o EpidemAI

**Data:** 2026-10-31  
**Autor:** Antigravity (Pair Programming)  
**Status:** Proposto / Em Avaliação  
**Escopo:** `indexar.py`, `retrieval.py`, `pipeline.py`, `config.py`

---

## 1. Visão Geral e Justificativa

O EpidemAI opera atualmente com uma arquitetura híbrida clássica:
`BM25s + Bekko (Dense) -> RRF (k=60) -> Cross-Encoder (mMiniLM-PT) -> Empacotamento -> Gemma-4-E2B (LiteRT-LM)`.

Embora altamente estável e com 100% de testes passando, o sistema identificou três limites intrínsecos de projeto:
1. **Ponto cego do chunk isolado:** Chunks sem nome de agravo no corpo (ex.: manifestações pediátricas de Dengue) atraem consultas de SRAG por sobreposição léxica genérica.
2. **Gargalo de latência no Rerank:** O Cross-Encoder tradicional (`mMiniLM-L6-v2`) consome de 900 ms a 1.400 ms em CPU para apenas 20–30 pares candidatos.
3. **Desconexão multi-capítulo:** Consultas clínicas complexas exigem unir informações dispersas (sintomas $\rightarrow$ fatores de risco $\rightarrow$ posologia de antiviral), o que a busca de vizinhos vetoriais pontuais não resolve nativamente.

Para sanar esses limites mantendo a restrição de **execução local em CPU x86 sem AVX-512 (Intel i5-12450H)**, este documento desenha o roadmap de 4 fases para o RAG Clínico de 2ª Geração do EpidemAI.

---

## 2. As Quatro Fases do Roadmap

Para mitigar riscos e manter a suíte de testes 100% verde a cada entrega, as 4 melhorias são decompostas em marcos independentes e incrementais:

```text
[ Fase 1: Contextual Chunking ] ──► (Elimina contaminação léxica na raiz, zero latência extra)
              │
              ▼
[ Fase 2: ColBERT Ultraleve ]   ──► (Late Interaction via FastEmbed/ONNX em AVX2, queda de 1s para <50ms)
              │
              ▼
[ Fase 3: HippoRAG em Grafo ]   ──► (Raciocínio multi-capítulo via Personalized PageRank em SciPy, <10ms)
              │
              ▼
[ Fase 4: NLI Entailment Filter ]──► (Filtro de implicação lógica pré-LLM contra alucinações residuais)
```

---

## 3. Detalhamento Técnico das Fases

### Fase 1: *Contextual Chunking* na Indexação (`indexar.py`)
- **Conceito:** Injetar metadados canônicos de escopo (*Guia, Capítulo, Agravo, Tipo de Condição*) como prefixo de texto em cada um dos 2.192 chunks durante o build do banco:
  ```text
  [Contexto Clínico: Guia Vigilância Integrada Covid/Influenza | Capítulo: INFLUENZA SAZONAL | Agravo: SRAG/Influenza | Nível: Hospitalar]
  {corpo_original_do_chunk}
  ```
- **Mecanismo:** 
  - Atualização do pipeline de indexação em `src/epidemai/indexar.py`.
  - Re-computação da matriz de embeddings densos do Bekko (`emb_bekko-embedding-v1-a25m_*.npy`) e do índice BM25s.
  - Manutenção do campo `texto_original` para exibição limpa no frontend, enquanto `texto_indexado` recebe o prefixo contextual.
- **Impacto em CPU / RAM:** Zero acréscimo de RAM ou latência em tempo de execução; ganho brutal de precisão semântica na primeira etapa de busca.

### Fase 2: *ColBERT Ultraleve* via FastEmbed/ONNX (`retrieval.py`)
- **Modelo Selecionado:** `answerdotai/answerai-colbert-small-v1`
  - Parâmetros: 33 Milhões (~130 MB).
  - Dimensões de vetor por token: 96 dimensões (redução de 25% em memória em relação ao ColBERT padrão).
  - Suporte a Português: Validado no benchmark mMARCO.
- **Execução:** 
  - Execução via `fastembed` / `onnxruntime` com aceleração nativa **AVX2 + AVX-VNNI** do Core i5-12450H.
  - Reranker opcional comutável via variável de ambiente `EPIDEMAI_RERANK_ENGINE="colbert"` (fallback seguro para `cross-encoder` legado).
- **Impacto em CPU / RAM:**
  - Redução da latência de reranking de **~1.000 ms para ~50–80 ms**.
  - Aumento de RAM: ~130 MB (pesos ONNX) + ~80 MB (índice multi-vetorial dos 2.192 chunks). Total < 250 MB adicionais.

### Fase 3: *HippoRAG* com Personalized PageRank em SciPy (`retrieval.py`)
- **Conceito:** Construção offline de um Grafo de Conhecimento Clínico onde:
  - Nós = Entidades médicas padronizadas (doenças, sintomas, grupos de risco, medicamentos).
  - Arestas = Coocorrência em parágrafos normativos e relações clínicas explícitas.
- **Algoritmo de Consulta:** 
  - A consulta do usuário ativa nós sementes no grafo.
  - O algoritmo **Personalized PageRank (PPR)** difunde a probabilidade estacionária pela matriz esparsa de adjacência (`scipy.sparse.csr_matrix`).
  - Chunks conectados aos nós de maior probabilidade recebem boost associativo em um único passo matricial (< 10 ms em CPU).
- **Determinismo:** 100% determinístico e auditável via pesos matemáticos de arestas.

### Fase 4: *SURE-RAG / NLI Entailment Filter* (`guard.py` / `pipeline.py`)
- **Conceito:** Micro-modelo de Inferência em Linguagem Natural (NLI) rodando em ONNX (ex.: MobileBERT-NLI ou DeBERTa-small quantizado, ~40 MB).
- **Atuação:** Valida se os chunks selecionados possuem relação de *Entailment* (Implicação) ou se são *Contradições / Neutros* em relação à pergunta clínica antes de entrar no prompt do LLM.

---

## 4. Requisitos e Restrições de Engenharia

1. **Hardware Alvo:** Intel Core i5-12450H (4 P-cores + 4 E-cores, AVX2, AVX-VNNI, sem AVX-512).
2. **Orçamento de RAM:** O acréscimo total somado de todas as fases não deve exceder 500 MB de RAM.
3. **Auditabilidade Estrita:** A proveniência de cada trecho (Página, Capítulo, Guia) deve permanecer idêntica para o contrato com o `SRAGFront`.
4. **Retrocompatibilidade:** A suíte de 521 testes unitários e de integração deve permanecer verde a cada fase concluída.

---

## 5. Estratégia de Execução Recomendada

Recomenda-se iniciar imediatamente pela **Fase 1 (Contextual Chunking)**, pois:
1. É a fundação do dado no índice e não introduz nenhuma nova biblioteca ou dependência externa.
2. Resolve de forma permanente a ambiguidade de escopo de capítulos sem heurísticas manuais em código de pipeline.
3. Uma vez reindexado o corpus contextualizado, as Fases 2, 3 e 4 tornam-se ordens de magnitude mais fáceis e eficazes de acoplar.
