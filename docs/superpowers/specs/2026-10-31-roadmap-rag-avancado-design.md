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
[ Fase 4: NLI Entailment ]      ──► DESCARTADA em 2026-11-01: AUC ≤ 0,61 e +187–622 MB medidos;
                                    o cross-encoder de produção já separa melhor (AUC 0,798, 0 MB extra)
```

---

## 3. Detalhamento Técnico das Fases

### Fase 1: *Contextual Chunking* na Indexação (`indexar.py`)
- **Conceito:** Injetar metadados canônicos de escopo (*Guia, Capítulo, Agravo, Tipo de Condição*) como prefixo de texto em cada um dos 2.192 chunks durante o build do banco:
  ```text
  [Contexto Clínico: Guia Vigilância Integrada Covid/Influenza | Capítulo: INFLUENZA SAZONAL | Agravo: SRAG/Influenza | Nível: Hospitalar]
  {corpo_original_do_chunk}
  ```
- **Estado atual medido (2026-11-01):** o índice **já grava** um prefixo em `texto` (`indexar.py:374-376`): `ctx = f"{nome}. {' > '.join(trilha)}."` — breadcrumb com o *stem* do arquivo (nomes diacríticos-perdidos, truncados a 40 chars) e o capítulo. Embeddings e BM25 já rodam sobre esse `texto`. O delta desta fase é **substituir** o breadcrumb pelo cabeçalho canônico abaixo (guia real vindo de `ficha.json`), **não** criar um prefixo do zero.
- **Mecanismo:** 
  - Atualização do pipeline de indexação em `src/epidemai/indexar.py` (função `montar_contexto`).
  - Re-computação da matriz de embeddings densos do Bekko (`emb_bekko-embedding-v1-a25m_*.npy`) e BM25s — automático: o corpus hash do cache muda com o novo `texto`.
  - Exibição limpa **não exige campo novo** (`texto_original`): citação e `SearchHit` já usam os campos estruturados (`corpo`, `guia`, `capitulo`, `secao`) e o frontend nunca mostra `texto`.
  - *Agravo/Tipo/Nível* extras do exemplo abaixo: `Agravo` = `trilha[0]` (o capítulo); `Tipo` limitado a um mapa canônico de 3 entradas respiratórias; *Nível* fora do escopo desta fase (extensão futura no léxico da Fase 3).
- **Impacto em CPU / RAM:** Zero acréscimo de RAM ou latência em tempo de execução; ganho brutal de precisão semântica na primeira etapa de busca.

### Fase 2: *ColBERT Ultraleve* via FastEmbed/ONNX (`retrieval.py`)
- **Modelo Selecionado:** `answerdotai/answerai-colbert-small-v1`
  - Parâmetros: 33 Milhões (~130 MB).
  - Dimensões de vetor por token: 96 dimensões (redução de 25% em memória em relação ao ColBERT padrão).
  - Suporte a Português: base multilingual; **a validar com o gabarito próprio** (`data/perguntas_dominio_v2.json`) antes de virar o motor default — o modelo foi treinado em MS MARCO (inglês), e a alegação de validação em mMARCO-PT não está comprovada para esta versão.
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

### Fase 4: *SURE-RAG / NLI Entailment Filter* — **DESCARTADA (medida em 2026-11-01)**

- **Medição:** `experiments/exp_nli.py` sobre o gabarito de 24 perguntas (248 pares; negativos = chunks do gabarito de *outras* perguntas, i.e., distratores de outro agravo). Relatório completo em `data/sweep/nli_2026-11-01.md`.
- **RAM:** MiniLMv2-L6-mnli-xnli int8 (107M) = 107 MB em disco, **+187 MB RSS**, 12 ms/par; mDeBERTa-v3-base-xnli int8 (279M) = 338 MB, **+622 MB RSS**, 144–159 ms/par. O "~40 MB" original era irreal; mesmo o "~150 MB" não se confirmou.
- **Benefício (AUC relevante vs distrator):** MiniLM 0,607 (moeda); mDeBERTa 0,239–0,531 — este rejeita **100% dos chunks do gabarito** (falso-descarte 56/56) e esvaziaria o contexto em produção. Testadas 4 formulações de hipótese (pergunta verbatim, "Informações sobre…", "Este texto responde…", pergunta na premissa): nenhuma separa.
- **Modelo menor existe e foi testado:** `multilingual-MiniLMv2-L6-mnli-xnli` (107M) é o menor NLI multilíngue 3-classes credível; o PT-específico `bert-base-portuguese-cased-nli-assin-2` não tem cabeça de classificação (BertModel/ST). Menor não resolve — a limitação é de tarefa, não de tamanho.
- **Alternativa que já existe:** o cross-encoder de rerank de produção (`unicamp-dl/mMiniLM-L6-v2-pt-v2`, **já carregado**, custo marginal 0 MB) separa melhor: AUC 0,798, descarta 84,9% dos distratores mantendo 60,7% dos positivos. O `Horizon-Labs/multilingual-reranker-small` chega a AUC 0,864, mas custa +451 MB e 81 ms/par.
- **Decisão:** a Fase 4 do roadmap fica **cancelada**. Se um gate for desejado, a única opção honesta é um piso *relativo* no score do rerank existente, calibrado no harness `make avaliar` — sem modelo novo. Não há `nli.py` nem dependência nova.

---

## 4. Requisitos e Restrições de Engenharia

1. **Hardware Alvo:** Intel Core i5-12450H (4 P-cores + 4 E-cores, AVX2, AVX-VNNI, sem AVX-512).
2. **Orçamento de RAM:** O acréscimo total somado de todas as fases não deve exceder 500 MB de RAM. Contagem após a medição de 2026-11-01: Fase 2 ≈ 250 MB (pesos ONNX ~130 MB + índice multi-vetorial ~80 MB + libs onnxruntime/fastembed ~40 MB), Fase 3 ≈ 15 MB (matriz esparsa CSR), **Fase 4 cancelada (NLI não entrega separação: AUC ≤ 0,61; custaria +187 a +622 MB)**. Total previsto ≈ 265 MB. Cada fase mede RSS no benchmark; teto de 500 MB folgado.
3. **Auditabilidade Estrita:** A proveniência de cada trecho (Página, Capítulo, Guia) deve permanecer idêntica para o contrato com o `SRAGFront`.
4. **Retrocompatibilidade:** A suíte de 521 testes unitários e de integração deve permanecer verde a cada fase concluída.

---

## 5. Estratégia de Execução Recomendada

Recomenda-se iniciar imediatamente pela **Fase 1 (Contextual Chunking)**, pois:
1. É a fundação do dado no índice e não introduz nenhuma nova biblioteca ou dependência externa.
2. Resolve de forma permanente a ambiguidade de escopo de capítulos sem heurísticas manuais em código de pipeline.
3. Uma vez reindexado o corpus contextualizado, as Fases 2, 3 e 4 tornam-se ordens de magnitude mais fáceis e eficazes de acoplar.
