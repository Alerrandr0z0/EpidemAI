# Investigação de arquitetura e Entity-Enhanced RAG

Data: 2026-11-03. Restrição: produção local em Intel i5-12450H.

## Checklist da investigação

- [x] Mapear arquitetura, contratos, configuração e evidências existentes.
- [x] Rastrear problemas e reproduzir hipóteses com diagnósticos somente-leitura.
- [x] Consultar fontes primárias sobre entidades, grafos e inferência CPU.
- [x] Comparar alternativas e registrar limites da evidência.
- [x] Consolidar recomendação e critérios para experimentos futuros.

Escopo: auditoria e pesquisa; este documento não é aprovação de implementação.

Complemento solicitado e investigado: [Contextual Retrieval — qualidade, otimização e desempenho](INVESTIGACAO_CONTEXTUAL_RETRIEVAL_2026-11-03.md). Inclui ablações lexicais, custo de tokens, espaços de alinhamento, precisão do escopo e limites de chunking.

## 1. Parecer executivo

**A arquitetura é adequada à escala e à CPU, mas não há evidência de otimização total. Entity-Enhanced RAG é uma hipótese promissora, principalmente pela normalização de conceitos e aliases; habilitar o grafo atual não equivale a implementar essa capacidade plenamente.**

A investigação encontrou uma regressão reproduzível que contradiz a conclusão anterior de preservação individual dos 19 casos: o corte de pool em 20 remove a evidência correta de dengue. Também confirmou perda de evidência no empacotamento, uma lacuna de fallback do OpenVINO e divergência entre os motores do corpus e da busca web.

Recomendação: primeiro consolidar baseline e corrigir os pontos comprovados; depois comparar entidades leves com esse controle. Grafos de relações e extração neural ficam condicionados a ganhos incrementais demonstrados no domínio.

## 2. Método e limites

- Leitura de configuração, retrieval, contexto, pipeline, API, grafo, guard, deepsearch, contrato do índice, exportador, deployment e testes relevantes.
- Inspeção do SQLite em modo somente-leitura, dos artefatos históricos e do runtime instalado.
- Execução do caminho real `RagPipeline.recuperar` + `_empacotar`, com modelos locais e `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
- Comparação diagnóstica de pool 20, pool sem corte e grafo habilitado. Alterações de configuração apenas nos processos de diagnóstico.
- Simulação isolada de ausência do pacote `openvino` para observar o fallback real.
- Pesquisa web com consulta a documentação oficial e artigos originais; referências na seção 10.

As execuções novas medem presença de evidência e rankings, **não constituem benchmark controlado de latência, carga concorrente ou geração de respostas**. Não houve nova execução da suíte completa, build de imagem Docker, avaliação humana de respostas ou instalação de ferramentas. Os resultados históricos de velocidade são identificados como históricos.

### Identidade observada

| Campo | Valor |
|---|---|
| Commit | `3caaadeb6daf5a6b5897abee08daed519a1241e8` |
| Índice | 2.192 chunks; hash `0c28c3664a92368d94a969082ad221e8f2909b1323302db0fd3751e2c6eb9394` |
| Avaliação | `data/perguntas_dominio_v2.json`: 24 registros, 19 ativos |
| Matriz densa | 2.192 × 384; 3.366.912 bytes (~3,21 MiB) |
| Memória total do host | 7.816.592 KiB (~7,45 GiB) |
| OpenVINO / PyTorch | 2026.4.1 / 2.14.1+cpu |
| Sentence Transformers / Transformers | 6.1.0 / 5.19.0 |
| NumPy / bm25s | 2.5.4 / 0.3.13 |
| SHA-256 XML INT8 | `9e0c59137d9f8fb76e606d54ae64e16671e964067aab21bddf067bfaf3fdbb22` |
| SHA-256 BIN INT8 | `459ae16f7ee1455a5c4da240718da892f14ecf240284055b24a4b0a113bdd63d` |

## 3. System design: o que faz sentido manter

1. **Serviço HTTP próprio e contratos estáveis.** Evita carregar modelos no backend consumidor. FastAPI e SSE são suficientes para a escala atual.
2. **SQLite + matriz NumPy + BM25.** Com 2.192 vetores, busca exata é uma escolha racional. Um banco vetorial remoto ou ANN adicionaria operação e poderia perder recall sem atacar o gargalo principal. A matriz não ocupa os “2 GB de embeddings” mencionados no comentário do Dockerfile; o RSS inclui modelos, bibliotecas e buffers.
3. **Recuperação híbrida e cross-encoder em português.** Fontes lexicais e semânticas são complementares; OpenVINO tem evidência histórica de ganho nesta CPU.
4. **Índice identificado e cache verificado.** `index_contract.py` verifica contagem/hash; o manifesto de embeddings verifica parâmetros e integridade do arquivo. Isso é uma boa base para versionar também entidades.
5. **Geração separada em LiteRT-LM e fila com admissão.** O wrapper já serializa geração, limita espera e trata abandono. Não há justificativa para recomendar uma fila nova como se não existisse.
6. **Rota analítica própria.** Dados estruturados e cálculos têm contratos em `query_spec.py`/`vocabulario.py`. Entidades documentais podem compartilhar identificadores sem substituir SQL por inferências de grafo.

### Limites arquiteturais a medir

- O lock de `RagPipeline.recuperar` serializa retrieval; a fila do LLM serializa geração. São limites distintos. Sob concorrência, retrieval de uma pergunta pode disputar CPU com geração de outra.
- `cpus: 4.0` no Compose limita quota, não fixa quatro P-cores. O relatório histórico de reranker utilizou afinidade específica; não é a mesma condição observada no diagnóstico, que permitiu CPUs lógicas 0–11.
- Mais workers duplicam modelos e estado. Antes de paralelizar, medir espera, TTFT, tempo total, RSS do conjunto e swap sob 1/2/4 clientes.
- SearXNG roda localmente, mas consulta motores externos. “Self-hosted” não significa busca web offline; a inferência pode continuar local.

## 4. Achados comprovados e implicações

### Atualização de implementação — 2026-11-03

Uma variante experimental preserva os primeiros 20 resultados da fusão e acrescenta os candidatos BM25 que sobreviveram aos mesmos filtros. Teste pareado no OpenVINO confirmou, para cada um dos 19 casos, ausência de perdas em Success@3/@5 contra pool sem corte; o chunk 1398 ficou no top-5. Isso não resolve a perda no empacotamento.

Sondagem aquecida AB/BA (mesmo processo, 19 perguntas por rodada, afinidade CPUs 0–11, OpenVINO 2026.4.1, 4 threads, lote 20; sem controle de carga do sistema):

| Pool | Média/máximo de candidatos | Busca p50, duas rodadas | Busca p95 | Rerank p50 | Rerank p95 | @3 / @5 |
|---|---|---|---|---|---|---|
| Sem corte | 28 / 34 | 1.099,9–1.189,2 ms | 1.360,4–1.378,2 ms | 1.077,3–1.172,8 ms | 1.290,4–1.342,3 ms | 18/19 / 19/19 |
| Fusão 20 + BM25 filtrado | 23,79 / 27 | 928,6–1.003,0 ms | 1.043,6–1.138,8 ms | 909,1–984,0 ms | 1.026,6–1.122,1 ms | 18/19 / 19/19 |

Não é teste de carga nem medição isolada por subprocessos; p95 com 19 observações é instável. A comparação controlada é contra pool sem corte, não demonstra ganho contra o antigo pool 20 nem avalia respostas geradas.

### A. Alta prioridade — pool 20 perde um caso conhecido

Evidência: `retrieval.py:704–726`, `tests/test_retrieval_pool_batch.py:23–57` e execução real.

| Variante diagnosticada | Ouro no pool | Success@3 | Success@5 | Ouro no contexto |
|---|---:|---:|---:|---:|
| OpenVINO, pool 20, grafo desligado | 18/19 | 18/19 | 18/19 | 17/19 |
| OpenVINO, sem corte, grafo desligado | 19/19 | 18/19 | 19/19 | 17/19 |
| OpenVINO, pool 20, grafo ligado | 18/19 | 18/19 | 18/19 | 18/19 |

São contagens desta investigação, não substituição retroativa dos números históricos.

Pergunta: **“Qual a definição de caso de dengue no Brasil?”** Ouro: chunk **1398**, “Caso suspeito de dengue”, capítulo “Dengue, chikungunya e Zika”.

- BM25: posição 20; denso: ausente no top-20.
- Fusão: posição 33 de 34; após filtros: posição 31 de 31.
- Pool 20: removido antes do cross-encoder.
- Sem corte: reranker promove o chunk para a posição 4.

**Causa identificada:** truncagem da fusão elimina um candidato lexical relevante que o reranker saberia promover. Não é falha de representação do chunk pelo cross-encoder.

O teste aceita `acc3 >= 17`, `acc5 >= 18`, `ctx_acc >= 16`, sem exigir preservação de cada pergunta frente ao controle. Uma perda pode passar, inclusive compensada por ganho em outro caso. O teste OpenVINO tem limiares semelhantes e não exige, ao final, que o motor efetivo continue OpenVINO após fallback.

Consequência: a afirmação histórica de “nenhuma perda individual” precisa ser corrigida. Candidatos de solução a avaliar: pool sem corte como controle de qualidade; resgate lexical adaptativo; seleção por diversidade de fontes. Nenhum deve ser adotado sem medir custo e preservação caso a caso.

### B. Alta prioridade — recuperar evidência não garante que ela chegue ao LLM

Evidência: `context.py:79–155` e `pipeline.py:223–238`.

- Na pergunta de coleta de SRAG, os chunks ouro **126 e 456** estão no top-5. O contexto contém apenas **465 e 482**.
- Na pergunta de dengue, mesmo recuperando **1398** na posição 4 sem corte, o contexto contém apenas **1416 e 1369**.
- O empacotador segue a ordem recebida, pula blocos que não cabem e usa orçamento de **4.600 caracteres**. Não otimiza cobertura de evidências ou diversidade de entidades.

Isto mostra por que um ganho de recall de pool ou Success@5 pode não melhorar a resposta. Entidades podem ajudar na seleção de trechos, mas esse benefício precisa de avaliação própria. Antes de compressão por LLM, comparar seleção extrativa e preservação de sentenças/condições com o orçamento atual.

### C. Alta prioridade — dependência de produção e fallback não estão completos

Evidência: `pyproject.toml`, `Dockerfile:37–42`, `config.py:99–105`, `openvino_reranker.py:63`, `retrieval.py:470–481,511–522`.

- `openvino` não é dependência declarada no projeto; o Dockerfile instala o projeto via pip. A presença do pacote não fica garantida pelo contrato de instalação.
- O default escolhe OpenVINO pela existência do XML, não pela disponibilidade do runtime.
- O fallback captura `FileNotFoundError` e `RuntimeError`, mas não `ModuleNotFoundError`.
- Diagnóstico com import bloqueado: `warmup_reranker()` propagou **ModuleNotFoundError** e manteve `engine=openvino`. O warmup externo registra a falha, mas não corrige a seleção do motor.

Não foi construído um container limpo nesta investigação; a falha de import foi reproduzida em processo isolado. Recomendação: declarar o perfil de runtime, testar instalação limpa e especificar fallback para indisponibilidade real da dependência.

### D. Média/alta prioridade — OpenVINO não atende toda a recuperação

Evidência: `deepsearch.py:280–316`.

O deepsearch instancia seu próprio `CrossEncoder` PyTorch, usa batch fixo **8** e define threads **4** diretamente. Não utiliza `rerank_engine` nem `rerank_batch` do caminho documental. Assim, as otimizações do corpus não são automaticamente otimizações de toda a aplicação.

Quando ambos os caminhos são usados, podem coexistir modelos/runtimes residentes. Um adaptador comum é candidato plausível para consistência e memória, mas requer avaliação separada com textos web: a calibração no corpus não prova retenção de qualidade na web.

### E. Média prioridade — score de ranking não é confiança

Evidência: `retrieval.py:529,685,792` e `context.py:20,117–124`.

O cross-encoder devolve a ordem, mas `SearchHit.score` continua sendo RRF (ou similaridade densa no outro modo). O limiar `1e-4` não estima respondibilidade: contribuições RRF em ranks 1–20 ficam aproximadamente entre 0,0125 e 0,0164, muito acima dele.

No modo custo, `score/caracteres` usa esse score de fusão, não o do reranker. A nomenclatura pode induzir interpretação errada. Separar conceitualmente scores de recuperação, reranking e respondibilidade; calibrar recusa com perguntas realmente sem resposta.

### F. Média prioridade — evidência de qualidade e reprodutibilidade ainda é limitada

- Os 19 casos foram consultados repetidamente para decisões de modelos, filtros e pool. Devem funcionar como regressão conhecida; não como prova independente de generalização.
- Um caso equivale a ~5,26 pontos percentuais. Pequenas diferenças precisam de análise pareada e conjunto novo, separado por famílias de perguntas/documentos.
- `Success@k` exige ao menos um ouro; não garante todas as evidências necessárias em perguntas compostas. Medir também cobertura completa e suporte da resposta.
- `CitationGuard` verifica presença de números, não se a relação entidade–atributo–valor está correta. Um valor presente em outra doença pode passar. Aprovação do guard não é prova de correção factual.
- `openvino_export.py` exclui IDs ouro, mas usa quatro templates e `texto[:1000]`. Isso não cobre automaticamente a distribuição de comprimentos/negativos de produção; exclusão por ID também não prova exclusão de duplicatas textuais.
- O manifesto do modelo exportado guarda variante/modelo, sem hashes do corpus, pares de calibração, revisões e versões de ferramentas. O índice/cache de embeddings já tem governança melhor que o artefato INT8.
- Existe `uv.lock`, mas o Dockerfile usa `pip install -e .` com limites inferiores de versão, sem consumir o lock. Instalação local e imagem futura podem divergir.
- O benchmark histórico PT-BR reportou **+526 MB de RSS**, falhando seu próprio teto de +500 MB. A integração posterior não transforma esse resultado em aprovação de memória. Falta revalidar o conjunto atualizado com LLM residente.

## 5. Entity-Enhanced RAG: o que existe e o que falta

Aqui o termo designa a família de técnicas que usa entidades/conceitos normalizados para melhorar indexação, consulta, ranking e contexto. Não pressupõe um framework específico nem exige banco de grafos.

### Diagnóstico do módulo atual

`hippo.py` implementa reconhecimento literal normalizado, coocorrência de entidades no corpo do chunk e três passos de difusão PPR. É uma implementação inspirada em recuperação associativa; **não é uma reprodução completa de HippoRAG ou HippoRAG 2**.

| Observação no corpus atual | Resultado |
|---|---:|
| Termos configurados | 24 |
| Termos efetivamente encontrados | 22 |
| Chunks com ao menos uma entidade reconhecida | 720/2.192 (32,85%) |
| Perguntas ativas com semente, antes de ancoragem conversacional | 10/19 |
| Entradas não nulas na matriz de adjacência normalizada | 185 |

Sondas do extrator: `oseltamivir`, `gestante`, `SRAG` e `COVID-19` são reconhecidos; `Tamiflu`, `gestantes`, `síndrome respiratória aguda grave`, `covid` e `VSR` não são.

Limitações estruturais:

1. Não há resolução de aliases, flexões ou conceitos canônicos persistidos.
2. Relações representam **coocorrência**, não “trata”, “causa”, “contraindicado” ou relações temporais. Negação não é interpretada.
3. A extração usa o corpo e não aproveita explicitamente a entidade herdada do capítulo. Seções genéricas podem depender dessa informação.
4. O score do chunk é a média do PPR das entidades; chunks com o mesmo conjunto empatam. O desempate por ID pode selecionar repetidamente os mesmos documentos sem atender à intenção da consulta.
5. `retrieval.py:695–699` exclui candidatos já presentes na fusão: o grafo só acrescenta novos candidatos, não reforça os existentes. Sua contribuição depois vira `1/(rrf_k+rank)`, descartando a magnitude PPR.
6. Os candidatos passam por filtros/corte comuns; entidades reconhecidas não garantem evidência nova útil no contexto.

### Habilitar o grafo atual funcionou?

No A/B histórico (`data/sweep/hippo_ab_2026-11-02.json`), com PyTorch e pool sem corte, as métricas de qualidade foram iguais. O gate falhou por regressão consistente de p50/p95; p50 de busca ~1.066–1.180 ms no controle e ~1.252–1.277 ms com grafo.

No diagnóstico atual com OpenVINO/pool 20:

- 50 candidatos foram propostos pelo grafo nas 19 consultas;
- 45 sobreviveram até o pool de rerank;
- **nenhum candidato originado exclusivamente no grafo entrou no top-5**;
- quatro listas top-5 mudaram;
- um caso adicional passou a ter ouro no contexto (coleta SRAG), sem ganho de Success@3/@5.

Na coleta, o top-5 passou de `[465,482,126,456,134]` a `[465,126,456,134,59]`, e o contexto passou de `[465,482]` a `[465,126]`. O benefício observado veio da mudança da seleção final, sem evidência nova do grafo no top-5. Isso **não demonstra recuperação multi-hop superior**; exige ablação do pool para atribuir causalidade fina.

## 6. Comparação das alternativas

| Abordagem | Benefício esperado | Custo/limite no i5 | Parecer |
|---|---|---|---|
| Ajustar seleção de candidatos e empacotamento atuais | Ataca falhas já reproduzidas | Pode aumentar pares/tokens; medir | Prioridade imediata de investigação corretiva |
| **Entity-Enhanced RAG leve**: catálogo canônico, aliases, índice entidade→chunk | Liga terminologia do usuário à do corpus; usa títulos e capítulos | Curadoria e ambiguidade; baixo custo online esperado, não medido | **Melhor próximo experimento de entidades** |
| NER neural multilíngue + linking | Descobre menções fora do léxico | Modelo extra, erros no domínio PT-BR e custo de inferência | Avaliar primeiro na indexação offline |
| Grafo entidade–passagem e relações tipadas | Potencial para consultas compostas/multi-hop | Extração, validação, atualização e manutenção | Só após demonstrar lacuna multihop relevante |
| Migração para HippoRAG 2 / LightRAG / GraphRAG | Estruturas e recuperação mais abrangentes | Integração ampla; chamadas LLM e indexação; sem benchmark local | Não justificada como primeiro passo |

### Direção recomendada para o experimento leve

- Catálogo de conceitos com identificador estável, tipo, aliases, origem e versão. Reaproveitar conhecimento do domínio distribuído em `vocabulario.py`, roteador e estado conversacional, sem confundir o contrato analítico com o documental.
- Representar separadamente doença, síndrome, patógeno, medicamento, procedimento, grupo de risco e sistema/campo de notificação. SRAG não é sinônimo de influenza; SARS-CoV-2 não é o mesmo conceito que COVID-19.
- Construir localmente uma associação entidade–chunk com proveniência de menção ou de capítulo. SQLite pode armazenar essa associação; um grafo CSR só se a difusão acrescentar valor.
- Comparar expansão lexical controlada por aliases, um canal adicional de recuperação e reranking orientado a entidades como **ablações separadas**.
- Usar entidade como sinal de recuperação, evitando filtro obrigatório quando houver ambiguidade, comparação entre doenças ou ausência de entidade explícita.
- Preservar trechos originais como evidência. Uma entidade extraída ou relação inferida não deve virar fato citado sem trecho correspondente.

Isso é uma recomendação de pesquisa, não um design aprovado. Orçamento de candidatos, pesos, catálogo e critérios quantitativos adicionais dependem do experimento escolhido.

## 7. Ferramental adequado à restrição

| Necessidade | Ferramenta/abordagem | Motivo |
|---|---|---|
| Léxico pequeno e auditável | Matcher determinístico existente, evoluído com aliases; comparar spaCy EntityRuler/PhraseMatcher se necessário | Não exige mais um modelo residente |
| Terminologia de saúde em português | DeCS/MeSH + termos oficiais do corpus/SIVEP | Fonte para conceitos e aliases; requer recorte, versão e revisão de adequação |
| Menções fora do catálogo | GLiNER multilíngue como candidato offline | NER configurável; “multilíngue” não prova qualidade clínica PT-BR |
| Associação entidade–evidência | SQLite; SciPy CSR se houver benefício de grafo | Já disponíveis, suficiente para esta escala |
| Inferência CPU | OpenVINO atual e controle PyTorch | Histórico local mais relevante que leaderboard genérico |
| Observação de ranking | `RetrievalTrace` e harness existente | Separar perda na busca, fusão, filtros, rerank e contexto |
| Observação operacional | Telemetria existente + RSS/PSS, fila, TTFT, tokens e p95 por rota | Otimizar custo total e concorrência real |

Não há justificativa atual para acrescentar Neo4j, um servidor vetorial, LangChain/LlamaIndex ou um modelo de reescrita de consultas por padrão. São ferramentas possíveis quando resolvem uma necessidade medida, não requisitos de Entity-Enhanced RAG.

## 8. Otimização CPU: oportunidades e prioridades

Inspeção do modelo compilado revelou: `PERFORMANCE_HINT=LATENCY`, `NUM_STREAMS=1`, `INFERENCE_NUM_THREADS=4`, `SCHEDULING_CORE_TYPE=ANY_CORE`, hyper-threading desativado e pinning habilitado.

Portanto, sugerir apenas “ligar LATENCY” seria redundante. A documentação OpenVINO [5] confirma que LATENCY é adequada à chamada síncrona atual e que throughput/mais streams podem elevar memória.

Experimentos plausíveis, depois da correção do baseline:

1. P-cores versus configuração automática, com topologia efetiva registrada e LLM concorrente. Não assumir IDs físicos universais.
2. Batches por comprimento/bucketing, restaurando a ordem original. Verificar scores e rankings: padding e quantização podem produzir diferenças numéricas.
3. Perfil separado de tokenização, inferência, prefill e decode. Reduzir 100 ms de retrieval só economiza 100 ms no total; não reduz proporcionalmente toda a geração.
4. Memória do conjunto: corpus, deepsearch, LLM e SearXNG. Medir também carga simultânea e fallback, não apenas um subprocesso de reranker.
5. Dependências de indexação/exportação separadas das de serving; builds reproduzíveis consumindo versões fixadas.

Trocar embedding, quantizar mais componentes, comprimir prompts com LLM ou introduzir cache semântico ficam abaixo dessas prioridades enquanto não houver custo dominante medido ou taxa de repetição que justifique o esforço.

## 9. Critérios para decidir e sequência recomendada

### Primeiro: baseline confiável

- Registrar motor efetivo, hash dos artefatos, configuração completa (inclusive batch), hardware/afinidade, corpus e gabarito.
- Comparar candidato e controle **por pergunta**: preservar os sucessos já existentes em @3/@5, reportando ganhos e perdas separadamente. Totais não substituem esse requisito.
- Incluir presença de evidência no contexto, cobertura de todas as evidências necessárias e qualidade da resposta, não apenas Success@5.
- Tratar os 19 casos como regressão conhecida. Criar desenvolvimento e teste cego independentes, com anotação humana do trecho/afirmação e grupos de paráfrases mantidos na mesma partição. O tamanho depende do ganho mínimo que se deseja detectar.

### Segundo: recortes que testam entidades de verdade

1. Aliases, siglas, nomes comerciais e flexões.
2. Ambiguidade entre síndrome, doença e agente etiológico.
3. Perguntas com duas entidades, comparações e múltiplas evidências.
4. Negação, contraindicação, condições temporais e versões de guias.
5. Follow-ups, troca de assunto e consultas sem entidade explícita.
6. Perguntas sem resposta no corpus e agravos fora do pequeno léxico atual.

Medir precisão/recall do reconhecimento e linking, cobertura de pool, Success@k, recall de evidências, cobertura no contexto, erros entidade–atributo–valor, adequação de citações e recusa. Juiz LLM, se usado offline, deve ser auxiliar e conferido contra avaliação humana.

### Terceiro: comparações isoladas

Controle corrigido → aliases apenas → canal entidade→chunk → seleção de contexto por cobertura → NER offline → grafo com relações, apenas se necessário. Não introduzir tudo de uma vez: seria impossível atribuir o ganho.

Para desempenho, usar subprocessos aquecidos, ordem AB/BA, repetições, mesmos casos e limites de CPU/memória. Separar cold start de steady state e testar concorrência. Negociar SLO de TTFT/p95 e orçamento de memória total antes de aprovar uma solução; o teto histórico de +500 MB não foi atendido no benchmark INT8 citado.

**Ordem recomendada:** (1) regressão do pool e empacotamento; (2) runtime/fallback e consistência corpus/web; (3) avaliação independente; (4) Entity-Enhanced RAG leve. HippoRAG 2 e LightRAG permanecem referências para hipóteses posteriores, não substitutos automaticamente superiores.

## 10. Fontes e relação com as conclusões

Fontes externas consultadas em 2026-11-03:

1. **HippoRAG 2**, *From RAG to Memory: Non-Parametric Continual Learning for Large Language Models*, ICML 2025 — https://arxiv.org/abs/2502.14802 . Integra passagens mais profundamente e usa LLM online; seus resultados não validam o léxico/coocorrência local nem transferem automaticamente para PT-BR/CPU.
2. **LightRAG**, *Simple and Fast Retrieval-Augmented Generation* — https://arxiv.org/abs/2410.05779 . Recuperação em dois níveis com entidades/relações; “fast” é relativo aos baselines do artigo, não ao EpidemAI.
3. **Microsoft GraphRAG, Query Engine** — https://microsoft.github.io/graphrag/query/overview/ . Distingue busca local por entidades e busca global por relatórios de comunidades; a própria documentação caracteriza a global como intensiva em recursos.
4. **spaCy EntityRuler** — https://spacy.io/api/entityruler . Reconhecimento por regras/frases sem modelo estatístico obrigatório; adequado como alternativa de implementação, não como ganho já medido.
5. **OpenVINO, High-level Performance Hints** — https://docs.openvino.ai/2025/openvino-workflow/running-inference/optimize-inference/high-level-performance-hints.html . Recomendações de LATENCY/THROUGHPUT, sincronismo e memória; configuração efetiva confirmada no runtime local.
6. **GLiNER, repositório oficial** — https://github.com/urchade/GLiNER . Família de NER com opções CPU e multilíngues; nenhum modelo foi instalado/avaliado aqui.
7. **DeCS/MeSH, BIREME/OPAS/OMS** — https://decs.bvsalud.org/ . Fonte de terminologia estruturada multilíngue consultada via pesquisa; o fetch direto da página “sobre” falhou. Não foi importado um catálogo nem validado seu licenciamento de redistribuição para um artefato futuro.

Evidências locais principais: `docs/archive/2026-11/BENCHMARK_BACKENDS_RERANKER.md`, `data/sweep/hippo_ab_2026-11-02.json`, `data/sweep/backend_reranker_2026-11-02.json`, arquivos de código/testes citados e diagnósticos registrados nesta sessão.

## Apêndice: reprodução mínima da regressão de pool

Executar na raiz com o ambiente/modelos locais já disponíveis. O banco é aberto em leitura pelo Retriever; a carga normal pode escrever cache se ele estiver ausente/incompatível.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src ~/rvenv/bin/python - <<'PY'
import dataclasses
from epidemai.config import Settings
from epidemai.pipeline import RagPipeline
from epidemai.retrieval import RetrievalTrace

p = RagPipeline(Settings(hippo_enabled=False), carregar_modelo=True)
r = p._retriever
r.warmup_reranker()
try:
    for corte in (20, 0):
        r.cfg = dataclasses.replace(r.cfg, top_k_pool=corte)
        t = RetrievalTrace()
        hits = p.recuperar('Qual a definição de caso de dengue no Brasil?', trace=t)
        p._empacotar('Qual a definição de caso de dengue no Brasil?', hits, trace=t)
        print('corte', corte, 'motor', r.reranker_status())
        for etapa in ('bm25', 'denso', 'fundido', 'filtrado', 'pool_rerank', 'rerank', 'contexto'):
            ids = getattr(t, etapa)
            print(etapa, 'rank_1398', ids.index(1398) + 1 if 1398 in ids else None)
finally:
    r.fechar()
PY
```
