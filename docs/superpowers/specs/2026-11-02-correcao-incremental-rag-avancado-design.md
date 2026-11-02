# Correção incremental do RAG avançado — Design

**Data:** 2026-11-02  
**Status:** aguardando aprovação  
**Escopo:** primeira onda de correção das Tasks 1–3 do roadmap avançado

## Intenção

Tornar verdadeiras, observáveis e verificáveis as garantias das melhorias recentes de recuperação sem reescrever o núcleo maduro do EpidemAI. O trabalho corrige os contratos quebrados entre indexação, avaliação e runtime; mantém o cross-encoder português como padrão; e conserva ColBERT e Hippo como experimentos até demonstrarem benefício no caminho real.

## Por que agora

- A reindexação contextual foi rejeitada pelo próprio gate: o produtor gera o formato canônico e o gate ainda procura o separador legado ` > `.
- O benchmark atual não registra identidade suficiente do índice/configuração e não reproduz integralmente a inicialização e o pool da produção.
- O warmup carrega o cross-encoder mesmo com ColBERT selecionado.
- Hippo altera a ordem anterior ao reranker, mas normalmente não introduz candidatos novos e seu efeito é descartado pelo reranker padrão.
- O relatório ColBERT demonstra regressão de latência e de Success@3/5; ele não pode ser promovido como caminho ultraleve.

## Objetivos

1. Publicar um índice com cabeçalho contextual canônico que passe por um gate baseado em metadados estruturados.
2. Identificar e versionar cada índice canônico; índices legados não serão suportados nesta fase de desenvolvimento.
3. Medir o mesmo caminho de recuperação usado pela produção, com artefato estruturado e reproduzível.
4. Fazer status e warmup respeitarem o reranker selecionado.
5. Dar ao Hippo um papel observável de geração associativa de candidatos, sem substituir BM25/denso.
6. Manter ColBERT experimental e exigir gates explícitos de qualidade, latência e memória antes de qualquer promoção.
7. Preservar os 533 testes atuais e adicionar testes de integração para os contratos que falharam.

## Não objetivos desta onda

- Reescrever toda a recuperação em interfaces plugáveis.
- Preservar compatibilidade de leitura ou rollback para índices legados; o ambiente ainda é de desenvolvimento e o índice será reconstruído.
- Corrigir CitationGuard, herança de tópico, dependências por rota ou proveniência física das páginas.
- Introduzir Qdrant, Milvus, Neo4j ou outro serviço de estado.
- Promover ColBERT ou Hippo a default.
- Implementar NLI ou reabrir a decisão de produto sobre NLI.
- Trocar o modelo de embedding ou o cross-encoder português padrão.

## Antiobjetivos

- Não mascarar a falha do gate com redução de limiar ou reconhecimento de pontuação ad hoc.
- Não declarar ganho com componente isolado quando o caminho de produção não muda.
- Não guardar duas cópias residentes de rerankers por erro de lifecycle.
- Não usar os 19 casos ativos para afinar muitos hiperparâmetros.
- Não ampliar o conjunto obrigatório de serviços em produção.

## Restrições

- CPU Intel Core i5-12450H, sem GPU.
- Acréscimo total de RSS abaixo de 500 MB; qualquer número de RAM deve ser medido, não inferido do tamanho em disco.
- SQLite continua sendo o índice de documentos.
- `SearchHit` e o contrato HTTP do SRAGFront permanecem compatíveis.
- Suíte unitária não deve baixar modelos nem depender de índice/LLM externo.
- Publicação do arquivo SQLite continua atômica por um único `os.replace`, com candidato e destino no mesmo filesystem.

## Abordagens consideradas

### 1. Correção contratual incremental — escolhida

Corrige os seams existentes, adiciona identidade e observabilidade e altera apenas o necessário no fluxo atual. Entrega menor risco e restaura primeiro as garantias quebradas.

### 2. Refatoração ampla da recuperação

Criaria de imediato interfaces `CandidateGenerator`, `CandidateFusion`, `Reranker` e `ContextSelector`. Entregaria os mesmos benefícios funcionais e maior extensibilidade, mas mudaria simultaneamente filtros, scores, cache, ancoragem e avaliação. Foi adiada até existirem implementações e métricas confiáveis das quais extrair as abstrações.

### 3. Recuo conservador

Corrigiria apenas o gate e removeria ColBERT/Hippo. Reduziria risco imediato, mas descartaria experimentos úteis e não corrigiria a avaliação que permitiu a conclusão prematura.

## Design

### 1. Contrato e ciclo de vida do índice

#### Metadados e compatibilidade

Cada banco novo terá uma tabela singleton `index_meta`:

- `id INTEGER PRIMARY KEY CHECK (id = 1)`;
- `schema_version INTEGER NOT NULL`;
- `context_format_version INTEGER NOT NULL`;
- `created_at_utc TEXT NOT NULL`, ISO-8601 UTC com sufixo `Z`;
- `corpus_hash TEXT NOT NULL`, SHA-256 hexadecimal completo;
- `chunk_count INTEGER NOT NULL CHECK (chunk_count > 0)`;
- `embedding_model TEXT`, `embedding_revision TEXT` e `embed_max_length INTEGER` quando houver pré-computação.

O hash usa serialização inequívoca de cada `(id, texto)` em ordem de `id`: inteiros e comprimentos em representação binária fixa, seguidos dos bytes UTF-8. Não será usada concatenação simples por delimitador.

A ausência, multiplicidade ou versão desconhecida de `index_meta` torna o banco incompatível. Não haverá inferência “sem metadata = legado”: o índice atual deverá ser reconstruído antes de usar o novo runtime.

O gate valida dados estruturados:

- `capitulo` preenchido em pelo menos 99% dos chunks; exceções permitidas devem pertencer explicitamente a seções sem capítulo;
- `contexto` não vazio;
- para cada chunk, `contexto` é exatamente igual à reconstrução por `montar_contexto(guide, trilha/metadados)`, em vez de comparação por substring;
- `chunk_count` e `corpus_hash` conferem com `index_meta`.

O gate não infere mais hierarquia pela presença de ` > `.

#### Construção, benchmark e publicação

O fluxo será separado em etapas explícitas:

1. **Build:** adquirir lock exclusivo, construir arquivo candidato de nome único no mesmo diretório/filesystem do destino e produzir metadados somente depois de todas as alterações de página/texto.
2. **Validate:** executar `PRAGMA quick_check`, gate canônico e verificação do hash; usar journal `DELETE`, fechar a conexão e rejeitar sidecars `-wal`/`-shm`.
3. **Benchmark:** apontar explicitamente o pipeline para o candidato fechado, sem publicá-lo.
4. **Publish:** após gates aprovados, `fsync` do candidato, um único `os.replace(candidato, vigente)` e `fsync` do diretório.

Falhas em build, validate ou benchmark removem somente o candidato. Não existe `.prev` nem rollback nesta fase. Após publicação, o serviço deve ser reiniciado, pois corpus e modelos são memos de processo.

`schema_sivep.json` e `ficha.json` serão gerados como artefatos de desenvolvimento antes da publicação, mas não fazem parte da transação do índice documental. Falha em qualquer geração necessária aborta antes do `os.replace`.

Pré-computação de embeddings também ocorre antes da publicação e usa o caminho candidato explicitamente. Seu manifesto inclui hash do corpus, modelo, revisão/artefato, tokenizer, `embed_max_length` e normalização. Cache incompatível é rejeitado.

### 2. Avaliação representativa e reproduzível

O harness deixa de construir `Retriever` por `__new__`. A inicialização de produção será usada, com injeções explícitas apenas quando necessárias para uma avaliação offline.

O caminho primário será `RagPipeline.recuperar`, incluindo ancoragem conversacional e filtro de tópico. Um `RetrievalTrace` opcional observará os estágios sem alterar `top_k`, ranking ou contrato HTTP. `ContextBlock` poderá carregar internamente `chunk_id` para registrar quais candidatos chegaram ao contexto.

Cada execução produzirá JSON e relatório humano com:

- commit Git e data;
- identidade do índice (`index_meta`);
- configuração resolvida relevante;
- modelo, revisão/artefato, backend e precisão conhecidos;
- número total e número ativo de casos;
- tamanho do pool por pergunta;
- Success@1/3/5, nome correto da métrica existente;
- Recall@k macro: para cada pergunta, fração dos chunks relevantes recuperados no top-k; depois média entre perguntas;
- p50/p95 de busca completa e do reranker sobre o mesmo pool da produção;
- medições cold e warm separadas;
- RSS inicial após imports, pós-embedding, pós-engine, pós-Hippo e pico (`VmHWM`) após execução.

O ranking de diagnóstico profundo pode continuar existindo, mas não deve mudar a semântica do pipeline para obter posições além do `top_k` de produção. O trace expõe rankings intermediários sem aumentar o corte final. Antes de computar métricas, o harness valida cada gabarito por uma chave estável derivada do corpo, além do ID SQLite.

Comparações A/B usarão processos limpos separados e ordem AB/BA alternada, evitando modelos residentes e RSS contaminado. “Cold” significa primeiro request de um processo novo com cache de arquivos do SO não controlado; “warm” significa repetições posteriores no mesmo processo. Não será alegado cold-cache do SO.

Gates de publicação do índice canônico com o motor padrão:

- nenhuma perda de caso em Success@3 ou Success@5 nos 19 casos ativos atuais;
- Success@1 é diagnóstico, mas toda mudança de caso é listada para auditoria;
- nenhuma piora consistente de p50 ou p95 após repetições AB/BA; variação dentro do intervalo observado é reportada como inconclusiva, não como ganho;
- suíte integral e gate estrutural aprovados.

### 3. Lifecycle do reranker

O `Retriever` passa a ser a fonte única do motor ativo:

- `warmup_reranker()` carrega o engine selecionado e executa uma pontuação mínima;
- `reranker_status()` informa engine, modelo, backend, precisão e carregamento;
- `RagPipeline.warmup()` e `/status` delegam a esses métodos;
- o cross-encoder não é carregado quando ColBERT é o único engine configurado;
- o segundo estágio é aquecido quando configurado, inclusive com ColBERT primário;
- `reranker_status()` não carrega modelos;
- valores desconhecidos de `EPIDEMAI_RERANK_ENGINE` falham na validação de `Settings` com erro de configuração próprio, não mascarado como índice indisponível.

O default permanece `cross-encoder`.

### 4. Hippo como gerador associativo de candidatos

O grafo será construído de `SELECT id, corpo FROM chunks ORDER BY id`, não do `texto` contextualizado, evitando transformar o título bibliográfico do guia em coocorrência clínica.

Fluxo proposto:

1. BM25 e denso produzem seus candidatos.
2. Entidades da pergunta geram PPR; sem sementes reconhecidas, o ranking Hippo é vazio.
3. Score do chunk é a média PPR já definida. São elegíveis somente `score > 0` e IDs ausentes da união BM25+denso; ordenação determinística por `(-score, chunk_id)`; selecionam-se até `hippo_top_k` candidatos.
4. Esses chunks entram como uma terceira origem na fusão RRF.
5. Dedup, backmatter, filtro de tópico e reranker continuam operando sobre a união.

O sinal do grafo não é multiplicado diretamente no score RRF; a lista nova recebe o mesmo `rrf_k` e rank interno. Candidatos já presentes em BM25/denso não recebem reforço Hippo. Novos IDs recebem `origens=["hippo"]` e passam pelos mesmos filtros, dedup, `top_k_pool` e reranker.

Configurações:

- `EPIDEMAI_HIPPO=0` permanece default;
- `EPIDEMAI_HIPPO_TOP_K` limita candidatos adicionais, default experimental 5;
- `EPIDEMAI_HIPPO_ALPHA` será removido/deprecado se deixar de ter função.

Ativar Hippo com `fusao != "rrf"` é erro explícito de configuração; não será aceito um modo silenciosamente inerte.

O trace de avaliação registra quais candidatos foram realmente adicionados, quais sobreviveram ao reranker e quais chegaram ao contexto.

Gate para manter o experimento Hippo: melhorar cobertura de pool, Recall@k ou Success@3/5 em pelo menos um caso sem perder nenhum caso em Success@3/5; passo PPR `<10 ms`; qualquer aumento de reranking por candidatos extras é reportado separadamente. Sem ganho, permanece desligado e não será apresentado como melhoria entregue.

### 5. ColBERT permanece experimental

Esta onda não pré-computa automaticamente todos os vetores ColBERT, pois o custo pode exceder o orçamento de RAM. Primeiro será caracterizado o caminho atual:

- artefato e precisão reais;
- distribuição de tokens e truncamento;
- batch configurável;
- RSS cold/warm e pico;
- tempo de embedding de passagens versus MaxSim;
- qualidade sobre o índice contextual efetivamente publicado.

Somente depois será experimentado cache ou índice multivetorial com chave composta de modelo/revisão, tokenizer, política de truncamento e hash do corpus. O formato deve permitir `mmap` e não exigir manter todos os vetores em RAM.

Gates para promoção futura:

- Success@3 e Success@5 não inferiores ao default no conjunto independente;
- p50 e p95 inferiores aos do cross-encoder padrão no mesmo hardware e protocolo;
- configuração ColBERT isolada e aquecida respeita o limite global de no máximo +500 MB de RSS versus o processo padrão aquecido;
- nenhum segundo engine carregado por engano;
- ganho demonstrado no caminho completo, não apenas no MaxSim puro.

Até lá, a flag continua disponível como experimental, e `/status` a identifica dessa forma.

### 6. Testes e gates

#### Testes sem modelos

- índice mínimo canônico passa no gate;
- inconsistência entre `capitulo` e cabeçalho reprova;
- índice sem `index_meta`, com metadata malformada ou versão desconhecida é rejeitado;
- falhas de build/validate/benchmark preservam o índice vigente;
- publicação usa candidato fechado e substituição única;
- warmup/status despacham para o engine selecionado;
- engine desconhecido falha claramente;
- Hippo adiciona candidatos ausentes do BM25/denso;
- candidatos Hippo passam pelo reranker normal;
- cabeçalho do guia não cria entidades no grafo;
- harness devolve métricas numéricas e manifesto estruturado.

#### Gates externos

1. Suíte integral verde.
2. Reindexação real aprovada.
3. Identidade do índice registrada.
4. Benchmark baseline repetido no novo índice.
5. Hippo on/off comparado no mesmo índice.
6. ColBERT medido no mesmo índice, sem promoção automática.

## Observabilidade e falhas

- Toda saída experimental diferencia fato medido, estimativa e configuração pretendida.
- Falha de gate nunca remove o índice vigente.
- Falha de benchmark não altera defaults.
- Falha ao carregar engine opcional retorna erro explícito; não faz fallback silencioso para um modelo diferente.
- `/status` expõe engine efetivo e identidade do índice sem revelar caminhos sensíveis.

## Transição de desenvolvimento

1. O índice legado atual é descartável e não será aceito pelo runtime novo.
2. Reindexação cria somente o formato canônico versionado.
3. O candidato é validado e benchmarkado antes da publicação.
4. Após publicação por substituição única, reinicia-se o serviço para invalidar corpus/modelos memoizados.
5. Se for necessário desfazer, reconstrói-se outro candidato; não haverá mecanismo de rollback nesta fase.

## Critério de conclusão da primeira onda

A onda está concluída somente quando:

- a reindexação real passa e o índice ativo contém cabeçalhos canônicos;
- o benchmark identifica exatamente índice, configuração e motores usados;
- warmup/status refletem o engine configurado;
- Hippo demonstra adicionar candidatos, ainda que permaneça desligado se não houver ganho de qualidade;
- ColBERT é reportado honestamente como experimental se não cumprir os gates;
- a suíte integral permanece verde.

## Evolução posterior

Depois desta onda, as implementações validadas poderão ser extraídas para interfaces explícitas (`CandidateGenerator`, `CandidateFusion`, `Reranker`, `ContextSelector`). A refatoração só ocorrerá com testes de caracterização e artefatos de avaliação capazes de provar equivalência do caminho padrão.
