# Coisas measurement pendentes (2026-10-15)

## §23 — Tamanho ideal de chunk  ⏳ EM ANDAMENTO

Pergunta: qual `MAX_PAL_CHUNK` dá melhor recall e menos ruído?

Tensão conhecida (medida):
- chunk pequeno → cabe na janela do reranker (512 tokens), que hoje dá
  +7,7pp nos curtos e +0,0pp nos longos
- chunk grande → mais contexto pro LLM, mas trunca e adiciona ruído

Estado atual: 450 palavras, 2192 chunks, mediana 302 tokens, p90 726.

Experimento pronto em `exp_chunk.py`: reindexa em 150/250/350/450/600,
re-embute cada, REMAPEA o gabarito (obrigatório — o chunk_id muda quando a
segmentação muda) e mede o pipeline de produção (denso-20 → mmarco → top-5).

Comando: `make sweep` (~20 min, roda em background)

## §24 — Cross-encoder: janela ou modelo?  ⏳ NÃO RODADO

Medido que motiva: o mmarco dá +7,7pp nos chunks <512 tokens e +0,0pp nos
>512. Duas hipóteses com predições opostas:
- **janela**: um reranker treinado a 8192 e rodado a 2048 (nosso p90 é 726,
  máximo 1998) recuperaria o ganho
- **modelo/idioma**: `gte-reranker-modernbert-base` (8192, mas `language: en`)
  NÃO recuperaria — já medimos que reranker inglês piora (41,2% @1 contra
  52,6% sem rerank)

Candidatos: `gte-multilingual-reranker-base` (305M, 8192 real, 70+ idiomas,
Apache-2.0), `Horizon-Labs/multilingual-reranker-{small,base}` (treinados a
**384** — truncam mais que o mmarco atual).

Experimento pronto: `exp_ctx.py`

## §25 — BM25 de verdade  ⏳ NÃO FEITO

Hoje "BM25" é FTS5 com termos unidos por OR e **sem stemming**. Não casa
"notificação" com "notificado". Não é BM25 em sentido nenhum — o número
medido (52,6% @5) é o do FTS5-OR, não o da técnica.

Literatura 2026 medindo BM25 **ganhando** de dense forte em domínio
institucional: T2-RAGBench (arXiv 2604.01733) BM25 0,644 vs text-embedding-3-large
0,587; JUÁ (arXiv 2604.06098) BM25 melhor first-stage em JurisTCU.

Ação: `bm25s` ou `rank_bm25` + stemmer português (Snowball PT), reindexar o
FTS ou trocar de backend, remapear o gabarito, reavaliar o híbrido.

## §26 — ABNT com página  ⏳ PARCIAL

Página já funciona: `paginas.py` casa o corpo de cada chunk com a página do
PDF via `pdftotext` + offset medido contra o sumário (+1011 no vol.3,
constante em 6 âncoras). 83% dos chunks paginados — **falta o guia da Covid**
(`_offset_direto` não acha âncora; o sumário dele é em dot leaders e
`_itens_sumario` só lê o formato de coluna).

Falta:
1. aplicar no frontend e no prompt (hoje o LLM emite "[Fonte 1]")
2. `data/ficha.json` já é gerado com edição/ano/local/editora por guia
3. corrigir o offset da Covid

## §27 — Runtime do embedding  ✅ FEITO

`max_seq_length` do bekko é 8192 e fazia a inferência custar como se todos os
chunks tivessem 8192 tokens. Medido: 8192 → 2,1 docs/s; **768 → 8,1 docs/s**
com batch 8. Indexar os 2192 chunks: **909 s → 247 s**.

Ainda dá pra ir além: o paper do bekko mede 134 docs/s com OpenVINO em x86
(3,23× sobre PyTorch). `openvino` não está instalado no venv.

## §28 — Embedding: trocar o bekko?  ❌ NÃO TROCAR

Medido em文献 (não no nosso corpus):
- `granite-embedding-97m-multilingual-r2` — melhor encaixe estrutural
  (menor, 32K ctx, ModernBERT, ONNX/INT8) mas **perde para o bekko** no único
  número de PT disponível (MNanoBEIR-pt 0,522 vs 0,558)
- `embeddinggemma-300m` — melhor em PT nativo (0,599) mas 4,3× mais CPU e
  MTEB-Medical 51,2, o ponto fraco num corpus de guias epidemiológicos
- moBERTo / NorBERTo / BERTomelo / Albertina — todos MLM, sem treino
  contrastivo para retrieval. MTEB-BR mede essa classe em 0,258 contra 0,517.

**Conclusão: bekko fica.** Se um dia um modelo ganhar no nosso gabarito v2,
troca-se com métrica, não com ranking de leaderboard.
## §29 — EpidemAI como serviço  ✅ FEITO (2026-10-15)

O RAG deixou de ser biblioteca importada e virou processo HTTP.

**Antes:** `SRAGBack/src/srag/rag/service.py` importava `epidemai`,
instanciava `Retriever`, montava contexto, chamava o LLM e rodava o guard.
Consequência: o backend precisava de torch e sentence-transformers para
responder uma pergunta — ~2 GB de dependência para um proxy.

**Depois:**
```
LiteRT-LM :8081 → EpidemAI :8002 → SRAGBack :8001 → SRAGFront :5174
```
O `service.py` do SRAGBack encolheu de 123 para 66 linhas e é só httpx.
`RagService` deixou de existir. O SRAGBack não declara `epidemai` como
dependência — nunca declareu, e agora isso é verdade em vez de acidente.

**Verificação do desacoplamento** (não é promessa, é o `make doctor`):
- `grep -rE "^\s*(from|import)\s+epidemai" SRAGBack/src` → vazio; se aparecer, FALTA
- o `.venv` do SRAGBack sobe sem `torch`, `sentence_transformers` e `epidemai`
- medido: /api/chat 200, 4 fontes, 53,7 s pelo proxy; 51,4 s direto no serviço

**Ganho de latência:** o SRAGBack não paga mais a carga do embedding. A
custa passou a ser do primeiro `/perguntar` (cache: ~4 min), e só uma vez.

**Contrato preservado.** `/perguntar` devolve exatamente o dicionário que o
`RagService` devolvia, porque o SRAGFront já depende dele. Mudar a forma
teria cascateado para o frontend por nada.

### Pendências dessa revisão
- **§29.1 — a imagem do LLM não foi verificada.** O alvo `llm` do
  Dockerfile instala `litert_lm==0.18.0` pelo pip em vez de copiar
  `llm/lrt` (cujo shebang aponta para um caminho do meu `$HOME`). O alvo
  `api` foi construído e testado; o `llm`, não. Não confiar no
  `docker compose up` até rodar `docker compose up llm` e ver o
  `/v1/models` responder.
- **§29.2 — pesos são 3,5 GB, não 2,4 GB.** Correção de anotação anterior:
  `~/.litert-lm/models/gemma-4-E2B-it.litertlm` mede 3,5 GB. Montado por
  volume, nunca bakeado.
- **§29.3 — o compose é autocontido por escolha.** Não inclui SRAGBack nem
  SRAGFront. Unir os três num compose seria reintroduzir o acoplamento em
  forma de arquivo de configuração.
- **§29.4 — `MAX_PAL_CHUNK` segue 450.** O sweep (§23) died pela metade
  quando a cadeia foi derrubada. Índices e gabaritos de 150/250/350 estão
  em `data/sweep/`, então a medição é recuperável sem reindexar; 450/600
  exigiriam ~14 min de reindexação.

### Bug pré-existente encontrado na revisão
O `Makefile` executava `$(PY) $(CPU) ...`, ou seja, `python taskset -c ...`
— o python recebia `taskset` como nome de script e falhava. Afetava
`indexar`, `embeddings`, `avaliar`, `sweep` e `benchmark`: **nenhum desses
alvos nunca funcionou**; os experimentos vinham sendo rodados direto. Ordem
corrigida para `$(CPU) $(PY)`.

## §30 — Contradição nas medições de recall registradas  ⚠️ ABERTO

`src/epidemai/config.py` tem duas tabelas de recall que não fecham entre si:

**Tabela do `cross_encoder_model`:**
```
  modelo                                @1     @5
  (sem rerank)                          52,6   63,2
  ms-marco-MiniLM-L6-v2   (INGLÊS)      41,2   70,6
  mmarco-mMiniLMv2-L12-H384 (PT)        52,9   94,1
```
**Tabela do `fusao`:**
```
  pool          sem rerank    + reranker PT
  rrf-20           @5  63,2      @5  94,1
  denso-20         @5  89,5      @5 100,0   <- adotado
  denso-20+bm25-10 @5  89,5      @5  94,4
  denso-50         @5  89,5      @5  84,2
```

Conflito 1 — "sem rerank" tem dois valores: **63,2** (tabela de cima) e
**89,5** (tabela de baixo, pool denso-20). Suspeita: os 63,2 de cima são do
pool `rrf-20`, que marca 63,2 embaixo também — a linha "(sem rerank)" teria
sido copiada do rrf-20.

Conflito 2 — "denso-20 + reranker PT" tem dois valores: **94,1** (tabela de
cima, atribuído ao mmarco) e **100,0** (tabela de baixo, marcado "adotado").
Não podem valer os dois para a mesma configuração.

Conflito 3 — o texto afirma que o inglês "é PIOR que não reranquear em @1 e
@3", mas a tabela não tem coluna `@3`. Sem `@3` medido, a afirmação cobre
@1 (41,2 < 52,6, verdadeiro) e nada mais.

**Não escolhi um número.** Remedeí-los exige rodar `experiments/avaliar.py`
com `EPIDEMAI_RERANK` ligado e desligado sobre os pools denso-20 e rrf-20 —
4 configurações, ~10 min. Até então, nenhum dos dois valores deve ser citado
como fato, e o README aponta para cá em vez de repetir as tabelas.

## §31 — Revisão sistemática do serviço  ✅ FEITO (2026-10-15)

Review pedido antes do commit. Achados, do mais grave ao cosmético.

### Bug 1 — numeração das fontes podia divergir da citação (CORRIGIDO)
Em `context.py`, o rótulo `[Fonte N]` vinha de `enumerate(hits, start=1)`, mas
a lista `fontes` da API numerava por posição em `blocos`. `SCORE_MINIMO=1e-4`
descarta hits abaixo do limiar: se um hit do MEIO é descartado, o contexto
ficava `[1],[3],[4]` enquanto a API reportava `n=1,2,3`. O modelo citaria
"[Fonte 3]" e o frontend exibiria outro documento — falha de auditabilidade
(RNF10). Corrigido com contador próprio; provado por caso sintético com hit
fraco no meio.

Não era teórico: `/buscar` já devolvia `n_hits: 5` com 4 blocos. O caso comum
(o descarte cai no fim) não gerava buraco — por isso passou despercebido.

### Bug 2 — serviço morria ao não conseguir gravar o cache (CORRIGIDO)
`carregar_embeddings` chamava `np.save` sem proteção. Com o volume montado
`:ro` no compose, o serviço gastava ~4 min de encode e então quebrava com
`Errno 30`. Cache é otimização, não requisito: agora falha com aviso e segue.

### Bug 3 — timeout do SRAGBack menor que o primeiro request (CORRIGIDO)
`TIMEOUT_PERGUNTA=180` s contra um caminho frio de ~290 s (parse do corpus +
geração). O backend cortava um serviço saudável. Default agora 600 s.

### Bug 4 — status HTTP achatado (CORRIGIDO)
O router convertia todo erro em 503, perdendo a distinção 503 (índice não
construído) contra 502 (LLM fora do ar). `RagIndisponivelError` agora carrega
o código de origem.

### Bug 5 — container da API inalcançável (CORRIGIDO)
O serviço `api` do compose não publicava porta, e o SRAGBack roda no host:
ficaria inalcançável, e o `doctor.sh` (que sonda :8002) falharia. Publicado em
`127.0.0.1:8002`.

### Bug 6 — litert-lm inalcançável dentro do container (CORRIGIDO)
Default do CLI é `127.0.0.1`, que no container é o loopback dele. Verificado
escutando `0100007F:1F91`. Corrigido com `--host 0.0.0.0` no CMD do alvo `llm`.

### Bug 7 — container re-baixava os modelos (CORRIGIDO)
Sem o cache do HuggingFace montado, o container baixava bekko+mmarco na
primeira requisição: 181 s de `/buscar`, quase tudo download. Volume
adicionado no compose.

### Bug 8 — `make` não esperava prontidão (CORRIGIDO)
Os alvos diziam "espere ~2 min" e seguiam. Agora `scripts/esperar.sh` aguarda
2xx e falha com o motivo. Os alvos ficaram idempotentes (não sobem segundo
processo se a porta já responde).

### Achado — o engine do LiteRT-LM carrega na 1ª inferência
Docstring de `get_or_initialize_server_engine`: *"Invokes `__enter__`
dynamically upon the arrival of the first incoming inference request"*.
Então `/v1/models` 200 NÃO prova que o modelo está carregado. `make subir`
passou a aquecer o engine (medido: ~4 s com pesos no page cache; ~2 min com
cache frio). Sem isso, a primeira pergunta do usuário pagava a carga.

### Inconsistência aberta — §30 continua
As duas tabelas de recall do `config.py` seguem conflitantes. Ver §30.

### Constatações que NÃO são bugs
- `data/cache/md/` (3,6 MB) parece lixo pelo nome, mas é a conversão Markdown
  dos 4 PDFs feita pelo Docling. Legítimo e gitignored.
- `BrokenPipeError` no log do litert-lm é cosmético: a resposta 200 já foi
  entregue e a escrita seguinte quebra numa conexão que o cliente fechou.
  Faz `grep -i error` acusar erro em servidor saudável.
- Os 24 avisos restantes do ruff no SRAGBack são pré-existentes (17 deles em
  `surveillance.py`, que só passou a ser analisável depois do fix de sintaxe
  Python 2 do commit `ad0576e`).

### Verificação do desacoplamento (medido)
- SRAGBack sobe no `.venv` **sem** torch, sentence-transformers e epidemai
- `/api/chat` fim a fim: 42 s na cadeia nativa com CPU livre (81 s com o
  container Docker disputando 4 núcleos)
- dashboard sem regressão: 54 rotas, endpoints de dados 200

### Lição operacional — matar por PID, nunca por padrão (2026-10-15)
Nesta revisão eu derrubei meu próprio shell duas vezes com `pkill -f`. O
truque do colchete (`uvicorn srag.api.mai[n]`) NÃO basta quando a mesma linha
de comando contém o literal em outro ponto — foi o que aconteceu: a linha
tinha `pkill -f "uvicorn srag.api.mai[n]"` no começo e
`.venv/bin/python -m uvicorn srag.api.main:app` no fim, então o padrão casou
com o próprio shell.

Os alvos do Makefile são seguros (rodam dentro de um `make <alvo>`, cuja
linha de comando não contém o padrão). O risco é em comando ad-hoc: coletar os
PIDs primeiro, conferir, e matar os PIDs.
