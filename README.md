# EpidemAI

Serviço de RAG para vigilância epidemiológica de SRAG em Mossoró.
Recupera nos **Guias de Vigilância em Saúde do Ministério da Saúde**, monta
contexto citável e responde com um **selo epistêmico atribuído pelo
serviço, nunca pelo modelo**.

**Trabalho em andamento:** [plano único de pendências — NLU, Kaggle e avaliação](docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md). Resultados históricos ficam em `docs/superpowers/reports/`; não são planos paralelos de execução.

## O que é

Um serviço HTTP. Não uma biblioteca: quem consome fala REST e não sabe que
existe embedding, cross-encoder ou LLM.

```
LiteRT-LM  :8081   gemma-4-E2B local (pesos de 3,5 GB, fora da imagem)
EpidemAI   :8002   este repo — recupera, monta contexto, chama o LLM,
                   roda o guard de citação. Dono da resposta.
SRAGBack   :8001   expõe POST /api/chat como proxy. NÃO importa esta lib
                   e NÃO instala torch.
SRAGFront  :5174   consome a API. Nenhum ML no browser.
```

A separação é verificada, não documentada: `make doctor` falha se o
`SRAGBack` voltar a `importar epidemai`, e avisa se o `.venv` dele voltar a
ter torch. Foi o que custou ~2 GB de dependências no backend.

## API

| Rota | O que faz |
|---|---|
| `GET /health` | liveness. Não toca índice, modelo nem LLM — responde mesmo com dependência caída |
| `GET /status` | `llm_disponivel`, `indice_carregado`, modelos em uso |
| `POST /perguntar` | o pipeline completo |
| `POST /buscar` | recuperação pura, sem LLM — para ver o ranking antes de gastar uma inferência |

`/perguntar` devolve:

```json
{
  "resposta": "...",
  "selo": "DOCUMENTAL",
  "fontes": [{"n": 1, "citacao": "Guia de vigilância em saúde - vol. 1 › ..."}],
  "guard": {"aprovado": true, "numeros_sem_lastro": [], "aviso": ""},
  "recuperacao": {"n_hits": 5, "chunks": [...]},
  "latencia_total_s": 51.37
}
```

O selo é `DOCUMENTAL` quando veio do corpus com citação, e
`SEM_RESPOSTA` quando a recuperação não achou nada acima do limiar. Não
existe "parece", e o modelo não participa dessa decisão.

### Interpretação analítica: NLU v6

O fluxo analítico usa a NLU v6 para propor **tarefas, decisões e
dependências**. Ela não prevê métricas e filtros: a parametrização
determinística traduz apenas construções representáveis em `QuerySpec`;
o executor, os cartões e os guards continuam responsáveis pelos resultados.
Não há fallback silencioso para o Bi-Encoder anterior.

O runtime canônico está em `src/epidemai/nlu/`; treino e avaliação em
`experiments/` importam esse mesmo código. O serviço carrega o modelo
preguiçosamente, uma vez por configuração, e serializa a inferência com
espera limitada. `/health` continua independente do modelo.
O Bi-Encoder anterior ficou apenas em
`experiments/dataset_analitico/semantica_legada.py` para caracterização;
não entra no wheel.

Antes de iniciar o serviço, disponibilize o checkpoint **ajustado**, não
apenas os pesos do NorBERTo original:

```bash
export EPIDEMAI_NLU_CHECKPOINT=/caminho/para/melhor_fp16.pt
make subir
```

O caminho padrão é `data/models/nlu-v6/melhor_fp16.pt`. O SHA-256 esperado é
`c39f093c528a5d6090a9d68c87aba98fd84a1e0d9828d673b5675da15c5f8a98`.
O carregamento verifica os bytes antes de desserializar com
`weights_only=True`. Configuração e tokenizer do
`Itau-Unibanco/NorBERTo-base`, revisão
`db73446f89c96044863ea05a39f680524b84bccb`, precisam estar no cache local:
o loader não baixa arquivos. No Docker, checkpoint e cache também precisam
estar acessíveis por volumes; exportar um caminho do host não o monta no container.

O escore mínimo da política avaliada é `0,75`, com até quatro componentes;
o escore não é probabilidade calibrada. Baixa confiança, restrições não
interpretadas e operações dependentes ainda não implementadas pedem
esclarecimento, sem execução da consulta correspondente. Componentes
independentes podem produzir resposta parcial com as limitações explícitas.
Essa integração conservadora pode recusar formulações antes aceitas.
Falha técnica de carregamento/inferência retorna HTTP 503, não uma resposta RAG
numérica substituta. REST e SSE compartilham o mesmo plano por requisição.

No SSE analítico, a apuração determinística entrega `inicio` e os deltas dos
cartões antes de chamar a síntese. A síntese só é enviada após o `ClaimsGuard`;
o evento `fim` conserva a resposta, o selo e o guard da execução JSON.
Fechar o gerador antes dessa fase evita iniciar a síntese. Essa ordem não
estabelece uma garantia de latência: a consulta ao banco antecede `inicio`.

A composição reutiliza análises lexicais e mesclas somente durante a
requisição, com cópias isoladas. O modo normal e o elíptico têm chaves distintas;
as verificações de escopo continuam sendo aplicadas a cada componente.

### Imports Python

Importar `epidemai` ou `epidemai.nlu` não inicializa a cadeia RAG. Os reexports
de classes e configurações são carregados quando acessados.

**Migração:** a função antes importada por `from epidemai import pipeline`
agora deve ser importada por `from epidemai.pipeline import pipeline`.
O nome `epidemai.pipeline` identifica o módulo; o import antigo não falha
imediatamente, mas retorna um módulo, não uma função chamável.
Os endpoints REST não mudaram.

## Rodar

O caminho é `make` — ele espera cada peça ficar pronta em vez de prometer um
tempo.

```bash
make instalar      # instala o pacote no venv
make indexar       # só na primeira vez: extrai os PDFs e roda o gate
make subir         # sobe LLM + serviço, ESPERA os dois e aquece o engine
make doctor        # verifica a cadeia inteira e diz o que falta
make parar         # derruba os dois
make limpar-legado # remove artefatos locais não versionados (exige CONFIRMAR=1)
```

`make subir` é idempotente: se a peça já estiver no ar, ele não sobe uma
segunda. E ele **aquece o engine do LiteRT-LM** antes de retornar — o engine
carrega preguiçosamente, na primeira inferência (docstring de
`get_or_initialize_server_engine`), então `/v1/models` respondendo 200 não
prova que o modelo está carregado. Medido: aquecimento em ~4 s com os pesos
no page cache; ~2 min com o cache frio.

O backend pertence a outro repo e **não** tem alvo aqui de propósito: subir o
SRAGBack daqui reintroduziria o acoplamento que a revisão desfez. `make subir`
imprime o comando exato:

```bash
cd ../PET-SRAG/SRAGBack
PYTHONPATH=src .venv/bin/python -m uvicorn srag.api.main:app --port 8001
```

### Docker

`docker compose up -d` sobe `api` + `llm`. Estado verificado (2026-10-15):

- `epidemai-api:0.2.0` (2,67 GB): construída e testada. `/health`, `/status`
  e `/buscar` respondem 200 dentro do container, com o índice por volume e o
  stack de ML carregando.
- `epidemai-llm:0.2.0` (380 MB): construída e testada. Serve `/v1/models` e
  gera ("ok") de dentro do container.

Duas armadilhas que custaram tentativa e erro, já corrigidas no Dockerfile e
no compose:

1. **`--host 0.0.0.0` é obrigatório no container.** O default do litert-lm é
   `127.0.0.1`, que dentro do container é o loopback *dele*: nem o port
   mapping nem o serviço `api` alcançam. Verificado escutando `0100007F:1F91`.
2. **O cache do HuggingFace precisa ser montado.** Sem ele o container baixa
   bekko e o reranker (`unicamp-dl/mMiniLM-L6-v2-pt-v2`) na primeira requisição — medido: 181 s de `/buscar`, quase
   tudo download, não cálculo.

Os pesos (3,5 GB) e o índice entram por volume, nunca na imagem. O compose é
autocontido: não inclui o SRAGBack nem o SRAGFront.

## Medições que definem os defaults

Os defaults em `src/epidemai/config.py` vêm de medição neste corpus, não de
suposição — os comentários do próprio arquivo guardam o número e a data. As
tabelas de recall vivem lá e em `docs/PENDENCIAS.md`; **não são repetidas
aqui de propósito** (ver "Contradição pendente" abaixo).

Números sem ambiguidade de fonte:

| Decisão | Medido |
|---|---|
| `embed_max_length=768`, batch 8 | 909s → 247s na indexação (8192 dava 2,1 docs/s; 768 dá 8,1) |
| `max_num_tokens=6144` | +17% de decode contra 8192 |
| `MAX_PAL_CHUNK=450` | 2192 chunks, mediana 302 tokens, p90 726 |
| `Contextual Chunking` canônico | Success@1 57,9% (+15,8 pp), Success@3 89,5% (+5,3 pp), Success@5 94,7% (+5,3 pp) |
| cross-encoder em português | padrão mantido (`mMiniLM-L6-v2-pt-v2`), aquecido no boot e status honesto |
| HippoRAG (experimental) | desligado por padrão; produziu candidatos mas nenhum sobreviveu ao reranker (+110ms) |

### Contradição pendente nas medições

As duas tabelas de `config.py` não fecham, e isso está registrado em §30 de
`docs/PENDENCIAS.md` para não ser esquecido:

- a tabela do `cross_encoder_model` diz "sem rerank @5 = 63,2"
- a tabela do `fusao` diz "denso-20 sem rerank @5 = 89,5"

Mesmo cenário, dois números. Suspeita: os 63,2 de cima são do pool `rrf-20`,
que também marca 63,2 embaixo. Além disso o texto afirma piora "em @1 e @3"
mas a tabela não tem coluna `@3`. Enquanto não for remedido, nenhum dos dois
deve ser citado como fato.

## Por que o guard é regex

O paper arXiv 2607.01852 mediu 44% de falha na métrica de faithfulness do
RAGAs em hardware modesto. Um verificador baseado em modelo seria tão
frágil quanto aquilo que deveria proteger.

Limite honesto: o guard pega número solto sem lastro. Não pega alucinação
qualitativa ("a mortalidade é alta"). Para isso existe o selo epistêmico no
frontend, que é a segunda camada.

## Estrutura

```
src/epidemai/        o serviço — é isso que entra no wheel
  api.py             rotas HTTP
  pipeline.py        recuperar → contexto → LLM → guard
  llm_client.py      cliente do LiteRT-LM
  retrieval.py       busca densa + BM25 (FTS5) + rerank
  reranker.py        fábrica do cross-encoder de rerank
  context.py         montagem de contexto e o selo
  guard.py           citation guard
  indexar.py         ingestão dos PDFs + gate de higiene
  hierarquia.py      sumário do PDF → capítulo
  paginas.py         pdftotext + offset medido
experiments/         scripts de medição. NÃO entram no wheel.
  avaliar.py         recall@k no gabarito verificado
  exp_*.py           experimentos abertos (chunk, janela, rerankers)
docs/README.md       índice da documentação viva e histórica
docs/PENDENCIAS.md   o que ainda não foi medido
docs/archive/        investigações, revisões e planos arquivados
```

Os experimentos ficaram fora do pacote de propósito: eles são o registro
das medições que justificam os defaults, não parte do que roda em produção.
Para remover artefatos locais não versionados de experimentos e caches, use
`make limpar-legado CONFIRMAR=1`.
