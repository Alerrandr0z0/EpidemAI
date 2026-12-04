# EpidemAI

Serviço conversacional com RAG documental e consultas a provedores HTTP.
O corpus atual cobre vigilância epidemiológica; as integrações não devem
transferir bancos ou regras de negócio dos provedores para o EpidemAI.
Recupera nos **Guias de Vigilância em Saúde do Ministério da Saúde**, monta
contexto citável e responde com um **selo epistêmico atribuído pelo
serviço, nunca pelo modelo**.

**Trabalho em andamento:** [desacoplamento de serviços](docs/superpowers/plans/2026-11-19-desacoplamento-servicos.md); demais medições em [PENDENCIAS](docs/PENDENCIAS.md). Resultados históricos não são planos paralelos de execução.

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
| `POST /perguntar-stream` | mesma decisão e resposta final, em eventos SSE |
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

O selo documental é `DOCUMENTAL` ou `SEM_RESPOSTA`. Consultas externas só
executam após confirmação explícita e usam `DADO_PARCIAL`, com as limitações
de qualidade declaradas. Uma proposta ainda não é resultado: usa `SEM_RESPOSTA`
e `rota=CONFIRMAR`. O servidor atribui os selos, não o modelo.

### Consultas externas: propor, confirmar, executar

O provedor mantém um catálogo declarativo; o deployment escolhe o arquivo
por `EPIDEMAI_CAPACIDADES`, sem integração padrão SRAG/PET. O modelo propõe
uma operação e argumentos, mas **não executa** a chamada.

A resposta mostra fonte, restrições fixas e parâmetros. O usuário confirma
esse escopo com `confirmacao_consulta`; o servidor executa o plano assinado,
sem reinterpretar a confirmação ou reconstruir filtros do histórico.
Expiração, reinício ou alteração do catálogo exigem nova proposta.

O caminho HTTP não usa mais `QuerySpec`, resolvedor/SQL local ou enriquecimento
oculto pelo `ClaimsGuard`. Falhas externas não escolhem o executor antigo.
Sem catálogo, não há operações externas disponíveis; perguntas documentais
continuam usando o RAG. O planejamento textual depende do LLM, mas uma
confirmação válida não depende de nova inferência nem do índice documental.

Definições simples sem histórico (`O que é X?` / `Defina X.`, com `X` de uma
palavra alfabética) vão diretamente ao RAG, sem planejamento pelo Gemma.
As demais formulações ainda passam pelo planejador; essa otimização não é
um classificador geral nem elimina a confirmação das consultas de dados.

Contrato, configuração, limites e exemplos: [integrações de consultas](docs/integracoes-consultas.md).

### NLU v6 e caracterização histórica

O runtime canônico continua em `src/epidemai/nlu/`, usado também por treino e
avaliação. `nlu.fabrica.obter_servico_nlu` permite instanciá-lo sem parser SRAG.
Ele prevê componentes/decisões/dependências, não parâmetros executáveis, e não
é usado como autoridade de capacidades no novo fluxo HTTP.
O checkpoint, se usado em avaliações, segue configurável por
`EPIDEMAI_NLU_CHECKPOINT`; seu carregamento offline verifica SHA-256 e usa
`weights_only=True`. Os módulos analíticos antigos permanecem para
caracterização standalone, não como alternativa de produção.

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
