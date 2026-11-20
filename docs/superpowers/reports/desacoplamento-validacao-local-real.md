# Validação funcional local: LLM real e fonte configurada do SRAGBack

**Resultado: PASS, 53 verificações.** Fonte local não simulada nesta execução;
proveniência do acervo não comprovada. Não constitui homologação de dados de
produção, implantação ou demonstração de generalização semântica.

[Evidência estruturada, sem tokens](desacoplamento-validacao-local-real.json).

## Escopo e autorização

O usuário autorizou validar o fluxo com o LLM real e contagens agregadas
do SRAGBack, sem ampliar indicadores. PET-SAUDE permaneceu fora do escopo:
nenhuma leitura ou alteração nesse repositório nesta etapa.

Foram usados somente os totais da operação publicada pelo provedor, para
2024 e 1900. Nenhum registro individual, credencial, token de confirmação
ou resposta bruta foi persistido como evidência.

## Ambiente e versões

| Componente | Versão/revisão |
|---|---|
| EpidemAI | Python 3.12.13, `67d97b32cf383e73a91e5fda3d49ac9e9a73f40a` |
| SRAGBack | Python 3.14.10, `58558639ed99444664008db4dacc7db3c5b44c27` |
| LLM | LiteRT-LM oficial local, `gemma-4-E2B-it.litertlm`, porta 8081 |
| Frontend | Revisão registrada `f49d5541ada42afed551a7e1b0df149f1823c416`; navegador não reexecutado nesta etapa |

O SRAGBack selecionou seu SQLite local `data/processed/srag_mossoro.db`.
O arquivo não foi criado, alterado ou substituído pelo smoke; contudo,
seus metadados não comprovam ingestão operacional ou ausência de fixtures
anteriores. `source_real=true` no JSON significa **fonte configurada sem mock
neste smoke**, não certificação de produção.

## Procedimento

```bash
# Diretório EpidemAI
make llm

# Script temporário de verificação, sem instalação de dependências
/home/alerrandro/Projects/PET-SRAG/SRAGBack/.venv/bin/python \
  /tmp/opencode/desacoplamento-live/run.py

# Restaurar o estado inicial do LLM
make llm-parar
```

O comando do smoke terminou com **exit 0**, em **24,112 s**.
Os scripts temporários são específicos deste ambiente; o JSON registra a
execução observada, não substitui um procedimento portátil de deployment.

- Dois processos temporários, loopback e portas livres, com routers/proxy reais.
- `lifespan`/warmup das aplicações desabilitados; o LLM foi iniciado/aquecido
  pelo comando oficial.
- Catálogo copiado para arquivo temporário, alterando somente a URL de destino
  para a porta temporária do próprio SRAGBack.
- Fábrica `api.obter_servico_consultas` original, incluindo carregamento,
  validação e identidade do catálogo. A primeira prova instrumentada que
  substituía essa fábrica não foi usada como resultado final.
- Instrumentação conta chamadas de `LlmClient.chat` e delega à implementação
  real, sem alterar respostas. Middleware conta acessos a `/api/summary`.
- O pipeline documental foi bloqueado para detectar fallback. A telemetria
  foi desabilitada no processo temporário para não persistir requisições;
  seu funcionamento não foi validado por este smoke.

## Resultados

Baseline direto no endpoint real do provedor:

```text
GET /api/summary?years=2024&base=notificados → total=163
GET /api/summary?years=1900&base=notificados → total=0
```

Esses números descrevem o acervo local disponível. O zero de 1900 não
comprova ausência histórica de doença nem completude de cobertura temporal.

Para **ambos os anos**, em REST e SSE:

1. A pergunta ao proxy gerou proposta com operação, argumento anual e
   restrições públicas exatamente iguais ao catálogo.
2. A proposta fez uma chamada ao LLM e **zero consultas** ao `/summary`.
3. Somente após validar explicitamente esse escopo, o smoke enviou a
   confirmação correspondente.
4. A confirmação fez **uma consulta** ao provedor, **sem nova inferência**.
5. Resultado, operação, argumentos e recorte coincidiram com a proposta;
   o valor coincidiu com o baseline.
6. Os hashes dos resultados REST/SSE foram iguais, inclusive no cenário zero.

O recorte é o acervo relacionado a Mossoró por notificação **ou** residência,
base `notificados`, ano epidemiológico de `DT_SIN_PRI`. Não foi reinterpretado
como contagem exclusivamente de residentes ou de casos confirmados.

### Indisponibilidade controlada

O cenário de falha usou outro catálogo temporário apontando para uma porta
local sem serviço e exigiu nova proposta/confirmação. Foi explicitamente
marcado `source_real=false`.

Resultado: `SEM_RESPOSTA`, motivo `unavailable`, sem `resultado_consulta`,
sem falso zero e sem nova inferência na confirmação.

Essa é uma prova de falha de transporte controlada: **não foi provocada uma
pane no banco/fonte real**. Os cenários de erro 503 da fonte/cache continuam
cobertos pelos testes offline da etapa anterior.

### Contadores e tempos observados

- **5 chamadas reais ao LLM:** quatro propostas reais e uma proposta do
  cenário de transporte indisponível.
- **6 chamadas ao `/summary`:** dois baselines e quatro confirmações reais.
- **0 chamadas ao pipeline documental**, nenhum fallback SQL do EpidemAI.
- Latências individuais constam no JSON; são observações locais, não SLO,
  benchmark de desempenho ou garantia de TTFT.

## Encerramento e limites

Os dois subprocessos foram encerrados; as portas temporárias foram
verificadas fechadas. O LLM também foi encerrado, restaurando o estado
inicial dos três serviços.

Nenhuma alteração no código das aplicações, bases, dependências ou
configuração persistente foi necessária. O commit desta etapa registra
somente relatório/evidências e atualização do estado do plano.

A confirmação continua obrigatória. Esta prova não reverte o achado de
perda de restrições no modelo, não amplia cobertura de consultas e não
autoriza exposição pública ou implantação automática.
