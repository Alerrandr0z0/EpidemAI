# Roteamento documental: primeira fatia sem planejamento generativo

## Problema e decisão

A migração de consultas externas tornou o Gemma responsável por decidir
documental/dados/clarificação antes de qualquer pergunta textual. No caminho
documental isso podia exigir duas inferências sequenciais: roteamento e resposta.
A NLU v6 ficou fora desse caminho.

O usuário contestou o custo e o atrito da confirmação em toda consulta de
dados, e propôs reconhecimento documental determinístico como solução
transitória. Esta fatia trata **somente o desvio documental**; não resolve
a interpretação de parâmetros nem remove a confirmação das consultas externas.

## Avaliação do checkpoint NLU v6

[Resultados completos dos 16 casos sintéticos](roteamento-nlu-v6-avaliacao.json).

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src:experiments \
  /tmp/opencode/epidemai-py312/bin/python \
  /tmp/opencode/roteamento-nlu-v6/avaliar.py
```

Exit 0. Python 3.12.13, Torch 2.15.0+cpu, quatro threads, sem downloads.
O loader verificou o checkpoint SHA-256
`c39f093c528a5d6090a9d68c87aba98fd84a1e0d9828d673b5675da15c5f8a98`.
Base `Itau-Unibanco/NorBERTo-base`, revisão
`db73446f89c96044863ea05a39f680524b84bccb`, `CONFIG_V6` preservada.

- Carga do serviço: **7,660 s**; o tempo desde o início, incluindo imports
  anteriores à carga, também está registrado no artefato.
- Inferência com modelo carregado: média **35,99 ms**, mínimo **25,01 ms**,
  máximo **72,80 ms**, incluindo a primeira inferência.
- Seis casos documentais: três componentes `clarificar` e três `fora_escopo`.
- Quatro casos mistos: seis componentes, todos `clarificar`.
- “E em 2024?” recebeu `executar` mesmo sem histórico.
- Nenhum import de roteador, parser, resolvedor, executor analítico ou
  pipeline documental durante a avaliação.

O contrato dispõe de `executar`, `clarificar`, `fora_escopo`,
`nao_respondível`; **não possui rótulo DOCUMENTAL**. Portanto, baixa latência
não basta para promovê-lo a roteador documental. `fora_escopo` não foi
remapeado para documental; `executar` não foi interpretado como autorização.
Os casos de biblioteca são exploratórios, não uma política de escopo.
Não houve retreino ou alteração dos artefatos de avaliação existentes.

## Implementação limitada

Em `ServicoConsultas.responder`, a ordem passa a ser:

1. Se há token, validar e executar/recusar a confirmação como antes.
2. Sem histórico, reconhecer o enunciado inteiro das formas:
   - `O que é X` ou `O que é X?`;
   - `Defina X` ou `Defina X.`;
   - `X` deve ser exatamente uma palavra alfabética Unicode.
3. Se reconhecido, retornar a decisão documental diretamente à API.
4. Caso contrário, manter o planejador existente temporariamente.

Maiúsculas, normalização NFC e espaços externos são aceitos. O texto original
da pergunta não é modificado. Nenhuma lista de agravos, métricas, municípios
ou particularidades do provedor foi acrescentada.

O reconhecimento independe de catálogo vazio ou preenchido. O RAG continua
responsável por encontrar evidência: reconhecer uma definição não garante
resposta disponível, nem permite usar valores operacionais sem fonte.

Exemplos reconhecidos: “O que é SRAG?”, “O que é fotossíntese?” e
“Defina publicação.”. Exemplos deliberadamente fora da fatia:

- “O que é uma semana epidemiológica?” — expressão com várias palavras;
- “Qual é a incidência?” — pode pedir um indicador observado;
- “O que é incidência em 2024?” — possui complemento;
- “O que é SRAG e quantas notificações houve em 2024?” — pedido misto;
- perguntas com histórico, múltiplas orações, números ou referências elípticas.

Não reconhecer **não significa** classificar como dados ou fora de escopo.
Significa apenas que esta otimização não decidiu a rota.

## Verificação

TDD registrado: a rodada inicial falhou antes da implementação. Na revisão,
dois testes adicionais falharam antes de remover a dependência indevida do
catálogo. Após correção: **156 testes focados passaram**, além do teste
isolado de independência do pipeline.

As integrações REST/SSE usam o serviço real com duplos offline de RAG,
planejador e transporte. Com e sem catálogo:

- zero chamadas ao planejador para as definições reconhecidas;
- uma chamada à geração documental por requisição;
- zero chamadas ao provedor e nenhuma proposta/token;
- payload final equivalente entre REST e SSE;
- quantitativos/mistos não passam pelo desvio;
- confirmação válida ou inválida mantém precedência e não chama o LLM.

Isso demonstra economia de **uma chamada de planejamento** no subconjunto,
não redução de latência medida ponta a ponta com o Gemma real. O custo de
4,1–4,6 s observado na prova anterior não deve ser apresentado como ganho
universal desta mudança.

### Fechamento da fatia

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/opencode/epidemai-py312
export UV_NO_SYNC=1
make lint
make arquitetura
make format-check
make type-check
make verificar-testes
PYTHONPATH=src:experiments /tmp/opencode/epidemai-py312/bin/python -m pytest -q
uv build --offline
```

Todos exit 0. Suíte completa: **1634 passed, 1 xfailed**, quatro warnings de
dependências, em 116,79 s. Quatro contratos de arquitetura preservados;
nenhuma asserção de teste existente alterada. Wheel e sdist gerados.
Logs: `/tmp/opencode/roteamento-direto-*.log`.

Uma verificação independente de 12 enunciados reservados também passou:
quatro definições alfabéticas de outros termos reconhecidas, oito pedidos
com complemento/número/múltiplas orações ou forma não suportada não desviados.
Não é uma medida de acurácia geral de roteamento.

## Pendências explícitas

- A maioria das formulações ainda usa o planejador generativo.
- A NLU v6 não foi reinserida como classificador de rota sem validação.
- A confirmação obrigatória para consultas de dados permanece no piloto:
  reduzir esse atrito requer corrigir a preservação do pedido e avaliar
  execução automática de leituras, não simplesmente remover o controle.
- Não ampliar gradualmente esta função até virar outro parser especializado.
  Um classificador treinado para rotas deve ter rótulos e avaliação próprios,
  incluindo documental/dados/misto/ambíguo e domínios não vistos.
- PET-SAUDE não foi acessado ou alterado.
