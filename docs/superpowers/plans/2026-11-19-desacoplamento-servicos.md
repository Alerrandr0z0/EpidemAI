# Plano: separar responsabilidades do EpidemAI

Status: **primeiro incremento implementado, verificado e registrado por etapa; sem implantação**.
Mudanças nos serviços externos continuam sujeitas à autorização prevista neste plano.

Resultado parcial: [contrato da primeira contagem](../reports/desacoplamento-etapa-0-contagem.md).
A ambiguidade de disponibilidade em `/summary` foi corrigida e validada
localmente no provedor, sem implantação. A prova real do planejador aceitou
oito consultas indevidas em 16 casos por perda de restrições. A validação
estrutural não resolve essa perda. O usuário autorizou **confirmar o recorte**
antes da execução; não autorizou execução automática baseada na interpretação.

Fatias implementadas: fábrica NLU isolada, transporte/contratos externos,
proposta assinada, confirmação sem reinterpretação, integração REST/SSE, proxy
e controles no chat. Verificações: 1603 testes EpidemAI, 142 SRAGBack no
escopo afetado, 173 frontend, smoke desktop/mobile e 37 assertions na cadeia
HTTP real com dados sintéticos. [Relatório de entrega](../reports/desacoplamento-entrega.md).
Não implica cobertura analítica total ou validação com dados de produção.

Etapa seguinte: [LLM real e fonte local configurada](../reports/desacoplamento-validacao-local-real.md)
validaram a fábrica original e o fluxo REST/SSE em 53 verificações, incluindo
zero observado e falha de transporte controlada. A proveniência do acervo local
não foi comprovada; a homologação de produção continua separada.

### Revisão autorizada do fluxo

1. O modelo propõe uma operação; isso não executa HTTP no provedor.
2. A interface mostra fonte, operação, restrições fixas e argumentos exatos.
   Filtros mencionados na pergunta que não aparecem no escopo não foram validados.
3. Somente o clique explícito envia a confirmação assinada, válida por 300 s.
4. O servidor valida assinatura, validade e catálogo e executa o plano confirmado
   sem consultar novamente o modelo ou reconstruir filtros pelo histórico.
5. Reinício/mudança do catálogo invalida propostas. Leituras podem ser repetidas
   durante a validade; o token não é uma credencial de autorização de domínio.

Essa mudança foi aceita como alternativa ao bloqueio semântico medido; não é
evidência de melhora na interpretação, nem autoriza repor SQL local como fallback.

Base: `main` em `62d16d5`; branch de trabalho: `feat/desacoplamento-servicos`.

## 1. Objetivo e escala

Tornar o EpidemAI independente das implementações SRAG e PET-SAUDE:
interpretar perguntas, recuperar evidências documentais, coordenar a conversa
e explicar resultados recebidos, sem possuir as regras ou os bancos desses serviços.

O primeiro incremento funcional deve provar uma consulta externa de leitura.
Não construir uma plataforma de agentes para resolver essa integração.

### Responsabilidades finais

| EpidemAI | Serviço responsável pelos dados |
|---|---|
| Decompor e interpretar a pergunta | Definir indicadores, filtros e valores aceitos |
| Identificar ambiguidades e pedir esclarecimento | Validar parâmetros e autorizar acesso |
| Manter contexto conversacional explícito | Consultar dados e executar cálculos |
| Solicitar operações previstas em contrato | Informar resultado, recorte, limitações e fonte |
| Explicar evidências sem inventar cálculos | Aplicar políticas de divulgação e supressão |

O índice documental do RAG continua no EpidemAI. Não confundir esse índice com
o banco operacional/analítico SRAG, que deve deixar o caminho de produção.

### Fora deste trabalho inicial

- MCP, A2A, descoberta dinâmica de serviços ou catálogo central.
- Novo serviço de workflow, event bus ou motor de DAG.
- SQL remoto, linguagem universal de consultas ou plugins com regras de domínio.
- Novo provedor de identidade, retreino do NLU ou mudança do modelo LLM.
- Reformulação de frontend, indicadores ou cálculos dos outros serviços.
- Migração integral do PET-SAUDE antes de provar a primeira integração.
- Limpeza indiscriminada de experimentos, datasets, relatórios e histórico.

## 2. Problemas comprovados e locais de intervenção

| Problema atual | Evidência | Destino da responsabilidade |
|---|---|---|
| Escopo desconhecido recebe defaults SRAG/Mossoró | `src/epidemai/roteador.py`, `extrair_escopo` | Escopo explícito/confirmado; capacidade declarada pelo provedor |
| Composição mistura NLU, elegibilidade e consulta SRAG | `src/epidemai/composicao_nlu.py`, `compor_plano` | Separar interpretação de vinculação à operação externa |
| Parser conhece bairros, métricas e códigos locais | `src/epidemai/parametrizacao.py` | Valores/regras pertencem ao provedor; interpretação usa seu contrato |
| Contrato e compilador conhecem schema SRAG | `query_spec.py`, `compilador_generico.py` | Consulta e execução no serviço dos dados |
| Apuração abre banco local e calcula resultados | `analitico.py`, `executor_generico.py` | Consumir resultado externo autorizado |
| Fundamentação faz consultas adicionais | `claims_guard.py`, `_enriquecer_claims_coorte_territorial` | Só usar evidências recebidas, sem enriquecimento oculto |
| Histórico reconstrói consultas específicas do domínio | `estado_conversacional.py` | Separar estado da conversa de regras/códigos SRAG |

O SRAGBack já tem agregações e filtros; isso não comprova equivalência com todas
as consultas hoje aceitas pelo EpidemAI. A paridade precisa ser verificada por operação.

O contrato NLU é estruturalmente separado de SQL, mas o modelo pode carregar
restrições aprendidas no treinamento. Remover imports não demonstra generalização.

## 3. Sequência de execução

### Etapa 0 — Fixar um caso e seu contrato

Antes de alterar produção:

1. Escolher uma contagem agregada já oferecida pelo SRAGBack, com um recorte
   explícito e sem dados individuais. Não começar por todos os indicadores.
2. Registrar endpoint, argumentos, resposta, significado, autorização e erros.
3. Comparar sua definição com a consulta equivalente do EpidemAI. Documentar
   diferenças; não corrigir fórmulas de outro serviço como efeito colateral.
4. Preparar exemplos sintéticos: sucesso, zero real, dado indisponível,
   supressão, recorte ambíguo, argumento inválido e acesso negado.
5. Fechar quem executa a chamada HTTP e como sua identidade será validada.

**Direção inicial:** EpidemAI coordena uma chamada de leitura ao provedor.
Se credenciais/conectividade não permitirem isso, revisar explicitamente para
proposta–execução pelo consumidor; não implementar as duas alternativas.

**Saída:** contrato pequeno, fluxo escolhido e casos de aceite revisados.
Mudanças necessárias no SRAGBack exigem escopo próprio e autorização antes de execução.
Não começar a etapa 2 sem resolver identidade e vinculação linguagem→argumentos.

### Etapa 1 — Separar interpretação e comportamento atual

1. Expor internamente o resultado NLU sem exigir resolver, banco ou escopo SRAG.
2. Manter a saída aprendida como proposta, não como autorização ou certeza
   de disponibilidade de uma operação.
3. Isolar explicitamente a composição SRAG existente enquanto a substituição
   não está pronta. Isso é transição, não a arquitetura final.
4. Caracterizar REST/SSE, recusas, histórico e reuso por requisição antes da troca.

**Aceite:** inferência/decomposição pode ser exercitada sem importar parser,
executor ou vocabulário SRAG; comportamento publicado permanece caracterizado.
Não duplicar módulos de NLU em `experiments/`.

### Etapa 2 — Provar uma consulta externa completa

1. Reutilizar transporte HTTP existente nas dependências, se adequado.
2. Aceitar apenas operações/destinos registrados por configuração confiável;
   o modelo não fornece URL, cabeçalhos de autenticação ou SQL.
3. Usar o contrato do provedor para interpretar argumentos. A estratégia
   precisa ser demonstrada com o modelo/runtime atuais: nem NLU v6 nem
   function calling local são presumidos suficientes.
4. Validar entradas e respostas; limitar tempo, tamanho e quantidade de chamadas.
5. Preservar recorte, unidade, disponibilidade, qualidade e proveniência.
6. Produzir resposta e eventos SSE a partir das evidências recebidas.

**Aceite:** caso escolhido funciona com provedor simulado e real; ambiguidades
pedem esclarecimento; falhas não acionam SQL local ou Bi-Encoder.
Se a vinculação semântica falhar, registrar resultado e revisar a etapa:
não remendar com um novo parser SRAG no núcleo nem iniciar retreino automaticamente.

### Etapa 3 — Migrar a cobertura necessária e retirar o domínio local

1. Inventariar consultas e consumidores atuais; classificar cada comportamento
   como equivalente externo, mudança explícita ou indisponível.
2. Migrar somente operações necessárias, em fatias verificáveis.
3. Trocar a apuração e retirar consultas adicionais do `claims_guard`.
4. Remover defaults globais SRAG/Mossoró. Distinguir ausência de informação
   de restrição explícita desconhecida; nunca apagar a segunda.
5. Separar histórico de conversa de coortes/argumentos aceitos pelo provedor.
   Referências de contexto devem preservar origem e recorte; recusas não
   autorizam herança silenciosa.
6. Retirar do caminho de produção o resolvedor, vocabulário, `QuerySpec`,
   compilador e executor específicos. Excluir arquivos apenas após verificar
   consumidores; não mover a implementação inteira para outra pasta.
7. Atualizar configuração, documentação e instruções de execução afetadas.

**Aceite:** uma pergunta analítica não lê snapshot SRAG local, nem como fallback,
nem para compor evidências; o RAG documental continua operacional.
Não afirmar paridade total se alguma operação tiver sido retirada.

### Etapa 4 — Demonstrar independência e encerrar

1. Integrar um provedor fictício pequeno, com vocabulário diferente, sem alterar
   o núcleo para acrescentar condicionais por projeto.
2. Verificar que configurações não contêm scripts, fórmulas, SQL ou regras
   de autorização interpretadas pelo EpidemAI.
3. Conferir se o contrato comporta uma operação real do PET-SAUDE.
   Integração funcional PET fica em escopo posterior, caso exija mudanças próprias.
4. Atualizar README e `docs/PENDENCIAS.md` com resultado e limites demonstrados.

**Aceite:** adicionar/remover uma integração não altera a implementação de
métricas no EpidemAI porque essas métricas já não são implementadas nele.

## 4. Contratos mínimos, não um modelo universal

Os nomes e a serialização serão definidos na etapa 0, aproveitando contratos existentes.

- **Operação:** identificador estável, versão, descrição, argumentos e resposta;
  limites e exigências de acesso publicados pelo proprietário.
- **Resultado:** identificador, valor/unidade quando divulgáveis, recorte efetivo,
  disponibilidade, qualidade, fonte e data de corte quando aplicáveis.
- **Falha:** distinguir entrada inválida, acesso negado, indisponibilidade e timeout.
- **Conversa:** origem dos resultados e esclarecimentos pendentes; credenciais
  nunca fazem parte do histórico ou prompt.

Disponibilidade, método de estimativa e completude são eixos diferentes.
Supressão não equivale a zero. Numerador/denominador não devem ser divulgados
se isso permitir reconstruir um valor protegido.

O provedor calcula os indicadores; EpidemAI pode formatar e explicar, não inventar
taxas, denominadores, tendências ou enriquecimentos ausentes.

## 5. Verificação e responsáveis

Durante a implementação, cada fatia começa com testes do comportamento pretendido.
O implementador verifica seu escopo; o integrador reconcilia as mudanças e executa
uma validação final, sem repetir evidência que continue válida.

| Afirmação | Evidência mínima | Responsável |
|---|---|---|
| NLU independente do domínio local | Import isolado e teste de composição sem parser/banco SRAG | Implementador EpidemAI |
| Interpretação correta | Casos com paráfrases, ambiguidades, restrições desconhecidas e operação ausente | Implementador EpidemAI |
| Contrato externo respeitado | Cliente com HTTP simulado + verificação no provedor | Implementadores dos dois serviços |
| Autorização preservada | Negativa não causa fallback ou tentativa alternativa | Implementadores dos dois serviços |
| Sem leitura analítica local | Teste que falha se o caminho externo abrir o banco SRAG | Implementador EpidemAI |
| Resposta fiel | Zero, supressão, parcialidade, unidade e recorte preservados em JSON/SSE | Implementador EpidemAI |
| Contexto não contamina recortes | Troca de provedor, elipse ambígua e turno após recusa | Implementador EpidemAI |
| Independência extensível | Provedor fictício sem condicionais específicas no núcleo | Integrador |

Testes novos devem ser offline, com fixtures sintéticas, sem checkpoint baixado,
LLM vivo ou base de produção. O smoke real usa apenas agregado autorizado.
Registrar comandos exatos, exit codes e evidências de cada etapa.

Comandos existentes para os escopos afetados:

```bash
PYTHONPATH=src:experiments uv run --locked --all-extras pytest \
  tests/test_integracao_nlu.py tests/test_nlu_runtime.py \
  tests/test_reuso_analise_request.py tests/test_api_analitico.py \
  tests/test_stream_analitico_fases.py tests/test_claims_guard.py -q
```

Esses testes caracterizam a base atual; atualizar seus caminhos após remoções
deliberadas e acrescentar os novos testes de contrato/fronteira.
Não remover assertions de segurança só porque descrevem a implementação anterior.

Fechamento, na ordem do repositório:

```bash
make lint
make arquitetura
make format-check
make type-check
make test-fast
make audit
make verificar-testes
uv build
make test-all
```

Usar Python 3.12 e lock atual. Não ampliar silenciosamente os escopos de lint,
formatação ou mypy. Gates do outro serviço seguem suas próprias instruções.

## 6. Compatibilidade e reversão

- Inventariar consumidores de REST/SSE antes de mudar campos ou eventos.
- Preservar contratos publicados quando possível; mudanças incompatíveis
  exigem decisão explícita e migração coordenada, não alteração silenciosa.
- A coexistência temporária deve ter seleção explícita: falha externa nunca
  escolhe execução local automaticamente.
- Reversão é por incremento/release controlado, não fallback escondido.
- Encerrar retirando a integração antiga; não manter dois caminhos permanentes.
- Não alterar artefatos de avaliação NLU para fazer a migração parecer equivalente.

## 7. Próxima ação e pontos de decisão

**Corte entregue:** contagem anual de notificações, com confirmação obrigatória
e sem caminho HTTP para SQL analítico local.

| Etapa | Evidência e limite |
|---|---|
| 0 | Contrato SRAG registrado; operação pública de leitura, disponibilidade distinta de zero. Vinculação automática falhou e foi substituída pela confirmação autorizada. |
| 1 | Fábrica NLU independente; parser/estado analítico fora do RAG e da API. Modelo/benchmark preservados, sem retreino. |
| 2 | REST/SSE, confirmação assinada, transportes e qualidade testados; cadeia proxy→EpidemAI→summary com LLM real e fonte local configurada, sem mock. Sem homologação da origem dos dados ou deployment. |
| 3 | Execução local e enriquecimento SQL retirados do caminho HTTP; perdas de cobertura declaradas. Módulos históricos continuam standalone, não como fallback. |
| 4 | Provedor fictício de biblioteca usa o mesmo núcleo; formato de contagem PET comportado, mas JWT/delegação não integrados. Ainda há especializações documentais no repositório. |

PET-SAUDE está fora do escopo atual; não modificar seu repositório ou implementar
sua integração sem nova autorização.

Escopos posteriores, não implementados silenciosamente neste corte:
validação operacional com agregado autorizado, cobertura de outras operações
e neutralização das especializações documentais remanescentes.
Não declarar paridade nem independência completa com base somente
na remoção dos bancos do fluxo.

Este plano é a sequência de trabalho; `docs/PENDENCIAS.md` permanece o índice
do backlog e o registro de medições, sem criar uma segunda lista concorrente.

## 8. Referências de decisão

- [OpenAPI 3.1.1](https://spec.openapis.org/oas/v3.1.1.html):
  descrever a fronteira HTTP, sem confundir schema com significado.
- [Anti-Corruption Layer](https://learn.microsoft.com/en-us/azure/architecture/patterns/anti-corruption-layer):
  traduzir contratos sem duplicar regras de negócio.
- [OAuth Token Exchange](https://www.rfc-editor.org/rfc/rfc8693.html):
  distinguir identidade do ator e do usuário; não prescrever infraestrutura.
- [W3C PROV](https://www.w3.org/TR/prov-overview/):
  identificar evidências e sua origem, sem exigir RDF.
- [ToolSandbox](https://arxiv.org/abs/2408.04682):
  avaliar contexto, informação insuficiente e dependências, não apenas JSON válido.

As referências orientam escolhas. Não obrigam a adotar protocolos, produtos
ou uma escala operacional que o projeto não precisa.
