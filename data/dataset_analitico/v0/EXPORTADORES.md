# Projeções de supervisão NLU — export 1.0.0

## Entrega

`exports/` contém nove JSONLs (três formatos x treino/desenvolvimento/teste), `politica.json`, `manifesto.json` e `cobertura.json`. Cada formato mantém os mesmos **35/13/12 IDs**, 60 no total. Nenhum exemplo é eliminado por limitação de representação. Os arquivos são supervisão experimental; nenhum modelo ou treinamento foi executado.

### Entrada comum

Cada registro tem `id` para rastrear avaliação e `entrada` com **somente** `pergunta`, `contexto` bruto e `politica` fixa. O ID não deve ser concatenado à entrada. A política existe em `../politica_modelo.json` relativamente ao diretório `exports/`, é configuração compartilhada da tarefa e não contém exemplos ou gabaritos por caso.

Não oferecer ao modelo fontes, categoria editorial, revisão, disponibilidade, motivo livre ou proveniência de valores herdados. As perguntas anteriores entram exatamente como histórico, sem interpretação pronta. Não truncar contexto silenciosamente. A política acompanha todos os formatos; diferenças futuras de tokenização/contexto devem ser registradas no experimento.

### Generativo

`generativo/*.jsonl`: `id`, `entrada`, `alvo_json`. O alvo é JSON canônico em string com decisão, interpretação, alternativas, lacunas, esclarecimento e razão tipada de limitação. Não contém a justificativa livre do anotador. Não é um chat template de provedor; treinamento futuro deve delimitar entrada/saída e aplicar loss somente onde apropriado, sem mostrar o alvo na entrada.

### Componentes

`componentes/*.jsonl`: `id`, `entrada`, `nos`. Cada nó usa caminho tipado (strings para chaves, inteiros para índices), tipo objeto/lista/valor e valor escalar/null. A raiz é `[]`; containers vazios são nós explícitos. Listas preservam ordem. `recompor` rejeita grafos inválidos e revalida o contrato. Caminhos são dados, nunca expressões executáveis.

A serialização é alvo para o encoder estruturado com decoder futuro, **não implementação de suas cabeças ou prova de desempenho dessa arquitetura**. Round-trip estrutural exato preserva NOT/AND/OR, coortes, normalizações, período, unidade, limites e políticas; não comprova que o modelo aprendeu a produzi-los.

### Joint/BIO parcial

`joint/*.jsonl`: `id`, `entrada`, `tokens` com offsets, `supervisao` e `cobertura`. Há alvo de decisão, métrica quando existe interpretação, BIO lexical parcial e `mascara_bio`. Métrica null não deve ser convertida em classe métrica fictícia; não há essa supervisão em uma clarificação ou recusa sem consulta.

- Tokenização de referência: `\w+|[^\w\s]` Unicode, offsets de caracteres Python, fim exclusivo. Não é tokenização subword de um modelo; adaptação posterior precisa realinhar com cuidado.
- `bio=null` e máscara falsa significam **não supervisionado**, nunca `O`. Não usar diretamente num treinador NER que exige label inteira por token ou que converta null em negativo. Aplicar loss somente aos tokens anotados, sob protocolo experimental explícito; falta certificação de completude.
- Sobreposições, duplicatas e limites desalinhados geram diagnóstico; os spans envolvidos inteiros são mascarados. Não escolher arbitrariamente um dos rótulos.
- O histórico permanece na entrada, mas nenhum rótulo token-local é inventado para entidades de turnos anteriores. `sem_supervisao_contextual` explica essa limitação mesmo quando a decisão é supervisionada.
- A projeção não codifica toda a árvore semântica nem todas as relações/normalizações: `reconstroi_alvo=false` e `anotacao_completa=false` em todos os casos. Não comparar seu F1 de spans como equivalente a consulta correta e não declarar a arquitetura A derrotada apenas porque este export parcial não é um parser completo.

## Cobertura observada

| Partição | Exemplos | Tokens anotados / totais | Exemplos com supervisão local |
|---|---:|---:|---:|
| Treino | 35 | 165 / 575 | 35 |
| Desenvolvimento | 13 | 71 / 251 | 13 |
| Teste | 12 | 68 / 215 | 12 |

No corpus atual não ocorreram conflitos de alinhamento; a ferramenta foi testada com sobreposições e desalinhamentos sintéticos. **304 de 1.041 tokens locais são supervisionados**; o restante é desconhecido, não negativo. Isso não mede cobertura de todas as entidades corretas. Generativo e componentes reconstruíram exatamente os 60 alvos. Esses números são cobertura estrutural desta versão, não acurácia, latência ou confiabilidade de modelos.

## Reprodução e integridade

```bash
uv run python -m experiments.dataset_analitico.exportar_cli data/dataset_analitico/v0 \
  --politica data/dataset_analitico/v0/politica_modelo.json \
  --saida /tmp/opencode/exports-nlu-reproducao
uv run pytest tests/test_exportadores_nlu.py tests/test_dataset_analitico.py -q
```

O destino não pode existir. O exportador lê só os quatro arquivos mestres e quatro JSONLs de `release/`, compara release versus partição recalculada e rejeita divergências. Não varre diretórios históricos ou PDFs, não usa rede e não ajusta o prompt com o teste. Uma leitura única de cada arquivo fonte permite registrar hashes dos bytes efetivamente usados.

`manifesto.json` contém versão de export/contrato/política, hashes das origens, contagens, hash/tamanho de cada saída (exceto do próprio manifesto) e hashes da política original e canônica separadamente. Formatação diferente da política pode alterar só seu hash de origem; a diferença é explícita. A ordem de leitura não deve alterar bytes; saídas são UTF-8, JSON canônico, IDs ordenados e newline final.

O manifesto é escrito **por último**: não consumir diretórios sem ele. Mesmo com manifesto, conferir nomes esperados, tamanhos e SHA-256 de todos os arquivos antes do uso. Falha de IO deixa um destino incompleto sem garantia de validade; escolher outro destino para nova geração, sem apagar trabalho alheio. Hashes não são assinatura/autenticação nem defesa contra alteração maliciosa de manifesto e arquivos juntos.

Os exports e seus metadados contêm alvos de avaliação. Somente os 35 exemplos de treino podem ser usados no ajuste. Desenvolvimento é para seleção/calibração; não alimentar o treinador com o teste. Os autores já conhecem esse teste piloto: um teste final independente continua necessário para conclusões fortes.

## Verificação e limites

Regressões observadas falhando antes da implementação de cada tarefa; testes cobrem entrada por whitelist, quatro decisões, grafos inválidos, semântica e round-trip, BIO mascarado, release adulterada, determinismo, hashes, recusa de sobrescrita e falha de IO antes do manifesto. Lint aprovado. A suíte completa antes da revisão final passou com **928 testes**, dois avisos de depreciação preexistentes.

Revisão independente aprovada, sem achados Critical/Important. A suíte repetida após geração também passou com928testes. Os12arquivos coincidiram byte a byte com preparação em memória; hashes conferidos. Pendência menor de regressão: testar diretamente índice faltante de uma lista interna, pois a fixture atual de raiz lista falha antes desse ramo. O probe independente confirmou a rejeição correta da implementação; não houve defeito funcional demonstrado.

Sem modelos selecionados, dependências novas, download, alteração em `src/epidemai`, treinamento ou publicação externa. Os arquivos dependem de um corpus documental revisado por agentes, não de adjudicação epidemiológica humana. Integração Git ainda depende de decidir como incluir os pré-requisitos do dataset que permanecem não commitados.
