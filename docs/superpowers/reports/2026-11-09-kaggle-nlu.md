# Execução NLU no Kaggle — plano incremental

> Histórico de execuções e diagnósticos, não plano ativo. O plano único está em `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`; resultados de versões distintas não devem ser combinados como uma única execução.

**Objetivo:** executar no Kaggle o mesmo experimento implementado no repositório, sem código de treinamento duplicado no notebook.
**Base:** direção aprovada na conversa; exports em `data/dataset_analitico/v0/exports`, contrato0.2.0. Execução nativa; usuário pediu prosseguir sem nova rodada de escolha de plataforma.

## Restrições
- Não instalar o projeto inteiro com seu índice PyTorch CPU em Kaggle.
- Não publicar dados/notebooks nem usar credenciais sem autorização.
- Não alterar35/13/12, não fornecer gabaritos como entrada nem ajustar com teste.
- Modelos concretos e decoders ainda precisam ser definidos; um preflight não é treinamento concluído.

## Etapas
- [x]1. Criar preflight offline do pacote: hashes, contagens, versões e CUDA; regressões para arquivos corrompidos e caminhos externos. `verificar_exports(base: Path) -> dict`, CLI exige GPU no Kaggle e permite diagnóstico CPU explícito local. Tests em `tests/test_kaggle_nlu.py`; implementação em `experiments/dataset_analitico/kaggle.py`.
- [ ]2. Selecionar revisões/licenças de modelos concretos e implementar avaliação comum antes do ajuste. Não usar BIO parcial como parser completo.
- [ ]3. Implementar adaptadores/treinamento com checkpoints e loss correta, alinhamento subword e limites sem truncamento silencioso; notebook fino chamará os módulos. Validar com modelos sintéticos antes da GPU.
- [x] 4. Executar no Kaggle, registrar hardware real, configurações, sementes, memória, métricas e falhas; baixar artefatos. Avaliar teste somente após congelar configurações.
- [x] 5. Executar rodada expandida no Kaggle (107 exemplos balanceados): consolidar v1, exportar generativo/componentes/joint, criar dataset privado `alerrandr0z0/epidemai-nlu-dados-expandidos-v1` e executar kernel `alerrandr0z0/epidemai-nlu-treino-expandido-v1` em GPU Tesla T4. Diagnosticada a causa estrutural do colapso no classificador de blocos (política estática diluindo o sinal semântico).

Cada implementação segue testes primeiro, execução falhando, implementação mínima, testes passando e suíte completa. Etapa1 não instala dependências, baixa modelos ou envia dados. Etapas2–4 terão decisões registradas antes de consumir compute.

## Progresso da etapa 2

Criado `experiments/dataset_analitico/avaliacao_piloto.py` com `avaliar(esperados: list[tuple[str, dict]], previsoes: dict[str, Any]) -> dict`: conta falhas e erros entre executadas, risco seletivo, cobertura e matriz de decisões. Usa comparação estrutural exata conservadora; não normaliza equivalências lógicas nem avalia qualidade textual da clarificação. Exemplos ainda precisam de revisão manual. Testes sintéticos `tests/test_avaliacao_nlu_piloto.py` demonstraram RED→GREEN. Etapa 2 permanece aberta: falta escolha documentada de modelos, avaliação de licenças/revisões, intervalos de confiança, protocolo de avaliação e adaptadores concretos. Não afirmar benchmark concluído nem usar as 12 questões de teste para ajuste.

### Candidata encoder para treinamento real

Primeira candidata de encoder: [`sagui-nlp/debertinha-ptbr-xsmall`](https://huggingface.co/sagui-nlp/debertinha-ptbr-xsmall), revisão `f15ef7e1998ba249d1ec5e52a70a59903f984baa`, licença MIT conforme o cartão do modelo. A [API do modelo](https://huggingface.co/api/models/sagui-nlp/debertinha-ptbr-xsmall) informa 40.795.392 parâmetros, idioma português, pesos públicos e acesso sem gate. Consulta em 09-11-2026. Fixar a mesma revisão para modelo e tokenizer e conferir disponibilidade e licença ao baixar.

O checkpoint é um encoder de base (`DebertaV2Model`), não um interpretador analítico pronto: requer cabeças, supervisão e decodificação apropriadas. O BIO parcial não reconstrói todo o contrato; avaliar saídas apenas no escopo efetivamente suportado e não alegar comparação integral até existir um adaptador completo. A candidata generativa documentada em `docs/superpowers/specs/2026-11-09-primeiro-treinamento-nlu.md` não está escolhida para execução: o usuário pediu modelos que sejam candidatas reais, não um treinamento descartável de pipeline. Albertina continua candidata a verificar, sem revisão ou licença fixadas aqui.

### Restrição de comprimento e primeiro resultado parcial

Tokenização do JSON de entrada integral com o tokenizer da revisão fixada: treino 880–970 tokens (35/35 acima de 512), desenvolvimento 886–925 (13/13 acima de 512). O limite de posições do modelo é 512. A primeira etapa experimental classificará somente a decisão em quatro classes, não a interpretação completa; preservará todos os tokens em blocos e agregará representações do encoder, sem truncar. A agregação entre blocos não permite atenção cruzada direta entre tokens de blocos distintos, portanto pode perder relações necessárias: este resultado não autoriza execução de consultas. O conjunto é extremamente desbalanceado: treino 26 executar, 6 clarificar, 2 nao_respondível, 1 fora_escopo; desenvolvimento 11 executar, 1 clarificar, 1 fora_escopo. Reportar matriz de confusão e contagens, não apenas acurácia. Não usar teste para escolha do checkpoint.

Progresso: divisão e tokenização em blocos com CLS/SEP e padding testadas; agregação pela média dos CLS, uma loss por exemplo, treino de época e matriz de decisões testados em CPU com encoder sintético. Loader de treino/desenvolvimento não permite carregar teste e mantém gabaritos fora da entrada. Tokenizer real verificado no primeiro exemplo de treino: 892 tokens preservados, em dois blocos de até 512.

### Primeira execução real (CPU local, exploratória)

Executado `python -m experiments.dataset_analitico.treinar_cli ... --epocas 5 --cpu`: modelo real, semente 42, taxa 0.0001, limite 512, 339 s. Artefatos em `experiments/dataset_analitico/resultados/debertinha-v1/` (`melhor.pt` época 3 por menor loss de desenvolvimento, `ultimo.pt`, `metricas.json`).

Resultado: colapso na classe majoritária. Em desenvolvimento, 11/13 acertos (0,846), exatamente a taxa da classe `executar`; todas as 13 previsões foram `executar`. Recall de `clarificar` e `fora_escopo` igual a zero. Loss de desenvolvimento: 0,770 (época 1), 2,127 (2), 0,625 (3), 0,677 (4), 0,676 (5). Isso não é aprendizado útil da tarefa nem resultado publicável. Causas prováveis: 35 exemplos, forte desbalanceamento e sinal fraco na agregação por média de CLS.

Ruling: não enviar este treinamento ao Kaggle como se fosse o experimento válido. O treino local em CPU foi um teste de integração ponta a ponta, feito porque o PyTorch local é CPU-only e porque o envio de dataset/kernel privado ao Kaggle é efeito externo que exige autorização explícita. Um job de GPU com o mesmo colapso só gastaria cota. Custo se errado: atraso de uma rodada de GPU; benefício: não confundir colapso de classe com resultado do modelo.

### Execução privada no Kaggle (concluída em GPU Tesla T4)

Pacote privado `alerrandr0z0/epidemai-nlu-debertinha-v1` criado com `codigo.tar` (módulos de treino), pesos/tokenizer do DeBERTinha na revisão fixada e apenas `treino.jsonl`/`desenvolvimento.jsonl` do export generativo. Download de verificação: `treino.jsonl` 35 linhas, sha256 `b3eaf5ca638d958c4e87b4638a5018aabe472459d64e52bfba1019698c6b4d09`; `desenvolvimento.jsonl` 13 linhas, sha256 `83bb12f69729062a57a42ae064cb780b2e87e63bff5f2df6723fc4110716036f`. Idênticos ao manifesto local e ao arquivo usado no treino local.

Kernel privado `alerrandr0z0/epidemai-nlu-debertinha-treino-v1`: executado com sucesso no Kaggle com status `COMPLETE`.
- **Hardware confirmado**: GPU NVIDIA Tesla T4 (`torch 2.11.0+cu130`, Python 3.13.16, transformers 5.20.2, accelerate 1.15.0).
- **Tempo e memória**: 45,68 segundos (5 épocas), pico de VRAM alocada de 1.632.961.536 bytes (~1,63 GB).
- **Artefatos baixados e verificados localmente** em `experiments/dataset_analitico/resultados/debertinha-kaggle/`:
  - `melhor_modelo.pt` (156 MB): checkpoint da época 3 (menor loss de desenvolvimento: 0,6424).
  - `metricas.json` (3,3 KB): histórico completo de épocas, perdas e matriz de confusão.
- **Resultados e diagnóstico**:
  - Época 1: loss treino 1,234 | dev loss 0,761 | acertos dev 11/13
  - Época 2: loss treino 1,389 | dev loss 0,743 | acertos dev 11/13
  - Época 3 (melhor): loss treino 1,032 | dev loss 0,642 | acertos dev 11/13
  - Época 4: loss treino 0,950 | dev loss 0,649 | acertos dev 11/13
  - Época 5: loss treino 0,898 | dev loss 0,662 | acertos dev 11/13
  - Matriz de confusão em desenvolvimento: 11 `executar` previstos como `executar`; 1 `clarificar` previsto como `executar` (erro); 1 `fora_escopo` previsto como `executar` (erro).
  - O experimento confirma empiricamente em GPU o mesmo colapso observado na CPU local: o modelo prediz a classe majoritária (`executar`) para todos os exemplos, alcançando 84,6% de acurácia nominal (11/13) mas recall zero nas classes minoritárias (`clarificar`, `fora_escopo`).
  - O pipeline ponta a ponta (dataset privado, tokenização em blocos sem truncamento, backprop por exemplo em GPU, checkpoints e métricas) está validado e funcional. O próximo passo de modelagem exige tratar o desbalanceamento de classes (ex: ponderação na cross-entropy, focal loss ou amostragem balanceada) antes de avançar para a decodificação estruturada completa.

### Execução expandida no Kaggle (107 exemplos de treino, GPU Tesla T4)

- **Dataset privado v1**: `alerrandr0z0/epidemai-nlu-dados-expandidos-v1` criado com 107 exemplos de treino expandidos e balanceados (44 executar, 30 clarificar, 20 nao_respondível, 13 fora_escopo) e os 13 exemplos de desenvolvimento originais. Teste rigorosamente ausente.
- **Kernel privado**: `alerrandr0z0/epidemai-nlu-treino-expandido-v1` executado com status `COMPLETE` em GPU NVIDIA Tesla T4 (PyTorch 2.11.0+cu130, Transformers 5.20.2, 14,56 GB VRAM).
- **Resultados em desenvolvimento**:
  - Tanto o modo natural quanto o ponderado apresentaram menor perda na época 2 (`loss_dev` 0,597 natural; 0,628 ponderado), com 11/13 acertos e a mesma matriz de predições `[[11, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]`.
- **Hipótese de diluição de sinal (reclassificada, não confirmada como causa única)**:
  - Medido: a serialização integral injeta 826 tokens idênticos de política por exemplo (56% do input) contra ~26 tokens de pergunta (mín. 9, máx. 93).
  - Medido (geometria CLS, encoder pré-treinado): razão inter/intra classes de distâncias = **1,040** no modo integral (agregação real por média de CLS de blocos) e **1,053** no modo enunciado. A escala das representações é 20× menor no modo integral, mas a separabilidade relativa é praticamente idêntica nos dois modos — ambos quase linearmente inseparáveis.
  - Consequência metodológica: o diagnóstico de 2026-11-09 rotulou a diluição como "descoberta estrutural" sem medição causal completa. O registro correto é hipótese cofundadora, não causa única. A verificação decisiva exige comparar modos de entrada sob o mesmo regime, com acurácia de treino registrada por época (teste de memorização) e métricas macro, não apenas acurácia em dev de 13 exemplos (11 da classe `executar`), onde acurácia de 84,6% equivale ao prior.

### Limitações estruturais do conjunto de desenvolvimento e protocolo do conjunto de teste (registro de 2026-11-09)

- O conjunto de desenvolvimento possui **13 exemplos** — 11 da classe `executar`, 1 `clarificar`, 1 `fora_escopo` — e **zero instâncias de `nao_respondível`**. Nenhuma métrica em desenvolvimento certifica empíricamente a classe `nao_respondível`; essa classe só terá evidência com métricas macro por classe ou uma partição de dev ampliada. Acurácia agregada em dev, sozinha, não é certificação global: com prior da classe majoritária de 84,6%, melhora nominal pequena pode não significar aprendizado útil.
- O conjunto de **teste (12 exemplos) permanece lacrado**: não entra em treino, não entra em seleção de checkpoint e não é usado para ajustar hiperparâmetros. Ele só será avaliado após a conclusão da arquitetura de **decodificação completa** (predição de spans e campos estruturados do `AlvoSemantico`, não apenas a decisão de 4 classes). A avaliação em teste será exploratória, pois os autores conhecem os casos; não será alegada como validação independente.
- Dados estritamente documentais e sintéticos; nenhuma afirmação de desempenho clínico ou julgamento especializado humano é suportada por esta cadeia experimental.

### Run de verificação da receita `enunciado` — auditoria de 2026-11-09 (kernel v7, GPU Tesla T4)

- **Contexto**: a alegação derivada do ciclo anterior (loss 0,34; 97,2% de treino; recall 100% de `clarificar` e `fora_escopo` no dev na época 10) não possuía artefato verificável — nem local, nem no output do kernel. Auditoria determinou reexecução controlada.
- **Procedimento**: dataset `epidemai-nlu-dados-expandidos-v1` resincronizado com o código do repositório (com `modo`/`acumulacao`/lrs discriminativos); kernel `epidemai-nlu-treino-expandido-v1` versão 7, com assert de SHA-256 do módulo importado (`c5fa7d5b0b7aacf4fb64606203b031a1878d70586f9dcbd93c4ee5aec90e41f1`) garantindo que a receita executada é a do repositório. Receita: entrada `enunciado` (pergunta + histórico, sem política), acumulação de gradiente 8, `lr_encoder=2e-5`, `lr_cabeca=5e-4`, 10 épocas, pesos de classe `107/(4·n_classe)` = [0,608, 0,892, 2,058, 1,3375] na ordem executar/clarificar/fora_escopo/nao_respondível (contagens 44/30/13/20), semente 42, limite 512.
- **Resultado medido (epoca 10, melhor por loss de dev)**: loss_treino 0,2489; acurácia de treino 98/107 (91,6%); dev_loss 0,3874; dev 12/13 (92,3%); matriz de dev `[[11,0,0,0],[0,1,0,0],[1,0,0,0],[0,0,0,0]]`; recall por classe: `executar` 1,0; `clarificar` 1,0; `fora_escopo` 0,0 (única amostra prevista como `executar`); `nao_respondível` sem amostra em dev (recall indefinido).
- **Veredito da auditoria**: nesta repetição, os números anteriores não se reproduziram; sem o artefato e a configuração completa da execução alegada, não é possível demonstrar que ela não ocorreu. Na época 10, o recall de `fora_escopo` foi 0% (0/1), e o de `clarificar`, 100% (1/1); a acurácia de treino foi 91,6%. A execução não previu somente a classe majoritária no desenvolvimento, mas as mudanças simultâneas na receita não permitem atribuir causalidade ao modo de entrada. A loss de desenvolvimento não caiu monotonicamente: aumentou nas épocas 6 e 9. O kernel terminou em ERROR na célula de resumo, após registrar as métricas das dez épocas; isso não demonstra que o pipeline completo foi executado sem falhas.
- **Pendência identificada na revisão**: o último grupo incompleto de acumulação usa o mesmo divisor dos grupos completos; com 107 exemplos e acumulação 8, os três últimos gradientes são divididos por 8, não por 3. Os resultados acima descrevem essa implementação e precisam ser interpretados com essa limitação.
- **Cautela mantida**: dev de 13 exemplos (11 `executar`) é terreno quase dizer-que-nada; `nao_respondível` nunca foi avaliada; e a métrica de treino de 91,6% com loss 0,2489 indica progresso de memorização, não generalização. A abertura do teste (12 exemplos) continua bloqueada até a arquitetura de decodificação completa.
