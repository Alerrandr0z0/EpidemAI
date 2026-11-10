# PoC privada DeBERTinha com acumulação corrigida — plano de execução

> **Para execução:** usar `executing-plans` em modo Native, salvo escolha diferente do usuário. Cada caixa representa uma verificação; não pressupor sucesso de execuções anteriores.

**Objetivo:** executar e avaliar uma rodada exploratória do classificador de quatro decisões com os 107 exemplos de treino v1 e o código corrigido, preservando o teste.

**Arquitetura:** notebook privado e fino chama a CLI local empacotada; modelo e tokenizer locais são fornecidos à mesma execução. A seleção do checkpoint usa apenas loss de desenvolvimento; métricas e artefatos são examinados após o treino. Não há avaliação nem treinamento de spans ou estrutura completa nesta rodada.

**Tecnologia:** Python, PyTorch, Transformers, Kaggle privado com GPU, pytest e Ruff.

**Referências:** `docs/superpowers/plans/2026-11-09-achados-revisao-nlu.md` e `docs/superpowers/plans/2026-11-09-kaggle-nlu.md`. A spec `docs/superpowers/specs/2026-11-09-primeiro-treinamento-nlu.md` descreve outro experimento generativo com FLAN-T5 e política integral; **não** é a especificação desta rodada discriminativa. Mantêm-se seus princípios de isolamento e não truncamento, sem afirmar que esta PoC cumpre sua receita.

## Restrições globais

- Preservar os registros originais de desenvolvimento e teste; não incluir teste nem quarentena no pacote de treino ou no processo de seleção.
- Dados documentais/sintéticos, sem dados individuais de pacientes. Kaggle e dataset privados; não publicar nem enviar credenciais.
- Somente decisões `executar`, `clarificar`, `fora_escopo`, `nao_respondível`. Não alegar parser completo nem validação clínica.
- Receita inicial: modo `enunciado`, semente 42, 10 épocas, batch por exemplo, acumulação 8, AdamW, `lr_encoder=2e-5`, `lr_cabeca=5e-4`, pesos de classe calculados no treino, limite 512, dropout 0,1. Não alterar a receita com base no teste.
- Dev tem suporte 11/1/1/0 na ordem de classes acima; recall sem suporte é indefinido. Uma só semente e 13 exemplos não demonstram generalização.
- Envio de dataset/kernel, consumo de GPU e qualquer publicação são efeitos externos: confirmar autorização para **esta execução** antes de enviá-los. Não modificar automaticamente recursos anteriores; usar nomes novos para preservar histórico.
- O `xfail` de resolução de pacote-pai permanece documentado; para este experimento privado em ambiente controlado, registrar e conferir o caminho dos módulos realmente importados, sem ampliar a auditoria de segurança.

## Pontos de atenção e evidências

1. Pacote contém somente dados de treino/dev: inspecionar listagem e comparar hashes, inclusive código.
2. Último grupo de 3 exemplos: rodar testes de acumulação e registrar versão exata do código; não atribuir métricas v7 ao código corrigido.
3. Hash/configuração divergentes ou módulos errados: preflight falha antes de treino; ensaiar em CPU sem rede.
4. Suporte zero em dev: calcular recall por linha da matriz e emitir `null` para denominador zero.
5. Notebook pode falhar depois do treino: exigir status final e preservar logs/métricas/checkpoints, sem apagar artefatos.

## Arquivos e responsabilidades

- `experiments/dataset_analitico/kaggle_auditoria.ipynb`: notebook de execução e registro de caminhos/versões.
- `experiments/dataset_analitico/treinar_cli.py` e `treino_debertinha.py`: leitura, ajuste e relatório; não alterar partições.
- `tests/test_kaggle_notebook_auditoria.py`, `tests/test_treinar_cli.py`, `tests/test_treino_debertinha.py`: regressões sem rede ou GPU.
- `data/dataset_analitico/v1/exports/generativo/{treino,desenvolvimento}.jsonl`: entradas aprovadas localmente; somente leitura.
- `docs/superpowers/plans/2026-11-09-achados-revisao-nlu.md`: fonte das limitações; não substituir resultados históricos.
- `docs/superpowers/plans/2026-11-09-poc-debertinha-resultados.md`: relatório novo, somente após obter evidências.

### Task 1: Fixar a entrada e verificar o fluxo local

**Interfaces:** `carregar_particao(base, parte, *, sha256_esperado)`; `executar_treinamento(..., sha256_treino=..., sha256_desenvolvimento=...)`.

- [ ] Calcular SHA-256 e contagens somente dos arquivos generativos `treino.jsonl` e `desenvolvimento.jsonl`; conferir 107 e 13 linhas. Registrar os valores reais e o estado Git, incluindo arquivos não rastreados.
- [ ] Rodar `uv run pytest tests/test_treino_debertinha.py tests/test_treinar_cli.py tests/test_expansao_lote1.py tests/test_kaggle_notebook_auditoria.py -q -rx`. Esperado: testes aprovados, com o `xfail` de pacote-pai conhecido explicitamente reportado; tratar qualquer outra falha antes de seguir.
- [ ] Rodar `uv run ruff check experiments/dataset_analitico/treino_debertinha.py experiments/dataset_analitico/treinar_cli.py tests/test_treino_debertinha.py tests/test_treinar_cli.py`. Esperado: sem erros no escopo.
- [ ] Executar ensaio local sem rede e sem treinamento real: célula de preparação com modelo/tokenizer falsos, hashes da montagem de ensaio e GPU simulada; interceptar antes de backprop. Confirmar que `Namespace` fornece ambos os hashes e a receita acima, e que os caminhos importados pertencem à montagem. Se o notebook ou CLI precisar mudar, adicionar primeiro regressão reproduzindo a falha e executar RED→GREEN.

### Task 2: Preparar pacote privado reproduzível

**Interfaces:** `kaggle_auditoria.ipynb` recebe `DIR_MODELO_APROVADO`, hashes de dados, CLI, loader, `__init__.py` e dos cinco arquivos do modelo/tokenizer por variáveis de ambiente; usar valores correspondentes aos arquivos locais efetivamente escolhidos.

- [ ] Criar diretório de montagem **novo**, sem apagar diretórios anteriores, com notebook atual, módulos `__init__.py`, `treinar_cli.py`, `treino_debertinha.py`, treino e desenvolvimento. Fornecer diretório de modelo separado contendo `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`; não incluir teste, quarentena, credenciais ou caches irrelevantes.
- [ ] Comparar byte a byte ou por SHA-256 cada arquivo de dados/código da montagem com sua origem e listar todos os caminhos. Conferir identidade do modelo/tokenizer e registrar origem/revisão `sagui-nlp/debertinha-ptbr-xsmall` / `f15ef7e1998ba249d1ec5e52a70a59903f984baa` quando comprovadas; senão relatar apenas hashes observados. Igualdade de hash não é aprovação independente.
- [ ] Validar notebook em runtime local: importar código da montagem em processo novo, conferir caminhos e os hashes exigidos; simular ausência de variável, divergência de hash e dados modificados, verificando interrupção antes do treino. Não sobrescrever checkpoints.
- [ ] Pedir autorização explícita antes de criar novos recursos privados ou iniciar o kernel; sem autorização, encerrar com pacote e instruções locais, sem envio.

### Task 3: Executar em GPU e coletar evidências

**Pré-condição:** autorização da Tarefa 2; runtime Kaggle acessível. **Produz:** logs, `metricas.json`, `melhor.pt`, `ultimo.pt`, tokenizer/modelo de origem identificados e configuração registrada fora de `/tmp`.

- [ ] Criar dataset e kernel privados com nomes novos; conferir listagem remota de entrada e que não há arquivo de teste ou quarentena. O notebook deve receber todas as variáveis exigidas e importar a cópia correta.
- [ ] Executar uma única rodada com a receita global; capturar status real do kernel, GPU, versões, duração e memória. Em `ERROR`, salvar log e resultados parciais; não declarar sucesso nem reenviar em ciclo sem diagnosticar.
- [ ] Baixar métricas e checkpoints em diretório dedicado em `/home`, sem exclusões automáticas; calcular SHA-256 e conferir epoch, loss e estado dos artefatos. Se indisponíveis, registrar o bloqueio, não fabricar valores.

### Task 4: Avaliar e relatar sem abrir o teste

**Interfaces:** `metricas.json` contém `epocas`, cada época com `treino` e `desenvolvimento` (loss, matriz, acertos, total); checkpoint selecionado por menor loss de desenvolvimento.

- [ ] Verificar que a época de `melhor.pt` coincide com a menor loss de desenvolvimento; calcular suporte e recall por classe a partir da matriz, com `null` para suporte zero. Reportar loss de treino ponderada separadamente da loss de dev não ponderada.
- [ ] Comparar com v7 somente como histórico exploratório, identificando diferenças de código/configuração; não atribuir causalidade a uma mudança sem experimento controlado.
- [ ] Criar `docs/superpowers/plans/2026-11-09-poc-debertinha-resultados.md` com fonte dos artefatos, hashes, hardware, configuração, métricas por época e classe, falhas, limitações e decisão: investigar mais, ampliar dados ou prosseguir para estrutura completa. Não apresentar a rodada como desempenho clínico ou generalização demonstrada.
- [ ] Rodar `uv run pytest -q` e Ruff direcionado; registrar saída real, inclusive avisos, falhas e `xfail`. Não alterar o conjunto de teste, integrar a branch ou publicar automaticamente.
