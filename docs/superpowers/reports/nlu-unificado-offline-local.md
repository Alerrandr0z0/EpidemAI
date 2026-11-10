# Diagnóstico local — carregamento offline do DeBERTinha

**Escopo:** carregamento do encoder de base e tokenizer, sem forward de modelo, treino, GPU, Kaggle ou abertura de reservas históricas. Não é treino conjunto nem avaliação de qualidade.

O snapshot local `/home/alerrandro/opencode-auditoria-nlu/poc-debertinha-2026-11-09/modelo` foi comparado com os cinco SHA-256 registrados em `2026-11-09-poc-debertinha-resultados.md`, §2.1. Os cinco coincidiram. Para cada diagnóstico, os arquivos foram copiados a um diretório temporário privado sob `/tmp/opencode`, rechecados e tornados somente leitura antes do carregamento. O diretório temporário foi removido ao fim pelo contexto temporário; o snapshot original não foi alterado.

| Artefato | SHA-256 conferido |
|---|---|
| `model.safetensors` | `f9dfb9c0706ff56d203f7ffd40635fc72b7e572fc385144afbdb8446e7345d4f` |
| `config.json` | `42e25498ca15f56089364ed9587e4148ba2cda2df5b60020c8522d0507e9f49d` |
| `tokenizer.json` | `ed180f9ed503fd006a32e079d2bdacec92fcd4ba51899b3fdcb52f1163decf32` |
| `tokenizer_config.json` | `856c0b28c369e8aaff471148b2eae515cac73bc19d35867336088be873983b2d` |
| `special_tokens_map.json` | `311de3f4eed9d76a43bf0d71f10e62e086ca65ccce9f15d5da0d2098bf519ecc` |

Com `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1` e conexões de socket bloqueadas, duas verificações concluíram: carregamento direto com `local_files_only=True`, `trust_remote_code=False` e `use_safetensors=True`; e carregamento por `treinar_nlu_cli._carregar_modelo` com revisão `f15ef7e1998ba249d1ec5e52a70a59903f984baa`. Em ambas: `DebertaV2Model`, `DebertaV2Tokenizer` rápido, 40.795.392 parâmetros, CPU, `torch 2.15.0+cpu` e `transformers 5.22.0`. A tokenização de um enunciado sintético curto retornou 8 tokens com offsets. Foi emitido `FutureWarning` de depreciação do TorchScript, sem impedir a carga.

**Limites:** o relatório anterior informa que os bytes correspondiam à revisão remota no momento da auditoria; comparar com esse relatório local demonstra igualdade com o registro, não autenticação externa independente atual. O `config.json` registra `_name_or_path: /content/albertinha-ptbr-xsmall`, particularidade upstream já documentada. O teste não valida semanticamente o corpus, não mede gradientes nem verifica o ambiente Kaggle. A proteção por cópia temporária e hashes reduz exposição a alteração, mas não constitui prova de imutabilidade contra processos com acesso ao mesmo usuário.

## Ponte offline com modelo real e dados de fixture

A ponte local foi exercitada com o snapshot acima e **dois arquivos sintéticos de teste**, um por papel; nenhuma partição histórica ou reserva foi aberta. Os cinco hashes foram conferidos antes de empacotar, na cópia de trabalho e imediatamente antes de carregar. O inventário e os manifestos usados pertenciam apenas à montagem temporária de teste. O preflight real retornou `preflight=true`, `autorizado=false`, um arquivo de treino de fixture e um de desenvolvimento de fixture. A ponte não forneceu comando de treino.

Em subprocesso isolado, a CLI copiada no snapshot carregou `DebertaV2Model` e `DebertaV2Tokenizer` rápido, 40.795.392 parâmetros em CPU. Não houve forward, backpropagation, GPU ou treinamento. As variáveis offline estavam ativas; as chamadas de conexão de socket foram bloqueadas no processo principal e no subprocesso de carregamento. O subprocesso de preflight recebeu as variáveis offline, mas não teve bloqueio adicional de socket instrumentado. Nenhum envio ao Kaggle ocorreu.

Medição local da execução completa: 4,93 s; cópia de snapshot 166.979.993 bytes; pico RSS reportado por `resource.getrusage` de 408.592 KiB no processo principal e 480.748 KiB no agregado de filhos. Os picos são cumulativos da execução, não custo isolado de cada etapa nem medição em Kaggle. Os diretórios temporários foram removidos ao fim; os artefatos originais foram preservados.

Os hashes esperados vêm do relatório histórico local, não de uma autenticação externa independente nesta execução. Permissões somente de leitura não impedem alteração pelo próprio usuário. O teste não valida corpus novo, revisão de anotação, configuração de GPU ou mounts do Kaggle.

## Perdas e gradientes com entrada sintética, sem atualização

Foi construído `ModeloNLU` com o encoder real acima e **cabeças recém-inicializadas**, semente 42, em CPU e modo `eval`; as cabeças não são pesos multitarefa treinados. Usou-se uma entrada inteiramente sintética com dois componentes e uma dependência, sem carregar dados de piloto, desenvolvimento, teste ou quarentena. Antes de carregar o encoder, os cinco arquivos foram comparados aos hashes da tabela, copiados para diretório temporário e verificados novamente; a rede foi bloqueada por variáveis offline e interceptação de conexão de socket.

Na execução de diagnóstico, 9 tokens com especiais produziram 7 posições BIO, 2 decisões e matriz de dependências 2×2. Perdas individuais finitas: BIO `1,0965003`, decisão `1,6118226`, dependência `0,7199734`; soma `3,4282961`, igual à `perda_multitarefa` dentro de tolerância numérica. Para cada parcela, `torch.autograd.grad` verificou gradientes finitos e não nulos na camada de embeddings do encoder e no peso da respectiva cabeça. Após o backward da soma, todos os gradientes presentes também eram finitos.

Nenhum otimizador foi criado ou executado. O hash calculado sobre nomes e bytes dos tensores do `state_dict` foi idêntico antes e depois (`27b070e35c620a7a2d64629ecddd26e25badc300477d11ac60b7e3ca5b176940`); os cinco arquivos temporários mantiveram os hashes esperados. A execução levou 2,77 s neste ambiente e emitiu o mesmo `FutureWarning` de TorchScript. A cópia temporária foi descartada ao fim; nenhum checkpoint foi gravado.

Este é um diagnóstico numérico em um exemplo inventado, não valida rótulos, qualidade, generalização, estabilidade de um treino completo, GPU ou desempenho do modelo. Os hashes de origem continuam ancorados em relatório local, não autenticação externa independente.
