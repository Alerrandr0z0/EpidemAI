# Etapa 5 — evidência inicial de sobreposição de variáveis

## Escopo e estado

Auditoria somente leitura dos arquivos candidatos
`experiments/nlu_caminho_b/dados_etapa5/treino_caminho_b.jsonl` e
`experiments/nlu_caminho_b/dados_etapa5/dev_transferencia_b.jsonl`.
Eles contêm, respectivamente, 5.000 e 150 registros. A família
`dev_b_exec_inedito` contém 30 itens marcados; esse rótulo não comprova
novidade e, por si só, já está abaixo dos 40 exigidos pelo plano.
Os conjuntos não foram promovidos.

O plano exige variáveis inéditas, não apenas agravos, anos, locais ou redações
diferentes. As correspondências abaixo são evidência positiva de exposição no
treino candidato completo, inclusive as suas adições. Não são uma auditoria
conclusiva de todas as variáveis nem um critério automático de equivalência.

| Dev | Variável | Exemplo de exposição no treino |
|---|---|---|
| `cb_dev_b_0031` | Tempo mediano de espera na triagem | `cb_trn_0202`, mesma medida e contexto de triagem, com outro agravo e ano |
| `cb_dev_b_0033` | Quantidade de testes RT-PCR positivos | `cb_trn_0426`, mesma medida e técnica, com outro agravo e período |
| `cb_dev_b_0039` | Letalidade hospitalar | `cb_trn_0392`, mesma medida, com outro agravo e recorte |
| `cb_dev_b_0047` | Pacientes com sequela neurológica | `cb_trn_0354`, mesma variável, com outro agravo e recorte |
| `cb_dev_b_0042` | Notificações excluindo óbitos | `cb_trn_0428`, contagem de casos exceto óbitos, com outro agravo e recorte |
| `cb_dev_b_0056` | Comparação temporal de casos/notificações | `cb_trn_0450`, comparação de notificações entre anos; o exemplo de treino contém um ano adicional contraditório |

Esses seis não devem ser contados como evidência de variável inédita apenas
por mudar o recorte. A verificação da validade da anotação é separada da
novidade; não foi concluída aqui.

## Casos próximos que não foram decididos por busca textual

- `cb_dev_b_0030`: custo por diária versus custo hospitalar médio total;
  denominadores potencialmente distintos.
- `cb_dev_b_0035`: escolaridade dos casos versus notificações sem escolaridade;
  não são necessariamente a mesma variável.
- `cb_dev_b_0052`: reinternações em menos de 30 dias versus reinternações sem
  janela especificada; exige definição prévia do nível de granularidade da
  novidade.
- `cb_dev_b_0032`: ocupação de leitos clínicos versus ocupação de UTI; partilham
  medida, mas o tipo de leito difere.
- `cb_dev_b_0037` e `cb_dev_b_0054`: contagens com exclusão, mas o predicado
  excluído difere dos óbitos presentes no treino.

Uma triagem lexical sobre os outros itens foi executada contra os 5.000
registros: os vizinhos recuperados, sozinhos, não comprovam que os itens
restantes sejam inéditos. É necessária revisão semântica abrangente, inclusive
de sinônimos, antes de fechar a auditoria ou selecionar candidatos.

Esses casos não foram aprovados nem rejeitados como inéditos nesta etapa.
Ausência de correspondência literal também não demonstra novidade.

## Limites para avançar

Faltam a análise dos demais itens e candidatos em quarentena contra o treino
final, composição multiprovedor com recibos, revisão cega conforme o plano e
manifestos de seleção de época e calibração. A contagem, portanto, não deve ser
interpretada como “faltam apenas dez itens”. O catálogo operacional de produção
não é pré-requisito para rotular a intenção NLU.

Reprodução da identificação das famílias de treino: carregar os JSONL, filtrar
por `familia_id` e conferir os exemplos por ID. Os hashes dos arquivos devem
ser calculados novamente ao congelar qualquer versão derivada, não inferidos
do nome do arquivo.
