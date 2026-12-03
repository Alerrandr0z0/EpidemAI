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

## Triagem complementar dos candidatos Terra

No treino candidato de 5.000 registros, foram examinados separadamente os
componentes e incluídos sinônimos adicionais para TQ05–TQ10. Resultado é
triagem, não prova de ausência semântica:

| Candidato | Testemunhas encontradas | Interpretação limitada |
|---|---|---|
| TQ05, peso ao nascer | Seis componentes sobre prematuros, todos documentais | Não equivalem necessariamente a percentual por peso; sem aprovação de novidade |
| TQ06, óbito em gravidez/parto/puerpério | `v7_bp_treino_01169`, vacinação no puerpério | Mesmo contexto, não a medida solicitada |
| TQ07, local da violência | Nenhuma ocorrência pelas expressões usadas | Ausência lexical não exclui paráfrases |
| TQ08, incapacidade no diagnóstico | `v7_bp_treino_02750`, definição de deficiência motora | Mesmo campo semântico amplo, não a medida solicitada |
| TQ09, pré-natal materno | `v7_bp_treino_01648`, ação de vigilância e pré-natal | Mesmo tema, não a medida solicitada |
| TQ10, imóveis com formas imaturas de Aedes | Seis componentes documentais sobre criadouros ou larvas, de outros vetores | Não equivalem à proporção solicitada |

TQ02 tem testemunha direta de positividade de RT-PCR para sarampo no treino
(`v7_bp_treino_00001`); diferenças de população e teste não foram resolvidas
como uma nova variável. TQ01 tem confirmação laboratorial como filtro em
componentes quantitativos, mas o percentual desse critério como resultado
continua em análise. TQ03 tem três correspondências sobre cultura/escarro
recuperadas como componentes documentais; isso não prova ausência de outras
formulações. TQ04 compartilha o conceito de gravidade com muitos itens,
principalmente `clarificar`, e a equivalência com o percentual permanece uma
decisão de granularidade, não um resultado de busca.

Apenas como limite do **subconjunto marcado**: dos 30 itens com a família
`dev_b_exec_inedito`, seis têm exposição registrada neste relatório; mesmo
tratando os outros 24 e os dez candidatos Terra como inéditos (hipótese ainda
não validada), esse subconjunto chegaria no máximo a 34. Outros componentes
do dev podem conter variáveis elegíveis e não foram contabilizados aqui; não
se pode inferir um teto para o dev inteiro. A contagem final exige auditoria
de todos os componentes elegíveis e uma seleção rastreável.
