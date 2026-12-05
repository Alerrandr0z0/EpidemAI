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

## Fechamento da auditoria e preparação da rodada v2 (2026-12-03/04)

- **Substituições em `dev_b_exec_inedito` (`40/40` variáveis inéditas):** na varredura dos 40 itens gerados em `experiments/nlu_caminho_b/gerar_dados_etapa5.py` contra os `5.260` registros finais de `treino_caminho_b.jsonl` (incluindo os `4.000` itens de `dados_v7`), foram identificados e substituídos 3 itens com exposição/sobreposição prévia: `cb_dev_b_0026` (*renda per capita média* → *taxa de positividade em armadilhas de ovitrampas*), `cb_dev_b_0028` (*profissionais de saúde afastados* → *pacientes com dengue grave com reposição volêmica com albumina*) e `cb_dev_b_0059` (*tempo mediano sintomas coleta sangue*, 83 ocorrências em `v7` → *volume de litros de soro antiofídico distribuído*).
- **Hashes auditados (`experiments/nlu_caminho_b/dados_etapa5/`):**
  - `dev_transferencia_b.jsonl` (`n=150`): SHA-256 `edd1e42afed367fc87cf95b1fea66922c5aaac134316da5459f8640f3b6226fa`.
  - `treino_caminho_b.jsonl` (`n=5.260`, sendo `4.000` base + `1.000` adicionais + `260` dose v2): SHA-256 `bf415f60c53b6cf49c57d3c84996d297c66feadeab48aa88f53bbfa2f627fbe4`.
  - Disjunção exata (`treino`, `dev_b`, `benchmark_180`, `v7_dev`, `v7_cal`, `eval_cross`) = `0`; `dev_b_vs_benchmark_180_sim88 = 0`; `treino_dose_v2_vs_dev_b_sim85 = 0`; `dose_v2` vs `benchmark_180` (`sim >= 0.80`) = `0`; `preflight_dados.verificar_dados` = `[]`.
- **Não saturação do controle e referência `v1` no `dev_transferencia_b` auditado:**
  - `d3_controle` (CPU): `cadeia_exata = 58,67%`, `spans_f1 = 88,17%`, `arestas_f1 = 22,22%`, `executar = 55,0%`, `R1 = 22,50%` (`9/40`).
  - `v1` (`data/models/nlu-caminho-b-v1`, CPU): `cadeia_exata = 84,00%`, `spans_f1 = 90,27%`, `arestas_f1 = 66,67%`, `executar = 90,0%`, `R1 = 5,00%` (`2/40`).
- **Pacote v2 validado para GPU (`empacotar_etapa5.py`):** gerado com sucesso (SHA-256 `d4e89267e7887d00f5fb299451916b52398142201417a4860073092c20f6ec49`), mantendo o foco da rodada `v2` no avanço de multi-componentes (`Arestas F1`), contrastes implícitos (`executar` sem agravo e booleanos sem UF/ano) e PII temporal (`nao_respondível`).

## Retificação e custódia dos resultados

O pacote acima e o hash de treino referem-se à dose v2 anterior ao saneamento
posterior; não identificam os dados modificados. A existência do pacote não
constitui aprovação semântica nem autorização de promoção.

Os resultados de D3 e v1 no dev `edd1e42afed367fc87cf95b1fea66922c5aaac134316da5459f8640f3b6226fa`
foram recuperados do stdout preservado em
`~/.gemini/antigravity/brain/45857790-5911-48e2-ad7e-25de1a4a96ea/.system_generated/tasks/task-20698.log`,
linhas 1–95. Não são nova inferência. D3: checkpoint
`8704cbc29737b59cd6dff5c5d10abf6b6a4076a39dba3594a5a8f11fea46f2db`,
config `1cb70f3c8ad2297a1332af7c1c270fb85de783f46ff5fdbe512ba78411a7f5d6`;
v1: checkpoint `eb50b4e1e35eade501808ce60b6fbc835de5c5dd076b07f8afd26a04eee5e36b`,
config `dc001eb36367dd65ce59c682c56bb608acfa7a5e1372b87c520f861fe567bebe`.
O recibo `baseline_d3_dev_transferencia_b.json` existente refere-se ao split
anterior `89fe11cccbaf74bcadbd85d504d346fb1cb6457a0e368ba7a86ef696291afca8`;
preservá-lo como histórico, não como recibo do split atualizado.

No saneamento, pedidos quantitativos vagos receberam objetos explícitos,
sem determinar uma regra geral de que totais sem agravo sempre exigem
clarificação. A pressão sistólica de `cb_trn2_0194` passou a solicitar média;
os booleanos incluem linguagem natural e os pedidos de esclarecimento deixam
de depender de sufixos entre parênteses ou de menções explícitas à falta de ano.
Estas mudanças são hipóteses de supervisão: testes estruturais e ausência de
colisões literais não demonstram novidade semântica ou ganho do modelo.

Geração isolada após saneamento: 5.260 itens de treino, SHA-256
`3b7928915e5239794ab943329594f26cc02650a9c75ca539d7596ebe3a01ac7f`;
dev inalterado `edd1e42afed367fc87cf95b1fea66922c5aaac134316da5459f8640f3b6226fa`.
As verificações exatas e de similaridade implementadas pelo gerador passaram.
Pacote candidato isolado SHA-256
`ab853e1d45a34a261d438a45d9a4f4ab182317a14c67174c24801bf2877ac7bf`,
em `/tmp/opencode/etapa5-dose-saneada-zhmzk8h6/`. Este pacote é experimental;
nenhum treino ou avaliação nova foi executado.

Os recibos `etapa5-recibo-dev-edd1-d3.json` e
`etapa5-recibo-dev-edd1-v1.json` transcrevem integralmente os objetos do stdout
acima, conferidos campo a campo. A função `_gerar_dose_v2` continua duplicada
no gerador; ambas as cópias foram alteradas e a segunda prevalece em execução.

Na revisão seguinte, os dez booleanos passaram a incluir duas formas técnicas
(`apenas_ativos true` e `false`) e oito naturais; `incluindo inativos` não é
tratado como sinônimo de `somente inativos`. Geração isolada: treino com
SHA-256 `37894766eb132fc9adf2b92ae150c1777ac265737dbe06d60dee4ad27ec645e7`,
dev inalterado e verificações de colisão do gerador aprovadas. Pacote
experimental em `/tmp/opencode/etapa5-dose-mista-s7hrqjv_/pacote_candidata.zip`,
SHA-256 `f078540d4f082ddf75a5e1ee003a6d127dbc86e4d0776d656b39de50eaacbe21`.
Esse pacote substitui o anterior somente para esta avaliação; não houve treino.
