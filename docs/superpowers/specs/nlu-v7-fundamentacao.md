# NLU v7 — base factual e fundamentação experimental

Este documento sustenta o [plano ativo](../plans/nlu-v7-norberto-hibrido.md).
É uma síntese de evidência existente e pesquisa, não um segundo plano.
Nenhum resultado da literatura é apresentado como desempenho já obtido no v7.

## 1. Metodologia v6 reconstruída

Fontes executáveis:

- [`saneamento_nlu.py`](../../../experiments/dataset_analitico/saneamento_nlu.py).
- [`config_treino.json`](../../../data/dataset_analitico/nlu_unificado/v6/config_treino.json).
- [`protocolo confirmatório`](../../../data/dataset_analitico/nlu_unificado/v6/protocolo_avaliacao_confirmatoria.json).
- [`resultado confirmatório`](../../../data/dataset_analitico/nlu_unificado/v6/resultado_avaliacao_confirmatoria.json).
- Artefatos locais de treinamento:
  `/home/alerrandro/opencode-auditoria-nlu/colab_v6_f3/`, especialmente
  `run_v6.py` e `resultados/v6_s42/resumo_run.json`.

### Corpus e revisão

O corpus é sintético, produzido por agentes e submetido a revisão cega por IA,
com terceiro contexto para adjudicação. Validação humana foi dispensada para
o experimento exploratório; isso não equivale a validação clínica.

V6 preserva os 2.800 IDs de treino v5 e acrescenta 640, totalizando **3.440
perguntas**, **9.517 componentes** e **700 perguntas com histórico**.
O saneamento determinístico ajusta convenções de bordas de spans, atualiza
digests/revisões e manifestos, sem recriar o corpus raiz ou sobrescrever v5.
Não foi localizado gerador versionado que reproduza sozinho os 640 acréscimos.

| Partição v6 | Perguntas | Observação |
|---|---:|---|
| treino | 3.440 | 3.160 IDs de família |
| desenvolvimento | 200 | Interno |
| dev_extra | 300 | União das duas partições seguintes |
| dev_selecao | 150 | Calibração seletiva |
| dev_extra_holdout | 150 | Verificação externa |
| reserva confirmatória | 800 | 200 famílias por decisão do índice |

Treino, desenvolvimento e dev_extra não compartilham IDs/famílias nas verificações
feitas; as duas metades externas também são disjuntas. Isso não prova ausência
de templates semanticamente próximos. O gerador IID futuro de 6.000 famílias
descrito nas specs históricas não foi implementado como tal.

`revisoes.json` contém 3.640 registros, todos declarados IA e leitura cega;
561 registram desacordo. `revisoes_dev_extra.json` cobre 180 dos 300 casos:
não alegar revisão integral dos 300 com base nesse arquivo.
E0 confirmou 90 registros em cada metade de 150; faltam 60+60 registros.
O arquivo externo não declara tipo de revisor ou leitura cega, diferentemente
do arquivo de treino/dev. Não preencher essas declarações pelo nome do revisor.

### Treinamento

Fine-tuning conjunto de BIO/CRF, decisões e dependências com NorBERTo-base,
revisão `db73446f89c96044863ea05a39f680524b84bccb`.
Referência: 15 épocas, batch 16, AdamW, LR encoder `3e-5`, cabeças `1,5e-4`,
weight decay `0,01`, warmup 10%, decaimento cosseno, clipping `1,0`,
bloco 384 tokens e orçamento 4.096. Inclui regularização, ponderação de perdas,
spans previstos durante parte do treino e perturbação de bordas.

Run local comprovada: `v6_s42`, 15 épocas, melhor época 13, cerca de 75 minutos.
Três sementes estavam planejadas, mas o resumo disponível é parcial; não declarar
três execuções concluídas. Checkpoint avaliado:
`c39f093c528a5d6090a9d68c87aba98fd84a1e0d9828d673b5675da15c5f8a98`.

Há uma divergência a reconciliar: pacote Colab preservado com 54 candidatos de
limiar, configuração atual/protocolo com 56. Não confundir hash congelado atual
com prova de que toda a seleção ocorreu sob aqueles mesmos bytes.
**Reconciliação E0:** os 54 candidatos estão no checkpoint e no log; a configuração
atual acrescenta dois. Checkpoint registra `(0.45,0.6,0.45,0.1)`, mas
resumo/protocolo usam `(0.5,0.5,0.5,0.05)`, ausente da grade original.
O avaliador permite limiares externos, portanto isso não prova avaliação
incorreta; origem e momento da seleção posterior continuam não demonstrados.
[Evidências, hashes e limites](../reports/nlu-v7-e0-congelamento.md).

### Limites da avaliação

Protocolo `1.3.0`: censo integral da reserva saneada de v5, 800 famílias.
Primeiro componente em ordem textual é índice primário; demais componentes
e cadeia completa têm análises próprias. Censo é conclusão sobre esse catálogo,
não sobre prevalência ou risco futuro em produção.

O resultado registra `confirmatorio_humano=false`, `rotulacao=nao_declarada`.
Metadados de revisão IA não devem ser omitidos nem promovidos a ouro humano.

## 2. Déficits medidos que o v7 deve enfrentar

Valores canônicos da avaliação:

| Indicador v6 | Resultado |
|---|---:|
| Spans F1 | 0,868066 |
| Arestas F1 | 0,592734 |
| Cadeia exata geral | 469/800 = 58,625% |
| Cadeia exata convergente | 23/82 = 28,05% |
| Cadeia exata divergente | 24/72 = 33,33% |
| Cadeia exata com quatro componentes | 73/200 = 36,5% |
| Cobertura seletiva | 452/800 = 56,5% |
| Erro indevido operacional entre aceitos | 16/452 = 3,54% |
| Erro indevido estrito entre aceitos | 35/452 = 7,74% |

São previsões avaliadas, não 452 consultas SQL executadas. Erro operacional
inferior a 5% não implica critério estrito inferior a 5%, nem garantia estatística
futura. A baixa cadeia exata não foi causalmente atribuída à capacidade do encoder.
O checkpoint usa ModernBERT, 22 camadas; seu estado tem aproximadamente 149 milhões
de valores no encoder e 158 milhões no total, não o BERT convencional de 110M.

A avaliação exploratória adicional em 16 perguntas mediu média de 35,99 ms
com modelo carregado, mas o contrato K4 não tem `documental`.
[`Relatório`](../reports/roteamento-documental-primeira-fatia.md).
Não mapear `fora_escopo` para documental ou `executar` para autorização.

## 3. Acervo documental disponível

Originais em `docs/` e conversões em `data/cache/md/`:

- GVS, volumes 1–3: 6ª edição revisada, 2024.
- Guia de Vigilância Integrada da Covid-19, Influenza e outros Vírus
  Respiratórios de Importância em Saúde Pública: 1ª edição, 2024.
- Dicionário de dados em PDF no diretório `docs/`.

Os anos/edições dos guias foram conferidos na ficha editorial dos Markdown.
Isso não comprova alinhamento integral PDF↔Markdown: páginas, tabelas e trechos
sensíveis precisam de verificação. Não substituir esse acervo por downloads
desnecessários ou por títulos genéricos de edições não inventariadas.

## 4. Pesquisa recente selecionada, 2022–2025

Fontes primárias consultadas online. Ano refere-se ao trabalho/publicação, não
à data de indexação. Onde a evidência consultada é abstract, o alcance é indicado:
não pressupor reprodução independente dos experimentos do artigo.

### R1 — Relações de ordem superior

Li et al., **A Higher-Order Semantic Dependency Parser** (2022, preprint).
<https://arxiv.org/abs/2201.11312>

O abstract descreve GNNs empilhadas agregando informação de ordem superior e
ganhos em semantic dependency parsing. Fundamenta testar aprendizado entre
relações; não comprova ganhos em quatro componentes portugueses.

### R2 — Representações explícitas das arestas

Floquet et al., **Scaling Graph-Based Dependency Parsing with Arc Vectorization
and Attention-Based Refinement** (2025).
<https://arxiv.org/abs/2501.09451>

O abstract descreve vetores de arco, pontuação/rotulagem compartilhada e
refinamento por atenção. Atenção entre componentes, já existente no v6, não é
a mesma coisa que atenção entre relações candidatas.
Limite: benchmark sintático PTB/UD; não importar exigência de árvore para DAG.
Com quatro componentes existem somente 12 candidatos: poda para grafos enormes
não é uma necessidade demonstrada.

### R3 — Dependências entre grupos

Ma et al., **A Semi-Autoregressive Graph Generative Model for Dependency Graph
Parsing**, Findings ACL 2023.
<https://aclanthology.org/2023.findings-acl.259/>

O abstract explora mistura de componentes independentes e interdependentes,
gerando grupos sequencialmente e elementos de cada grupo em paralelo.
É evidência contra pressupor independência de todas as relações, não motivo
para adotar um novo gerador sequencial no primeiro treino.

### R4 — Generalização estrutural, além de personas

Li et al., **SLOG: A Structural Generalization Benchmark for Semantic Parsing**,
EMNLP 2023.
<https://aclanthology.org/2023.emnlp-main.194/>

O benchmark acrescenta 17 desafios estruturais a COGS e evidencia a diferença
entre recombinação lexical e estruturas novas. Consequência: partições por
personas não bastam; testar topologias, referências e combinações inéditas.
Seus percentuais não são metas ou previsões para NorBERTo/v7.

### R5 — Geração controlada e verificação distintas

Huang et al., **DataGen: Unified Synthetic Dataset Generation via Large Language
Models**, ICLR 2025.
<https://proceedings.iclr.cc/paper_files/paper/2025/hash/a01e69aa9c3c61fcb40ea378e71fc780-Abstract-Conference.html>

O abstract combina atributos de geração, verificação por código e lastro
recuperado. A adaptação proposta é cenário/grafo → pergunta → reconstrução
independente. Essa sequência específica é nossa hipótese de desenho, não
resultado do artigo no EpidemAI. Verificação por código não prova semântica.

**Data Generation Using Large Language Models for Text Classification:
An Empirical Case Study** (2024, preprint).
<https://arxiv.org/abs/2407.12813>
<https://arxiv.org/html/2407.12813v1>

A análise de diversidade/complexidade consultada não encontra relação universal
entre diversidade semântica por embeddings e melhor resultado. Justifica medir
cobertura estrutural, não apenas quantidade, distância vetorial ou vocabulário.

### R6 — Detectar erro não é só medir confiança do parser

Chen et al., **Error Detection for Text-to-SQL Semantic Parsing**,
Findings EMNLP 2023.
<https://arxiv.org/abs/2305.13683>

O abstract descreve detector independente, treinado com erros realistas, que
supera métricas dependentes do parser nos experimentos. Não significa que
devemos importar SQL/GNN de código ou que um verificador leve já funcionará.
É uma ablação posterior; seus exemplos devem vir de treino/dev fora da amostra.

### R7 — Calibração, segurança e usabilidade

Stengel-Eskin e Van Durme, **Calibrated Interpretation: Confidence Estimation
in Semantic Parsing** (2022, versão arXiv consultada).
<https://arxiv.org/abs/2211.07443>

**Did You Mean...? Confidence-based Trade-offs in Semantic Parsing** (2023).
<https://arxiv.org/abs/2303.16857>

Os abstracts mostram variação de calibração e trade-off entre redução de programas
errados e usabilidade. Sustentam avaliar clarificação útil separadamente de
abstenção por incerteza do modelo. Não justificam confirmar toda consulta nem
retirar controles existentes sem avaliar preservação semântica.

## 5. Interpretações adotadas e rejeitadas

**Adotadas no desenho (E0.2):** treino conjunto, supervisão por componente, desafios
estruturais (incluindo aridades/topologias em todas as partições e preâmbulos `1c`
saneados em `canon_trecho_nlu`), preservação de controles negativos sintéticos e
do estoque saneado v6 via `v6_treino_migrado_k5`, revisão cega rastreável para
novos lotes/documentais, eliminação de rótulo `componentes=[]` em entradas de 5+
pedidos e calibração separada. Ablações isolam qualidade dos escores, seleção do
grafo e detecção de erro.

**Hipóteses experimentais:** decoder global, refinamento entre vetores de
arestas e verificador independente. Não são condições para iniciar o baseline.

**Rejeitadas como invariantes:**

- Documental sempre independente de analítico.
- Aridade autoriza escolher os dois nós mais próximos e inserir arestas.
- Dependência só pode apontar para componente anterior no texto.
- Alcançabilidade transitiva permite apagar qualquer binding direto.
- Kahn/JSON Schema/ausência de ciclos garantem significado correto.
- Gemma resolve todos os casos difíceis em 1–2 s ou custa somente 10% das consultas.
- Mais exemplos, 40 eixos ou 1.000 casos selados eliminam viés/memorização.
- F1 de arestas ≥0,75 autoriza automaticamente execução de planos.

Para quatro nós: 12 relações sem autodependência, 4.096 combinações binárias,
543 DAGs rotulados (contagem conferida por enumeração). Isso viabiliza avaliar
seleção global pequena; não resolve spans omitidos, decisões erradas ou referências
ambíguas. Não é justificativa para adicionar solver externo antes de medir.

O próximo passo operacional está exclusivamente no plano, não nesta bibliografia.
