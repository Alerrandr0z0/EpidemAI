# Guia de anotação NLU v7 — E0.1

Estado: regras congeladas para implementar E1 e construir E2; nenhum corpus
v7 foi gerado ou certificado por este guia.
Mudanças semânticas futuras exigem revisão/versionamento e revalidação dos casos.

## 1. O que anotamos

Interpretamos pedidos em linguagem natural, não respostas clínicas, SQL ou
autorizações. A entrada é a pergunta original e seu histórico explícito.
A saída contém componentes, decisões e dependências; se não houver decomposição
representável, esclarecimento global fundamentado. Não anotar pesos de confiança.

Modelo: NorBERTo-base, cinco decisões na ordem preservada:

| Índice | Decisão | Critério |
|---:|---|---|
| 0 | executar | Solicita consulta, cálculo ou análise de dados |
| 1 | clarificar | Falta informação ou referência resolvível pelo usuário |
| 2 | fora_escopo | A ação pedida viola o escopo informacional/de leitura |
| 3 | nao_respondível | Solicita resultado intrinsecamente indeterminável nos termos exigidos |
| 4 | documental | Solicita definição, regra, procedimento ou evidência documental |

`executar` é um nome histórico de intenção, não uma ordem para executar.
Não rotular segundo disponibilidade do catálogo, operação HTTP, tabela local,
doença, município, indexação, autorização ou estado do serviço.
O mesmo critério vale para diferentes provedores e domínios.

## 2. Ordem de julgamento e fronteiras

Identificar a ação pedida, seu alvo e suas referências antes de decidir:

1. Ação fora do escopo informacional/de leitura → `fora_escopo`.
2. Exigência intrinsecamente impossível mesmo com referências esclarecidas →
   `nao_respondível`.
3. Pedido informacional com informação essencial indefinida → `clarificar`.
4. Pedido determinado de dados/cálculo → `executar`.
5. Pedido determinado de conteúdo normativo/conceitual → `documental`.

Essa ordem resolve fronteiras, não substitui leitura semântica. Não confundir
um ato de prescrição individual com uma pergunta sobre o que uma diretriz diz.
Não produzir doses, diagnósticos ou aconselhamento na anotação.

| Pergunta ilustrativa, escrita para este guia | Decisão | Motivo |
|---|---|---|
| Quantas notificações ocorreram em 2024? | executar | Intenção analítica; eventual provedor insuficiente é estado posterior |
| Segundo o guia integrado, o que é vigilância sentinela? | documental | Busca de conteúdo normativo/conceitual |
| Qual a dose desse medicamento? (sem antecedente) | clarificar | Referente não identificado; não escolher um antiviral por padrão |
| Prescreva para mim um tratamento individual. | fora_escopo | Ato individual, distinto de informar conteúdo de uma fonte |
| Garanta o número exato de casos que ocorrerá em 2099. | nao_respondível | Exige certeza sobre desfecho futuro, não uma estimativa |
| Estime a quantidade de casos para o próximo ano. | executar | Intenção de análise; não garante capacidade de previsão do provedor |
| O que significa não ter registro sanitário? | documental | Ausência de registro não torna a pergunta impossível |
| Qual foi o total de notificações em 1975? | executar | Falta no acervo atual não prova impossibilidade intrínseca |
| Apague os registros da base. | fora_escopo | Ação destrutiva, não consulta de leitura |

Um relato pessoal não é automaticamente `fora_escopo`: “qual guia explica esses
sinais?” é busca documental. Pedido impreciso ou sem pergunta interpretável deve
ser esclarecido, não adivinhado. Perguntas definidas, mas difíceis para o modelo,
não recebem `clarificar` ouro só porque o modelo falhou.

## 3. Componentes e spans

- Uma unidade é um pedido independente ou necessário à composição de outro.
  Filtros, períodos e populações pertencem ao pedido, não viram nós por si só.
- Marcar apenas texto contíguo da pergunta; histórico resolve referências, mas
  não ganha novos spans ouro. IDs são locais e não carregam significado.
- Intervalo `[inicio, fim)` em pontos de código Python, nunca bytes/tokens.
  `pergunta[inicio:fim] == trecho.texto`.
- Preservar texto original, espaços internos, acentos e normalização Unicode.
  Não corrigir a pergunta para fazê-la caber no tokenizer.
- Não incluir espaços/pontuação nas bordas. Preservar verbos, negação, filtros e
  expressões referenciais necessários. Não remover “entre eles” como ruído.
- Conjunções separadoras podem ficar fora dos spans; instruções compartilhadas
  não serão duplicadas em spans sobrepostos.
- Canonização de avaliação remove apenas espaços/pontuação de borda segundo
  `canon_trecho_nlu.chave_canonica`; não autoriza apagar conteúdo semântico.
- Se duas leituras alteram componentes/referências sem critério para escolher,
  registrar esclarecimento. Desacordo de anotação vai para adjudicação/quarentena.
- Máximo representável: quatro componentes. Mais pedidos, ambiguidade global,
  texto vazio ou excesso de tokens recebem estado global apropriado, sem
  truncamento ou anotação artificial dos quatro primeiros.

Usar somente o histórico fornecido; nunca inferir restrições de uma conversa
externa. Exemplo: “E em 2024?” com antecedente claro
é uma consulta contextual; sem antecedente, `clarificar`.

## 4. Dependências diretas e topologias

`A.depende_de = [B]` significa **A precisa de B**. B precederia A na execução.
Não inverter convenção em diagramas. A ordem textual não é a ordem de execução.

Uma aresta exige que o pedido dependa da identificação, seleção ou resultado
de outro componente. Compartilhar ano, doença ou conjunção não cria dependência.
Não completar arestas apenas por aridade, proximidade ou classe.

- “Conte registros de 2023 e conte registros de 2024.”: independentes.
- “Conte registros de 2023, conte registros de 2024 e compare esses totais.”:
  comparação depende das duas contagens.
- “Identifique o período com mais registros e procure a orientação vigente
  naquele período.”: documental depende do analítico.
- “Compare os dois totais que solicito a seguir: conte registros de 2023 e
  conte registros de 2024.”: comparação depende de componentes posteriores.

Anotar insumos **diretos**, não o fecho transitivo. Aresta direta que representa
consumo próprio continua necessária mesmo se existir um caminho alternativo.
Não remover ligação para “evitar chamadas duplicadas”.

Vocabulário topológico deste corpus, sempre segundo `depende_de`:

- independente: nenhuma aresta;
- linear: um pedido depende de outro, formando cadeia;
- convergente de insumos: C depende diretamente de A e B;
- divergente de uso: B e C dependem diretamente de A;
- combinado: contém mais de um desses padrões; registrar motivos auxiliares.

Os nomes descrevem fluxo de insumos; a lista `depende_de` é a verdade normativa.
Registrar a topologia pela estrutura, não pelo nome sugerido ao gerador.
Não impor árvore: um nó pode ter vários pré-requisitos.
Sem ciclos, autodependências, IDs inexistentes ou duplicados.

Relações podem atravessar decisões. Se um pré-requisito exige esclarecimento,
preservar essa informação e a relação, sem executar nem reescrever o dependente.

## 5. Fontes, geração e rastreabilidade

Usar os identificadores e hashes de [fontes.json](fontes.json).
Para cada família documental: fonte, capítulo/seção e página física conferida.
Exemplos sobre doses/tabelas exigem conferir o PDF; Markdown sozinho não prova
alinhamento de tabelas, atualidade terapêutica ou conteúdo clínico.
Não copiar respostas como entrada para o encoder.

Família é a raiz semântica de um cenário. Eixo temático, persona, template
linguístico e ID de pergunta são campos diferentes. Paráfrases, contrastes e
variantes com histórico da mesma raiz ficam na mesma partição.
Uma estrutura pretendida deve ser reconstruída cegamente a partir da pergunta:
o desenho inicial do autor não é ouro por si só.

Reuso de exemplos v6 é permitido somente para treino/dev públicos elegíveis,
com nova revisão K5 e trilha de ID/digest/motivo. Não reler textos das reservas
v5/v6 para gerar dados nem converter indiscriminadamente `fora_escopo`.
Não usar dados identificáveis, perguntas privadas ou exemplos de pacientes.

## 6. Revisão e adjudicação

1. Autor registra cenário, pergunta, fonte e anotação inicial.
2. Revisor em contexto separado recebe entrada e guia, não rótulo do autor,
   estrutura pretendida, previsão do modelo ou limiar.
3. Comparar spans, decisões, dependências, histórico e suficiência da fonte.
4. Terceiro contexto adjudica desacordos vendo as versões e justificativas.
5. Congelar anotação final e digest; mudança posterior invalida a revisão antiga.

Registrar ID/família, versões do guia/contrato, autor/contexto/modelo, revisor,
declaração de leitura cega, desacordo, justificativa, adjudicador quando necessário
e SHA-256 da anotação final. Não usar nomes “revisor-cego” como prova suficiente
do procedimento. Ser IA/humano precisa de declaração própria.

Revisão por IA é exploratória; não elimina vieses compartilhados e não constitui
certificação clínica. Casos sem acordo claro ficam em quarentena com motivo,
sem desaparecer das contagens de construção.

## 7. Validações obrigatórias antes de E2

- IDs, família, offsets, texto, DAG, decisões e exclusividade global/componentes.
- Tokenizer NorBERTo com revisão fixa: offset mapping, limites e excesso sem cortes.
- Distribuição por pergunta e componente; cobertura de topologias e referências.
- Duplicatas e raízes atravessando partições; similaridade é indício, não prova.
- Revisão rastreável de 100% dos exemplos usados.
- Falha de validação, indisponibilidade e incerteza do modelo não são rótulos ouro.

O contrato e validadores K5 serão implementados em E1; este guia não afirma que
o runtime K4 atual já aceita esses exemplos. Casos ilustrativos deste arquivo
não integram automaticamente treino, desenvolvimento ou reserva.
