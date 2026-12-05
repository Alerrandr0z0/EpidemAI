# Etapa 5 — triagem de sobreposição da dose v2

## Escopo e proveniência

Triagem somente-leitura do conjunto gerado com a dose v2 mista:

- treino candidato: 5.260 itens, SHA-256
  `37894766eb132fc9adf2b92ae150c1777ac265737dbe06d60dee4ad27ec645e7`;
- base de comparação: os 5.000 itens que antecedem a dose no mesmo treino;
- dev de transferência: SHA-256
  `edd1e42afed367fc87cf95b1fea66922c5aaac134316da5459f8640f3b6226fa`,
  não alterado nesta triagem.

O script temporário calculou, para cada uma das 260 perguntas da dose, os três
maiores Jaccard de conjuntos de palavras após normalização ASCII e remoção de
termos funcionais. Saída integral e reproduzível desta execução:
`/tmp/opencode/etapa5-dose-mista-s7hrqjv_/triagem_lexical_todos_260.json`.
Esse escore é apenas um filtro lexical: não estima equivalência semântica e
nenhum limiar foi tratado como gate de aprovação.

## Achado confirmado: dez composições praticamente repetidas

Os dez itens `cb_trn2_0040`–`cb_trn2_0049`, família
`trn2_multi_exec_doc`, têm correspondentes diretos no treino-base:

| Dose | Treino-base | Similaridade lexical | Sobreposição de conteúdo |
|---|---|---:|---|
| `cb_trn2_0040` | `cb_trn_0921` | 0,750 | casos de dengue em SP, 2019 + protocolo |
| `cb_trn2_0041` | `cb_trn_0925` | 0,667 | casos de chikungunya em RJ, 2020 + protocolo |
| `cb_trn2_0042` | `cb_trn_0929` | 0,750 | casos de zika em MG, 2021 + protocolo |
| `cb_trn2_0043` | `cb_trn_0933` | 0,667 | casos de influenza em BA, 2022 + protocolo |
| `cb_trn2_0044` | `cb_trn_0937` | 0,750 | casos de SRAG em PR, 2023 + protocolo |
| `cb_trn2_0045` | `cb_trn_0941` | 0,667 | casos de sarampo em RS, 2024 + protocolo |
| `cb_trn2_0046` | `cb_trn_0945` | 0,750 | casos de meningite em PE, 2025 + protocolo |
| `cb_trn2_0047` | `cb_trn_0949` | 0,700 | casos de hepatite A em CE, 2019 + protocolo |
| `cb_trn2_0048` | `cb_trn_0953` | 0,750 | casos de coqueluche em PA, 2020 + protocolo |
| `cb_trn2_0049` | `cb_trn_0957` | 0,667 | casos de leptospirose em GO, 2021 + protocolo |

As perguntas da dose repetem a mesma variável, doença, local, ano e segunda
intenção das perguntas-base, com alterações superficiais como “protocolo de
atendimento” versus “protocolo de manejo”. São dez duplicações semânticas
confirmadas para fins de novidade da composição, embora continuem exemplos
válidos para treino repetido. Elas não podem ser apresentadas como sinal novo.

## Triagem restante e decisão

Dos 260 itens, 108 têm Jaccard máximo >= 0,35; 77 >= 0,40; 34 >= 0,45 e 27
>= 0,50. A maior parte dos candidatos adicionais concentra-se em composições
`clarificar + não respondível`, `documental dependente`, `executar + executar`
e nas solicitações quantitativas sem agravo. Esses números delimitam uma fila
de revisão; não são contagens de colisões semânticas.

**Resultado: dose reprovada para alegação de novidade semântica e bloqueada
para treino confirmatório nesta revisão.** A triagem já encontrou duplicação
real, e os outros 250 itens ainda não têm decisões semânticas documentadas
contra os 5.000 exemplos. Não substituir os dez itens seletivamente e depois
usar os mesmos painéis observados como confirmação: isso seria seleção
adaptativa. Qualquer dose reparada exige congelar a versão/hash e avaliar
generalização em painel de transferência que não tenha guiado essas
substituições.

Nenhum arquivo de treino/dev foi alterado, nenhuma inferência foi executada e
nenhum treinamento foi iniciado. Esta triagem não demonstra ganho de
generalização. O treino pareado permanece bloqueado até existir uma dose
semanticamente revista, um plano congelado de avaliação e autorização
operacional para GPU.
