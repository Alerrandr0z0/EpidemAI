# NLU v7 — desenvolvimento prospectivo de contrastes

**Estado: rascunho de viabilidade; não é pré-registro executável.**
Complementa, sem alterar, `nlu-v7-norberto-hibrido.md` e a revisão
`../reports/nlu-v7-revisao-gates-transferencia.md`. A rodada com D1 e D2
encerrou-se; D1 continua reprovada integralmente e D2 não foi promovida.
Não reutilizar seus 33 pares aprovados como lote reduzido.

## Pergunta e intervenção candidata

Testar se supervisão contrastiva melhora decisões quando uma fonte e sua
projeção são mantidas: uma solicitação pede uma grandeza identificável e a
outra exige informação que não pode ser recuperada da projeção. Cada mecanismo
precisa de dois mundos possíveis com mesma projeção e respostas distintas,
além de controle cuja resposta seja determinada. O contraste não pode supor
que outros campos ou sistemas não existam. Se o controle for uma tarefa
sintética sob projeção explícita, não chamá-lo de consulta operacional.

**Candidata de aprendizagem:** mecanismos de duplicidade Sinan e histórico
anterior à última dose foram estudados em D1; são apenas candidatos de
mecanismo, não registros autorizados. A fonte suplementar Sinan foi admitida
somente para D1: sua utilização em nova rodada requer decisão explícita de
admissão e custódia. SIVEP foi documentado, mas isso não prova acesso de API
nem que qualquer par novo satisfaça o verificador documental.

**Reserva de transferência:** a triagem existente inclui surto conhecido,
razão de inconclusivo e motivo no GAL. Não há família completa aprovada: a
matriz com controles bloqueou 3/3 grupos. SIM causa básica × contribuinte tem
apenas testemunha abstrata e categoria não admitida. Não afirmar novidade ou
independência apenas porque seus nomes diferem; avaliar projeções, evidências,
estrutura causal e todas as linhagens. Fontes utilizadas em diagnóstico
existente também não são automaticamente elegíveis para confirmação limpa.

## Partições e alocação prospectiva

| Papel | Material permitido | Exposição e proteção |
|---|---|---|
| Treino candidato | Pares novos e validados dos mecanismos de aprendizagem; substituição em cópia, nunca nos 4.000 originais | Congelar mecanismos reservados, inventários e plano de substituição antes de autoria; preservar famílias e pares existentes. |
| Dev de aprendizagem | Pares de famílias e realizações diferentes dos usados no treino; mesmo mecanismo é permitido e declarado | Não usar D1 nem painéis históricos como fonte de itens; checar chaves, disjunção literal e por componente. |
| Dev de transferência | Famílias e mecanismos reservados fora da autoria/treino, com controles equivalentes | Não chamar exemplos estruturalmente livres ou negativos isolados de pares aprovados. |
| Confirmação | Painel independente de todas as etapas de escolha, com custódia separada | Congelar checkpoint, limiares, amostragem, métricas e roteiro antes da inferência; não selecionar ou retunar após observar. |

As oito chaves existentes aplicam-se onde cabíveis, inclusive âncora de
documental; também checar os componentes isoladamente e a linhagem dos
protótipos, não só a combinação. A distinção entre famílias dentro de um
mesmo mecanismo é adicional, **não revoga os gates canônicos**. Se as
regras atuais não comportarem a hipótese, registrar bloqueio e decidir uma
extensão prospectiva isolada antes de implementá-la; não renomear cenários.

## Pré-registro antes de qualquer geração

O documento executável a selar deverá especificar:

1. Fontes, hashes, versões e páginas; autorização aplicável; duas realizações
   do mundo por mecanismo, controle e rótulo justificados independentemente.
2. IDs e unidades de família/raiz/mecanismo dos três papéis; inventários
   completos e hashados, inclusive D1, protótipos e resultados parciais; teste
   de disjunção de componentes e grupos e controle negativo de colisão.
3. Tamanho por família, classe e estilo e regra de seleção fixados **depois**
   de comprovar capacidade e **antes** de gerar; efeitos nos marginais e no
   número de atualizações. Ausência de capacidade suspende o desenho, não
   autoriza reduzir cota ou descartar par após notar o resultado.
4. Autor, juiz cego, validador e custódia; condições para falha e tratamento
   atômico pré-definidos. O gate documental deve ser apropriado ao tipo de
   fonte sem reduzir limiares para uma candidata.
5. Comparação contra D2, controlando dados não substituídos, inicialização,
   seed, orçamento, configuração e avaliação. Selecionar época exclusivamente
   no dev interno designado; declarar qualquer alteração e seu efeito causal.
   Política seletiva e limiares devem ser fixados ou calibrados em partição
   pré-designada, sem retune nos painéis de comparação.
6. Métricas e denominadores primários, margens de regressão e decisão antes
   do treino; acertos pareados por família, recalls por classe, cadeia,
   estrutura e cobertura sob erro estrito ≤5%. Não usar painel já observado
   como confirmação. A meta ≥90% aplica-se às métricas acordadas, não só à média.
7. Plano estatístico da confirmação: unidade, dependência entre membros de
   pares, amostragem, multiplicidade e interpretação dos intervalos; não
   converter 35 observações correlacionadas em 35 amostras independentes.

## Gate de início e evidência atual

| Gate de viabilidade | Evidência atual | Decisão |
|---|---|---|
| Pares novos para treino e dev de aprendizagem com mesma semântica e famílias disjuntas | Nenhum par novo completo selado para os dois papéis | **Pendente** |
| Pares de transferência com fonte, controle e separação de mecanismos | 3/3 grupos testados bloqueados; SIM apenas testemunha abstrata | **Pendente** |
| Capacidade de inserção e doadores sem degradar distribuição | 393 candidatos estruturais; não há mapa conjunto aprovado para esta intervenção | **Pendente** |
| Custódia e operacionalidade | Fontes específicas ainda não admitidas para nova rodada; catálogo operacional não confirmado | **Pendente** |
| Orçamento e avaliação independente | Não dimensionados nem selados | **Pendente** |

Até que esses gates e o pré-registro estejam fechados: **não gerar em escala,
não treinar e não chamar o desenho de avaliação confirmatória**. A continuidade
é demonstrar capacidade de pares com fontes e disjunção, não criar novas
tentativas sobre os painéis observados.

## Triagem de âncoras para aprendizagem — não é capacidade de pares

Uma triagem literal dos blocos dos manuais destinados a `dev_cal_limiares`
comparou a chave de família documental com os **40 inventários** já carregados
pelo auditor anterior, sem pontuação de modelo. Encontrou:

| Termo literal | Blocos encontrados | Famílias livres |
|---|---:|---:|
| vacinação | 13 | 2 |
| vacina | 19 | 3 |
| dose | 14 | 7 |
| influenza | 21 | 2 |
| última dose / ultima dose | 0 | 0 |
| doses anteriores | 1 | 0 |
| DT_UT_DOSE | 0 | 0 |

O bloco ocupado com `doses anteriores` descreve eventos adversos e não
estabelece, por si só, o significado de `DT_UT_DOSE`. Âncoras gerais sobre
vacinação ou transmissão não são controles equivalentes ao campo. A busca é
literal e incompleta: zero correspondências **não prova** que não exista uma
passagem semanticamente equivalente, e uma família livre não prova validade,
Tier 1, disjunção por componente, disponibilidade operacional ou capacidade
de pares. Os protótipos posteriores não foram explicitamente incluídos nessa
triagem; deverão ser incluídos no gate de qualquer proposta concreta.

Script e resultado preservados em
`~/.local/state/epidemai/e41-aprendizagem-ancoras-v1/`; ambos passaram em
`sha256sum -c SHA256SUMS`. O aviso de conteúdo opcional na extração de PDF
não impediu a execução de concluir com código 0. Nenhum par foi selecionado
nem texto ou inferência executados. Os gates da tabela anterior permanecem
pendentes.
