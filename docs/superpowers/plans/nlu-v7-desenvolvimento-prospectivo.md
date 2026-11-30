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

## Auditoria crítica de controles candidatos — sem aprovação de pares

A viabilidade SIVEP em `~/.local/state/epidemai/e41-sivep-feas.tQwtLjBh/`
foi repetida até `verificar.v5.exit=0`; as tentativas anteriores terminaram
com falhas de asserção e não são tratadas como evidência positiva. O resultado
v5 informou 4 itens livres, 2 famílias, dois grupos, zero cruzamento entre os
grupos e zero colisão de chave nos 16 inventários carregados; cobriu as oito
chaves do auditor. O manifesto fixa o dicionário SIVEP-Gripe em SHA-256
`6b92d438cf1cab28cd3719a7bcc48df3c269cf271f7c8181e334db2e849a0e35`, páginas
13–14. A testemunha sintética preserva `VACINA=1` e `DT_UT_DOSE` nos dois
mundos, mas o total de doses anteriores muda de 0 para 1.

Esse passe estrutural **não aprova o controle semântico**. No contrato
inspecionado, o alvo negativo pede o total anterior, enquanto o componente
positivo usa uma âncora sobre notificação individual no Sivep-Gripe; ambos
incluem ainda uma âncora sobre reservatório de *Cryptococcus*. Essas passagens
não definem `DT_UT_DOSE` nem respondem qual grandeza vacinal o campo conserva.
Além disso, o próprio verificador recusou a categoria
`e41_sivep_total_doses_anteriores` como inválida para `treino × nao_respondível`.
Portanto, o candidato não é um par fundamentado elegível: o resultado comprova
somente a testemunha de projeção e a ausência de colisões estruturais para
aquelas especificações, não a validade documental, a atomicidade semântica,
Tier 1 ou a admissibilidade canônica. Não reutilizar esses quatro itens nem
ampliar o catálogo para fazê-los passar.

Uma busca direcionada no `cache_treino.jsonl` (SHA-256
`317027c9715b80b2c3d7935f0283e2aeb7d3e61c52d25ef5bab53ce34ef8d0a2`)
encontrou um precedente próximo, mas não equivalente: `bp_treino_02114` pede
a duração da proteção após a última dose de vacina e cita o trecho do manual
sobre imunidade da coqueluche; `bp_treino_00193` pede se deve repetir a dose da
vacina contra rotavírus após regurgitação. O primeiro compartilha o enquadramento
linguístico “última dose da vacina”, embora não trate de `DT_UT_DOSE`, contagem
histórica de doses nem influenza. Isso não é colisão pelas chaves canônicas e
não prova identidade de mecanismo, mas impede alegar que a formulação lexical
adjacente seja inédita no treino. O dev de aprendizagem deverá medir a fronteira
em novas famílias sem confundir transferência de mecanismo com generalização de
frase; essa proximidade precisa ser explicitada no pré-registro.

A pré-análise SIM em
`~/.local/state/epidemai/e41-sim-causas-preflight-v1/resultado.json` tem hashes
válidos em `SHA256SUMS`. Ela fixa somente `CAUSABAS`: o controle de causa básica
permanece igual nos dois mundos (1, 1), enquanto a condição contribuinte muda
(1, 0). O artefato declara explicitamente `prova_abstrata_nao_admitida` e não
estabelece coerência clínica, regras do seletor de causa básica, ausência de
`LINHAII` no SIM completo, capacidade operacional, novidade ou disjunção.
Logo, também não constitui par de transferência aprovado nem controle elegível
para treino.

**Conclusão desta rodada:** há uma testemunha matemática SIVEP e uma testemunha
abstrata SIM, mas **zero pares novos qualificados** para aprendizagem ou
transferência após exigir conjuntamente fonte que sustente o controle, rótulo,
atomicidade e disjunção. A intervenção e o pré-registro executável continuam
bloqueados; não houve geração de textos, chamada de juiz ou treino.

## Compatibilidade do catálogo com transferência mecanística

A leitura AST do catálogo atual confirmou que não existe papel
`dev_transferencia`. As quatro categorias OOD base de `nao_respondível` e as
quatro de `fora_escopo` autorizam `dev_cal_limiares`; categorias OOD
adicionais autorizam somente `holdout_externo` ou `reserva_confirmatoria` e não
podem ser deslocadas para um desenvolvimento de transferência. Isso deixa uma
lacuna de contrato: o plano exige mecanismos não vistos na autoria/treino, mas
o catálogo de papéis não oferece uma partição para testá-los prospectivamente.

O relatório `../reports/nlu-v7-desenvolvimento-disjunto-viabilidade.md`
registra que os candidatos concretos já examinados não resolvem a lacuna:
0/3 grupos completos de transferência ficaram livres (12/12 itens bloqueados);
o contraste SIM não tem categoria admitida; o contraste futuro colidiu nos
cenários e carece de semântica-fonte; e os desenhos com UTI/população oculta
foram bloqueados por categoria ou cenário. Esses resultados não provam
impossibilidade universal, mas impedem declarar capacidade no contrato atual.

**Decisão necessária antes de avançar:** ou se autoriza desenhar uma extensão
experimental isolada, com papel e categorias versionados fora do catálogo
canônico, seu próprio auditor e gates equivalentes; ou se redefine a pergunta
para transferência de fonte com mecanismos já conhecidos, sem alegar
transferência mecanística. Nenhuma das opções foi aplicada. Até haver decisão,
não criar novas categorias, não atribuir dados ao holdout/reserva e não iniciar
a intervenção.
