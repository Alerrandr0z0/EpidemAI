# Exportadores do piloto NLU — desenho aprovado

## Objetivo e aprovação

O usuário aprovou na conversa preparar os formatos específicos de treinamento das três candidatas, preservando o corpus mestre e as partições 35/13/12. Nenhum modelo foi escolhido. Esta entrega produz representações de supervisão, manifestos e relatório de cobertura, não treinamento ou comparação de desempenho.

## Abordagens

1. Editar três datasets manualmente: rejeitada por duplicar anotações e permitir divergência entre candidatas.
2. Converter tudo exclusivamente em JSON generativo: rejeitada por impor uma arquitetura antes do experimento.
3. **Adotada:** exportadores determinísticos sobre o mestre validado, com entrada comum e relatório explícito de limitações de cada projeção.

## Entradas e separação

A entrada de modelo contém somente `pergunta`, `contexto` bruto e política fixa da tarefa. A política é um arquivo próprio, versionado, sem exemplos de treino/teste, justificativas ou citações por caso. Schema e domínios fixos são configuração da tarefa, nunca inferidos dos rótulos do teste.

IDs e partição servem à orquestração, não à entrada. Fonte, motivo em prosa, proveniência, estado de revisão, categoria editorial e alvo esperado não entram na entrada. Preservar as mesmas perguntas/históricos/política nos três formatos. Preparação de tokenizadores de modelos específicos fica para outra etapa; não truncar silenciosamente históricos.

Ler somente a release atual, conferindo-a contra o mestre e famílias; nunca concatenar diretórios históricos. A versão atual tem 35 treino, 13 desenvolvimento e 12 teste, com quarentena vazia. Não embaralhar famílias nem corrigir anotações durante exportação.

## Alvo semântico comum

Extrair por lista permitida: decisão, interpretação completa, alternativas, lacunas, esclarecimento e razão tipada de limitação. Não extrair justificativa livre, fontes, origem contextual ou revisão como parte do alvo principal. Interpretações usam `model_dump(mode='json')`, preservando campos opcionais, políticas, coortes, operadores e inclusividade. As versões de contrato/política são constantes da tarefa.

O generativo recebe esse alvo como JSON canônico. O estruturado recebe uma árvore de componentes serializada em nós com caminhos tipados; sua reconstrução deve recuperar exatamente o alvo comum. Esta serialização é supervisão neutra para a candidata B, não implementação das cabeças especializadas ou do decoder do encoder.

## Projeção joint encoder

Exportar decisão e métrica, mais tokens locais com offsets e rótulos BIO parciais derivados dos spans existentes. Contexto permanece na entrada, mas não recebe rótulos locais inventados. Offsets em caracteres Python e fim exclusivo.

Não existe anotação de completude de entidades no mestre. Portanto tokens não anotados recebem `null` e máscara de supervisão falsa, **não `O`**. Sobreposições e limites que não se alinham aos tokens são registrados e mascarados, nunca resolvidos por prioridade arbitrária. Tokenização de referência é lexical, não subword de um modelo escolhido; adaptação futura precisa preservar offsets e máscara.

Esta projeção não permite reconstruir a consulta completa: relações, normalizações, coortes, contexto e políticas não estão todos contidos em duas cabeças de intenção/BIO. O relatório deve dizer isso, não descartar esses casos nem declarar que a arquitetura A foi derrotada. Qualquer decoder ou supervisão adicional para A exigirá desenho separado.

## Relatório, reprodutibilidade e aceite

Manter todos os IDs e partições em todos os formatos, inclusive os parcialmente supervisionados. Medir alinhamento de spans, conflitos, tokens supervisionados, completude declarada e possibilidade de reconstrução estrutural. Cobertura não significa correção clínica ou desempenho do modelo.

Manifesto contém hashes dos arquivos de origem, da política e das saídas, versões de contrato/export e contagens por partição/formato. Saídas canônicas, ordenadas por ID, UTF-8 e newline final; sem timestamps/caminhos absolutos que impeçam reprodução por bytes.

Aceite: ausência de metadados-gabarito nas entradas por construção e testes de perturbação; reconstrução exata dos formatos generativo/estruturado; BIO parcial honesto; preservação dos 60 IDs em 35/13/12; manifesto e relatório consistentes; destino existente recusado. Nenhuma dependência neural, download, fine-tuning, publicação externa ou alteração de `src/epidemai`.

## Entregáveis

CLI offline de exportação, política separada, três conjuntos de projeções com partições isoladas, manifesto, cobertura por exemplo/agregada e instruções. Teste conhecido pelos autores continua exploratório; gerar exports não transforma o piloto em teste independente nem prova que 35 exemplos de treino sejam suficientes.
