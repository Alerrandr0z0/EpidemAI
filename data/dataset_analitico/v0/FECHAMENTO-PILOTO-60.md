# Piloto de 60 exemplos NLU — 09-11-2026

> Registro da entrega inicial com seis casos em quarentena. Esses seis foram posteriormente resolvidos: ver [RESOLUCAO-PENDENCIAS.md](RESOLUCAO-PENDENCIAS.md). Estado atual: 60 liberados, 35/13/12 e quarentena vazia. As contagens abaixo preservam o histórico da primeira entrega, não o estado da release atual.

## Escopo autorizado

O usuário reduziu de 180 para 60 e autorizou prosseguir com foco em cenários novos, não volume de paráfrases. Este é um piloto documental experimental de interpretação; não mede confiabilidade de produção nem inicia fine-tuning. Plan/spec foram atualizados sem alterar o código da aplicação.

## Conferência e promoção documental

- `001`–`014` e `016`–`025`: 24 candidatos reanotados anteriormente foram conferidos novamente por agente contra suas fontes/política. As decisões, operadores, contextos e parcelas estão explicitamente representados; promoção registrada por ID em `revisao` com autoria e método, não por script que aprova todos indiscriminadamente.
- `031`–`060`: 30 novos exemplos com conferência documental por agente identificada individualmente. Nenhum campo afirma adjudicação humana. Disponibilidade local continua `nao_verificada`; liberação é de significado NLU, não de consulta operacional.
- Não exigir um banco de pacientes para conferir semântica documental. Códigos de sexo foram conferidos visualmente em ambas as páginas PDF 3–4 do dicionário. Evidências anteriores de idade, datas, território e desfecho foram reutilizadas com seus limites documentados, não presumidas como retrato de snapshot local.

## Novas habilidades

| IDs | Habilidade principal |
|---|---|
| 031–033 | Limites >60, >=60 e <60; inclusão e substituição em conversa. |
| 034–036 | Negação, acumulação e remoção de exclusão etiológica. |
| 037–039 | Fevereiro bissexto, limite exclusivo e troca de eixo temporal preservando intervalo. |
| 040–042 | União territorial, união etiológica e substituição de município no histórico. |
| 043–044 | Escopo de AND/OR com etiologias e faixas etárias distintas. |
| 045–046 | Negar uma interseção versus excluir cada categoria independentemente. |
| 047 | Dois eixos temporais simultâneos sem sobrescrever um pelo outro. |
| 048–049 | Denominador conhecido versus todos os registros, incluindo ignorados/ausentes. |
| 050–051 | Meses completos, intervalo fechado e limites etários mistos. |
| 052–053 | Agrupamento conjunto e união de ignorado com ausência normalizada. |
| 054–057 | Clarificação por local indefinido, denominador, ano ausente e contexto incompleto. |
| 058 | Percentual etário em coorte etiológica comum. |
| 059–060 | Ranking condicionado a desfecho, com variação de direção/limite na mesma família. |

Todos os 60 têm spans locais; entidades herdadas relevantes têm proveniência contextual. Isso não é anotação BIO completa nem garante que todo export ou modelo represente todas as relações. Os alvos de proveniência e justificativas não devem entrar no prompt de entrada.

## Partições e integridade

39 famílias: 22 treino, nove desenvolvimento, oito teste. Exemplos liberados: **31/12/11** respectivamente, somando 54; outros seis em quarentena. Cinco conversas: uma de cinco turnos e quatro de três, inteiras em suas famílias. Razão aproximada 60/20/20 não é motivo para fragmentá-las.

O teste é pequeno, conhecido pelos autores e não constitui um teste final independente. A distribuição favorece contagens e combinações lógicas; não afirmar equilíbrio por intenção ou cobertura de todos os fenômenos em todas as partições. A checagem estrutural de moldes não detecta toda equivalência lógica ou similaridade semântica; revisão humana futura permanece desejável.

## Quarentena preservada

| ID | Pendência |
|---|---|
| 015 | Fonte/regra do calendário epidemiológico e fronteiras do período. |
| 026 | Transferência metodológica de definição de cobertura ao cenário solicitado. |
| 027 | Escopo causal e revisão metodológica, sem tratar observação como incapaz de qualquer pesquisa causal. |
| 028 | Política de roteamento e encaminhamento seguro, distinta de prescrição analítica. |
| 029 | Adjudicação do limite observacional do cenário. |
| 030 | Referência de incidência de outro agravo não é fórmula de SRAG validada. |

Não resolver esses casos apagando pendências ou atribuindo especialistas fictícios. Não incluí-los no treinamento enquanto não forem adjudicados. Condições de redistribuição das fontes ainda precisam ser conferidas antes de publicação externa.

## Artefatos e próximos usos

`candidatos.jsonl` é o mestre, não entrada direta para treino. `release/` contém saídas reproduzíveis da CLI: três partições liberadas, quarentena e relatório. O próximo trabalho, se solicitado, é preparar exports específicos sem metadados-gabarito na entrada, avaliar o modelo sem ajuste e então um fine-tuning exploratório com sementes e curva de aprendizado. Sessenta unidades não demonstram suficiência ou arquitetura vencedora.

## Verificação executada

- Aceite escrito antes da expansão: observado falhar por total30 em vez de60, quarentena30 em vez de6, apenas uma conversa e ausência de suporte à proveniência temporal. Após implementação e revisão final: **44 testes do dataset passam**.
- Regressão específica de valor herdado membro de lista IN/NOT IN observada falhando e passando; a proveniência de `035` não atribui COVID-19 ao turno que menciona só influenza.
- Suíte completa após o ajuste da revisão final: **894 testes passaram**, dois avisos de depreciação já existentes; 88,22 s. Lint dos arquivos de dataset e testes passou.
- CLI materializou `release/` com 31/12/11 exemplos e seis em quarentena. Comparação das quatro saídas com nova partição calculada do mestre confirmou igualdade dos modelos serializados, sem treinamento.

## Revisão independente final

Revisão somente leitura por outro contexto de agente examinou os 60 alvos, histórias, origens e famílias. Não identificou erro semântico concreto nos 54 promovidos nem vazamento substancial comprovado nos atuais exemplos; isso não é validação humana especializada.

Um achado importante foi corrigido: a assinatura de molde abstraía valores de filtros, mas não datas ou limites de ranking. Duas regressões reproduziram a aceitação indevida de clones entre partições mudando só esses literais; ambas falharam antes do ajuste e passaram depois, junto com toda a suíte. Os 60 continuam passando a barreira mais estrita, sem alterar partições.

A observação menor de `release/` ausente ocorreu antes de sua materialização pelo processo principal; o diretório foi criado pela CLI, contém as cinco saídas previstas e foi conferido diretamente. Não há achado menor remanescente desta revisão. Não foram certificados schema físico, produção, export por arquitetura, suficiência amostral ou validade epidemiológica humana.
