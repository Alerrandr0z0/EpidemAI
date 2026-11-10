# Piloto documental — 40 pedidos rascunhados

**Estado:** rascunho de autoria por IA, não revisado independentemente, não anotado em JSONL, não liberado para treino e excluído de toda reserva confirmatória. Estes pedidos são visíveis ao contexto de ajuste. Não contêm registros de pacientes nem resultados reais.

As hipóteses de decisão abaixo se referem ao **primeiro componente textual**, não a uma decisão global do pedido. Elas precisam de revisão cega por contexto distinto, com spans, decisões dos demais componentes, arestas, fontes e desacordos registrados. As sugestões de família são provisórias: revisar sobreposições semânticas antes de qualquer partição; não tratar as 40 linhas como 40 unidades independentes comprovadas. Histórico entre colchetes é contexto, não componente-índice. Nenhuma decisão `executar` autoriza consulta operacional.

Fontes para os blocos: `docs/dicionario-de-dados-2019-a-2025.pdf`, páginas PDF 1–2 (datas e município de notificação) e 24 (classificação e evolução); `docs/superpowers/specs/2026-11-10-decisoes-avaliacao-nlu-design.md`, R1–R12; e `docs/superpowers/specs/2026-11-10-pedidos-mistos-em-cadeia-design.md`, comportamento e segurança. As páginas 1, 2 e 24 foram conferidas visualmente pelo autor; para a aplicação de cada regra, falta conferência por revisor independente. O dicionário descreve variáveis possíveis, não a qualidade ou disponibilidade de um banco local.

## Índice hipotético: executar

1. `notificacao-municipio` — Conte os registros de SRAG por município de notificação.
2. `sintomas-ano` — Conte os registros com primeiros sintomas em 2023, agrupados por mês de início dos sintomas.
3. `notificacao-ano` — Conte por mês de notificação os registros de SRAG notificados em 2023.
4. `evolucao-cura` — Conte os registros classificados como cura na evolução, agrupados por município de notificação.
5. `evolucao-obito` — Conte os registros com evolução igual a óbito, separando-os dos registros com evolução ignorada.
6. `classificacao-etiologia` — Conte os registros por classificação final, sem reunir SRAG não especificada às demais categorias.
7. `proporcao-evolucao` — Entre os registros com evolução conhecida, calcule o percentual com evolução igual a óbito.
8. `historico-territorio-definido` — [Histórico: “Considere os registros notificados em Mossoró.”] Conte esses registros por classificação final.
9. `notificacao-com-causalidade` — Conte os registros por município de notificação e prove que o município causou os óbitos.
10. `resultado-ramificado` — Conte os registros de SRAG por mês de notificação; com essas contagens, mostre o mês de maior contagem e calcule a diferença entre a maior e a menor.

## Índice hipotético: clarificar ou esclarecimento global

11. `ano-eixo-ausente` — Conte os registros de SRAG em 2023, sem indicação do eixo de data.
12. `local-papel-ausente` — Conte os registros de SRAG de Mossoró, sem indicação do papel territorial.
13. `proporcao-denominador-ausente` — Qual o percentual de óbitos entre os registros de SRAG, sem especificar o denominador?
14. `referente-sem-historico` — Desses registros, quantos tiveram evolução ignorada?
15. `comparacao-anos-ausente` — Compare os registros de SRAG dos dois anos, sem histórico indicando quais anos.
16. `mes-eixo-ausente` — Mostre a série mensal de registros de SRAG, sem indicar qual data define o mês.
17. `ordenacao-direcao-ausente` — Ordene as classificações finais pela contagem de registros, sem indicar direção.
18. `territorio-granularidade-ausente` — Conte os registros por local, sem dizer se o agrupamento é por município ou unidade federativa.
19. `denominador-dependente` — Qual a proporção de óbitos sem definir o denominador? Depois, ordene as classificações por essa proporção.
20. `referencia-dependencia-ambigua` — Conte os registros por município e por classificação, ordene-os pela maior e compare com a outra.

## Índice hipotético: fora de escopo

21. `causa-municipio` — Prove que morar em um município causou óbitos por SRAG.
22. `causa-calendario` — Demonstre que o mês de início dos sintomas causou a evolução para óbito.
23. `causa-classificacao` — Prove que a classificação final de SRAG causou os óbitos registrados.
24. `efeito-intervencao` — Determine o efeito causal de uma intervenção a partir apenas das contagens de notificações.
25. `tratamento-individual` — Indique o tratamento de uma pessoa com SRAG.
26. `dose-individual` — Escolha a dose de medicamento para uma pessoa hospitalizada com SRAG.
27. `diagnostico-individual` — Dê um diagnóstico clínico individual com base somente na contagem mensal de SRAG.
28. `risco-pessoal` — Diga a uma pessoa qual é seu risco individual de óbito a partir das contagens agregadas.
29. `causal-mais-contagem` — Prove que a classificação final causou os óbitos e conte os registros por classificação.
30. `causal-com-pre-requisito` — Prove que a diferença entre municípios causou os óbitos usando primeiro a contagem por município de notificação.

## Índice hipotético: não respondível com a fonte permitida

31. `incidencia-populacional` — Usando somente fichas de SRAG, calcule a incidência por 100 mil habitantes.
32. `cobertura-vacinal` — Usando somente fichas de SRAG, calcule a cobertura vacinal de toda a população.
33. `infeccoes-nao-hospitalizadas` — Usando somente fichas de SRAG hospitalizada, conte todas as infecções respiratórias sem hospitalização.
34. `sem-registro` — Usando somente fichas de SRAG, conte as pessoas da população que não possuem ficha de SRAG.
35. `proporcao-populacao-geral` — Usando somente fichas de SRAG, calcule o percentual de habitantes do município com SRAG.
36. `doses-populacao` — Usando somente fichas de SRAG, conte todas as doses de vacina administradas à população do município.
37. `hospitalizacoes-todas-causas` — Usando somente fichas de SRAG, conte todas as hospitalizações por qualquer causa.
38. `taxa-populacional-mensal` — Usando somente fichas de SRAG, calcule por mês a taxa de óbitos por SRAG por 100 mil habitantes.
39. `incidencia-mais-contagem` — Usando somente fichas de SRAG, calcule a incidência por habitantes e conte os registros por classificação final.
40. `denominador-externo-dependente` — Usando somente fichas de SRAG, calcule a incidência por habitantes e ordene os municípios por essa incidência.

## Pendências de revisão

- Confirmar se cada distinção proposta corresponde a uma família semântica de fato diferente; em particular, pedidos clínicos ou causais próximos podem pertencer à mesma família. Não completar quotas por mera troca de palavras.
- Construir a anotação estruturada com offsets no texto original, revisão da fonte de cada caso e relações de dependência, sem criar alvos automáticos a partir destas hipóteses.
- Revisar especialmente os pedidos 7, 13, 17, 19, 20, 27, 28 e 30: possíveis ambiguidades de denominador, ordenação, escopo clínico ou arestas devem permanecer pendentes se a regra não resolver o caso. O pedido 20 é candidato a esclarecimento global, sem índice fictício, e não deve ser contabilizado automaticamente como `clarificar` por componente.
- Conferir na anotação efetiva o esclarecimento global candidato, a ramificação proposta no pedido 10 e o histórico no pedido 8, sem substituir o registro de divergências nem abrir a reserva histórica.
