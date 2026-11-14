# Manual preliminar do catálogo NLU

**Estado: rascunho exploratório, não congelado.** `populacao.json` descreve 13 cenários para planejar o piloto: três em cada uma das quatro classes e um caso de esclarecimento global. Não contém pedidos ou anotações revisadas. Todos pertencem ao piloto e são inelegíveis como reserva confirmatória porque este contexto de ajuste já os viu. Existem **zero famílias de avaliação**; não há amostra dimensionada nem evidência da meta de ±0,05.

## Fundamentos e limites da evidência

- `docs/dicionario-de-dados-2019-a-2025.pdf`, data exibida 25/05/2023, SHA-256 `6b92d438cf1cab28cd3719a7bcc48df3c269cf271f7c8181e334db2e849a0e35`: conferidas visualmente as páginas PDF 1, 2 e 24. A p. 1 descreve a data de preenchimento da notificação; a p. 2, data dos primeiros sintomas e município da unidade notificadora; a p. 24, classificação final e evolução. O documento descreve variáveis possíveis, não prova disponibilidade ou qualidade em qualquer snapshot.
- `docs/superpowers/specs/2026-11-10-decisoes-avaliacao-nlu-design.md`, regras R1–R12: fornece a política **experimental**, inclusive lacunas resolvíveis, limitação de fonte e pedidos fora de escopo. A precedência global antiga não se aplica a pedidos mistos.
- `docs/superpowers/specs/2026-11-10-pedidos-mistos-em-cadeia-design.md`, comportamento proposto: dependências e ambiguidades que alteram o atendimento. A dependência ambígua que impede decomposição tem esclarecimento global, sem índice fictício.

As fontes são fundamentos de cenários, não revisão independente dos rótulos. Nenhuma conferência de campo autoriza consulta de dados, e nenhuma decisão NLU autoriza SQL ou execução operacional. Não alegar ausência no snapshot a partir do dicionário. Não usar cidades/datas alternativas, paráfrases ou turnos da mesma intenção como famílias primárias adicionais.

## Hipótese de desenho a verificar antes de congelar

O protótipo `experiments/dataset_analitico/populacao_nlu.py` implementa amostragem aleatória simples **sem reposição**, estratificada pela decisão do índice, em um catálogo finito. O índice, quando houver, é o primeiro componente em ordem textual, fixado sem observar a previsão; acerto exige span exato e decisão igual à referência. O método só é aplicável se a classe, elegibilidade e o universo de famílias estiverem definidos antes do sorteio e sem uso dos resultados do modelo. Mudanças de classe na revisão pós-sorteio podem invalidar os estratos: não realocar silenciosamente; registrar e redesenhar.

Por decisão, estimador é `acertos/n` sobre os índices elegíveis. Para `n < N`, o raio bilateral conservador é `sqrt((1 - (n - 1)/N) * ln(8/alpha)/(2*n))`, truncado aos limites [0,1]; o fator 8 combina duas caudas com quatro decisões pela união de Bonferroni. Para censo, o intervalo sobre aquele universo é pontual. Isso mede incerteza de amostragem no catálogo, não correção dos rótulos, qualidade da população, nem generalização a usuários. Uma lista arbitrária pequena pode produzir censo pontual e, ainda assim, não demonstrar cobertura significativa de cenários.

Com `alpha=0,05`, `margem=0,05` e **N hipotético de 2.000 famílias por classe**, o protótipo retorna `n=674` por classe. Esse número ilustra o cálculo; **não é tamanho real**. Os 618 são referência Wilson/binomial anterior, não dimensão deste método. Para este catálogo preliminar, não há N confirmatório, n planejado, sorteio nem intervalo: o dimensionador rejeita seu status exploratório; mesmo sem essa proteção, seus estratos de avaliação estão vazios. Os casos globalmente ambíguos são avaliados separadamente e não entram no denominador primário.

Antes de congelar: construir universo confirmatório documental justificado em contexto distinto do ajuste; definir e registrar suas famílias/estratos, fontes, autoria e revisão independente, pools disjuntos, probabilidades, sementes e método de escolha de um pedido por família; verificar que o universo é semanticamente útil, não uma expansão artificial; pré-registrar tamanhos e hashes; e adaptar o avaliador à inferência finita. Não fabricar revisores, fontes ou independência, nem reinterpretar um censo limitado como generalização. A reserva e seu conteúdo não devem ser repassados ao contexto de ajuste.

O protótipo exige a declaração `confirmatorio_pre_registrado`, calcula SHA-256 do JSON canônico do catálogo durante o dimensionamento e recusa no sorteio qualquer divergência de catálogo ou plano. Essas verificações detectam mudanças entre as chamadas; **não comprovam** pré-registro anterior, custódia, independência dos papéis ou correção semântica. A comparação contra hashes previamente registrados e a validação por papel segregado continuam obrigatórias no fluxo real.

## Revisão cega do piloto (40 pedidos) e regras fechadas para expansão

Em 2026-11-14 foi concluída a revisão cega independente (1ª leitura no contexto `575c0b98-0be3-4433-8713-28342a7d2943`) e adjudicação em 3º contexto (`0b1837f8-fe4e-415b-b916-48aa330258d1`), registradas em `v1/piloto/revisao-cega-leitura1.jsonl`, `v1/piloto/anotacoes-adjudicadas.jsonl`, `v1/piloto/revisoes-piloto.json` e no relatório `docs/superpowers/reports/2026-11-14-revisao-cega-piloto-nlu.md`. Resultado: `40/40` no índice e spans, `40/40` nas arestas, `38/40` antes da adjudicação e `40/40` alinhados no tokenizer real DeBERTinha (`max_tokens=39`).

Regras operacionais fechadas para a materialização de `treino`, `desenvolvimento` e reserva confirmatória:
1. **Naturalidade sem atalhos metalinguísticos:** é proibido redigir casos `clarificar` com dicas artificiais como *"sem indicação do eixo"*, *"sem definir o denominador"* ou *"sem dizer se..."*. A lacuna deve decorrer naturalmente da própria pergunta.
2. **Cláusulas verbais autônomas:** componentes representáveis devem corresponder a orações verbais autônomas na pergunta; sintagmas nominais subordinados sem delimitação clara não devem ser fabricados nos novos lotes (e, quando ambíguos na entrada, seguem esclarecimento global ou `fora_escopo` único).
3. **Decisão local + `depende_de`:** componente dependente recebe a aresta `depende_de` pela referência anafórica/operacional, mas é julgado localmente por R1–R12 quanto à completude (R2 direção de ordenação, R6 papel territorial, etc.), mantendo-se bloqueado quando depender de pré-requisito não `executar`.
4. **Unidade primária por `chave_semantica`:** variantes lexicais (cidades, datas, paráfrases) pertencem à mesma família na mesma partição; a amostra primária aceita no máximo uma instância representável por família, mantendo `v0/` e `v1/` intocados.
