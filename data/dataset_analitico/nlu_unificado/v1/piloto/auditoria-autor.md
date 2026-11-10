# Auditoria local de autoria — piloto de 40

**Papel:** inspeção pelo mesmo contexto que gerou as anotações; não é revisão independente nem concordância entre revisores. Nenhum exemplo está liberado para treino. O rascunho e o arquivo anotado permanecem imutáveis; os achados abaixo são pendências, não correções silenciosas.

## Evidência estrutural

- Os 40 registros foram carregados e revalidados pelo contrato `AnotacaoNLU`: 47 componentes, um esclarecimento global; os spans coincidem com seus textos e o contrato valida IDs, referências e DAG. Isso não demonstra que os spans ou rótulos sejam semanticamente corretos.
- Componentes por decisão: 17 `executar`, 9 `clarificar`, 11 `fora_escopo`, 10 `nao_respondível`; são contagens descritivas de componentes, não amostra independente nem recall.
- A entrada de revisão cega `revisao-cega-casos.jsonl` tem apenas ID opaco, pergunta e histórico. Os IDs foram misturados por identificador opaco; o mapa de conciliação `mapeamento-revisao-autor.json` **não deve ser entregue ao revisor na primeira leitura**. A existência desses arquivos não demonstra segregação real de contexto ou revisão realizada.

## Divergências e riscos pendentes

| ID(s) de autoria | Achado a resolver sem revelar alvos na primeira leitura |
|---|---|
| 011–013, 015–018 | Os textos incluem expressões metalinguísticas como “sem indicação”, “sem histórico” e “sem definir”: risco de atalho artificial; avaliar se reformular em versão posterior sem mudar silenciosamente o piloto. |
| 007, 013, 019 | Denominador de evolução e tipo de óbito exigem confrontar R4/R7; em 019, a segunda operação também requer análise de denominador por classificação. Não presumir que o rótulo do autor esteja correto. |
| 010, 019, 030, 040 | Conferir se o texto implica de fato as arestas anotadas e se os componentes dependentes podem receber decisão local `executar` mesmo bloqueados. Em 030, o segundo trecho é uma expressão nominal, não uma solicitação verbal autônoma; a decomposição pode ser inadequada e requer decisão específica. |
| 020 | Ambiguidade global proposta: confirmar se a referência e a decomposição realmente impedem atendimento. Não fabricar componente-índice para permitir contagem primária. |
| 021–030, 031–040 | Chaves diferentes não demonstram famílias distintas: causalidade, ato clínico e denominadores externos têm possíveis sobreposições. A independência semântica não foi demonstrada. |
| 039–040 | Conferir se a restrição inicial “somente fichas” afeta ambos os componentes e se os trechos descontextualizados preservam o escopo. |
| Todos | Referência documental está agregada no manifesto, não há evidência por item de fonte conferida por revisor; falta registrar revisão cega, modelo/contexto, evidência, desacordos e, quando necessário, resolução em terceiro contexto. |

## Limites de custódia

Só compartilhar `revisao-cega-casos.jsonl`, instruções de revisão e as fontes públicas necessárias com o contexto revisor. Não compartilhar anotações, chaves de família, este relatório, mapa de IDs ou transcrições de autoria antes da primeira leitura. Após receber e congelar a primeira revisão, conciliar por meio do mapa privado, registrar todas as divergências e encaminhá-las a um terceiro contexto distinto. Esta preparação **não cria** tal contexto nem comprova que ele tenha executado a revisão.
