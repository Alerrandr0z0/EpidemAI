# Instruções de revisão cega do piloto

Você receberá somente uma lista de pedidos com `id_cego`, `pergunta` e `historico`. Não procure anotações, rótulos, agrupamentos, mapeamentos ou relatórios do autor antes de concluir e congelar sua primeira leitura. Não use corpus ou reservas históricas.

Para cada pedido, registre independentemente: trechos contíguos na pergunta com offsets em pontos de código Python; uma decisão por componente entre `executar`, `clarificar`, `fora_escopo` e `nao_respondível`; dependências no sentido “componente depende de pré-requisito”; ou esclarecimento global quando a decomposição segura for impossível. Não invente dados, resultados, SQL ou permissão de executar consultas. Histórico é contexto, não alvo de componente.

Use as regras experimentais R1–R12 em `docs/superpowers/specs/2026-11-10-decisoes-avaliacao-nlu-design.md`, com decomposição por componente substituindo a antiga precedência global; complemente com `docs/superpowers/specs/2026-11-10-pedidos-mistos-em-cadeia-design.md` e o dicionário `docs/dicionario-de-dados-2019-a-2025.pdf`. Registre documento e página ou seção efetivamente conferidos. Fonte documental e política experimental não certificam qualidade de uma base local ou verdade clínica.

Registre incertezas sem completar respostas por quota. Preserve o arquivo da primeira leitura com hash e identificação real do modelo/contexto revisor, sem alegar autoria ou validação humana. Somente depois do congelamento a conciliação com a anotação do autor poderá ocorrer; divergências exigem terceiro contexto distinto e resolução rastreável. Esta instrução não é um registro de que a revisão ocorreu.
