# Pedidos mistos com resolução em cadeia — proposta

**Status:** design aprovado pelo usuário; implementação sujeita a plano separado. Complementa `2026-11-10-decisoes-avaliacao-nlu-design.md` sem alterar a política ou o contrato v1.

## Objetivo

Atender às partes possíveis de pedidos compostos e informar separadamente as limitações das demais, respeitando dependências entre componentes. A interpretação `executar` não autoriza, por si, executar consultas.

## Alternativas consideradas

- **Uma decisão para o pedido inteiro:** compatível com o contrato atual, mas esconde as partes possíveis ou exige uma precedência global.
- **Componentes independentes:** permite respostas parciais, mas não representa que uma parte precise do resultado de outra.
- **Componentes com dependências explícitas — escolhida:** preserva decisões por parte e permite bloquear apenas o que depende de algo não resolvido; exige extensão de contrato e avaliação própria.

## Comportamento proposto

1. Decompor o pedido em componentes rastreáveis ao texto e ao histórico, sem inventar intenções nem converter pedido causal em descritivo.
2. Classificar cada componente como `executar`, `clarificar`, `fora_escopo` ou `nao_respondível`, aplicando as regras aprovadas para essas decisões.
3. Registrar dependências entre componentes. Um componente dependente permanece bloqueado enquanto seu pré-requisito não estiver resolvido; componentes independentes podem avançar.
4. Apresentar resultados autorizados e disponíveis separadamente dos esclarecimentos, recusas, limitações e bloqueios, explicando a relação entre eles. Nunca sugerir que um resultado descritivo comprova causalidade.
5. Se a decomposição ou uma dependência for ambígua e alterar o atendimento, pedir esclarecimento; não impor uma divisão arbitrária.

Exemplo: em “conte os registros por município de residência e prove que morar nesses municípios causou os óbitos”, a contagem tem interpretação descritiva, sujeita à autorização operacional; a prova causal fica fora de escopo. A resposta distingue essas duas partes.

## Fronteiras e avaliação

- A extensão deve representar componentes, decisão, justificativa, dependências e estado de bloqueio, sem alterar silenciosamente `Exemplo` 0.2.0. A definição precisa dos tipos e a integração exigem plano próprio.
- Avaliar separadamente a decomposição fiel, decisões por componente, dependências, bloqueios e apresentação de limitações; recall das quatro decisões isolado não certifica o comportamento composto.
- Enquanto contrato e critérios não forem aprovados e implementados, pedidos mistos permanecem fora do conjunto confirmatório de decisão única. Não usar os exemplos de discussão como casos confirmatórios.
- Preservar treino, desenvolvimento, teste e quarentena originais; não executar modelos nem consultas nesta etapa. Revisão independente e adjudicação continuam necessárias para o novo conjunto.
