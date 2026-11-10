# NLU unificado e pedidos mistos — proposta de design

**Status:** aprovada pelo usuário em 2026-11-10. Plano vigente em `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`. Decisões já tomadas: encoder DeBERTinha PT-BR xsmall compartilhado; população sintética com amostragem probabilística; integração experimental, não na API de produção. Desenho efetivo, produção de corpus, treino conjunto no Kaggle e avaliação ainda precisam ser executados conforme o plano único.

**Adendo de execução:** o usuário dispensou validação humana para prosseguir. A entrega passa a ser infraestrutura **exploratória revisada por IA**, com proveniência explícita e sem alegar adjudicação humana. O protocolo operacional atualizado está em `2026-11-10-nlu-populacao-anotacao.md`: n fixo, sem quotas/parada por classe nem substituições silenciosas. A dispensa vale para o gate de revisão desta implementação; não autoriza execução real de treino/GPU, geração de corpus, abertura de reservas ou certificação clínica. As regras históricas de revisão humana abaixo ficam como referência para uma eventual avaliação especializada futura, não bloqueio artificial do software exploratório.

## Objetivo e escopo

Construir e avaliar um fluxo experimental integrado para perguntas simples e compostas: identificar componentes, atribuir uma das quatro decisões a cada um, identificar dependências e apresentar separadamente o que pode avançar e as limitações. O fluxo deve pedir esclarecimento quando a decomposição for incerta. Consultas não são autorizadas pela decisão semântica: qualquer execução depende das barreiras e autorizações do chamador.

## Alternativas e escolha

- Um encoder por tarefa permite troca independente, mas aumenta complexidade e custo.
- **Escolhido: encoder compartilhado**, com saídas distintas para limites dos componentes, decisões e dependências. Avaliar tanto cada tarefa quanto a cadeia completa. A arquitetura concreta das saídas e o tratamento de texto longo serão definidos no plano após inspecionar o pipeline existente; nenhuma qualidade é presumida.
- Integração diretamente na API foi preterida: primeiro realizar ensaio experimental isolado.

## Fluxo e segurança

1. Receber pergunta e histórico permitido, sem interpretação-oráculo.
2. O modelo propõe componentes rastreáveis ao texto, decisões e relações; preservar offsets e texto original e validar sua consistência. Não fabricar componentes nem converter inferência causal em contagem.
3. Validar estrutura, referências e aciclicidade. Em saída inválida, ambígua ou incerta, solicitar esclarecimento em vez de executar. O critério de incerteza precisa ser definido e calibrado exclusivamente em desenvolvimento, sem usar a avaliação confirmatória para ajuste.
4. Para componentes executáveis, encaminhar uma interpretação ao executor somente se houver contrato compatível, autorização e validação independentes; caso contrário manter pendente. Não tratar logits ou texto livre como SQL ou autorização.
5. Resolver dependências em ordem válida. Resultados, recusas, esclarecimentos e bloqueios são apresentados por componente; resultados parciais não comprovam afirmações causais.

As quatro decisões permanecem `executar`, `clarificar`, `fora_escopo`, `nao_respondível`. O contrato experimental de pedidos mistos existente é ponto de partida, não um modelo de decomposição nem integração com produção. Extensões de contrato são versionadas e separadas de `Exemplo` 0.2.0.

## Dados e desenho amostral

- Não alterar nem abrir para redação o desenvolvimento e teste históricos ou a quarentena; não modificar o treino histórico. Não usar a avaliação confirmatória para selecionar modelo, limiar ou parâmetros.
- Criar esquema e manual de anotação para limites, decisões, relações e ambiguidade, com exemplos exploratórios excluídos da reserva. Anotação por autor e revisor distintos, revisão cega inicial, adjudicação documentada e gate humano; sem responsáveis, não liberar lotes.
- Antes de gerar ou avaliar, especificar uma **população sintética definida**: universo de cenários elegíveis, estratos, distribuição e mecanismo probabilístico reproduzível, com probabilidades de inclusão registradas. Sortear unidades independentes por estrato; paráfrases e turnos correlacionados não contam como independentes. Para seleção agrupada ou alocação desproporcional, pré-especificar ponderação e método de incerteza compatíveis.
- A inferência vale somente para a população sintética e o desenho definidos, não para perguntas reais. A seleção deliberada de casos ou uma lista finita arbitrária, por si só, não garante inferência populacional.
- Preservar um conjunto confirmatório congelado, manifesto de hashes anterior à inferência e controle de acesso. Teste semântico contra reservas históricas requer procedimento segregado e independente; ID ou distância lexical não provam ausência de vazamento.

## Métricas e gates

- Medir recall de cada decisão, fidelidade da decomposição e limites, identificação das dependências, bloqueios e correção da resposta composta. Definir associação entre componentes previstos e anotados, tratamento de omissões e ambiguidades, denominadores e agregação antes da inferência.
- O usuário escolheu alvo nominal simultâneo de 95% para recall das quatro decisões, com meia largura de 0,05. Wilson com Bonferroni e 618 unidades por classe é referência de dimensionamento sob pressupostos binomiais, não garantia exata de cobertura nem de validade para amostra estratificada ponderada. O método final e seu dimensionamento precisam ser aprovados para o desenho efetivo; outras métricas não herdam essa precisão.
- Crescer somente após piloto e revisão de qualidade/cobertura por responsável distinto. Não declarar desempenho, autonomia, segurança clínica ou generalização enquanto não forem demonstrados.
- Não treinar, usar GPU, abrir teste histórico, publicar ou integrar em produção sem autorização específica compatível com o plano resultante.

## Pendências para o plano

Definir distribuição da população sintética, fontes e forma de geração, unidade de amostragem, anotadores e adjudicador, método estatístico estratificado, escopo e fonte de treinamento dos novos rótulos, infraestrutura/modelo e fronteira de execução. Essas decisões não são aprovação de um corpus nem autorização para treinar.
