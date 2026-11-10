# Pedidos mistos com resolução em cadeia — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** representar pedidos compostos e seu atendimento parcial sem confundir interpretação com autorização operacional.

**Architecture:** adicionar um contrato experimental separado de `Exemplo` 0.2.0; uma função pura calcula estados de componentes a partir de decisões, dependências e resultados fornecidos pelo chamador. A apresentação retorna itens estruturados, não executa consultas nem afirma resultados não fornecidos; a avaliação confirmatória de pedidos mistos continua condicionada a protocolo e revisão próprios.

**Tech Stack:** Python, Pydantic existente, pytest, Ruff.

**Spec:** `docs/superpowers/specs/2026-11-10-pedidos-mistos-em-cadeia-design.md`.

## Global Constraints

- Não alterar política, contrato `Exemplo` 0.2.0, loaders ou dados v0/v1; não abrir teste ou quarentena para criar exemplos.
- Não executar consultas, inferência de modelo, treinamento, GPU, rede, merge ou publicação neste plano.
- Uma interpretação `executar` não equivale a autorização de execução nem a resultado disponível.
- Componentes ambíguos exigem esclarecimento; não inferir divisão ou causalidade por palavras-chave.
- Pedidos mistos ficam fora da avaliação confirmatória de decisão única até protocolo separado e revisão humana apropriada.
- Exemplos de testes são artificiais, exploratórios e excluídos de futura avaliação confirmatória.

## Review Focus

1. Dependência inexistente ou cíclica: rejeitar o grafo, sem bloqueio silencioso (Task 1).
2. Resultado ausente ou sem autorização: nunca apresentá-lo como entregue (Task 2).
3. Componente dependente de clarificação ou recusa: bloqueá-lo transitivamente, preservando independentes (Task 2).
4. Decomposição ambígua: apresentar esclarecimento sem produzir decisões inventadas (Tasks 1 e 2).
5. Componente causal: expor recusa sem converter contagem descritiva em prova (Task 2).

## Arquivos

- Criar `experiments/dataset_analitico/pedidos_mistos.py`: modelos fechados e validação do grafo, independentes do release existente.
- Criar `experiments/dataset_analitico/resolucao_mista.py`: cálculo puro de estados e apresentação estruturada.
- Criar `tests/test_pedidos_mistos.py` e `tests/test_resolucao_mista.py`: testes com dados artificiais.
- Criar `docs/superpowers/specs/2026-11-10-pedidos-mistos-protocolo-avaliacao.md`: escopo e gates para avaliação futura; não gerar corpus.

### Task 1: Contrato experimental e grafo

**Files:** criar `experiments/dataset_analitico/pedidos_mistos.py` e `tests/test_pedidos_mistos.py`.

**Interfaces:** produzir modelos Pydantic fechados `Componente(id: str, texto: str, decisao: Literal['executar','clarificar','fora_escopo','nao_respondível'], justificativa: str, depende_de: list[str])` e `PedidoMisto(texto: str, componentes: list[Componente], esclarecimento_decomposicao: str | None)`. Strings obrigatórias não vazias; listas de dependências sem duplicatas. Um pedido é ou uma decomposição não vazia com esclarecimento nulo, ou uma decomposição vazia com esclarecimento não vazio. Cada ID é único; dependências devem referir-se a IDs existentes, não ao próprio componente; o grafo deve ser acíclico. Textos são referências para revisão humana, não evidência automatizada de fidelidade semântica.

- [ ] Escrever testes que aceitam dois componentes com dependência válida e pedido ambíguo sem componentes; rejeitam IDs duplicados, autorreferência, referência inexistente, ciclo transitivo, listas duplicadas, decomposição vazia sem esclarecimento e coexistência de esclarecimento com componentes.
- [ ] Rodar `uv run pytest tests/test_pedidos_mistos.py -q`; esperado falha pela ausência do módulo.
- [ ] Implementar os modelos e validação em `pedidos_mistos.py` sem modificar `contratos.py`.
- [ ] Rodar `uv run pytest tests/test_pedidos_mistos.py -q` e `uv run ruff check experiments/dataset_analitico/pedidos_mistos.py tests/test_pedidos_mistos.py`; esperado testes aprovados e Ruff sem erros.
- [ ] Commit seletivo: `feat(nlu): adiciona contrato experimental de pedidos mistos`.

### Task 2: Estado dependente e apresentação parcial

**Files:** criar `experiments/dataset_analitico/resolucao_mista.py` e `tests/test_resolucao_mista.py`.

**Interfaces:** consome `PedidoMisto`; produzir `resolver_pedido(pedido: PedidoMisto, *, resultados: dict[str, str]) -> list[dict[str, str]]`. Cada item contém `id`, `estado`, `conteudo`; estados são `resultado`, `aguardando_resultado`, `clarificacao`, `recusa`, `bloqueado` ou `clarificacao_decomposicao`. O chamador só fornece resultados de componentes `executar` que foram autorizados e executados externamente; rejeitar IDs desconhecidos, resultados vazios e resultados para outras decisões. Processar em ordem topológica e retornar na ordem original. Sem resultado para dependência `executar`, o dependente fica bloqueado; apenas dependências com estado `resultado` são resolvidas. `clarificar` produz `clarificacao` com justificativa; ambas recusas produzem `recusa` com justificativa; um `executar` sem resultado produz `aguardando_resultado` com justificativa. Bloqueio precede a decisão do dependente e informa IDs diretos ainda não resolvidos. Para decomposição ambígua retornar um item com `id='pedido'`, `estado='clarificacao_decomposicao'` e o esclarecimento como conteúdo.

- [ ] Escrever testes: resultado autorizado e recusa causal independentes aparecem separadamente; resultado ausente permanece `aguardando_resultado`; dependências em cadeia propagam `bloqueado`; componente independente continua disponível; resultado para recusa, ID desconhecido ou texto vazio é rejeitado; pedido ambíguo retorna apenas esclarecimento. Assegurar que nenhum teste invoca executor ou rede.
- [ ] Rodar `uv run pytest tests/test_resolucao_mista.py -q`; esperado falha pela ausência do módulo.
- [ ] Implementar `resolver_pedido` como função pura; não gerar linguagem causal nem invocar executor. O contrato de resultados fornecidos é uma pré-condição do chamador, não autenticação de autorização.
- [ ] Rodar `uv run pytest tests/test_pedidos_mistos.py tests/test_resolucao_mista.py -q` e `uv run ruff check experiments/dataset_analitico/pedidos_mistos.py experiments/dataset_analitico/resolucao_mista.py tests/test_pedidos_mistos.py tests/test_resolucao_mista.py`; esperado testes aprovados e Ruff sem erros.
- [ ] Commit seletivo: `feat(nlu): resolve dependências e apresenta resultados parciais`.

### Task 3: Protocolo de avaliação e integração futura

**Files:** criar `docs/superpowers/specs/2026-11-10-pedidos-mistos-protocolo-avaliacao.md`.

**Interfaces:** consome os modelos e estados das Tasks 1–2; produz proposta documental, não corpus nem métricas observadas.

- [ ] Documentar separadamente critérios de decomposição fiel, decisão por componente, arestas de dependência, estados de bloqueio e apresentação de limitações; incluir falhas por omissão, componente inventado e causalidade sugerida indevidamente.
- [ ] Exigir anotação independente por revisor distinto, adjudicação de desacordos, isolamento semântico e autorização de protocolo antes de produzir corpus confirmatório; sem responsáveis identificados, registrar pendência.
- [ ] Documentar que os testes artificiais deste plano não são benchmark e que o dimensionamento de recall de decisões isoladas não garante precisão para dependências nem para o pedido completo. Deixar população, amostragem, tamanho, métricas e integração de produção sujeitos a aprovação posterior.
- [ ] Rodar `uv run pytest -q` e registrar resultados reais, inclusive falhas ou `xfail`; executar Ruff nos quatro arquivos Python novos. A suíte pode ler partições em seus testes existentes: se isso violar a separação operacional definida para a sessão, não rodá-la e informar explicitamente a limitação.
- [ ] Commit seletivo: `docs(nlu): propõe avaliação de pedidos mistos`.

## Handoff

Este plano não implementa decomposição automática, acesso a banco ou apresentação em produto. Essas integrações requerem desenho e autorização próprios; os componentes são fornecidos ao contrato experimental por um chamador. Antes de executar, revisar este plano e escolher Native ou execução delegada.
