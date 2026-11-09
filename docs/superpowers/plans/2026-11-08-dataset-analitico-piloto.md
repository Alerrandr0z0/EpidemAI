# Dataset analítico piloto — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox syntax for tracking. Subagentes somente se o usuário escolher delegação.

**Goal:** construir 60 unidades documentadas para um piloto de fine-tuning de interpretação analítica, com partições por famílias e revisão explicitamente qualificada.

**Architecture:** corpus mestre JSONL independente de modelo, fundamentado em evidências extraídas por seções dos PDFs. Ferramentas isoladas validam contratos, referências e partições; dados pendentes permanecem em quarentena e não são tratados como prontos para treinamento.

**Tech Stack:** Python >=3.12, Pydantic 2, pytest, `pdftotext -layout`; leitura visual de tabelas quando necessário, sem dependências novas por padrão.

**Spec:** `docs/superpowers/specs/2026-11-08-dataset-analitico-piloto-design.md`, atualizado para 60 unidades em 09-11-2026 e leitura segmentada conforme aprovação na conversa.

**Emenda de tamanho e execução:** usuário reduziu o total de 180 para 60 e autorizou prosseguir. Task 5 passa a adicionar somente 30 unidades, priorizando cenários distintos, AND/OR/NOT, limites etários e cinco conversas. Quotas iguais por categoria deixam de ser requisito. A revisão documental dos exemplos sem conflito será explícita, por agente e com autoria/método; não é liberação automática de toda a versão. Seis casos com pendências substantivas podem continuar em quarentena. A aprovação não autoriza treinamento, escolha de modelo ou publicação externa.

**Resolução final autorizada em 09-11-2026:** usuário pediu resolver os seis casos, não apenas conservá-los em quarentena. Calendário SINAN 2023 foi lido na fonte oficial; o intervalo de 015 foi reescrito explicitamente. Os demais casos foram conferidos por incompatibilidade de universo/denominador ou escopo descritivo, sem exigir implementação clínica para validar NLU. Resultado documentado em `data/dataset_analitico/v0/RESOLUCAO-PENDENCIAS.md`:60aprovados documentalmente por agente,35/13/12,zeroquarentena. Próxima entrega de implementação de modelos continua fora do plano do dataset.

**Emenda após revisão, autorizada pelo usuário:** correções usam contrato `0.2.0` e política `sivep_nlu_piloto_02`, descritos no README do corpus. Substituir denominador textual por coortes tipadas; contexto por histórico bruto com proveniência; validar domínios/datas e famílias por cenário. Disponibilidade de snapshot não é gate universal de aprovação do alvo NLU: só alegações de ausência local exigem comprovação local. Isso não autoriza execução. Preservar quarentena de exemplos ainda não conferidos; correções não autorizam expansão nem promoção automática.

## Global Constraints

- 60 unidades, seis categorias presentes sem quota rígida; pelo menos cinco conversas com follow-ups.
- Prioridade: fine-tuning da interpretação, não respostas clínicas ou resultados numéricos inventados.
- Nenhuma alteração no caminho da aplicação, treinamento ou seleção de modelo nesta entrega.
- Não carregar PDFs completos conjuntamente no contexto; preservar seções, notas e tabelas e citar páginas PDF indexadas a partir de 1.
- Não usar `data/schema_sivep.json` como fonte definitiva de campos ou códigos.
- Não confundir campo documental, disponibilidade na base e suporte atual da aplicação.
- Aproximadamente 60/20/20 por famílias; conversas, paráfrases e cenários derivados ficam na mesma partição.
- Sem dados individuais ou identificadores pessoais; conjunto explicitamente documental e sintético, não amostra observacional de usuários.
- Apenas exemplos conferidos documentalmente e sem pendências entram na versão experimental liberada. Não atribuir revisão especializada inexistente.
- Exports específicos para arquiteturas e treinamento são entregas posteriores.

## Review Focus

1. Tabela cortada ou coluna desalinhada: evidência fica pendente e bloqueia liberação do exemplo.
2. Campo existe no PDF mas não no snapshot: disponibilidade é registrada separadamente e não presumida.
3. Negação, ordenação e denominadores: não perder operadores na anotação semântica.
4. Conversa e paráfrases em partições diferentes: validação rejeita vazamento.
5. Pergunta ambígua ou pendente: não exportar consulta única ou rascunho como alvo aprovado.

## Estrutura de arquivos

- `experiments/dataset_analitico/__init__.py`: pacote isolado.
- `experiments/dataset_analitico/contratos.py`: contratos Pydantic do corpus.
- `experiments/dataset_analitico/validacao.py`: integridade, referências e isolamento.
- `experiments/dataset_analitico/particoes.py`: seleção de exemplos liberáveis e gravação das partições.
- `experiments/dataset_analitico/cli.py`: validar e materializar corpus.
- `tests/test_dataset_analitico.py`: testes sintéticos, independentes dos PDFs.
- `data/dataset_analitico/v0/fontes.json`: inventário de fontes e páginas.
- `data/dataset_analitico/v0/evidencias.jsonl`: evidências documentais curtas e verificáveis.
- `data/dataset_analitico/v0/familias.jsonl`: cenários e partições atribuídas antes das paráfrases.
- `data/dataset_analitico/v0/candidatos.jsonl`: as 60 unidades e suas revisões, incluindo pendentes.
- `data/dataset_analitico/v0/{treino,desenvolvimento,teste,quarentena}.jsonl`: saídas derivadas, nunca editadas manualmente.
- `data/dataset_analitico/v0/README.md`: ficha, protocolo de anotação, limitações e contagens.

Extrações integrais e imagens temporárias ficam em `/tmp/opencode/dataset-analitico/`, não no Git. Evidências persistentes são trechos curtos, com referências exatas; conferir condições de redistribuição antes de publicar o corpus.

### Task 1: inventário e evidências documentais

**Files:** criar `fontes.json`, `evidencias.jsonl` e `README.md` nos caminhos acima.

**Interfaces:** `fontes.json` contém objetos com `id`, `arquivo`, `sha256`, `titulo`, `edicao`, `paginas_pdf`, `secoes_relevantes` e `condicoes_uso`. Evidências têm `id`, `fonte_id`, `pagina_inicio`, `pagina_fim`, `secao`, `trecho`, `conceito`, `conferencia` (`pendente` ou `conferida`), `metodo` (`texto` ou `visual`) e `observacao`.

- [ ] **1.1:** conferir os cinco PDFs em `docs/`, ferramentas disponíveis, metadados, sumários e condições de uso. Registrar valores observados; desconhecidos permanecem explícitos.
- [ ] **1.2:** extrair texto paginado com `pdftotext -layout` preservando separadores de página; ler primeiro sumários, depois seções respiratórias e campos relevantes. Registrar blocos por limites semânticos, incluindo notas e tabelas adjacentes; não copiar o documento inteiro para o contexto.
- [ ] **1.3:** montar evidências sobre datas, território, idade/unidade, classificação, evolução e denominadores usados no piloto. Verificar visualmente tabelas ambíguas; sem ferramenta ou legibilidade suficiente, manter pendente em vez de inferir códigos.
- [ ] **1.4:** conferir cada referência no PDF original e registrar edição/página. Diferenciar conceito definido no guia de variável registrada no dicionário; divergências entre versões ficam pendentes.
- [ ] **1.5:** revisar manualmente todas as evidências usadas no primeiro lote de exemplos; nenhuma página ou código pode ser inventado. Registrar revisão feita por agente como documental, não especializada.

### Task 2: contrato de anotação e validador

**Files:** criar `__init__.py`, `contratos.py`, `validacao.py`, `tests/test_dataset_analitico.py`; complementar `README.md`.

**Interfaces:** `Exemplo`, `Familia`, `Evidencia`, `Fonte`; `validar_corpus(exemplos: list[Exemplo], familias: list[Familia], evidencias: list[Evidencia], fontes: list[Fonte]) -> None`.

Definir modelos fechados (`extra='forbid'`). `Familia`: `id`, `cenario`, `particao` (`treino`, `desenvolvimento`, `teste`). `Exemplo`: `id`, `familia_id`, `conversa_id` opcional, `turno` opcional, `pergunta`, `contexto` (lista ordenada de textos), `categoria`, `origem` (`documental_sintetica`), `evidencia_ids`, `decisao`, `interpretacao`, `alternativas`, `esclarecimento`, `motivo`, `spans`, `disponibilidade`, `revisao`, `pendencias`. Categorias: `contagem_filtros`, `estratificacao_ordenacao`, `tempo_comparacao`, `proporcoes_denominadores`, `ambiguidades`, `limites_escopo`.

`Interpretacao` é estrutura fechada com escopo, métrica, população, árvore lógica de filtros, eixo/período temporal, agrupamentos, ordenação, limite e denominador. Filtro atômico: campo, operador (`eq`, `ne`, `in`, `not_in`, `gt`, `ge`, `lt`, `le`, `between`, `is_null`, `not_null`), valor JSON e unidade opcional; grupos usam `and`, `or`, `not`. Valores exatos dos campos e métricas ficam em catálogo documental no README antes da anotação em escala; o validador rejeita referências fora desse catálogo. Não tratar esse contrato experimental como substituto de `QuerySpec`.

`disponibilidade` contém estado (`verificada`, `nao_verificada`, `indisponivel`) e referência da verificação; aplicação legada não determina esse estado. `revisao`: `rascunho`, `conferido_documentalmente`, `adjudicado_especialista`, com responsável e método. Spans usam índices Python de caracteres, fim exclusivo, texto e campo semântico; spans locais referem-se à pergunta atual, e valores herdados são identificados pelo contexto, não por spans fabricados.

- [ ] **2.1 — Escrever testes:** `test_rejeita_fonte_inexistente`, `test_rejeita_pagina_fora_do_pdf`, `test_rejeita_span_incorreto`, `test_preserva_negacao_ordenacao_denominador`, `test_clarificacao_exige_lacuna_ou_alternativas`, `test_disponibilidade_nao_deriva_do_dicionario`. Assertar exceção para referências inválidas; assertar preservação exata de `not`, `asc`/`desc` e denominador após serialização.
- [ ] **2.2 — Rodar:** `uv run pytest tests/test_dataset_analitico.py -q`; esperado: falha por módulos ausentes.
- [ ] **2.3 — Implementar:** modelos e `validar_corpus`; exigir interpretação em `executar`, esclarecimento e lacuna/alternativas em `clarificar`, motivo em recusas. Rejeitar duplicatas e campos desconhecidos; disponibilidade incerta permite armazenamento, não liberação.
- [ ] **2.4 — Verificar:** repetir o comando; esperado: todos os testes da tarefa passam.
- [ ] **2.5 — Commit da tarefa:** selecionar explicitamente ferramentas, testes e documentação; não incluir arquivos alheios ou PDFs temporários.

### Task 3: famílias e primeiro lote de 30 unidades

**Files:** criar `familias.jsonl`, `candidatos.jsonl`; atualizar evidências e README.

**Interfaces:** arquivos conforme Task 2; cada exemplo pertence a exatamente uma família. Atribuição de partição fica somente na família, evitando versões conflitantes.

- [ ] **3.1:** definir cenários antes de variantes linguísticas e atribuir partições por famílias aproximadamente 60/20/20. Manter conversas inteiras juntas. Reservar cenários de teste sem usá-los como exemplos para criar treino; registrar que seus autores os conhecem e que o teste final deverá ser independente.
- [ ] **3.2:** anotar primeiro 30 unidades, cinco por categoria; incluir uma conversa completa, ambiguidade temporal, distinção territorial, negação e denominador explícito. Cada unidade precisa de evidência e justificativa curta, sem raciocínio interno como alvo de treino.
- [ ] **3.3:** conferir pergunta versus interpretação versus fonte, termo por termo. Disponibilidade de base requer referência verificável a schema/snapshot autorizado; se inexistente, marcar `nao_verificada`, sem buscar dados individuais.
- [ ] **3.4:** rodar `validar_corpus` sobre o lote e revisar manualmente tabelas e ambiguidades. Corrigir o contrato antes de ampliar; não transformar ausência de dados em certeza por inferência.
- [x] **3.5:** revisão do primeiro lote realizada e correções autorizadas; usuário aprovou prosseguir para total 60, adicionando 30.

### Task 4: partições e quarentena reproduzíveis

**Files:** criar `particoes.py`, `cli.py`; atualizar `tests/test_dataset_analitico.py`.

**Interfaces:** `particionar(exemplos: list[Exemplo], familias: list[Familia], evidencias: list[Evidencia]) -> dict[str, list[Exemplo]]`; `main() -> None`. Partições liberadas usam apenas revisões documentais/especializadas, sem pendências, com evidências conferidas. Conforme emenda autorizada, aprovação do alvo NLU não exige snapshot para `executar`; alegação `ausencia_local` exige estado `indisponivel` referenciado. Outros motivos não são tratados automaticamente como ausência local.

- [ ] **4.1 — Escrever testes:** `test_conversa_nao_cruza_particoes` rejeita conversa associada a famílias de partições diferentes; `test_rascunho_e_evidencia_pendente_em_quarentena` exige exclusão do treino; `test_execucao_sem_disponibilidade_em_quarentena`; `test_particao_deterministica` exige resultado idêntico; `test_clarificacao_nao_vira_consulta_unica` exige preservar alternativas e pergunta de esclarecimento.
- [ ] **4.2 — Rodar:** `uv run pytest tests/test_dataset_analitico.py -q`; esperado: falha por interfaces ausentes.
- [ ] **4.3 — Implementar:** validar integridade antes de particionar; rejeitar IDs duplicados e texto idêntico cruzando famílias/partições. Auditoria manual adicional cobre duplicação semântica, que igualdade textual não detecta. Preservar candidatos intactos, ordenar saídas por ID e não sobrescrever destino existente sem opção explícita.
- [ ] **4.4 — Implementar CLI:** `uv run python -m experiments.dataset_analitico.cli validar data/dataset_analitico/v0` e `... materializar data/dataset_analitico/v0 --saida /tmp/opencode/dataset-analitico/release-v0`; gerar quatro partições e relatório de contagens/motivos. Não executar treinamento.
- [ ] **4.5 — Verificar:** testes passam; validação do primeiro lote termina com código zero; materialização informa tanto liberados quanto quarentena, sem contar pendentes como prontos.
- [ ] **4.6 — Commit da tarefa:** selecionar apenas arquivos desta ferramenta e seus testes.

### Task 5: expansão, revisão e ficha da versão de 60

**Files:** completar arquivos de dados e README; adicionar teste de integridade do corpus em `tests/test_dataset_analitico.py`.

**Interfaces:** mesmos contratos, sem mudanças silenciosas; qualquer mudança exige versionamento e atualização de testes/lote anterior.

- [ ] **5.1:** após aprovação do lote, elaborar somente mais 30 unidades. Buscar cenários e composições distintas antes de paráfrases superficiais; cobrir seis categorias e pelo menos cinco conversas no total, sem impor equilíbrio artificial.
- [ ] **5.2:** para cada lote, conferir todas as anotações contra fontes originais e registrar responsável/método/pendências. Solicitar especialista para conflitos epidemiológicos; não inventar aprovação nem bloquear o armazenamento honesto de candidatos pendentes.
- [ ] **5.3 — Escrever teste de aceite:** exigir `len(exemplos) == 60`, seis categorias presentes, pelo menos cinco conversas, operadores relacionais/logicos corretos e pendências fora das partições liberadas. Rodar antes da expansão e observar falha de contagem e revisão.
- [ ] **5.4:** executar a validação sobre as 60 unidades; materializar release e quarentena. Copiar apenas resultados verificados para os caminhos versionados; registrar contagem total, liberados, pendentes e distribuição por família/partição. Nunca preencher quota com rótulo incerto oculto.
- [ ] **5.5:** completar ficha com fontes/versões, origem sintética, catálogo semântico, protocolo de anotação, revisões realmente realizadas, condições de uso, ausência de representatividade comprovada, riscos de contaminação conhecidos e necessidade de teste final independente. Explicar que somente uma fração dos 60 é treino, e que não há demonstração de suficiência para fine-tuning.
- [ ] **5.6 — Verificação final:** `uv run pytest tests/test_dataset_analitico.py -q`; `uv run ruff check experiments/dataset_analitico tests/test_dataset_analitico.py`; comando `validar` da Task 4. Esperado: todos passam e relatório distingue inequivocamente candidatos de exemplos liberados. Inspecionar manualmente exemplos de cada categoria e todos os casos de denominadores/negação/ambiguidade.
- [ ] **5.7 — Commit da tarefa:** selecionar arquivos do dataset e testes; não commitar extrações integrais, imagens temporárias ou alterações alheias.

## Handoff

Revisar este plano antes de executar. Recomenda-se execução nativa para manter consistência do catálogo e das evidências entre lotes; revisão por especialista continua sendo uma atividade distinta da revisão de código. O ponto de controle obrigatório após 30 unidades evita multiplicar problemas de anotação para todo o corpus. Exports por arquitetura e experiências de fine-tuning terão plano posterior baseado no piloto revisado.
