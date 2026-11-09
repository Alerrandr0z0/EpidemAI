# Benchmark de Arquiteturas Analíticas — Plano de Implementação

> **Para execução por agentes:** usar a skill `executing-plans` para executar este plano tarefa a tarefa. As etapas usam caixas de seleção para acompanhamento. Delegação só ocorrerá se o usuário a autorizar.

**Objetivo:** produzir uma comparação reproduzível entre interpretações analíticas candidatas, com evidência suficiente para selecionar uma arquitetura ou declarar o resultado inconclusivo.

**Arquitetura:** um protocolo de benchmark isolado da aplicação recebe casos anotados, executa adaptadores independentes e compara decisões e representações semânticas. A referência atual e as três famílias candidatas são avaliadas no mesmo conjunto reservado; execução controlada em dados sintéticos complementa, mas não substitui, a comparação semântica.

**Tecnologias:** Python >= 3.12, Pydantic 2, pytest, PyTorch e infraestrutura de modelos já disponível; dependências adicionais somente quando necessárias para uma candidata aprovada.

**Especificação:** direção e requisitos fornecidos pelo usuário na conversa de 08-11-2026, incluindo as três candidatas A/B/C e a política de esclarecimento; ainda não existe documento de design independente. O design estrutural de 05-11-2026 é contexto histórico, não especificação vinculante deste experimento.

## Restrições globais

- Nenhum modelo, arquitetura ou reaproveitamento do legado é declarado vencedor antes da avaliação.
- Erro semântico entre respostas executadas tem prioridade sobre cobertura; ambiguidade relevante requer esclarecimento, não suposição silenciosa.
- O benchmark não altera o caminho de produção, não faz merge da branch e não remove módulos.
- A referência atual não recebe tratamento privilegiado; adaptações que não puderem representar um caso devem registrar essa limitação.
- Dados reais só entram com autorização, revisão de privacidade e armazenamento apropriado; dados sintéticos não são evidência de representatividade real.
- `suprimir_territorial` atualmente tem default `False`; não presumir proteção territorial automática nem definir uma política de privacidade a partir deste experimento.
- Conjuntos de teste reservados não são usados para treinamento, seleção de prompts, ajustes de limiar ou escolha de modelos. Ajustes usam somente treino e desenvolvimento.
- Não publicar perguntas, saídas, caminhos, hashes de dados sensíveis ou resultados identificáveis sem revisão apropriada. Testes automatizados usam apenas dados sintéticos.
- A comparação usa o mesmo contrato, casos, hardware e protocolo de inferência quando viável; registrar diferenças inevitáveis e não atribuir efeitos de orçamento desigual apenas à arquitetura.
- Limiares de aceitação, tamanho amostral, orçamento, hardware real, seleção de modelos e disponibilidade de anotações humanas não foram fornecidos. São portas explícitas de decisão, não valores inventados.

## Foco de revisão

1. Pergunta ambígua com `QuerySpec` válido: não contar execução como acerto; testar decisão de clarificação.
2. Famílias de paráfrases e follow-ups relacionados: impedir sua distribuição entre treino, desenvolvimento e teste.
3. Modelo que retorna JSON inválido, campo desconhecido ou excede tempo: registrar falha sem excluir o caso do denominador.
4. Preditor que nunca executa: risco seletivo fica indefinido, não zero; informar cobertura zero e contagens.
5. Resultado numérico coincidente para consultas distintas: igualdade de resultado não implica equivalência semântica.

## Escopo e portas de decisão

Este plano cobre **o experimento e a decisão**, não a construção completa da arquitetura de produção. Contratos, executor, auditoria protegida e reorganização definitivos terão plano próprio após o benchmark. O artefato deste plano é um relatório de decisão, não uma promessa de implantação.

**Porta 1 — antes de congelar o teste:** obter confirmação do responsável de domínio sobre catálogo e rótulos; disponibilidade e autorização de dados; hardware, orçamento, política de acesso aos modelos e critérios de risco/cobertura/latência. Registrar explicitamente o que não está disponível. Se não houver especialistas ou dados representativos, executar apenas estudo exploratório e impedir conclusão de adequação para produção.

**Porta 2 — antes de treinar ou ajustar:** registrar modelos e revisões concretos, fontes e licenças, custos, orçamento de treinamento e inferência, protocolo de seleção no desenvolvimento, sementes e critérios de parada. Se uma família não puder ser executada, informar o motivo e não declará-la derrotada.

**Porta 3 — antes de revelar o teste:** congelar dados, parâmetros, código, política seletiva e manifestos; um responsável independente do ajuste deve controlar o teste. Se a mesma pessoa precisar operar tudo, isolar e lacrar o teste, registrar acesso e limitar a conclusão por esse risco.

**Porta 4 — decisão:** comparar resultados com os critérios aprovados e incerteza estatística; se os critérios não existirem, os dados forem insuficientes ou nenhuma candidata os atender, o resultado é inconclusivo ou nenhuma aprovada, não uma escolha forçada.

## Mapa de arquivos

- Criar `experiments/analitico/__init__.py`: pacote isolado do benchmark.
- Criar `experiments/analitico/contratos.py`: modelos de casos, decisões e consulta semântica normalizada do experimento.
- Criar `experiments/analitico/dados.py`: validação de anotações e separação por família.
- Criar `experiments/analitico/avaliacao.py`: métricas, contagens e intervalos.
- Criar `experiments/analitico/execucao.py`: protocolo de adaptadores, execução e falhas.
- Criar `experiments/analitico/referencia.py`: adaptação explícita do resolvedor atual.
- Criar `experiments/analitico/relatorio.py`: manifesto, resultados agregados e relatórios sanitizados.
- Criar `experiments/analitico/cli.py`: comandos reproduzíveis para validar e avaliar.
- Criar `tests/test_benchmark_analitico.py`: testes sintéticos de contrato, isolamento, métricas e falhas.
- Criar `data/benchmark_analitico/exemplo_sintetico.jsonl`: exemplos mínimos fictícios usados apenas pelos testes e documentação, nunca como teste final.
- Criar `docs/benchmark-analitico.md`: protocolo de anotação, decisões aprovadas, instruções e limitações.
- Criar `docs/resultados/benchmark-analitico.md`: relatório final somente após as portas e medições; sem perguntas sensíveis.
- Criar adaptadores de candidatas em `experiments/analitico/candidatas/` após a Porta 2; cada família terá seu próprio módulo e testes. Não modificar `src/epidemai` para acomodar o benchmark.

## Tarefa 1: contrato e corpus validável

**Arquivos:** `experiments/analitico/__init__.py`, `experiments/analitico/contratos.py`, `experiments/analitico/dados.py`, `tests/test_benchmark_analitico.py`, `data/benchmark_analitico/exemplo_sintetico.jsonl`, `docs/benchmark-analitico.md`.

**Interfaces:** produzir `Caso`, `Consulta`, `Decisao`, `validar_casos(casos: list[Caso]) -> None` e `verificar_separacao(casos: list[Caso]) -> None`. `Caso` contém `id`, `familia_id`, `particao` (`treino`, `desenvolvimento`, `teste`), `pergunta`, `contexto` como lista ordenada de turnos, `categoria`, `decisao_esperada` e zero ou mais consultas aceitáveis. `Decisao` contém `tipo` (`executar`, `clarificar`, `fora_escopo`, `nao_respondível`, `falha`), consultas candidatas e motivo. `Consulta` representa explicitamente escopo, medida, população, tempo, filtros, dimensões, relações, ordenação e limite; usar valores JSON tipados e campos fechados, não SQL. Documentar significados e valores permitidos antes da anotação; não presumir que o `QuerySpec` atual cubra todo o domínio.

- [ ] **1.1 — Caracterizar a fonte:** examinar `data/perguntas_ouro_dados.json`, `src/epidemai/query_spec.py`, `src/epidemai/registro_campos.py` e testes correlatos. Documentar número de exemplos por categoria, lacunas e diferenças entre o contrato atual e o contrato de benchmark. Resultados esperados históricos dependem do snapshot e não são automaticamente verdade de referência.
- [ ] **1.2 — Escrever testes que falham:** verificar que uma decisão `executar` sem consulta aceitável é rejeitada; que `clarificar` pode representar duas alternativas; que campo desconhecido é rejeitado; e que a mesma `familia_id` em `treino` e `teste` dispara erro. Usar somente exemplos fictícios.
- [ ] **1.3 — Executar:** `uv run pytest tests/test_benchmark_analitico.py -q`; esperado: falha porque os módulos ainda não existem.
- [ ] **1.4 — Implementar os modelos e validações:** impedir IDs duplicados e contaminação por família; manter alternativas semanticamente aceitáveis explícitas. Adicionar amostras sintéticas com execução, clarificação e fora de escopo.
- [ ] **1.5 — Verificar:** `uv run pytest tests/test_benchmark_analitico.py -q`; esperado: todos os testes da tarefa passam.
- [ ] **1.6 — Documentar:** especificar no protocolo anotação de negação, ordenação, população, denominador, período, território, contexto, incerteza e motivos de não resposta; registrar conflitos para adjudicação por especialista.

## Tarefa 2: métricas e avaliação seletiva

**Arquivos:** `experiments/analitico/avaliacao.py`, `tests/test_benchmark_analitico.py`.

**Interfaces:** produzir `avaliar_caso(caso: Caso, decisao: Decisao) -> dict[str, object]` e `agregar(resultados: list[dict[str, object]], *, semente: int, reamostragens: int) -> dict[str, object]`.

- [ ] **2.1 — Escrever testes que falham:** uma execução com filtro ou ordenação invertidos é erro semântico; uma execução para caso cuja resposta esperada é clarificar é erro; entre duas consultas aceitáveis qualquer uma corresponde; zero execuções produz cobertura `0.0` e risco `None`; falha e saída inválida continuam no total; consultas distintas com mesmo resultado numérico não passam por equivalência.
- [ ] **2.2 — Executar:** `uv run pytest tests/test_benchmark_analitico.py -q`; esperado: falhas por funções ausentes.
- [ ] **2.3 — Implementar:** comparar consultas por normalização documentada que preserve operadores, negação, ordenação e relações; reportar decisão correta, consulta correta, execução semanticamente errada, risco entre executadas, cobertura e contagens por categoria. Incluir matriz de confusão e métricas de clarificação e de recusa, sem combinar categorias indevidamente.
- [ ] **2.4 — Acrescentar incerteza:** calcular intervalo binomial de Wilson para risco entre executadas e cobertura; calcular diferenças pareadas por reamostragem de famílias, com semente fixa, para comparações entre candidatas. Registrar tamanhos por categoria e avisar quando os números forem insuficientes. Não tratar zero erros como prova de risco zero.
- [ ] **2.5 — Verificar:** `uv run pytest tests/test_benchmark_analitico.py -q`; esperado: todos os testes passam, incluindo repetibilidade com a mesma semente e amostras vazias.

## Tarefa 3: execução, falhas e referência

**Arquivos:** `experiments/analitico/execucao.py`, `experiments/analitico/referencia.py`, `experiments/analitico/relatorio.py`, `experiments/analitico/cli.py`, `tests/test_benchmark_analitico.py`.

**Interfaces:** definir `Interpretador.interpretar(pergunta: str, contexto: list[str]) -> Decisao`; produzir `executar_casos(interpretador: Interpretador, casos: list[Caso], *, timeout_s: float) -> list[dict[str, object]]` e `InterpretadorReferencia.interpretar(...)`. O runner registra ID, decisão, erro sanitizado, tempo e versão; não grava a pergunta por padrão.

- [ ] **3.1 — Escrever testes que falham:** adaptadores fictícios que retornam decisão válida, JSON inválido, lançam exceção e excedem timeout geram exatamente um resultado por caso, sem abortar a rodada. Testar que um processo travado é terminado e que o relatório não inclui pergunta ou contexto.
- [ ] **3.2 — Executar:** `uv run pytest tests/test_benchmark_analitico.py -q`; esperado: falhas por interfaces ausentes.
- [ ] **3.3 — Implementar o runner:** isolar inferência em processo controlado para timeout efetivo, registrar falhas como `falha` e contabilizá-las; definir inicialização, aquecimento, repetição, cache e concorrência no manifesto. Medir p50/p95, inicialização a frio, memória máxima de processo e tempo fim a fim; registrar separadamente memória de acelerador quando aplicável. Não comparar tempos sob configurações diferentes sem explicitá-las.
- [ ] **3.4 — Implementar a referência:** chamar `resolver_consulta_analitica` por adaptador; converter seu `QuerySpec` somente onde houver correspondência explícita no contrato e registrar impossibilidade de representação como falha, nunca preencher sem evidência. O resolvedor não aceita contexto: registrar follow-ups como limitação e não simular suporte.
- [ ] **3.5 — Implementar CLI:** `python -m experiments.analitico.cli validar ARQUIVO` valida dados e famílias; `python -m experiments.analitico.cli avaliar ARQUIVO --adaptador referencia --saida DIRETORIO` gera manifesto e agregados. O comando deve recusar escrita sobre resultados existentes, sem sobrescrevê-los.
- [ ] **3.6 — Verificar:** `uv run pytest tests/test_benchmark_analitico.py -q` e `uv run python -m experiments.analitico.cli validar data/benchmark_analitico/exemplo_sintetico.jsonl`; esperado: testes passam e validação termina com código zero.

## Tarefa 4: dados, anotação e congelamento

**Arquivos:** `docs/benchmark-analitico.md`; corpus real e manifestos em armazenamento aprovado, fora do Git se houver sensibilidade.

**Interfaces:** produzir arquivos JSONL compatíveis com `Caso` e manifesto de versões, procedência, consentimento/autorização, famílias, proporções e adjudicação. Dados antigos são candidatos à revisão, não gabarito automático.

- [ ] **4.1 — Cumprir Porta 1:** registrar responsáveis e critérios aprovados antes do acesso ao teste. Solicitar perguntas reais autorizadas se existirem; se não houver, registrar ausência e limitação de validade externa.
- [ ] **4.2 — Anotar:** incluir casos respondíveis, ambíguos, não respondíveis e fora de escopo; cobrir contexto, negação, comparação, período, denominadores, população, território e paráfrases. Pelo menos dois revisores qualificados devem anotar independentemente o conjunto reservado; registrar divergências e adjudicação. Se isso não for possível, classificar o estudo como exploratório.
- [ ] **4.3 — Separar e validar:** agrupar paráfrases, conversas e variações próximas na mesma família; inspecionar também duplicações semânticas entre famílias. Definir tamanhos segundo critérios e riscos aprovados, com análise de precisão estatística; registrar categorias insuficientes.
- [ ] **4.4 — Congelar:** salvar versões e hashes apenas em manifesto com acesso apropriado; registrar o snapshot da base quando houver resultados esperados. Não expor hash de dados sensíveis publicamente por padrão.
- [ ] **4.5 — Verificar:** executar o comando `validar` para cada partição e para o corpus combinado; esperado: código zero e nenhuma família em múltiplas partições.

## Tarefa 5: candidatas e avaliação controlada

**Arquivos:** `experiments/analitico/candidatas/`, testes correspondentes em `tests/`, `docs/benchmark-analitico.md`.

**Interfaces:** cada adaptador implementa `Interpretador`; manifesto identifica arquitetura, modelo e revisão, dados de treino, configuração, dependências, prompt quando houver, sementes e política de decisão.

- [ ] **5.1 — Cumprir Porta 2:** selecionar e registrar implementações concretas e seus recursos antes de acessar o teste. A: encoder com cabeças conjuntas; B: encoder com componentes estruturados para operações, campos e relações; C: modelo generativo de saída estruturada, sem SQL livre. Escolher candidatos de modelos mediante disponibilidade, licença, privacidade e orçamento; nenhuma família é considerada representada por um stub.
- [ ] **5.2 — Para cada família viável:** escrever primeiro testes de contrato com fakes para saída válida, ambígua, inválida e timeout; executar e observar falha; implementar adaptador, treinamento ou configuração necessários; repetir testes até passarem. Documentar como a representação suporta ou deixa de suportar negação, relações e contexto.
- [ ] **5.3 — Ajustar apenas em treino/desenvolvimento:** registrar orçamento, sementes, hiperparâmetros, exemplos de prompt, seleção e calibração de cada candidata. Limiares de incerteza são escolhidos no desenvolvimento; apresentar curva risco-cobertura, não apenas um limiar.
- [ ] **5.4 — Verificar equidade:** executar a mesma suíte sintética para todos os adaptadores e a referência. Registrar diferenças de dados, compute de treinamento e inferência, número de tentativas e intervenções humanas; igualdade de hardware não significa igualdade de custo total.
- [ ] **5.5 — Cumprir Porta 3:** congelar versões e parâmetros antes de executar uma única avaliação final no teste; registrar desvios e não reutilizar o teste para novo ajuste.

## Tarefa 6: avaliação final e decisão

**Arquivos:** `docs/resultados/benchmark-analitico.md`, testes de relatório em `tests/test_benchmark_analitico.py`.

**Interfaces:** relatório consolidado contendo manifestos, contagens, métricas e intervalos por candidata e categoria, diferenças pareadas, custos, latência, memória, limitações e decisão.

- [ ] **6.1 — Testar relatório:** verificar que falhas entram no denominador, relatórios não incluem texto sensível e resultados ausentes aparecem como `não medido`, não zero; rodar testes e observar falha antes de completar a implementação.
- [ ] **6.2 — Executar teste reservado:** nas condições congeladas, registrar todas as decisões, inclusive falhas; medir latência com aquecimento e a frio, memória, variação entre execuções e risco-cobertura. Usar múltiplas sementes quando o orçamento aprovado permitir e informar quando não permitir.
- [ ] **6.3 — Verificar execução semântica:** para consultas executáveis, comparar contrato previsto com as alternativas anotadas; executar também casos em fixtures sintéticas conhecidas e comparar resultados. A execução não substitui revisão semântica, pois consultas distintas podem coincidir em uma base.
- [ ] **6.4 — Revisar erros:** amostrar e classificar erros por negação, ordenação, população, denominador, tempo, território, contexto, ambiguidade, saída inválida e outros; documentar reprodutibilidade e auditabilidade sem publicar dados identificáveis.
- [ ] **6.5 — Aplicar Porta 4:** apresentar aprovada, nenhuma aprovada ou inconclusivo; justificar com critérios previamente aceitos, incerteza, cobertura, latência e limitações. Não declarar vencedora uma família não executada nem extrapolar de dados sintéticos para uso real.
- [ ] **6.6 — Verificar:** `uv run pytest tests/test_benchmark_analitico.py -q` e `uv run ruff check experiments/analitico tests/test_benchmark_analitico.py`; esperado: testes e lint passam. Conferir manualmente o relatório e o manifesto contra as quatro portas.

## Entrega e próximo projeto

Revisar o relatório com responsáveis de domínio e pelo produto. Somente após essa revisão elaborar design e plano separados para integração, validação de privacidade e supressão, auditoria protegida, implantação local e eventual remoção de módulos substituídos. Commits, caso desejados, devem ser feitos por tarefa com arquivos explicitamente selecionados, sem incluir dados sensíveis ou alterações alheias.
