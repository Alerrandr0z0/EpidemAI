# Exportadores NLU — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox syntax for tracking. Execução nativa preservada da escolha do usuário; revisão independente ao final conforme a skill, não implementadores por tarefa.

**Goal:** gerar projeções de treinamento reproduzíveis das candidatas A/B/C a partir do piloto de 60 exemplos, sem vazamento de gabarito nem perda semântica silenciosa.

**Architecture:** uma entrada comum e um alvo semântico por lista permitida alimentam três projeções offline. Generativo e componentes possuem round-trip exato; BIO é supervisão parcial, com máscaras e relatório de limitações. A CLI valida release/mestre, preserva partições e produz hashes de origem/saída.

**Tech Stack:** Python >=3.12, Pydantic 2 existente, stdlib (`json`, `hashlib`, `re`, `pathlib`, `argparse`), pytest e Ruff. Sem bibliotecas/modelos novos.

**Spec:** `docs/superpowers/specs/2026-11-09-exportadores-nlu-design.md`, registro do desenho aprovado na conversa. Corpus e política anteriores em `data/dataset_analitico/v0/README.md` e contrato `0.2.0`.

## Global Constraints

- Preservar os 60 IDs, as famílias e as partições 35/13/12; nunca ler `release-54-historico/` como fonte.
- A entrada de modelo contém somente `pergunta`, `contexto` bruto e política fixa da tarefa.
- IDs, partição e diagnósticos ficam fora da entrada; fontes, motivos em prosa, gabaritos e proveniência não são entradas.
- Não inferir vocabulário, regras ou prompts a partir dos rótulos do teste; schema/domínios são configuração fixa.
- Tokens não anotados recebem `null` e máscara falsa, não `O`; não existe completude BIO certificada no mestre.
- Não truncar contexto ou descartar casos difíceis para melhorar cobertura aparente.
- Round-trip exato de JSON e componentes; reportar explicitamente que a projeção A não reconstrói o alvo semântico inteiro.
- Saídas UTF-8, ordenadas por ID, JSON canônico e hashes SHA-256; sem timestamps/caminhos absolutos no manifesto.
- Não selecionar/download modelos, treinar, publicar ou modificar `src/epidemai` nesta entrega.

## Review Focus

1. Metadados de fonte/revisão/categoria ou interpretação anterior infiltrados na entrada: testes de perturbação e chaves permitidas (Task 1).
2. NOT/AND/OR, denominadores, listas vazias, null e limites exclusivos perdidos pela projeção: round-trip e pares mínimos (Task 2).
3. Span sobreposto ou desalinhado convertido arbitrariamente em rótulo: mascarar e diagnosticar sem fabricar `O` (Task 3).
4. Release adulterada ou família atravessando partições: recusar antes de produzir arquivos (Task 4).
5. Erro de exportação deixa pacote parcial aparentemente válido ou muda bytes por ordem de leitura: preparação antes de gravar e teste de determinismo (Task 4).

## File Structure

- Criar `experiments/dataset_analitico/exportacao.py`: tipos de entrada/alvo e projeção generativa.
- Criar `experiments/dataset_analitico/componentes.py`: decomposição/reconstrução do alvo em nós tipados.
- Criar `experiments/dataset_analitico/bio.py`: tokenização lexical, alinhamento parcial e diagnósticos.
- Criar `experiments/dataset_analitico/exportar_cli.py`: carregamento validado, escrita e manifesto; manter CLI anterior intacta.
- Criar `data/dataset_analitico/v0/politica_modelo.json`: ID e texto normativo fixo, sem exemplos ou dados por caso.
- Criar `tests/test_exportadores_nlu.py`: fixtures sintéticas e integração com release atual.
- Criar `data/dataset_analitico/v0/EXPORTADORES.md`: uso, especificação dos arquivos e limitações.
- Gerar `data/dataset_analitico/v0/exports/`: nove JSONLs (três formatos x três partições), política, manifesto e cobertura; nunca editar saídas manualmente.

### Task 1: contrato de entrada, alvo e saída generativa

**Files:** criar `exportacao.py`, `politica_modelo.json` e `tests/test_exportadores_nlu.py`.

**Interfaces:**
- `Politica(id: str, texto: str)`; aceitar somente ID `sivep_nlu_piloto_02`, texto não vazio, campos extras proibidos.
- `Entrada(pergunta: str, contexto: list[str], politica: Politica)`; campos extras proibidos.
- `AlvoSemantico(decisao, interpretacao, alternativas, lacunas, esclarecimento, razao_limitacao)` usa os tipos e invariantes de decisão já existentes em `Exemplo`, sem incluir seu `motivo`. Não criar contrato analítico paralelo. Reutilizar validação existente por adaptação com metadados sintéticos controlados, ou extrair a validação de decisão para helper compartilhado com testes da suíte antiga; não afrouxar invariantes.
- `construir_entrada(exemplo: Exemplo, politica: Politica) -> Entrada`.
- `construir_alvo(exemplo: Exemplo) -> AlvoSemantico`.
- `exportar_generativo(exemplo: Exemplo, politica: Politica) -> dict[str, JsonValue]`: `{id, entrada, alvo_json}`; `alvo_json` é string JSON canônica, não chat template de provedor.
- `json_canonico(valor: JsonValue) -> str`: `ensure_ascii=False`, `sort_keys=True`, `separators=(',', ':')`, `allow_nan=False`.

- [ ] **1.1 — Escrever testes que falham:** construir fixture `Quantos residentes em Mossoró?`, sem contexto, com filtro de residência, revisão documental identificada e disponibilidade desconhecida. `test_entrada_tem_apenas_pergunta_contexto_politica` exige chaves exatas e preservação literal. `test_metadados_nao_alteram_entrada` muda motivo/categoria/IDs/fontes/spans/revisão/origens em cópias e exige entrada igual; mudar pergunta ou contexto deve mudar entrada.
- [ ] **1.2 — Acrescentar testes de alvo:** `test_alvo_exclui_justificativa_e_proveniencia` exige chaves exatas; `test_generativo_reconstroi_decisao_e_consulta` exige `json.loads(alvo_json) == construir_alvo(...).model_dump(mode='json')`; testar executar, clarificar com lacuna, fora_escopo causalidade e não respondível por denominador externo. Testar recusa com consulta e clarificação sem lacuna como inválidas. Nunca obter esperado da mesma projeção sob teste; comparar também literais de decisão, filtro e unidade nas fixtures.
- [ ] **1.3 — Executar:** `uv run pytest tests/test_exportadores_nlu.py -q`; esperado: falha por funções/módulos ausentes.
- [ ] **1.4 — Implementar interfaces mínimas:** usar listas permitidas, não serializar todo `Exemplo` e depois remover campos. Fixar política em texto dedicado com escopo descritivo, catálogo de campos/domínios, coortes, limites, ignorados/ausentes, informado, empates, idosos60+, eixo temporal e razões de clarificação/recusa; sem exemplos, IDs de casos, citações ou contagens de partição. Essa política acompanha todos os formatos, não é inferida dos casos.
- [ ] **1.5 — Verificar:** mesmo comando, esperado: todos os testes da tarefa passam. Rodar `uv run pytest tests/test_dataset_analitico.py -q` para provar compatibilidade se extrair validação compartilhada.
- [ ] **1.6 — Commit:** `git add experiments/dataset_analitico/exportacao.py data/dataset_analitico/v0/politica_modelo.json tests/test_exportadores_nlu.py` e arquivos preexistentes efetivamente alterados nesta tarefa; `git commit -m "feat: define leakage-safe NLU export contract"`. Não incluir indiscriminadamente arquivos não rastreados de outras entregas. Se o projeto base do dataset ainda estiver não commitado, registrar essa dependência e pedir decisão de integração no handoff, sem fingir tarefa commitada.

### Task 2: componentes estruturados reversíveis

**Files:** criar `componentes.py`; estender `tests/test_exportadores_nlu.py`.

**Interfaces:**
- `NoComponente(caminho: list[str | int], tipo: Literal['objeto','lista','valor'], valor: JsonValue = None)`; chaves/caminhos como campos fechados. Caminho raiz `[]`; string é chave de objeto, inteiro não negativo é índice, booleano não é índice.
- `decompor(alvo: AlvoSemantico) -> list[NoComponente]` produz nó para cada container e folha, mantendo null e containers vazios; objetos visitados por chave ordenada e listas por índice.
- `recompor(nos: list[NoComponente]) -> AlvoSemantico` rejeita raiz ausente/duplicada, caminhos duplicados, filho sem pai, índice inválido/não contíguo ou pai incompatível. Não executar código nem interpretar caminhos como expressões.
- `exportar_componentes(exemplo: Exemplo, politica: Politica) -> dict[str, JsonValue]`: `{id, entrada, nos}`; entrada idêntica à Task 1.

- [ ] **2.1 — Escrever testes:** `test_componentes_reconstroem_logica_e_coortes` usa fixture com `NOT(AND(...))`, numerador/denominador distintos, tempo com `inicio_inclusivo=False`, agrupamento, ordem ascendente e limite; exige igualdade literal desses valores e do alvo reconstruído. `test_componentes_preservam_null_vazio_e_ordem` inclui alternativas/lacunas vazias, `interpretacao=None` e lista ordenada de dois filtros. `test_caminhos_invalidos_sao_recusados` cobre todos os erros da interface. Exemplo independente de nó esperado: `{'caminho':['decisao'],'tipo':'valor','valor':'executar'}`.
- [ ] **2.2 — Executar:** `uv run pytest tests/test_exportadores_nlu.py -q`; esperado: novos testes falham por módulo/funções ausentes.
- [ ] **2.3 — Implementar:** usar caminhos tipados e reconstruir JSON antes de validar `AlvoSemantico`. A ordenação de irmãos de objeto não muda semântica; a ordem de itens de lista nunca é descartada. Documentar que os nós são formato de supervisão para o decoder futuro, não um encoder já implementado.
- [ ] **2.4 — Verificar:** mesmo comando; esperado: todos os testes passam, inclusive o generativo anterior.
- [ ] **2.5 — Commit:** selecionar `componentes.py` e testes; `git commit -m "feat: add reversible structured NLU targets"`, respeitando a ressalva de dependências não commitadas da Task 1.

### Task 3: BIO parcial honesto e relatório por exemplo

**Files:** criar `bio.py`; estender `tests/test_exportadores_nlu.py`.

**Interfaces:**
- `Token(texto: str, inicio: int, fim: int)` com offsets na pergunta atual; `tokenizar(pergunta: str) -> list[Token]` usa `re.finditer(r'\w+|[^\w\s]', pergunta, flags=re.UNICODE)`. Não normalizar acentos, pontuação ou Unicode antes do alinhamento.
- `exportar_joint(exemplo: Exemplo, politica: Politica) -> dict[str, JsonValue]`: `{id, entrada, tokens, supervisao, cobertura}`. `supervisao` contém `decisao`, `metrica` (null quando não há interpretação), `bio` (rótulo ou null por token) e `mascara_bio` booleana do mesmo tamanho.
- `cobertura`: `anotacao_completa=False`, `reconstroi_alvo=False`, contagens `spans_total`, `spans_alinhados`, `tokens_supervisionados`, `tokens_total` e `problemas` como lista de códigos com índices dos spans. Códigos: `sobreposicao`, `limite_desalinhado`, `sem_supervisao_contextual`, `projecao_sem_relacoes_normalizadas`, `anotacao_nao_certificada_completa`.

- [ ] **3.1 — Escrever testes de supervisão parcial:** em pergunta `Há COVID-19 em Mossoró?`, span `Mossoró` alinhado gera `B-municipio_residencia` só no token correspondente; tokens não anotados têm `null`/máscara falsa e nenhum `O`. Span completo `COVID-19` inclui os tokens da palavra, hífen e número, com B seguido de I; acentos e emoji mantêm offsets em caracteres Python. Decisão permanece disponível mesmo sem spans alinhados.
- [ ] **3.2 — Escrever testes de conflito/contexto:** dois spans sobrepostos mascaram os tokens de **ambos os spans inteiros**, mantendo diagnóstico e sem escolher um rótulo; span que termina no meio de token é diagnosticado/mascarado. Spans duplicados idênticos contam como sobreposição, sem deduplicação silenciosa. Nenhum span do histórico é fabricado com base em origens_contextuais; entrada continua contendo o histórico bruto e coverage sinaliza limitação. Campos não representados pela projeção não removem o ID.
- [ ] **3.3 — Executar:** `uv run pytest tests/test_exportadores_nlu.py -q`; esperado: falha dos novos testes por ausência da projeção.
- [ ] **3.4 — Implementar:** rotular somente spans completos alinhados e sem conflito; cada token de um span começa com B ou continua com I, sem atravessar lacunas entre spans. Não gerar treino NER convencional assumindo O para o restante. Classes fixas de BIO vêm dos papéis semânticos do contrato, não da frequência ou ausência de rótulos no teste.
- [ ] **3.5 — Verificar:** mesmo comando; esperado: passa. O relatório de completude zero é limitação declarada da anotação/projeção, não acurácia zero de uma arquitetura ou motivo para declarar modelo vencedor.
- [ ] **3.6 — Commit:** selecionar `bio.py` e testes; `git commit -m "feat: export masked partial BIO supervision"` com a mesma ressalva de dependência da Task 1.

### Task 4: CLI, manifesto, pacote e cobertura agregada

**Files:** criar `exportar_cli.py`; estender `tests/test_exportadores_nlu.py`; criar `EXPORTADORES.md`; gerar `exports/`.

**Interfaces:**
- `carregar_release(base: Path) -> dict[str, list[Exemplo]]`: ler arquivos exatos do mestre (`candidatos`, `familias`, `evidencias`, `fontes`), usar `validar_corpus` e `particionar`; comparar por modelo/ID todas as quatro saídas de `base/release/` com o resultado calculado. Rejeitar discrepância e não buscar arquivos recursivamente. Só retornar as três partições liberadas.
- `preparar_pacote(base: Path, politica: Politica) -> dict[str, bytes]`: validar tudo, projetar, checar round-trips e produzir bytes completos **antes** de criar o destino. Todos os formatos têm os mesmos IDs por partição. Nomes: `{joint,componentes,generativo}/{treino,desenvolvimento,teste}.jsonl`, `politica.json`, `cobertura.json`, `manifesto.json`.
- `gravar_pacote(arquivos: dict[str, bytes], destino: Path) -> None`: recusar destino existente, criar somente após preparação válida; escrever manifesto por último, que sinaliza pacote completo. Se houver erro de IO, propagar erro e não afirmar sucesso; não apagar diretório preexistente. Consumidor só aceita pacote com manifesto cujos hashes conferem. Todos os nomes relativos são constantes internas, sem travessia de caminho.
- CLI `uv run python -m experiments.dataset_analitico.exportar_cli BASE --politica ARQUIVO --saida DESTINO`; `main() -> None`; sem download/rede nem treinamento.

Manifesto: `export_versao='1.0.0'`, `contrato_versao='0.2.0'`, `politica_id`, hashes de bytes dos quatro arquivos mestres e quatro arquivos da release, hash da política, contagens por formato/partição, hashes/tamanhos dos arquivos gerados exceto do próprio manifesto. Rótulos de caminhos relativos constantes, nunca caminhos absolutos. Hash da política original e da política canônica gerada podem diferir por whitespace e devem ser identificados separadamente. Não registrar Git SHA ou timestamp nesta versão, pois os arquivos de origem ainda podem estar não commitados; versão+hash identificam conteúdo.

Cobertura agregada: por formato/partição, total de exemplos e de round-trips exatos; joint reporta número de exemplos com ao menos um token supervisionado, tokens supervisionados/totais e soma dos códigos de problemas, além dos diagnósticos por ID. `reconstroi_alvo` é true para generativo/componentes mediante teste, false para joint. Não chamar isso de desempenho do modelo nem excluir os parciais do denominador. Não criar vocabularios a partir de todos os rótulos ou ler teste para ajustar política.

- [ ] **4.1 — Escrever testes de integridade:** fixture de corpus/release em `tmp_path`; alterar uma pergunta/decisão na release, mover família entre partições ou duplicar ID deve fazer preparação falhar antes de criar destino. `test_historico_nao_e_fonte` coloca JSON inválido em `release-54-historico` e exige que não afete o pacote atual. `test_destino_existente_nao_e_modificado` usa arquivo sentinela e exige bytes intactos.
- [ ] **4.2 — Escrever testes de determinismo e completude:** duas preparações com mesma origem/política geram bytes idênticos; para todos os JSONLs, entrada igual entre formatos; manifesto verifica cada arquivo; hash de origem muda se o arquivo fonte muda mesmo mantendo dados semanticamente iguais. Teste com IO falhando antes do manifesto deve deixar pacote sem sinal de completude, nunca reportar sucesso. Testar CLI por subprocesso com código de erro não zero.
- [ ] **4.3 — Escrever teste da release real:** exigir 35/13/12 IDs em cada projeção e 60 no total de cada formato; round-trip dos 60 alvos para componentes/generativo; máscaras/tokens com mesmo tamanho para joint; nenhuma entrada contém chaves ou valores sentinela de metadados alterados em fixture. Não exigir uma quantidade fixa de spans alinhados que só congele uma anotação defeituosa. Guardar diagnóstico verdadeiro de conflitos existentes sem inventar labels.
- [ ] **4.4 — Executar:** `uv run pytest tests/test_exportadores_nlu.py -q`; esperado: novos testes falham por interfaces ausentes.
- [ ] **4.5 — Implementar:** preparar bytes em memória com JSON canônico e newline final por registro; manifesto gravado por último. CLI reporta os três formatos e seus limites, sem sugerir que arquivos BIO parciais estejam prontos para treino NER ingênuo ou que B/C já tenham modelos implementados.
- [ ] **4.6 — Verificar:** `uv run pytest tests/test_exportadores_nlu.py tests/test_dataset_analitico.py -q` e `uv run ruff check experiments/dataset_analitico tests/test_exportadores_nlu.py`; esperado: passam. Depois `uv run pytest -q`; esperado: suíte completa verde, quaisquer avisos/falhas mencionados explicitamente.
- [ ] **4.7 — Materializar:** `uv run python -m experiments.dataset_analitico.exportar_cli data/dataset_analitico/v0 --politica data/dataset_analitico/v0/politica_modelo.json --saida data/dataset_analitico/v0/exports`; esperado: três formatos,35/13/12cada, manifesto válido e relatório de BIO parcial. Não sobrescrever export existente; se já existir, escolher diretório novo e informar o caminho.
- [ ] **4.8 — Documentar em EXPORTADORES.md:** comandos, campos de entrada versus alvos versus metadados, política compartilhada, hashes, como verificar completude, exclusão de dados históricos, limites de BIO e contexto, ausência de tokenização subword e de treinamento, conhecimento prévio do teste pelos autores. Atualizar README com link e caminho real, sem afirmar acurácia ou arquitetura vencedora.
- [ ] **4.9 — Revisão/commit:** revisão independente final dos arquivos desta entrega, incluindo os cinco itens Review Focus. Corrigir Important/Critical com regressão RED→GREEN e suíte inteira. Commit apenas do escopo desta entrega e dependências acordadas, sem merge/push ou inclusão de mudanças alheias; `git commit -m "feat: package reproducible NLU training projections"` após resolver dependências não commitadas.

## Self-review e handoff

Cobertura do desenho: entrada/ausência de vazamento (Task1), semântica comum (Tasks1–2), BIO parcial e conflitos (Task3), isolamento/manifesta/reprodução/relatório (Task4). Sem seleção de modelo ou treinamento. Os mesmos tipos de entrada/alvo são consumidos por todas as tarefas; componentes não contêm metadados adicionais do corpus. Cinco classes Review Focus possuem testes nomeados nas tarefas responsáveis.

Revisar este plano antes de executar. Método nativo já escolhido permanece válido; não solicitar nova escolha de método. O próximo projeto após exports é selecionar candidatas concretas, orçamento e protocolo exploratório de treino/avaliação, não iniciar treinamento automaticamente.
