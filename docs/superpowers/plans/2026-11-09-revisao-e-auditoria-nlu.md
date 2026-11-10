# Plano de Revisão e Auditoria — Arquitetura e Expansão NLU EpidemAI

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Auditar exaustivamente a integridade, o isolamento metodológico e a qualidade do código de todas as entregas do ciclo NLU (expansão v1 de 107 exemplos, 29 casos em quarentena estrita, exportadores semânticos, pipeline de treinamento discriminativo e experimentos GPU no Kaggle).

**Architecture:** A revisão é organizada em 4 eixos independentes e complementares: (1) Auditoria de dados, isolamento de famílias e prevenção de vazamento de desenvolvimento/teste; (2) Integridade contratual e criptográfica dos exportadores e manifestos; (3) Revisão de código e testes do pipeline de treino e CLI; (4) Avaliação e registro metodológico das evidências experimentais.

**Tech Stack:** Python 3.13, PyTorch, Hugging Face Transformers, Pydantic v2, Pytest, Ruff.

**Spec:** `docs/superpowers/specs/2026-11-09-primeiro-treinamento-nlu.md`

## Global Constraints

- Partições originais de avaliação (13 desenvolvimento, 12 teste) são intocáveis e sagradas; zero vazamento semântico permitido.
- Dados são estritamente documentais, sintéticos e agregados; nenhum dado de paciente ou prontuário real no repositório.
- A partição de teste jamais entra em pacotes de treino, scripts de fine-tuning ou kernels do Kaggle.
- A revisão por agente não deve ser apresentada como adjudicação humana especializada.
- Toda alegação de sucesso deve ser suportada por evidência verificável (`pytest`, `ruff`, hashes SHA-256).

## Review Focus

1. **Vazamento sutil de histórico conversacional:** Verificar se nenhuma pergunta de histórico nos turnos de treino reproduz cenários reservados de desenvolvimento ou teste.
2. **Robustez do bloqueio de quarentena:** Garantir que nenhum dos 29 casos quarentenados possa ser carregado pelo loader de treino, mesmo se os arquivos forem manipulados.
3. **Truncamento silencioso:** Confirmar que a tokenização em modo `enunciado` nunca trunca tokens importantes da pergunta dentro do limite de 128/512 tokens.
4. **Desconexão entre treino e dev no split de classes:** O split de desenvolvimento possui 0 instâncias de `nao_respondível`; a avaliação não pode alegar validação empírica dessa classe até que métricas macro ou testes dedicados sejam executados.
5. **Estabilidade numérica dos gradientes acumulados:** Confirmar que a divisão `perda / acumulacao` não introduz distorção quando o tamanho do dataset não é múltiplo exato do passo de acumulação.

---

### Task 1: Auditoria de Dados e Isolamento Estrito de Partições

**Files:**
- Audit: `data/dataset_analitico/v1/candidatos.jsonl`
- Audit: `data/dataset_analitico/v1/familias.jsonl`
- Audit: `data/dataset_analitico/v1/release/`
- Test: `tests/test_expansao_lote1.py`

**Interfaces:**
- Consumes: `particionar()`, `validar_corpus()`, `motivos_bloqueio()` em `experiments/dataset_analitico/particoes.py`
- Produces: Relatório de auditoria de isolamento e script de validação de não-vazamento.

- [ ] **Step 1: Escrever teste de verificação de não-vazamento exaustivo**

Criar teste em `tests/test_expansao_lote1.py` confrontando todas as 107 perguntas de treino de `v1` contra as 25 perguntas de desenvolvimento e teste (usando distância de Levenshtein normalizada e comparação de moldes semânticos), garantindo que nenhuma pergunta ou molde de treino colide com a avaliação.

- [ ] **Step 2: Executar o teste de auditoria para verificar a barreira de isolamento**

Run: `uv run pytest tests/test_expansao_lote1.py -k "test_nao_vazamento" -v`
Expected: PASS com 0 colisões detectadas entre treino e avaliação.

- [ ] **Step 3: Auditar o confinamento dos 29 casos em quarentena**

Verificar via script que todos os 29 casos quarentenados possuem ao menos uma pendência autoral ou etiqueta de colisão registrada, e que o arquivo `v1/release/quarentena.jsonl` contém exatamente esses 29 registros.

- [ ] **Step 4: Executar validação formal de corpus de v1**

Run: `uv run python -c "from experiments.dataset_analitico.exportar_cli import carregar_release; from pathlib import Path; partes = carregar_release(Path('data/dataset_analitico/v1')); print('Release validado:', {k: len(v) for k, v in partes.items()})"`
Expected: `{'treino': 107, 'desenvolvimento': 13, 'teste': 12}` sem erros de integridade.

---

### Task 2: Auditoria dos Exportadores e Manifestos Criptográficos

**Files:**
- Audit: `data/dataset_analitico/v1/exports/manifesto.json`
- Audit: `data/dataset_analitico/v1/exports/cobertura.json`
- Audit: `data/dataset_analitico/v1/exports/generativo/`
- Audit: `data/dataset_analitico/v1/exports/componentes/`
- Audit: `data/dataset_analitico/v1/exports/joint/`
- Test: `tests/test_kaggle_nlu.py`

**Interfaces:**
- Consumes: `verificar_exports()` em `experiments/dataset_analitico/kaggle.py`
- Produces: Confirmação de integridade dos 11 arquivos de exportação e ausência de divergência de alvos.

- [ ] **Step 1: Executar preflight de integridade criptográfica SHA-256**

Run: `uv run python -m experiments.dataset_analitico.kaggle data/dataset_analitico/v1/exports --permitir-cpu`
Expected: Retorno JSON com `arquivos_verificados: 11`, `contagens` batendo exatamente com 107/13/12 para os 3 formatos, e zero falhas de hash.

- [ ] **Step 2: Verificar roundtrip dos alvos semânticos nos 107 exemplos de treino**

Garantir via script automatizado que para todos os 107 exemplos de treino:
- O alvo gerado por `exportar_generativo` reconstrói o `AlvoSemantico` original.
- Os nós gerados por `exportar_componentes` quando recompostos por `recompor` reproduzem exatamente o `AlvoSemantico`.
- O BIO de `exportar_joint` não possui nenhum `limite_desalinhado` ou `sobreposicao`.

- [ ] **Step 3: Confirmar ausência de caminhos ou arquivos de teste em pacotes exportáveis**

Verificar que nenhum arquivo de teste vaza para o manifesto de dataset do Kaggle ou diretórios de submissão.

---

### Task 3: Revisão de Código do Pipeline de Treinamento e CLI

**Files:**
- Modify/Review: `experiments/dataset_analitico/treino_debertinha.py`
- Modify/Review: `experiments/dataset_analitico/treinar_cli.py`
- Test: `tests/test_treino_debertinha.py`
- Test: `tests/test_treinar_cli.py`

**Interfaces:**
- Consumes: `formatar_enunciado()`, `carregar_particao()`, `ClassificadorBlocos`, `executar_treinamento()`
- Produces: Código auditado, livre de débitos técnicos, tipado e com 100% de cobertura de testes unitários.

- [ ] **Step 1: Escrever testes unitários para a taxa discriminativa e acumulação de gradientes**

Adicionar em `tests/test_treino_debertinha.py`:
- Teste confirmando que com `acumulacao > 1`, o otimizador só avança os passos a cada N exemplos.
- Teste confirmando que quando `lr_encoder` e `lr_cabeca` são passados, os parâmetros do encoder e do classificador recebem os LRs especificados em seus respectivos param groups.

- [ ] **Step 2: Executar testes de treinamento e CLI**

Run: `uv run pytest tests/test_treino_debertinha.py tests/test_treinar_cli.py -v`
Expected: Todos os testes passando com cobertura dos novos argumentos.

- [ ] **Step 3: Executar verificação estática de código (Linter e Formatação)**

Run: `uv run ruff check experiments/dataset_analitico/ tests/`
Expected: All checks passed!

---

### Task 4: Revisão Metodológica e Consolidação dos Experimentos no Kaggle

**Files:**
- Audit: `docs/superpowers/plans/2026-11-09-kaggle-nlu.md`
- Audit: `docs/superpowers/plans/2026-11-09-expansao-nlu-lote1.md`
- Audit: `/tmp/opencode/kaggle_expandido/output/comparacao.json`

**Interfaces:**
- Consumes: Registros de métricas, checkpoints salvos e logs da GPU Tesla T4.
- Produces: Relatório final de auditoria metodológica documentando as descobertas sobre o colapso, a quebra do prior e os próximos passos.

- [ ] **Step 1: Confrontar os logs e métricas da GPU contra a teoria**

Documentar formalmente no relatório:
- Comparativo entre a execução com entrada integral (colapso em 84,6% por saturação do boilerplate) versus a execução com entrada de enunciado (queda da loss para 0,34 e quebra do colapso no treino para 97,2%).
- Confirmação empírica de 100% de recall em `clarificar` e `fora_escopo` no conjunto de desenvolvimento na época 10.

- [ ] **Step 2: Registrar a limitação do conjunto de desenvolvimento e o protocolo de teste**

Registrar no plano que:
- O conjunto de desenvolvimento possui apenas 13 exemplos e nenhuma amostra de `nao_respondível`, o que exige cautela antes de tomar a acurácia de dev como certificação global.
- O conjunto de teste (12 exemplos) permanece estritamente lacrado até a conclusão da arquitetura de decodificação completa (predição de spans e campos estruturados, não apenas decisão).

- [ ] **Step 3: Executar a suíte de testes completa do repositório**

Run: `uv run pytest -q`
Expected: 100% dos testes passando sem regressões em nenhum módulo do projeto.
