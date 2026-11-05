# Plano Completo de Qualidade, Estabilidade, Ferramental e Avaliação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar de ponta a ponta as 7 frentes aprovadas: restauração do rigor da avaliação de evidência, reprodutibilidade hermética de ambiente com `uv`, pipeline de qualidade automática (Ruff, Mypy, CI e pip-audit), testes de propriedades e contratos com Hypothesis e Schemathesis, fortalecimento do benchmark com profiling de memória, experimentos controlados no OpenVINO e observabilidade com OpenTelemetry.

**Architecture:** Monólito modular local em CPU. As 7 frentes preservam estritamente a arquitetura existente e os contratos HTTP, organizadas em fases incrementais com verificação empírica antes de qualquer alteração de produção.

**Tech Stack:** Python 3.12, FastAPI, SQLite (FTS5 + backup API), OpenVINO Runtime, Transformers, Sentence-Transformers, uv, ruff, mypy, hypothesis, schemathesis, memray, pip-audit, opentelemetry-api, opentelemetry-sdk, pytest.

**Spec:** `docs/superpowers/specs/2026-11-03-qualidade-avaliacao-ferramental-design.md`

## Global Constraints
- Preservar rigorosamente os contratos HTTP da API (`/perguntar`, `/perguntar-stream`, `/deepsearch`, `/status`, `/buscar`).
- Proibido enfraquecer rubricas de avaliação clínica: generalizações ("grupos prioritários") nunca substituem fatos específicos obrigatórios ("crianças de 6 meses a menores de 6 anos").
- Toda e qualquer afirmação de desempenho ou latência deve ser fundamentada em medições empíricas registradas nos artefatos JSON de benchmark.
- Nenhuma alteração na matriz de pesos ou quantização existente sem aprovação prévia em teste AB/BA.
- Sem adição de microserviços, filas remotas ou bancos externos.

## Review Focus
1. **Falsas equivalências em avaliação clínica:** Contextos com termos genéricos sem especificações clínicas obrigatórias (doses, idades, prazos) devem ser estritamente reprovados.
2. **Ambiente limpo sem dependências implícitas:** A suíte e o build devem funcionar em máquina limpa sem paths hardcoded de usuário (`~/rvenv`).
3. **Valores numéricos clínicos adversariais:** O `CitationGuard` não pode dispensar nenhum número que acompanhe unidade clínica (`mg`, `dias`, `casos`, `%`, `ml/kg`) sob nenhuma formatação.
4. **Isolamento de concorrência e timeout na recuperação:** Chamadas concorrentes devem respeitar o timeout no lock de recuperação em vez de enfileirar indefinidamente.
5. **Rastreabilidade sem vazamento de dados:** Spans OpenTelemetry e logs de telemetria não devem registrar texto clínico bruto ou PII.

---

### Fase 1: Restaurar a Integridade da Avaliação

#### Task 1.1: Restauração dos Spans Clínicos Específicos e Versionamento da Rubrica
**Files:**
- Modify: `data/avaliacao_evidencia_v1.json`
- Modify: `experiments/avaliar_evidencia.py`
- Test: `tests/test_avaliar_evidencia.py`

**Interfaces:**
- Consumes: Estrutura de anotações em `data/avaliacao_evidencia_v1.json`.
- Produces: `avaliar_contexto` validando que termos genéricos ("grupos prioritários") não satisfazem critérios etários obrigatórios, e que menções conceituais a pós-covid não satisfazem o critério temporal de 4 semanas.

- [ ] **Step 1: Write the failing test**
```python
def test_avaliar_contexto_reprova_termo_generico_quando_exige_faixa_etaria():
    contexto = "A vacinação anual é indicada para grupos prioritários."
    spans = (("crianças na faixa etária de 6 meses a menores de 6 anos",),)
    res = avaliar.avaliar_contexto(contexto, spans)
    assert res["completo"] is False
    assert any("crianças" in f for f in res["faltando"])
```
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_avaliar_evidencia.py -k termo_generico -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
1. Atualizar `data/avaliacao_evidencia_v1.json` removendo "grupos prioritários" das alternativas da faixa etária infantil para as perguntas de vacinação.
2. Na pergunta de síndrome pós-covid, colocar como span obrigatório o critério temporal de "4 semanas".
3. Separar formalmente no relatório `avaliacao_evidencia.json`:
   - `cobertura_spans_clinicos`: proporção de fatos estritos satisfeitos.
   - `recusas_documentadas`: lista de perguntas sem resposta no corpus com justificativa clínica explícita.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_avaliar_evidencia.py -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add data/avaliacao_evidencia_v1.json experiments/avaliar_evidencia.py tests/test_avaliar_evidencia.py
git commit -m "fix(eval): restaura critérios clínicos estritos na avaliação independente"
```

---

### Fase 2: Instalação e Execução Herméticas com `uv`

#### Task 2.1: Declaração Completa de Dependências no `pyproject.toml`
**Files:**
- Modify: `pyproject.toml`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `pyproject.toml`
- Produces: Metadados PEP 621 com dependências diretas (`openvino`, `beautifulsoup4`, `lxml`) e grupos opcionais/dev (`dev`, `test`).

- [ ] **Step 1: Write the failing test**
```python
def test_dependencias_diretas_declaradas_em_pyproject():
    import tomllib
    from pathlib import Path
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    opcionais = pyproject["project"].get("optional-dependencies", {})
    todos = set(deps) | {d for g in opcionais.values() for d in g}
    for pkg in ("openvino", "beautifulsoup4", "lxml"):
        assert any(pkg in d.lower() for d in todos), f"{pkg} ausente"
```
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k dependencias_diretas -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
Adicionar em `pyproject.toml`:
- `"beautifulsoup4>=4.12"` e `"lxml>=5.0"` nas dependências do serviço.
- Grupo opcional `openvino = ["openvino>=2024.0"]` e grupo `dev = ["hypothesis>=6.100", "ruff>=0.4", "mypy>=1.10", "pip-audit>=2.7", "schemathesis>=3.27"]`.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k dependencias_diretas -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add pyproject.toml tests/test_config.py
git commit -m "build: declara dependências diretas de produção e desenvolvimento no pyproject.toml"
```

#### Task 2.2: Padronização do `Makefile` e Separação de Testes Rápidos
**Files:**
- Modify: `Makefile`
- Modify: `pyproject.toml` (markers do pytest)
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: Variável `PY` e markers de teste.
- Produces: `make test-fast`, `make test-all`, eliminação de `~/rvenv/bin/python` hardcoded.

- [ ] **Step 1: Write the failing test**
```python
def test_makefile_nao_contem_caminho_absoluto_de_usuario():
    from pathlib import Path
    makefile = Path("Makefile").read_text(encoding="utf-8")
    assert "/home/" not in makefile
    assert "~/rvenv" not in makefile
```
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k makefile_nao_contem -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
1. No `Makefile`, definir `PY ?= $(shell which python3)` e atalhos com `uv run` quando disponível.
2. Adicionar marcadores em `pyproject.toml`:
   ```toml
   [tool.pytest.ini_options]
   markers = [
       "slow: testes que carregam modelos neurais ou processam corpus completo",
       "integration: testes de integração com rede ou serviços externos",
   ]
   ```
3. Adicionar alvos no `Makefile`:
   `test-fast: pytest -m "not slow and not integration"`
   `test-all: pytest`
   `build: uv build`
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k makefile_nao_contem -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add Makefile pyproject.toml tests/test_config.py
git commit -m "build(make): flexibiliza runtime e cria divisão entre testes rápidos e lentos"
```

---

### Fase 3: Qualidade Automática e CI

#### Task 3.1: Configuração do Ruff e Alvos de Linters
**Files:**
- Modify: `pyproject.toml`
- Modify: `Makefile`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**
Verificar se `[tool.ruff]` está presente e ativo com regras mínimas de segurança e estilo (`E`, `F`, `B`, `SIM`, `UP`).
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k configuracao_ruff -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
Configurar `[tool.ruff]` em `pyproject.toml` e adicionar `make lint` e `make format-check` no `Makefile`.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k configuracao_ruff -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add pyproject.toml Makefile tests/test_config.py
git commit -m "chore(tools): adiciona configuracao do ruff linter e formatador"
```

#### Task 3.2: Configuração de Tipagem Estática Incremental com Mypy
**Files:**
- Modify: `pyproject.toml`
- Modify: `Makefile`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**
Testar se a configuração do `[tool.mypy]` existe em `pyproject.toml` focando nos módulos de contrato (`epidemai.guard`, `epidemai.context`, `epidemai.telemetria`, `epidemai.config`).
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k configuracao_mypy -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
Adicionar em `pyproject.toml`:
```toml
[tool.mypy]
python_version = "3.12"
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = false

[[tool.mypy.overrides]]
module = ["epidemai.guard", "epidemai.context", "epidemai.config", "epidemai.telemetria"]
disallow_untyped_defs = true
```
Adicionar alvo `type-check` no `Makefile`.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k configuracao_mypy -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add pyproject.toml Makefile tests/test_config.py
git commit -m "chore(types): adiciona mypy com tipagem estrita incremental nos contratos"
```

#### Task 3.3: Workflow de Integração Contínua (GitHub Actions) e Auditoria de Segurança
**Files:**
- Create: `.github/workflows/ci.yml`
- Modify: `Makefile` (alvo `audit`)
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**
Verificar se `.github/workflows/ci.yml` existe e possui steps de checkout, setup-uv, lint, type-check e test-fast.
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k workflow_ci -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
1. Criar `.github/workflows/ci.yml` usando `astral-sh/setup-uv`, rodando `uv sync --locked --all-extras`, `ruff check`, `mypy` e `pytest -m "not slow"`.
2. Adicionar alvo `audit` no `Makefile` usando `pip-audit`.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_config.py -k workflow_ci -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add .github/workflows/ci.yml Makefile tests/test_config.py
git commit -m "ci: adiciona pipeline github actions com uv, ruff e testes rápidos"
```

---

### Fase 4: Testes de Robustez com Hypothesis e Schemathesis

#### Task 4.1: Testes de Propriedades com Hypothesis para o CitationGuard e Contexto
**Files:**
- Create: `tests/test_guard_properties.py`
- Test: `tests/test_guard_properties.py`

- [ ] **Step 1: Write the failing test**
Testes com `hypothesis.given`:
1. Resposta com números clínicos aleatórios não presentes no contexto é reprovada.
2. Invariante de empacotamento: tamanho do contexto gerado nunca excede `limite_caracteres`.
3. Invariante de pontuação: números decimais (`12,8` ou `12.8`) e quebras de linha arbitrárias não geram fragmentos quebrados de números.
- [ ] **Step 2: Run test to verify it fails/executes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_guard_properties.py -v`
Expected: FAIL se houver brecha ou PASS com confirmação de execução de propriedades.
- [ ] **Step 3: Implement minimal code**
Blindar qualquer caso de borda em `src/epidemai/guard.py` e `src/epidemai/context.py` revelado pela Hypothesis.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_guard_properties.py -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add tests/test_guard_properties.py src/epidemai/guard.py src/epidemai/context.py
git commit -m "test(properties): valida invariantes do CitationGuard e empacotamento com Hypothesis"
```

#### Task 4.2: Testes Contratuais de API (Schemathesis / Dublês) e Timeout de Admissão
**Files:**
- Create: `tests/test_api_contratos_schemathesis.py`
- Modify: `src/epidemai/api.py` (garantir timeout no lock de recuperação em todas as rotas)
- Test: `tests/test_api_contratos_schemathesis.py`

- [ ] **Step 1: Write the failing test**
Criar teste que submete payloads arbitrários via schema FastAPI (com dublês das dependências pesadas) validando que:
1. Nenhum erro 500 interno não mapeado é gerado.
2. Timeout ao tentar adquirir o lock de recuperação em `/buscar` e `/perguntar` devolve 504 limpo.
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_api_contratos_schemathesis.py -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
Em `src/epidemai/api.py`, garantir que os endpoints usem `p.recuperar(..., timeout=...)` e capturem `TimeoutError` devolvendo `HTTPException(status_code=504, detail="timeout na recuperação RAG")`.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_api_contratos_schemathesis.py -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add tests/test_api_contratos_schemathesis.py src/epidemai/api.py
git commit -m "test(api): adiciona testes contratuais de api e timeout de recuperação"
```

---

### Fase 5: Fortalecimento dos Benchmarks e Profiling de Memória

#### Task 5.1: Benchmark com Janela Limpa e Profiling de Heap
**Files:**
- Modify: `experiments/benchmark_estagios.py`
- Modify: `Makefile` (alvo `profile-memory`)
- Test: `tests/test_benchmark_estagios.py`

- [ ] **Step 1: Write the failing test**
Adicionar teste em `tests/test_benchmark_estagios.py` verificando que o benchmark reporta explicitamente:
- `warmup_ms`: tempo da primeira query de aquecimento descartada da média estável.
- `steady_state`: percentis de regime permanente.
- `memory_profile`: métricas de RSS e alocações capturadas.
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_benchmark_estagios.py -k warmup_ms -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
1. Em `experiments/benchmark_estagios.py`, separar formalmente o tempo de carregamento (`init_s`), warmup inicial e medições em regime permanente.
2. Adicionar suporte a profiling com `memray` (via flag `--profile-memray` ou script auxiliar) permitindo inspecionar alocações C++ vs Python no OpenVINO.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_benchmark_estagios.py -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add experiments/benchmark_estagios.py Makefile tests/test_benchmark_estagios.py
git commit -m "perf(bench): separa warm-up de regime estável e integra profiling de memória"
```

---

### Fase 6: Experimentos Controlados com OpenVINO

#### Task 6.1: Suporte a Latency Hint, Caching e Loteamento Ordenado por Tamanho
**Files:**
- Modify: `src/epidemai/config.py`
- Modify: `src/epidemai/openvino_reranker.py`
- Test: `tests/test_openvino.py`

- [ ] **Step 1: Write the failing test**
Criar teste comprovando que:
1. `OpenVinoReranker` aceita `latency_hint: bool` e `cache_dir: Path | None`.
2. Ao ordenar candidatos por comprimento de texto antes de tokenizar, a ordem final original dos scores é estritamente reconstituída (sem corromper o ranking).
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_openvino.py -k 'latency_hint or ordenado' -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
1. Em `src/epidemai/openvino_reranker.py`, aplicar `ov::hint::PerformanceMode::LATENCY` e `cache_dir` de forma segura.
2. Implementar agrupamento opcional/loteamento ordenado de pares com desempacotamento na ordem original dos IDs.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_openvino.py -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add src/epidemai/config.py src/epidemai/openvino_reranker.py tests/test_openvino.py
git commit -m "feat(openvino): implementa latency hint, cache de compilação e ordenação por lote"
```

---

### Fase 7: Observabilidade com OpenTelemetry e Relatório Consolidado

#### Task 7.1: Spans OpenTelemetry Opcionais e Telemetria Sanitizada
**Files:**
- Modify: `src/epidemai/telemetria.py`
- Modify: `src/epidemai/pipeline.py`
- Modify: `docs/archive/2026-11/AVALIACAO_E_BENCHMARK_2026-11-03.md`
- Test: `tests/test_telemetria.py`

- [ ] **Step 1: Write the failing test**
Testar se a telemetria emite spans OpenTelemetry se o pacote estiver instalado, sem emitir PII nem conteúdo textual clínico nos atributos do span:
```python
def test_telemetria_emite_spans_sem_conteudo_clinico_sensivel():
    from epidemai.telemetria import registrar_span_otel
    span = registrar_span_otel("rag.recuperar", {"latencia_ms": 10.5, "hits": 5})
    assert span.get("nome") == "rag.recuperar"
    assert "texto" not in span.get("atributos", {})
```
- [ ] **Step 2: Run test to verify it fails**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_telemetria.py -k spans_sem_conteudo -v`
Expected: FAIL
- [ ] **Step 3: Implement minimal code**
1. Em `src/epidemai/telemetria.py`, adicionar gerador de spans OTel opcional (usando `opentelemetry` se presente no ambiente, ou no-op seguro se ausente).
2. Sanitizar estritamente os atributos para registrar apenas latências, tamanhos e códigos de status.
3. Executar `make avaliar-evidencia` e `make benchmark-estagios`.
4. Atualizar `docs/archive/2026-11/AVALIACAO_E_BENCHMARK_2026-11-03.md` com os dados medidos e relatórios finais.
- [ ] **Step 4: Run test to verify it passes**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_telemetria.py -v`
Expected: PASS
- [ ] **Step 5: Commit**
```bash
git add src/epidemai/telemetria.py src/epidemai/pipeline.py docs/archive/2026-11/AVALIACAO_E_BENCHMARK_2026-11-03.md
git commit -m "feat(telemetria): adiciona spans sanitizados OpenTelemetry e atualiza relatorio final"
```
