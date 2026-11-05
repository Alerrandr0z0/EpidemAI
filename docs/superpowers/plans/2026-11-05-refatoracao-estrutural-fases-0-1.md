# Refatoração Estrutural — Fases 0 e 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Estabelecer o ferramental de guardrails em `dev`, cobrir as 6 funções-núcleo com testes de caracterização estritos e eliminar todos os 5 ciclos elementares do grafo de importação do EpidemAI através do módulo-folha `padroes_consulta.py` e da realocação de `montar_contexto` em `paginas.py`, bloqueando regressões com `import-linter`.

**Architecture:** O pacote `epidemai` é reorganizado como um Grafo Acíclico Dirigido (DAG) estrito. Padrões de regex, vocabulário clínico e heurísticas de elipse são consolidados no novo módulo-folha `padroes_consulta.py`, e a montagem de contexto clínico migra para `paginas.py`. Todas as arestas de ciclos são quebradas repontando os imports internos, enquanto re-exports compatíveis são mantidos para chamadas externas e testes. Ferramental `xenon` e `import-linter` são adicionados exclusivamente ao extra `dev`.

**Tech Stack:** Python 3.12, `uv`, `pytest`, `radon`, `xenon>=0.9.0`, `import-linter>=2.1`, `mypy`, `ruff`.

**Spec:** `docs/superpowers/specs/2026-11-05-refatoracao-estrutural-design.md`

## Global Constraints

- Python >= 3.12; todo comando roda com `uv run --locked --all-extras`.
- Nenhuma rota, payload, código de status ou contrato HTTP pode mudar.
- Nenhum default clínico ou de recuperação pode mudar.
- A cada tarefa: `uv run --locked --all-extras pytest -m "not slow and not integration" -q` deve passar antes do commit.
- A cada tarefa: `make lint` e `make type-check` devem passar sem nenhum erro ou aviso.
- Commits atômicos em Conventional Commits, exatamente um por tarefa.
- Nenhuma asserção de teste existente pode ser enfraquecida ou removida (`git diff --unified=0 main -- tests/ | grep -E "^\-(def test_|assert )"` não pode ter matches de remoção funcional).
- Ferramentas novas (`xenon`, `import-linter`) devem pertencer estritamente a `[project.optional-dependencies] dev` em `pyproject.toml`.

## Review Focus

1. **Imports circulares reintroduzidos via re-exports:** Se um módulo interno importar um símbolo de `roteador.py` em vez de `padroes_consulta.py`, a aresta estática persiste no Grimp. Testado na Tarefa 7 via `make arquitetura`.
2. **`NameError` em `paginas.py` por dependência oculta:** `montar_contexto` depende de `_CONDICAO_POR_CAPITULO` (definido em `indexar.py:81-85`). Mover apenas a função quebra o runtime. Testado na Tarefa 6.
3. **Quebra de monkeypatching ou import de teste em `pipeline`:** Testes existentes importam `_eh_pergunta_dependente` de `epidemai.pipeline`. Re-export explícito em `pipeline.py` previne regressão. Testado na Tarefa 5.
4. **Violação de Ruff F401 em re-exports:** Re-exportar símbolos sem `__all__` ou `as` gera falha em `make lint`. Testado nas Tarefas 4, 5 e 6.
5. **Divergência sutil em regex ou normalização:** Qualquer alteração inadvertida nos padrões compilados ou strings em `padroes_consulta.py` altera a rota de classificação. Testado na Tarefa 4.

---

### Task 1: Adicionar ferramentas `xenon` e `import-linter` em `dev` e configurar `.importlinter`

**Files:**
- Modify: `pyproject.toml:43-50`
- Modify: `uv.lock`
- Create: `.importlinter`
- Modify: `Makefile:51-55, 170-195`

**Interfaces:**
- Consumes: `pyproject.toml`
- Produces: Comandos `make arquitetura` e `make complexidade` (em modo relatório) operacionais via `uv run`.

- [ ] **Step 1: Adicionar `xenon>=0.9.0` e `import-linter>=2.1` a `[project.optional-dependencies] dev` em `pyproject.toml`**

Adicionar as duas bibliotecas na seção `dev` de `pyproject.toml`.

- [ ] **Step 2: Atualizar o lockfile hermético com `uv lock`**

Run: `uv lock`
Expected: `uv.lock` atualizado com as novas dependências sem tocar em dependências de produção.

- [ ] **Step 3: Criar o arquivo `.importlinter` na raiz do projeto com os 4 contratos de arquitetura**

```ini
[importlinter]
root_package = epidemai

[importlinter:contract:1]
name = Acyclic siblings
type = acyclic_siblings
ancestors =
    epidemai

[importlinter:contract:2]
name = Forbidden edge: roteador -> pipeline
type = forbidden
source_modules = epidemai.roteador
forbidden_modules = epidemai.pipeline

[importlinter:contract:3]
name = Forbidden edge: estado_conversacional -> roteador
type = forbidden
source_modules = epidemai.estado_conversacional
forbidden_modules = epidemai.roteador

[importlinter:contract:4]
name = Forbidden edge: index_contract -> indexar
type = forbidden
source_modules = epidemai.index_contract
forbidden_modules = epidemai.indexar
```

- [ ] **Step 4: Adicionar alvos `arquitetura` e `complexidade` no `Makefile`**

Em `Makefile`:
- Incluir `arquitetura` e `complexidade` no `.PHONY`.
- Adicionar o alvo:
```makefile
arquitetura:  ## verifica conformidade do grafo de imports (DAG sem ciclos)
	@uv run --locked --all-extras lint-imports

complexidade:  ## verifica complexidade ciclomatica do codigo
	@uv run --locked --all-extras xenon --max-absolute C --max-modules C --max-average B src/epidemai
```

- [ ] **Step 5: Verificar a execução das ferramentas**

Run: `uv run --locked --all-extras pytest tests/test_dependencias_declaradas.py -v`
Expected: PASS (garante que ferramentas dev não poluem dependências de runtime).
Run: `make lint type-check`
Expected: PASS.
Run: `uv run --locked --all-extras lint-imports || true`
Expected: Exibe violações de ciclos atuais (esperado antes das Tarefas 4-6).

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock .importlinter Makefile
git commit --no-gpg-sign -m "chore(dev): adiciona xenon e import-linter com contratos de arquitetura"
```

---

### Task 2: Testes de caracterização das funções-núcleo puras

**Files:**
- Create: `tests/test_caracterizacao_funcoes_puras.py`

**Interfaces:**
- Consumes:
  - `epidemai.cartao._extrair_filtros_aplicados`
  - `epidemai.estado_conversacional._contexto_de_spec`
  - `epidemai.analitico._montar_consulta_dict`
- Produces: Conjunto de testes de congelamento de comportamento para as 3 funções puras.

- [ ] **Step 1: Escrever os testes de caracterização para `_extrair_filtros_aplicados`**

Cobrir exaustivamente todos os ramos:
- Entrada objeto com `filtros.bairros` e entrada dict com `bairros`.
- Filtros de sexo (`SEXO: M` -> `Sexo: Masculino`, `SEXO: F` -> `Sexo: Feminino`).
- Operadores de idade (`exato`, `entre`, `menor`, `maior_igual`) e fallback de dict (`idade_anos`, `idade_min`/`idade_max`).
- Anos epidemiológicos (`ANO_EPI`, `_ANO_EPI`, `ANOS_EPI`).
- Classificação final (`CLASSI_FIN`, `CLASSIFICACAO`) com mapeamento via `NOMES_CLASSI_FIN`.
- Gravidade (`UTI`, `HOSPITAL`, `SUPORT_VEN`).

- [ ] **Step 2: Escrever os testes de caracterização para `_contexto_de_spec`**

Cobrir:
- Fast path com `_FiltrosCompat` preservando `_f`.
- Extração de condições (`bairros`, `sexo`, `anos_epi`, `classi_fin`, `gravidade`).
- Mapeamento de `idade` para `faixa_etaria` e `idade_anos`.
- Mapeamento de `tempo` para `Periodo(base=...)`.
- Resolução de `_metrica` e normalização de `dimensoes`.

- [ ] **Step 3: Escrever os testes de caracterização para `_montar_consulta_dict`**

Cobrir:
- Dict canônico gerado a partir de `QuerySpec`.
- Inclusão correta dos campos `filtros`, `dimensoes`, `idade`, `tempo`.
- Preservação de compatibilidade com `_FiltrosCompat`.

- [ ] **Step 4: Executar os novos testes de caracterização**

Run: `uv run --locked --all-extras pytest tests/test_caracterizacao_funcoes_puras.py -v`
Expected: PASS (todos os casos de teste devem passar contra a implementação atual de `main`).

- [ ] **Step 5: Executar suíte rápida de testes e linters**

Run: `make lint type-check && uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: 781+ testes aprovados, linters 100% limpos.

- [ ] **Step 6: Commit**

```bash
git add tests/test_caracterizacao_funcoes_puras.py
git commit --no-gpg-sign -m "test: adiciona testes de caracterizacao para funcoes-nucleo puras"
```

---

### Task 3: Testes de caracterização das funções-núcleo com I/O

**Files:**
- Create: `tests/test_caracterizacao_funcoes_io.py`

**Interfaces:**
- Consumes:
  - `epidemai.executor_generico.executar_query_spec_local`
  - `epidemai.claims_guard.construir_fact_pack`
  - `epidemai.roteador.avaliar_requisicao`
- Produces: Testes de congelamento de comportamento para as 3 funções com I/O / orquestração.

- [ ] **Step 1: Escrever os testes de caracterização para `executar_query_spec_local`**

Cobrir:
- Consulta escalar simples (total de casos) contra `settings.srag_db`.
- Consulta com agrupamento por dimensão (série temporal por ano).
- Consulta territorial com k-anonimato ativado (`suprimir_territorial=True`).
- Consulta com ano fora do snapshot (early exit seguro com aviso temporal).

- [ ] **Step 2: Escrever os testes de caracterização para `construir_fact_pack`**

Cobrir:
- Geração de claims de série temporal com períodos individuais.
- Geração de claims escalares (valor, numerador, denominador).
- Enriquecimento demográfico de vizinhança quando `bairros` e `sexo` estão presentes.
- Preservação da ordem e dos tipos das `ClaimTipada` no `FactPack`.

- [ ] **Step 3: Escrever os testes de caracterização para `avaliar_requisicao`**

Cobrir:
- Pergunta quantitativa de SRAG em Mossoró -> rota `DADOS`.
- Pergunta conceitual/metodológica de letalidade -> rota `DOCUMENTAL`.
- Pergunta de agravo fora do escopo da 2A (dengue) -> rota `FORA_DE_ESCOPO`.
- Pergunta territorial fora de Mossoró -> rota `FORA_DE_ESCOPO`.

- [ ] **Step 4: Executar os novos testes de caracterização**

Run: `uv run --locked --all-extras pytest tests/test_caracterizacao_funcoes_io.py -v`
Expected: PASS.

- [ ] **Step 5: Executar suíte rápida de testes e linters**

Run: `make lint type-check && uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: PASS (todos os testes verdes).

- [ ] **Step 6: Commit**

```bash
git add tests/test_caracterizacao_funcoes_io.py
git commit --no-gpg-sign -m "test: adiciona testes de caracterizacao para funcoes-nucleo com io"
```

---

### Task 4: Criar o módulo-folha `src/epidemai/padroes_consulta.py`

**Files:**
- Create: `src/epidemai/padroes_consulta.py`
- Create: `tests/test_padroes_consulta.py`

**Interfaces:**
- Consumes: Stdlib (`re`, `unicodedata`).
- Produces:
  - `_normalizar_texto(s: str) -> str`
  - `_OUTROS_AGRAVOS: dict[str, str]`
  - `_TERMOS_SRAG: set[str]`
  - `_PADROES_CONCEITUAIS: list[str]`
  - `_PADROES_DOCUMENTAL: list[str]`
  - `_PADROES_DADOS: list[str]`
  - `_AGRAVOS_SRAG_NUCLEO: set[str]`
  - `tem_intencao_conceitual_ou_documental(pergunta: str) -> bool`
  - `_eh_pergunta_dependente(pergunta: str, historico: list[dict] | None) -> bool`
  - Primitivas de parsing: `normalizar_bairro_slot`, `mapear_sexo_slot`.

- [ ] **Step 1: Escrever o teste unitário inicial em `tests/test_padroes_consulta.py`**

```python
from epidemai.padroes_consulta import (
    _normalizar_texto,
    _OUTROS_AGRAVOS,
    _TERMOS_SRAG,
    _AGRAVOS_SRAG_NUCLEO,
    tem_intencao_conceitual_ou_documental,
    _eh_pergunta_dependente,
)

def test_normalizar_texto_basico():
    assert _normalizar_texto("Óbitos em Mossoró!") == "obitos em mossoro!"

def test_intencao_conceitual():
    assert tem_intencao_conceitual_ou_documental("O que é letalidade?")
    assert not tem_intencao_conceitual_ou_documental("Quantos casos em 2024?")

def test_pergunta_dependente_sem_historico():
    assert not _eh_pergunta_dependente("E em 2023?", None)

def test_pergunta_dependente_com_historico():
    historico = [{"role": "user", "content": "Casos de SRAG em 2024"}]
    assert _eh_pergunta_dependente("E em 2023?", historico)
```

- [ ] **Step 2: Executar o teste para verificar falha (RED)**

Run: `uv run --locked --all-extras pytest tests/test_padroes_consulta.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'epidemai.padroes_consulta'`.

- [ ] **Step 3: Implementar `src/epidemai/padroes_consulta.py`**

Copiar verbatim de `roteador.py` e `pipeline.py`:
- `_normalizar_texto`
- `_OUTROS_AGRAVOS`
- `_TERMOS_SRAG`
- `_PADROES_CONCEITUAIS`
- `_PADROES_DOCUMENTAL`
- `_PADROES_DADOS`
- `tem_intencao_conceitual_ou_documental`
- `_AGRAVOS_SRAG_NUCLEO`
- `_eh_pergunta_dependente`
- Primitivas puras `normalizar_bairro_slot(bairro: str) -> str` e `mapear_sexo_slot(sexo: str) -> str`.
Adicionar `__all__` contendo todos os símbolos públicos e internos compartilhados.

- [ ] **Step 4: Executar o teste unitário (GREEN)**

Run: `uv run --locked --all-extras pytest tests/test_padroes_consulta.py -v`
Expected: PASS.

- [ ] **Step 5: Adicionar `epidemai.padroes_consulta` ao mypy estrito e validar linters**

Em `pyproject.toml`, adicionar `"epidemai.padroes_consulta"` em `[[tool.mypy.overrides]]`.
Em `Makefile`, adicionar `src/epidemai/padroes_consulta.py` ao comando `type-check`.
Run: `make lint type-check`
Expected: `All checks passed!` e mypy com `Success: no issues found in 12 source files`.

- [ ] **Step 6: Commit**

```bash
git add src/epidemai/padroes_consulta.py tests/test_padroes_consulta.py pyproject.toml Makefile
git commit --no-gpg-sign -m "feat(arquitetura): cria modulo-folha padroes_consulta com tipagem estrita"
```

---

### Task 5: Repontar imports internos para `padroes_consulta.py` e manter re-exports

**Files:**
- Modify: `src/epidemai/roteador.py:30-150, 460-465`
- Modify: `src/epidemai/pipeline.py:40-90`
- Modify: `src/epidemai/estado_conversacional.py:350-365, 560-570, 650-655, 705-715, 745-755`

**Interfaces:**
- Consumes: `epidemai.padroes_consulta`
- Produces: `roteador.py`, `pipeline.py` e `estado_conversacional.py` sem ciclos mútuos.

- [ ] **Step 1: Atualizar `src/epidemai/roteador.py`**

- Importar símbolos de `padroes_consulta.py`:
  `from .padroes_consulta import _normalizar_texto, _OUTROS_AGRAVOS, _TERMOS_SRAG, _PADROES_CONCEITUAIS, _PADROES_DOCUMENTAL, _PADROES_DADOS, tem_intencao_conceitual_ou_documental, _eh_pergunta_dependente`
- Na linha 462, substituir o lazy import `from .pipeline import _eh_pergunta_dependente` pelo símbolo já importado de `.padroes_consulta`.
- Manter re-exports dos símbolos em `roteador.py` para compatibilidade retroativa.

- [ ] **Step 2: Atualizar `src/epidemai/pipeline.py`**

- Substituir os imports de `.roteador` (linhas 43-48) por:
  `from .padroes_consulta import _normalizar_texto, _OUTROS_AGRAVOS, _PADROES_CONCEITUAIS, _TERMOS_SRAG, _AGRAVOS_SRAG_NUCLEO, _eh_pergunta_dependente`
- Manter re-exports em `pipeline.py` para garantir que `tests/test_pipeline.py:102` continue funcionando sem alteração.

- [ ] **Step 3: Atualizar `src/epidemai/estado_conversacional.py`**

Repontar os 5 locais de imports de `.roteador` para `.padroes_consulta`:
- Linha 358: `from .padroes_consulta import tem_intencao_conceitual_ou_documental, _PADROES_DADOS`
- Linha 563: substituir o import absoluto `from epidemai.roteador import tem_intencao_conceitual_ou_documental` por `from .padroes_consulta import tem_intencao_conceitual_ou_documental`
- Linha 652: `from .padroes_consulta import tem_intencao_conceitual_ou_documental, _PADROES_DADOS`
- Linha 708: `from .padroes_consulta import _OUTROS_AGRAVOS`
- Linha 749: `from .padroes_consulta import _PADROES_DADOS`

- [ ] **Step 4: Executar suíte de testes de caracterização e geral**

Run: `uv run --locked --all-extras pytest tests/test_caracterizacao_funcoes_puras.py tests/test_caracterizacao_funcoes_io.py tests/test_roteador.py tests/test_pipeline.py tests/test_estado_conversacional.py -v`
Expected: PASS.
Run: `make lint type-check && uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: 781+ testes aprovados.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/roteador.py src/epidemai/pipeline.py src/epidemai/estado_conversacional.py
git commit --no-gpg-sign -m "refactor(arquitetura): reponta imports para padroes_consulta quebrando ciclo roteador/pipeline/estado"
```

---

### Task 6: Mover `_CONDICAO_POR_CAPITULO` e `montar_contexto` para `paginas.py`

**Files:**
- Modify: `src/epidemai/paginas.py:80-120`
- Modify: `src/epidemai/indexar.py:80-115`
- Modify: `src/epidemai/index_contract.py:115-125`

**Interfaces:**
- Consumes: `src/epidemai/paginas.py`
- Produces: `montar_contexto` exportado por `paginas.py` e reexportado por `indexar.py`. `index_contract.py` não importa mais `indexar.py`.

- [ ] **Step 1: Adicionar `_CONDICAO_POR_CAPITULO` e `montar_contexto` em `src/epidemai/paginas.py`**

Mover a definição do dicionário `_CONDICAO_POR_CAPITULO` e a função `montar_contexto` para `src/epidemai/paginas.py`, utilizando `FICHAS` já presente no módulo.

- [ ] **Step 2: Atualizar `src/epidemai/indexar.py` para importar e reexportar de `paginas.py`**

Em `src/epidemai/indexar.py`:
`from .paginas import FICHAS, paginar, _CONDICAO_POR_CAPITULO, montar_contexto`
Remover a implementação duplicada em `indexar.py`.

- [ ] **Step 3: Repontar o import em `src/epidemai/index_contract.py`**

Na linha 119 de `src/epidemai/index_contract.py`:
Substituir:
`from .indexar import montar_contexto`
Por:
`from .paginas import montar_contexto`

- [ ] **Step 4: Executar testes de contrato de índice e indexação**

Run: `uv run --locked --all-extras pytest tests/test_index_contract.py tests/test_indexar_contexto.py tests/test_paginas.py -v`
Expected: PASS.
Run: `make lint type-check && uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: 781+ testes aprovados, linters limpos.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/paginas.py src/epidemai/indexar.py src/epidemai/index_contract.py
git commit --no-gpg-sign -m "refactor(arquitetura): move montar_contexto para paginas eliminando ciclo index_contract/indexar"
```

---

### Task 7: Ativar `make arquitetura` bloqueante e sincronizar com CI

**Files:**
- Modify: `.github/workflows/ci.yml:25-45`
- Test: Execução de `make arquitetura`

**Interfaces:**
- Consumes: `.importlinter`
- Produces: Gate de CI ativo contra reintrodução de ciclos e arestas proibidas.

- [ ] **Step 1: Executar `make arquitetura` localmente e validar que zero ciclos são reportados**

Run: `make arquitetura`
Expected:
```
Contracts: 4 kept, 0 broken.
SUCCESS
```

- [ ] **Step 2: Adicionar `make arquitetura` no workflow de CI (`.github/workflows/ci.yml`)**

Inserir a etapa após `make lint`:
```yaml
      - name: Verificar arquitetura de imports (DAG sem ciclos)
        run: make arquitetura
```

- [ ] **Step 3: Executar a suíte de verificação ferramental**

Run: `uv run --locked --all-extras pytest tests/test_ferramental_reprodutivel.py -v`
Expected: PASS (ou atualizar teste se ele asserir etapas estritas de CI).

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/ci.yml tests/test_ferramental_reprodutivel.py
git commit --no-gpg-sign -m "ci: ativa gate bloqueante de arquitetura no pipeline de ci"
```

---

### Task 8: Adicionar guarda contra enfraquecimento de testes (anti-test-masking)

**Files:**
- Modify: `Makefile:170-195`
- Create: `tests/test_integridade_suite.py`

**Interfaces:**
- Consumes: `git diff` contra `main`
- Produces: Alvo `verificar-integridade-testes` bloqueando remoções não autorizadas de testes ou asserções.

- [ ] **Step 1: Criar o teste de integridade da suíte em `tests/test_integridade_suite.py`**

```python
import subprocess
from pathlib import Path
import pytest

RAIZ = Path(__file__).resolve().parent.parent

def test_sem_remocao_de_testes_ou_asserts():
    if not (RAIZ / ".git").exists():
        pytest.skip("exige checkout git ativo")
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--unified=0", "main", "--", "tests/"],
            cwd=RAIZ,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("git indisponivel")
    remocoes = [
        linha for linha in diff.splitlines()
        if linha.startswith("-") and not linha.startswith("---")
        and any(termo in linha for termo in ("def test_", "assert "))
    ]
    assert remocoes == [], f"asserções ou testes existentes foram removidos ou alterados: {remocoes}"
```

- [ ] **Step 2: Adicionar comando correspondente no `Makefile`**

Em `Makefile`:
```makefile
verificar-testes:  ## garante que nenhuma assercao existente foi enfraquecida
	@uv run --locked --all-extras pytest tests/test_integridade_suite.py -v
```

- [ ] **Step 3: Executar o teste e toda a validação de qualidade**

Run: `make verificar-testes`
Expected: PASS.
Run: `make lint type-check arquitetura && uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: 782+ testes aprovados, zero ciclos, linters e tipagem 100% limpos.

- [ ] **Step 4: Commit**

```bash
git add tests/test_integridade_suite.py Makefile
git commit --no-gpg-sign -m "test(guarda): adiciona verificador de integridade e imutabilidade da suite de testes"
```
