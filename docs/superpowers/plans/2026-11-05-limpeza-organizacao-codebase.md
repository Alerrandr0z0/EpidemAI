# Limpeza e Organização da Codebase — Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remover dependências e código mortos, tirar artefatos reproduzíveis do Git, arquivar documentação histórica, endurecer a tipagem e eliminar a duplicação da fábrica de cross-encoder — sem mudar contratos HTTP nem comportamento clínico.

**Architecture:** Cinco camadas independentes e reversíveis: dependências → código morto/lint → higiene do repositório → documentação → tipagem/refactor. Cada tarefa termina com a suíte verde e um commit próprio.

**Tech Stack:** Python 3.12+, `uv` (lock hermético), `ruff`, `mypy`, `pytest`, Pydantic v2, FastAPI.

**Spec:** `docs/superpowers/specs/2026-11-05-limpeza-organizacao-codebase-design.md`

## Global Constraints

- Python `>=3.12`; todo comando roda com `uv run --locked --all-extras`.
- Branch de trabalho: `chore/limpeza-codebase`, criada a partir de `main`.
- Nenhuma rota, payload ou contrato HTTP pode mudar.
- Nenhum default clínico ou de recuperação pode mudar.
- A cada tarefa: `uv run --locked --all-extras pytest -m "not slow and not integration" -q` deve passar (773 testes) antes do commit.
- Commits em Conventional Commits, um por tarefa.
- `docs/PENDENCIAS.md` e os PDFs do corpus **não** são movidos nem reescritos.

## Review Focus

- **Dependência indireta:** `lxml` não tem `import lxml` (é string no BeautifulSoup) e `torchvision` vem do `docling`. A guarda da Task 1 precisa de allowlist explícita, senão remove algo que quebra em runtime.
- **Artefato ainda referenciado:** os `idx_*.db`/`*.npy` podem ser citados por experimentos ou docs. A Task 5 confere com `grep` antes e depois de destrackear.
- **Link de documentação morto:** mover docs sem atualizar `README.md`, `Makefile`, `src/` e `experiments/` quebra navegação. A Task 6 adiciona um teste que varre essas fontes.
- **Autofix do Ruff removendo import de efeito colateral:** `import torch`/`import uvicorn` podem existir por registro ou por uso em `__main__`. A Task 4 roda a suíte completa depois do autofix.
- **Refactor do reranker mudando janela/dtype:** extrair a fábrica pode alterar `max_length` ou `model_kwargs`. A Task 9 fixa esses valores em teste com `CrossEncoder` falso.

---

### Task 1: Guarda de dependências + remoção do `fastembed`

**Files:**
- Create: `tests/test_dependencias_declaradas.py`
- Modify: `pyproject.toml` (bloco `dependencies`)
- Modify: `uv.lock` (gerado por `uv lock`)

**Interfaces:**
- Consumes: nada.
- Produces: `test_toda_dependencia_runtime_e_importada`, usado pelas Tasks 1 e 2.

- [ ] **Step 1: Escrever o teste que falha**

```python
"""Toda dependência de runtime precisa ter import real em algum lugar do repo."""
from __future__ import annotations

import ast
import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

MAPA = {
    "PyStemmer": "Stemmer",
    "beautifulsoup4": "bs4",
    "sentence-transformers": "sentence_transformers",
}

PERMITIDAS = {
    "lxml": "parser passado como string ao BeautifulSoup em deepsearch.py",
    "torchvision": "docling depende; fixado no índice CPU por tool.uv.sources",
}


def _dependencias_runtime() -> list[str]:
    dados = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))
    nomes = []
    for bruta in dados["project"]["dependencies"]:
        nome = bruta.split("[")[0].split(">")[0].split("=")[0].split("<")[0].strip()
        nomes.append(nome)
    return nomes


def _modulos_importados() -> set[str]:
    modulos: set[str] = set()
    for pasta in ("src", "experiments", "tests"):
        for arq in (RAIZ / pasta).rglob("*.py"):
            try:
                arvore = ast.parse(arq.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            for no in ast.walk(arvore):
                if isinstance(no, ast.Import):
                    modulos.update(a.name.split(".")[0] for a in no.names)
                elif isinstance(no, ast.ImportFrom) and no.module and no.level == 0:
                    modulos.add(no.module.split(".")[0])
    return modulos


def test_toda_dependencia_runtime_e_importada() -> None:
    importados = _modulos_importados()
    sem_uso = []
    for dep in _dependencias_runtime():
        if dep in PERMITIDAS:
            continue
        modulo = MAPA.get(dep, dep.replace("-", "_"))
        if modulo not in importados:
            sem_uso.append(dep)
    assert sem_uso == [], f"dependências declaradas sem import: {sem_uso}"
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `uv run --locked --all-extras pytest tests/test_dependencias_declaradas.py -v`
Expected: FAIL com `dependências declaradas sem import: ['fastembed']`.

- [ ] **Step 3: Remover `fastembed` de `pyproject.toml`**

Remover a linha `"fastembed>=0.7",` do bloco `[project].dependencies`. Não mexer em `onnxruntime` (Task 2) nem em `torchvision`/`lxml`.

- [ ] **Step 4: Regenerar o lock**

Run: `uv lock`
Expected: lock atualizado; nenhuma menção a `fastembed` em `uv.lock`.

Verificação: `uv tree --locked --invert --package fastembed` deve falhar com "package not found".

- [ ] **Step 5: Rodar o teste e a suíte**

Run: `uv run --locked --all-extras pytest tests/test_dependencias_declaradas.py -v`
Expected: PASS.

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `774 passed` (um teste novo).

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock tests/test_dependencias_declaradas.py
git commit -m "chore(deps): remove fastembed sem uso e adiciona guarda de dependencias declaradas"
```

---

### Task 2: Mover `onnxruntime` para o extra `dev`

**Files:**
- Modify: `pyproject.toml`
- Modify: `uv.lock`
- Modify: `tests/test_dependencias_declaradas.py`

**Interfaces:**
- Consumes: `test_toda_dependencia_runtime_e_importada` da Task 1.
- Produces: garantia `test_onnxruntime_e_dependencia_de_desenvolvimento`.

- [ ] **Step 1: Escrever o teste que falha**

Adicionar ao fim de `tests/test_dependencias_declaradas.py`:

```python
def test_onnxruntime_e_dependencia_de_desenvolvimento() -> None:
    dados = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))
    runtime = dados["project"]["dependencies"]
    dev = dados["project"]["optional-dependencies"]["dev"]
    assert not any(d.startswith("onnxruntime") for d in runtime)
    assert any(d.startswith("onnxruntime") for d in dev)
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `uv run --locked --all-extras pytest tests/test_dependencias_declaradas.py::test_onnxruntime_e_dependencia_de_desenvolvimento -v`
Expected: FAIL porque `onnxruntime` ainda está em `dependencies`.

- [ ] **Step 3: Mover no `pyproject.toml`**

Remover `"onnxruntime>=1.19",` de `[project].dependencies` e adicionar `"onnxruntime>=1.19",` ao extra `dev`.

- [ ] **Step 4: Regenerar o lock e validar**

Run: `uv lock`
Expected: lock válido; `onnxruntime` continua no grafo por ser extra `dev`, mas não é dependência de runtime.

Run: `uv run --locked --all-extras pytest tests/test_dependencias_declaradas.py -v`
Expected: PASS (os dois testes).

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `775 passed`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock tests/test_dependencias_declaradas.py
git commit -m "chore(deps): move onnxruntime para o extra dev"
```

---

### Task 3: Remover `tool_definition.py` (código morto)

**Files:**
- Delete: `src/epidemai/tool_definition.py`
- Modify: `tests/test_consulta_dados.py` (remover `test_tool_definition_srag_schema_valido`)

**Interfaces:**
- Consumes: nada.
- Produces: nada.

- [ ] **Step 1: Confirmar que não há uso de produção**

Run: `grep -rn "tool_definition\|obter_tool_definition_srag" src experiments --include='*.py'`
Expected: só `src/epidemai/tool_definition.py` (a própria definição). Se aparecer outro arquivo, parar e reavaliar.

- [ ] **Step 2: Remover o teste e o módulo**

Remover de `tests/test_consulta_dados.py` a função inteira:

```python
def test_tool_definition_srag_schema_valido():
    from epidemai.tool_definition import obter_tool_definition_srag

    tool = obter_tool_definition_srag()
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "consultar_dados_srag"
    params = tool["function"]["parameters"]
    assert "medida" in params["properties"]
    assert "filtros" in params["properties"]
```

Run: `git rm src/epidemai/tool_definition.py`

- [ ] **Step 3: Rodar a suíte**

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `774 passed` (um teste a menos).

- [ ] **Step 4: Commit**

```bash
git add tests/test_consulta_dados.py
git commit -m "chore: remove tool_definition sem uso de producao"
```

---

### Task 4: Ratchet do Ruff F e limpeza de imports/variáveis

**Files:**
- Modify: `Makefile` (alvo `lint`)
- Modify: `src/epidemai/cartao.py`
- Modify: `src/epidemai/deepsearch.py`
- Modify: `src/epidemai/indexar.py`
- Modify: `src/epidemai/paginas.py`
- Modify: `src/epidemai/semantica.py`
- Modify: `src/epidemai/estado_conversacional.py`
- Modify: `src/epidemai/wrapper_litert.py`
- Modify: `experiments/groundtruth.py`
- Modify: arquivos de `tests/` apontados pelo Ruff

**Interfaces:**
- Consumes: nada.
- Produces: `make lint` passa a bloquear `F401`, `F811` e `F841`.

- [ ] **Step 1: Listar o estado atual**

Run: `uv run --locked --all-extras ruff check src tests experiments --select F401,F811,F841 --output-format concise`
Expected: 30+ achados (19 F401, 6 F841, 5 F811).

- [ ] **Step 2: Aplicar os autofixes seguros**

Run: `uv run --locked --all-extras ruff check src tests experiments --select F401,F811 --fix`
Expected: imports não usados e redefinições removidos; restam só F841.

- [ ] **Step 3: Corrigir os F841 manualmente**

- `src/epidemai/cartao.py`: remover as três atribuições a `tempo_raw` (linhas 17, 21 e 25) e a linha `epi_data = metadados.get("snapshot_epi_ate", "N/D")` (linha 285).
- `src/epidemai/deepsearch.py`: remover `texto = prefixo + corpo` (linha 366); `tamanho` e `blocos.append(...)` permanecem.
- `src/epidemai/indexar.py`: trocar `aceitos, front = 0, 0` por `aceitos = 0`.
- Se o Ruff apontar outro F841, remover a atribuição ou usar o valor; não silenciar com `# noqa`.

- [ ] **Step 4: Endurecer o `make lint`**

Em `Makefile`, trocar a linha do alvo `lint` por:

```make
lint:  ## regras iniciais de alto sinal em todo o repositório
	@uv run --locked --all-extras ruff check src tests experiments --select E9,F63,F7,F82,F401,F811,F841
```

- [ ] **Step 5: Rodar lint e suíte completa**

Run: `make lint`
Expected: `All checks passed!`

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `774 passed`.

- [ ] **Step 6: Commit**

```bash
git add Makefile src tests experiments
git commit -m "chore(lint): remove imports e variaveis mortas e bloqueia regressao F"
```

---

### Task 5: Higiene do repositório e limpeza local explícita

**Files:**
- Create: `tests/test_higiene_repositorio.py`
- Modify: `.gitignore`
- Modify: `Makefile` (novo alvo `limpar-legado`)
- Remove do índice: `data/sweep/idx_150.db`, `data/sweep/idx_250.db`, `data/sweep/idx_350.db`, `data/sweep/cache/*.npy`

**Interfaces:**
- Consumes: nada.
- Produces: `test_sem_artefatos_binarios_versionados` e o alvo `make limpar-legado CONFIRMAR=1`.

- [ ] **Step 1: Escrever o teste que falha**

```python
"""Artefatos reproduzíveis não podem ser versionados."""
from __future__ import annotations

import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PROIBIDAS = (".db", ".npy", ".blob")


def _rastreados() -> list[str]:
    saida = subprocess.check_output(["git", "ls-files"], cwd=RAIZ, text=True)
    return saida.splitlines()


def test_sem_artefatos_binarios_versionados() -> None:
    ruins = [f for f in _rastreados() if f.endswith(PROIBIDAS)]
    assert ruins == [], f"artefatos versionados: {ruins}"


def test_sem_pycache_versionado() -> None:
    ruins = [f for f in _rastreados() if "__pycache__" in f]
    assert ruins == [], f"cache versionado: {ruins}"
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `uv run --locked --all-extras pytest tests/test_higiene_repositorio.py -v`
Expected: FAIL listando `data/sweep/idx_150.db`, `idx_250.db`, `idx_350.db` e os dois `.npy`.

- [ ] **Step 3: Conferir que nada referencia os artefatos**

Run: `grep -rn "idx_150\|idx_250\|idx_350\|emb_bekko-embedding-v1-a25m_b776d0f2f4b7fe57\|emb_bekko-embedding-v1-a25m_c4bde66370041973" --include='*.py' --include='*.md' --include='Makefile' . | grep -v '\.venv'`
Expected: nenhuma referência de código; se houver referência em doc histórico, ela será atualizada na Task 7.

- [ ] **Step 4: Destrackear e ignorar**

```bash
git rm --cached data/sweep/idx_150.db data/sweep/idx_250.db data/sweep/idx_350.db
git rm --cached data/sweep/cache/emb_bekko-embedding-v1-a25m_b776d0f2f4b7fe57.npy
git rm --cached data/sweep/cache/emb_bekko-embedding-v1-a25m_c4bde66370041973.npy
```

Adicionar ao `.gitignore`:

```gitignore
# artefatos reproduzíveis de sweep (regerados por make indexar/avaliar)
data/sweep/*.db
data/sweep/cache/
```

- [ ] **Step 5: Criar o alvo de limpeza local**

Adicionar ao `Makefile` (e ao `.PHONY`):

```make
limpar-legado:  ## remove artefatos locais nao versionados (exige CONFIRMAR=1)
	@test "$(CONFIRMAR)" = "1" || { echo "  nada removido. Rode: make limpar-legado CONFIRMAR=1"; exit 1; }
	@rm -f data/epidemai_v4_backup.db data/pool.json data/sweep/idx_*.db
	@rm -rf data/sweep/cache
	@find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache .mypy_cache .ruff_cache
	@echo "  legado local removido"
```

- [ ] **Step 6: Validar**

Run: `make limpar-legado`
Expected: mensagem `nada removido` e exit 1, sem apagar nada.

Run: `uv run --locked --all-extras pytest tests/test_higiene_repositorio.py -v`
Expected: PASS.

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `776 passed` (dois testes novos).

- [ ] **Step 7: Commit**

```bash
git add .gitignore Makefile tests/test_higiene_repositorio.py
git commit -m "chore(repo): destrackeia artefatos de sweep e adiciona limpeza local explicita"
```

---

### Task 6: Guarda de referências de documentação

**Files:**
- Create: `tests/test_docs_referencias.py`
- Modify: `src/epidemai/config.py:96`

**Interfaces:**
- Consumes: nada.
- Produces: `test_referencias_de_docs_existem`.

- [ ] **Step 1: Escrever o teste que falha**

```python
"""Links para docs em código, README e Makefile precisam existir."""
from __future__ import annotations

import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PADRAO = re.compile(r"docs/[A-Za-z0-9_./-]+\.(?:md|json|pdf|txt)")
FONTES = [
    RAIZ / "README.md",
    RAIZ / "Makefile",
    *sorted((RAIZ / "src").rglob("*.py")),
    *sorted((RAIZ / "experiments").rglob("*.py")),
]


def _referencias() -> set[str]:
    refs: set[str] = set()
    for arq in FONTES:
        if arq.exists():
            refs.update(PADRAO.findall(arq.read_text(encoding="utf-8")))
    return refs


def test_referencias_de_docs_existem() -> None:
    ausentes = sorted(r for r in _referencias() if not (RAIZ / r).exists())
    assert ausentes == [], f"referências mortas: {ausentes}"
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `uv run --locked --all-extras pytest tests/test_docs_referencias.py -v`
Expected: FAIL com `docs/CROSS_ENCODER_SELECAO.md`.

- [ ] **Step 3: Corrigir a referência em `config.py`**

Trocar o comentário da linha 96 por:

```python
    # PENDENCIAS §22/§39 (docs/PENDENCIAS.md).
```

Não criar o arquivo ausente: ele nunca existiu no repositório.

- [ ] **Step 4: Rodar e validar**

Run: `uv run --locked --all-extras pytest tests/test_docs_referencias.py -v`
Expected: PASS.

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `777 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/config.py tests/test_docs_referencias.py
git commit -m "chore(docs): corrige referencia morta e adiciona guarda de links"
```

---

### Task 7: Arquivar documentação histórica e criar índice

**Files:**
- Create: `docs/README.md`
- Move: docs datados de 2026-11 para `docs/archive/2026-11/`
- Move: planos/specs/reports superpowers até 2026-10-31 para `docs/archive/superpowers/`
- Modify: referências internas em `docs/PENDENCIAS.md` e `docs/archive/2026-11/FATIA2_CONTRATO.md`

**Interfaces:**
- Consumes: `test_referencias_de_docs_existem` da Task 6.
- Produces: `docs/README.md` como índice; `docs/archive/` como histórico.

- [ ] **Step 1: Criar a estrutura**

```bash
mkdir -p docs/archive/2026-11 docs/archive/superpowers/plans \
         docs/archive/superpowers/specs docs/archive/superpowers/reports
```

- [ ] **Step 2: Mover os documentos datados**

```bash
git mv docs/AVALIACAO_E_BENCHMARK_2026-11-03.md docs/archive/2026-11/
git mv docs/BENCHMARK_BACKENDS_RERANKER.md docs/archive/2026-11/
git mv docs/EXPERIMENTOS_QUALIDADE_2026-11-03.md docs/archive/2026-11/
git mv docs/FATIA2_CONTRATO.md docs/archive/2026-11/
git mv docs/INVESTIGACAO_CONTEXTUAL_RETRIEVAL_2026-11-03.md docs/archive/2026-11/
git mv docs/INVESTIGACAO_ENTITY_RAG_2026-11-03.md docs/archive/2026-11/
git mv docs/REVIEW_QUALIDADE_ARQUITETURA_2026-11-03.md docs/archive/2026-11/
git mv docs/REVISAO_PENDENCIAS_2026-11-04.md docs/archive/2026-11/
```

Não mover `docs/PENDENCIAS.md`, `docs/QUALIDADE_ESCOPO_INICIAL.md` nem os PDFs.

- [ ] **Step 3: Arquivar planos/specs/reports até 2026-10-31**

```bash
git mv docs/superpowers/plans/2026-10-*.md docs/archive/superpowers/plans/
git mv docs/superpowers/specs/2026-10-*.md docs/archive/superpowers/specs/
git mv docs/superpowers/reports/2026-10-*.md docs/archive/superpowers/reports/
```

Manter em `docs/superpowers/` apenas os artefatos de 2026-11.

- [ ] **Step 4: Atualizar referências internas**

Run: `grep -rn "AVALIACAO_E_BENCHMARK\|BENCHMARK_BACKENDS_RERANKER\|EXPERIMENTOS_QUALIDADE\|FATIA2_CONTRATO\|INVESTIGACAO_CONTEXTUAL\|INVESTIGACAO_ENTITY\|REVIEW_QUALIDADE\|REVISAO_PENDENCIAS\|FATIA2_REVISAO\|CROSS_ENCODER_SELECAO" docs README.md src experiments Makefile --include='*.md' --include='*.py' --include='Makefile'`
Expected: lista de referências. Atualizar cada uma para o novo caminho (`docs/archive/2026-11/...`) ou para `docs/PENDENCIAS.md` quando o destino original nunca existiu.

- [ ] **Step 5: Criar `docs/README.md`**

```markdown
# Documentação

## Vivo

- `PENDENCIAS.md` — diário de medições e pendências abertas.
- `QUALIDADE_ESCOPO_INICIAL.md` — escopo do programa de qualidade.
- PDFs — corpus dos Guias de Vigilância (entrada da indexação).

## Histórico

- `archive/2026-11/` — investigações, revisões e benchmarks datados.
- `archive/superpowers/` — planos, specs e relatórios concluídos até 2026-10-31.

## Processo

- `superpowers/plans/` e `superpowers/specs/` — trabalho em andamento (2026-11+).
```

- [ ] **Step 6: Rodar guarda de links e suíte**

Run: `uv run --locked --all-extras pytest tests/test_docs_referencias.py -v`
Expected: PASS.

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `777 passed`.

- [ ] **Step 7: Commit**

```bash
git add -A docs README.md src experiments Makefile
git commit -m "docs: arquiva documentacao historica e cria indice de docs"
```

---

### Task 8: Endurecer o mypy para 10 módulos

**Files:**
- Modify: `pyproject.toml` (`[[tool.mypy.overrides]]`)
- Modify: `Makefile` (alvo `type-check`)
- Modify: `src/epidemai/query_spec.py:22,238`
- Modify: `src/epidemai/compat.py:49,69,108`

**Interfaces:**
- Consumes: nada.
- Produces: `make type-check` cobrindo os mesmos 10 módulos do override.

- [ ] **Step 1: Adicionar os módulos ao override**

Substituir o bloco `[[tool.mypy.overrides]]` por:

```toml
[[tool.mypy.overrides]]
module = [
    "epidemai.guard",
    "epidemai.context",
    "epidemai.config",
    "epidemai.telemetria",
    "epidemai.index_contract",
    "epidemai.db_utils",
    "epidemai.registro_campos",
    "epidemai.campos_ativos",
    "epidemai.query_spec",
    "epidemai.compat",
]
disallow_untyped_defs = true
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `uv run --locked --all-extras mypy --follow-imports=skip --ignore-missing-imports src/epidemai/query_spec.py src/epidemai/compat.py`
Expected: FAIL em `query_spec.py:238` (Literal) e `compat.py` (3 funções sem anotação).

- [ ] **Step 3: Corrigir `query_spec.py`**

Trocar:

```python
CONTRATO_VERSAO_QUERY_SPEC = "1.0.0"
```

por:

```python
CONTRATO_VERSAO_QUERY_SPEC: Final[Literal["1.0.0"]] = "1.0.0"
```

Adicionar `Final` ao import de `typing`.

- [ ] **Step 4: Corrigir `compat.py`**

Anotar as três funções (sem alterar o corpo):

```python
def _get_extended_attention_mask(
    self: Any, attention_mask: Any, input_shape: Any,
    device: Any = None, dtype: Any = None,
) -> Any:
```

```python
def _reconstruir_buffers_nao_persistentes(modelo: Any) -> list[str]:
```

```python
def consertar_gte(modelo: Any) -> list[str]:
```

Adicionar `from typing import Any` se ainda não existir.

- [ ] **Step 5: Atualizar o `make type-check`**

```make
type-check:  ## tipagem incremental dos contratos; imports externos ignorados
	@uv run --locked --all-extras mypy --follow-imports=skip --ignore-missing-imports \
	  src/epidemai/config.py src/epidemai/guard.py src/epidemai/context.py \
	  src/epidemai/telemetria.py src/epidemai/index_contract.py \
	  src/epidemai/db_utils.py src/epidemai/registro_campos.py \
	  src/epidemai/campos_ativos.py src/epidemai/query_spec.py src/epidemai/compat.py
```

- [ ] **Step 6: Validar**

Run: `make type-check`
Expected: `Success: no issues found in 10 source files`.

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `777 passed`.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml Makefile src/epidemai/query_spec.py src/epidemai/compat.py
git commit -m "chore(types): expande mypy estrito para dez modulos"
```

---

### Task 9: Extrair a fábrica de cross-encoder para `reranker.py`

**Files:**
- Create: `src/epidemai/reranker.py`
- Create: `tests/test_reranker_modulo.py`
- Modify: `src/epidemai/retrieval.py:385-431`
- Modify: `src/epidemai/deepsearch.py:320-331`

**Interfaces:**
- Consumes: `Settings.cross_encoder_model`, `Settings.rerank_trust_remote`, `Settings.rerank_max_length`, `Settings.rerank_dtype`.
- Produces: `criar_cross_encoder(nome: str, *, trust_remote: bool = False, max_length: int = 0, dtype: str = "") -> Any`.

- [ ] **Step 1: Escrever o teste que falha**

```python
"""A fábrica de cross-encoder preserva janela, dtype e shims."""
from __future__ import annotations

import sys
import types


class _FakeConfig:
    max_position_embeddings = 514


class _FakeModel:
    config = _FakeConfig()


class _FakeCrossEncoder:
    chamadas: list[tuple[str, dict]] = []
    max_seq_length = 0

    def __init__(self, nome: str, **kwargs):
        self.nome = nome
        self.kwargs = kwargs
        self.model = _FakeModel()
        self.max_seq_length = kwargs.get("max_length", 0)
        type(self).chamadas.append((nome, kwargs))


def _instalar_fake(monkeypatch):
    modulo = types.ModuleType("sentence_transformers")
    modulo.CrossEncoder = _FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", modulo)
    _FakeCrossEncoder.chamadas.clear()


def test_passa_dtype_e_max_length(monkeypatch):
    _instalar_fake(monkeypatch)
    from epidemai.reranker import criar_cross_encoder

    criar_cross_encoder("modelo", max_length=512, dtype="float32")
    _, kwargs = _FakeCrossEncoder.chamadas[-1]
    assert kwargs["max_length"] == 512
    assert kwargs["model_kwargs"] == {"dtype": "float32"}
    assert kwargs["trust_remote_code"] is False


def test_limita_janela_ao_max_position_embeddings(monkeypatch):
    _instalar_fake(monkeypatch)
    from epidemai.reranker import criar_cross_encoder

    ce = criar_cross_encoder("modelo", max_length=600)
    assert ce.max_seq_length == 512


def test_gte_recebe_conserto(monkeypatch):
    _instalar_fake(monkeypatch)
    import epidemai.compat as compat

    visto = {}
    monkeypatch.setattr(compat, "consertar_gte", lambda modelo: visto.setdefault("modelo", modelo))
    from epidemai.reranker import criar_cross_encoder

    ce = criar_cross_encoder("gte-multilingual-reranker-base", max_length=512)
    assert visto["modelo"] is ce.model


def test_trust_remote_aplica_shims(monkeypatch):
    _instalar_fake(monkeypatch)
    import epidemai.compat as compat

    chamado = {"valor": False}
    monkeypatch.setattr(compat, "aplicar_shims", lambda: chamado.update(valor=True))
    from epidemai.reranker import criar_cross_encoder

    criar_cross_encoder("modelo", trust_remote=True)
    assert chamado["valor"] is True
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `uv run --locked --all-extras pytest tests/test_reranker_modulo.py -v`
Expected: FAIL com `ModuleNotFoundError: No module named 'epidemai.reranker'`.

- [ ] **Step 3: Criar `src/epidemai/reranker.py`**

Mover **verbatim** o corpo de `Retriever._ce` (linhas 399-430 de `retrieval.py`), sem o cache:

```python
"""Fábrica única de cross-encoders usada por retrieval e deepsearch."""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


def criar_cross_encoder(
    nome: str,
    *,
    trust_remote: bool = False,
    max_length: int = 0,
    dtype: str = "",
) -> Any:
    """CrossEncoder com janela real, dtype explícito e compat transformers-5."""
    from sentence_transformers import CrossEncoder

    if trust_remote:
        from .compat import aplicar_shims
        aplicar_shims()
    extra: dict[str, Any] = {"max_length": max_length} if max_length else {}
    if dtype:
        extra["model_kwargs"] = {"dtype": dtype}
    ce = CrossEncoder(nome, trust_remote_code=trust_remote, **extra)
    mpe = getattr(getattr(ce, "model", None), "config", None)
    mpe = getattr(mpe, "max_position_embeddings", 0) or 0
    atual = (getattr(ce, "max_seq_length", None)
             or getattr(ce, "max_length", None) or 0)
    if mpe and atual > mpe - 2:
        log.info("cross-encoder %s: janela %d -> %d (janela real)", nome, atual, mpe - 2)
        if hasattr(type(ce), "max_seq_length"):
            ce.max_seq_length = mpe - 2
        else:
            ce.max_length = mpe - 2
    if "gte-multilingual" in nome:
        from .compat import consertar_gte
        consertar_gte(ce.model)
    return ce
```

- [ ] **Step 4: Fazer `Retriever._ce` delegar**

Substituir o corpo de `_ce` (mantendo a docstring e o cache) por:

```python
    def _ce(self, nome: str, trust: bool, max_len: int, dtype: str | None = None):
        cache = getattr(self, "_ce_models", None)
        if cache is None:      # construções manuais (avaliar.py) sem __init__
            cache = self._ce_models = {}
        if nome not in cache:
            cache[nome] = reranker.criar_cross_encoder(
                nome,
                trust_remote=trust,
                max_length=max_len,
                dtype=dtype or getattr(self.cfg, "rerank_dtype", ""),
            )
        return cache[nome]
```

Adicionar `from . import reranker` no bloco de imports de `retrieval.py`.

- [ ] **Step 5: Fazer `deepsearch._Reranker._modelo` delegar**

Substituir o método por:

```python
    def _modelo(self):
        import torch
        torch.set_num_threads(4)
        ce = reranker.criar_cross_encoder(
            self.cfg.cross_encoder_model,
            trust_remote=self.cfg.rerank_trust_remote,
            max_length=self.cfg.rerank_max_length,
            dtype=self.cfg.rerank_dtype,
        )
        _Reranker._ce = ce
        return ce
```

Adicionar `from . import reranker` no bloco de imports de `deepsearch.py`.

- [ ] **Step 6: Rodar testes do módulo e a suíte**

Run: `uv run --locked --all-extras pytest tests/test_reranker_modulo.py tests/test_retrieval.py tests/test_openvino.py tests/test_deepsearch.py -v`
Expected: PASS.

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `781 passed` (quatro testes novos).

- [ ] **Step 7: Commit**

```bash
git add src/epidemai/reranker.py src/epidemai/retrieval.py src/epidemai/deepsearch.py tests/test_reranker_modulo.py
git commit -m "refactor(rerank): extrai fabrica unica de cross-encoder"
```

---

### Task 10: Atualizar o README e validar o pacote

**Files:**
- Modify: `README.md` (seção "Estrutura")
- Modify: `docs/README.md` se a estrutura mudar

**Interfaces:**
- Consumes: todas as tarefas anteriores.
- Produces: documentação coerente e build validado.

- [ ] **Step 1: Atualizar a seção "Estrutura" do README**

Incluir `reranker.py` na lista de `src/epidemai/`, `docs/archive/` e o novo alvo `make limpar-legado`. Remover qualquer menção a `fastembed`/ColBERT como dependência instalada.

- [ ] **Step 2: Rodar a validação completa**

Run: `make lint`
Expected: `All checks passed!`

Run: `make format-check`
Expected: `1 file already formatted`.

Run: `make type-check`
Expected: `Success: no issues found in 10 source files`.

Run: `uv lock --check`
Expected: `Resolved ... in ...ms` (lock em dia).

Run: `uv run --locked --all-extras pytest -m "not slow and not integration" -q`
Expected: `781 passed`.

Run: `uv build`
Expected: wheel e sdist criados em `dist/`.

- [ ] **Step 3: Commit**

```bash
git add README.md docs/README.md
git commit -m "docs: atualiza estrutura e comandos apos limpeza"
```

---

## Verificação final (fora das tarefas)

Antes de abrir PR ou mergear, rodar também:

```bash
make audit
uv run --locked --all-extras pytest -q
uv lock --project tools/openvino-export --check
```

O último comando confirma que o subprojeto `tools/openvino-export` continua com lock isolado e válido.
