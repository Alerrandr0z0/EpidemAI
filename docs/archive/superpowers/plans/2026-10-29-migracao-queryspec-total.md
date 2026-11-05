# Migração Total de Contrato (QuerySpec) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminar o contrato `Consulta` v0.1 e a pilha legada, fazendo todo o sistema conversar em `QuerySpec` v1.0, com um único executor e sem perda das validações fail-closed nem da semântica do envelope.

**Architecture:** Extrair primeiro a kernel de vocabulário/DB/SQL de `consulta.py` para módulos planos dedicados; fechar os gaps de validação no `QuerySpec`; canonicalizar o envelope de resultado no executor genérico; migrar os produtores (resolvedor e estado conversacional) para `QuerySpec`; dividir o `analitico.py`; e só então deletar `consulta.py` e `adaptador_legado.py`. Cada tarefa mantém a suíte verde.

**Tech Stack:** Python 3.12, Pydantic v2, SQLite, pytest, FastAPI.

**Spec:** `docs/superpowers/specs/2026-10-29-migracao-queryspec-total-design.md`

## Global Constraints

- Suíte completa: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q` — deve ficar 444/444 verde ao final de cada tarefa (com testes substituídos quando o objeto testado morre).
- Contrato `QuerySpec` permanece `extra="forbid"`; `contrato_versao` é `"1.0.0"`.
- Nenhum bairro inválido pode virar filtro que casa zero linhas em silêncio: `canonical_bairro` levanta `ValueError` para label desconhecido.
- `api.py` mantém a linha `from .analitico import processar_requisicao_analitica, responder_analitico_stream`.
- `processar_requisicao_analitica` e `responder_analitico_stream` mantêm assinaturas e rotas atuais.
- Constantes numéricas de domínio copiadas verbatim do código atual: `LIMIAR_K_ANONIMATO = 5`, `LIMIAR_DENOMINADOR_PEQUENO`, `LIMIAR_DIAS_DESATUALIZADO`, `CATALOGO_VERSAO`.
- `construir_fact_pack` continua lendo `resultado["consulta"]["filtros"]` e `resultado["consulta"]["dimensoes"]` do envelope.
- Os 30 perguntas-ouro (`data/perguntas_ouro_dados.json`) devem passar pelo path novo ao final.

## Review Focus

- **Bairro com typo/variação** (`"CENTROO"`, `"ZONA RURAL"`, `"SITIO MAISA"`): o usuário espera erro explícito ou consolidação rural; nunca `0 casos` silencioso.
- **Combinação `anos_epi` + período explícito**: espera-se `ValidationError` ("use um ou outro"), não interseção silenciosa.
- **Idade exata e faixa simultâneas / dimensão duplicada / ordenação por campo fora do SELECT**: espera-se erro na construção do spec.
- **Cartão e FactPack após a migração**: rótulos devem continuar humanizados (`"Casos confirmados"`, `"Letalidade..."`), nunca `"contagem_condicional"` ou `"casos (CLASSI_FIN)"`.
- **Letalidade com denominador zero**: motivo específico (`sem_casos_encerrados` / `sem_casos_notificados`) e selo `SEM_RESPOSTA`, não motivo genérico.
- **Multi-turno conversacional**: herança de filtros e troca de dimensão continuam funcionando com o spec materializado no fim do turno.

---

### Task 1: Kernel de vocabulário

**Files:**
- Create: `src/epidemai/vocabulario.py`
- Modify: `src/epidemai/consulta.py` (substituir definições por imports/re-exports)
- Modify: `src/epidemai/query_spec.py:15` (importar de `vocabulario`)
- Test: `tests/test_vocabulario.py`

**Interfaces:**
- Consumes: nada.
- Produces: `vocabulario.py` exporta `MetricaID`, `DimensaoID`, `DefinicaoMetrica`, `CATALOGO_METRICAS`, `CATALOGO_VERSAO`, `CONTRATO_VERSAO`, `NOMES_CLASSI_FIN`, `CONFIRMED_CLASSI_FIN`, `VALID_CLASSI_FIN`, `DEATH_OUTCOMES`, `VENTILACAO_CODES`, `OFFICIAL_BAIRROS`, `SUB_BAIRRO_TO_BAIRRO_MAP`, `RURAL_AGGREGATE_LABEL`, `MISSING_BAIRRO_LABEL`, `BAIRRO_LABELS`, `Escopo`, `Ordenacao`, `canonical_bairro(valor: str) -> str` (antes `_canonical_bairro`), `sem_acento(texto: str) -> str` (antes `_sem_acento`), `ModeloFechado` (antes `_ModeloFechado`).

- [ ] **Step 1: Escrever testes que fixam o vocabulário**

```python
# tests/test_vocabulario.py
import pytest
from epidemai.vocabulario import (
    MetricaID, DimensaoID, OFFICIAL_BAIRROS, canonical_bairro, CATALOGO_METRICAS,
)

def test_canonicaliza_sub_localidades_rurais():
    for entrada in ("ZONA RURAL", "AREA RURAL", "SITIO MAISA"):
        assert canonical_bairro(entrada) == "AREA RURAL DE MOSSORO"

def test_bairro_desconhecido_falha_fechado():
    with pytest.raises(ValueError):
        canonical_bairro("CENTROO")

def test_catalogo_cobre_as_nove_metricas():
    assert {m.value for m in MetricaID} <= set(CATALOGO_METRICAS)
    assert {d.value for d in DimensaoID}  # enum não vazio
    assert "CENTRO" in OFFICIAL_BAIRROS
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_vocabulario.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'epidemai.vocabulario'`

- [ ] **Step 3: Mover os símbolos para `vocabulario.py` e re-exportar**

Mover de `consulta.py` (sem alterar valores): enums `MetricaID`, `DimensaoID`, `DefinicaoMetrica`, `CATALOGO_METRICAS`, constantes de classificação/vigilância (`NOMES_CLASSI_FIN`, `CONFIRMED_CLASSI_FIN`, `VALID_CLASSI_FIN`, `DEATH_OUTCOMES`, `VENTILACAO_CODES`), `CONTRATO_VERSAO`, `CATALOGO_VERSAO`, dados territoriais (`OFFICIAL_BAIRROS`, `SUB_BAIRRO_TO_BAIRRO_MAP`, `RURAL_AGGREGATE_LABEL`, `MISSING_BAIRRO_LABEL`, `BAIRRO_LABELS`, `RURAL_KEYWORDS`, `_sql_lista`), `canonical_bairro`, `sem_acento`, `ModeloFechado`, `Escopo`, `Ordenacao`. Renomear sem underscore. Em `consulta.py`, importar e re-exportar (`from epidemai.vocabulario import *` explícito com `__all__`) para manter os imports existentes vivos. Em `query_spec.py:15`, trocar para `from epidemai.vocabulario import Escopo, Ordenacao`.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 447+ passed (444 originais + novos), 0 failed.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/vocabulario.py src/epidemai/consulta.py src/epidemai/query_spec.py tests/test_vocabulario.py
git commit -m "refactor(queryspec): extrai kernel de vocabulario de consulta.py"
```

---

### Task 2: Fragmentos SQL das CTEs

**Files:**
- Create: `src/epidemai/sql_fragmentos.py`
- Modify: `src/epidemai/compilador_generico.py:21-27`
- Modify: `src/epidemai/consulta.py` (re-exportar)
- Test: `tests/test_sql_fragmentos.py`

**Interfaces:**
- Consumes: `vocabulario.BAIRRO_LABELS`, `vocabulario.sem_acento`.
- Produces: `ANO_EPI_SQL: str`, `SEMANA_EPI_SQL: str`, `BAIRRO_SQL: str`, `ZONA_SQL: str` (antes com underscore `_` em `consulta.py`).

- [ ] **Step 1: Escrever teste de conteúdo das CTEs**

```python
# tests/test_sql_fragmentos.py
from epidemai.sql_fragmentos import ANO_EPI_SQL, SEMANA_EPI_SQL, BAIRRO_SQL, ZONA_SQL

def test_fragmentos_contem_expressoes_canonicas():
    assert "strftime('%Y'" in ANO_EPI_SQL
    assert "DT_SIN_PRI" in ANO_EPI_SQL
    assert "julianday" in SEMANA_EPI_SQL
    assert "AREA RURAL DE MOSSORO" in BAIRRO_SQL
    assert "ZONA" in ZONA_SQL
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_sql_fragmentos.py -v`
Expected: FAIL — módulo inexistente.

- [ ] **Step 3: Mover as constantes e atualizar imports**

Mover as quatro constantes de `consulta.py` para `sql_fragmentos.py`, renomeando sem underscore. `compilador_generico.py` passa a importar `ANO_EPI_SQL`, `SEMANA_EPI_SQL`, `BAIRRO_SQL`, `ZONA_SQL` de `epidemai.sql_fragmentos` e `canonical_bairro` de `epidemai.vocabulario`. `consulta.py` re-exporta as constantes antigas para testes ainda existentes.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/sql_fragmentos.py src/epidemai/compilador_generico.py src/epidemai/consulta.py tests/test_sql_fragmentos.py
git commit -m "refactor(queryspec): extrai fragmentos SQL das CTEs para sql_fragmentos.py"
```

---

### Task 3: Infraestrutura de DB

**Files:**
- Create: `src/epidemai/db_utils.py`
- Modify: `src/epidemai/executor_generico.py:15-24`
- Modify: `src/epidemai/claims_guard.py:24`
- Modify: `src/epidemai/consulta.py` (re-exportar)
- Test: `tests/test_db_utils.py`

**Interfaces:**
- Consumes: `config.settings`.
- Produces: `Proveniencia` (dataclass com `caminho`, `sha256`, `snapshot_ate`, `snapshot_epi_ate`, `total_registros`), `obter_proveniencia(db_path: Path | str) -> Proveniencia`, `conectar_readonly(db_path: Path | str) -> AbstractContextManager[sqlite3.Connection]`, `aviso(codigo: str, detalhe: str | None = None) -> dict[str, str]`, `anos_incompletos(snapshot_epi_ate: str) -> set[int]`, `LIMIAR_K_ANONIMATO`, `LIMIAR_DENOMINADOR_PEQUENO`, `LIMIAR_DIAS_DESATUALIZADO`.

- [ ] **Step 1: Escrever testes de infraestrutura**

```python
# tests/test_db_utils.py
from epidemai.db_utils import aviso, anos_incompletos, LIMIAR_K_ANONIMATO

def test_aviso_shape():
    assert aviso("x") == {"codigo": "x"}
    assert aviso("x", "d") == {"codigo": "x", "detalhe": "d"}

def test_limiar_k_anonimato():
    assert LIMIAR_K_ANONIMATO == 5

def test_anos_incompletos_marca_borda_do_snapshot():
    assert anos_incompletos("2026-10-01") == {2026}
    assert anos_incompletos("2025-12-31") == set()
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_db_utils.py -v`
Expected: FAIL — módulo inexistente.

- [ ] **Step 3: Mover a infraestrutura e atualizar consumidores**

Mover de `consulta.py` para `db_utils.py`: `Proveniencia`, `_CACHE_PROVENIENCIA`, `_sha256`, `obter_proveniencia`, `_conectar_readonly` → `conectar_readonly`, `_aviso` → `aviso`, `_anos_incompletos` → `anos_incompletos`, `LIMIAR_*`. `executor_generico.py` e `claims_guard.py` passam a importar de `db_utils`. `consulta.py` re-exporta os nomes antigos (mantendo `_aviso` etc. como aliases) até a eliminação.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/db_utils.py src/epidemai/executor_generico.py src/epidemai/claims_guard.py src/epidemai/consulta.py tests/test_db_utils.py
git commit -m "refactor(queryspec): extrai infraestrutura de banco para db_utils.py"
```

---

### Task 4: Camada de campos ativos e ponte de intenção

**Files:**
- Create: `src/epidemai/campos_ativos.py`
- Create: `src/epidemai/intencao.py`
- Modify: `src/epidemai/consulta.py` (re-exportar `Filtros`, `Periodo`)
- Test: `tests/test_intencao.py`

**Interfaces:**
- Consumes: `vocabulario` (`MetricaID`, `MetricaID`, `DefinicaoMetrica`, `CATALOGO_METRICAS`, `canonical_bairro`), `query_spec` (`Medida`, `Condicao`, `IdadeExpressao`, `Tempo`, `QuerySpec`, `Dimensao`, `ProvenienciaIntencao`).
- Produces:
  - `campos_ativos.Filtros` e `campos_ativos.Periodo` (mesmos modelos/validadores de `consulta.py`).
  - `intencao.medida_de(metrica: MetricaID) -> Medida`.
  - `intencao.spec_de_campos_ativos(filtros: Filtros, metrica: MetricaID, dimensoes: list[DimensaoID], ordenacao: Ordenacao | None, limite: int | None) -> QuerySpec`.
  - `intencao.definicao_de_medida(spec: QuerySpec) -> DefinicaoMetrica` (implementado na Task 6).
  - `intencao.motivo_denominador_zero(spec: QuerySpec) -> str` (implementado na Task 6).

- [ ] **Step 1: Escrever testes da ponte**

```python
# tests/test_intencao.py
from epidemai.campos_ativos import Filtros, Periodo
from epidemai.intencao import medida_de, spec_de_campos_ativos
from epidemai.vocabulario import MetricaID, DimensaoID
from epidemai.query_spec import QuerySpec

def test_medida_de_casos_confirmados_filtra_classi_fin():
    m = medida_de(MetricaID.CASOS_CONFIRMADOS)
    assert m.tipo == "contagem_condicional"
    assert m.condicao.campo == "CLASSI_FIN" and m.condicao.valor == [1, 5]

def test_espec_materializa_filtros_e_tempo():
    f = Filtros(bairros=["CENTRO"], sexo="F", idade_min=18, idade_max=59,
                periodo=Periodo(de=__import__("datetime").date(2023, 1, 1),
                                ate=__import__("datetime").date(2023, 12, 31)))
    spec = spec_de_campos_ativos(f, MetricaID.CASOS_NOTIFICADOS, [DimensaoID.BAIRRO], None, None)
    assert isinstance(spec, QuerySpec)
    assert spec.idade.operador == "entre" and spec.idade.valor == 18
    assert spec.tempo.de.isoformat() == "2023-01-01"
    assert [d.campo for d in spec.dimensoes] == ["bairro"]
    assert any(c.campo == "sexo" and c.valor == "F" for c in spec.filtros)
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_intencao.py -v`
Expected: FAIL — módulos inexistentes.

- [ ] **Step 3: Mover `Filtros`/`Periodo` e implementar a ponte**

`campos_ativos.py` recebe `Filtros` e `Periodo` de `consulta.py` sem mudança de comportamento. `intencao.py` copia `_mapear_metrica` do `adaptador_legado.py:36-86` como `medida_de`, e `spec_de_campos_ativos` replica a lógica de `converter_consulta_para_query_spec` (`adaptador_legado.py:101-185`) operando sobre `Filtros` em vez de `Consulta`, com `proveniencia_intencao=ProvenienciaIntencao(via="gramatica")`. `consulta.py` re-exporta `Filtros`, `Periodo`.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/campos_ativos.py src/epidemai/intencao.py src/epidemai/consulta.py tests/test_intencao.py
git commit -m "refactor(queryspec): extrai campos ativos e ponte de intencao"
```

---

### Task 5: Fechar os gaps fail-closed no QuerySpec

**Files:**
- Modify: `src/epidemai/query_spec.py` (validators do `QuerySpec`)
- Modify: `src/epidemai/vocabulario.py` (`canonical_bairro` já existe; garantir `ValidationError`-ready)
- Test: `tests/test_query_spec_contrato.py` (adicionar casos)

**Interfaces:**
- Consumes: `vocabulario.canonical_bairro`, `vocabulario.VALID_CLASSI_FIN`.
- Produces: `QuerySpec` valida e rejeita as seis condições; `Condicao.campo` de bairro é canonicalizado no próprio modelo.

- [ ] **Step 1: Escrever os testes fail-closed**

```python
# tests/test_query_spec_contrato.py (adicionar)
import pytest
from pydantic import ValidationError
from epidemai.query_spec import QuerySpec, Condicao, Medida, Tempo, Dimensao

def _spec(**kw):
    base = dict(medida=Medida(tipo="contagem"))
    base.update(kw)
    return QuerySpec(**base)

def test_bairro_com_typo_falha_fechado():
    with pytest.raises(ValidationError):
        _spec(filtros=[Condicao(campo="bairro", operador="em", valor=["CENTROO"])])

def test_bairro_rural_e_canonicalizado_no_modelo():
    s = _spec(filtros=[Condicao(campo="bairro", operador="=", valor="ZONA RURAL")])
    assert s.filtros[0].valor == "AREA RURAL DE MOSSORO"

def test_sexo_invalido_rejeitado():
    with pytest.raises(ValidationError):
        _spec(filtros=[Condicao(campo="sexo", operador="=", valor="X")])

def test_classi_fin_fora_do_dominio_rejeitado():
    with pytest.raises(ValidationError):
        _spec(filtros=[Condicao(campo="classi_fin", operador="em", valor=[9])])

def test_anos_e_periodo_sao_exclusivos():
    with pytest.raises(ValidationError):
        _spec(
            filtros=[Condicao(campo="ano_epi", operador="em", valor=[2023])],
            tempo=Tempo(de=__import__("datetime").date(2023, 1, 1),
                        ate=__import__("datetime").date(2023, 12, 31)),
        )

def test_limite_fora_da_faixa_rejeitado():
    with pytest.raises(ValidationError):
        _spec(limite=1001)

def test_dimensoes_duplicadas_rejeitadas():
    with pytest.raises(ValidationError):
        _spec(dimensoes=[Dimensao(campo="bairro"), Dimensao(campo="bairro")])

def test_ordenacao_fora_do_select_rejeitada():
    from epidemai.vocabulario import Ordenacao
    with pytest.raises(ValidationError):
        _spec(dimensoes=[Dimensao(campo="bairro")], ordenacao=Ordenacao(campo="sexo"))
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_query_spec_contrato.py -v`
Expected: FAIL nos novos casos (validação ausente).

- [ ] **Step 3: Implementar o `model_validator(mode="after")` do `QuerySpec`**

Regras exatas: `limite` entre 1 e 1000; `dimensoes` sem `campo` duplicado; se `tempo` tem `de/ate/ultimos` e existe `Condicao(campo="ano_epi")` → erro "use anos_epi ou tempo, não ambos"; `Condicao` com `campo` case-insensitive `"sexo"` → valor ∈ {M,F,I}; `"classi_fin"` → ints ⊆ `VALID_CLASSI_FIN`, sem duplicatas; `"bairro"`/`"bairro_ref"` → valores canonicalizados via `canonical_bairro` (escalar e lista em `em`), `ValueError` propaga como `ValidationError`; `ordenacao.campo` ∈ `{"valor","numerador","denominador"} ∪ {d.campo for d in dimensoes}`. Use `field_validator`/`model_validator` com `mode="after"`; preserve `extra="forbid"`.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando (incluindo os testes P0 do compilador, que passam bairros válidos).

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/query_spec.py src/epidemai/vocabulario.py tests/test_query_spec_contrato.py
git commit -m "feat(queryspec): fechamento fail-closed de bairro, sexo, classi_fin, tempo e ordenacao"
```

---

### Task 6: Envelope canônico no executor genérico

**Files:**
- Modify: `src/epidemai/intencao.py` (`definicao_de_medida`, `motivo_denominador_zero`)
- Modify: `src/epidemai/executor_generico.py` (`_resultado_base_spec`, ramo de denominador zero)
- Test: `tests/test_executor_generico.py` (adicionar)

**Interfaces:**
- Consumes: `vocabulario.DefinicaoMetrica`, `vocabulario.CATALOGO_METRICAS`, `vocabulario.CATALOGO_VERSAO`.
- Produces:
  - `definicao_de_medida(spec: QuerySpec) -> DefinicaoMetrica` — retorna a definição do catálogo correspondente à medida (ou `DefinicaoMetrica` sintética com `id=spec.medida.tipo` quando não houver correspondência).
  - `motivo_denominador_zero(spec: QuerySpec) -> str` — `"sem_casos_encerrados"` para `LETALIDADE_ENCERRADOS`, `"sem_casos_notificados"` para `LETALIDADE_NOTIFICADOS`, `"sem_hospitalizacoes"` para `TAXA_UTI_HOSPITALIZADOS`, fallback `"denominador_zero"`.

- [ ] **Step 1: Escrever testes do envelope**

```python
# tests/test_executor_generico.py (adicionar)
from epidemai.intencao import definicao_de_medida, motivo_denominador_zero, medida_de
from epidemai.vocabulario import MetricaID

def test_envelope_de_casos_confirmados_usa_rotulo_do_catalogo():
    spec = QuerySpec(medida=medida_de(MetricaID.CASOS_CONFIRMADOS))
    d = definicao_de_medida(spec)
    assert d.id == "casos_confirmados"
    assert d.rotulo == "Casos confirmados"

def test_motivo_de_letalidade_encerrados():
    spec = QuerySpec(medida=medida_de(MetricaID.LETALIDADE_ENCERRADOS))
    assert motivo_denominador_zero(spec) == "sem_casos_encerrados"
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_executor_generico.py -v`
Expected: FAIL — `definicao_de_medida` inexistente.

- [ ] **Step 3: Implementar mapeamento reverso e usar no executor**

Em `intencao.py`, construir `_DEFINICAO_POR_MEDIDA: dict[tuple, DefinicaoMetrica]` a partir de `CATALOGO_METRICAS` comparando as medidas produzidas por `medida_de(m)` (igualdade de `model_dump()` com `unidade` normalizada). `definicao_de_medida` consulta esse mapa e cai no sintético `DefinicaoMetrica(id=spec.medida.tipo, rotulo=spec.medida.tipo, ...)` se ausente. Em `executor_generico._resultado_base_spec`, substituir `_rotulos_medida`/`id = spec.medida.tipo` por `definicao_de_medida(spec)` e incluir `"catalogo_versao": CATALOGO_VERSAO` em `metadados`. No ramo de denominador zero (linhas 395-420 atuais), usar `motivo_denominador_zero(spec)` no lugar de `"denominador_zero"`.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando. Se algum teste antigo de `test_executor_generico` espera `id == "contagem_condicional"`, atualize a expectativa para o id canônico (ex.: `"obitos_totais"`), não o contrário.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/intencao.py src/epidemai/executor_generico.py tests/test_executor_generico.py
git commit -m "feat(queryspec): envelope canonico de metrica, motivo e catalogo no executor"
```

---

### Task 7: Resolvedor produz `QuerySpec`

**Files:**
- Modify: `src/epidemai/analitico.py:193-245` (`resolver_consulta_analitica`)
- Test: `tests/test_api_analitico.py`, `tests/test_suite_linguistica.py` (ajustar asserções)

**Interfaces:**
- Consumes: `intencao.spec_de_campos_ativos`, `intencao.medida_de`.
- Produces: `resolver_consulta_analitica(pergunta: str, cliente_llm: Any = None, classificador: ClassificadorSemanticoBiEncoder | None = None) -> tuple[QuerySpec | None, list[str], str | None]`. O parâmetro `cliente_llm` é mantido nesta tarefa (removido na Task 15).

- [ ] **Step 1: Escrever teste do contrato de retorno**

```python
# tests/test_api_analitico.py (adicionar)
from epidemai.analitico import resolver_consulta_analitica
from epidemai.query_spec import QuerySpec
from epidemai.vocabulario import MetricaID

def test_resolvedor_retorna_queryspec():
    spec, sobras, erro = resolver_consulta_analitica(
        "quantos casos de SRAG em mulheres no Centro em 2023?"
    )
    assert erro is None and not sobras
    assert isinstance(spec, QuerySpec)
    assert spec.medida.tipo == "contagem"
    assert any(c.campo == "sexo" and c.valor == "F" for c in spec.filtros)
    assert any(c.campo == "bairro" and c.valor == ["CENTRO"] for c in spec.filtros)
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_api_analitico.py::test_resolvedor_retorna_queryspec -v`
Expected: FAIL — retorno ainda é `Consulta`.

- [ ] **Step 3: Trocar a construção final por `spec_de_campos_ativos`**

Em `resolver_consulta_analitica`, manter a extração de slots e as regras de métrica exatamente como estão, mas no final chamar `spec_de_campos_ativos(filtros, metrica, dimensoes, ordenacao, limite)` e retornar o `QuerySpec`. Atualizar as asserções de testes que leem `consulta.filtros.*`/`consulta.metrica` para a forma do spec (`spec.filtros`, `spec.idade`, `spec.tempo`, `spec.dimensoes`).

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/analitico.py tests/test_api_analitico.py tests/test_suite_linguistica.py
git commit -m "refactor(analitico): resolvedor passa a produzir QuerySpec"
```

---

### Task 8: Estado conversacional em vocabulário e fronteira de spec

**Files:**
- Modify: `src/epidemai/estado_conversacional.py` (`ResultadoMescla`, `_aplicar_merge`, `_herdar_escopo`, `_contexto_de_consulta`)
- Modify: `src/epidemai/roteador.py:333`
- Test: `tests/test_estado_conversacional.py`, `tests/test_roteador.py`

**Interfaces:**
- Consumes: `campos_ativos.Filtros`, `intencao.spec_de_campos_ativos`, `resolvedor` (via `analitico.resolver_consulta_analitica`).
- Produces: `ResultadoMescla.spec: QuerySpec | None` (substitui `consulta`); `ContextoAtivo` permanece com `filtros: Filtros`, `metrica: MetricaID`, `dimensoes: list[DimensaoID]`, `ordenacao`, `limite`; `resolver_turno_com_historico(pergunta_atual: str, historico: list[dict[str, str]] | None) -> ResultadoMescla` inalterado em assinatura; `mesclar_filtros_com_historico(...)` retorna `(QuerySpec | None, list[str], str | None)`.

- [ ] **Step 1: Escrever teste de multi-turno com spec**

```python
# tests/test_estado_conversacional.py (adicionar)
from epidemai.estado_conversacional import resolver_turno_com_historico
from epidemai.query_spec import QuerySpec

def test_elipse_herda_filtros_e_materializa_spec():
    historico = [{"role": "user", "content": "quantos casos no Centro em 2023?"}]
    res = resolver_turno_com_historico("e em mulheres?", historico)
    assert isinstance(res.spec, QuerySpec)
    assert any(c.campo == "bairro" for c in res.spec.filtros)
    assert any(c.campo == "sexo" and c.valor == "F" for c in res.spec.filtros)
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_estado_conversacional.py::test_elipse_herda_filtros_e_materializa_spec -v`
Expected: FAIL — `ResultadoMescla` não tem `spec`.

- [ ] **Step 3: Trocar o campo e materializar na fronteira**

Renomear `ResultadoMescla.consulta` → `spec`. `_contexto_de_consulta` passa a receber `QuerySpec` e reconstruir `Filtros` a partir das `Condicao`/`idade`/`tempo` (função nova `_contexto_de_spec(spec: QuerySpec) -> ContextoAtivo`, inverso de `spec_de_campos_ativos`). Atualizar o tipo do cache `_CACHE_RESOLVER` para `OrderedDict[str, tuple[QuerySpec | None, list[str], str | None]]`. Nos retornos de `resolver_turno_com_historico`/`mesclar_filtros_com_historico`, materializar com `spec_de_campos_ativos` a partir do `ContextoAtivo`. Em `roteador.py:333`, trocar `res.consulta is not None` por `res.spec is not None`. Atualizar `tests/test_estado_conversacional.py` e `tests/test_suite_linguistica.py` para ler `res.spec`/`spec.filtros`/`spec.idade`.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/estado_conversacional.py src/epidemai/roteador.py tests/test_estado_conversacional.py tests/test_roteador.py tests/test_suite_linguistica.py
git commit -m "refactor(conversacional): estado materializa QuerySpec na fronteira do turno"
```

---

### Task 9: `analitico` executa pelo executor genérico

**Files:**
- Modify: `src/epidemai/analitico.py:42, 739-743, 871-875` (chamadas de execução)
- Test: `tests/test_api_analitico.py`, `tests/test_fallback_analitico.py`

**Interfaces:**
- Consumes: `executor_generico.executar_query_spec_local`, `intencao.definicao_de_medida`, `intencao.motivo_denominador_zero`.
- Produces: função interna `_executar_spec(spec: QuerySpec, db_path: Path | str) -> dict[str, Any]` que devolve o envelope com as chaves `selo`, `contrato_versao`, `consulta`, `metrica`, `valor`, `numerador`, `denominador`, `serie`, `motivo`, `metadados`, `avisos`, `cobertura`.

- [ ] **Step 1: Escrever teste de execução e envelope**

```python
# tests/test_api_analitico.py (adicionar)
from epidemai.analitico import _executar_spec
from epidemai.intencao import medida_de
from epidemai.query_spec import QuerySpec
from epidemai.vocabulario import MetricaID

def test_executar_spec_devolve_envelope_canonico():
    spec = QuerySpec(medida=medida_de(MetricaID.CASOS_NOTIFICADOS))
    res = _executar_spec(spec, settings.srag_db)
    assert res["metrica"]["id"] == "casos_notificados"
    assert res["metrica"]["rotulo"] == "Casos notificados"
    assert "catalogo_versao" in res["metadados"]
    assert res["consulta"]["medida"]["tipo"] == "contagem"
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_api_analitico.py::test_executar_spec_devolve_envelope_canonico -v`
Expected: FAIL — `_executar_spec` inexistente.

- [ ] **Step 3: Implementar `_executar_spec` e trocar as chamadas**

`_executar_spec` chama `executar_query_spec_local(spec, db_path, suprimir_territorial=False)`, aplica `definicao_de_medida`/`motivo_denominador_zero` quando o executor devolver motivo genérico, e monta `consulta` a partir do dump do spec (mesmo shape que `construir_fact_pack` lê: `filtros`, `dimensoes`, `idade`, `tempo`). Substituir `executar_consulta_local(consulta, ...)` nas duas funções gêmeas por `_executar_spec(spec, ...)`. O envelope passa a carregar `contrato_versao = "1.0.0"`; atualizar asserções de teste que esperavam `"0.1.0"`.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando (os 30 perguntas-ouro ainda rodam pela rota legada em `test_consulta_dados.py` até a Task 15).

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/analitico.py tests/test_api_analitico.py tests/test_fallback_analitico.py
git commit -m "refactor(analitico): execucao via executor generico com envelope canonico"
```

---

### Task 10: Extrair `extrasor_slots.py`

**Files:**
- Create: `src/epidemai/extrasor_slots.py`
- Modify: `src/epidemai/analitico.py` (re-exportar e importar)
- Test: `tests/test_extrasor_slots.py`

**Interfaces:**
- Consumes: `campos_ativos.Filtros`, `campos_ativos.Periodo`, `vocabulario` (`DimensaoID`, `Ordenacao`, `OFFICIAL_BAIRROS`, `SUB_BAIRRO_TO_BAIRRO_MAP`).
- Produces: `normalizar_texto(s: str) -> str` (antes `_norm`), `MESES_MAP: dict[str, str]`, `extrair_slots_fechados(texto: str) -> tuple[Filtros, list[DimensaoID], Ordenacao | None, int | None]` (antes `_extrair_slots_fechados`).

- [ ] **Step 1: Escrever teste de slots**

```python
# tests/test_extrasor_slots.py
from epidemai.extrasor_slots import extrair_slots_fechados, normalizar_texto

def test_extrai_bairro_sexo_ano():
    f, dims, ord_, lim = extrair_slots_fechados("mulheres no Centro em 2023")
    assert f.bairros == ["CENTRO"] and f.sexo == "F" and f.anos_epi == [2023]

def test_normaliza_acento_e_pontuacao():
    assert normalizar_texto("Mossoró, 2023!") == "mossoro 2023"
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_extrasor_slots.py -v`
Expected: FAIL — módulo inexistente.

- [ ] **Step 3: Mover o bloco de slots**

Mover `_norm`, `MESES_MAP`, `_extrair_slots_fechados` de `analitico.py:52-190` para `extrasor_slots.py` com os nomes públicos. Em `analitico.py`, importar e re-exportar `_norm`/`_extrair_slots_fechados` como aliases temporários (usados por `estado_conversacional` e testes). Corpo idêntico — nenhuma reescrita de regex.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/extrasor_slots.py src/epidemai/analitico.py tests/test_extrasor_slots.py
git commit -m "refactor(analitico): extrai extrasor de slots"
```

---

### Task 11: Extrair `resolvedor.py`

**Files:**
- Create: `src/epidemai/resolvedor.py`
- Modify: `src/epidemai/analitico.py` (re-exportar)
- Modify: `src/epidemai/estado_conversacional.py:13` (importar de `resolvedor`/`extrasor_slots`/`semantica`)
- Test: `tests/test_resolvedor.py`

**Interfaces:**
- Consumes: `extrasor_slots`, `semantica`, `intencao.spec_de_campos_ativos`, `vocabulario` (`MetricaID`, `DimensaoID`).
- Produces: `resolver_consulta_analitica(pergunta: str, cliente_llm: Any = None, classificador: ClassificadorSemanticoBiEncoder | None = None) -> tuple[QuerySpec | None, list[str], str | None]`; `dividir_oracoes(texto: str) -> list[str]`.

- [ ] **Step 1: Escrever teste de extração**

```python
# tests/test_resolvedor.py
from epidemai.resolvedor import resolver_consulta_analitica, dividir_oracoes
from epidemai.query_spec import QuerySpec

def test_resolvedor_e_dividir_oracoes():
    spec, sobras, erro = resolver_consulta_analitica("quantos óbitos em 2022?")
    assert isinstance(spec, QuerySpec) and erro is None
    assert len(dividir_oracoes("Casos em 2022. E óbitos em 2023.")) == 2
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_resolvedor.py -v`
Expected: FAIL — módulo inexistente.

- [ ] **Step 3: Mover resolvedor e ajustar imports**

Mover `resolver_consulta_analitica` (`analitico.py:193-245`) e `dividir_oracoes` (`analitico.py:574-577`) para `resolvedor.py`. `analitico.py` importa deles e re-exporta. Em `estado_conversacional.py:13`, importar `normalizar_texto`/`dividir_oracoes`/`resolver_consulta_analitica` de seus módulos novos e `obter_classificador_semantico` de `semantica`.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/resolvedor.py src/epidemai/analitico.py src/epidemai/estado_conversacional.py tests/test_resolvedor.py
git commit -m "refactor(analitico): extrai resolvedor de intencao"
```

---

### Task 12: Extrair `cartao.py` e `sintetizador.py`

**Files:**
- Create: `src/epidemai/cartao.py`
- Create: `src/epidemai/sintetizador.py`
- Modify: `src/epidemai/analitico.py` (re-exportar)
- Test: `tests/test_cartao.py`, `tests/test_sintetizador.py`

**Interfaces:**
- Consumes: `vocabulario.NOMES_CLASSI_FIN`, `claims_guard` (`FactPack`), `config.settings`, `llm_client`.
- Produces: `formatar_cartao_analitico(resultado: dict[str, Any], avisos_extras: list[str] | None = None) -> str`; `gerar_fallback_determinista(pack: FactPack) -> str` (antes `_gerar_fallback_determinista`), `montar_prompt_sintese(...)` (antes `_montar_prompt_sintese`), `gerar_sintese_com_guard(...)` (antes `_gerar_sintese_com_guard`), `compor_resposta_analitica(...)` (antes `_compor_resposta_analitica`), mantendo assinaturas atuais.

- [ ] **Step 1: Escrever testes de fumaça**

```python
# tests/test_cartao.py
from epidemai.cartao import formatar_cartao_analitico

def test_cartao_rotula_casos_confirmados_e_faixa_etaria():
    res = {
        "selo": "DADO",
        "metrica": {"id": "casos_confirmados", "rotulo": "Casos confirmados",
                    "unidade": "casos", "tipo": "contagem_condicional"},
        "valor": 314,
        "metadados": {"snapshot_registros": 2445, "snapshot_ate": "2026-10-01",
                      "snapshot_epi_ate": "2026-10-01", "snapshot_sha256": "abcdef123456"},
        "consulta": {"filtros": [], "dimensoes": [],
                     "idade": {"operador": "menor", "valor": 2, "unidade": "anos"}},
        "avisos": [], "serie": None,
    }
    texto = formatar_cartao_analitico(res)
    assert "314 casos" in texto
    assert "Menores de 2 anos" in texto
    assert "Casos confirmados" in texto
```

```python
# tests/test_sintetizador.py
from epidemai.claims_guard import FactPack
from epidemai.sintetizador import gerar_fallback_determinista

def test_fallback_sem_claims_retorna_mensagem_padrao():
    texto = gerar_fallback_determinista(FactPack(claims=[], periodo_extenso="", coorte=""), {})
    assert texto == "Consulta processada com base nos registros oficiais de vigilância de Mossoró/RN."
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_cartao.py -v`
Expected: FAIL — módulo inexistente.

- [ ] **Step 3: Mover cartão e sintetizador, ajustando leitura do envelope**

Mover `formatar_cartao_analitico` (`analitico.py:248-407`) para `cartao.py`: trocar leituras de `resultado["consulta"]["filtros"]` (dict do v0.1) pelas chaves do spec (`spec.filtros`, `spec.idade`, `spec.tempo`), mantendo os mesmos textos. Mover o bloco de síntese (`analitico.py:410-555`, `650-681`) para `sintetizador.py` com nomes públicos. `analitico.py` re-exporta mantendo os nomes `_` para testes existentes.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/cartao.py src/epidemai/sintetizador.py src/epidemai/analitico.py tests/test_cartao.py tests/test_sintetizador.py
git commit -m "refactor(analitico): extrai cartao e sintetizador"
```

---

### Task 13: Unificar as funções gêmeas no núcleo comum

**Files:**
- Modify: `src/epidemai/analitico.py` (`processar_requisicao_analitica`, `responder_analitico_stream`, novo `_executar_analitico_interno`)
- Test: `tests/test_api_analitico.py` (adicionar teste de unificação)

**Interfaces:**
- Consumes: `resolvedor`, `cartao`, `sintetizador`, `claims_guard.construir_fact_pack`, `estado_conversacional.resolver_turno_com_historico`.
- Produces: `_executar_analitico_interno(pergunta: str, db_path: Path | str, historico: list[dict[str, str]] | None, cliente_llm: Any | None) -> dict[str, Any]` com as chaves de decisão (`selo`, `resposta`, `cartoes`, `packs`, `rota`, `motivo`, `resultados`, `fontes`) que ambas as funções públicas consomem.

- [ ] **Step 1: Escrever teste de equivalência**

```python
# tests/test_api_analitico.py (adicionar)
from epidemai.analitico import processar_requisicao_analitica, responder_analitico_stream

def test_nucleo_comum_alimenta_json_e_stream():
    pergunta = "quantos casos em 2023?"
    res = processar_requisicao_analitica(pergunta)
    eventos = list(responder_analitico_stream(pergunta))
    assert eventos[0]["tipo"] == "inicio"
    assert eventos[-1]["tipo"] == "fim"
    assert eventos[-1]["resposta"] == res["resposta"]
    assert eventos[-1]["selo"] == res["selo"]
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_api_analitico.py::test_nucleo_comum_alimenta_json_e_stream -v`
Expected: o teste pode já passar (as gêmeas produzem o mesmo contrato hoje) — então trate-o como teste de caracterização: ele falha se a unificação divergir. Se passar, siga para o Step 3 sabendo que ele protege a refatoração.

- [ ] **Step 3: Extrair o núcleo**

Mover para `_executar_analitico_interno` tudo que hoje é comum em `analitico.py:684-795` e `798-938`: delegação de rota, resolução de sentenças, execução, montagem de FactPack, guard, síntese e avisos. Cada função pública fica como empacotador que chama o núcleo e formata a saída (JSON dict vs. gerador SSE). Preservar o import lazy de `estado_conversacional` em `_resolver_sentencas`.

- [ ] **Step 4: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/analitico.py tests/test_api_analitico.py
git commit -m "refactor(analitico): unifica processar e responder em nucleo comum"
```

---

### Task 14: Eliminar `consulta.py`, adaptador e caminho legado

**Files:**
- Delete: `src/epidemai/consulta.py`
- Delete: `src/epidemai/adaptador_legado.py`
- Delete: `tests/test_adaptador_legado.py`
- Modify: `src/epidemai/analitico.py:42` (imports), `src/epidemai/claims_guard.py` (imports e trechos legados)
- Modify: `data/perguntas_ouro_dados.json` (`consulta_esperada` → `spec_esperada`)
- Modify: `tests/test_consulta_dados.py` (reescrever gold e remover testes do legado)
- Modify: `src/epidemai/consulta.py` → conteúdo de `obter_tool_definition_srag` migra para um módulo mantido (ex.: `tool_definition.py`)
- Modify: `docs/archive/2026-11/FATIA2_CONTRATO.md`

**Interfaces:**
- Consumes: tudo produzido nas Tasks 1-13.
- Produces: `obter_tool_definition_srag() -> dict[str, Any]` gerado a partir de `QuerySpec.model_json_schema()`; `data/perguntas_ouro_dados.json` com `spec_esperada` contendo `medida`, `filtros`, `idade`, `tempo`, `dimensoes`, `ordenacao`, `limite`; nenhum import de `epidemai.consulta` ou `epidemai.adaptador_legado` no repositório.

- [ ] **Step 1: Converter o JSON-ouro e escrever o teste do novo gold**

```python
# tests/test_consulta_dados.py (substituir testes de gold)
import json
from pathlib import Path
from epidemai.config import settings
from epidemai.executor_generico import executar_query_spec_local
from epidemai.query_spec import QuerySpec

GOLD = json.loads(Path("data/perguntas_ouro_dados.json").read_text())

def test_gold_30_perguntas_via_queryspec():
    for item in GOLD:
        spec = QuerySpec.model_validate(item["spec_esperada"])
        res = executar_query_spec_local(spec, settings.srag_db)
        assert res["valor"] == item["resultado_esperado"]["valor"], item["id"]
```

Conversão: rodar uma vez `python -c` que importa `converter_consulta_para_query_spec` e `CATALOGO_METRICAS`, converte cada `consulta_esperada` e grava `spec_esperada` (ajustando `contrato_versao` para `"1.0.0"`), antes de deletar o adaptador.

- [ ] **Step 2: Rodar e ver falhar**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_consulta_dados.py::test_gold_30_perguntas_via_queryspec -v`
Expected: FAIL — `spec_esperada` ainda ausente no JSON.

- [ ] **Step 3: Converter JSON, reescrever testes e deletar o legado**

Executar a conversão do JSON. Reescrever `tests/test_consulta_dados.py` para remover testes de `executar_consulta_local`/`compilar_consulta_sql`/`obter_tool_definition_srag` legado (preservando os testes de validação que já foram portados na Task 5). Deletar `consulta.py`, `adaptador_legado.py` e `tests/test_adaptador_legado.py`; corrigir todos os imports remanescentes (`analitico`, `claims_guard`, `semantica`, `estado_conversacional`, `tests/test_semantica.py`, `tests/test_claims_guard.py`, que troca `Consulta`+`executar_consulta_local` por `QuerySpec`+`executar_query_spec_local` na montagem do FactPack) para os módulos novos. Criar `tool_definition.py` com `obter_tool_definition_srag()` montado de `QuerySpec.model_json_schema()` e manter `test_tool_definition_srag_schema_valido` apontando para ele. Atualizar `docs/archive/2026-11/FATIA2_CONTRATO.md` para descrever o contrato v1.0 como único.

- [ ] **Step 4: Rodar a suíte completa e verificar ausência de imports legados**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

Run: `grep -rn "epidemai.consulta\|adaptador_legado" src/ tests/`
Expected: nenhum resultado.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor(queryspec): elimina contrato v0.1, adaptador e pilha legada"
```

---

### Task 15: Fechamento — dívida de assinatura e verificação final

**Files:**
- Modify: `src/epidemai/resolvedor.py` (remover `cliente_llm` morto)
- Modify: `src/epidemai/analitico.py` (re-exports temporários removidos)
- Test: suíte completa

**Interfaces:**
- Consumes: Tasks 1-14.
- Produces: `resolver_consulta_analitica(pergunta: str, classificador: ClassificadorSemanticoBiEncoder | None = None) -> tuple[QuerySpec | None, list[str], str | None]`; `analitico.py` sem re-exports de módulos extraídos.

- [ ] **Step 1: Remover o parâmetro morto e os re-exports**

Alterar `resolver_consulta_analitica` para não aceitar `cliente_llm` (nenhum caller o passa). Remover de `analitico.py` os aliases `_norm`, `_extrair_slots_fechados`, `_gerar_fallback_determinista`, `_montar_prompt_sintese` etc., atualizando `test_fallback_analitico.py` para importar dos módulos novos.

- [ ] **Step 2: Rodar a suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: todos passando.

- [ ] **Step 3: Verificar tamanhos e imports**

Run: `wc -l src/epidemai/analitico.py src/epidemai/consulta.py 2>&1`
Expected: `consulta.py` inexistente; `analitico.py` abaixo de ~300 linhas.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "chore(queryspec): remove parametro morto e re-exports temporarios"
```
