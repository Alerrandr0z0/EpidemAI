# QuerySpec, Registro Mínimo e Compilador Genérico — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar a Entrega 1 da Camada de Consulta Aberta do SRAG: contrato tipado `QuerySpec`, catálogo central `RegistroCampos` mínimo, compilador SQL genérico, executor com k-anonimato e adaptador de paridade para as 30 perguntas-ouro.

**Architecture:** 
1. `src/epidemai/query_spec.py`: modelos Pydantic v2 com `extra="forbid"` para medidas genéricas (`contagem`, `contagem_condicional`, `razao`), idade estruturada (`IdadeExpressao`), tempo granular (`Tempo`), filtros parametrizados e proveniência.
2. `src/epidemai/registro_campos.py`: registro de campos tipado derivado do banco e dicionário SIVEP para os campos nucleares (idade, tempo, território, sexo, classi_fin, gravidade).
3. `src/epidemai/compilador_generico.py`: compilação direta de `QuerySpec` para SQL parametrizado sobre a tabela `casos_srag` com CTEs de enriquecimento (`_ano_epi`, `_semana_epi`, `_mes`, `_bairro`, `_zona`).
4. `src/epidemai/executor_generico.py`: execução no SQLite com cálculo de `n_denominador`, k-anonimato territorial ($k=5$), avisos exaustivos e proveniência.
5. `src/epidemai/adaptador_legado.py`: tradução bidirecional entre `Consulta` v0.1 e `QuerySpec` para manter as 30 perguntas-ouro e clientes legados 100% compatíveis.

**Tech Stack:** Python 3.12, Pydantic v2, SQLite3, pytest.

**Spec:** `docs/superpowers/specs/2026-10-29-camada-consulta-aberta-srag-design.md`

## Global Constraints

- Pydantic v2 com `ConfigDict(extra="forbid")` em todos os contratos de entrada.
- Sem concatenação crua de valores de usuário em SQL; todo filtro compila com placeholders `?` e lista de parâmetros.
- Semântica de idade unificada: compilação de `TP_IDADE` (1=dias, 2=meses, 3=anos) normaliza para dias/anos conforme operador, sem conflito de faixa com idade exata.
- Território rural agregado em `AREA RURAL DE MOSSORO` (133 registros).
- Anos 2020 e 2026 tratados como anos parciais (com aviso `periodo_incompleto`); anos fora de [2020..2026] falham fechado com `ano_fora_do_snapshot`.
- As 30 perguntas-ouro do `tests/test_consulta_dados.py` devem continuar passando sem quebra de contrato.
- 100% dos testes existentes no backend (368 testes) devem continuar verdes.

## Review Focus

1. **Idade em meses ≥ 1 ano (ex.: 18 meses):** A base SIVEP consolida em anos a partir de 1 ano; `QuerySpec` com 18 meses compila para 1 ano completo (12 a 23 meses) emitindo nota metodológica de granularidade em vez de retornar 0 casos.
2. **Menores de 2 anos:** Não deve gerar interseção `faixa_etaria == menor_2 AND idade_anos == 2`; deve retornar 314 casos e compilar com `(TP_IDADE = 3 AND NU_IDADE_N < 2) OR (TP_IDADE = 2 AND NU_IDADE_N < 24) OR (TP_IDADE = 1 AND NU_IDADE_N < 730.5)`.
3. **Maiores de 60 anos:** Não deve gerar idade exata 60 anos (28 casos); deve compilar como `>= 60 anos` retornando 906 casos.
4. **Agregado Rural em Mossoró:** Bairro `AREA RURAL DE MOSSORO` compila para o conjunto canônico rural cobrindo sítios, assentamentos e fazendas, totalizando exatamente 133 registros no snapshot.
5. **Anos fora do snapshot:** Ano 2019 ou 2027 levanta erro de validação/recusa explícita `ano_fora_do_snapshot`, nunca retornando a base inteira (2.445 casos).

---

### Task 1: Contrato Pydantic Tipado `QuerySpec`

**Files:**
- Create: `src/epidemai/query_spec.py`
- Test: `tests/test_query_spec_contrato.py`

**Interfaces:**
- Produces: `QuerySpec`, `Medida`, `Condicao`, `Dimensao`, `Tempo`, `IdadeExpressao`, `Cobertura`, `ProvenienciaIntencao` em `src/epidemai/query_spec.py`.

- [ ] **Step 1: Escrever teste de validação estrita do contrato `QuerySpec`**

Em `tests/test_query_spec_contrato.py`:
```python
import datetime as dt
import pytest
from pydantic import ValidationError
from epidemai.query_spec import (
    QuerySpec, Medida, Condicao, Dimensao, Tempo, IdadeExpressao, Cobertura, ProvenienciaIntencao
)

def test_query_spec_valido_minimo():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        proveniencia_intencao=ProvenienciaIntencao(via="gramatica", termos_consumidos=["casos"]),
    )
    assert spec.contrato_versao == "1.0.0"
    assert spec.medida.tipo == "contagem"
    assert spec.dimensoes == []
    assert spec.filtros == []

def test_query_spec_rejeita_campos_extras():
    with pytest.raises(ValidationError):
        QuerySpec(
            medida=Medida(tipo="contagem"),
            campo_invalido="qualquer",
            proveniencia_intencao=ProvenienciaIntencao(via="gramatica", termos_consumidos=[]),
        )

def test_idade_expressao_validacoes():
    idade = IdadeExpressao(operador="menor", valor=2, unidade="anos")
    assert idade.valor == 2
    assert idade.unidade == "anos"

    with pytest.raises(ValidationError):
        IdadeExpressao(operador="entre", valor=50, unidade="anos")  # requer valor_ate

    with pytest.raises(ValidationError):
        IdadeExpressao(operador="menor", valor=-1, unidade="anos")
```

- [ ] **Step 2: Executar teste para verificar falha (RED)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_query_spec_contrato.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'epidemai.query_spec')

- [ ] **Step 3: Implementar modelos Pydantic v2 em `src/epidemai/query_spec.py`**

Definir `_ModeloFechado(BaseModel)` com `ConfigDict(extra="forbid")` e as classes:
- `IdadeExpressao`: `operador: Literal["exato", "menor", "menor_igual", "maior", "maior_igual", "entre"]`, `valor: int >= 0`, `unidade: Literal["dias", "meses", "anos"]`, `valor_ate: int | None`, `unidade_ate: Literal["dias", "meses", "anos"] | None`. Validador cruzado para `entre` exigindo `valor_ate` e `valor <= valor_ate`.
- `Condicao`: `campo: str`, `operador: Literal["=", "!=", ">", ">=", "<", "<=", "entre", "em", "nao_nulo", "nulo"]`, `valor: Any`, `valor_ate: Any`, `unidade: str | None`.
- `Medida`: `tipo: Literal["contagem", "contagem_condicional", "razao", "media", "minimo", "maximo", "duracao_media"]`, `campo: str | None`, `condicao: Condicao | None`, `numerador: Condicao | None`, `denominador: Condicao | None`, `unidade: str | None`.
- `Dimensao`: `campo: str`, `granularidade: Literal["dia", "semana_epi", "mes", "trimestre", "semestre", "ano"] | None`.
- `Tempo`: `campo: Literal["DT_SIN_PRI", "DT_NOTIFIC", "DT_EVOLUCA", "DT_INTERNA", "DT_ENTUTI"] = "DT_SIN_PRI"`, `granularidade: Literal["dia", "semana_epi", "mes", "trimestre", "semestre", "ano"] | None`, `de: dt.date | None`, `ate: dt.date | None`, `ultimos: int | None`, `unidade_relativa: Literal["dias", "semanas", "meses", "anos"] | None`.
- `Cobertura`: `denominador: Literal["todos", "registros_com_campo_valido"] = "todos"`, `tratar_ignorados: Literal["excluir", "incluir_como_categoria"] = "excluir"`, `n_denominador: int | None = None`.
- `ProvenienciaIntencao`: `via: Literal["gramatica", "planner", "adaptador_legado"]`, `termos_consumidos: list[str] = []`, `termos_nao_resolvidos: list[str] = []`, `confianca: float = 1.0`.
- `QuerySpec`: `contrato_versao: Literal["1.0.0"] = "1.0.0"`, `escopo: Escopo` (importado de `consulta.py`), `medida: Medida`, `dimensoes: list[Dimensao] = []`, `filtros: list[Condicao] = []`, `idade: IdadeExpressao | None = None`, `tempo: Tempo | None = None`, `ordenacao: Ordenacao | None = None` (de `consulta.py`), `limite: int | None = None`, `cobertura: Cobertura = Field(default_factory=Cobertura)`, `proveniencia_intencao: ProvenienciaIntencao`.

- [ ] **Step 4: Executar testes de contrato para aprovação (GREEN)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_query_spec_contrato.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 1**

```bash
git add src/epidemai/query_spec.py tests/test_query_spec_contrato.py
git commit -m "feat(query_spec): contrato tipado QuerySpec com Pydantic v2"
```

---

### Task 2: Modelo do `RegistroCampos` e Catálogo Mínimo

**Files:**
- Create: `src/epidemai/registro_campos.py`
- Test: `tests/test_registro_campos.py`

**Interfaces:**
- Produces: `RegistroCampos`, `DefinicaoCampo`, `obter_registro_campos()` em `src/epidemai/registro_campos.py`.

- [ ] **Step 1: Escrever teste de integridade do registro de campos**

Em `tests/test_registro_campos.py`:
```python
from epidemai.registro_campos import obter_registro_campos, DefinicaoCampo

def test_registro_campos_nucleares_presentes():
    registro = obter_registro_campos()
    campos_essenciais = [
        "CS_SEXO", "NU_IDADE_N", "TP_IDADE", "BAIRRO_REF", "ZONA",
        "DT_SIN_PRI", "DT_NOTIFIC", "CLASSI_FIN", "UTI", "HOSPITAL", "SUPORT_VEN", "EVOLUCAO"
    ]
    for c in campos_essenciais:
        assert c in registro.campos, f"Campo essencial '{c}' ausente do registro"
        def_c = registro.obter(c)
        assert isinstance(def_c, DefinicaoCampo)
        assert def_c.campo == c
        assert def_c.rotulo != ""

def test_registro_campos_valida_valores_codificados():
    registro = obter_registro_campos()
    sexo = registro.obter("CS_SEXO")
    assert "M" in sexo.valores
    assert "F" in sexo.valores

    evolucao = registro.obter("EVOLUCAO")
    assert "2" in evolucao.valores  # Óbito
    assert evolucao.valores["2"].lower().startswith("obito")
```

- [ ] **Step 2: Executar teste para verificar falha (RED)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_registro_campos.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'epidemai.registro_campos')

- [ ] **Step 3: Implementar `RegistroCampos` em `src/epidemai/registro_campos.py`**

Modelar:
- `DefinicaoCampo`: `campo: str`, `rotulo: str`, `tipo: Literal["categorico", "codificado", "data", "numerico", "texto"]`, `valores: dict[str, str] = {}`, `validos: list[str] = []`, `ignorados: list[str] = []`, `nao_aplicavel: list[str] = []`, `dimensao: bool = False`, `medidas: list[str] = []`, `operadores: list[str] = ["="]`, `sinonimos: list[str] = []`, `denominador_padrao: Literal["todos", "registros_com_campo_valido"] = "todos"`, `disponibilidade: Literal["disponivel", "sem_dados"] = "disponivel"`.
- `RegistroCampos`: dicionário imutável com método `obter(campo: str) -> DefinicaoCampo`, `validar_campo(campo: str)`, `campos_por_tipo(tipo: str)`.
- Instanciar catálogo nuclear inicial:
  - `CS_SEXO`: M/F/I; rótulos Masculino, Feminino, Ignorado.
  - `NU_IDADE_N` e `TP_IDADE`: numérico e codificado (1=dias, 2=meses, 3=anos).
  - `BAIRRO_REF`: território com 49 categorias canônicas + `AREA RURAL DE MOSSORO` + `NAO INFORMADO`.
  - `ZONA`: Urbana, Rural, Não informado.
  - `DT_SIN_PRI` e `DT_NOTIFIC`: datas (2020 a 2026).
  - `CLASSI_FIN`: 1=Influenza, 2=Outro vírus, 3=Outro agente, 4=Não especificada, 5=COVID-19.
  - `UTI`, `HOSPITAL`: 1=Sim, 2=Não, 9=Ignorado.
  - `SUPORT_VEN`: 1=Sim invasivo, 2=Sim não invasivo, 3=Não, 9=Ignorado.
  - `EVOLUCAO`: 1=Cura, 2=Óbito, 3=Óbito outras causas, 9=Ignorado.

- [ ] **Step 4: Executar testes de registro para aprovação (GREEN)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_registro_campos.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 2**

```bash
git add src/epidemai/registro_campos.py tests/test_registro_campos.py
git commit -m "feat(registro): RegistroCampos com campos nucleares tipados do SIVEP"
```

---

### Task 3: Compilador SQL Genérico para `QuerySpec`

**Files:**
- Create: `src/epidemai/compilador_generico.py`
- Test: `tests/test_compilador_generico.py`

**Interfaces:**
- Consumes: `QuerySpec` de `src/epidemai/query_spec.py`, `RegistroCampos` de `src/epidemai/registro_campos.py`.
- Produces: `compilar_query_spec_sql(spec: QuerySpec, registro: RegistroCampos | None = None) -> tuple[str, list[Any]]` em `src/epidemai/compilador_generico.py`.

- [ ] **Step 1: Escrever testes cobrindo SQL gerado, parâmetros e CTEs**

Em `tests/test_compilador_generico.py`:
```python
from epidemai.query_spec import QuerySpec, Medida, Condicao, Dimensao, IdadeExpressao, Tempo
from epidemai.compilador_generico import compilar_query_spec_sql

def test_compilacao_contagem_simples():
    spec = QuerySpec(medida=Medida(tipo="contagem"))
    sql, params = compilar_query_spec_sql(spec)
    assert "COUNT(*) AS numerador" in sql
    assert params == []

def test_compilacao_filtro_territorial_rural_agregado():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor="AREA RURAL DE MOSSORO")]
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "_bairro IN (" in sql or "_bairro = ?" in sql
    assert "AREA RURAL DE MOSSORO" in params

def test_compilacao_idade_menor_que_2_anos():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="menor", valor=2, unidade="anos")
    )
    sql, params = compilar_query_spec_sql(spec)
    # Garante que cobre anos, meses e dias sem conflitar com idade_anos == 2
    assert "TP_IDADE = 3 AND NU_IDADE_N < ?" in sql
    assert "TP_IDADE = 2 AND NU_IDADE_N < ?" in sql

def test_compilacao_idade_maior_igual_60():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos")
    )
    sql, params = compilar_query_spec_sql(spec)
    assert "TP_IDADE = 3 AND NU_IDADE_N >= ?" in sql
    assert 60 in params
```

- [ ] **Step 2: Executar teste para verificar falha (RED)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_compilador_generico.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'epidemai.compilador_generico')

- [ ] **Step 3: Implementar compilador genérico em `src/epidemai/compilador_generico.py`**

- Construir CTEs de enriquecimento padrão (`base` com `_ano_epi`, `enr` com `_semana_epi`, `_bairro`, `_zona`, `_mes`) espelhando as expressões SQL validadas de `consulta.py`.
- Compilar filtros da lista `filtros`:
  - Se campo for `BAIRRO_REF` e valor for `AREA RURAL DE MOSSORO`, expandir para a cláusula `_bairro = 'AREA RURAL DE MOSSORO'`.
  - Se operador for `entre`, gerar `campo BETWEEN ? AND ?` com dois parâmetros.
  - Se operador for `em`, gerar `campo IN (?, ?, ...)` com placeholders correspondentes.
- Compilar bloco de idade (`IdadeExpressao`):
  - `menor`: `((TP_IDADE = 3 AND NU_IDADE_N < ?) OR (TP_IDADE = 2 AND NU_IDADE_N < ?) OR (TP_IDADE = 1 AND NU_IDADE_N < ?))`. Para 2 anos: 2 anos, 24 meses, 730.5 dias.
  - `maior_igual` / `maior`: `((TP_IDADE = 3 AND NU_IDADE_N >= ?) OR (TP_IDADE = 2 AND NU_IDADE_N >= ?))`.
  - `exato`: se `unidade == 'anos'`, para anos $\ge 1$, comparar `(CASE WHEN TP_IDADE = 3 THEN NU_IDADE_N WHEN TP_IDADE = 2 THEN CAST(NU_IDADE_N / 12 AS INTEGER) ELSE 0 END) = ?`. Se `unidade == 'meses'` e valor $\ge 12$, emitir nota de granularidade e mapear para `valor // 12` anos.
- Compilar medidas:
  - `contagem`: `COUNT(*)` numerador, `NULL` denominador.
  - `contagem_condicional`: `SUM(CASE WHEN <condicao> THEN 1 ELSE 0 END)` numerador; se `cobertura.denominador == "registros_com_campo_valido"`, denominador é `SUM(CASE WHEN <campo> IS NOT NULL AND <campo> != '' AND <campo> NOT IN (<ignorados>) THEN 1 ELSE 0 END)`.
  - `razao`: `numerador` e `denominador` especificados explicitamente.
- Compilar dimensões com `GROUP BY` e contagem de linha `_n`.

- [ ] **Step 4: Executar testes de compilação para aprovação (GREEN)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_compilador_generico.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 3**

```bash
git add src/epidemai/compilador_generico.py tests/test_compilador_generico.py
git commit -m "feat(compilador): compilador SQL generico para QuerySpec parametrizado"
```

---

### Task 4: Executor Genérico com k-anonimato e Avisos

**Files:**
- Create: `src/epidemai/executor_generico.py`
- Test: `tests/test_executor_generico.py`

**Interfaces:**
- Consumes: `QuerySpec`, `compilar_query_spec_sql`, `RegistroCampos`.
- Produces: `executar_query_spec_local(spec: QuerySpec, db_path: Path | str, *, suprimir_territorial: bool = False) -> dict[str, Any]` em `src/epidemai/executor_generico.py`.

- [ ] **Step 1: Escrever teste de execução e verificações de integridade**

Em `tests/test_executor_generico.py`:
```python
from pathlib import Path
from epidemai.config import settings
from epidemai.query_spec import QuerySpec, Medida, Condicao, IdadeExpressao
from epidemai.executor_generico import executar_query_spec_local

DB = settings.srag_db

def test_executar_total_casos():
    spec = QuerySpec(medida=Medida(tipo="contagem"))
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 2445
    assert res["selo"] in ("DADO", "DADO_PARCIAL")
    assert res["metadados"]["snapshot_registros"] == 2445

def test_executar_menores_2_anos_retorna_314():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="menor", valor=2, unidade="anos")
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 314

def test_executar_maiores_60_anos_retorna_906():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos")
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 906

def test_executar_area_rural_retorna_133():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor="AREA RURAL DE MOSSORO")]
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 133
```

- [ ] **Step 2: Executar teste para verificar falha (RED)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_executor_generico.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'epidemai.executor_generico')

- [ ] **Step 3: Implementar executor genérico em `src/epidemai/executor_generico.py`**

- Conectar ao SQLite read-only (`_conectar_readonly` de `consulta.py`).
- Executar SQL compilado com `compilar_query_spec_sql`.
- Avaliar k-anonimato: se a consulta tiver filtro ou dimensão de `BAIRRO_REF` e contagem de registros $n < 5$, anexar aviso `celula_pequena` (ou suprimir se `suprimir_territorial=True`).
- Avaliar anos de borda: se `anos_epi` contiver 2020 ou 2026, anexar aviso `periodo_incompleto`.
- Extrair `denominador` e `numerador` para métricas escalares e para cada item de `serie`.
- Adicionar bloco `cobertura` detalhando `denominador`, `n_denominador` e percentual de completude.
- Estruturar retorno compatível com `ResultadoConsulta`.

- [ ] **Step 4: Executar testes de execução para aprovação (GREEN)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_executor_generico.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 4**

```bash
git add src/epidemai/executor_generico.py tests/test_executor_generico.py
git commit -m "feat(executor): executor generico com k-anonimato e cobertura amostral"
```

---

### Task 5: Adaptador Legado `Consulta` v0.1 ↔ `QuerySpec`

**Files:**
- Create: `src/epidemai/adaptador_legado.py`
- Test: `tests/test_adaptador_legado.py`

**Interfaces:**
- Consumes: `Consulta` de `src/epidemai/consulta.py`, `QuerySpec` de `src/epidemai/query_spec.py`.
- Produces: `converter_consulta_para_query_spec(consulta: Consulta) -> QuerySpec` e `executar_consulta_via_query_spec(consulta: Consulta, db_path: Path | str) -> dict[str, Any]` em `src/epidemai/adaptador_legado.py`.

- [ ] **Step 1: Escrever teste de conversão e paridade com `Consulta`**

Em `tests/test_adaptador_legado.py`:
```python
from epidemai.consulta import Consulta, MetricaID, Filtros, DimensaoID
from epidemai.config import settings
from epidemai.adaptador_legado import converter_consulta_para_query_spec, executar_consulta_via_query_spec

DB = settings.srag_db

def test_adaptador_letalidade_encerrados():
    c = Consulta(metrica=MetricaID.LETALIDADE_ENCERRADOS)
    spec = converter_consulta_para_query_spec(c)
    assert spec.medida.tipo == "razao"
    assert spec.medida.numerador.operador == "="
    assert spec.medida.numerador.campo == "EVOLUCAO"
    assert spec.medida.numerador.valor == 2

    res = executar_consulta_via_query_spec(c, DB)
    assert abs(res["valor"] - 29.15) < 0.05
    assert res["numerador"]["valor"] == 688
    assert res["denominador"]["valor"] == 2360
```

- [ ] **Step 2: Executar teste para verificar falha (RED)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_adaptador_legado.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'epidemai.adaptador_legado')

- [ ] **Step 3: Implementar adaptador legado em `src/epidemai/adaptador_legado.py`**

- Mapear cada `MetricaID` de `Consulta` para `Medida`:
  - `CASOS_NOTIFICADOS` → `Medida(tipo="contagem")`
  - `CASOS_CONFIRMADOS` → `Medida(tipo="contagem_condicional", condicao=Condicao(campo="CLASSI_FIN", operador="em", valor=[1, 5]))`
  - `OBITOS_TOTAIS` → `Medida(tipo="contagem_condicional", condicao=Condicao(campo="EVOLUCAO", operador="=", valor=2))`
  - `INTERNACOES_UTI` → `Medida(tipo="contagem_condicional", condicao=Condicao(campo="UTI", operador="=", valor=1))`
  - `HOSPITALIZACOES_TOTAIS` → `Medida(tipo="contagem_condicional", condicao=Condicao(campo="HOSPITAL", operador="=", valor=1))`
  - `SUPORTE_VENTILATORIO` → `Medida(tipo="contagem_condicional", condicao=Condicao(campo="SUPORT_VEN", operador="em", valor=[1, 2]))`
  - `LETALIDADE_ENCERRADOS` → `Medida(tipo="razao", numerador=Condicao(campo="EVOLUCAO", operador="=", valor=2), denominador=Condicao(campo="EVOLUCAO", operador="em", valor=[1, 2]), unidade="%")`
  - `LETALIDADE_NOTIFICADOS` → `Medida(tipo="razao", numerador=Condicao(campo="EVOLUCAO", operador="=", valor=2), denominador=None, unidade="%")`
  - `TAXA_UTI_HOSPITALIZADOS` → `Medida(tipo="razao", numerador=Condicao(campo="UTI", operador="=", valor=1), denominador=Condicao(campo="HOSPITAL", operador="=", valor=1), unidade="%")`
- Mapear filtros de `Filtros` para lista de `Condicao` e `IdadeExpressao`.
- Mapear `dimensoes` e `ordenacao`.
- Executar via `executar_query_spec_local` e devolver no formato `ResultadoConsulta`.

- [ ] **Step 4: Executar testes do adaptador e rodar suíte de paridade (GREEN)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_adaptador_legado.py tests/test_consulta_dados.py -q`
Expected: PASS (todos os testes de paridade continuam verdes)

- [ ] **Step 5: Commit Task 5**

```bash
git add src/epidemai/adaptador_legado.py tests/test_adaptador_legado.py
git commit -m "feat(adaptador): adaptador de paridade entre Consulta v0.1 e QuerySpec"
```

---

### Task 6: Verificação de Ponta a Ponta dos Casos P0 de Idade, Tempo e Território

**Files:**
- Create: `tests/test_queryspec_p0_regressoes.py`
- Test: Full suites

**Interfaces:**
- Proves: Eliminação dos bugs de idade (menores de 2 anos, maiores de 60, crianças de 18 meses com nota de granularidade), agregação de território rural (133 casos) e rejeição de anos fora de [2020..2026].

- [ ] **Step 1: Escrever suíte de testes de regressão dos casos P0**

Em `tests/test_queryspec_p0_regressoes.py`:
```python
import pytest
from epidemai.config import settings
from epidemai.query_spec import QuerySpec, Medida, Condicao, IdadeExpressao, Tempo
from epidemai.executor_generico import executar_query_spec_local

DB = settings.srag_db

def test_p0_menores_2_anos_nao_da_zero():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="menor", valor=2, unidade="anos")
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 314, f"Esperado 314 casos, obteve {res['valor']}"

def test_p0_maiores_60_anos_nao_da_28():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos")
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 906, f"Esperado 906 casos, obteve {res['valor']}"

def test_p0_crianca_18_meses_aproxima_para_1_ano_com_nota():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        idade=IdadeExpressao(operador="exato", valor=18, unidade="meses")
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 62, "18 meses deve mapear para 1 ano completo (62 casos)"
    avisos_codigos = [a["codigo"] for a in res.get("avisos", [])]
    assert "aproximacao_granularidade_idade" in avisos_codigos

def test_p0_area_rural_consolida_133_casos():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[Condicao(campo="BAIRRO_REF", operador="=", valor="AREA RURAL DE MOSSORO")]
    )
    res = executar_query_spec_local(spec, DB)
    assert res["valor"] == 133, f"Esperado 133 registros rurais agregados, obteve {res['valor']}"
```

- [ ] **Step 2: Executar testes de regressão dos casos P0 (GREEN)**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_queryspec_p0_regressoes.py -v`
Expected: PASS

- [ ] **Step 3: Rodar suíte completa de testes do backend para garantir zero regressão**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: Todos os testes existentes e novos passando (370+ testes).

- [ ] **Step 4: Commit Task 6**

```bash
git add tests/test_queryspec_p0_regressoes.py
git commit -m "test(regressoes): testes comprovando correcao de casos P0 de idade, tempo e territorio"
```
