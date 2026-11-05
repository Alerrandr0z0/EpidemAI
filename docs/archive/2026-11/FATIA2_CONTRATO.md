# Fatia 2 — Contrato Normativo `QuerySpec` e `ResultadoConsulta` (v1.0.0)

**Status:** especificação normativa implementada em `src/epidemai/query_spec.py` (v1.0.0)
com Pydantic v2 (`extra="forbid"`), semântica temporal epidemiológica (`DT_SIN_PRI` canônico),
normalização territorial de bairros/zonas, limiar $k=5$, compilação genérica aberta (`compilador_generico.py`)
e executor tipado (`executor_generico.py`).

**Escopo:** subfatia 2A (Mossoró, snapshot local SQLite). A subfatia 2B reutiliza o mesmo contrato
com outro backend de execução.

**Documentos relacionados:**
- [`FATIA2_AGENTE_DADOS.md`](FATIA2_AGENTE_DADOS.md) — visão, semântica e roadmap.
- [`docs/PENDENCIAS.md`](../../PENDENCIAS.md) — revisão e backlog.

**Versão do contrato:** `1.0.0`. **Versão do catálogo:** `v0.1`.

---

## 1. Princípios

1. O LLM **preenche** o contrato (`QuerySpec`); não escreve SQL, Malloy ou código arbitrário.
2. O contrato é **fechado** (`extra="forbid"`): campo desconhecido, tipo incompatível ou valor fora de domínio fail-closed.
3. A `Medida` é aberta e composável (contagem, contagem_condicional, razao, media, duracao_media, minimo, maximo) com tipagem estrita de `Condicao`.
4. Um `QuerySpec` produz um envelope tipado com `valor`, `numerador`, `denominador`, `serie` (quando houver agregação), proveniência e avisos.
5. Todo resultado quantitativo carrega metadados com hash SHA-256 do snapshot, data de corte e selo de integridade.

---

## 2. `QuerySpec` — Exemplo Canônico

```json
{
  "contrato_versao": "1.0.0",
  "escopo": {
    "agravo": "SRAG",
    "territorio": "Mossoró",
    "fonte": "2A"
  },
  "medida": {
    "tipo": "razao",
    "numerador": {
      "campo": "EVOLUCAO",
      "operador": "=",
      "valor": 2
    },
    "denominador": {
      "campo": "EVOLUCAO",
      "operador": "em",
      "valor": [1, 2]
    },
    "unidade": "%"
  },
  "dimensoes": [
    {
      "campo": "ano_epi"
    }
  ],
  "filtros": [
    {
      "campo": "bairro",
      "operador": "em",
      "valor": ["SANTO ANTONIO"]
    },
    {
      "campo": "classi_fin",
      "operador": "em",
      "valor": [5]
    },
    {
      "campo": "UTI",
      "operador": "=",
      "valor": 1
    },
    {
      "campo": "sexo",
      "operador": "=",
      "valor": "F"
    }
  ],
  "idade": {
    "operador": "maior_igual",
    "valor": 60,
    "unidade": "anos"
  },
  "tempo": null,
  "ordenacao": {
    "campo": "valor",
    "direcao": "desc"
  },
  "limite": 10,
  "cobertura": {
    "denominador": "todos",
    "tratar_ignorados": "excluir"
  },
  "proveniencia_intencao": {
    "via": "planner",
    "termos_consumidos": [],
    "termos_nao_resolvidos": [],
    "confianca": 1.0
  }
}
```

---

## 3. Campos do `QuerySpec`

| Campo | Tipo | Obrigatório | Descrição / Regra |
|---|---|---|---|
| `contrato_versao` | `Literal["1.0.0"]` | sim | Versão normativa única do contrato (`"1.0.0"`). |
| `escopo.agravo` | `str` | sim | Padrão `"SRAG"`. |
| `escopo.territorio` | `str` | sim | Padrão `"Mossoró"`. |
| `escopo.fonte` | `Literal["2A", "2B"]` | sim | `"2A"` para snapshot local. |
| `medida` | `Medida` | sim | Tipo da métrica (`contagem`, `contagem_condicional`, `razao`, `media`, `duracao_media`, `minimo`, `maximo`) com condições estritas. |
| `dimensoes` | `list[Dimensao]` | não | Campos de agrupamento (sem duplicatas). `[]` = escalar. |
| `filtros` | `list[Condicao]` | não | Condições com `campo`, `operador` (`=`, `!=`, `<`, `<=`, `>`, `>=`, `em`, `entre`, `nulo`, `nao_nulo`), `valor`. |
| `idade` | `IdadeExpressao \| None` | não | Expressão de idade com `operador` (`exato`, `menor`, `menor_igual`, `maior`, `maior_igual`, `entre`), `valor`, `valor_ate`, `unidade`. |
| `tempo` | `Tempo \| None` | não | Recorte temporal por `campo` (`DT_SIN_PRI`, `DT_NOTIFIC`), `de`, `ate`, `granularidade`. Exclusivo com `ano_epi` em `filtros`. |
| `ordenacao` | `Ordenacao \| None` | não | `campo` e `direcao` (`asc`/`desc`). |
| `limite` | `int \| None` | não | Faixa `1..1000`. |
| `cobertura` | `Cobertura` | não | Configuração de denominador e valores ignorados. |
| `proveniencia_intencao` | `ProvenienciaIntencao` | não | Auditoria de proveniência (`via`: `"gramatica" \| "planner"`). |

---

## 4. `ResultadoConsulta` — Exemplo Canônico

```json
{
  "selo": "DADO",
  "contrato_versao": "1.0.0",
  "consulta": { ... },
  "spec": { ... },
  "query_spec": { ... },
  "metrica": {
    "rotulo": "Letalidade (casos encerrados)",
    "unidade": "%",
    "tipo": "taxa",
    "fonte_definicao": "srag.api.routers_core:get_summary (death_rate)"
  },
  "valor": 29.15,
  "numerador": {
    "rotulo": "óbitos",
    "valor": 688
  },
  "denominador": {
    "rotulo": "casos encerrados",
    "valor": 2360
  },
  "serie": null,
  "metadados": {
    "snapshot": "srag_mossoro.db",
    "snapshot_sha256": "77b0de8e300af875816d3d66016fdd5cc4abab94960921d58d3ea5882927748e",
    "snapshot_ate": "2026-01-06",
    "snapshot_epi_ate": "2025-12-19",
    "snapshot_registros": 2445,
    "catalogo_versao": "v0.1",
    "contrato_versao": "1.0.0",
    "gerado_em": "2026-10-29T12:00:00Z"
  },
  "avisos": []
}
```

### 4.1 Avisos Semânticos

| Código | Descrição | Comportamento |
|---|---|---|
| `denominador_zero` | Denominador nulo em métrica de razão | `valor: null`, motivo explícito, selo `SEM_RESPOSTA` |
| `denominador_pequeno` | Denominador abaixo do limiar (20) | Número preservado + aviso informativo |
| `periodo_incompleto` | Ano epidemiológico incompleto no snapshot (ex.: 2020, 2026) | Aviso + dado parcial |
| `ano_fora_do_snapshot` | Ano solicitado fora da janela coberta pelo banco | `valor: null` / `0` com aviso fail-closed |
| `dados_desatualizados` | Defasagem superior ao limiar configurado | Aviso informativo |
| `supressao_territorial` | Célula com contagem $< 5$ em agregações agregadas | Linha suprimida com aviso |
| `celula_pequena` | Consulta pontual conversacional com $1 \le n < 5$ | Valor mantido + aviso informativo |
| `serie_vazia` | Nenhum registro correspondente ao filtro | `valor: 0` para contagem, `null` para razão |
| `aproximacao_granularidade_idade` | Idade em meses consolidada para anos | Valor aproximado com nota explicativa |

---

## 5. Ferramenta de Chamada LLM (`tool_definition.py`)

A ferramenta `consultar_dados_srag` exportada para chamadas de função OpenAI é derivada diretamente do schema Pydantic de `QuerySpec`:

```python
from epidemai.tool_definition import obter_tool_definition_srag

tool = obter_tool_definition_srag()
# tool["function"]["parameters"] == QuerySpec.model_json_schema()
```
