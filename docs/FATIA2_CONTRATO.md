# Fatia 2 — Contrato `Consulta` e `ResultadoConsulta` (v0.1)

**Status:** especificação normativa implementada em `src/epidemai/consulta.py` (v0.1)
com Pydantic v2 (`extra="forbid"`), semântica temporal epidemiológica (`DT_SIN_PRI`),
normalização territorial de bairros/zonas, limiar $k=5$ e proveniência estrita.

**Escopo:** subfatia 2A (Mossoró, snapshot local). A 2B reutiliza o mesmo contrato
com outro adaptador de execução.

**Documentos relacionados:**
- [`FATIA2_AGENTE_DADOS.md`](FATIA2_AGENTE_DADOS.md) — visão, semântica e roadmap.
- [`FATIA2_REVISAO.md`](FATIA2_REVISAO.md) — revisão e backlog P0/P1/P2.

**Versão do contrato:** `0.1.0` (alvo). **Versão do catálogo:** `v0.1`.

---

## 1. Princípios

1. O LLM **preenche** o contrato; não escreve SQL, Malloy ou expressão de agregação.
2. O contrato é **fechado**: campo desconhecido, tipo errado ou enum inválido → erro.
3. A métrica define numerador e denominador; o filtro não pode redefini-los.
4. Uma `Consulta` produz um `ResultadoConsulta` com valor, numerador, denominador,
   série (quando houver), proveniência e avisos.
5. Nenhum resultado é apresentado sem selo e sem `snapshot_ate`.

---

## 2. `Consulta` — exemplo canônico

```json
{
  "contrato_versao": "0.1.0",
  "escopo": {
    "agravo": "SRAG",
    "territorio": "Mossoró",
    "fonte": "2A"
  },
  "metrica": "letalidade_encerrados",
  "dimensoes": ["ano_epi"],
  "filtros": {
    "anos_epi": [2021, 2022, 2023, 2024, 2025],
    "bairros": ["SANTO ANTONIO"],
    "classi_fin": [5],
    "gravidade": ["uti"],
    "sexo": "F",
    "faixa_etaria": "idoso_60_mais"
  },
  "ordenacao": {
    "campo": "valor",
    "direcao": "desc"
  },
  "limite": 10
}
```

> **v0 atual:** usa `dimensoes: ["ano"]` e `filtros.anos` com ano civil de
> `DT_NOTIFIC`; não tem `escopo`, `contrato_versao` nem `periodo.base`.

---

## 3. Campos

| Campo | Tipo | Obrigatório | Regra | v0 atual |
|---|---|---|---|---|
| `contrato_versao` | string `x.y.z` | sim (v0.1) | Versão do schema | ausente |
| `escopo.agravo` | enum | sim (v0.1) | `SRAG` na 2A | ausente |
| `escopo.territorio` | enum | sim (v0.1) | `Mossoró` na 2A | ausente |
| `escopo.fonte` | enum | sim (v0.1) | `2A` ou `2B` | ausente |
| `metrica` | enum | sim | Uma das 9 métricas do catálogo | sim |
| `dimensoes` | lista de enum | não | Sem duplicatas; `[]` = escalar | `ano`, `mes`, `bairro`, `zona`, `sexo`, `classi_fin` |
| `filtros.anos_epi` | lista de int | não | Anos epidemiológicos disponíveis (2020–2025) | `anos` (ano civil) |
| `filtros.periodo` | objeto | não | `de`/`ate` ISO; `de <= ate`; `base` em `sintomas`/`notificacao` | `periodo` sem `base` |
| `filtros.bairros` | lista de string | não | Labels canônicos; normalizar antes de comparar | cru |
| `filtros.classi_fin` | lista de int | não | `1..5`; conflito com `casos_confirmados` → erro | sim |
| `filtros.gravidade` | lista de enum | não | `uti`, `internacao`, `ventilacao` | sim |
| `filtros.sintomas` | lista de enum | não | **Não implementado no v0**; remover ou implementar | aceito e ignorado |
| `filtros.sexo` | enum | não | `M`, `F`, `I` | sim |
| `filtros.faixa_etaria` | enum | não | `menor_2`, `idoso_60_mais` (v0.1) | sim |
| `filtros.municipio` | string | não | **Remover**: território pertence a `escopo` | aceito e ignorado |
| `ordenacao.campo` | enum | não | `valor`, `numerador`, `denominador` ou uma dimensão do SELECT | fallback silencioso |
| `ordenacao.direcao` | enum | não | `asc`/`desc` (case-insensitive) | texto livre |
| `limite` | int | não | `1..1000` na 2A; default sem limite para escalar | aceita string/0/negativo |

### 3.1 Enums

**Métricas:** `casos_notificados`, `casos_confirmados`, `obitos_totais`,
`internacoes_uti`, `hospitalizacoes_totais`, `suporte_ventilatorio`,
`letalidade_encerrados`, `letalidade_notificados`, `taxa_uti_hospitalizados`.

**Dimensões:** `ano_epi`, `semana_epi`, `mes`, `ano_notificacao`, `bairro`, `zona`,
`sexo`, `classi_fin`.

> **v0 atual:** `ano` (ano civil de notificação), `mes`, `bairro`, `zona`, `sexo`,
> `classi_fin`. `ano_epi`, `semana_epi` e `ano_notificacao` ainda não existem.

**Gravidade:** `uti` (`UTI=1`), `internacao` (`HOSPITAL=1`), `ventilacao`
(`SUPORT_VEN IN (1,2)`).

**Classificação final:** `1` Influenza, `2` Outro vírus respiratório, `3` Outro
agente, `4` Não especificado, `5` COVID-19, `null` sem classificação.

**Faixa etária:** `menor_2` (dias/meses/anos normalizados), `idoso_60_mais`.

---

## 4. Regras de validação

| ID | Regra | Ação |
|---|---|---|
| **R1** | `extra="forbid"`: qualquer campo desconhecido | Erro 422 |
| **R2** | `metrica` fora do catálogo | Erro 422 |
| **R3** | `dimensoes` com item fora do enum ou duplicado | Erro 422 |
| **R4** | `anos_epi` fora dos anos disponíveis (2020–2025) | Erro 422 |
| **R5** | `periodo.de > periodo.ate` | Erro 422 |
| **R6** | `anos_epi` e `periodo` preenchidos juntos | Erro 422 (evitar ambiguidade) |
| **R7** | `casos_confirmados` + `classi_fin` não subconjunto de `{1,5}` | Erro 422 |
| **R8** | `bairros` como string em vez de lista | Erro 422 |
| **R9** | `sintomas` presente no v0.1 | Erro 422 (não implementado) |
| **R10** | `ordenacao.campo` não presente no SELECT | Erro 422 |
| **R11** | `ordenacao.direcao` fora de `{asc, desc}` | Erro 422 |
| **R12** | `limite` fora de `1..1000` | Erro 422 |
| **R13** | `escopo.agravo != "SRAG"` na 2A | Recusa de escopo |
| **R14** | `escopo.territorio != "Mossoró"` na 2A | Recusa/2B |
| **R15** | `periodo` inclui 2026 | `aviso: periodo_incompleto` ou recusa |
| **R16** | `SQL`/`params`/`query` no payload | Erro 422 (campo proibido) |

### 4.1 Combinações proibidas

- `casos_confirmados` + `classi_fin: [2]` — o filtro contradiz a métrica.
- `casos_confirmados` + `classi_fin: []` — vazio é “todos”, mas a métrica já fixa
  `{1,5}`; aceitar apenas `[]` como “sem filtro adicional”.
- `letalidade_encerrados` + `filtros` que removem `EVOLUCAO` — não há filtro de
  evolução no contrato; se houver no futuro, a métrica deve ser invariante.
- `anos_epi` + `periodo` — escolher um dos dois.
- `municipio` — remover; usar `escopo.territorio`.
- `dimensoes: ["bairro"]` + `limite` alto — aplicar `k=5` e aviso.

---

## 5. `ResultadoConsulta` — exemplo canônico

```json
{
  "selo": "DADO",
  "contrato_versao": "0.1.0",
  "consulta": {
    "metrica": "letalidade_encerrados",
    "dimensoes": [],
    "filtros": {}
  },
  "metrica": {
    "id": "letalidade_encerrados",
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
    "catalogo_versao": "v0.1",
    "gerado_em": "2026-10-26T00:00:00-03:00"
  },
  "avisos": []
}
```

### 5.1 Regras do resultado

- `valor` é `null` quando a métrica é indefinida (ex.: denominador zero). Nesse caso,
  incluir `motivo`.
- Para contagens, `numerador` é o próprio valor e `denominador` é `null`.
- Para taxas/proporções, `numerador` e `denominador` são obrigatórios.
- `serie` é uma lista de objetos; cada item tem as dimensões + `valor` +
  `numerador`/`denominador` quando a métrica for taxa.
- `sql_gerado` e `params` **não** vão no cartão do usuário; ficam no log de auditoria.
- Nenhum código cru (`5`, `M`, `"05"`) sai no cartão; usar labels.

### 5.2 Avisos

| Código | Quando | Efeito |
|---|---|---|
| `denominador_zero` | taxa sem denominador | `valor: null` + motivo |
| `denominador_pequeno` | taxa com `n` abaixo do limiar (ex.: 20) | Número + aviso; **sem supressão** |
| `periodo_incompleto` | período inclui 2026 ou ano corrente | Aviso; para pergunta anual, recusa |
| `dados_desatualizados` | `snapshot_ate` antigo | Aviso + data |
| `supressao_territorial` | células `< 5` suprimidas em exportação/batch (`suprimir_territorial=True`) | Aviso + critério (`valor: null` ou linha descartada) |
| `celula_pequena` | células com $1 \le n < k=5$ no canal conversacional (`suprimir_territorial=False`) | Número mantido + aviso `"célula com {n} registro(s) < k=5"`; sem supressão |
| `serie_vazia` | nenhum registro no recorte | `valor: 0` para contagem; `null` para taxa |
| `escopo_invalido` | agravo/território fora da 2A | `SEM_RESPOSTA` |

### 5.3 Selo

| Selo | Significado |
|---|---|
| `DADO` | Resposta inteiramente determinística do snapshot, sem avisos relevantes |
| `DADO_PARCIAL` | Dado + aviso (período incompleto, supressão, denominador pequeno, célula pequena) ou híbrido com documental |
| `SEM_RESPOSTA` | Escopo inválido, período indisponível ou falha de validação |
| `DOCUMENTAL` | Rota documental existente (inalterada) |
| `WEB` | Deepsearch existente (inalterado) |

> **v0 atual:** não há selo `DADO`/`DADO_PARCIAL`; o caminho analítico não é
> integrado ao `pipeline.py`.

### 5.4 Política Territorial no Canal Conversacional (`suprimir_territorial=False`)

No canal conversacional (rotas `/perguntar` e `/perguntar-stream` via `epidemai.analitico`), a política de privacidade territorial difere das exportações públicas agregadas em lote:

1. **Execução com `suprimir_territorial=False`:**
   - Em diálogos analíticos pontuais sobre coortes específicas (ex.: *"Taxa de letalidade dos homens com 22 anos em Alto do Sumaré"* ou *"Quantos casos de mulheres de 22 anos no Centro?"*), a supressão territorial cega levaria à emissão indevida de `SEM_RESPOSTA` ou omissão quando o usuário questiona a veracidade de números nulos ou raros.
   - Para evitar confusão epistêmica ou falsos negativos em vigilância ativa, valores pontuais com $1 \le n < 5$ são **preservados** e acompanhados explicitamente pelo aviso `celula_pequena`:
     ```text
     "célula com {n} registro(s) < k=5"
     ```
   - Quando $n = 0$, não há dados individuais sensíveis a preservar; o sistema confirma determinísticamente a ausência de registros (`0 casos` / `Nenhum caso apurado`) com selo `DADO` ou `DADO_PARCIAL`.

2. **Diferença em relação a relatórios batch:**
   - Em endpoints analíticos agregados ou tabulações públicas gerais, `suprimir_territorial=True` permanece ativo por padrão, aplicando o limiar $k=5$ estrito (`supressao_territorial`).

---

## 6. Exemplos válidos

### 6.1 Total de casos

```json
{
  "escopo": {"agravo": "SRAG", "territorio": "Mossoró", "fonte": "2A"},
  "metrica": "casos_notificados"
}
```

Resultado: `valor: 2445`, `numerador: 2445`, `denominador: null`.

### 6.2 Série anual epidemiológica

```json
{
  "escopo": {"agravo": "SRAG", "territorio": "Mossoró", "fonte": "2A"},
  "metrica": "casos_notificados",
  "dimensoes": ["ano_epi"],
  "filtros": {"anos_epi": [2021, 2022, 2023, 2024, 2025]},
  "ordenacao": {"campo": "ano_epi", "direcao": "asc"}
}
```

### 6.3 Letalidade por COVID-19

```json
{
  "escopo": {"agravo": "SRAG", "territorio": "Mossoró", "fonte": "2A"},
  "metrica": "letalidade_encerrados",
  "filtros": {"classi_fin": [5]}
}
```

Resultado: `valor: 32.53`, `numerador: 484`, `denominador: 1488`.

### 6.4 Top-5 bairros

```json
{
  "escopo": {"agravo": "SRAG", "territorio": "Mossoró", "fonte": "2A"},
  "metrica": "casos_notificados",
  "dimensoes": ["bairro"],
  "ordenacao": {"campo": "valor", "direcao": "desc"},
  "limite": 5
}
```

Aplicar normalização e `k=5`; se houver supressão, `aviso: supressao_territorial`.

---

## 7. Exemplos inválidos

| Payload | Erro |
|---|---|
| `{"metrica": "taxa_mortalidade"}` | R2 — métrica desconhecida |
| `{"metrica": "casos_notificados", "dimensao": ["ano_epi"]}` | R1 — campo desconhecido (typo) |
| `{"metrica": "casos_notificados", "filtros": {"bairros": "SANTO ANTONIO"}}` | R8 — string em vez de lista |
| `{"metrica": "casos_notificados", "ordenacao": {"campo": "valor", "direcao": "desc; DROP TABLE casos_srag"}}` | R11 — direção inválida |
| `{"metrica": "casos_confirmados", "filtros": {"classi_fin": [2]}}` | R7 — filtro contradiz a métrica |
| `{"metrica": "casos_notificados", "filtros": {"sintomas": ["febre"]}}` | R9 — não implementado |
| `{"metrica": "casos_notificados", "filtros": {"anos_epi": [2026]}}` | R15 — período incompleto |
| `{"metrica": "casos_notificados", "filtros": {"municipio": "Natal"}}` | R1/R14 — território fora do escopo |

---

## 8. Esboço Pydantic (alvo)

```python
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal

class Escopo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agravo: Literal["SRAG"]
    territorio: Literal["Mossoró"]
    fonte: Literal["2A", "2B"]

class Periodo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    de: str
    ate: str
    base: Literal["sintomas", "notificacao"] = "sintomas"

class Filtros(BaseModel):
    model_config = ConfigDict(extra="forbid")
    anos_epi: list[int] = []
    periodo: Periodo | None = None
    bairros: list[str] = []
    classi_fin: list[int] = []
    gravidade: list[Literal["uti", "internacao", "ventilacao"]] = []
    sexo: Literal["M", "F", "I"] | None = None
    faixa_etaria: Literal["menor_2", "idoso_60_mais"] | None = None

class Ordenacao(BaseModel):
    model_config = ConfigDict(extra="forbid")
    campo: str = "valor"
    direcao: Literal["asc", "desc"] = "desc"

class Consulta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contrato_versao: Literal["0.1.0"] = "0.1.0"
    escopo: Escopo
    metrica: Literal[
        "casos_notificados", "casos_confirmados", "obitos_totais",
        "internacoes_uti", "hospitalizacoes_totais", "suporte_ventilatorio",
        "letalidade_encerrados", "letalidade_notificados",
        "taxa_uti_hospitalizados",
    ]
    dimensoes: list[Literal[
        "ano_epi", "semana_epi", "mes", "ano_notificacao",
        "bairro", "zona", "sexo", "classi_fin",
    ]] = []
    filtros: Filtros = Filtros()
    ordenacao: Ordenacao | None = None
    limite: int | None = Field(default=None, ge=1, le=1000)

    @model_validator(mode="after")
    def _regras(self):
        if self.filtros.anos_epi and self.filtros.periodo:
            raise ValueError("Use anos_epi ou periodo, não ambos")
        if len(set(self.dimensoes)) != len(self.dimensoes):
            raise ValueError("Dimensões duplicadas")
        if self.metrica == "casos_confirmados" and self.filtros.classi_fin:
            if not set(self.filtros.classi_fin) <= {1, 5}:
                raise ValueError("classi_fin contradiz casos_confirmados")
        return self
```

---

## 9. Mapeamento para SQL (2A)

| Métrica | Agregação |
|---|---|
| `casos_notificados` | `COUNT(*)` |
| `casos_confirmados` | `COUNT(*) FILTER (WHERE CLASSI_FIN IN (1,5))` |
| `obitos_totais` | `SUM(CASE WHEN EVOLUCAO = 2 THEN 1 ELSE 0 END)` |
| `internacoes_uti` | `SUM(CASE WHEN UTI = 1 THEN 1 ELSE 0 END)` |
| `hospitalizacoes_totais` | `SUM(CASE WHEN HOSPITAL = 1 THEN 1 ELSE 0 END)` |
| `suporte_ventilatorio` | `SUM(CASE WHEN SUPORT_VEN IN (1,2) THEN 1 ELSE 0 END)` |
| `letalidade_encerrados` | `100.0 * óbitos / NULLIF(encerrados, 0)` |
| `letalidade_notificados` | `100.0 * óbitos / NULLIF(COUNT(*), 0)` |
| `taxa_uti_hospitalizados` | `100.0 * UTI / NULLIF(hospitalizados, 0)` (definição pendente) |

**Dimensões temporais:**

```sql
-- ano_epi: ano da quarta-feira da semana que começa no domingo
-- Implementar como função determinística no Python (UDF) ou
-- pré-calcular colunas no snapshot (recomendado para performance e paridade).
```

Recomendação: pré-calcular `ano_epi`, `semana_epi` e `mes_epi` no export sanitizado,
com a mesma função do SRAGBack; o compilador apenas filtra/agrupa por essas colunas.
Isso elimina SQL complexo e garante paridade.

---

## 10. Mapeamento para a API nacional (2B)

O mesmo `Consulta` é traduzido para o payload tipado da API nacional:

```json
{
  "metrica": "letalidade_encerrados",
  "dimensoes": ["ano_epi"],
  "filtros": {"classi_fin": [5], "territorio": "Mossoró"},
  "periodo": {"de": "2021-01-01", "ate": "2025-12-31"}
}
```

O adaptador 2B não gera SQL; ele valida o mesmo catálogo e normaliza a resposta para
o mesmo `ResultadoConsulta`. A diferença fica no `escopo.fonte` e no `metadados`.

---

## 11. Arquitetura Conversacional: `FactPack`, `ClaimTipada` e Streaming em Duas Fases

Para garantir grounding absoluto, latência de primeiro token (TTFT) abaixo de 50ms e blindagem contra alucinações numéricas na camada de linguagem natural, o canal analítico adota um pipeline de duas fases fundamentado no contrato tipado de fatos.

### 11.1 Contrato de Fundamentação: `FactPack` e `ClaimTipada`

Toda resposta do agente analítico constrói um pacote autocontido de fatos extraídos diretamente do SQLite (`epidemai.claims_guard`):

```python
@dataclass
class ClaimTipada:
    """Afirmação factual elementar derivada diretamente do SQLite."""
    entidade: str      # ex: "homens de 22 anos no Alto do Sumaré", "total de Mossoró"
    metrica: str       # ex: "casos_notificados", "letalidade_encerrados", "numerador", "denominador"
    valor: int | float # valor numérico exato extraído do banco
    periodo: str       # ex: "2021 a 2025"

@dataclass
class FactPack:
    """Conjunto autocontido de fatos autorizados para síntese conversacional."""
    claims: list[ClaimTipada]
    periodo_extenso: str
    coorte: str
    valores_validos: dict[int | float, list[Any]]
```

#### Enriquecimento de Coorte e Vizinhança
Em consultas escalares territoriais, o `FactPack` enriquece automaticamente o contexto para responder dúvidas de confirmação e elipses:
1. **Total da coorte no território:** contagem agregada da demografia selecionada no bairro (ex.: total de homens no Alto do Sumaré).
2. **Vizinhos etários imediatos:** identifica o registro não-nulo imediatamente inferior e superior na mesma coorte territorial (ex.: homens de 21 e 24 anos), permitindo ao assistente explicar que a idade 22 está isolada sem casos.
3. **Total municipal:** referência agregada de Mossoró para contextualização de ordem de grandeza.

#### Invariantes do `ClaimsGuard`
1. **Sem isenção para números de 1 ou 2 dígitos:** contagens pequenas (`1`, `2`, `3`...) exigem lastro explícito em uma `ClaimTipada` ou ano de período.
2. **Canonicalização de representações numéricas:** formatos como `2.445` (pt-BR), `2,445` (EN) e `2445` possuem equivalência semântica exata.
3. **Proteção a termos clínicos e epidemiológicos:** tokens compostos como `COVID-19`, `SARS-CoV-2` e `Influenza A/H1N1` são mascarados para evitar falsos positivos na extração numérica.
4. **Veto estrito com fallback determinístico:** se o modelo de linguagem emitir qualquer número ausente no `FactPack.valores_validos`, o `ClaimsGuard` rejeita a resposta (`aprovado=False`) e o sistema emite imediatamente o fallback determinístico gerado a partir das claims.
5. **Rejeição de permutações entidade↔valor e ano↔valor:** o guard valida por oração/cláusula que numerais reais estejam vinculados à entidade e ao ano autorizados, desacoplando tokens de entidade de tokens de período para evitar bypasses em períodos compartilhados.
6. **Ordem de resposta unificada (determinístico-first):** tanto em `/perguntar` quanto em `/perguntar-stream`, a resposta compõe o cartão analítico determinístico com proveniência oficial em primeiro lugar, seguido pela síntese explicativa em linguagem natural validada.
7. **Enriquecimento demográfico vinculado ao escopo temporal:** coortes e vizinhos etários no `FactPack` herdam o mesmo filtro temporal da consulta ativa (`anos_epi` ou `periodo`), impedindo atribuição de totais históricos de 5 anos a consultas de ano único.
8. **Segregação estrita entre continuidade analítica e documental:** continuidade conversacional com conectivos (`E...`) só herda filtros de dados para modificações de coorte ou métrica; perguntas clínicas, profiláticas ou terapêuticas (`E como prevenir?`, `E qual o tratamento?`) têm precedência documental estrita.

---

### 11.2 Arquitetura de Streaming em Duas Fases (Two-Phase Streaming)

O endpoint `/perguntar-stream` (`epidemai.analitico:responder_analitico_stream`) implementa streaming em duas fases via Server-Sent Events (SSE):

```
                     ┌──────────────────────────────────────────────┐
                     │          Pergunta do Usuário                 │
                     └──────────────────────┬───────────────────────┘
                                            │
                                            ▼
                     ┌──────────────────────────────────────────────┐
                     │  Resolução Determinística & Consulta SQLite │
                     │        (executar_consulta_local)            │
                     └──────────────────────┬───────────────────────┘
                                            │
               ┌────────────────────────────┴──────────────────────────┐
               ▼                                                       ▼
  ┌─────────────────────────┐                            ┌─────────────────────────┐
  │  FASE 1: Cartão Oficial │                            │ FASE 2: Síntese Natural │
  │  - TTFT ~10ms           │                            │ - Construção FactPack   │
  │  - Markdown estruturado │                            │ - Síntese LLM / Prompt  │
  │  - Métricas e filtros   │                            │ - Validação ClaimsGuard │
  │  - Emitido de imediato  │                            │ - Fallback se reprovado │
  └────────────┬────────────┘                            └────────────┬────────────┘
               │                                                       │
               │ [SSE: inicio + deltas cartão]                         │ [SSE: deltas síntese + fim]
               └────────────────────────────┬──────────────────────────┘
                                            ▼
                     ┌──────────────────────────────────────────────┐
                     │       Interface do Usuário (Cliente)        │
                     └──────────────────────────────────────────────┘
```

1. **Fase 1 — Cartão Determinístico Imediato (TTFT < 50ms):**
   - Emite imediatamente o evento SSE `inicio` com proveniência e fontes.
   - Emite em deltas (pedaços de 40 caracteres) o cartão analítico estruturado (`formatar_cartao_analitico`), exibindo os filtros aplicados, valor apurado, avisos metodológicos e hash do snapshot.
   - O usuário visualiza o dado exato em milissegundos, eliminando a espera pelo LLM.

2. **Fase 2 — Síntese Explicativa Validada (Claims Guard):**
   - Compila o `FactPack` com enriquecimento de vizinhança.
   - Envia os fatos autorizados para o cliente LLM (ou fallback determinístico caso LLM esteja ausente ou reprovado).
   - O `ClaimsGuard` audita o texto gerado. Se aprovado, emite os deltas da síntese explicativa antecedendo ou complementando o cartão.
   - Emite o evento final SSE `fim` com o selo (`DADO` / `DADO_PARCIAL`) e metadados de telemetria do guard.

---

### 11.3 Continuidade Conversacional e Contextual

Para permitir diálogos fluídos e auditáveis sem manter sessões server-side (stateless replay via `req.historico`), o assistente implementa:

1. **Segmentação de Turnos Mistos:**
   Perguntas compostas no histórico (ex.: *"Qual a letalidade em mulheres na Nova Betânia? E a vacinação?"*) são segmentadas por oração via `dividir_oracoes`. A presença de uma cláusula não suportada (como vacinação) não anula o contexto analítico ativo apurado pela cláusula válida (Nova Betânia + Sexo Feminino).

2. **Herança Seletiva de Escopo em Continuações Analíticas:**
   Quando uma pergunta completa não carrega escopo próprio explícito (bairro, sexo, ano, idade, etiologia) e solicita uma nova métrica ou dimensão (ex.: *"Qual a distribuição por sexo?"* ou *"Qual foi o principal agente etiológico?"*), o assistente detecta continuidade analítica e herda o recorte anterior, limpando apenas o filtro correspondente à nova dimensão solicitada.

3. **Reset por Escopo Explícito:**
   Se a pergunta subsequente fornecer um novo recorte demográfico, territorial ou temporal (ex.: *"Qual a distribuição por sexo em 2023?"*), os filtros anteriores são resetados, impedindo a contaminação acidental de coortes.

4. **Tratamento de Etiologia e Classificação Final:**
   A dimensão `classi_fin` agrega valores nulos como código `4` (`Não Especificada`) via `COALESCE(CLASSI_FIN, 4)`. O assistente rotula formalmente os agentes: `1: Influenza`, `2: Outros Vírus`, `3: Outro Agente`, `4: Não Especificada`, `5: COVID-19`. Perguntas contendo termos como *"principal agente"* configuram `ordenacao=valor desc` e `limite=1`.

5. **Síntese Determinística em Prosa:**
   O fallback de séries e rankings constrói prosa natural (ex.: *"No período de 2021 a 2025, o principal agente etiológico identificado para mulheres na Nova Betânia foi COVID-19, com 34 casos."*), sem despejar listas de enriquecimento com totais municipais.

6. **Segregação de Recusas de Domínio:**
   Perguntas elípticas sobre domínios não cobertos (ex.: *"E a vacinação?"*) após turnos de dados são direcionadas ao motor analítico para resposta com `rota="CLARIFICAR"`, informando os critérios não atendidos sem cair inadvertidamente no corpus documental.

---

## 12. Versionamento e compatibilidade

- `contrato_versao` segue `MAJOR.MINOR.PATCH`.
- Mudança de campo obrigatório, remoção de campo ou mudança de semântica temporal =
  **MAJOR**.
- Novo campo opcional ou nova métrica = **MINOR**.
- Correção de texto/label = **PATCH**.
- O catálogo (`catalogo_versao`) é versionado separadamente; toda resposta registra a
  versão usada.
- `Consulta` com versão incompatível → erro explícito, nunca “melhor esforço”.

---

## 13. Checklist de implementação

- [ ] Migrar `Consulta`/`Filtros` para Pydantic com `extra="forbid"`.
- [ ] Adicionar `escopo` e validar 2A.
- [ ] Adicionar `ano_epi`/`semana_epi` e remover `ano` civil do default.
- [ ] Normalizar bairros/zonas e aplicar `k=5`.
- [ ] Implementar ou remover `sintomas`; remover `municipio`.
- [ ] Validar `ordenacao.direcao` e `campo`.
- [ ] Criar `ResultadoConsulta` estável + avisos + proveniência.
- [ ] Abrir o snapshot em read-only e verificar hash.
- [ ] Testar entradas malformadas, zero denominador, `k=5`, 2026 e injeção.
- [ ] Recalcular as 30 perguntas-ouro na base epidemiológica.
