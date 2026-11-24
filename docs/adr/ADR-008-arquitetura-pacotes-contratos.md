# ADR-008: Reorganização Modular de `src/epidemai/`, Contratos e Interfaces de Sistema

| Campo | Valor |
| --- | --- |
| **Arquivo alvo** | `docs/adr/ADR-008-arquitetura-pacotes-contratos.md` |
| **Status** | Concluído (Fatias 1–5 implementadas e verificadas) |
| **Data** | 2026-11-24 |
| **Baseline analisada** | `2a6036f` (`feat/arquitetura-pacotes`, espelhado de `feat/desacoplamento-servicos`) |
| **Escopo** | System design de `src/epidemai/`, árvore de pacotes, descarte do legado SRAG/SQL, `Protocol`s/DTOs e contratos `.importlinter` + `mypy` |
| **Fora de escopo** | `experiments/dataset_analitico/`, treinamento do NLU v7 (`epidemai/nlu/` preservado estável), runtime DAG analítico, `PET-SAUDE`, exposição pública sem autenticação |

---

## 1. Diagnóstico AST Atual (`src/epidemai/`)

Na baseline `2a6036f`, `src/epidemai/` contém **57 módulos Python** (~`14.483` linhas totais), dos quais **45 ficam planos na raiz** do pacote e **12** compõem `src/epidemai/nlu/`. A inspeção estática do grafo de imports a partir dos pontos de entrada ativos (`api`, `indexar`, `wrapper_litert`, `pipeline`, `nlu.*`) separa o repositório em dois conjuntos disjuntos:

### 1.1. Conjunto ativo + utilitários mantidos (**36 módulos**)

* **HTTP / Serving (`2`):** `api.py` (689 L — mistura rotas HTTP/SSE, `lifespan`, singletons globais `_consultas_servico`, decisão de roteamento consultas vs RAG e lógica de stream), `wrapper_litert.py` (733 L — processo separado em `:8081`).
* **Configuração e telemetria (`2`):** `config.py` (326 L — mistura settings HTTP, RAG, DeepSearch, LiteRT e timeouts numa classe única `Settings`), `telemetria.py` (161 L — hash anônimo + OTel spans).
* **Consultas externas (`2`):** `consultas_externas.py` (305 L — esquema fechado `Catalogo`/`Operacao`/`Planejamento` e executor HTTP), `orquestracao_externa.py` (198 L — tokens HMAC, TTL e `ServicoConsultas`).
* **RAG — indexação, recuperação, geração e websearch (`18`):**
  * Indexação (`4`): `index_contract.py` (158 L), `indexar.py` (513 L), `paginas.py` (214 L), `hierarquia.py` (174 L).
  * Recuperação & reranking (`7`): `retrieval.py` (882 L), `lexical.py` (219 L), `hippo.py` (155 L), `reranker.py` (40 L), `compat.py` (147 L), `openvino_reranker.py` (146 L), `openvino_export.py` (215 L, CLI acionado por `Makefile` via `tools/openvino-export`).
  * Contexto, geração & guard (`4`): `context.py` (284 L), `llm_client.py` (479 L), `guard.py` (94 L), `recusa.py` (50 L).
  * Fachadas de alto nível (`2`): `pipeline.py` (453 L — singleton global `_pipeline` + `RagPipeline`), `deepsearch.py` (840 L — acopla diretamente SearXNG fetch, reranker privado `_Reranker` e `llm_client`).
  * Raiz (`1`): `__init__.py` (69 L — lazy exports via `_EXPORTS`).
* **NLU (`12` em `src/epidemai/nlu/`):** `__init__.py`, `contrato_nlu_unificado.py`, `grafos_nlu.py`, `pedidos_mistos.py`, `canon_trecho_nlu.py`, `tokens_nlu.py`, `modelo_nlu.py`, `decodificacao_nlu.py`, `inferencia_nlu.py`, `servico.py`, `fabrica.py`, `resolucao_mista.py` (usado por testes ativos e `experiments/dataset_analitico/avaliacao_nlu_unificado.py`). Único acoplamento externo em produção: `nlu/fabrica.py` → `epidemai.config`.

### 1.2. Legado analítico SRAG/SQL desconectado (**21 módulos, `6.942` linhas**)

Nenhum dos 21 módulos abaixo é alcançável por `api`, `pipeline`, `indexar`, `wrapper_litert` ou `nlu`:

* `analitico.py` (509 L), `analise_request.py` (38 L), `campos_ativos.py` (97 L), `cartao.py` (306 L), `claims_guard.py` (817 L), `compilador_generico.py` (554 L), `composicao_nlu.py` (152 L), `db_utils.py` (126 L), `estado_conversacional.py` (795 L), `executor_generico.py` (609 L), `extrasor_slots.py` (171 L), `intencao.py` (258 L), `padroes_consulta.py` (222 L), `parametrizacao.py` (359 L), `query_spec.py` (301 L), `registro_campos.py` (398 L), `resolvedor.py` (178 L), `roteador.py` (334 L), `sintetizador.py` (261 L), `sql_fragmentos.py` (58 L), `vocabulario.py` (399 L).

### 1.3. Acoplamentos e dívidas estruturais identificadas

1. **Orquestração e estado global dentro da camada HTTP (`api.py`):** `exige_indice` em `api.py` decide roteamento (`consultas_externas` vs `pipeline`), chama `obter_servico_consultas()` com singleton global `_consultas_servico` e passa estado via `request.state.resposta_consulta`.
2. **Ausência de fronteiras verificáveis por domínio:** o `.importlinter` atual verifica apenas `acyclic_siblings` na raiz e 3 regras pontuais em módulos legados/indexação (`roteador -> pipeline`, `estado_conversacional -> roteador`, `index_contract -> indexar`), sem impor arquitetura em camadas.
3. **`api.py` e `pipeline.py` acoplados a classes concretas:** `RagPipeline` instancia diretamente `LlmClient` e `Retriever` em `__init__` (impedindo injeção por contrato `Protocol` sem monkeypatch), e `api.py` depende de funções globais (`pipeline()`, `deepsearch()`, `obter_servico_consultas()`).
4. **Gate de suíte (`tests/test_integridade_suite.py`) e referência em `experiments/`:** `experiments/dataset_analitico/semantica_legada.py` importa `DimensaoID, MetricaID` de `epidemai.vocabulario`, e `test_integridade_suite.py` bloqueia remoção de `def test_`/`assert` salvo se coberta por manifesto válido contra `main`.

---

## 2. Política de Descarte do Legado (Autorizada pelo Usuário)

Em ambiente dev/pré-produção, os **21 módulos legados (`6.942` linhas)** listados na Seção 1.2 serão **removidos** na **Fatia 1**, em vez de encapsulados como subpacote legado.

### 2.1. Inventário de testes exclusivos e mistos afetados

* **22 suítes exclusivamente legadas (remoção integral na Fatia 1):**
  `test_agregacao_selos_analiticos.py`, `test_cache_conversacional_concorrencia.py`, `test_caracterizacao_funcoes_puras.py`, `test_cartao.py`, `test_db_utils.py`, `test_estado_conversacional.py`, `test_extrasor_slots.py`, `test_fallback_analitico.py`, `test_intencao.py`, `test_padroes_consulta.py`, `test_parametrizacao_nlu.py`, `test_parser_parametrizacao.py`, `test_query_spec_contrato.py`, `test_registro_campos.py`, `test_resolvedor.py`, `test_roteador.py`, `test_semantica.py`, `test_sintetizador.py`, `test_sql_fragmentos.py`, `test_stream_analitico_fases.py`, `test_suite_linguistica.py`, `test_vocabulario.py`.
* **7 suítes caracterizando apenas engine SQL/ClaimsGuard/Reuso (remoção integral na Fatia 1, onde `config` entra só como fixture):**
  `test_caracterizacao_funcoes_io.py`, `test_claims_guard.py`, `test_compilador_generico.py`, `test_consulta_dados.py`, `test_executor_generico.py`, `test_queryspec_p0_regressoes.py`, `test_reuso_analise_request.py`.
* **4 suítes mistas com cobertura ativa a preservar na Fatia 1 (refatoradas para zero imports legados):**
  * `tests/test_api_consultas_externas.py`: remover o sentinela em `epidemai.analitico` (mantendo o bloqueio em `api.pipeline` e todos os testes HTTP de `/perguntar`, `/perguntar-stream` e tokens assinados).
  * `tests/test_api_analitico.py`: manter/renomear apenas os testes HTTP ativos (`/health`, `/status`, `/perguntar`, `/perguntar-stream`, `/buscar`, validação de payload/áudio) e descartar os testes de `resolver_consulta_analitica` / `_executar_spec`.
  * `tests/test_integracao_nlu.py`: manter `test_health_sem_modelo_e_falha_tecnica_503` e testes de `AnotacaoNLU`; remover `compor_plano` (`composicao_nlu`) e o import de `analitico`.
  * `tests/test_nlu_k5_runtime.py`: manter a verificação de isolamento de imports de `epidemai.nlu` (preservando a lista textual em `sys.modules`, que não importa os módulos removidos).

### 2.2. Tratamento de referências externas e configs na Fatia 1

1. **`experiments/dataset_analitico/semantica_legada.py`:** internalizar os enums `DimensaoID` e `MetricaID` dentro do próprio módulo experimental (comparação histórica BI-Encoder) para eliminar qualquer dependência de `experiments/` sobre `epidemai.vocabulario`.
2. **`tests/test_integridade_suite.py`:** atualizar `tests/test_integridade_suite.py` e o manifesto de migração explicitamente dentro do commit da Fatia 1 (autorizado para descarte do legado), mantendo a proteção integral contra enfraquecimento nas suítes ativas restantes (`test_api*`, `test_rag*`, `test_nlu*`, etc.).
3. **`pyproject.toml` e `Makefile`:** remover do override `[tool.mypy.overrides]` e do target `type-check` os 6 módulos removidos (`db_utils`, `registro_campos`, `campos_ativos`, `query_spec`, `padroes_consulta`; ajustando os restantes conforme moverem nas fatias seguintes).

---

## 3. Árvore Alvo de Pacotes sob `src/epidemai/`

```text
src/epidemai/
├── __init__.py                  # __version__ e __getattr__ preguiçoso (compat pública explícita)
├── core/
│   ├── __init__.py
│   ├── config.py                # Settings + variáveis EPIDEMAI_* (zero dependências de app/ML)
│   ├── telemetria.py            # registro JSONL sem payload + OTEL spans
│   └── contratos.py             # DTOs base comuns (Selos, FonteCitada, VereditoGuard, Erros de domínio)
├── nlu/                         # Estável para NLU v7 (depende só de epidemai.core)
│   ├── __init__.py
│   ├── contratos.py             # Protocolo AnalisadorNLU (sobre AnotacaoNLU / ResultadoNLU)
│   ├── contrato_nlu_unificado.py
│   ├── grafos_nlu.py
│   ├── pedidos_mistos.py
│   ├── canon_trecho_nlu.py
│   ├── tokens_nlu.py
│   ├── modelo_nlu.py
│   ├── decodificacao_nlu.py
│   ├── inferencia_nlu.py
│   ├── servico.py
│   ├── fabrica.py
│   └── resolucao_mista.py
├── rag/
│   ├── __init__.py
│   ├── contratos.py             # RecuperadorDocumental, RerankerProtocol, ClienteLLMProtocol,
│   │                            # VerificadorFidelidade, PipelineDocumental, PesquisadorWeb
│   ├── contrato_indice.py       # ex index_contract.py + montar_contexto; contrato compartilhado indexacao <-> recuperacao
│   ├── indexacao/
│   │   ├── __init__.py
│   │   ├── indexar.py           # CLI + pipeline atômico Docling -> SQLite
│   │   ├── paginas.py
│   │   └── hierarquia.py
│   ├── recuperacao/
│   │   ├── __init__.py
│   │   ├── retriever.py         # ex retrieval.py
│   │   ├── lexical.py
│   │   ├── hippo.py
│   │   ├── reranker.py
│   │   ├── compat.py
│   │   ├── openvino_reranker.py
│   │   └── openvino_export.py   # CLI acionado pelo Makefile (`tools/openvino-export`)
│   ├── geracao/
│   │   ├── __init__.py
│   │   ├── contexto.py          # ex context.py
│   │   ├── llm_client.py
│   │   ├── guard.py
│   │   └── recusa.py
│   ├── pipeline.py              # RagPipeline (implementa PipelineDocumental via DI explícita)
│   └── deepsearch.py            # DeepsearchService (implementa PesquisadorWeb via DI explícita)
├── consultas/
│   ├── __init__.py
│   ├── contratos.py             # OrquestradorConsultas, PlanejadorConsultas, PropostaConsulta, DTOs
│   ├── catalogo.py              # ex consultas_externas.py (Fechado, Catalogo, Operacao, planejar, executar)
│   └── orquestrador.py          # ex orquestracao_externa.py (ServicoConsultas + tokens HMAC)
├── aplicacao/
│   ├── __init__.py
│   ├── contratos.py             # DecisorRota (ponto futuro para NLU v7) & OrquestradorChat
│   ├── container.py             # ContainerApp construído no lifespan HTTP (sem singletons opacos)
│   └── orquestrador_chat.py     # Coordena consultas externas -> RAG documental + eventos stream
└── http/
    ├── __init__.py
    ├── api.py                   # FastAPI fino (validação Pydantic HTTP, SSE, Depends(container))
    └── wrapper_litert.py        # Servidor LiteRT-LM standalone (:8081)
```

---

## 4. Contratos e Interfaces (`typing.Protocol` + DTOs Python 3.12)

Os contratos utilizam `typing.Protocol` (`runtime_checkable` apenas quando houver checagem estrutural em fábrica/testes) e `@dataclass(frozen=True)` ou modelos Pydantic fechados, eliminando acoplamento de construção entre pacotes:

### 4.1. Núcleo (`epidemai/core/contratos.py`)

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, TypedDict

SeloEpistemico = Literal["DOCUMENTAL", "DADO_PARCIAL", "WEB", "SEM_RESPOSTA"]

class FonteDict(TypedDict):
    n: int
    citacao: str
    pagina: int | None
    trecho: str

class GuardDict(TypedDict):
    aprovado: bool
    numeros_sem_lastro: list[str]
    aviso: str

@dataclass(frozen=True, slots=True)
class MensagemChat:
    role: Literal["user", "assistant"]
    content: str
```

*(As exceções de domínio de LLM/Busca/Índice permanecem tipadas nas fronteiras que as levantam — ex. `LlmIndisponivel`, `BuscaIndisponivel`, `IndexIncompativel`, `ConsultaExternaIndisponivel` — para tradução uniforme na camada `http/api.py`.)*

### 4.2. Subsistema RAG (`epidemai/rag/contratos.py`)

Preserva estritamente as formas de retorno já consumidas por `SRAGFront`/`SRAGBack`:

```python
from __future__ import annotations
from collections.abc import Iterator
from typing import Any, Protocol
from epidemai.core.contratos import GuardDict

class RerankerProtocol(Protocol):
    def rerank(self, pergunta: str, candidatos: list[int], k: int) -> list[int]: ...
    def status(self) -> dict[str, object]: ...

class RecuperadorDocumental(Protocol):
    def buscar(
        self,
        pergunta: str,
        top_k: int | None = None,
        topico: str | None = None,
        trace: Any = None,
    ) -> list[Any]: ...
    def reranker_status(self) -> dict[str, object]: ...
    def warmup_reranker(self) -> dict[str, object]: ...
    def fechar(self) -> None: ...

class VerificadorFidelidade(Protocol):
    def verificar(self, resposta: str) -> Any: ...
    def verificar_parcial(self, parcial: str) -> Any: ...

class ClienteLLMProtocol(Protocol):
    def disponivel(self, timeout: float = 5.0) -> bool: ...
    def chat(self, mensagens: list[dict], max_tokens: int = ..., *, deadline: float | None = None) -> str: ...
    def chat_stream(
        self, mensagens: list[dict], max_tokens: int = ..., *, deadline: float | None = None,
    ) -> Iterator[str]: ...

class PipelineDocumental(Protocol):
    indice_ok: bool
    erro_indice: str | None
    def status(self) -> dict[str, Any]: ...
    def warmup(self) -> dict[str, Any]: ...
    def buscar(self, pergunta: str, historico: list[dict] | None = None) -> dict[str, Any]: ...
    def responder(self, pergunta: str, historico: list[dict] | None = None, midia: dict | None = None) -> dict[str, Any]: ...
    def responder_stream(self, pergunta: str, historico: list[dict] | None = None, midia: dict | None = None) -> Iterator[dict[str, Any]]: ...

class PesquisadorWeb(Protocol):
    def disponivel(self, timeout: float = 2.0) -> tuple[bool, str]: ...
    def pesquisar(self, pergunta: str, instructions: str = ..., *, deadline: float | None = None) -> dict[str, Any]: ...
    def pesquisar_stream(self, pergunta: str, instructions: str = ..., *, deadline: float | None = None) -> Iterator[dict[str, Any]]: ...
```

### 4.3. Consultas Externas (`epidemai/consultas/contratos.py`)

```python
from __future__ import annotations
from typing import Any, Protocol

class OrquestradorConsultas(Protocol):
    def responder(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
        confirmacao: str | None = None,
    ) -> dict[str, Any] | None: ...
```

### 4.4. NLU e Aplicação (`epidemai/nlu/contratos.py` e `epidemai/aplicacao/contratos.py`)

* **`epidemai/nlu/contratos.py`:** `AnalisadorNLU` define `def predizer(self, pergunta: str, historico: list[str]) -> ResultadoNLU: ...` compatível estruturalmente com `ServicoNLU` (contrato `AnotacaoNLU 2.0.0` K5 e versão anterior).
* **`epidemai/aplicacao/contratos.py`:**
  * `DecisorRota` (gancho futuro para conectar o `AnalisadorNLU` v7 após treinamento, sem implementar DAG runtime agora).
  * `OrquestradorChat` (extraído da lógica hoje em `api.py:exige_indice` / `perguntar` / `perguntar_stream`):

```python
from __future__ import annotations
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from epidemai.core.contratos import GuardDict

class ProvedorConsultas(Protocol):
    """Permite recarga reativa caso settings.capacidades_path mude em runtime/testes."""
    def obter(self) -> Any | None: ...

@dataclass(frozen=True, slots=True)
class PreparoAtendimento:
    modo: Literal["consulta", "rag"]
    resposta_consulta: dict[str, Any] | None = None

class OrquestradorChatProtocol(Protocol):
    def preparar(
        self,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        tem_imagem: bool,
        confirmacao_consulta: str | None = None,
    ) -> PreparoAtendimento: ...
    def responder(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    def responder_stream(
        self,
        preparo: PreparoAtendimento,
        pergunta: str,
        historico: list[dict[str, Any]],
        *,
        midia: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]: ...
```

### 4.5. Composição via Container de Aplicação (`epidemai/aplicacao/container.py`)

No `lifespan` de `epidemai/http/api.py`, cria-se `ContainerApp` guardado em `app.state.container`, injetado via `Depends(...)`:
* `RagPipeline` passa a receber `(cfg, *, llm: ClienteLLMProtocol | None = None, retriever: RecuperadorDocumental | None = None, ...)` por injeção de dependência (mantendo defaults concretos opcionais para retrocompatibilidade direta com `RagPipeline()` e testes sem infra).
* `ServicoConsultas` é construído via `ProvedorConsultas` (validando o hash de `settings.capacidades_path` sem acoplar a regra HMAC nem exceções `HTTPException` — erros de domínio de catálogo viram 503 apenas no adaptador HTTP).
* Enquanto durar a transição de testes legados, `api.pipeline`, `api.obter_servico_consultas` e `epidemai.api:app` permanecem como shims compatíveis apontando para o mesmo container/adapter.

---

## 5. Contratos Arquiteturais Verificáveis em CI (`.importlinter` + `mypy` + `pyproject.toml`)

O arquivo `.importlinter` será fortalecido nas Fatias 2–5 para validar regras de arquitetura em camadas e independência real no CI (`make arquitetura`):

```ini
[importlinter]
root_package = epidemai

[importlinter:contract:1]
name = Arquitetura em camadas de aplicacao
type = layers
layers =
    epidemai.http
    epidemai.aplicacao
    epidemai.rag | epidemai.consultas | epidemai.nlu
    epidemai.core

[importlinter:contract:2]
name = Independencia entre dominios centrais
type = independence
modules =
    epidemai.rag
    epidemai.consultas
    epidemai.nlu

[importlinter:contract:3]
name = Subpacotes do RAG sem ciclo e sem acoplamento de indexacao na geracao
type = forbidden
source_modules =
    epidemai.rag.indexacao
forbidden_modules =
    epidemai.rag.geracao
    epidemai.rag.pipeline

[importlinter:contract:4]
name = Nucleo puro livre de web e frameworks ML pesados
type = forbidden
source_modules =
    epidemai.core
forbidden_modules =
    fastapi
    starlette
    torch
    transformers
    sentence_transformers
    litert_lm

[importlinter:contract:5]
name = Dependencias internas aciclicas no NLU
type = acyclic_siblings
ancestors =
    epidemai.nlu
```

Além do `.importlinter`:
* **`pyproject.toml` (`[tool.mypy.overrides]`) + `Makefile` (`type-check`):** exigir `disallow_untyped_defs = true` em todos os arquivos `epidemai.core.*`, `epidemai.*.contratos`, `epidemai.aplicacao.*` e `epidemai.consultas.*`.
* **`tests/test_imports_publicos.py`:** garantir que `import epidemai` e `import epidemai.nlu` sigam 100% livres de rede, torch, transformers e carregamento precoce do RAG após a reorganização em subpacotes, mantendo `pip-audit`, `xenon` (`make complexidade`) e `uv build` verdes.

---

## 6. Roadmap de Migração em 5 Fatias Atômicas

Cada fatia gera **1 commit verificado separadamente** com toda a suíte verde (`make lint`, `make arquitetura`, `make format-check`, `make type-check`, `make test-fast`, `make audit`, `make verificar-testes`, `make complexidade`, `uv build`):

1. **Fatia 1 — Descarte do legado SRAG/SQL (`-6.942` L em `src/epidemai/`):**
   * Remover os 21 módulos listados na Seção 1.2 e as 29 suítes exclusivas/SQL.
   * Refatorar as 4 suítes mistas mantendo toda cobertura ativa (`api`, `consultas_externas`, `nlu`).
   * Internalizar `DimensaoID`/`MetricaID` em `experiments/dataset_analitico/semantica_legada.py`.
   * Limpar `.importlinter`, `pyproject.toml`, `Makefile` (`type-check`) e atualizar `tests/test_integridade_suite.py` / manifesto para o novo baseline.
   * *Aceite:* CI completo verde + `uv build` menor e sem módulos mortos.
2. **Fatia 2 — `epidemai/core/` + todos os `contratos.py` + `.importlinter` inicial:**
   * Criar `epidemai/core/{config,telemetria,contratos}.py` (com shims temporários em `epidemai/config.py` e `epidemai/telemetria.py`).
   * Criar `epidemai/{nlu,rag,consultas,aplicacao}/contratos.py` e expandir `mypy` estrito.
   * *Aceite:* `mypy --strict`/overrides passa em 100% dos contratos + `lint-imports` verde + testes existentes passando.
3. **Fatia 3 — Subpacotes de `epidemai/rag/` (`indexacao/`, `recuperacao/`, `geracao/`):**
   * Mover os 18 módulos de RAG, indexação, recuperação, geração e deepsearch para os subpacotes da Seção 3, injetando `ClienteLLMProtocol` / `RecuperadorDocumental` em `RagPipeline` e atualizando `epidemai/rag/recuperacao/openvino_export.py` no `Makefile`.
   * Manter shims de reexport apenas para `__init__.py` e módulos públicos documentados se necessário na transição.
   * *Aceite:* CI completo + `make complexidade` + `test_imports_publicos.py` verdes.
4. **Fatia 4 — `epidemai/consultas/` + `epidemai/aplicacao/` (desinchar `api.py`):**
   * Mover `consultas_externas` → `consultas/catalogo.py` e `orquestracao_externa` → `consultas/orquestrador.py`.
   * Extrair `OrquestradorChat`, `ProvedorConsultas` e `ContainerApp` para `epidemai/aplicacao/`, tirando lógica de negócio, roteamento e cache de serviço de dentro de `api.py`.
   * *Aceite:* todos os testes HTTP (`/perguntar`, `/perguntar-stream`, `/buscar`, `/status`, `/health`, `/deepsearch*`) verdes via DI real + shims preservando monkeypatches legados de teste até a Fatia 5.
5. **Fatia 5 — `epidemai/http/`, saneamento final e remoção de shims transitórios:**
   * Mover `api.py` e `wrapper_litert.py` para `epidemai/http/` (expondo entrypoint `epidemai.http.api:servir` em `pyproject.toml`, `Dockerfile`/`compose` e `Makefile`, com alias fino `epidemai.api` se desejado pela CLI de compatibilidade).
   * Remover shims internos obsoletos, ativar todos os 5 contratos no `.importlinter`, atualizar documentação (`docs/README.md`, `AGENTS.md`, `Makefile`) e inspecionar o conteúdo do wheel gerado por `uv build`.
   * *Aceite:* CI completo + `test-fast` + `make complexidade` + `uv build` limpo em subpacotes.

---

## 7. Fechamento da Fatia 5 (Estado Final dos Shims de Raiz)

* **11 módulos internos removidos da raiz:** `hierarquia.py`, `lexical.py`, `paginas.py`, `wrapper_litert.py`, `compat.py`, `reranker.py`, `hippo.py`, `recusa.py`, `openvino_reranker.py`, `deepsearch.py`, `index_contract.py` (imports de testes e experimentos migrados para os subpacotes canônicos).
* **12 aliases/shims preservados na raiz por contrato público, CLI ou gate `tests/test_integridade_suite.py`:**
  * Contratos públicos (`tests/test_imports_publicos.py` e `tests/test_config.py`): `config.py`, `context.py`, `guard.py`, `llm_client.py`, `pipeline.py`, `retrieval.py`, `telemetria.py`.
  * Entrypoints compatíveis HTTP/CLI: `api.py` (alias de `epidemai.http.api`), `indexar.py` (`epidemai.rag.indexacao.indexar`).
  * Preservados pelo gate SHA-256/`assert` de testes existentes (`test_api_analitico.py` e `test_pendencias_revisao.py`): `consultas_externas.py`, `orquestracao_externa.py`, `openvino_export.py`.
