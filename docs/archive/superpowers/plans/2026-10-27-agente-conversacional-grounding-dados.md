# Agente Conversacional com Grounding de Dados e Memória de Filtros — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar continuidade conversacional (memória de filtros entre turnos), desativação de supressão $k < 5$ no chat com distinção segura de contagens zero, claims tipadas validadas por guard analítico e síntese fundamentada com streaming em duas fases.

**Architecture:** Módulo de estado conversacional com replay determinístico de filtros a partir de `req.historico`; enriquecimento de consulta local com opção de desativação de supressão no chat; compilador de Fact Pack com claims tipadas e vizinhança demográfica; validador `ClaimsGuard` com canonicalização numérica; orquestração em duas fases na API (cartão determinístico imediato no stream, seguido de síntese factual validada por guard com fallback determinístico).

**Tech Stack:** Python 3.10+, FastAPI, SQLite 3, Pydantic v2, LiteRT-LM (Gemma-4 E2B), Pytest.

**Spec:** `docs/superpowers/specs/2026-10-27-agente-conversacional-grounding-dados-design.md`

## Global Constraints

- O cálculo analítico é 100% determinístico em SQLite; o LLM atua exclusivamente na redação conversacional.
- Paridade com o painel: `suprimir_territorial=True` permanece padrão na engine de consulta; o chat passa explicitamente `suprimir_territorial=False`.
- Todas as rotas de API continuam estritamente stateless (sem sessão em memória/banco); a herança advém exclusivamente do array `req.historico`.
- Auditabilidade preservada: o cartão analítico determinístico e a proveniência criptográfica (SHA-256 do snapshot) acompanham toda resposta de dados.
- Não introduzir dependências externas adicionais além das já presentes no projeto.

## Review Focus

1. **Perguntas elípticas de continuidade:** `"Em todos os anos não há nenhum caso??"` deve preservar bairro, sexo e idade do turno anterior, limpando apenas o filtro de ano.
2. **Substituição de atributos conflitantes:** `"E mulheres?"` deve substituir o sexo de `M` para `F`, preservando bairro e idade.
3. **Detecção precisa de contagem zero vs supressão:** contagem 0 retorna `valor: 0` e `motivo: "zero_casos"`; contagem entre 1 e 4 retorna o valor real com aviso `celula_pequena`.
4. **Resistência do Guard contra permutação e separadores:** `ClaimsGuard` deve rejeitar permutações indevidas de contagens e aprovar equivalências numéricas de formato (`2.445` == `2445`).
5. **Fallback resiliente de síntese:** Se o LLM local estiver indisponível ou for reprovado pelo guard, o sistema emite texto explicativo determinístico sem quebrar a rota nem travar o cliente.

---

### Task 1: Desativação de Supressão no Chat e Distinção de Contagem Zero em `consulta.py`

**Files:**
- Modify: `src/epidemai/consulta.py:930-1065`
- Test: `tests/test_consulta_dados.py`

**Interfaces:**
- Consumes: `Consulta`, `CATALOGO_METRICAS`, `compilar_consulta_sql`, `_conectar_readonly`
- Produces: `executar_consulta_local(consulta: Consulta, db_path: str | Path, *, suprimir_territorial: bool = True, ...) -> dict[str, Any]`

- [ ] **Step 1: Write the failing test**

```python
# Em tests/test_consulta_dados.py
def test_consulta_sem_supressao_chat_e_distincao_zero():
    # 1. Homem 22 anos Alto do Sumaré deve retornar valor=0 e motivo="zero_casos"
    c_zero = Consulta(
        metrica=MetricaID.CASOS_NOTIFICADOS,
        filtros=Filtros(bairros=["ALTO DO SUMARE"], sexo="M", idade_anos=22),
    )
    res_zero = executar_consulta_local(c_zero, DB_PATH, suprimir_territorial=False)
    assert res_zero["valor"] == 0
    assert res_zero.get("motivo") == "zero_casos"

    # 2. Homem 18 anos Alto do Sumaré (n=1) com suprimir_territorial=False deve retornar valor=1 com aviso celula_pequena
    c_pequeno = Consulta(
        metrica=MetricaID.CASOS_NOTIFICADOS,
        filtros=Filtros(bairros=["ALTO DO SUMARE"], sexo="M", idade_anos=18),
    )
    res_peq = executar_consulta_local(c_pequeno, DB_PATH, suprimir_territorial=False)
    assert res_peq["valor"] == 1
    assert any(a["codigo"] == "celula_pequena" for a in res_peq["avisos"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_consulta_dados.py::test_consulta_sem_supressao_chat_e_distincao_zero -v`
Expected: FAIL

- [ ] **Step 3: Implement parameter and zero/small cell logic in `src/epidemai/consulta.py`**

Adicionar `suprimir_territorial: bool = True` na assinatura de `executar_consulta_local`.
Nas agregações escalares e de série:
- Se `n_registros == 0`: definir `resultado["valor"] = 0 if metrica.tipo == "contagem" else None`, `resultado["motivo"] = "zero_casos"` e não disparar supressão.
- Se `n_registros < LIMIAR_K_ANONIMATO` e `not suprimir_territorial`: não chamar `_sem_resposta(..., "supressao_territorial")`; calcular o valor normalmente e anexar aviso `_aviso("celula_pequena", f"célula com {n_registros} registro(s) < k=5")`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_consulta_dados.py::test_consulta_sem_supressao_chat_e_distincao_zero -v`
Expected: PASS

- [ ] **Step 5: Verify existing tests in `test_consulta_dados.py` pass without regression**

Run: `pytest tests/test_consulta_dados.py -v`
Expected: ALL PASS

- [ ] **Step 6: Commit**

```bash
git add src/epidemai/consulta.py tests/test_consulta_dados.py
git commit -m "feat: suporte a chat sem supressao territorial e distincao de contagem zero"
```

---

### Task 2: Rastreador de Estado Conversacional e Herança de Filtros (`epidemai.estado_conversacional`)

**Files:**
- Create: `src/epidemai/estado_conversacional.py`
- Test: `tests/test_estado_conversacional.py`

**Interfaces:**
- Consumes: `Filtros`, `Consulta`, `resolver_consulta_analitica`
- Produces: `ContextoAtivo`, `extrair_contexto_ativo(historico: list[dict[str, str]]) -> ContextoAtivo | None`, `mesclar_filtros_com_historico(pergunta_atual: str, historico: list[dict[str, str]] | None) -> tuple[Consulta | None, list[str], bool]`

- [ ] **Step 1: Write the failing test**

```python
# Em tests/test_estado_conversacional.py
import pytest
from epidemai.estado_conversacional import mesclar_filtros_com_historico

def test_heranca_elipse_em_todos_os_anos():
    historico = [
        {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
        {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE · Sexo: Masculino · Idade: 22 anos*..."},
    ]
    pergunta_atual = "Em todos os anos não há nenhum caso??"
    consulta, sobras, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)
    
    assert eh_elipse is True
    assert consulta is not None
    assert consulta.filtros.bairros == ["ALTO DO SUMARE"]
    assert consulta.filtros.sexo == "M"
    assert consulta.filtros.idade_anos == 22
    assert consulta.filtros.anos_epi == []

def test_substituicao_atributo_e_mulheres():
    historico = [
        {"role": "user", "content": "Quantos casos de homens de 22 anos no Alto do Sumaré?"},
        {"role": "assistant", "content": "..."},
    ]
    pergunta_atual = "E mulheres?"
    consulta, sobras, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)
    
    assert eh_elipse is True
    assert consulta is not None
    assert consulta.filtros.bairros == ["ALTO DO SUMARE"]
    assert consulta.filtros.sexo == "F"
    assert consulta.filtros.idade_anos == 22

def test_pergunta_completa_substitui_contexto():
    historico = [
        {"role": "user", "content": "Quantos casos de homens de 22 anos no Alto do Sumaré?"},
        {"role": "assistant", "content": "..."},
    ]
    pergunta_atual = "Quantos casos no Centro em 2024?"
    consulta, sobras, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)
    
    assert eh_elipse is False
    assert consulta is not None
    assert consulta.filtros.bairros == ["CENTRO"]
    assert consulta.filtros.anos_epi == [2024]
    assert consulta.filtros.sexo is None
    assert consulta.filtros.idade_anos is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_estado_conversacional.py -v`
Expected: FAIL (módulo inexistente)

- [ ] **Step 3: Implement `src/epidemai/estado_conversacional.py`**

Implementar dataclass `ContextoAtivo`, função `detectar_elipse(texto: str) -> bool`, função de replay sobre as mensagens anteriores do usuário e função `mesclar_filtros_com_historico`. Aplicar a tabela de merge definida na seção 4.1 da especificação.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_estado_conversacional.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/estado_conversacional.py tests/test_estado_conversacional.py
git commit -m "feat: modulo de estado conversacional e heranca de filtros elipticos"
```

---

### Task 3: Fact Pack com Claims Tipadas e `ClaimsGuard`

**Files:**
- Create: `src/epidemai/claims_guard.py`
- Modify: `src/epidemai/analitico.py`
- Test: `tests/test_claims_guard.py`

**Interfaces:**
- Consumes: `ResultadoConsulta`, `Consulta`
- Produces: `ClaimTipada`, `FactPack`, `construir_fact_pack(resultado: dict[str, Any], db_path: Path | str) -> FactPack`, `ClaimsGuard(fact_pack: FactPack).verificar(texto: str) -> GuardVerdict`

- [ ] **Step 1: Write the failing test**

```python
# Em tests/test_claims_guard.py
from epidemai.claims_guard import ClaimTipada, FactPack, ClaimsGuard

def test_claims_guard_aprovacao_e_canonicalizacao():
    pack = FactPack(
        claims=[
            ClaimTipada(entidade="homens de 22 anos no Alto do Sumaré", metrica="casos_notificados", valor=0, periodo="2021 a 2025"),
            ClaimTipada(entidade="homens de 18 anos no Alto do Sumaré", metrica="casos_notificados", valor=1, periodo="2021 a 2025"),
            ClaimTipada(entidade="homens no Alto do Sumaré", metrica="total_casos", valor=75, periodo="2021 a 2025"),
            ClaimTipada(entidade="total de Mossoró", metrica="casos_notificados", valor=2445, periodo="2021 a 2025"),
        ],
        periodo_extenso="2021 a 2025",
    )
    guard = ClaimsGuard(pack)

    # 1. Prosa correta com números formatados em pt-BR (2.445 e 75) deve passar
    texto_bom = "No Alto do Sumaré não há registros para homens de 22 anos. Foram 75 homens no bairro e 2.445 em Mossoró."
    assert guard.verificar(texto_bom).aprovado is True

    # 2. Número inventado (ex.: 12 casos ou 99 mortes) deve reprovar imediatamente
    texto_inventado = "Houve 12 casos registrados nessa faixa no bairro."
    v_inv = guard.verificar(texto_inventado)
    assert v_inv.aprovado is False
    assert "12" in v_inv.numeros_sem_lastro

    # 3. Pequena contagem fabricada sem lastro (ex: 3 casos) deve reprovar (sem isenção de 1-2 dígitos)
    texto_peq_inventado = "Foram registrados 3 casos."
    v_peq = guard.verificar(texto_peq_inventado)
    assert v_peq.aprovado is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_claims_guard.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `src/epidemai/claims_guard.py` e gerador de Fact Pack**

Implementar:
1. `ClaimTipada` (dataclass com `entidade: str`, `metrica: str`, `valor: int | float`, `periodo: str`).
2. `FactPack` (dataclass com lista de `claims`, `periodo_extenso`, e dicionário de valores válidos canonicalizados).
3. `construir_fact_pack`: extrai as métricas da query principal e, em caso de resultado escalar com bairro/sexo, consulta vizinhos adjacentes na mesma coorte (`idade_anos` mais próximos com contagem no bairro) e total demográfico no bairro.
4. `ClaimsGuard`: varre o texto, canonicaliza números, confere que cada numeral presente na resposta é membro do conjunto de valores numéricos autorizados nas claims ou anos do período.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_claims_guard.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/epidemai/claims_guard.py tests/test_claims_guard.py
git commit -m "feat: fact pack com claims tipadas e claims guard com canonicalizacao numerica"
```

---

### Task 4: Integração da Síntese Factual, Fallback Determinístico e Conexão no Roteador

**Files:**
- Modify: `src/epidemai/roteador.py:260-350`
- Modify: `src/epidemai/analitico.py:360-507`
- Test: `tests/test_api_analitico.py`

**Interfaces:**
- Consumes: `mesclar_filtros_com_historico`, `construir_fact_pack`, `ClaimsGuard`, `LlmClient`
- Produces: `avaliar_requisicao(pergunta: str, historico: list[dict[str, str]] | None = None) -> DecisaoRoteador`, `processar_requisicao_analitica(pergunta: str, db_path: Path | str | None = None, historico: list[dict[str, str]] | None = None, cliente_llm: LlmClient | None = None) -> dict[str, Any]`

- [ ] **Step 1: Write the failing test**

```python
# Em tests/test_api_analitico.py
def test_continuidade_com_historico_e_sintese():
    historico = [
        {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
        {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE · Sexo: Masculino · Idade: 22 anos*..."},
    ]
    pergunta = "Em todos os anos não há nenhum caso??"
    
    # Processar requisição analítica com histórico
    res = processar_requisicao_analitica(pergunta, historico=historico)
    
    assert res["selo"] in ("DADO", "DADO_PARCIAL")
    assert "ALTO DO SUMARE" in res["resposta"]
    assert "22 anos" in res["resposta"] or "22" in res["resposta"]
    assert "2.445" not in res["resposta"].split("### 📊")[0]  # O texto explicativo não deve confundir com total municipal
    assert res["guard"]["aprovado"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api_analitico.py::test_continuidade_com_historico_e_sintese -v`
Expected: FAIL

- [ ] **Step 3: Update `roteador.py` e `analitico.py`**

1. Em `roteador.py`, estender `avaliar_requisicao(pergunta, historico=None)` para reconhecer elipses analíticas quando o histórico tiver turnos analíticos prévios, roteando para `RotaIntencao.DADOS`.
2. Em `analitico.py`, atualizar `processar_requisicao_analitica`:
   - Aceitar `historico` e `cliente_llm`.
   - Utilizar `mesclar_filtros_com_historico`.
   - Executar consulta com `suprimir_territorial=False`.
   - Gerar `FactPack` via `construir_fact_pack`.
   - Executar síntese curta via `cliente_llm` se disponível e validar com `ClaimsGuard`.
   - Se `cliente_llm` ausente, timeout ou reprovado pelo guard: injetar fallback conversacional determinístico gerado a partir do Fact Pack no topo do cartão Markdown existente.
   - Retornar resposta composta (síntese no topo + cartão determinístico com proveniência criptográfica).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api_analitico.py::test_continuidade_com_historico_e_sintese -v`
Expected: PASS

- [ ] **Step 5: Run full analytic suite to verify no regressions**

Run: `pytest tests/test_api_analitico.py -v`
Expected: ALL PASS

- [ ] **Step 6: Commit**

```bash
git add src/epidemai/roteador.py src/epidemai/analitico.py tests/test_api_analitico.py
git commit -m "feat: orquestracao de sintese factual fundamentada e heranca no roteador analitico"
```

---

### Task 5: Streaming em Duas Fases e Rota `/perguntar` em `api.py`

**Files:**
- Modify: `src/epidemai/api.py:150-310`
- Modify: `src/epidemai/analitico.py:480-507`
- Test: `tests/test_api_analitico.py`

**Interfaces:**
- Consumes: `processar_requisicao_analitica`, `responder_analitico_stream`
- Produces: Endpoints `/perguntar` e `/perguntar-stream` com entrega do cartão determinístico em fase imediata e streaming fluido da explicação validada.

- [ ] **Step 1: Write the failing test**

```python
# Em tests/test_api_analitico.py
def test_api_stream_analitico_com_historico(client):
    req_payload = {
        "mensagem": "Em todos os anos não há nenhum caso??",
        "historico": [
            {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
            {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE*..."},
        ],
    }
    resp = client.post("/perguntar-stream", json=req_payload)
    assert resp.status_code == 200
    conteudo = resp.text
    assert "data: " in conteudo
    assert "ALTO DO SUMARE" in conteudo
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api_analitico.py::test_api_stream_analitico_com_historico -v`
Expected: FAIL

- [ ] **Step 3: Update `src/epidemai/api.py` e `responder_analitico_stream`**

1. Em `api.py:158-176` (`/perguntar`), repassar `req.historico` para `avaliar_requisicao` e `processar_requisicao_analitica(..., cliente_llm=p.llm)`.
2. Em `api.py:277-290` (`/perguntar-stream`), repassar `req.historico` e `p.llm` para `responder_analitico_stream`.
3. Em `responder_analitico_stream`:
   - Emitir evento `inicio`.
   - Emitir imediatamente os deltas do cartão determinístico (Fase 1, TTFT ~10ms).
   - Emitir os deltas da síntese explicativa validada (Fase 2).
   - Emitir evento `fim` com o selo e o veredito do guard.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api_analitico.py::test_api_stream_analitico_com_historico -v`
Expected: PASS

- [ ] **Step 5: Run full test suite to guarantee zero regressions**

Run: `pytest tests/test_api_analitico.py tests/test_suite_linguistica.py tests/test_consulta_dados.py tests/test_roteador.py -v`
Expected: ALL PASS

- [ ] **Step 6: Commit**

```bash
git add src/epidemai/api.py src/epidemai/analitico.py tests/test_api_analitico.py
git commit -m "feat: streaming analitico em duas fases e propagacao de historico na api"
```

---

### Task 6: Verificação de Ponta a Ponta e Atualização da Documentação Contratual

**Files:**
- Modify: `docs/archive/2026-11/FATIA2_CONTRATO.md`
- Test: `tests/test_suite_linguistica.py`

**Interfaces:**
- Consumes: Pipeline completo integrado
- Produces: Contrato atualizado e suíte linguística completa validando continuidade conversacional em perguntas elípticas.

- [ ] **Step 1: Write integration tests for conversational grounding**

Adicionar em `tests/test_suite_linguistica.py` casos de teste cobrindo o diálogo real:
- Turno 1: Recorte específico (Bairro + Sexo + Idade).
- Turno 2: Confirmação elíptica ("Em todos os anos não há nenhum caso??").
- Turno 3: Variação de dimensão ("E mulheres?").
- Turno 4: Troca de território ("E no Centro?").

- [ ] **Step 2: Run test suite**

Run: `pytest tests/test_suite_linguistica.py -v`
Expected: ALL PASS

- [ ] **Step 3: Update `docs/archive/2026-11/FATIA2_CONTRATO.md`**

Documentar formalmente a política do canal conversacional:
- `suprimir_territorial=False` no chat analítico.
- Aviso `celula_pequena` para contagens $1 \le n < 5$.
- Especificação de `FactPack` e claims tipadas.

- [ ] **Step 4: Run full project test suite**

Run: `pytest tests/ -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add docs/archive/2026-11/FATIA2_CONTRATO.md tests/test_suite_linguistica.py
git commit -m "docs: atualiza contrato fatia 2 com agente conversacional fundamentado"
```
