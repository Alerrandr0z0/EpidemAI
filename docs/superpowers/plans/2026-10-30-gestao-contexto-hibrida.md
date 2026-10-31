# Gestão Híbrida de Contexto Conversacional — Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Corrigir a degradação de síntese documental e a falha silenciosa de retrieval em perguntas de acompanhamento, adicionando rastreamento determinístico de tópico epidemiológico ativo, ancoragem de busca, injeção seletiva de histórico e proteção cross-route no roteador — sem overhead de inferência adicional.

**Architecture:** Quatro camadas determinísticas acopladas: (1) `extrair_topico_ativo` em `estado_conversacional.py` rastreia o patógeno em foco lendo apenas mensagens de usuário; (2) `_eh_pergunta_dependente` + ancoragem em `pipeline.py` enriquece a query de busca híbrida quando a pergunta é elíptica; (3) `_higienizar_historico_documental` em `llm_client.py` expurga cartões analíticos do assistente antes da síntese documental, eliminando mímica de estilo; (4) a rota analítica do `roteador.py` é barrada quando o tópico ativo é um agravo fora da base SIVEP local e a pergunta atual não cita agravo explícito.

**Tech Stack:** Python 3.12, `re`, `unicodedata` (stdlib), pytest. Sem novas dependências.

**Spec:** `docs/superpowers/specs/2026-10-30-gestao-contexto-hibrida-design.md`

---

## Global Constraints

- Todos os 470 testes existentes devem continuar passando: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`.
- Sem novas dependências externas — apenas stdlib e o que já existe no projeto.
- Não alterar assinaturas públicas de `pipeline.recuperar`, `responder`, `responder_stream`, `montar_mensagens` nem de nenhum endpoint HTTP.
- A ancoragem de busca se aplica **exclusivamente** à string enviada ao motor híbrido; o texto original do usuário é preservado no prompt do LLM e no payload HTTP.
- O vocabulário de agravos e termos de SRAG reutiliza `_OUTROS_AGRAVOS` e `_TERMOS_SRAG` importados de `roteador.py` — não duplicar mapeamentos.
- Marcadores de identificação de mensagem analítica: `"Vigilância Epidemiológica · Mossoró"`, `"SIVEP-Gripe Mossoró (snapshot"`. Não hardcodar outros strings sem evidência de produção.
- Commits no final de cada tarefa com prefixo `feat(contexto):`.

---

## Review Focus

1. **Pergunta conceitual sem agravo (`"O que é letalidade?"`) com histórico de SRAG** — não deve ser ancorada; recuperação deve permanecer sem modificação. → Teste em Task 2, Step 1 (`test_nao_dependente_pergunta_conceitual`).
2. **Primeira mensagem da conversa (histórico vazio)** — `_eh_pergunta_dependente` deve retornar `False`; ancoragem não deve ocorrer. → Teste em Task 2, Step 1 (`test_dependente_historico_vazio`).
3. **Troca legítima de agravo (`"E na dengue?"` depois de histórico de SRAG)** — `extrair_topico_ativo` deve atualizar para o agravo mais recente, não ficar preso no anterior. → Teste em Task 1, Step 1 (`test_topico_atualiza_para_mais_recente`).
4. **Histórico misto (turnos analíticos e documentais)** — `_higienizar_historico_documental` deve expurgar somente os turnos do assistente com marcadores analíticos, preservando os documentais. → Teste em Task 3, Step 1 (`test_higienizar_historico_misto`).
5. **Pergunta dependente sem histórico (historico=None)** — `_eh_pergunta_dependente` retorna `False` mesmo com pergunta elíptica; busca inalterada. → Teste em Task 2, Step 1 (`test_ancorar_pergunta_sem_historico`).
6. **Consulta analítica após virada para agravo fora do SIVEP (ex.: dengue)** — roteador deve barrar em `FORA_DE_ESCOPO` quando a pergunta analítica não cita agravo explicitamente, evitando mistura de guias não locais com a base SIVEP de Mossoró. → Teste em Task 5, Step 1 (`test_analitica_sem_agravo_apos_dengue_fora_de_escopo`).
7. **Consulta analítica após conversa sobre COVID-19 (topico local)** — virada de tópico dentro do domínio SIVEP/saúde-respiratória não deve alterar o comportamento. → Teste em Task 5, Step 1 (`test_analitica_apos_covid_local`).

---

## Mapa de Arquivos

| Arquivo | Ação | Responsabilidade |
|---|---|---|
| `src/epidemai/estado_conversacional.py` | Modificar | Adicionar `extrair_topico_ativo` |
| `src/epidemai/pipeline.py` | Modificar | Adicionar `_eh_pergunta_dependente` + ancoragem em `recuperar`/`buscar`/`responder`/`responder_stream` |
| `src/epidemai/llm_client.py` | Modificar | Adicionar `_higienizar_historico_documental` + novo parâmetro `modo` em `montar_mensagens` |
| `src/epidemai/roteador.py` | Modificar | Adicionar proteção OOS no branch de `avaliar_requisicao` inspecionando `extrair_topico_ativo` |
| `tests/test_estado_conversacional.py` | Modificar | Testes de `extrair_topico_ativo` |
| `tests/test_pipeline.py` | Modificar | Testes de `_eh_pergunta_dependente` e ancoragem |
| `tests/test_llm_client.py` | Modificar | Testes de `_higienizar_historico_documental` e `montar_mensagens(modo=...)` |
| `tests/test_roteador.py` | Modificar | Testes de proteção cross-route (agAVO fora do SIVEP + topico local) |

---

## Task 1: Rastreamento Determinístico de Tópico Ativo

**Files:**
- Modify: `src/epidemai/estado_conversacional.py`
- Test: `tests/test_estado_conversacional.py`

**Interfaces:**
- Consumes: `_OUTROS_AGRAVOS: dict[str, str]` e `_TERMOS_SRAG: set[str]` de `epidemai.roteador`; `_normalizar_texto` de `epidemai.roteador`.
- Produces:
  ```python
  def extrair_topico_ativo(historico: list[dict[str, str]] | None) -> str:
      """Retorna o patógeno/agravo em foco no histórico, ou "SRAG" como padrão.

      Analisa apenas mensagens com role == "user" em ordem cronológica.
      Preserva o patógeno específico citado mais recentemente (ex.: "COVID-19",
      "Influenza", "Dengue"). Retorna "SRAG" quando nada específico é encontrado.
      """
  ```

- [ ] **Step 1: Escrever os testes de `extrair_topico_ativo`**

```python
# tests/test_estado_conversacional.py — adicionar ao arquivo existente

from epidemai.estado_conversacional import extrair_topico_ativo

def test_topico_padrao_sem_historico():
    assert extrair_topico_ativo(None) == "SRAG"
    assert extrair_topico_ativo([]) == "SRAG"

def test_topico_padrao_historico_so_assistente():
    hist = [{"role": "assistant", "content": "Resposta sobre notificações."}]
    assert extrair_topico_ativo(hist) == "SRAG"

def test_topico_dengue_detectado():
    hist = [{"role": "user", "content": "Quantos casos de dengue em 2024?"}]
    assert extrair_topico_ativo(hist) == "Dengue"

def test_topico_covid_detectado():
    hist = [{"role": "user", "content": "Quais os sintomas da covid-19?"}]
    assert extrair_topico_ativo(hist) == "COVID-19"

def test_topico_influenza_detectado_como_entidade_propria():
    # "Influenza" tem capítulo próprio no corpus (INFLUENZA SAZONAL),
    # então influenza/h1n1/h3n2/flurona/gripe mapeiam para "Influenza",
    # não para "SRAG".
    hist = [{"role": "user", "content": "Como tratar a influenza sazonal?"}]
    assert extrair_topico_ativo(hist) == "Influenza"

def test_topico_gripe_colapsa_em_influenza():
    hist = [{"role": "user", "content": "Casos de gripe em Mossoró?"}]
    assert extrair_topico_ativo(hist) == "Influenza"

def test_topico_atualiza_para_mais_recente():
    hist = [
        {"role": "user", "content": "Quais casos de SRAG em Mossoró?"},
        {"role": "assistant", "content": "215 casos."},
        {"role": "user", "content": "E na dengue, quais os sintomas?"},
    ]
    assert extrair_topico_ativo(hist) == "Dengue"

def test_topico_srag_permanece_sem_troca():
    hist = [
        {"role": "user", "content": "Quais os critérios de SRAG?"},
        {"role": "assistant", "content": "SRAG é definido como..."},
        {"role": "user", "content": "E quando coletar amostras?"},
    ]
    assert extrair_topico_ativo(hist) == "SRAG"

def test_topico_leptospirose():
    hist = [{"role": "user", "content": "O que causa leptospirose?"}]
    assert extrair_topico_ativo(hist) == "Leptospirose"
```

- [ ] **Step 2: Rodar para confirmar falha**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_estado_conversacional.py -k "topico" -v`
Expected: FAIL com `ImportError` ou `AttributeError` em `extrair_topico_ativo`.

- [ ] **Step 3: Implementar `extrair_topico_ativo` em `estado_conversacional.py`**

Adicionar após a função `extrair_contexto_ativo` existente (linha ~659).

**Imports a usar:** o módulo já tem `_norm` (de `epidemai.extrasor_slots`) importado no topo — usar ele, não duplicar. Importar os dicionários canônicos **lazy dentro da função** (padrão do projeto para quebrar ciclos, cf. linha 550): `from .roteador import _OUTROS_AGRAVOS, _TERMOS_SRAG`.

Assinatura (docstring):

```python
def extrair_topico_ativo(historico: list[dict[str, str]] | None) -> str:
    """Retorna o patógeno/agravo em foco no histórico, ou "SRAG" como padrão.

    Analisa APENAS mensagens com role == "user" em ordem cronológica.
    Usa _norm (normalização de extrasor_slots) já presente no módulo;
    importa os dicionários canônicos de roteador via import lazy (dentro
    da função) para quebrar o ciclo de imports existente.
    """
```

Tabela de mapeamento para patógenos respiratórios específicos (constante no módulo, ao lado de `_MAPA_SRAG_ESPECIFICO`):

```python
_MAPA_SRAG_ESPECIFICO = {
    "covid": "COVID-19", "covid-19": "COVID-19",
    "coronavirus": "COVID-19", "sarscov2": "COVID-19", "sars-cov-2": "COVID-19",
    "influenza": "Influenza", "gripe": "Influenza",
    "h1n1": "Influenza", "h3n2": "Influenza", "flurona": "Influenza",
}
```

Lógica interna:
1. Iterar apenas `[m for m in (historico or []) if m.get("role") == "user"]`.
2. Para cada `texto = _norm(m["content"])`, verificar por palavra inteira:
   - Primeiro as chaves de `_MAPA_SRAG_ESPECIFICO` via `re.search(rf"\b{re.escape(k)}\b", texto)`.
   - Depois as chaves de `_OUTROS_AGRAVOS` da mesma forma.
3. Manter a referência da última menção por ordem cronológica (a mais recente prevalece).
4. Se nenhum agravo for encontrado ao final: retornar `"SRAG"`.
5. **Taxonomia dos agravos genéricos**: mapear a chave canônica via `key.title()` (`"dengue"` → `"Dengue"`, `"febre amarela"` → `"Febre Amarela"`). Não usar o valor em caps de `_OUTROS_AGRAVOS` (está em screaming case e diverge do corpus dos guias).

- [ ] **Step 4: Rodar testes e confirmar verde**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_estado_conversacional.py -k "topico" -v`
Expected: PASS em todos os 8 testes novos.

- [ ] **Step 5: Rodar suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: Todos os testes existentes continuam passando (0 regressões).

- [ ] **Step 6: Commit**

```bash
git add src/epidemai/estado_conversacional.py tests/test_estado_conversacional.py
git commit -m "feat(contexto): rastreamento determinístico de tópico epidemiológico ativo"
```

---

## Task 2: Gated Retrieval com Ancoragem de Patógeno

**Files:**
- Modify: `src/epidemai/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `extrair_topico_ativo(historico) -> str` da Task 1; `_normalizar_texto` e `_PADROES_CONCEITUAIS` de `epidemai.roteador`; `_OUTROS_AGRAVOS` e `_TERMOS_SRAG` de `epidemai.roteador`.
- Produces (funções internas, não públicas):
  ```python
  def _eh_pergunta_dependente(pergunta: str, historico: list[dict] | None) -> bool:
      """True se a pergunta é elíptica/dependente de contexto conversacional.

      Retorna False imediatamente se historico for vazio/None.
      Retorna False para perguntas conceituais/metodológicas (_PADROES_CONCEITUAIS).
      Retorna True se: (a) iniciar por conectivo de continuidade,
      (b) conter anáfora dependente, ou (c) ser consulta clínica curta
      (≤ 5 palavras) sem menção a agravo do catálogo.
      """

  def _ancorar_pergunta(pergunta: str, historico: list[dict] | None) -> str:
      """Retorna a query para o motor híbrido.

      Se _eh_pergunta_dependente: f"{pergunta} {extrair_topico_ativo(historico)}".
      Caso contrário: retorna pergunta inalterada.
      """
  ```
- Os métodos públicos `recuperar`, `buscar`, `responder` e `responder_stream` de `RagPipeline` recebem `historico` onde já recebiam e passam a chamar `_ancorar_pergunta` para obter a query de busca.

- [ ] **Step 1: Escrever os testes**

```python
# tests/test_pipeline.py — adicionar ao arquivo existente

from epidemai.pipeline import _eh_pergunta_dependente, _ancorar_pergunta

# --- _eh_pergunta_dependente ---

def test_dependente_historico_vazio():
    assert _eh_pergunta_dependente("E quando coletar?", None) is False
    assert _eh_pergunta_dependente("E quando coletar?", []) is False

def test_dependente_conectivo_continuidade():
    hist = [{"role": "user", "content": "Quais os critérios de SRAG?"},
            {"role": "assistant", "content": "SRAG é..."}]
    assert _eh_pergunta_dependente("E quando coletar?", hist) is True
    assert _eh_pergunta_dependente("E quais os sintomas?", hist) is True

def test_dependente_anafora():
    # Frase de 8 palavras para isolar a regra de anáfora da de ≤ 5 palavras
    hist = [{"role": "user", "content": "Quais os critérios de SRAG?"},
            {"role": "assistant", "content": "..."}]
    assert _eh_pergunta_dependente("Quais são os critérios de coleta disso?", hist) is True

def test_nao_dependente_pergunta_com_agravo():
    hist = [{"role": "user", "content": "Casos de SRAG."},
            {"role": "assistant", "content": "..."}]
    assert _eh_pergunta_dependente("Quando coletar amostras de dengue?", hist) is False

def test_nao_dependente_pergunta_conceitual():
    hist = [{"role": "user", "content": "Quantos casos?"},
            {"role": "assistant", "content": "..."}]
    assert _eh_pergunta_dependente("O que é letalidade?", hist) is False
    assert _eh_pergunta_dependente("O que é SRAG?", hist) is False

def test_dependente_consulta_clinica_curta_sem_agravo():
    hist = [{"role": "user", "content": "Casos de SRAG."},
            {"role": "assistant", "content": "..."}]
    assert _eh_pergunta_dependente("Quais os sintomas?", hist) is True

def test_nao_dependente_consulta_clinica_longa():
    hist = [{"role": "user", "content": "Casos de SRAG."},
            {"role": "assistant", "content": "..."}]
    # 7 palavras, sem conectivo, sem anáfora → não dependente
    assert _eh_pergunta_dependente(
        "Quais os critérios de internação em UTI?", hist) is False

# --- _ancorar_pergunta ---

def test_ancorar_pergunta_sem_historico():
    assert _ancorar_pergunta("E quando coletar?", None) == "E quando coletar?"

def test_ancorar_pergunta_dependente_usa_topico():
    hist = [{"role": "user", "content": "Critérios de SRAG"},
            {"role": "assistant", "content": "..."}]
    result = _ancorar_pergunta("E quando coletar?", hist)
    assert result == "E quando coletar? SRAG"

def test_ancorar_pergunta_dependente_com_dengue():
    hist = [{"role": "user", "content": "Casos de dengue"},
            {"role": "assistant", "content": "..."}]
    result = _ancorar_pergunta("E quando coletar?", hist)
    assert result == "E quando coletar? Dengue"

def test_ancorar_pergunta_autonoma_nao_altera():
    hist = [{"role": "user", "content": "Critérios de SRAG"},
            {"role": "assistant", "content": "..."}]
    q = "Quais os critérios de notificação de SRAG no Sivep-Gripe?"
    assert _ancorar_pergunta(q, hist) == q
```

- [ ] **Step 2: Rodar para confirmar falha**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_pipeline.py -k "dependente or ancorar" -v`
Expected: FAIL com `ImportError`.

- [ ] **Step 3: Implementar `_eh_pergunta_dependente` e `_ancorar_pergunta` em `pipeline.py`**

Adicionar no topo do módulo os imports necessários: `from .roteador import _normalizar_texto, _PADROES_CONCEITUAIS, _OUTROS_AGRAVOS, _TERMOS_SRAG` e `from .estado_conversacional import extrair_topico_ativo`.

**`_eh_pergunta_dependente(pergunta, historico)`:**
1. Se `not historico`: retornar `False`.
2. Normalizar: `t = _normalizar_texto(pergunta)`.
3. Se bater em qualquer padrão de `_PADROES_CONCEITUAIS` (via `re.search`): retornar `False`.
4. Se a pergunta mencionar qualquer chave de `_OUTROS_AGRAVOS` ou qualquer termo de `_TERMOS_SRAG` (busca de palavra inteira): retornar `False`.
5. Padrões que geram `True` (em ordem):
   - Conectivo de continuidade: `re.match(r"^e (quando|como|onde|qual|quais|quanto|na|no|em|o|a|os|as|o que|qual e)\b", t)`.
   - Anáfora dependente: `re.search(r"\b(disso|deste|desta|dele|dela|nesse caso|no caso|neste|nessa)\b", t)`.
   - Consulta clínica curta: `len(t.split()) <= 5`.
6. Caso contrário: retornar `False`.

**`_ancorar_pergunta(pergunta, historico)`:**
```python
if _eh_pergunta_dependente(pergunta, historico):
    topico = extrair_topico_ativo(historico)
    return f"{pergunta} {topico}"
return pergunta
```

- [ ] **Step 4: Integrar ancoragem nos métodos de `RagPipeline`**

Em `recuperar(self, pergunta, historico=None)`: adicionar `historico=None` como parâmetro; usar `query = _ancorar_pergunta(pergunta, historico)` e passar `query` ao `self._retriever.buscar(query)`.

Em `buscar(self, pergunta, historico=None)`: adicionar `historico=None`; usar `_ancorar_pergunta` para a busca; manter `"pergunta": pergunta` no payload retornado (texto original); adicionar `"pergunta_ancorada": _ancorar_pergunta(pergunta, historico)` para auditoria.

Em `responder_stream(self, pergunta, historico=None, midia=None)` e `responder(self, pergunta, historico=None, midia=None)`: substituir `self.recuperar(pergunta)` por `self.recuperar(pergunta, historico)`. A chamada de `montar_mensagens` continua usando `pergunta` original.

- [ ] **Step 5: Rodar testes novos**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_pipeline.py -k "dependente or ancorar" -v`
Expected: PASS.

- [ ] **Step 6: Rodar suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 0 regressões.

- [ ] **Step 7: Commit**

```bash
git add src/epidemai/pipeline.py tests/test_pipeline.py
git commit -m "feat(contexto): gated retrieval com ancoragem determinística de patógeno"
```

---

## Task 3: Injeção Seletiva de Histórico no Prompt Documental

**Files:**
- Modify: `src/epidemai/llm_client.py`
- Test: `tests/test_llm_client.py`

**Interfaces:**
- Consumes: nada das tasks anteriores diretamente (função auxiliar interna).
- Produces:
  ```python
  def _higienizar_historico_documental(
      historico: list[dict] | None
  ) -> list[dict]:
      """Remove (ou substitui) turnos do assistente que contenham
      marcadores de saída analítica, preservando perguntas do usuário
      e turnos documentais genuínos.

      Marcadores identificadores (verificados por substring):
        - "Vigilância Epidemiológica · Mossoró"
        - "SIVEP-Gripe Mossoró (snapshot"

      Turnos analíticos do assistente têm seu "content" substituído por
      "[Consulta analítica sobre dados locais]" (não são removidos, para
      que o par user/assistant permaneça coeso na janela).
      """
  ```
  E a assinatura de `montar_mensagens` ganha parâmetro opcional:
  ```python
  def montar_mensagens(
      pergunta: str,
      contexto: str,
      historico,
      instrucoes: str,
      n_historico: int = 6,
      limite_prompt_tokens: int | None = LIMITE_PROMPT_TOKENS,
      midia: dict | None = None,
      modo: str = "documental",   # "documental" | "padrao"
  ) -> list[dict]:
  ```
  Quando `modo == "documental"`, aplicar `_higienizar_historico_documental` no histórico antes do loop existente. Quando `modo == "padrao"`, comportamento idêntico ao atual.

- [ ] **Step 1: Escrever os testes**

```python
# tests/test_llm_client.py — adicionar ao arquivo existente

from epidemai.llm_client import _higienizar_historico_documental, montar_mensagens
from epidemai.context import INSTRUCOES

CARTAO_ANALITICO = (
    "Vigilância Epidemiológica · Mossoró/RN\n"
    "29,15% Letalidade — 688 óbitos em 2.360 casos\n"
    "Fonte: SIVEP-Gripe Mossoró (snapshot até 2026-01-06)."
)
RESPOSTA_DOC = "SRAG é definido como indivíduo com SG que apresente dispneia..."

def test_higienizar_historico_vazio():
    assert _higienizar_historico_documental(None) == []
    assert _higienizar_historico_documental([]) == []

def test_higienizar_preserva_turnos_documentais():
    hist = [
        {"role": "user", "content": "Quais os critérios de SRAG?"},
        {"role": "assistant", "content": RESPOSTA_DOC},
    ]
    resultado = _higienizar_historico_documental(hist)
    assert len(resultado) == 2
    assert resultado[1]["content"] == RESPOSTA_DOC

def test_higienizar_substitui_cartao_analitico():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
    ]
    resultado = _higienizar_historico_documental(hist)
    assert len(resultado) == 2
    assert resultado[1]["content"] == "[Consulta analítica sobre dados locais]"

def test_higienizar_historico_misto():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
        {"role": "user", "content": "O que é SRAG?"},
        {"role": "assistant", "content": RESPOSTA_DOC},
    ]
    resultado = _higienizar_historico_documental(hist)
    assert resultado[1]["content"] == "[Consulta analítica sobre dados locais]"
    assert resultado[3]["content"] == RESPOSTA_DOC

def test_higienizar_preserva_turnos_usuario_intactos():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
    ]
    resultado = _higienizar_historico_documental(hist)
    assert resultado[0]["content"] == "Qual a letalidade?"

def test_montar_mensagens_modo_documental_expurga_cartao():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
    ]
    msgs = montar_mensagens(
        "Quais critérios definem a notificação?",
        "contexto de teste",
        hist,
        INSTRUCOES,
        modo="documental",
    )
    # nenhuma mensagem do assistente deve conter o marcador analítico
    assistant_msgs = [m for m in msgs if m.get("role") == "assistant"]
    assert all("SIVEP-Gripe Mossoró (snapshot" not in m["content"]
               for m in assistant_msgs)

def test_montar_mensagens_modo_padrao_mantem_cartao():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
    ]
    msgs = montar_mensagens(
        "Quais critérios definem a notificação?",
        "contexto de teste",
        hist,
        INSTRUCOES,
        modo="padrao",
    )
    assistant_msgs = [m for m in msgs if m.get("role") == "assistant"]
    assert any("SIVEP-Gripe Mossoró (snapshot" in m["content"]
               for m in assistant_msgs)
```

- [ ] **Step 2: Rodar para confirmar falha**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_llm_client.py -k "higienizar or modo_documental or modo_padrao" -v`
Expected: FAIL com `ImportError`.

- [ ] **Step 3: Implementar `_higienizar_historico_documental` em `llm_client.py`**

Adicionar antes de `montar_mensagens`. Marcadores como constantes no topo do módulo ou da função:
```python
_MARCADORES_ANALITICOS = (
    "Vigilância Epidemiológica · Mossoró",
    "SIVEP-Gripe Mossoró (snapshot",
)
```
Iteração: para cada `m` do histórico, se `m.get("role") == "assistant"` e qualquer marcador aparecer em `m["content"]` (verificação por `in`), substituir `content` por `"[Consulta analítica sobre dados locais]"`. Retornar nova lista (não mutar entrada).

- [ ] **Step 4: Integrar `modo` em `montar_mensagens`**

Adicionar `modo: str = "documental"` na assinatura (após `midia`). Logo antes do loop `for m in (historico or [])[-n_historico:]:`, inserir:
```python
hist_efetivo = _higienizar_historico_documental(historico) if modo == "documental" else (historico or [])
```
Substituir `(historico or [])[-n_historico:]` por `hist_efetivo[-n_historico:]` no loop.

- [ ] **Step 5: Passar `modo="documental"` nas chamadas em `pipeline.py`**

Em `responder_stream` e `responder`, a chamada `montar_mensagens(pergunta, contexto, historico, self._instrucoes(pergunta), midia=midia)` passa a incluir `modo="documental"`. Nenhuma outra chamada do projeto precisa de alteração (todas as outras usam o valor padrão).

- [ ] **Step 6: Rodar testes novos**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_llm_client.py -k "higienizar or modo_documental or modo_padrao" -v`
Expected: PASS.

- [ ] **Step 7: Rodar suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 0 regressões.

- [ ] **Step 8: Commit**

```bash
git add src/epidemai/llm_client.py src/epidemai/pipeline.py tests/test_llm_client.py
git commit -m "feat(contexto): injeção seletiva de histórico no prompt documental"
```

---

## Task 4: Verificação de Integração End-to-End

**Files:**
- Test: `tests/test_pipeline.py` (novos testes de integração com mock do LLM)

**Interfaces:**
- Consumes: tudo das Tasks 1–3.
- Produces: nenhum novo símbolo público; valida o comportamento combinado das três camadas.

- [ ] **Step 1: Escrever testes de integração**

```python
# tests/test_pipeline.py — adicionar ao arquivo existente

from unittest.mock import patch, MagicMock

def _fake_hits(texto="Critério de notificação de SRAG hospitalizados."):
    from epidemai.retrieval import SearchHit
    return [SearchHit(
        chunk_id=484, score=0.9, titulo="NOTIFICAÇÃO",
        contexto="Guia vol.1", corpo=texto, guia="Guia vol.1",
        capitulo="Influenza sazonal", secao="1",
    )]

def test_recuperar_ancora_pergunta_dependente(monkeypatch):
    """_retriever.buscar deve ser chamado com a string ancorada."""
    from epidemai.pipeline import RagPipeline
    p = RagPipeline.__new__(RagPipeline)
    p._lock = __import__("threading").Lock()
    mock_retriever = MagicMock()
    mock_retriever._V = True
    mock_retriever.buscar.return_value = _fake_hits()
    p._retriever = mock_retriever
    hist = [
        {"role": "user", "content": "Quais critérios de SRAG?"},
        {"role": "assistant", "content": "SRAG é..."},
    ]
    p.recuperar("E quando coletar?", historico=hist)
    chamada = mock_retriever.buscar.call_args[0][0]
    assert "SRAG" in chamada
    assert chamada != "E quando coletar?"

def test_recuperar_nao_ancora_pergunta_autonoma(monkeypatch):
    from epidemai.pipeline import RagPipeline
    p = RagPipeline.__new__(RagPipeline)
    p._lock = __import__("threading").Lock()
    mock_retriever = MagicMock()
    mock_retriever._V = True
    mock_retriever.buscar.return_value = _fake_hits()
    p._retriever = mock_retriever
    hist = [
        {"role": "user", "content": "Quais critérios de SRAG?"},
        {"role": "assistant", "content": "SRAG é..."},
    ]
    q = "Quais os critérios de notificação de SRAG no Sivep-Gripe?"
    p.recuperar(q, historico=hist)
    chamada = mock_retriever.buscar.call_args[0][0]
    assert chamada == q
```

- [ ] **Step 2: Rodar os testes de integração**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_pipeline.py -k "ancora" -v`
Expected: PASS.

- [ ] **Step 3: Rodar suíte completa final**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 470+ testes passando, 0 falhas, 0 erros.

- [ ] **Step 4: Commit final**

```bash
git add tests/test_pipeline.py
git commit -m "test(contexto): integração end-to-end do hybrid gated context engine"
```

---

## Task 5: Proteção Cross-Route (OOS no Router)

**Files:**
- Modify: `src/epidemai/roteador.py`
- Test: `tests/test_roteador.py`

**Interfaces:**
- Consumes: `extrair_topico_ativo(historico) -> str` da Task 1.
- Produces: nenhuma interface pública nova. Altera o comportamento interno de `avaliar_requisicao` para barrar rota analítica quando o tópico ativo é um agravo não coberto pela base SIVEP (somente SRAG/COVID/Influenza são cobertos localmente).

- [ ] **Step 1: Escrever os testes**

```python
# tests/test_roteador.py — adicionar ao arquivo existente

def test_analitica_sem_agravo_apos_dengue_fora_de_escopo():
    hist = [
        {"role": "user", "content": "Quantos casos de dengue?"},
        {"role": "assistant", "content": "Dados documentais da dengue."},
    ]
    dec = avaliar_requisicao("Quantos casos em 2024?", historico=hist)
    assert dec.rota == RotaIntencao.FORA_DE_ESCOPO
    assert "dengue" in dec.motivo.lower()

def test_analitica_com_agravo_explito_depende_do_escopo():
    """Ag gravos fora do SIVEP citados na THEORY da pergunta não alteram rota."""
    hist = [
        {"role": "user", "content": "Quantos casos de dengue?"},
        {"role": "assistant", "content": "..."},
    ]
    # pergunta que cita SRAG explicitamente volta ao domínio local
    dec = avaliar_requisicao("Quantos casos de SRAG em Mossoró?", historico=hist)
    assert dec.rota == RotaIntencao.DADOS

def test_analitica_sem_historico_continua_local():
    dec = avaliar_requisicao("Quantos casos em 2024?", historico=None)
    assert dec.rota in {RotaIntencao.DADOS, RotaIntencao.DOCUMENTAL}

def test_analitica_apos_conversa_srag_local():
    hist = [
        {"role": "user", "content": "Quantos casos de SRAG?"},
        {"role": "assistant", "content": "215."},
    ]
    dec = avaliar_requisicao("E quantos óbitos?", historico=hist)
    assert dec.rota == RotaIntencao.DADOS

def test_analitica_apos_covid_local():
    hist = [{"role": "user", "content": "Casos de covid?"}]
    dec = avaliar_requisicao("E a letalidade?", historico=hist)
    assert dec.rota == RotaIntencao.DADOS
```

- [ ] **Step 2: Rodar para confirmar falha**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_roteador.py -v -k "cross_route or dengue or analitica_"`
Expected: Pelo menos `test_analitica_sem_agravo_apos_dengue_fora_de_escopo` FAIL (hoje a dengue com SRAG não-mencionada cai em DADOS).

- [ ] **Step 3: Implementar em `roteador.py`**

Dentro de `avaliar_requisicao`, logo após o branch de elipse/continuidade analítica existente (linha ~349), antes de `if tem_dados:` (linha ~351), adicionar o bloco de proteção:

```python
# Proteção OOS: quando o tópico ativo da conversa não é coberto pela
# base analítica local (SIVEP/SRAG), pergunta analítica sem citar
# agravo explicitamente é FORA_DE_ESCOPO, não DADOS de SRAG.
from .estado_conversacional import extrair_topico_ativo  # import lazy
if historico:
    topico = extrair_topico_ativo(historico)
    eh_topico_local = topico in {"SRAG", "COVID-19", "Influenza"}
    t_norm = _normalizar_texto(pergunta)
    agravo_explicito = (
        any(re.search(rf"\b{re.escape(k)}\b", t_norm)
            for k in _OUTROS_AGRAVOS)
        or any(re.search(rf"\b{re.escape(t)}\b", t_norm)
               for t in _TERMOS_SRAG)
    )
    if not eh_topico_local and not agravo_explicito:
        return DecisaoRoteador(
            rota=RotaIntencao.FORA_DE_ESCOPO,
            escopo=escopo,
            motivo=f"analitica_fora_de_escopo_topico_ativo_{topico.lower()}",
        )
```

Detalhes de implementação:
- A verificação de `agravo_explicito` deve exercitar o mesmo padrão de `re.search(rf"\b{re.escape(k)}\b")` sobre as chaves de `_OUTROS_AGRAVOS` e `_TERMOS_SRAG` sobre a pergunta normalizada — a duplicação está ok aqui porque `roteador.py` é a fonte autoritativa desses catálogos.
- `extrair_topico_ativo` é chamado apenas dentro do bloco `if historico:`, evitando custo no hot path quando o histórico vem vazio (a maioria dos testes).
- O nome do motivo deve ser `f"analitica_fora_de_escopo_topico_ativo_{topico.lower()}"` e ser auditável nos logs do roteador.
- Não alterar nada nos demais branches: comportamento de elipse, continuidade e documental continuam idênticos.

- [ ] **Step 4: Rodar testes novos**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_roteador.py -v -k "cross_route or dengue or analitica_"`
Expected: PASS.

- [ ] **Step 5: Rodar suíte completa**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 0 regressões.

- [ ] **Step 6: Commit**

```bash
git add src/epidemai/roteador.py tests/test_roteador.py
git commit -m "feat(contexto): proteção OOS no router via tópico epidemiológico ativo"
```
