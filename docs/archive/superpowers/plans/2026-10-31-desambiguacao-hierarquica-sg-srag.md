# Desambiguação Hierárquica SG vs SRAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminar a confusão clínica entre Síndrome Gripal (SG leve) e Síndrome Respiratória Aguda Grave (SRAG) nas respostas documentais através de ancoragem léxica de gravidade no retrieval e diretriz taxonômica no prompt.

**Architecture:** Abordagem dual composta por (1) expansão determinística de âncora léxica com termos hospitalares de vigilância (`sinais de agravamento alerta complicacoes`) no `_ancorar_pergunta` quando o tópico for SRAG e a pergunta for clínica; e (2) inclusão de regra de desambiguação ontológica pai-filho em `INSTRUCOES` em `context.py`.

**Tech Stack:** Python 3.12, Pytest, LiteRT-LM / Gemma-4-E2B, BM25 + Bekko Hybrid RAG.

**Spec:** `docs/superpowers/specs/2026-10-31-desambiguacao-hierarquica-sg-srag-design.md`

## Global Constraints

- Latência de CPU: overhead de ancoragem determinística < 0,5 ms.
- Integridade de Testes: 100% da suíte de testes (513/513) passando ao final de cada tarefa.
- CitationGuard: nenhuma afirmação factual sem correspondência estrita nos chunks recuperados.
- Preservação da mensagem original do usuário na interface e no prompt verbatim (`Pergunta: {pergunta}`).

## Review Focus

1. Perguntas procedimentais sobre SRAG (ex: *"E quando coletar?"*) não devem ser infladas com termos de sintomas/gravidade (devem manter a âncora limpa `SRAG`).
2. Perguntas clínicas sobre outros agravos (ex: *"E na dengue, quais os sintomas?"*) não devem receber âncora de SRAG nem seus termos de gravidade.
3. Chunks de gravidade pediátrica (`ID 125`) devem ser recuperados no Top 5 quando a pergunta envolver sintomas ou faixas etárias sob SRAG.
4. Respostas geradas sobre sintomas de SRAG não devem apresentar tosse/coriza de menores de 2 anos como definidores de SRAG sem destacar esforço respiratório e dessaturação.
5. Injeção da diretriz em `context.py` não deve quebrar testes existentes que checam o tamanho ou o conteúdo de `INSTRUCOES`.

---

### Task 1: Ancoragem Léxica de Gravidade no Retrieval (`pipeline.py`)

**Files:**
- Modify: `src/epidemai/pipeline.py:80-110`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `_eh_pergunta_dependente(pergunta, historico) -> bool`, `extrair_topico_ativo(historico) -> str`.
- Produces: `_ancorar_pergunta(pergunta: str, historico: list[dict] | None) -> str` expandido com termos de gravidade quando o agravo ativo for `"SRAG"` e a pergunta contiver termos clínicos de manifestação.

- [ ] **Step 1: Write the failing tests in `tests/test_pipeline.py`**

Adicionar testes em `tests/test_pipeline.py`:
1. `test_ancorar_pergunta_clinica_srag_inclui_termos_gravidade`:
   - `hist = [{"role": "user", "content": "Quais os critérios de SRAG?"}, {"role": "assistant", "content": "..."}]`
   - `p = "Há mais algum sintoma além dos apresentados? Ou sintomas específicos para determinadas faixas etárias?"`
   - Assert: `"sinais de agravamento"` in `_ancorar_pergunta(p, hist)` e `"SRAG"` in `_ancorar_pergunta(p, hist)`.
2. `test_ancorar_pergunta_procedimental_srag_mantem_ancora_limpa`:
   - `p = "E quando coletar?"`
   - Assert: `_ancorar_pergunta(p, hist) == "E quando coletar? SRAG"`.

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_pipeline.py -k "test_ancorar_pergunta_clinica_srag" -v`
Expected: FAIL (retorna apenas `f"{pergunta} SRAG"`, sem termos de gravidade).

- [ ] **Step 3: Implement clinical manifestation pattern and expansion in `src/epidemai/pipeline.py`**

Definir `_TERMOS_MANIFESTACAO_CLINICA`:
```python
_TERMOS_MANIFESTACAO_CLINICA = re.compile(
    r"\b(sintomas?|sinais?|manifestac\w*|quadro clinico|faixas? etarias?|criancas?|bebes?|lactentes?|idosos?|gravidade|alerta|complicac\w*)\b"
)
```
Atualizar `_ancorar_pergunta`:
```python
def _ancorar_pergunta(pergunta: str, historico: list[dict] | None) -> str:
    """Query para o motor híbrido; anexa o tópico ativo se a pergunta depende dele.

    Para perguntas sobre manifestações clínicas sob SRAG, expande com o vocabulário
    normativo de gravidade e complicações hospitalares do Ministério da Saúde,
    evitando que a busca plana favoreça chunks de resfriado/SG comum.
    """
    if _eh_pergunta_dependente(pergunta, historico):
        topico = extrair_topico_ativo(historico)
        t = _normalizar_texto(pergunta)
        if topico == "SRAG" and _TERMOS_MANIFESTACAO_CLINICA.search(t):
            return f"{pergunta} SRAG sinais de agravamento alerta complicacoes"
        return f"{pergunta} {topico}"
    return pergunta
```

- [ ] **Step 4: Run test to verify it passes**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_pipeline.py -k "test_ancorar_pergunta_clinica_srag or test_ancorar_pergunta_procedimental_srag" -v`
Expected: PASS.

- [ ] **Step 5: Run full test suite for Task 1**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 513 passed.

- [ ] **Step 6: Commit Task 1**

```bash
git add src/epidemai/pipeline.py tests/test_pipeline.py
git commit --no-gpg-sign -m "feat(retrieval): expansao léxica de gravidade para manifestações clínicas de SRAG"
```

---

### Task 2: Diretriz de Desambiguação Taxonômica no Prompt (`context.py`)

**Files:**
- Modify: `src/epidemai/context.py:40-80`
- Test: `tests/test_context.py`

**Interfaces:**
- Consumes: Constante `INSTRUCOES` em `src/epidemai/context.py`.
- Produces: `INSTRUCOES` enriquecida com a regra de diferenciação clínica entre SG (ambulatorial leve) e SRAG (hospitalar com insuficiência respiratória).

- [ ] **Step 1: Write the failing test in `tests/test_context.py`**

Adicionar teste em `tests/test_context.py`:
`test_instrucoes_contem_diretriz_diferenciacao_sg_srag`:
- Assert `"Síndrome Gripal (SG)"` in `INSTRUCOES`.
- Assert `"Síndrome Respiratória Aguda Grave (SRAG)"` in `INSTRUCOES`.
- Assert `"sinais de agravamento"` in `INSTRUCOES.lower()` ou `"sinais de piora"` in `INSTRUCOES.lower()`.

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_context.py -k "test_instrucoes_contem_diretriz_diferenciacao_sg_srag" -v`
Expected: FAIL.

- [ ] **Step 3: Update `INSTRUCOES` in `src/epidemai/context.py`**

Inserir no bloco de regras de fidelidade clínica de `INSTRUCOES`:
```text
Diferenciação Clínica SG vs SRAG:
- Síndrome Gripal (SG): quadro leve/moderado de manejo ambulatorial (febre súbita + tosse, coriza ou dor de garganta). Em crianças < 2 anos: febre + tosse, coriza ou obstrução nasal.
- Síndrome Respiratória Aguda Grave (SRAG): complicação grave com disfunção respiratória ou sistêmica (dispneia, SpO2 <= 94% / < 95%, tiragem intercostal, batimento de asa de nariz, cianose, letargia).
- Em consultas sobre SRAG, evidencie os sinais de piora e gravidade clínica, diferenciando-os claramente dos sintomas gripais comuns.
```

- [ ] **Step 4: Run test to verify it passes**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_context.py -k "test_instrucoes_contem_diretriz_diferenciacao_sg_srag" -v`
Expected: PASS.

- [ ] **Step 5: Run full test suite for Task 2**

Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 514 passed.

- [ ] **Step 6: Commit Task 2**

```bash
git add src/epidemai/context.py tests/test_context.py
git commit --no-gpg-sign -m "feat(prompt): diretriz taxonômica de desambiguação SG vs SRAG nas instruções"
```

---

### Task 3: Verificação de Recuperação Real e Validação End-to-End no Chat

**Files:**
- Test: `tests/test_pipeline.py`
- Integration: Chamada ao vivo no endpoint `/perguntar-stream`

- [ ] **Step 1: Teste de Recuperação Real de Chunks de Gravidade**

Executar script de verificação no banco de chunks:
- Consulta: `"Há mais algum sintoma além dos apresentados? Ou sintomas específicos para determinadas faixas etárias?"`
- Histórico: `[{"role": "user", "content": "Quais os critérios de SRAG?"}]`
- Verificar se `chunk_id` `125` (*SINAIS DE AGRAVAMENTO NA CRIANÇA*) e/ou `453` ingressa no Top 5 de `pipe.recuperar(...)`.

- [ ] **Step 2: Reiniciar serviço de produção e executar diálogo completo**

Comandos:
```bash
make -C /home/alerrandro/Projects/EpidemAI serve-parar && make -C /home/alerrandro/Projects/EpidemAI serve
```
Executar o diálogo via Python:
- Turno 1: *"Quais são criterios de definição de SRAG?"*
- Turno 2: *"Há mais algum sintoma além dos apresentados? Ou sintomas específicos para determinadas faixas etárias?"*

- [ ] **Step 3: Verificar resposta gerada**

Comprovar que:
- O modelo cita os sinais de desconforto respiratório da SRAG em crianças (tiragem, batimento de asa de nariz, SpO₂ ≤ 94%).
- O modelo clarifica a diferença entre o quadro leve (SG) e os sinais de gravidade (SRAG).
- `CitationGuard` aprovado (`guard_ok: true`).

- [ ] **Step 4: Merge final para `main` e commit de fechamento**

```bash
git -C /home/alerrandro/Projects/EpidemAI merge feat/contexto-hibrido
```
