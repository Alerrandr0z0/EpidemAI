# Hero KPI Stat Card e Refinamento de Regex Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar o Hero KPI Stat Card para métricas escalares, unificar avisos/notas metodológicas em formato compacto no backend e frontend, e robustecer o extrator de faixas etárias por regex.

**Architecture:** 
1. No backend (`src/epidemai/analitico.py`), expandir o regex de idade para cobrir todas as variantes (hífen pós-normalização, preposição `aos`, elipse de "anos"), unificar notas e partes não suportadas em rodapé único, e formatar métricas escalares em tags semânticas `<kpi>` ou lista canônica estruturada.
2. No frontend (`SRAGFront/src/pages/chat/chatMarkdown.tsx`), implementar renderização de Hero KPI Stat Card e compactar callouts.
3. Testes em pytest e vitest.

**Tech Stack:** Python 3.12, pytest, TypeScript, React 18, Tailwind CSS, Vitest.

**Spec:** `docs/superpowers/specs/2026-10-28-kpi-card-e-regex-design.md`

## Global Constraints
- Sem quebrar a validação numérica estrita do `ClaimsGuard`.
- Sem adicionar dependências npm externas ao frontend.
- 100% dos testes existentes no backend e frontend devem continuar passando.

## Review Focus
1. Regex de idade não deve capturar anos históricos (ex: `2021 a 2025` ou `em 2023`).
2. Expressões como `entre 50 e 60 mulheres` (sem a palavra "anos") devem extrair `idade_min=50, idade_max=60`.
3. Expressões como `faixa 50-60` e `pessoas de 50-60 anos` devem extrair `idade_min=50, idade_max=60`.
4. Avisos não devem gerar múltiplos blocos de citação empilhados no markdown.
5. Hero KPI Card deve ser legível e estilizado tanto no tema claro quanto no escuro.

---

### Task 1: Refinamento Robusto do Regex de Idade e Faixa Etária

**Files:**
- Modify: `src/epidemai/analitico.py:90-115`
- Test: `tests/test_fallback_analitico.py`

**Interfaces:**
- Produces: `_extrair_slots_fechados(texto: str) -> tuple[Filtros, ...]` com suporte a todas as variações de faixa etária.

- [ ] **Step 1: Escrever testes para as novas variações de regex**
Adicionar em `tests/test_fallback_analitico.py`:
```python
def test_regex_faixa_etaria_variacoes_completas():
    from epidemai.analitico import _extrair_slots_fechados
    
    variacoes = [
        ("pessoas de 50-60 anos", 50, 60),
        ("entre 50 e 60 mulheres", 50, 60),
        ("na faixa dos 50 aos 60 anos", 50, 60),
        ("mulheres com 50-60 anos", 50, 60),
        ("faixa de 50 a 60", 50, 60),
    ]
    for frase, exp_min, exp_max in variacoes:
        filtros, _, _, _ = _extrair_slots_fechados(frase)
        assert filtros.idade_min == exp_min, f"Falha ao extrair min de '{frase}'"
        assert filtros.idade_max == exp_max, f"Falha ao extrair max de '{frase}'"
```

- [ ] **Step 2: Executar teste para verificar falha (RED)**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_fallback_analitico.py::test_regex_faixa_etaria_variacoes_completas -v`
Expected: FAIL (em `pessoas de 50-60 anos` ou `entre 50 e 60 mulheres`).

- [ ] **Step 3: Implementar regex refinado em `src/epidemai/analitico.py`**
Atualizar `m_idade_intervalo` com suporte a `\s+` (espaço vindo de hífen pós-normalização), `aos?`, e ausência opcional de "anos", validando `0 <= min <= 120 and 0 <= max <= 120 and min <= max`.

- [ ] **Step 4: Executar teste para verificar aprovação (GREEN)**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_fallback_analitico.py::test_regex_faixa_etaria_variacoes_completas -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 1**
```bash
git add src/epidemai/analitico.py tests/test_fallback_analitico.py
git commit -m "fix(analitico): regex robusto para variacoes de faixa etaria"
```

---

### Task 2: Unificação de Notas e Formatação de KPI Escalar no Backend

**Files:**
- Modify: `src/epidemai/analitico.py`
- Test: `tests/test_fallback_analitico.py`

**Interfaces:**
- Produces: `formatar_cartao_analitico` com bloco `<kpi-card>` para métricas pontuais e unificação de avisos e partes não suportadas em nota única.

- [ ] **Step 1: Escrever teste para o formato de KPI e nota unificada**
Adicionar em `tests/test_fallback_analitico.py`:
```python
def test_cartao_com_kpi_card_e_nota_unificada():
    from epidemai.analitico import processar_requisicao_analitica
    q = "Quais são taxa de letalidade entre a faixa 50-60 mulheres no bairro nova betânia? E qual percentagem dos vacinados dessa amostra?"
    res = processar_requisicao_analitica(q)
    card = res["resposta"]
    assert "<kpi-card>" in card
    assert "</kpi-card>" in card
    assert "27,27%" in card
    # Apenas um bloco de nota, sem empilhar avisos repetidos
    assert card.count("> **Nota:**") == 1
```

- [ ] **Step 2: Executar teste para verificar falha (RED)**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_fallback_analitico.py::test_cartao_com_kpi_card_e_nota_unificada -v`
Expected: FAIL (`<kpi-card>` not in card).

- [ ] **Step 3: Implementar formatação `<kpi-card>` e nota unificada em `analitico.py`**
- Em `formatar_cartao_analitico`, para resultados escalares (`serie is None`), gerar o bloco delimitado:
  ```markdown
  <kpi-card>
  {val_fmt}
  {rotulo_metrica}
  {detalhe}
  </kpi-card>
  ```
- Unificar avisos metodológicos e avisos de partes não respondidas em uma única nota `> **Nota:** ...` antes do rodapé de proveniência, evitando múltiplos blockquotes.

- [ ] **Step 4: Executar testes para verificar aprovação (GREEN)**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_fallback_analitico.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 2**
```bash
git add src/epidemai/analitico.py tests/test_fallback_analitico.py
git commit -m "feat(analitico): bloco kpi-card e notas unificadas para cartoes analiticos"
```

---

### Task 3: Renderizador de Hero KPI Stat Card e Callouts Compactos no Frontend

**Files:**
- Modify: `/home/alerrandro/Projects/PET-SRAG/SRAGFront/src/pages/chat/chatMarkdown.tsx`
- Test: `/home/alerrandro/Projects/PET-SRAG/SRAGFront/tests/unit/chatMarkdownRender.test.tsx`

**Interfaces:**
- Consumes: Texto markdown contendo blocos `<kpi-card>` e citações `>`.
- Produces: Elemento React estilizado com Hero Stat KPI Tile (valor em destaque, rótulo e detalhe) e callout com padding compacto.

- [ ] **Step 1: Escrever teste unitário para renderização do Hero KPI Stat Card**
Em `SRAGFront/tests/unit/chatMarkdownRender.test.tsx`:
```tsx
it('renderiza bloco <kpi-card> como componente Hero Stat Card com tipografia de destaque', () => {
  const texto = `<kpi-card>
27,27%
Letalidade (casos encerrados)
3 óbitos em 11 casos encerrados
</kpi-card>`;

  const html = renderToStaticMarkup(<MarkdownLeve texto={texto} />);
  expect(html).toContain('27,27%');
  expect(html).toContain('Letalidade (casos encerrados)');
  expect(html).toContain('3 óbitos em 11 casos encerrados');
  expect(html).toContain('text-3xl');
  expect(html).not.toContain('<kpi-card>');
});
```

- [ ] **Step 2: Executar teste para verificar falha (RED)**
Run: `cd ~/Projects/PET-SRAG/SRAGFront && npm test -- tests/unit/chatMarkdownRender.test.tsx --run`
Expected: FAIL (`<kpi-card>` não é reconhecido como bloco de KPI).

- [ ] **Step 3: Implementar bloco de KPI no `chatMarkdown.tsx`**
- Adicionar tipo no `Bloco`:
  ```ts
  | { tipo: 'kpi'; valor: string; rotulo: string; detalhe?: string }
  ```
- No parser `emBlocos`: reconhecer `<kpi-card>` até `</kpi-card>` e extrair valor, rótulo e detalhe.
- No componente `MarkdownLeve`: renderizar o card de KPI com container suave (`rounded-2xl border border-primary/20 bg-gradient-to-br from-primary/5 to-transparent p-4.5 my-3 shadow-sm`), valor em `text-3xl sm:text-4xl font-extrabold text-primary tracking-tight`, rótulo em `text-sm font-semibold text-black dark:text-white mt-1`, e detalhe em `text-xs text-body dark:text-bodydark mt-0.5`.
- Compactar o estilo do `blockquote` para evitar banners gigantes (`my-2 rounded-xl border-l-4 border-amber-500/70 bg-amber-500/5 px-3.5 py-2 text-[13px] leading-5 text-black/90 dark:bg-amber-500/10 dark:text-gray-100`).

- [ ] **Step 4: Executar testes de renderização (GREEN)**
Run: `cd ~/Projects/PET-SRAG/SRAGFront && npm test -- tests/unit/chatMarkdownRender.test.tsx --run`
Expected: PASS.

- [ ] **Step 5: Commit Task 3**
```bash
cd ~/Projects/PET-SRAG/SRAGFront
git add src/pages/chat/chatMarkdown.tsx tests/unit/chatMarkdownRender.test.tsx
git commit -m "feat(chat): componente hero kpi stat card e callouts compactos"
```

---

### Task 4: Verificação Ponta a Ponta

**Files:**
- Test: Full suites in both repositories.

- [ ] **Step 1: Rodar suíte completa do backend**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: Todos os testes passando (362+).

- [ ] **Step 2: Rodar suíte completa e build do frontend**
Run: `cd ~/Projects/PET-SRAG/SRAGFront && npm test -- --run && npm run build`
Expected: Todos os testes passando (46+) e build de produção com sucesso.
