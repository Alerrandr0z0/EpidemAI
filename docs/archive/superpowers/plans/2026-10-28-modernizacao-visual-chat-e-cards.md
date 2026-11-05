# Modernização Visual do Chat e dos Cartões Analíticos

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Transformar a apresentação dos dados analíticos e a interface completa do chat do EpidemAI/SRAG em um design executivo, moderno e de alta legibilidade, suportando renderização nativa de tabelas, callouts, KPIs em destaque e balões conversacionais refinados.

**Architecture:** 
1. No backend (`agente-contextual`/`analitico.py`), refatorar `formatar_cartao_analitico` e `_gerar_fallback_determinista` para produzir Markdown executivo limpo, sem poluição de emojis desnecessários ou despejo de listas cruas de fatos, com números formatados em padrão brasileiro e notas discretas.
2. No frontend (`SRAGFront`), expandir `chatMarkdown.tsx` para renderizar nativamente tabelas Markdown (`| col |`), linhas divisórias (`---`) e callouts estilizados (`>`).
3. Modernizar a tela de chat (`Chat.tsx`) com nova hierarquia visual: balões de mensagem redesenhados, empty state com chips categorizados, input dock flutuante e selos epistêmicos refinados.

**Tech Stack:** Python 3.12 (FastAPI, pytest), TypeScript, React 18, Tailwind CSS, Vite, Vitest.

**Spec:** N/A (Modernização visual direta solicitada pelo usuário no canal de desenvolvimento).

## Global Constraints
- Nenhuma alteração pode quebrar a verificação de integridade do `ClaimsGuard` nem o contrato dos selos (`DADO`, `DADO_PARCIAL`, `DOCUMENTAL`, etc.).
- O deploy do frontend continua offline: nenhuma dependência npm externa nova deve ser instalada; todo o parsing e estilização são feitos com React puro e Tailwind CSS existente no projeto.
- Todos os testes de unidade e integração existentes no backend (361 testes) e no frontend (42 testes) devem continuar passando 100%.

## Review Focus
1. Renderização de tabelas com células contendo formatações inline (negrito, links, citações `[Fonte N]`).
2. Comportamento responsivo de tabelas largas em telas menores (scroll horizontal sem quebrar a bolha do chat).
3. Streaming em tempo real: o markdown em streaming não pode gerar tags HTML quebradas enquanto linhas parciais chegam.
4. Paridade estrita entre valores numéricos do `FactPack` e texto gerado no fallback determinístico.
5. Suporte a tema claro e escuro (light/dark mode) em todos os novos componentes e tabelas.

---

### Task 1: Refatoração Executiva do Cartão Analítico e Síntese (Backend)

**Files:**
- Modify: `src/epidemai/analitico.py`
- Test: `tests/test_api_analitico.py`, `tests/test_fallback_analitico.py`

**Interfaces:**
- Produces: `formatar_cartao_analitico(resultado: dict[str, Any]) -> str` com saída limpa em Markdown executivo.
- Produces: `_gerar_fallback_determinista(fact_pack: FactPack, resultado: dict[str, Any]) -> str` sem listagem crua de entidades/fatos.

- [ ] **Step 1: Escrever testes para o novo formato executivo de cartão e fallback**
Atualizar `tests/test_fallback_analitico.py` e adicionar asserções para o formato limpo (sem `### 📊`, com KPI claro e proveniência compacta).

- [ ] **Step 2: Executar testes para confirmar falha/requisito**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/test_fallback_analitico.py -v`
Expected: Ajustes necessários identificados.

- [ ] **Step 3: Implementar novo design executivo em `analitico.py`**
- Substituir o cabeçalho ruidoso `### 📊 Vigilância Epidemiológica de SRAG — Mossoró/RN` por cabeçalho tipográfico sóbrio `### Vigilância Epidemiológica · Mossoró/RN`.
- No bloco escalar: formatar taxa como KPI em destaque de linha única ou bloco conciso:
  `> **{valor}%** — {rotulo_metrica} ({num} óbitos em {den} casos encerrados)`
- Compactar notas metodológicas e rodapé técnico sem poluição visual.
- Garantir que a síntese de fallback para múltiplos resultados gere prosa coesa e fluida em vez de linhas soltas.

- [ ] **Step 4: Executar suíte de testes do backend**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 361/361 testes passando.

- [ ] **Step 5: Commit backend**
```bash
git add src/epidemai/analitico.py tests/
git commit -m "style(analitico): formato executivo limpo para cartoes analiticos e sintese"
```

---

### Task 2: Renderização Nativa de Tabelas, Divisores e Callouts em `chatMarkdown.tsx` (Frontend)

**Files:**
- Modify: `/home/alerrandro/Projects/PET-SRAG/SRAGFront/src/pages/chat/chatMarkdown.tsx`
- Test: `/home/alerrandro/Projects/PET-SRAG/SRAGFront/tests/unit/chatMarkdownRender.test.tsx`

**Interfaces:**
- Consumes: Markdown strings do backend contendo pipes `| col1 | col2 |`, divisores `---`, e citações `> texto`.
- Produces: Elementos React com tags `<table>`, `<thead>`, `<tbody>`, `<hr>`, e `<blockquote>` estilizados via Tailwind.

- [ ] **Step 1: Escrever testes unitários para renderização de tabelas e divisores**
Adicionar testes em `chatMarkdownRender.test.tsx` verificando que texto com tabela markdown é convertido em `<table>` com cabeçalho e linhas, e `---` vira divisor.

- [ ] **Step 2: Rodar testes para verificar falha**
Run: `cd ~/Projects/PET-SRAG/SRAGFront && npm test -- tests/unit/chatMarkdownRender.test.tsx --run`
Expected: FAIL (tabela e divisor ainda não são tipos de bloco).

- [ ] **Step 3: Implementar suporte a tabela e divisor em `chatMarkdown.tsx`**
- Adicionar tipos no `Bloco`:
  ```ts
  | { tipo: 'tabela'; cabecalho: string[]; linhas: string[][] }
  | { tipo: 'divisor' }
  ```
- Atualizar o analisador `emBlocos` para agrupar linhas contínuas iniciadas/terminadas com `|` (ignorando linha separadora com hífens e dois-pontos).
- Implementar componente `Tabela` com overflow-x-auto, bordas sutis (`border border-stroke dark:border-strokedark`), padding elegante, cabeçalho sutil (`bg-gray-100/70 dark:bg-meta-4/40`), e suporte inline completo (`comInline` nas células para negrito, códigos e chips de fonte).
- Implementar componente `Callout` para `citacao` com ícone suave e borda esquerda refinada.
- Renderizar `divisor` como `<hr className="my-4 border-stroke/60 dark:border-strokedark/60" />`.

- [ ] **Step 4: Executar testes de renderização**
Run: `cd ~/Projects/PET-SRAG/SRAGFront && npm test -- tests/unit/chatMarkdownRender.test.tsx --run`
Expected: PASS.

- [ ] **Step 5: Commit frontend Task 2**
```bash
cd ~/Projects/PET-SRAG/SRAGFront
git add src/pages/chat/chatMarkdown.tsx tests/unit/chatMarkdownRender.test.tsx
git commit -m "feat(chat): renderizador de tabelas markdown, divisores e callouts"
```

---

### Task 3: Redesign e Modernização Completa da Interface do Chat em `Chat.tsx` (Frontend)

**Files:**
- Modify: `/home/alerrandro/Projects/PET-SRAG/SRAGFront/src/pages/Chat.tsx`

**Interfaces:**
- Produces: Interface de chat modernizada, responsiva e esteticamente refinada.

- [ ] **Step 1: Redesenhar balões de mensagem e avatares**
- Avatar do assistente: ícone estilizado moderno com gradiente sutil de vigilância (`bg-gradient-to-tr from-primary to-primary/80` com badge SVG ou monograma elegante).
- Bolha do usuário: cantos arredondados modernos (`rounded-3xl rounded-br-lg`), sombra suave, fundo com contraste sutil e tipografia relaxada.
- Bolha do assistente: estrutura aberta e arejada, sem caixas sufocantes, alinhamento visual perfeito com o avatar.
- Selos epistêmicos (`DADO`, `DOCUMENTAL`, `PARCIAL`, `WEB`): bordas sutis (`ring-1 ring-inset`), pontos luminosos (glow) e tipografia minúscula elegante.

- [ ] **Step 2: Redesenhar o Estado Inicial (Empty State)**
- Apresentação acolhedora com ícone elegante de vigilância epidemiológica.
- Chips de sugestão organizados por intenção com categorias sutis (ex: *Casos*, *Taxas*, *Etiologia*, *Guias Clínicos*), com efeitos de hover suaves e ícones discretos.

- [ ] **Step 3: Redesenhar a Barra de Entrada (Input Dock)**
- Dock de digitação flutuante moderno com `backdrop-blur`, cantos bem arredondados (`rounded-2xl` a `rounded-3xl`), sombra sutil e anel de foco refinado.
- Botão de anexos/web mais elegante com ícones SVG modernos em vez de caracteres literais soltos `+` e `×`.
- Botão de envio com transição suave, estado disabled translúcido e animação sutil no envio.
- Botão "ir para o fim" flutuante estilizado como pílula moderna com sombra suave.

- [ ] **Step 4: Executar testes e build de validação no frontend**
Run: `cd ~/Projects/PET-SRAG/SRAGFront && npm test -- --run && npm run build`
Expected: Todos os testes passando e build concluído sem erros.

- [ ] **Step 5: Commit frontend Task 3**
```bash
cd ~/Projects/PET-SRAG/SRAGFront
git add src/pages/Chat.tsx
git commit -m "style(chat): modernizacao visual dos baloes, input dock e empty state"
```

---

### Task 4: Verificação Ponta a Ponta e Integração

**Files:**
- Review: `src/epidemai/analitico.py`
- Review: `/home/alerrandro/Projects/PET-SRAG/SRAGFront/src/pages/Chat.tsx`
- Review: `/home/alerrandro/Projects/PET-SRAG/SRAGFront/src/pages/chat/chatMarkdown.tsx`

- [ ] **Step 1: Testar resposta analítica do backend simulando payload real**
Testar a saída Markdown com perguntas reais (escalar e série) garantindo estética executiva e aderência do ClaimsGuard.

- [ ] **Step 2: Rodar suíte completa do backend**
Run: `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
Expected: 361 passed.

- [ ] **Step 3: Rodar suíte completa do frontend**
Run: `cd ~/Projects/PET-SRAG/SRAGFront && npm test -- --run`
Expected: Todos os testes de unidade passando.
