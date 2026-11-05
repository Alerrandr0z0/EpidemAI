# Design Doc: Hero KPI Stat Card e Refinamento do Extrator de Faixa Etária

**Data:** 2026-10-28  
**Status:** Aprovado para implementação  
**Autor:** Antigravity & User  

---

## 1. Contexto e Motivação
Na interface do assistente EpidemAI / SRAG, o output analítico apresentava três problemas de usabilidade e estética identificados visualmente:
1. Métricas pontuais/escalares (ex: letalidade de uma coorte) eram exibidas dentro de uma tabela Markdown com apenas uma linha (`NOVA BETANIA | 21.57`), gerando sensação de vazio e desproporção.
2. Avisos metodológicos (snapshot defasado, denominador reduzido) e pendências da pergunta (partes não suportadas, como vacina) eram emitidos em blocos `>` separados, resultando em múltiplos banners volumosos empilhados.
3. Expressões de idade sem o conectivo literal ou sem a palavra "anos" (ex: `pessoas de 50-60 anos`, `entre 50 e 60 mulheres`, `na faixa dos 50 aos 60`) podiam escapar da captura numérica de slots.

---

## 2. Objetivos e Não-Objetivos

### Objetivos:
- **Refinamento do Regex:** Capturar com precisão qualquer variação de faixa etária (hifenizada, descritiva, com `aos`, `dos`, ou apenas espaço após `_norm`), com validação de idade humana plausível (`0 <= idade <= 120`).
- **Hero KPI Card:** Apresentar métricas escalares com destaque visual moderno (número grande, tipografia nítida, rótulo e detalhe de numerador/denominador em bloco estruturado).
- **Avisos Unificados e Compactos:** Agrupar observações metodológicas e partes não suportadas em notas compactas de rodapé no cartão, evitando banners gigantes empilhados.
- **Tabelas Exclusivas para Séries:** Garantir que tabelas apareçam apenas quando houver distribuição com duas ou mais linhas.

### Não-Objetivos:
- Alterar o contrato da API (`ResultadoConsulta` ou schema SSE).
- Instalar dependências externas no frontend (manter React puro e Tailwind CSS).

---

## 3. Abordagens Consideradas
- **Abordagem A (Escolhida): Hero KPI Stat Card + Avisos Unificados.**
  Formatação estruturada no backend com bloco de KPI executivo e renderização nativa de componente de métrica no `chatMarkdown.tsx`. Avisos compactados.
- **Abordagem B: Markdown Editorial Minimalista.**
  Apenas reduzir paddings CSS sem componente de KPI. Descartada por não resolver o problema de hierarquia visual e destaque do número principal.

---

## 4. Arquitetura da Solução

### 4.1. Backend (`src/epidemai/analitico.py`)
1. **Regex de Faixa Etária:**
   ```python
   m_idade_intervalo = re.search(
       r"(?:\b(?:faixa(?:\s+etaria)?|idade)\s+(?:de\s+|dos?\s+)?(\d{1,3})\s*(?:a|ate|e|\s+|aos?)\s*(\d{1,3})\b"
       r"|\b(?:entre|de)\s+(\d{1,3})\s*(?:a|ate|e|\s+|aos?)\s*(\d{1,3})(?:\s+anos?)?\b"
       r"|\b(\d{1,3})\s*(?:a|\s+)\s*(\d{1,3})\s+anos?\b)",
       t,
   )
   ```
   Validação: `0 <= min_idade <= 120 and 0 <= max_idade <= 120 and min_idade <= max_idade`.

2. **Formatação Escalar em Bloco KPI:**
   O cartão escalar formata o valor principal como destaque estruturado:
   ```markdown
   ### Vigilância Epidemiológica · Mossoró/RN

   *Recorte: Nova Betânia · Feminino · 50 a 60 anos*

   <kpi-card>
   **27,27%**
   Letalidade (casos encerrados)
   3 óbitos em 11 casos encerrados
   </kpi-card>
   ```
   *Nota: O formato é retrocompatível com visualizadores de Markdown comum (onde `<kpi-card>` renderiza os textos internos).*

3. **Avisos e Notas Unificadas:**
   Agrupa snapshot e partes não suportadas em uma única nota discreta no cartão:
   ```markdown
   > **Nota:** Snapshot até Jan/2026. Consulta sobre **vacina** não disponível no catálogo analítico v0.1.
   ```

### 4.2. Frontend (`SRAGFront` - `src/pages/chat/chatMarkdown.tsx`)
1. **Componente de KPI:**
   Renderiza blocos de métricas com destaque:
   - Valor em `text-3xl font-extrabold text-primary`.
   - Rótulo em `text-sm font-semibold text-black dark:text-white`.
   - Detalhe em `text-xs text-body dark:text-bodydark`.
   - Fundo suave `bg-primary/5 border border-primary/20 rounded-2xl p-4`.
2. **Callout Compacto:**
   Padding refinado e ícone suave para citações `>`.
