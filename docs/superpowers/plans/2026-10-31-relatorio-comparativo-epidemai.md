# Relatório Comparativo EpidemAI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produzir um relatório técnico comparativo em PDF (compilado via XeLaTeX) detalhando a evolução do EpidemAI entre 18/10/2026 e 31/10/2026, confrontando arquitetura, configurações, medições de desempenho e a resolução de cada um dos 6 gargalos diagnosticados no documento inicial.

**Architecture:** Documento estruturado em XeLaTeX baseado na identidade visual sóbria do `RELATORIO_ANTES.pdf` (tipografia Latin Modern, tabelas `booktabs`, espaçamento compacto de 3 páginas). Geração direta dos artefatos em `/tmp`.

**Tech Stack:** XeLaTeX, TeX Live 2026 (`xdvipdfmx`, `booktabs`, `geometry`, `microtype`, `tabularx`).

**Spec:** Baseado em `/home/alerrandro/Downloads/RELATORIO_ANTES.pdf` e nas medições registradas em `docs/PENDENCIAS.md` (§62) e no código-fonte atual de `src/epidemai/`.

## Global Constraints
- Gerar os arquivos finais em `/tmp/relatorio_epidemai_comparativo.tex` e `/tmp/relatorio_epidemai_comparativo.pdf`.
- Respeitar estritamente os dados medidos no repositório (sem inventar números de benchmark).
- Manter o mesmo tom técnico rigoroso, conciso e honesto do relatório anterior.

---

### Task 1: Redigir o documento XeLaTeX do relatório comparativo

**Files:**
- Create: `/tmp/relatorio_epidemai_comparativo.tex`

- [ ] **Step 1: Escrever o arquivo LaTeX estruturado em `/tmp/relatorio_epidemai_comparativo.tex`**
  - Seção 1: O que o sistema faz (Antes: RAG documental puro; Depois: Híbrido Documental + Analítico SRAG/SG DuckDB).
  - Seção 2: Como uma pergunta é atendida (Dois pipelines com roteador semântico de intenções).
  - Seção 3: Como está configurado (Quadro comparativo lado a lado).
  - Seção 4: Comportamento medido (Tabela de latências, TTFT, tempo total e cauda longa).
  - Seção 5: Onde o tempo se gasta agora (Nova partição de prefill, decode e overhead).
  - Seção 6: Resolução sistemática dos 6 pontos de atenção do relatório de 18/10.

- [ ] **Step 2: Verificar a sintaxe e caracteres especiais do LaTeX (aspas, acentos, underscores, fórmulas)**

---

### Task 2: Compilar e validar a geração do PDF

**Files:**
- Output: `/tmp/relatorio_epidemai_comparativo.pdf`

- [ ] **Step 1: Compilar com `xelatex -interaction=nonstopmode -output-directory=/tmp /tmp/relatorio_epidemai_comparativo.tex`**
- [ ] **Step 2: Verificar se a saída gerou o PDF sem erros de estouro ou compilação quebrada**
- [ ] **Step 3: Inspecionar o número de páginas e layout visual usando pdftotext/pdfinfo ou renderização de imagem**

---

### Task 3: Validação de fidelidade e entrega

- [ ] **Step 1: Conferir correspondência com as 29 perguntas de teste do holdout e métricas de fidelidade (28/28 byte-idênticas)**
- [ ] **Step 2: Apresentar o resumo executivo e a localização do PDF compilado para o usuário**
