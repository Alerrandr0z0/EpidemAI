# Design: Gestão Híbrida de Contexto Conversacional (Hybrid Gated Context Engine)

**Data:** 2026-10-30  
**Status:** Proposto  
**Alvo:** EpidemAI (`src/epidemai/estado_conversacional.py`, `src/epidemai/pipeline.py`, `src/epidemai/llm_client.py`)

---

## 1. Contexto e o Porquê

O EpidemAI opera como um assistente híbrido de saúde pública com duas rotas principais:
1. **Analítica (DADOS):** consultas tabulares/SQL sobre o snapshot SIVEP-Gripe de Mossoró (via `QuerySpec`).
2. **Normativa (DOCUMENTAL):** RAG sobre os Guias de Vigilância em Saúde do Ministério da Saúde.

### Problemas Observados em Produção
1. **Mímica de Estilo em Modelo Pequeno (*In-Context Few-Shot Mimicry*):**
   O modelo local é o `gemma-4-E2B` (~2.6B parâmetros rodando em CPU). Em uma conversa com turnos analíticos prévios (onde as respostas do assistente são cartões telegráficos ou tabelas enxutas), o modelo trata essas mensagens anteriores como exemplos implícitos de estilo. Quando o usuário faz uma pergunta documental como *"Quais critérios definem a notificação de SRAG no Sivep-Gripe?"*, o modelo comprime a síntese para ~400–600 caracteres, omitindo critérios essenciais (como surtos de SG e evolução grave), mesmo quando todos os trechos normativos foram perfeitamente recuperados. Testes controlados demonstraram que ao remover as respostas do assistente do histórico, a síntese do mesmo modelo salta para 818–1102 caracteres, cobrindo todos os 4 critérios normativos.
2. **Falha Silenciosa de Retrieval em Follow-ups Documentais (*Lost in Translation*):**
   O pipeline documental (`pipeline.recuperar`) pesquisa estritamente a string da pergunta atual. Se o usuário estiver discutindo SRAG e fizer uma pergunta de acompanhamento elíptica como *"E quando coletar?"*, a busca lexical (BM25) e densa (Bekko) não encontra a palavra "SRAG" ou "gripe" e recupera trechos de **febre maculosa, leptospirose e rubéola**.
3. **Assimetria Estrutural:**
   Enquanto a rota analítica possui um Dialogue State Tracking (DST) rigoroso (`estado_conversacional.py`) que filtra apenas `role == "user"`, extrai slots e monta o `QuerySpec` sem poluição textual, a rota documental apenas despeja até 6 mensagens cruas (`user` e `assistant`) no prompt do LLM.

---

## 2. Objetivos

- **Preservar a completude da síntese documental:** Garantir que o `gemma-4-E2B` gere respostas completas e normativamente fiéis aos guias mesmo quando a pergunta documental suceder múltiplos turnos analíticos enxutos.
- **Cura de Follow-ups Documentais:** Garantir que perguntas elípticas ou de acompanhamento nos guias (*"E quando coletar?"*, *"Quais os sintomas?"*) recuperem os trechos corretos do agravo em foco.
- **Zero Sobrecarga de Latência:** Manter o tempo de pré-busca em **< 5 ms** no hardware local em CPU, descartando chamadas generativas prévias de reescrita via LLM.
- **Preservação de Determinismo e Auditabilidade:** A ancoragem de busca e a higienização de prompt devem ser baseadas em regras explícitas, auditáveis e sem risco de alucinação de vocabulário.
- **100% de Compatibilidade:** Manter verdes todos os 470 testes existentes, sem alteração de contrato HTTP nas rotas `/perguntar` e `/perguntar-stream`.

---

## 3. Não-Objetivos

- Não implementar reescrita generativa de perguntas via LLM (rejeitada por sobrecarga inaceitável de CPU de 4–9 segundos e risco de substituição lexical).
- Não alterar os critérios de validação do `CitationGuard` ou a taxonomia de selos (`DOCUMENTAL`, `DADOS`, `SEM_RESPOSTA`).
- Não reescrever o motor analítico de `QuerySpec` (já estabilizado e coberto na v1.0.0).
- Não tornar o backend dependente de sessão persistente em banco ou memória de processo: o estado conversacional continua sendo reconstruído deterministicamente a partir da lista de mensagens recebida na requisição HTTP.

---

## 4. Anti-Objetivos (O que tornaria o projeto um fracasso)

- Adicionar mais de 10 ms de latência antes do retrieval.
- Fazer o sistema perder a capacidade de responder a trocas legítimas de agravo (ex.: se o usuário estava falando de SRAG e perguntar *"E na dengue?"*, o sistema NÃO pode continuar preso em SRAG).
- Quebrar qualquer um dos 30 testes-ouro analíticos ou dos testes do roteador.

---

## 5. Abordagens Consideradas e Trade-offs

### Abordagem A: Poda Reativa de Prompt
- **Mecanismo:** Apenas filtrar mensagens anteriores do assistente na rota documental em `montar_mensagens()`.
- **Veredito:** Insuficiente. Resolve o sintoma da mímica de estilo, mas não resolve o erro de recuperação nas perguntas elípticas documentais (*"E quando coletar?"* continua trazendo leptospirose).

### Abordagem B: Reescrita de Consulta via LLM (Padrão LangChain / RAG Genérico)
- **Mecanismo:** Invocar o LLM local para reformular a pergunta em uma "standalone question" antes do retrieval.
- **Veredito:** Rejeitada. Custa de 4 a 9 segundos a mais por pergunta em CPU, consome o orçamento de atenção do dispositivo e introduz o risco de o LLM trocar termos técnicos controlados por sinônimos que não existem no índice de busca.

### Abordagem C: Hybrid Gated Context Engine (Escolhida)
- **Mecanismo:**
  1. Extensão do DST determinístico (`estado_conversacional.py`) para rastrear também o **agravo ativo** da conversa.
  2. Gated Retrieval: ancoragem determinística de perguntas elípticas documentais com o agravo ativo (0 ms de overhead).
  3. Injeção Seletiva de Histórico: expurgo de cartões analíticos do assistente no prompt de síntese documental para eliminar a mímica de brevidade.
- **Veredito:** Escolhida. Combina tempo de resposta instantâneo, correção de recuperação e proteção contra distorção de estilo.

---

## 6. Arquitetura Detalhada e Componentes

### 6.1. Rastreamento Determinístico de Tópico Epidemiológico Ativo (`estado_conversacional.py`)

O módulo `estado_conversacional.py` passa a rastrear o `agravo` ativo da conversa:
- **Catálogo de Agravos Conhecidos e Granularidade de Patógenos:**
  - O rastreador preserva a **entidade específica do patógeno** quando o usuário a cita explicitamente no diálogo (ex.: `"COVID-19"`, `"Influenza"`, `"Dengue"`, `"Chikungunya"`, `"Leptospirose"`). Como os guias possuem capítulos dedicados a cada agravo, ancorar na entidade específica garante que follow-ups como *"E quando coletar?"* recuperem o protocolo laboratorial exato do patógeno em discussão.
  - Caso o usuário deseje uma visão agregada ou ampla de todos os vírus, ele o fará explicitamente (*"Quais os agentes de SRAG?"*, *"Na síndrome respiratória em geral"*).
  - Na ausência de menção a patógeno específico ou agravo no histórico, o padrão é o termo guarda-chuva `"SRAG"`.
- **Função `extrair_topico_ativo(historico: list[dict]) -> str`:**
  - Analisa as mensagens de usuário (`role == "user"`) do histórico em ordem cronológica (mais antigas para mais recentes).
  - Se uma pergunta de usuário mencionar explicitamente um agravo (ex.: *"na dengue"*, *"leptospirose"*, *"covid"*), o agravo ativo é atualizado para a entidade correspondente.
  - **Precedência de Múltiplos Agravos:** Em perguntas comparativas (ex.: *"diferença entre dengue e leptospirose"*), adota-se o último agravo mencionado ou preserva-se a entidade anterior se houver ambiguidade.
  - Se nenhuma menção for encontrada no histórico, o padrão é `"SRAG"` (o domínio central da aplicação).
- **Proteção Cross-Route:** Se o tópico ativo for um agravo não coberto pela base analítica local (ex.: `"Dengue"`), perguntas analíticas subsequentes sem menção explícita a agravo são barradas pelo roteador como fora de escopo do snapshot SIVEP-Gripe, evitando responder números de SRAG para perguntas situadas em dengue.

### 6.2. Gated Retrieval e Ancoragem Documental (`pipeline.py`)

Antes de submeter a consulta ao motor híbrido (BM25 + Bekko):
- **Detecção de Dependência Conversacional / Elipse:**
  A função `_eh_pergunta_dependente(pergunta: str, historico: list[dict] | None) -> bool`:
  - Se `historico` for vazio ou inexistente: retorna `False` imediatamente (a primeira mensagem é sempre tratada como autônoma).
  - Se a pergunta coincidir com `_PADROES_CONCEITUAIS` de `roteador.py` (*"o que é letalidade"*, *"como calcular taxa de ataque"*): retorna `False` (perguntas conceituais/metodológicas nunca são ancoradas em agravo específico).
  - É classificada como dependente se:
    1. Iniciar por conectivos de continuidade (*r"^e (quando|como|onde|qual|quais|quanto|na|no|em|o|a|os|as)\b"*).
    2. Contiver anáforas ou pronomes dependentes sem substantivo núcleo (*"dele", "deste", "disso", "nesse caso"*).
    3. For uma consulta clínica curta (<= 5 palavras) sem menção a nenhum agravo do catálogo (ex.: *"Quais os sintomas?"*, *"Quando coletar amostras?"*).
- **Ancoragem da Consulta e Escopo de Aplicação:**
  - Se for autônoma: busca a string original diretamente.
  - Se for dependente: a busca híbrida (BM25 + Bekko) pesquisa `f"{pergunta} {topico_ativo}"`.
  - **Escopo restrito ao retrieval:** A ancoragem é aplicada exclusivamente à string de busca do motor híbrido. O texto do usuário exibido na interface e no prompt `montar_mensagens()` permanece verbatim (`"Pergunta: {pergunta}"`), pois o contexto recuperado já contém os títulos e cabeçalhos normativos suficientes para orientar o LLM. No endpoint `/buscar`, o payload mantém `"pergunta": pergunta` e adiciona `"pergunta_ancorada": str | None` para auditoria.
  - **Latência:** Computação por regex em memória (< 0,5 ms).

### 6.3. Injeção Seletiva de Contexto no Prompt de Síntese (`llm_client.py`)

A função `montar_mensagens()` passa a receber o modo ou a higienizar o histórico contra poluição de dados:
- **Identificação de Mensagens Poluidoras de Dados:**
  Uma mensagem do assistente é classificada como `analitica_estruturada` se:
  - Contiver marcadores típicos de saída do motor analítico (`"Vigilância Epidemiológica · Mossoró"`, tabelas Markdown com colunas de métricas, `"SIVEP-Gripe Mossoró (snapshot"`, ou blocos de KPI).
- **Tratamento no Modo Documental:**
  - Para a síntese documental, mensagens anteriores do assistente classificadas como analíticas têm seu corpo omitido (ou substituído por marcador neutro simplificado `"[Resultado da consulta analítica sobre dados locais]"`), preservando as perguntas originais do usuário.
  - Mensagens documentais genuínas anteriores do assistente são mantidas.
  - Dessa forma, o `gemma-4-E2B` não encontra tabelas ou KPIs telegráficos que o induzam a resumir artificialmente as diretrizes dos guias.

---

## 7. Casos de Teste e Validação

1. **Teste de Estado (DST de Agravo):**
   - Histórico vazio $\rightarrow$ agravo ativo: `"SRAG"`.
   - Histórico com *"Quantos casos de dengue?"* $\rightarrow$ agravo ativo: `"Dengue"`.
   - Histórico com *"Casos de SRAG em 2024?"* seguido de *"E na dengue?"* $\rightarrow$ agravo ativo atualizado para `"Dengue"`.
2. **Teste de Gated Retrieval (Ancoragem):**
   - Pergunta *"Quais critérios definem a notificação de SRAG?"* $\rightarrow$ consulta inalterada.
   - Pergunta *"E quando coletar?"* com tópico ativo `"SRAG"` $\rightarrow$ recupera chunks da seção de coleta de SRAG/influenza (chunk 126), descartando leptospirose/maculosa.
3. **Teste de Injeção Seletiva de Prompt:**
   - Histórico contendo 4 pares de perguntas e respostas com cartões analíticos:
     - `montar_mensagens()` para pergunta documental não embute as tabelas/cartões analíticos.
     - A resposta gerada pelo modelo local cobre todos os 4 critérios normativos do chunk 484.
4. **Regressão Global:**
   - Execução integral de `pytest tests/` (470 testes) mantendo 100% de sucesso.
   - Execução dos 30 testes-ouro analíticos (`test_consulta_dados.py`) inalterados.

---

## 8. O que fica a cargo do construtor (implementador)

- Nomes internos exatos de funções utilitárias em `estado_conversacional.py` e `pipeline.py`.
- Formato exato do marcador ou estratégia de omissão de turnos analíticos em `llm_client.py` (ex.: remover o turno `assistant` analítico mantendo o turno `user`, ou substituir por resumo semiótico neutro).
- Adição dos novos testes em arquivos dedicados ou existentes (`test_estado_conversacional.py`, `test_pipeline.py`, `test_llm_client.py`).
