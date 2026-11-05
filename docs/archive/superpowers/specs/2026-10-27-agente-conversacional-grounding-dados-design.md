# Design Document: Agente Conversacional de Dados Epidemiológicos com Memória de Filtros e Síntese Fundamentada

**Data:** 2026-10-27  
**Status:** Aprovado pós-revisão  
**Autor:** Antigravity / EpidemAI  
**Localização:** `docs/superpowers/specs/2026-10-27-agente-conversacional-grounding-dados-design.md`

---

## 1. Contexto e Motivação (The Why)

A Fatia 2 garantiu cálculo exato e determinístico via SQLite para indicadores de SRAG de Mossoró com proveniência criptográfica. Contudo, ao desacoplar totalmente o LLM e substituir a resposta por um template Markdown estático em Python, gerou-se um efeito colateral grave: **rigidez e amnésia conversacional**.

Em um diálogo real:
- **Turno 1**: O usuário pergunta: *"Taxa de letalidade dos homens com 22 anos em alto do sumare? E qual percentagem de vacinação deste grupo?"*
  - O sistema calcula e exibe o cartão: 0 casos, 0 óbitos.
- **Turno 2**: O usuário reage naturalmente com espanto ou dúvida de continuidade: *"Em todos os anos não há nenhum caso??"*
  - O sistema esqueceu tudo o que foi falado no turno anterior. Avaliou a frase no vácuo, perdeu o bairro (Alto do Sumaré), o sexo (M) e a idade (22), e cuspiu um cartão genérico de `Total apurado: 2.445 casos` (o total histórico do município inteiro).

A solução definitiva consiste em transformar a camada de dados em um **Agente Conversacional Baseado em Fatos**:
1. **Memória de Filtros Ativos (Context Inheritance)**: Preserva e mescla o recorte demográfico/territorial entre turnos de conversa.
2. **Cálculo Determinístico Seguro**: O SQL e o compilador continuam 100% matemáticos e blindados contra injeção e alucinação.
3. **Decisão de Produto sobre $k$-Anonimato no Chat**: No canal conversacional, a supressão territorial de $k < 5$ é desativada por padrão para não poluir o diálogo com dados em branco nem ocultar recortes específicos solicitados pelo usuário (o painel analítico mantém $k=5$ para agregações públicas). Células com contagem pequena recebem aviso informativo `célula pequena (n < 5)` sem esconder o número.
4. **Síntese Conversacional Fundamentada (Grounded Synthesis)**: O LLM local gera uma resposta explicativa natural baseada estritamente em um pacote de claims tipadas apuradas pelo SQLite.
5. **Streaming Estruturado em Duas Fases**: O cartão determinístico sai imediatamente (TTFT instantâneo); a síntese explicativa chega logo após, validada pelo guard de claims.

---

## 2. Objetivos, Não-Objetivos e Anti-Objetivos

### Objetivos (Goals)
1. **Herança Conversacional de Filtros (Context Inheritance)**:
   - Identificar quando uma pergunta é de continuidade/elipse (*"Em todos os anos não há nenhum caso?"*, *"E mulheres?"*, *"E no Centro?"*).
   - Mesclar os novos filtros com os filtros ativos do turno analítico anterior via replay determinístico server-side.
2. **Pacote de Fatos e Claims Tipadas (Fact Pack)**:
   - Estruturar os dados calculados pelo SQLite em um conjunto explícito de claims: `(entidade, metrica, valor, periodo)`.
   - Distinguir confiavelmente "zero registros comprovados" de "campos não informados/inválidos".
3. **Síntese Natural com Guard de Claims**:
   - Redigir resposta conversacional ancorada estritamente nas claims.
   - Guard analítico valida correspondência exata de fatos e entidades, canonicaliza formatos numéricos (ex: `2.445` == `2445`) e descarta a geração antes de enviar se houver discrepância, acionando o fallback determinístico.
4. **Preservação e Auditabilidade**:
   - O cartão tabular/metodológico determinístico e a proveniência criptográfica continuam sendo emitidos na íntegra.

### Não-Objetivos (Non-Goals)
- O LLM não gera SQL nem executa cálculos.
- Não introduzir estado mutável em memória ou sessão no servidor: a herança é inferida unicamente do histórico recebido (`req.historico`).

### Anti-Objetivos (Anti-Goals)
- Nunca inventar números ou atribuir contagens a entidades/idades erradas.
- Não responder perguntas de confirmação (*"Não tem nenhum caso mesmo?"*) com o total geral da cidade.
- Não travar o primeiro token do chat aguardando o prefill do LLM: o cartão determinístico tem prioridade de entrega imediata.

---

## 3. Arquitetura da Solução

```
[ Usuário: "Em todos os anos não há nenhum caso??" ] + [ req.historico ]
                               │
                               ▼
            1. Rastreador de Estado e Resolvedor com Histórico
               - Analisa histórico de mensagens do usuário.
               - Detecta elipse / pergunta de continuidade.
               - Replay e merge determinístico de filtros:
                 { bairros: ["ALTO DO SUMARE"], sexo: "M", idade_anos: 22, anos_epi: [] }
                               │
                               ▼
            2. Compilador e Execução SQLite Segura (Sem Supressão no Chat)
               - Executa query principal: 0 casos confirmados no recorte
               - Executa enriquecimento de vizinhos na mesma coorte (bairro + sexo):
                 Homens de 18 anos: 1 | Homens de 25 anos: 1 | Homens de 26 anos: 2
               - Total geral de homens no bairro: 75
               - Período apurado: sintomas 2021-01-01 a 2025-12-19 (notificação até 2026-01-06)
                               │
                               ▼
            3. Montagem do Fact Pack e Claims Tipadas
               Claims:
                 - (homens de 22 anos no Alto do Sumaré, casos_notificados, 0, 2021-2025)
                 - (homens de 18 anos no Alto do Sumaré, casos_notificados, 1, 2021-2025)
                 - (homens de 25 anos no Alto do Sumaré, casos_notificados, 1, 2021-2025)
                 - (homens de 26 anos no Alto do Sumaré, casos_notificados, 2, 2021-2025)
                 - (homens no Alto do Sumaré, total_casos, 75, 2021-2025)
                               │
                               ▼
            4. Emissão Imediata do Cartão Determinístico (Fase 1 - TTFT ~10ms)
               - Cartão analítico completo emitido para o cliente no stream.
                               │
                               ▼
            5. Síntese Conversacional Fundamentada (Fase 2 - ~4s)
               - Prompt curto instruindo resposta natural estrita às claims.
               - Verificação de Claims pelo Guard Analítico (sem isenção de 1-2 dígitos, com canonicalização numérica).
               - Se aprovado: emite texto explicativo.
               - Se reprovado ou LLM offline: emite fallback explicativo determinístico.
```

---

## 4. Detalhamento dos Módulos

### 4.1 Módulo `epidemai.estado_conversacional`
Analisa `historico: list[dict[str, str]]` e a pergunta atual.

**Tabela de Merge por Campo:**
| Campo | Se presente na pergunta atual | Se ausente na pergunta atual e é elipse | Se nova pergunta completa |
|---|---|---|---|
| `bairros` | Substitui | Herda anterior | Novo valor |
| `sexo` | Substitui | Herda anterior | Novo valor |
| `idade_anos` / `faixas` | Substitui | Herda anterior | Novo valor |
| `anos_epi` | Substitui (ex: `[]` para "todos os anos") | Herda anterior | Novo valor |
| `gravidade` | Substitui | Herda anterior | Novo valor |
| `metrica` | Substitui se indicada | Herda anterior | Default `casos_notificados` |

**Heurística de Detecção de Elipse:**
Pergunta curta (< 80 chars) ou iniciada por conectivos elípticos (*"E no...", "E mulheres?", "Em todos os anos...", "Tem algum?", "Qualquer ano"*) na presença de turno analítico prévio.

### 4.2 Desativação de Supressão Territorial no Chat
- `executar_consulta_local` ganha o parâmetro booleano opcional `suprimir_territorial: bool = True`.
- No fluxo do chat analítico (`processar_requisicao_analitica`), passa-se `suprimir_territorial=False`.
- Se $0 < n < 5$, o valor é retornado normalmente e inclui o aviso `celula_pequena` (`"Célula com contagem reduzida (n < 5)"`).
- Se $n = 0$, o valor retornado é explicitamente `0` e `motivo="zero_casos"`.

### 4.3 Módulo `epidemai.claims_guard`
Evolução do guard para conferência factual tipada:
- Canonicalização de numerais: regex unifica `2.445`, `2,445` e `2445` para seu valor numérico float/int.
- Extração de alegações: verifica que cada numeral presente na síntese corresponde exatamente a um valor presente nas claims tipadas do Fact Pack.
- Eliminação da isenção cega de 1-2 dígitos no caminho de dados: contagens pequenas (1, 2, 3...) precisam ter lastro em uma claim do pacote.

### 4.4 Orçamento de Latência e Pipeline SSE em Duas Fases
- **Fase 1 (Cartão Imediato)**: O cartão Markdown determinístico é enviado imediatamente nos primeiros deltas do stream (TTFT ~10ms).
- **Fase 2 (Síntese Narrativa)**: O LLM gera a explicação em segundo plano (~2.5s prefill + ~1.5s decode = ~4s totais). O guard valida o texto integralmente antes do primeiro caractere de prosa ser liberado.
- Se a flag `--sem-llm` estiver ativa, ou o LiteRT-LM estiver inacessível, ou o guard reprovar a resposta, a Fase 2 emite o fallback textual determinístico em 0ms.
- Selo da resposta combinada: `DADO` (quando sem avisos) ou `DADO_PARCIAL` (quando com avisos de período ou célula pequena).
