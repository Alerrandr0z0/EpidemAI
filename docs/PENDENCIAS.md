# Coisas measurement pendentes (2026-10-15)

> **Como ler este arquivo.** Cada `§N` é uma medição com data e veredito.
> As seções estão em ordem cronológica, não por importância — e **números de
> seção não são estáveis**: um achado novo vira uma seção nova e as antigas
> são corrigidas *no lugar*, com um bloco `🔴 CORRIGIDO` apontando a correção.
> Para o estado atual da decisão, comece por [62.18 Estado](#6218-estado) e pelo
> [índice de decisões](#índice-de-decisões) abaixo.

## Índice de decisões

### NLU v7 — prioridade ativa: treinamento do NorBERTo

- [Plano executável](superpowers/plans/nlu-v7-norberto-hibrido.md):
  contrato K5, corpus revisado/segregado, treino conjunto e avaliação congelada.
- [Fundamentação e auditoria v6](superpowers/specs/nlu-v7-fundamentacao.md):
  fontes locais, déficits medidos, lacunas e pesquisa primária de 2022–2025.
- [E0 concluída (emenda E0.2)](superpowers/reports/nlu-v7-e0-congelamento.md):
  fontes/guia/desenho congelados, perda e casos de conformidade registrados;
  emenda E0.2 restaura ontologia epidemiológica (`fora_escopo` / `nao_respondível`),
  zera globais artificiais (`800`/`30`/`200` por decisão), exige distribuição
  20/30/30/20% e topologias em `dev_interno`/`dev_calibracao`/`holdout_externo`
  e autoriza migração direta `v6_treino_migrado_k5` com invariância `canon_trecho_nlu`.
  Grade 54+2 reconciliada; origem do limiar posterior v6 permanece não demonstrada.
  Revisão externa registrada em 180/300; não alegar cobertura integral.
- [E1 concluída](superpowers/reports/nlu-v7-e1-k5.md):
  contrato K5 `2.0.0`, treino/decoder/loss e avaliação versionados; K4 preservado.
  Após patch pós-E1: `make test-fast` 1.747 passed + 1 xfailed; audit/build aprovados;
  `make complexidade` passa (`exit 0`, rank <= C); validadores `particoes_nlu_v7.py` e
  `cobertura_nlu_v7.py` integrados para E2.
- Próxima etapa: E2, revisão cega K5 do corpus; v7 ainda não treinado.
  Não ampliar o roteador temporário, implementar DAG runtime ou integrar PET-SAUDE.
  Cada etapa concluída/verificada terá seu commit.
- [Decisão registrada — gate de origem no holdout](../data/dataset_analitico/nlu_unificado/v7/auditoria/diagnostico_origem_holdout/PROPOSTA_FRONTEIRAS.md#8-decisão-registrada-aceita-pelo-usuário--quarta-fronteira-encerrada):
  quarta fronteira `documental×clarificar` encerrada como remédio; bug de medição
  confirmado, conflito desenho/gate comprovado, dano à NLU não demonstrado.
  150 permanece diagnóstico `NAO_PROMOVIDO`; `E0.3` não é próxima ação aprovada.

### Correção do roteamento — primeira fatia documental

- [Implementação e avaliação NLU](superpowers/reports/roteamento-documental-primeira-fatia.md):
  definições completas de uma palavra, sem histórico, seguem diretamente
  ao RAG, sem planejamento generativo e independentemente do catálogo.
- A NLU v6 foi exercitada offline em 16 casos: inferência média de 35,99 ms,
  mas sem rótulo DOCUMENTAL no contrato. Não remapear `fora_escopo` para
  documental nem presumir que `executar` autoriza uma operação externa.
- Esta fatia não resolve todas as formulações nem o atrito da confirmação
  obrigatória nas consultas de dados; esses limites permanecem explícitos.
- Sua ampliação está congelada: a prioridade seguinte é treinar a NLU v7.

### Separação de responsabilidades — plano aceito

- Plano aceito: [desacoplamento dos serviços](superpowers/plans/2026-11-19-desacoplamento-servicos.md).
  Primeiro corte: uma consulta externa de leitura, sem SQL SRAG no EpidemAI.
  Fluxo alterado com autorização: **propor → confirmar recorte → executar**.
  [Contrato e evidências da primeira contagem](superpowers/reports/desacoplamento-etapa-0-contagem.md):
  correção autorizada no SRAGBack distingue zero de falha de fonte/cache vencido;
  validação local inicial: 487 testes não lentos passaram. Não implantado; vinculação
  linguagem → argumentos falhou na prova real: oito consultas indevidas em 16
  casos. Confirmação explícita substitui a execução automática, sem alegar que
  o modelo passou a preservar restrições. REST/SSE e proxy usam o plano assinado;
  o chat mostra fonte, restrições fixas e argumentos antes do clique.
  [Configuração e limites](integracoes-consultas.md).
  Verificação final: EpidemAI **1603 passed, 1 xfailed**; SRAGBack **142 passed**
  no escopo afetado; SRAGFront **173 passed**, typecheck/build e smoke
  desktop/mobile. Etapas registradas em commits, sem implantação ou push.
  PET-SAUDE está fora do escopo atual e não será alterado.
  Validação seguinte: [LLM real e fonte local configurada](superpowers/reports/desacoplamento-validacao-local-real.md),
  **53 verificações**; REST/SSE iguais ao `/summary` para 2024 e zero em 1900.
  Sem consulta antes da confirmação ou nova inferência ao confirmar.
  A proveniência do acervo local não foi comprovada: não é homologação de produção.

### Fechamento da revisão arquitetural

Os itens analíticos abaixo caracterizam a implementação histórica standalone.
Após o desacoplamento, não descrevem o caminho HTTP de consultas externas:
este não executa `QuerySpec`, SQL local ou síntese analítica com `ClaimsGuard`.

- **Apuração/síntese:** o SSE analítico entrega `inicio` e os cartões antes
  da síntese. O JSON compõe as mesmas fases; o `fim` preserva resposta, selo
  e guard. Fechamento antecipado do gerador não inicia a síntese.
  Evidência: `tests/test_stream_analitico_fases.py`, sem limiares temporais.
- **Reuso por requisição:** análise lexical, contexto reconstruído e mesclas
  são reutilizados por uma instância privada, com cópias profundas. Texto e
  modo normal/elíptico distinguem as análises; histórico efetivo distingue
  contexto e mesclas. Não há cache global contextual. No caso «E em 2023?»
  após «Quantos casos de mulheres em 2022?», as chamadas lexicais passaram
  de 10 a frio/8 a quente na auditoria inicial para **3/3**, uma por chave.
  Isso mede chamadas, não redução de latência.
  Evidência: `tests/test_reuso_analise_request.py`.
- **Compatibilidade de consultas:** estado e resolvedor usam um único
  empacotador, com snapshots isolados e roundtrip do contrato canônico
  testado. Os acessores legados continuam disponíveis; não são uma visão
  sincronizada para mutações em atributos privados como `filtros._f`.
  Não foi realizada uma migração geral do esquema `QuerySpec`.
- **Imports:** reexports sob demanda evitam carregar RAG ao importar o
  pacote ou a NLU. Migração autorizada: a factory deve ser importada de
  `epidemai.pipeline`, não da raiz do pacote; ver README.
  Evidência: `tests/test_imports_publicos.py`, em subprocessos isolados.
- **Ferramentas:** corrigidos os comandos de `experiments/groundtruth.py`.
  MonoPTT5 foi identificado como comparação histórica manual e preservado.
  OpenVINO, a semântica legada experimental e os módulos de treino/avaliação
  permanecem por terem consumidores reais; ausência de callers automáticos
  não é prova de ausência de uso manual.
- **Dependências:** `soupsieve` transitivo, fornecido por `beautifulsoup4`,
  atualizado no lock de 3.0.4 para **4.0**, sem novas dependências nem troca
  de registry. Corrige [GHSA-mmhr-3c5m-f64f](https://github.com/facelessuser/soupsieve/security/advisories/GHSA-mmhr-3c5m-f64f).
  `make audit` não encontrou vulnerabilidades conhecidas após a atualização;
  o pacote local e os wheels CPU de torch/torchvision não são auditáveis
  nessa consulta PyPI e continuam explicitamente excluídos pelo auditor.
- **Validação conjunta:** `make lint`, `make arquitetura`, `make format-check`,
  `make type-check`, `make test-fast`, `make audit`, `make verificar-testes`
  e `uv build` passaram. A suíte completa também passou em Python **3.12.13**
  num ambiente isolado: **1.467 passed, 1 xfailed**. O wheel foi inspecionado:
  contém o helper request-scoped, não contém `experiments/` nem dados, e
  permite importar a NLU sem carregar o RAG.

Este fechamento cobre os achados dessa revisão, não todas as medições e
decisões históricas registradas abaixo.

O que está **adotado** hoje, e onde está a medição que sustenta:

| decisão | onde | efeito medido |
|---|---|---|
| empacotamento `pula`, 4600 chars, **sem teto** | §54.7 | −25,6% de contexto, cobertura **igual** (93,1%) |
| histórico sem o contexto dos turnos anteriores | **§61.8** | prompt do turno 3: 3.213 → 1.598 tok; 1º token −6,95 s |
| streaming no backend (`/perguntar-stream`) | §55.5, **§61.1** | ganho percebido **3,4-5,2 s**; texto e guard idênticos (o "1º token em 1,0 s" foi corrigido) |
| **Janela 3072: medida, byte-idêntica, e NÃO adotada** | **§62.32** | −0,35 s de TTFT, mas o cap derivado passaria a **recusar perguntas longas** — decisão de produto, não otimização |
| **Variância da recuperação: EXPLICADA** | **§62.30** | custo ≈ **45 ms × pool** (23-32 pares); API adiciona **+0,25 s**; o resto é ruído de memória/frequência — **não há otimização escondida** |
| `torch_threads=4` **confirmado no regime powersave** | **§62.29** | −0,46 s de TTFT também com a máquina em powersave; texto byte-idêntico |
| **`EPIDEMAI_WARMUP` ligado (padrão)** | **§62.28** | o 1º request deixa de pagar a carga: **40,1 s → 21,6 s**; o custo vai para o boot (4,1 → 21,8 s) |
| ~~Guard no stream~~ | **§62.28** | **rejeitado por medição**: com o teto de 700 tok o guard custa **8 ms**, não os ~500 ms do texto pré-teto |
| **Log de metadados de forma (sem payload)** | **§62.25** | ~60 linhas; precifica os itens restantes (taxa de multi-turno, concorrência, repetição) e pode matá-los de graça |
| **Avanço de prefixo: mecanismo PROVADO em tokens** | **§62.26** | `tokenize(H)+tokenize(tail)==tokenize(P)`; **não construído** — falta a economia (taxa × \|H\| × janela) |
| **Admissão da fila (`--fila-max` 4, `--fila-timeout` 120 s)** | **§62.27** | 503 em **0,02 s** em vez de espera invisível de +5,0 s; texto atendido byte-idêntico |
| **`EPIDEMAI_TORCH_THREADS` = 4** | **§62.24** | retrieval é **100% reranker**; −32% nele e **−0,24 s de TTFT**, texto byte-idêntico |
| **`MAX_TOKENS_NOMINAL` 900 → 700** | **§62.23** | zero respostas legítimas cortadas (a maior tem 607 tok exatos); a única patológica para antes; fidelidade 93,1/18,5/0/0 inalterada |
| **MTP / speculative decoding ligado** | §59.7, **§62.20** | **1,53x no decode** (46,7 vs 30,5 tok/s); o 1,18x era E2E diluído; texto byte-idêntico |
| **`max_num_tokens` 8192 → 4096** | **§62.3, §62.6** | **−2,80 s** de TTFT, −5,76 s de total; 28/28 respostas legítimas **byte-idênticas**; pior caso 201,5 s → 48,6 s |
| **guard de tokens no prompt** (`historico` não tinha teto) | **§62.4** | evita **HTTP 500** (`12752 >= 4096`) com histórico grande; 10 testes |
| **`cpu_thread_count: 8`** | **§62.20** (reverte §62.7) | **−0,30 s** no total, texto byte-idêntico; o `+0,37 s` anterior era o servidor oficial competindo |
| RRF(BM25 + denso) + pt-v2 | §49 | recall 29/29 (§58) |
| gte / jina / reranking pesado | §53, §57 | **descartados** — dominados em custo-benefício |

O que está **medido e descartado**, para não repetir:

| hipótese | onde | por que morreu |
|---|---|---|
| ONNX fp32 para acelerar o gte | §53.2 | export correto (`max|dif|`=3e-5) mas 0,53x — gargalo é o runtime |
| ONNX int8 como substituto do gte | §57 | 1,91x no reranker, porém **abaixo da produção** em cobertura (79,3% vs 86,2%) |
| teto por chunk (`teto 400`/`1500`) | §54.7 | economiza 8 tokens e **corta o gabarito** (89,9%→70,6%) |
| "mais relevante por último" (*lost in the middle*) | §58.3 | **refutado**: 93,1% → 13,8% (empacotamento guloso inverte o corte) |
| filtro de backmatter + dedup | §52 | **zero ganho**, dígito por dígito |
| prefix caching | §59.6 → **corrigido no §62.9** | 🔴 o **número** do §59.6 estava certo (143 tokens = 10,8%) mas o **motivo** estava errado: o servidor HTTP não expõe, a **biblioteca do mesmo venv expõe** (medido: 312 tok pulados, −35% no turno 2, texto byte-idêntico). E o teto no nosso workload é 10,8% (pergunta independente) a 24% (multi-turno), porque **o contexto é novo a cada turno por desenho** |
| cache semântico de resposta | §59.3 | invisível ao holdout (0 pares repetidos) |
| chunking hierárquico / embedding melhor | §58.1 | recall já é **29/29** — não há o que recuperar |

## §23 — Tamanho ideal de chunk  ⏳ EM ANDAMENTO

Pergunta: qual `MAX_PAL_CHUNK` dá melhor recall e menos ruído?

Tensão conhecida (medida):
- chunk pequeno → cabe na janela do reranker (512 tokens), que hoje dá
  +7,7pp nos curtos e +0,0pp nos longos
- chunk grande → mais contexto pro LLM, mas trunca e adiciona ruído

Estado atual: 450 palavras, 2192 chunks, mediana 302 tokens, p90 726.

Experimento pronto em `exp_chunk.py`: reindexa em 150/250/350/450/600,
re-embute cada, REMAPEA o gabarito (obrigatório — o chunk_id muda quando a
segmentação muda) e mede o pipeline de produção (denso-20 → mmarco → top-5).

Comando: `make sweep` (~20 min, roda em background)

### Estado 2026-10-16 — MEDIDO no pipeline de produção (o sweep rodou)

`make sweep` rodou os 5 tamanhos com o pipeline **antigo** (denso-20 →
mmarco/horizon/gte; `data/sweep/sweep.json`): o @5 é **plano de 250 para
cima** (89,5) e só a 150 palavras cai (63,2 sem rerank — fragmentação). Mas
ele mediu outro pipeline e o gte só em 450.

`experiments/exp_chunk_prod.py` refez **250/350/450 com o pipeline REAL**
(BM25 + bekko + RRF k=60 + pool sem corte + pt-v2) e, em 250/450, com a
**cascata gte K=10** — cada reranker no papel que ele tem. Gabarito da dengue
corrigido (§50.1), fp32 (§50.7):

| palavras | reranker | chunks | @1 | @3 | @5 | @10 | ms/query | perde no @5 |
|---|---|---|---|---|---|---|---|---|
| 250 | pt-v2 | 3012 | 42,1 | 73,7 | 84,2 | 89,5 | 1185 | 5, 18, 19 |
| 350 | pt-v2 | 2418 | 47,4 | 84,2 | 89,5 | 94,7 | 1228 | 5, 18 |
| **450** | **pt-v2** | 2190 | 42,1 | 84,2 | **94,7** | **100** | 1208 | **5** |
| 512 | pt-v2 | 2129 | 47,4 | **89,5** | 94,7 | 100 | 1273 | 5 |
| 600 | pt-v2 | 2043 | 47,4 | 84,2 | 94,7 | 100 | 1155 | 5 |
| 250 | gte cascata K=10 | 3012 | 57,9 | 78,9 | 78,9 | 89,5 | 5173 | 3, 5, 18, 19 |
| 450 | gte cascata K=10 | 2190 | **63,2** | 78,9 | 94,7 | 100 | 7986 | 5 |

Truncamento de verdade, pelo tokenizer certo (janela do CE = 512; a do
embedding = 768):

| palavras | CE (pt-v2) p50/p90/max | % > 512 | bekko p50/p90/max | % > 768 |
|---|---|---|---|---|
| 250 | 290 / 471 / 1823 | **7,1** | 316 / 1100 / 4763 | 13,6 |
| 350 | 306 / 616 / 1998 | 22,2 | 313 / 987 / 4763 | 15,0 |
| 450 | 301 / 726 / 1998 | 25,4 | 301 / 1077 / 4763 | 14,8 |
| 512 | 297 / 780 / 1998 | 25,3 | 296 / 1107 / 4763 | 15,9 |
| 600 | 294 / 849 / 1998 | 25,1 | 290 / 1102 / 4831 | 16,8 |

**A curva tem platô a partir de 450.** Acima disso o @5 e o @10 ficam em
94,7/100 (450, 512 e 600 são iguais), a latência fica plana (1155–1273 ms) e
a truncagem na janela do CE também (25,1–25,4% — só 250 palavras é
"chunk pequeno de verdade", com 7,1%). As duas diferenças mensuráveis de
512 contra 450 são **uma** pergunta a mais no @3 (89,5 contra 84,2) e a
definição de dengue subindo da 5ª para a 3ª posição no prompt — 5,3 pp é uma
pergunta, e n=19 não separa (§43). Custo de migrar para 512: reindexar o
`data/epidemai.db` e **remapear `perguntas_dominio_v2.json`** (o gabarito
canônico é alinhado ao índice de produção), por +5% de latência.

**Conclusão: 450 palavras fica, e a configuração atual basta.** A intuição do
§23 se confirma num ponto e falha no outro:

- **confirma**: chunk menor cabe melhor na janela do reranker — a truncagem
  na janela de 512 cai de **25,4% para 7,1%** a 250 palavras;
- **falha**: custa mais do que ganha. @5 84,2 contra **94,7**, @10 89,5 contra
  **100**, e a definição de dengue deixa de ser recuperada (posição `None` a
  250 e a 350). Fragmentar uma definição custa mais que truncar a cauda.
- **a cauda longa não responde ao tamanho**: bekko p90 1100→1077 e máximo
  **4763 tokens nos dois tamanhos**, porque `fatiar()` fatia por **unidades**
  (célula/linha de tabela) e uma unidade sozinha passa do orçamento —
  `MAX_PAL_CHUNK` não controla o máximo. Quem quisesse controlar a cauda
  teria de fatiar dentro da unidade (tabelas), que é outro trabalho — e os
  chunks de gabarito problemáticos são **curtos**, não a cauda.
- **latência não muda**: 1185 / 1228 / 1208 ms/query. Com mais chunks o pool
  de fusão cresce um pouco e o ganho por par mais curto é comido. O único
  lugar onde o tamanho comprou latência de verdade foi o **gte**, que nunca
  trunca: 5173 ms a 250 contra 7986 ms a 450 (ainda 4,3× o pt-v2 sozinho).
- O **768 do embed não "induz" a truncagem do CE**: são duas janelas
  independentes sobre o mesmo texto longo (uma afeta o vetor de busca, a
  outra o par do reranker). E nenhum dos dois é o gargalo de acurácia hoje:
  os dois chunks que o pipeline perde têm **141 e 392 tokens**.

## §24 — Cross-encoder: janela ou modelo?  ⏳ NÃO RODADO

Medido que motiva: o mmarco dá +7,7pp nos chunks <512 tokens e +0,0pp nos
>512. Duas hipóteses com predições opostas:
- **janela**: um reranker treinado a 8192 e rodado a 2048 (nosso p90 é 726,
  máximo 1998) recuperaria o ganho
- **modelo/idioma**: `gte-reranker-modernbert-base` (8192, mas `language: en`)
  NÃO recuperaria — já medimos que reranker inglês piora (41,2% @1 contra
  52,6% sem rerank)

Candidatos: `gte-multilingual-reranker-base` (305M, 8192 real, 70+ idiomas,
Apache-2.0), `Horizon-Labs/multilingual-reranker-{small,base}` (treinados a
**384** — truncam mais que o mmarco atual).

Experimento pronto: `exp_ctx.py`

## §25 — BM25 de verdade  ✅ FEITO (2026-10-16, ver §48)

O "BM25" era FTS5 com termos unidos por OR e **sem stemming**. Não casava
"notificação" com "notificado". Não era BM25 em sentido nenhum — o número
medido (52,6% @5) era o do FTS5-OR, não o da técnica.

Implementado em `src/epidemai/lexical.py` (bm25s + Snowball PT) e integrado
no `Retriever`. Medições, decisões e deepsearch no §48.

Literatura 2026 medindo BM25 **ganhando** de dense forte em domínio
institucional: T2-RAGBench (arXiv 2604.01733) BM25 0,644 vs text-embedding-3-large
0,587; JUÁ (arXiv 2604.06098) BM25 melhor first-stage em JurisTCU.

## §26 — ABNT com página  ⏳ PARCIAL

Página já funciona: `paginas.py` casa o corpo de cada chunk com a página do
PDF via `pdftotext` + offset medido contra o sumário (+1011 no vol.3,
constante em 6 âncoras). 83% dos chunks paginados — **falta o guia da Covid**
(`_offset_direto` não acha âncora; o sumário dele é em dot leaders e
`_itens_sumario` só lê o formato de coluna).

Falta:
1. aplicar no frontend e no prompt (hoje o LLM emite "[Fonte 1]")
2. `data/ficha.json` já é gerado com edição/ano/local/editora por guia
3. corrigir o offset da Covid

## §27 — Runtime do embedding  ✅ FEITO

`max_seq_length` do bekko é 8192 e fazia a inferência custar como se todos os
chunks tivessem 8192 tokens. Medido: 8192 → 2,1 docs/s; **768 → 8,1 docs/s**
com batch 8. Indexar os 2192 chunks: **909 s → 247 s**.

Ainda dá pra ir além: o paper do bekko mede 134 docs/s com OpenVINO em x86
(3,23× sobre PyTorch). `openvino` não está instalado no venv.

## §28 — Embedding: trocar o bekko?  ❌ NÃO TROCAR

Medido em literatura (não no nosso corpus):
- `granite-embedding-97m-multilingual-r2` — melhor encaixe estrutural
  (menor, 32K ctx, ModernBERT, ONNX/INT8) mas **perde para o bekko** no único
  número de PT disponível (MNanoBEIR-pt 0,522 vs 0,558)
- `embeddinggemma-300m` — melhor em PT nativo (0,599) mas 4,3× mais CPU e
  MTEB-Medical 51,2, o ponto fraco num corpus de guias epidemiológicos
- moBERTo / NorBERTo / BERTomelo / Albertina — todos MLM, sem treino
  contrastivo para retrieval. MTEB-BR mede essa classe em 0,258 contra 0,517.

**Conclusão: bekko fica.** Se um dia um modelo ganhar no nosso gabarito v2,
troca-se com métrica, não com ranking de leaderboard.
## §29 — EpidemAI como serviço  ✅ FEITO (2026-10-15)

O RAG deixou de ser biblioteca importada e virou processo HTTP.

**Antes:** `SRAGBack/src/srag/rag/service.py` importava `epidemai`,
instanciava `Retriever`, montava contexto, chamava o LLM e rodava o guard.
Consequência: o backend precisava de torch e sentence-transformers para
responder uma pergunta — ~2 GB de dependência para um proxy.

**Depois:**
```
LiteRT-LM :8081 → EpidemAI :8002 → SRAGBack :8001 → SRAGFront :5174
```
O `service.py` do SRAGBack encolheu de 123 para 66 linhas e é só httpx.
`RagService` deixou de existir. O SRAGBack não declara `epidemai` como
dependência — nunca declareu, e agora isso é verdade em vez de acidente.

**Verificação do desacoplamento** (não é promessa, é o `make doctor`):
- `grep -rE "^\s*(from|import)\s+epidemai" SRAGBack/src` → vazio; se aparecer, FALTA
- o `.venv` do SRAGBack sobe sem `torch`, `sentence_transformers` e `epidemai`
- medido: /api/chat 200, 4 fontes, 53,7 s pelo proxy; 51,4 s direto no serviço

**Ganho de latência:** o SRAGBack não paga mais a carga do embedding. A
custa passou a ser do primeiro `/perguntar` (cache: ~4 min), e só uma vez.

**Contrato preservado.** `/perguntar` devolve exatamente o dicionário que o
`RagService` devolvia, porque o SRAGFront já depende dele. Mudar a forma
teria cascateado para o frontend por nada.

### Pendências dessa revisão
- **§29.1 — a imagem do LLM não foi verificada.** O alvo `llm` do
  Dockerfile instala `litert_lm==0.18.0` pelo pip em vez de copiar
  `llm/lrt` (cujo shebang aponta para um caminho do meu `$HOME`). O alvo
  `api` foi construído e testado; o `llm`, não. Não confiar no
  `docker compose up` até rodar `docker compose up llm` e ver o
  `/v1/models` responder.
- **§29.2 — pesos são 3,5 GB, não 2,4 GB.** Correção de anotação anterior:
  `~/.litert-lm/models/gemma-4-E2B-it.litertlm` mede 3,5 GB. Montado por
  volume, nunca bakeado.
- **§29.3 — o compose é autocontido por escolha.** Não inclui SRAGBack nem
  SRAGFront. Unir os três num compose seria reintroduzir o acoplamento em
  forma de arquivo de configuração.
- **§29.4 — `MAX_PAL_CHUNK` segue 450.** O sweep (§23) died pela metade
  quando a cadeia foi derrubada. Índices e gabaritos de 150/250/350 estão
  em `data/sweep/`, então a medição é recuperável sem reindexar; 450/600
  exigiriam ~14 min de reindexação.

### Bug pré-existente encontrado na revisão
O `Makefile` executava `$(PY) $(CPU) ...`, ou seja, `python taskset -c ...`
— o python recebia `taskset` como nome de script e falhava. Afetava
`indexar`, `embeddings`, `avaliar`, `sweep` e `benchmark`: **nenhum desses
alvos nunca funcionou**; os experimentos vinham sendo rodados direto. Ordem
corrigida para `$(CPU) $(PY)`.

## §30 — Contradição nas medições de recall registradas  ⚠️ ABERTO

`src/epidemai/config.py` tem duas tabelas de recall que não fecham entre si:

**Tabela do `cross_encoder_model`:**
```
  modelo                                @1     @5
  (sem rerank)                          52,6   63,2
  ms-marco-MiniLM-L6-v2   (INGLÊS)      41,2   70,6
  mmarco-mMiniLMv2-L12-H384 (PT)        52,9   94,1
```
**Tabela do `fusao`:**
```
  pool          sem rerank    + reranker PT
  rrf-20           @5  63,2      @5  94,1
  denso-20         @5  89,5      @5 100,0   <- adotado
  denso-20+bm25-10 @5  89,5      @5  94,4
  denso-50         @5  89,5      @5  84,2
```

Conflito 1 — "sem rerank" tem dois valores: **63,2** (tabela de cima) e
**89,5** (tabela de baixo, pool denso-20). Suspeita: os 63,2 de cima são do
pool `rrf-20`, que marca 63,2 embaixo também — a linha "(sem rerank)" teria
sido copiada do rrf-20.

Conflito 2 — "denso-20 + reranker PT" tem dois valores: **94,1** (tabela de
cima, atribuído ao mmarco) e **100,0** (tabela de baixo, marcado "adotado").
Não podem valer os dois para a mesma configuração.

Conflito 3 — o texto afirma que o inglês "é PIOR que não reranquear em @1 e
@3", mas a tabela não tem coluna `@3`. Sem `@3` medido, a afirmação cobre
@1 (41,2 < 52,6, verdadeiro) e nada mais.

**Não escolhi um número.** Remedeí-los exige rodar `experiments/avaliar.py`
com `EPIDEMAI_RERANK` ligado e desligado sobre os pools denso-20 e rrf-20 —
4 configurações, ~10 min. Até então, nenhum dos dois valores deve ser citado
como fato, e o README aponta para cá em vez de repetir as tabelas.

## §31 — Revisão sistemática do serviço  ✅ FEITO (2026-10-15)

Review pedido antes do commit. Achados, do mais grave ao cosmético.

### Bug 1 — numeração das fontes podia divergir da citação (CORRIGIDO)
Em `context.py`, o rótulo `[Fonte N]` vinha de `enumerate(hits, start=1)`, mas
a lista `fontes` da API numerava por posição em `blocos`. `SCORE_MINIMO=1e-4`
descarta hits abaixo do limiar: se um hit do MEIO é descartado, o contexto
ficava `[1],[3],[4]` enquanto a API reportava `n=1,2,3`. O modelo citaria
"[Fonte 3]" e o frontend exibiria outro documento — falha de auditabilidade
(RNF10). Corrigido com contador próprio; provado por caso sintético com hit
fraco no meio.

Não era teórico: `/buscar` já devolvia `n_hits: 5` com 4 blocos. O caso comum
(o descarte cai no fim) não gerava buraco — por isso passou despercebido.

### Bug 2 — serviço morria ao não conseguir gravar o cache (CORRIGIDO)
`carregar_embeddings` chamava `np.save` sem proteção. Com o volume montado
`:ro` no compose, o serviço gastava ~4 min de encode e então quebrava com
`Errno 30`. Cache é otimização, não requisito: agora falha com aviso e segue.

### Bug 3 — timeout do SRAGBack menor que o primeiro request (CORRIGIDO)
`TIMEOUT_PERGUNTA=180` s contra um caminho frio de ~290 s (parse do corpus +
geração). O backend cortava um serviço saudável. Default agora 600 s.

### Bug 4 — status HTTP achatado (CORRIGIDO)
O router convertia todo erro em 503, perdendo a distinção 503 (índice não
construído) contra 502 (LLM fora do ar). `RagIndisponivelError` agora carrega
o código de origem.

### Bug 5 — container da API inalcançável (CORRIGIDO)
O serviço `api` do compose não publicava porta, e o SRAGBack roda no host:
ficaria inalcançável, e o `doctor.sh` (que sonda :8002) falharia. Publicado em
`127.0.0.1:8002`.

### Bug 6 — litert-lm inalcançável dentro do container (CORRIGIDO)
Default do CLI é `127.0.0.1`, que no container é o loopback dele. Verificado
escutando `0100007F:1F91`. Corrigido com `--host 0.0.0.0` no CMD do alvo `llm`.

### Bug 7 — container re-baixava os modelos (CORRIGIDO)
Sem o cache do HuggingFace montado, o container baixava bekko+mmarco na
primeira requisição: 181 s de `/buscar`, quase tudo download. Volume
adicionado no compose.

### Bug 8 — `make` não esperava prontidão (CORRIGIDO)
Os alvos diziam "espere ~2 min" e seguiam. Agora `scripts/esperar.sh` aguarda
2xx e falha com o motivo. Os alvos ficaram idempotentes (não sobem segundo
processo se a porta já responde).

### Achado — o engine do LiteRT-LM carrega na 1ª inferência
Docstring de `get_or_initialize_server_engine`: *"Invokes `__enter__`
dynamically upon the arrival of the first incoming inference request"*.
Então `/v1/models` 200 NÃO prova que o modelo está carregado. `make subir`
passou a aquecer o engine (medido: ~4 s com pesos no page cache; ~2 min com
cache frio). Sem isso, a primeira pergunta do usuário pagava a carga.

### Inconsistência aberta — §30 continua
As duas tabelas de recall do `config.py` seguem conflitantes. Ver §30.

### Constatações que NÃO são bugs
- `data/cache/md/` (3,6 MB) parece lixo pelo nome, mas é a conversão Markdown
  dos 4 PDFs feita pelo Docling. Legítimo e gitignored.
- `BrokenPipeError` no log do litert-lm é cosmético: a resposta 200 já foi
  entregue e a escrita seguinte quebra numa conexão que o cliente fechou.
  Faz `grep -i error` acusar erro em servidor saudável.
- Os 24 avisos restantes do ruff no SRAGBack são pré-existentes (17 deles em
  `surveillance.py`, que só passou a ser analisável depois do fix de sintaxe
  Python 2 do commit `ad0576e`).

### Verificação do desacoplamento (medido)
- SRAGBack sobe no `.venv` **sem** torch, sentence-transformers e epidemai
- `/api/chat` fim a fim: 42 s na cadeia nativa com CPU livre (81 s com o
  container Docker disputando 4 núcleos)
- dashboard sem regressão: 54 rotas, endpoints de dados 200

### Lição operacional — matar por PID, nunca por padrão (2026-10-15)
Nesta revisão eu derrubei meu próprio shell duas vezes com `pkill -f`. O
truque do colchete (`uvicorn srag.api.mai[n]`) NÃO basta quando a mesma linha
de comando contém o literal em outro ponto — foi o que aconteceu: a linha
tinha `pkill -f "uvicorn srag.api.mai[n]"` no começo e
`.venv/bin/python -m uvicorn srag.api.main:app` no fim, então o padrão casou
com o próprio shell.

Os alvos do Makefile são seguros (rodam dentro de um `make <alvo>`, cuja
linha de comando não contém o padrão). O risco é em comando ad-hoc: coletar os
PIDs primeiro, conferir, e matar os PIDs.

## §32 — Gabarito desatualizado invalidava o sweep  ✅ CORRIGIDO (2026-10-15)

O sweep media **5,3% de recall@10** — implausível contra os 89,5% @5
documentados. A causa não era o retriever nem o embedding (verificados: o
`.npy` casa o texto do id com similaridade 1,000), era o **gabarito**.

Existem dois arquivos com as MESMAS 24 perguntas e **ids diferentes**:

| arquivo | Q1 gabarito | denso@5 | +mmarco@5 |
|---|---|---|---|
| `data/perguntas_v2_gabarito.json` | `[152, 350, 482]` | **5,3%** | **10,5%** |
| `data/perguntas_dominio_v2.json` | `[148, 346, 480]` | **84,2%** | **89,5%** |

Os ids do primeiro estão deslocados em +1..+4 (efeito de remoção de
front-matter numa reindexação antiga). Todo o resto do projeto usa o segundo;
só o `exp_chunk.py` lia o primeiro, e o remapeador ancorava no **texto errado**.

Isto é a tese do guia de chunking, medida na prática: **gabarito ancorado em
`chunk_id` é frágil; deve ancorar em trecho/fonte.** O `remapear.py` existe
exatamente para isso, mas foi alimentado com a fonte errada.

Ação: `exp_chunk.py` passa a usar `perguntas_dominio_v2.json`; os
`gab_*.json` derivados do arquivo velho foram apagados e são regerados.
Pendente: decidir se `perguntas_v2_gabarito.json` é removido ou regenerado
(há suspeita de que seja um artefato manual órfão).

## §33 — Seleção do cross-encoder para o sweep  ✅ FEITO (2026-10-15)

Deepsearch completo em `docs/PENDENCIAS.md`. Resumo: candidato #1
escolhido no papel (`gte-multilingual-reranker-base`) **não carrega** —
`IndexError` no RoPE do código remoto dele sob transformers 5.19, com ou sem
`rope_scaling`. Não rebaixo o transformers do venv compartilhado. **Candidato
#1 passa a ser `BAAI/bge-reranker-v2-m3`** (8192, Apache-2.0, sem código
remoto, melhor média neutra 86,31). Família Horizon-Labs testada por pedido
(janela de treino 384).

## §34 — Latência do chat: onde o tempo vai  ✅ MEDIDO (2026-10-15)

Pedido: "reduzir a latência do chat" e depois "deveríamos diminuir o contexto
do gemma-4 para 4k/2k?"

### Medido com a CPU ociosa (§34.1) — substitui a leitura sob contenção
Os DOIS eixos pesam, mas em ordens bem diferentes. Mediana de 5, engine
reiniciado por teto (`max_num_tokens`), contexto em chars de prompt:

```
  TTFT (s)  teto \ ctx →   0     1k    2k    3k    4k    6k     decode
            2048         0,84  1,31  1,94  2,38  3,40   —      36-39 tok/s
            3072         0,88  1,44  2,18  2,69  3,85  5,15    35-36
            4096         0,91  1,47  2,35  2,92  4,08  5,52    33-34
            6144         0,96  1,66  2,70  3,39  4,70  6,46    30-31
```

- **O prompt domina o TTFT** (~0,9-1,05 ms por char). 0→6000 chars: +5,5 s no
  teto 6144. Cortar o contexto é o que mais mexe no tempo até o 1º token.
- **O teto também pesa, mas modesto:** a 6000 chars, 3072→6144 = +1,3 s; e o
  DECODE cai ~16% (36→31 tok/s) ao subir o teto — KV maior, mais banda de
  memória. Baixar o teto acelera os DOIS.
- **2048 está fora:** não cabe o contexto de produção (6000 chars ≈ 1887 tok)
  com o histórico. 3072 cabe no limite; 4096 dá folga.
- **Correção honesta:** os 17,7 s de TTFT medidos sob o sweep estavam **~2,7×
  inflados** pela contenção. Limpo, o pior caso é 6,46 s. Aqueles números
  serviam só para a forma da curva.

Ressalva: o "caso de produção" (6000 chars + `max_tokens=900`) devolveu 5,5-7,1 s
totais porque **o modelo parou cedo** (o prompt pedia "uma frase") — não gerou
900 tokens. O custo real de 900 tokens ≈ TTFT + 900/decode: ≈ 35 s no teto 6144
e ≈ 30 s no 3072.

**Veredito:** o teto ajuda, mas **não é a alavanca principal**. Em ordem:
streaming (esconde a espera), cortar o prompt (TTFT), cortar a saída (decode).
Baixar o teto 6144→4096 é barato e ganha ~1 s de TTFT + ~11% de decode; 3072
arrisca a janela com histórico. Não justifica mexer só nele.

### Alavanca nº 1 — streaming JÁ é suportado (e não usamos)
`POST /v1/chat/completions` com `"stream": true` devolve SSE correto
(`data: {...}`, `data: [DONE]`). Hoje `llm_client.chat()` manda `stream: false`
e o usuário encara tela vazia por ~35 s. Com streaming, o 1º token aparece no
TTFT e o texto flui. **Maior alavanca de latência PERCEBIDA** — não acelera a
geração, esconde a espera. Custo: o contrato muda em 3 repos (EpidemAI emite
SSE → SRAGBack repassa → SRAGFront renderiza).

### Alavanca nº 2 — cortar o PROMPT, não (só) o teto
`build_context(limite_caracteres=6000)` + histórico de até 6 msgs × 4000 chars.
O teto do engine (`max_num_tokens=6144`) não é o que domina: o TTFT está
grudado no prompt. **Ressalva de janela:** 6000 chars (~1887 tok) + histórico
(até 6×4000 chars ≈ 6k+ tokens) + 900 de saída pode passar de 6144 e truncar.
O histórico é cortado por NÚMERO de mensagens, não por tamanho.

### Alavanca nº 3 — tamanho da saída
`chat()` fixa `max_tokens=900` no default. Muitas respostas pedem menos, e 900
tokens são ~35 s. Ver o bug 1 abaixo: não há env que ajuste isso hoje.

### Achados de código (revisão)
1. **`llm_max_tokens` é config MORTA.** `config.py:109` define
   `EPIDEMAI_LLM_MAX_TOKENS` (default 6144) e **ninguém lê**. Quem limita a
   saída é o `max_tokens: int = 900` fixo no default de `chat()`. Ou o knob
   some, ou o `chat()` passa a usar `self.cfg.llm_max_tokens`.
2. **`buscar` codifica a pergunta DUAS vezes** (`retrieval.py`).
   `buscar_denso()` chama `_vetor_query()` (encode + matmul) e, logo depois,
   `_similaridade()` refaz o MESMO encode + matmul. O docstring de
   `_similaridade` diz que memoiza para evitar o custo dobrado — mas
   `buscar_denso` não passa por ela; a memoização só evita chamar
   `_similaridade` duas vezes. ~30 ms por pergunta (pequeno, mas é bug de
   intenção).
3. **Embeddings não são aquecidos no start.** `make subir` aquece o engine do
   LLM, mas o `Retriever` nasce com `carregar_modelo=False` (correto, para o
   `/health` não pagar). O 1º `/perguntar` de um start frio paga ~4 min (§29).
   Subir a carga numa thread de background no lifespan remove isso sem tocar no
   `/health`.
4. **`guard.py` — o curto-circuito de `UNIDADE` é global.** A linha
   `... if not re.match(r"^\d{1,2}$", n) or UNIDADE.search(resposta)` avalia a
   RESPOSTA inteira: se qualquer unidade ("casos", "SE") aparece em qualquer
   ponto, todo número de 1-2 dígitos passa a ser cobrado — inclusive
   `[Fonte 2]`, que o comentário diz que deveria ser ignorado. Frágil, não
   grave.
5. **`/status` não prova engine carregado.** `LlmClient.disponivel()` só bate
   em `/models`; o engine do LiteRT-LM carrega na 1ª inferência (§31). O
   `make llm` aquece, então hoje funciona; se o engine um dia descarregar por
   ociosidade, o status mente.
6. **Teto de threads nunca medido.** `llm/config.json` tem
   `cpu_thread_count: 4` e o `make llm` pina em `taskset -c 0,2,4,6`.
   Coerente entre si, mas não se mediu se 6-8 threads melhora o decode. O
   "THREADPOISONING" documentado é da INDEXAÇÃO, não da geração.

### §34.1 — Remedição limpa ✅ FEITA (2026-10-15)
`experiments/exp_contexto.py` (novo) mediu, com CPU ociosa:
- teto do engine ∈ {2048, 3072, 4096, 6144} (o "2k/3k/4k/6k")
- contexto do prompt ∈ {0, 1k, 2k, 3k, 4k, 6k} chars
- TTFT, total e decode; mediana de 5 repetições entrelaçadas
- caso de produção: teto 6144 + 6000 chars + 900 de saída

Reinicia o engine a cada teto e **restaura `llm/config.json` no `finally`**.
Dispara quando o sweep (§23) terminar. Saída incremental em
`data/sweep/exp_contexto.json`.

**Bug pego na 1ª rodada (corrigido):** o reinício via `make llm-parar` +
`make llm` tem uma corrida — `llm-parar` manda `SIGTERM` e volta na hora, e o
`llm` seguinte checa `ss ... ':8081'`, vê a porta ainda presa pelo processo
morrendo e conclui "já no ar", **sem subir nada**; o `medir()` seguinte quebra
com `Connection refused`. O harness agora mata por PID, **espera a porta
soltar**, sobe, espera `/v1/models` responder e só então aquece.

**Resultado:** os dois eixos pesam, com pesos diferentes — prompt ~4x mais que o
teto. Rodou em 7 min (20:13:56→20:21:09), engine restaurado em 6144 no fim.
Números na tabela acima. **Não coroar vencedor por décimos:** a diferença
3072↔4096 é ~0,4 s de TTFT, dentro do ruído de 5 repetições.

## §35 — O "trunc" do sweep media CARACTERES, não truncagem  ✅ DIAGNOSTICADO

A linha que produzia a coluna `trunc` (`experiments/exp_chunk.py:122`):

```python
trunc += sum(1 for x in ordem if len(textos[x]) > 2000)  # ~512 tokens
```

Conta **caracteres > 2000**, num limiar chutado. Medido (`experiments/exp_trunc.py`,
novo, usa o tokenizer de cada modelo), três defeitos:

1. **É idêntico entre rerankers** (confirmado no `sweep.json`): 9,7 / 13,2 /
   20,0 / 19,7 / 20,5% nos três — porque todos reordenam o **mesmo denso-20**.
   Um número que não depende do reranker não pode medir a truncagem dele.
2. **O limiar é chutado e único.** 2000 chars ≈ **630 tokens** (medido: 6000
   chars = 1887 tok), não 512. E vale o mesmo para janelas de 384, 512 e 8192.
3. **É medido sobre o pool denso-20** (~480 pares), não sobre o corpus — por isso
   difere do corpus inteiro: 5,2 / 13,0 / 27,9 / 28,0 / 26,6% (>2000 chars).

### O truncamento REAL, por tokenizer (pares pergunta+chunk acima da janela)

| palavras | mmarco(512) | horizon-sm(384) | horizon-bs(512) | **jina(1024)** | bge(8192) |
|---:|---:|---:|---:|---:|---:|
| 150 | 0,3% | 19,2% | 12,9% | **0,1%** | 0,0% |
| 250 | 8,2% | 39,0% | 22,4% | **0,2%** | 0,0% |
| 350 | 24,9% | 42,3% | 29,0% | **0,2%** | 0,0% |
| 450 | 27,2% | 40,7% | 30,0% | **2,3%** | 0,0% |
| 600 | 26,6% | 38,0% | 27,5% | **5,0%** | 0,0% |

Leitura:
- **O reranker de produção (mmarco, 512) trunca 27% dos pares a 450 palavras.**
  Mais de 1 em 4 não entra inteiro no modelo — e o "trunc" do sweep dizia 19,7%.
- **O tokenizer do Horizon fatia mais** no tail (tabelas): p90 de 1083 tokens a
  450 palavras contra 728 do mmarco; o maior chunk tem 4833 tokens por ele
  (2000 pelo mmarco). A janela efetiva de 384 é ainda mais apertada do que o
  número nominal sugere.
- **O bge (8192) trunca ZERO em todos os tamanhos** — o maior chunk do corpus
  cabe. É o único que lê o par inteiro.
- **Truncar não derrubou o recall:** @5 ficou plano em 89,5% de 250 a 600 apesar
  dos 27% do mmarco. O prefixo de contexto + o início da seção, que o reranker
  vê, bastam para ordenar. O truncamento é custo de contexto, não (ainda) perda
  de recall nesta amostra.

### Consequência para a decisão de chunk (§23)
O argumento "chunk menor para o reranker ler" **é condicional ao reranker**:
com o mmarco ele é forte (0,3% → 27% de 150 → 450); **com o bge ele desaparece**
(0% em tudo). Se o §33 coroar o bge, o tamanho volta a ser decidido por
embedding / fragmentação / custo de contexto — não por janela.

### Correção pendente
`exp_chunk.py` deve trocar o proxy por tokenização real (`ce.tokenizer`,
`ce.max_length`) e gravar `trunc_tok_pct`. O `trunc_pct` atual deve ser
rotulado inválido e não citado.

**FEITA (2026-10-15).** `exp_chunk.py` gained `_trunc_real()`: tokeniza com o
tokenizer do cross-encoder em uso e compara `len(tok(pergunta)) + len(tok(chunk))
+ 2` contra `ce.max_length`; devolve `None` quando não há reranker. `medir()` grava
`trunc_tok_pct` (medido) e `trunc_chars_pct` (o proxy legado, mantido só para
comparar com as linhas já existentes em `sweep.json`). **A gravação de
`trunc_pct` foi removida** — o nome mentia. As 15 linhas antigas do sweep ficam
intactas. `exp_trunc.py` passou a pular as linhas sem a chave legada.

---

## §36 — jina-reranker-v2-base-multilingual: truncamento e o falso positivo do tokenizer  ✅ MEDIDO (2026-10-15)

Baixado (`HF_HUB_DISABLE_XET=1`, sem token). **278M params**, janela **1024**,
sliding window nativo (`model.rerank()`, `overlap=80`) — é um split-score-
reassemble já embutido, que os outros quatro não têm.

### Truncamento real (450 palavras, o tamanho de produção)

| reranker | janela | params | trunc | lê o par inteiro? |
|---|---:|---:|---:|---|
| horizon-sm | 384 | ~140M | 40,7% | não |
| horizon-bs | 512 | ~560M | 30,0% | não |
| mmarco *(produção)* | 512 | 118M | 27,2% | não |
| **jina** | **1024** | **278M** | **2,3%** | **97,7%** |
| bge | 8192 | 568M | 0,0% | sim |

O jina trunca **13× menos** que o horizon-bs e **12× menos** que o mmarco de
produção, com metade dos parâmetros do bge. E mesmo nos 2,3% que estouram, o
sliding window nativo lê o resto — então o conteúdo efetivamente perdido tende a zero.
Isso **enfraquece muito** a ressalva "o jina é pior que o bge" do §33: no
truncamento eles empatam (2,3% vs 0,0%), e o bge só ganha em recall medido.

### O aviso de tokenização é falso positivo — medido, não assumido

`transformers 5.19` dispara, ao carregar o tokenizer do jina:

```
The tokenizer ... with an incorrect regex pattern (link p/ discussão do
Mistral-Small-3.1). This will lead to incorrect tokenization.
You should set the fix_mistral_regex=True flag ...
```

Isso não é cosmético: `fix_mistral_regex=True` muda a contagem em
**2189 de 2190 chunks** (delta máx. 4558 tokens) e joga o truncamento de
**2,3% → 13,3%**. Um número 6× pior. Qual dos dois é o certo?

Contra-teste com os dois tokenizers já validados em produção (mmarco e bge, ambos
XLM-R):

| comparação | resultado |
|---|---|
| mmarco == bge (contagens) | **idênticas** |
| vocabulário jina == mmarco | **idêntico** |
| **jina default == mmarco** | **idênticas, 0 diferenças** |
| jina com-fix == mmarco | 2189 diferenças |

O default do jina reproduz token a token a tokenização do mmarco e do bge. O
`fix_mistral_regex=True` é o **outlier**: ele alinha o pretokenizer com o do
Mistral, não com o do XLM-R com que o modelo foi treinado. **O aviso é
falso positivo aqui** e o número de 2,3% é o válido.

### O que falta para coroar o jina (ainda NÃO medido)

- **Recall @1/@5/@10/@20 + MRR@10 no corpus** — o §33 escalou o jina pela
  avaliação neutra (MLDR 86,17 contra 97,40 do bge). Dado contra a nossa caixa.
  É esta a medição que decide.
- **Latência em CPU** — `lat_rerank.py` ainda não rodou com êxito (§37).
- **Custo operacional:** `trust_remote_code=True` obrigatório (código próprio:
  `modeling_xlm_roberta.py`, `xlm_padding.py`, `mha.py`), BF16 no tensor
  (`use_flash_attn=False` em CPU), licença **CC-BY-NC-4.0** (não-comercial —
  irrelevante para uso municipal, já decidido).
- **O `snapshot_download` puxa ~1 GB de ONNX inútil** (`model_fp16/int8/q4/
  quantized/uint8.onnx`); o tokenizer e o `model.safetensors` (532 MB) já bastam.
  Interromper o download não quebra nada — foi assim que este § rodou.

---

## §38 — Descarte do horizon-bs; e o jina não carregava (dois bloqueios, ambos rasos)  ✅ RESOLVIDO (2026-10-15)

**Descarte.** `Horizon-Labs/multilingual-reranker-base` (`horizon-bs512`) sai da
lista de candidatos. Motivo: trunca **30,0%** dos pares a 450 palavras, contra
2,3% do jina e 0,0% do bge, e pesa ~2× o jina (560M contra 278M) sem nenhuma
vantagem medida. Registrado em `DESCARTADOS` no `exp_chunk.py`; as linhas já
gravadas em `data/sweep/sweep.json` ficam como registro histórico.

A decisão fecha o par: **a escolha agora é jina × bge**.

### O jina não carregava neste venv — e era mais fácil que o gte

O §33 arquivou o `gte-multilingual-reranker-base` como "incompatibilidade
estrutural". O jina foi tratado como descartado por recall, sem nunca ter sido
**testado**. Testando, apareceram dois bloqueios:

1. **`ImportError: einops`** — dependência dura do código remoto.
   Resolvido: `einops==0.8.2` (pacote puro, zero dependências) via `uv`.
2. **`ImportError: create_position_ids_from_input_ids`** — o `embedding.py` do
   jina importa esse símbolo no nível de módulo. No transformers 5.19 ele **não
   foi removido: virou `@staticmethod` de `XLMRobertaEmbeddings`**, com
   assinatura idêntica `(input_ids, padding_idx, past_key_values_length=0)`.
   Resolvido com shim em `src/epidemai/compat.py` (4 linhas, inerte para
   qualquer outro modelo).

E um terceiro detalhe que só apareceu na hora de passar o parâmetro:
`use_flash_attn` **não** vai em `model_kwargs` — o código do jina o lê do
**config** (`get_use_flash_attn(config)` → `getattr(config, "use_flash_attn")`).
Passar em `model_kwargs` dá `TypeError: unexpected keyword argument`. O certo é
`CrossEncoder(..., config_kwargs={"use_flash_attn": False})`.

Depois disso o jina carrega e faz `predict()` normalmente.

**Lição de método, registrada porque me erraram antes:** "não roda" precisa ser
testado, não inferido do repo. O gte continua bloqueado (é estrutural); o jina
parecia irmão dele e não é. Descartar por analogia de families custa candidato
bom.

### Custo operacional que o jina passa a ter (contra o bge)

| | bge | jina |
|---|---|---|
| `trust_remote_code` | **False** | **True** (executa `.py` do Hub) |
| shim no transformers | não | sim (1 símbolo) |
| `einops` | não | sim |
| download | 2,2 GB | 1,1 GB + ~1 GB de ONNX inútil |

Nada disso é impeditivo, mas é diferente do bge, que carrega limpo.

---

## §39 — O gte-multilingual-reranker-base NÃO era incompatibilidade estrutural  ✅ CARREGA E RODA (2026-10-15)

O §33 arquivou o `Alibaba-NLP/gte-multilingual-reranker-base` como
"incompatibilidade estrutural com transformers 5.x (IndexError RoPE)". **O
diagnóstico estava errado.** Ele foi reaberto pelo mesmo motivo que o jina (§38):
"não roda" foi inferido, não testado. Agora foi testado.

### Truncamento: 0,0%

O tokenizer dele é XLM-R, com contagem **idêntica** ao mmarco/bge/jina
(p50=304, p90=728, max=2000 a 450 palavras). Janela 8192 → **0,0% de truncamento**,
igual ao bge e sem o sliding window que o jina precisa.

### O `IndexError` de RoPE era o sintoma raso, não a doença

Instrumentando, apareceram **quatro** buffers com memória não inicializada:

```
new.embeddings.position_ids            (8192,)     int64   [-1, -64997483847090177, ...]
new.embeddings.rotary_emb.inv_freq     (32,)       fp32    [3912759246848.0, 0.0, ...]
new.embeddings.rotary_emb.cos_cached   (65536, 64) fp16    [-61.28, -0.19, ...]
new.embeddings.rotary_emb.sin_cached   (65536, 64) fp16
```

**Causa:** o `from_pretrained` do transformers 5.x inicializa o modelo em *meta
device* e materializa a partir do state_dict. Buffers registrados com
`persistent=False` **não entram no state_dict** — então nunca são materializados e
ficam com lixo de memória. O próprio `modeling.py` do gte registra assim, com o
comentário *"position_ids is contiguous in memory and excluded when serialized"*.
Com `position_ids` contaminado, o índice do RoPE vira número absurdo
(`85563`, `1261420464`, `-979268665585`) e estoura `IndexError`. **O erro de RoPE era
um sintoma de buffer sujo, não um problema de RoPE.**

Corrigido recomputando os quatro (`_reconstruir_buffers_nao_persistentes`).

### E o bloqueio de verdade, que estava atrás dele

Depois dos buffers, o erro real:

```
AttributeError: 'NewModel' object has no attribute 'get_extended_attention_mask'
```

Era método de `ModuleUtilsMixin` no transformers 4.x, **removido** no 5.x, e o
`modeling.py` do gte o chama direto. Corrigido repondo a implementação padrão do
4.x (a máscara aditiva: `(1 - mask) * finfo(dtype).min`, com o `dtype` saindo de
`self.dtype`, já que o gte chama com só dois argumentos).

Feito isso, o forward roda: `scores = [0.2344, -0.29]` num par relevante contra um
irrelevante — ordenação correta.

### Onde ficou

Os dois consertos estão em `src/epidemai/compat.py` (`consertar_gte`, aplicado
**depois** de carregado; o do jina é `aplicar_shims`, aplicado **antes**).

**Lição, a mesma do §38 e agora com dois casos:** o §33 tratou "código remoto de
2024 + transformers 5.x" como sentença. Dos dois modelos arquivados, os dois eram
corrigíveis, e um deles tinha o diagnóstico errado no lugar errado. `trust_remote_code`
antigo é uma **dívida de compatibilidade**, não um muro — e o custo dela se mede
tentando, não lendo o erro de superfície.

### Por que isso importa para a decisão

| modelo | params | janela | trunc 450 | MLDR (LAMAR) | RAM (dtype do repo) |
|---|---:|---:|---:|---:|---:|
| **gte** | **305M** | 8192 | **0,0%** | **98,81** | ~610M (fp16) |
| bge | 568M | 8192 | 0,0% | 97,40 | 2.271M (fp32) |
| jina | 278M | 1024 | 2,3% | 86,17 | 557M (bf16) |
| mmarco *(produção)* | 118M | 512 | 27,2% | 28,91 | 471M |

O gte domina o bge no único eixo em que o bge ganhava (MLDR) **com 54% dos
parâmetros**, e ainda tem janela de 8192. Se ele mantiver isso no nosso corpus, ele
é o candidato — não o jina nem o bge.

Falta medir **recall e latência no corpus**. Latência com atenção ao dtype: ele vem
**fp16** do config, e fp16 em CPU costuma ser lento — por isso `exp_latencia.py`
mede `gte8192` e `gte8192-fp32`.

---

## §41 — fp16 era o gargalo, e o @3 anômalo do gte é propriedade do modelo  ✅ RESOLVIDO (2026-10-15)

Duas pendências do §39 fechadas no mesmo dia.

### 41.1 fp16: o "52 s" era o dtype, não o modelo

O `gte` sai do Hub com `torch_dtype: float16` no `config.json`. Em CPU (AVX2+VNNI,
**sem FP16 de hardware**) isso é o pior caso possível. `exp_quant.py`:

| variante | ms/par |
|---|---:|
| fp16 sem-trunc | 48,5 |
| **fp32 sem-trunc** | **10,4** (4,6x mais rápido) |
| **fp32 trunc512** | **7,0** (7,1x mais rápido) |

**Erro meu, registrado:** apresentei "gte = 52 s/query" como custo do modelo. Era custo
do dtype publicado pelo repo.

> 🔴 **CORRIGIDO em 2026-10-17 — ver §53. A tabela acima mediu a população ERRADA e
> não mediu o que diz medir.** Os 10,4 ms/par vieram do pool **denso-20** (19
> perguntas), não do pool operacional; e reexecutado sobre o pool real (789 pares,
> 29 perguntas, máquina limpa) o gte fp32 custa **385,6 ms/par** — **37x** mais que
> 10,4. A frase *"o modelo, em fp32, é rápido"* está **errada** e é retirada.
>
> O que sobrevive do §41: a **direção** (fp16 é 4,6x pior que fp32 nesta CPU, e por
> isso `rerank_dtype=float32` continua correto em `config.py`). O que não sobrevive: a
> ideia de que o gte é barato. Ele é o reranker mais caro que este projeto mediu.
>
> O "618,1 ms/par" que o §41 substituiu também estava inflado **1,60x** (385,6 medido
> agora, mesma população): aquela medição rodou com o servidor do LLM ao lado, nos
> mesmos 4 núcleos.

### 41.2 O @3 anômalo: real, e não é bug

O `gte` ganha o @1 (+15,8 pp) e perde o @3 (78,9 vs 84,2). Quatro hipóteses, todas
testadas em `exp_por_pergunta.py` (19 perguntas, mesmo pool denso-20):

| hipótese | resultado |
|---|---|
| ruído | **não é só ruído**: 3 pioram, 4 melhoram (ranks 3→5, 2→3, 3→4) |
| fp16 | **culpado**: o fp32 reproduz exatamente 78,9 |
| empate numérico | **não**: 0 empates nas três configurações |
| truncamento | **não**: `gte-fp32` e `gte-fp32-t512` dão @3 idêntico |

O gte é melhor em separar o fundo do topo e pior em consolidar o primeiro lugar.
E truncar em 512 **piora o @1** (63,2 → 57,9) sem melhorar nada — a janela de 8192
*está* ajudando, então `gte-fp32-t512` está descartado.

---

## §42 — A CASCATA: 43 pipelines, uma fronteira, e um teto que era só do @5  ✅ MEDIDO (2026-10-15)

Pergunta de origem: dá para aumentar a acurácia no top-3 **e** reduzir latência?

### 42.1 AFerramenta que tornou a pergunta barata

`CrossEncoder.predict` aplica **sigmoid por par**, nunca softmax por lote. Logo
`score(q, d)` não depende de quais são os outros candidatos, e a ordem dentro de
qualquer subconjunto é *exatamente* a ordem global. Conferido empiricamente:
25 scores comparados entre pool-20 e top-5, **0 divergências**.

Isso permite **simular** qualquer cascata a partir dos scores sobre os 20, sem rodar
nada. `exp_cascata.py` + `exp_fronteira.py` (43 pipelines) rodam em segundos a partir
de `data/sweep/scores_cascata.npz`.

> Erro de processo: a primeira versão **não salvou os scores** e perdeu 200 s de
> compute num `NameError` na linha seguinte. O cache em disco entrou depois.
> Lição: quando o passo caro é uma inferência de 3 minutos, ele vai para disco
> **antes** da próxima linha de análise.

### 42.2 Minha hipótese estava errada — e o motivo importa

Eu previ `mmarco5->gte` = @1 63,2 / @3 84,2, ou seja, "herdar o @3 do mmarco e o
@1 do gte". Saiu @1 63,2 / **@3 78,9**.

O erro:arguei que "gabarito no top-3 do mmarco ⇒ gabarito no top-3 da cascata".
Falso — a cascata **reordena** o top-K do mmarco, e o gabarito pode sair de 3 e ir
para 5. O @3 de uma cascata não é o @3 de nenhuma das pontas; é o conjunto delas.

### 42.3 O achado que responde à pergunta: **o teto do @3 é 89,5% e é alcançável**

O "89,5% é o piso" do §41 era verdade do @5 e **falso do @3**.

| pipeline | @1 | @3 | @5 | rerank |
|---|---:|---:|---:|---:|
| mmarco-20 *(produção)* | 47,4 | 84,2 | 89,5 | 1.331 ms |
| gte-20 | 63,2 | 78,9 | 89,5 | 8.927 ms |
| `mmarco2->gte` | 57,9 | 84,2 | 89,5 | 2.224 ms |
| `mmarco4->gte` | 63,2 | 78,9 | 89,5 | 3.117 ms |
| **`RRFparcial K=5`** | **57,9** | **89,5** | **89,5** | **3.563 ms** |

43 pipelines medidos, **4 não-dominados** — o resto é estritamente inferior em alguma
métrica e não melhor em nenhuma. Três deles chegam no teto do @3, e nenhum dos três é
caro: `RRFparcial K=5` custa **2,7x menos** que a RRF completa (3.563 vs 10.258 ms) e
entrega exatamente as mesmas métricas.

`RRFparcial K=5` = o mmarco ordena os 20, corta nos 5 melhores, o gte reordena **só
esses 5**, e a RRF funde a lista do mmarco com a lista do gte. O gte deixa de ser um
segundo opinionista completo e vira um **desempatador de elite** — que é a função que
ele demonstrou ser boa.

Isso é coerente com Jacob et al., *Drowning in Documents* (arXiv 2411.11767), que mede
que rerankers **degradam** quando pontuam mais candidatos: eles são treinados com
poucos negativos e se dispersam. E com Zhang et al. (arXiv 2607.27523), cujo
*Hierarchical Reranker* reporta +6,5% de NDCG@20 para exatamente esta forma
"modelo pequeno corta, modelo grande desempata".

### 42.4 A leverage de latência: `top_k_final` pode cair de 5 para 3

Custo marginal de TTFT (medido, `exp_contexto.py`, teto 4096): **0,79 ms por char**,
base 0,91 s. Chunk de 450 palavras ≈ 1215 chars ≈ **0,96 s de TTFT cada**.

| `top_k_final` | TTFT | @3 alcançável |
|---|---:|---|
| 5 | ≈ 5,7 s | 89,5 (só com a fusão) |
| 3 | ≈ 3,8 s | 89,5 (só com a fusão) |
| 1 | ≈ 1,9 s | 63,2 |

**Com a fusão, `top_k_final=3` não custa nada em cobertura** — @3 = @5 = 89,5 — e
corta ~1,9 s. Com o mmarco sozinho, `top_k_final=3` **perde 1 pergunta** (84,2 vs
89,5), porque o @3 dele não é o teto.

Ou seja: **a fusão é o que torna o top-3 barato.** Essa é a razão de escolher a fusão
que não depende do teste de significância.

---

## §43 — O teste que eu não tinha feito, e o que ele diz  ⚠️ CORRIGE A CERTEZA DO §42

`exp_estatistica.py`. Com n = 19, o IC de Wilson de 95% do @1 tem **±20 pp**:

| pipeline | @1 | IC 95% |
|---|---:|---|
| mmarco-20 | 47,4 | [27,3 — 68,3] |
| gte-20 | 63,2 | [41,0 — 80,9] |
| RRFparcial K=5 | 57,9 | [36,3 — 76,9] |

Os três intervalos **se sobrepõem quase inteiramente**. Teste de sinais exato contra
a produção:

| pipeline | @1 | p |
|---|---|---:|
| gte-20 | 3 ganha / 0 perde | 0,250 |
| RRFparcial K=5 | 2 ganha / 0 perde | 0,500 |
| mmarco4->gte | 3 ganha / 0 perde | 0,250 |

**Nenhum pipeline é estatisticamente significantemente melhor que a produção.**
O melhor p é 0,25.

E o dado mais duro: entre `RRFparcial K=5` e a produção, **15 de 19 perguntas têm
posição idêntica**. A escolha de pipeline muda o resultado em **4 perguntas de 19**.

### O que sobrevive ao teste

1. **A direção é consistente.** Nenhum dos 43 pipelines nunca regride o @1 contra a
   produção; os movimentos são todos para o mesmo lado. Mas eles vêm todos das mesmas
   3–4 perguntas, então não são 5 evidências independentes.
2. **O `@3` de 89,5% é 1 pergunta.** Não é um achado, é um empate.
3. **O que não depende da estatística:** `@3 = @5 = 89,5%` nas fusões. Cortar
   `top_k_final` de 5 para 3 não tira nada do prompt. Isso é aritmética, não
   inferência.

### A regra que isso impõe

Com n = 19, não dá para **medir** qual reranker é melhor — só dá para **medir** que
eles são próximos. Numa escolha que o dado não resolve, a resposta não é apostar no
que parece melhor: é **usar os dois**. A fusão não precisa ser a melhor para vencer;
precisa não ser a pior, e o @1 dela fica entre os dois sem nunca cair abaixo de nenhum.

Isto **não** é um argumento contra o §41. É um limite do que o §41 pode afirmar.

---

## §44 — O que a pesquisa externa eliminou (e o que ela eliminou por milagre)

Pesquisa feita para achar arquitetura que aumente acurácia sem latência. Quatro
familias inteiras foram **descartadas com fonte**, antes de gastar CPU:

| técnica | o que a fonte diz | veredito |
|---|---|---|
| **HyDE / multi-query / RAG-Fusion** | "os ganhos de recall são frequentemente neutralizados pelo reranking e pelo orçamento de contexto"; +0,89 s de overhead; "custo adicional sem melhoria material" (arXiv 2603.02153, deploy real). E: "multi-query com RAG-Fusion dá melhora negligível sobre BM25" (arXiv 2604.01733) | ❌ **Não fazer.** Duas fontes independentes, uma delas em produção |
| **reranker maior (Qwen3-Reranker-4B)** | melhor nota de MTEB-R (69,76), 4B params | ❌ 4B em CPU i5 = inviável |
| **ColBERT / late interaction** | resolve custo de cross-encoder, não falta de recall | ❌ ataca o problema errado |
| **Contextual Retrieval (Anthropic)** | −49% de falha de retrieval, mas **custo de indexação** (LLM por chunk) | ⏸️ 2192 chunks com gemma local; ganho real, custo offline. Backlog, não agora |

O que **sobrou** e é coerente com o §42: cascata de dois estágios (§42.3), e
*orçamento adaptativo* por query — SAGE (arXiv 2608.08237) mostra que `k` fixo é
desalinhado com SLO de produção, e que `k` dinâmico corta o P95 de 5,6 s para 3,6 s
com 2 pp de perda. No nosso caso o sinal já existe: **a margem entre o score 1 e o
score 2 do mmarco** diz se a pergunta é fácil. Não medido ainda.

**A restrição que nenhuma fonte remove:** nunca medimos acurácia de resposta. Tudo
aqui é proxy de recuperação ("o gabarito está no prompt na posição ≤ k"). Com 19
perguntas, um eval end-to-end não teria poder de detecção para separar 5 pp.

---

## §45 — Top-k do bekko 30-60: a intuição estava certa, e mesmo assim não paga  ✅ REFUTADO (2026-10-16)

Pedido: *"aumentar o top-k do bekko para algo entre 30-60, que talvez permita
acurácia maior no topo"*.

### 45.1 Onde estão as 2 perguntas que faltavam

`exp_pool_recall.py` varre o corpus inteiro (2190 chunks) e mede o ranque denso
do gabarito de cada pergunta:

| k | recall do denso | o que entra |
|---|---|---|
| 5 | 89,5% | — |
| 10 | 89,5% | nada |
| 20 | 89,5% | nada (o pool de produção) |
| 30 | 89,5% | **nada** |
| 50 | 94,7% | **#5**, no ranque denso **50** |
| 59+ | **100%** | **#18**, no ranque denso **59** |

A intuição bateu no alvo: **#5 está no rank 50, #18 no rank 59** — o topo da
faixa 30–60 que foi pedida. Top-k 30–49 não ganha nada; 50–58 ganha uma; ≥59
ganha as duas.

### 45.2 O custo tem duas parcelas, e elas não se confundem

| k | retrieval (encode+busca) | mmarco | gte |
|---|---|---|---|
| 20 | 83,5 ms | 1.332 ms | 8.926 ms |
| 60 | 90,6 ms (**+7 ms**) | 3.996 ms | 26.778 ms |

**A busca densa é praticamente grátis em k**: 83 ms dos 85 são o *encode da
query*; varrer 2190 chunks em vez de 20 é ruído. O custo mora **inteiramente no
reranker, que é linear em k**.

### 45.3 E o recall comprado não converte

`exp_pool60.py`, pool denso-60, mesmo gabarito:

| pipeline | @1 | @3 | @5 | @20 | **@60** | rerank |
|---|---:|---:|---:|---:|---:|---:|
| mmarco-20 *(produção)* | 47,4 | **84,2** | 89,5 | 89,5 | — | 1.332 ms |
| RRFparcial K=5 *(§42)* | 57,9 | **89,5** | 89,5 | 89,5 | — | 3.563 ms |
| mmarco-60 | 47,4 | **78,9** | 78,9 | 89,5 | **100,0** | 3.831 ms |
| mmarco60→gte5 | 57,9 | **73,7** | 78,9 | 89,5 | **100,0** | 6.740 ms |
| RRFparcial K=5 (pool-60) | 57,9 | **78,9** | 78,9 | 89,5 | **100,0** | 6.740 ms |

E o número que mata a hipótese:

| pergunta | ranque denso | posição depois do reranker |
|---|---:|---:|
| #5 | 50 | **42** |
| #18 | 59 | **32** |

O reranker moveu 8 e 27 posições — **e parou no meio do lote**. Ele trata esses
candidatos como trata qualquer outro distrator do fundo. O `@60` sobe a 100%
e o `@3` **cai** de 84,2 para 78,9.

**É o "Drowning in Documents" (arXiv 2411.11767) medido localmente:** os 40
candidatos novos não empurram os 2 novos para o topo — eles **perturbaram a
ordenação do topo** que já funcionava. Mais candidatos pioram o reranker mesmo
quando o gabarito está presente.

### 45.4 Veredito

**Não paga.** Custa +2,5 s (mmarco) ou +5,4 s (cascata) e piora o @3.
A intuição de "onde" estava certa; a de "para quê" não — **achar o gabarito no
pool não é o mesmo que colocá-lo no prompt.**

---

## §46 — A crítica certa: eu não pesquisei qual par funde melhor  ⚠️ LACUNA CONFIRMADA

Pergunta: *"você fez deepsearch para descobrir qual modelo tem melhor fusion?"*.

**Não.** Fudi mmarco + gte porque eram os dois que estavam na máquina. A RRF do
§42 é "a fusão desses dois", não "a melhor fusão possível".

### 46.1 A teoria diz que eu escolhi o eixo errado

Cormack et al. 2009 (o paper original do RRF): *"We conjecture that RRF
outperforms Condorcet because it is better able to harness **diversity within
individual rankings**."*

A regra quantitativa (DIRAC, *JMLR* 2022): *"when combining two scoring
systems, the resulting accuracy is typically better when the input systems are
both relatively accurate **and also diverse**"* — e, decisivo:

> *"It can be more beneficial to choose **two less accurate systems** to fuse
> than two more accurate systems if and only if the correlation is lower."*

Ou seja: **escolhe-se por correlação, não por leaderboard.**

Medido no nosso corpus, o par que eu usei:

| | |
|---|---:|
| Pearson médio | 0,731 |
| Spearman médio | **0,638** |
| discordância no 1º colocado | **11 de 19** |

Diverso o suficiente — e é por isso que a fusão funcionou. Mas:

| | |
|---|---|
| concordância mmarco × gte em #5 | **sim** (ambos errados) |
| concordância mmarco × gte em #18 | **sim** (ambos errados) |

Nas duas perguntas perdidas os dois modelos **concordam entre si e estão errados**.
Isso não é um problema de ordenação entre modelos diferentes — é um problema de
**recall**, e as duas fontes de recall que temos (embedding e cross-encoder)
falham do mesmo jeito porque são o mesmo tipo de modelo.

### 46.2 O que a literatura mede como sendo o eixo certo

Todo paper que reporta ganho real de fusão funde **léxico × semântico**, não
cross-encoder × cross-encoder:

- arXiv 2604.01733: *"BM25 outperforms state-of-the-art dense retrieval on
  financial documents, challenging the common assumption that semantic search
  universally dominates"*
- TREC-COVID (arXiv 2604.13728): *"Dense retrieval captures semantic similarity
  while SPLADE provides exact term matching"*
- Redis, em produção: *"hybrid approaches can improve recall accuracy by 1% to
  9% compared to vector search alone"*
- Sifei, SemEval-2026 3º lugar: RRF(denso, SPLADE-v3) → cross-encoder BGE

E o **#5 é um caso de escola de BM25**. A pergunta é:

> *"Qual o prazo para notificar um caso de SRAG?"*

O gabarito é o chunk 42, cujo **título é ` QUANDO NOTIFICAR?`** e cujo corpo
começa *"Devem ser notificados dentro do prazo de 24 horas…"*. Os termos
decisivos — "prazo", "notificar", "SRAG" — estão **literalmente** no chunk. O
embedding põe isso em rank 50 porque não é um problema de semântica: é um
problema de **string**. BM25 pega na primeira, e custa microsegundos num índice
invertido de 2190 chunks.

**Esta é a tese do §25 ("BM25 de verdade"), agora com alvo e ganho esperados
quantificados: +2 perguntas no prompt, a custo de retrieval ≈ 0.**

### 46.3 O que NÃO fazer com isso

arXiv 2609.22770 alerta que RRF com pesos iguais é o default desplegado "sem
prior denso, sem calibração de escala, e sem nenhuma declaração de quais
hiperparâmetros foram buscados", e mostra que **pesos afinados** vencem o RRF
igual em 20 de 20 unidades indexadas.

Com n = 19, **afinar pesos é overfitting garantido**. Mantém `k = 60` e RRF
simples. É o que o paper chama de default, e aqui ele também é o certo.

---

## §47 — Onde isso deixa a decisão

| pergunta | resposta medida |
|---|---|
| subir o top-k do bekko para 30-60? | ❌ @3 cai de 84,2 para 78,9; custa +2,5 s. Reranker promove #5 de 50→42, #18 de 59→32 |
| a busca densa custa mais com k grande? | ❌ +7 ms de 20 para 60. O encode da query é 83 dos 85 ms |
| fundir dois cross-encoders funciona? | ✅ parcial: Spearman 0,638, discordância no topo em 11/19 |
| qual é a fusão com mais headroom? | **BM25 × denso** — léxico contra semântico, e grátis |
| dá para afinar os pesos da fusão? | ❌ n=19 é overfitting. RRF k=60 |

**Próxima ação, única:** medir BM25 de verdade (§25) fundido com o denso-20,
mantendo o pool do reranker em 20. É a única lever que pode mudar o `@60` de
89,5% → 100% sem aumentar a latência — porque o BM25 é um índice invertido e
custa ~0.

---

## §48 — BM25 real: implementado, medido e integrado (fecha o §25)  ✅ (2026-10-16)

### 48.1 O que foi construído

`src/epidemai/lexical.py` — o recuperador lexical de verdade:

- **bm25s 0.3.13** (Lucene BM25 exato; Kamphuis et al. ECIR 2020; Lù,
  arXiv 2407.03618) — matriz esparsa numpy/scipy.
- **PyStemmer 3.1** (Snowball PT, C) aplicado simetricamente em índice e
  consulta.
- Tokenização: `sem_acento` -> `\b\w\w+\b` — preserva `dt_sin_pri`,
  `cid10` e dígitos; sistema de 2+ caracteres.
- Stopwords: lista de **função** (NLTK, 203). Não se removem palavras de
  conteúdo — tirar "caso" de *"definição de caso de dengue"* mudaria a
  consulta, não o ruído. (O protótipo usava uma lista ad-hoc com palavras de
  conteúdo — "caso", "deve", "forma" — e foi substituída.)
- Alvo: `texto` inteiro (contexto + corpo) — o mesmo campo que o denso
  embute; o prefixo de Contextual Retrieval beneficia os dois canais.

**Bug real encontrado e corrigido na própria manhã**: a ordem do
stemming/dobra importa. Com a dobra ANTES do stem, "notificação" vira
`notificaca` (a regra de sufixo "ação" quebra sem o acento/cedilha) e
"notificado" vira `notific` — o MESMO lema em dois termos, consulta não
casa documento. Correto: Snowball sobre o texto acentuado, dobra no fim.
`_stemmer_portugues` traz a explicação completa.

Integração: `Retriever.buscar_bm25` agora é este índice (build 0,46 s uma
vez por processo; query 0,14 ms mediana). O FTS5 saiu do caminho de leitura
(fica no esquema como legado até a próxima reindexação — reindexar custa
~1 h de docling). `pyproject.toml` declara **bm25s** e **PyStemmer**.

### 48.2 Decisões do deepsearch (com fonte)

| decisão | evidência |
|---|---|
| bm25s, não rank_bm25 | até 500x mais rápido (arXiv 2407.03618); Lucene BM25 exato; só numpy/scipy |
| stemming Snowball PT | bm25s paper: "stopwords e stemming modestly improve"; CLEF 2006 PT (Orengo): +8,9% MAP. MEDIDO aqui: +15,8 pp @1 |
| stopwords de função | lista Elastic/NLTK; o paper do bm25s usa a do Elastic |
| k1=1,5, b=0,75 **sem afinar** | defaults do Lucene/IR book; n=19 não sustenta tuning |
| RRF k=60, sem pesos | Cormack 2009: k=60 near-optimal, "não crítico"; pesos afinados vencem 20/20 (arXiv 2609.22770) mas com n=19 é overfitting |
| eixo léxico×semântico | Quati (arXiv 2404.06976, PT-BR **nativo**): BM25 nDCG@10 0,447; BM25+E5-large **0,636** — o híbrido vence os dois; T2-RAGBench idem |

### 48.3 Medição no corpus (idx_450, 2190 chunks, 19 perguntas)

| configuração | @1 | @3 | @5 | @20 | @50 |
|---|---:|---:|---:|---:|---:|
| **texto(ctx)+stem+stop** | **52,6** | 57,9 | 63,2 | 89,5 | **100,0** |
| texto(ctx) sem stem | 36,8 | 57,9 | 63,2 | 89,5 | 94,7 |
| titulo+corpo+stem | 42,1 | 63,2 | 63,2 | 84,2 | 100,0 |

(Valores re-medidos depois da correção da ordem do stemmer de 48.1 —
antes dela, texto+stem dava @1 47,4.)

Contexto: o denso sem rerank faz 52,6 @1 e 89,5 @20 — o BM25 sozinho é
competitivo em @20 e o @50 chega a 100% (o denso precisa de k=60 para isso).
Pergunta-chave do §46: **#5 cai no rank 10 do BM25** (o denso a põe em 50).
O #18 fica no 50 (o denso, 59) — o BM25 sozinho **não** a salva no top-20.

### 48.4 O modelo pedido: `unicamp-dl/mMiniLM-L6-v2-pt-v2` — verificado antes de usar

Pergunta do usuário: *"verifique se é cross-encoder de fato ou bi-encoder"*.
Resposta medida, não lida do cartão:

- `architectures: XLMRobertaForSequenceClassification`; `num_labels: 1`;
  `sbert_ce_default_activation_function: Identity` (a mesma chave que o
  mmarco traz — é marca de export de **CrossEncoder** do ST).
- O repo **não tem** `modules.json` / `1_Pooling/` / `sentence_bert_config.json`
  (os marcadores de bi-encoder).
- Prova funcional: o tokenizer concatena `[CLS] q [SEP] d`; `predict` bate
  com o forward manual do par; trocar "24 horas" -> "72 horas" no DOC muda
  o score (1,142 -> 1,341).
- 6 camadas, 384 dims, janela **512**; ~18 ms/par no smoke (mmarco-L12:
  ~67 ms/par).
- **Armadilha real**: o tokenizer declara `model_max_length=514` e o XLM-R
  estoura (`index 514 out of bounds for dimension 1 with size 514`) em
  documentos longos — o ST trunca no valor do tokenizer, não na janela do
  modelo. Correção dupla: `max_length=512` explícito nos experimentos e
  guarda automática no `Retriever` (corta em `max_position_embeddings-2`
  quando o default do tokenizer excede a janela real).

Ele entra no benchmark como o reranker **PT-específico** no lugar do
mMiniLM multilíngue (no nosso stack, o `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`).
Benchmark do híbrido com ele: §49.

---

## §49 — Híbrido medido de ponta a ponta: RRF(BM25,denso) + mMiniLM-PT-v2  ✅ ADOTADO (2026-10-16)

### 49.1 O que foi medido

`exp_hibrido.py` (inferência) + `exp_fronteira_hibrida.py` (pós-processo
puro sobre o cache `scores_hibrido.npz`). Pools: dense-20, RRF-20/30/40
(união de BM25-20 com denso-20, k=60). Rerankers: **pt-v2** (unicamp),
mmarco (referência) e gte (2º estágio). Gabarito: as mesmas 19 perguntas.

| | medido |
|---|---|
| cobertura do pool | denso-20 = 17/19 (89,5%) · RRF-40 = **18/19 (94,7%)** — o extra é o #5 |
| overlap denso∩BM25 | 9,4 de 20 docs por pergunta (união ≈ 30,6) |
| #5 | BM25 rank **10**, denso rank 50; no pool RRF-40 entra em 14º |
| #18 | BM25 rank 50, denso rank 59 — **fora dos dois top-20**, logo fora da união |
| ms/par | pt-v2 **34,1** · mmarco 87,5 · gte 551,7 (nesta rodada; §42 mediu 446 p/ o gte) |

### 49.2 A fronteira (top_k_final=5 no prompt)

| pipeline | @1 | @3 | @5 | @10 | rerank |
|---|---:|---:|---:|---:|---:|
| denso-20 + mmarco *(produção antiga)* | 47,4 | 84,2 | 89,5 | 89,5 | 1751 ms |
| denso-20 + pt-v2 | 42,1 | 84,2 | 89,5 | 89,5 | **683 ms** |
| **RRF-20 + pt-v2 (adotado)** | 42,1 | 84,2 | 89,5 | **94,7** | **683 ms** |
| RRF-20 + mmarco | 47,4 | **78,9** | 89,5 | 89,5 | 1751 ms |
| RRF-20 + pt-v2 2→gte | **63,2** | 84,2 | 89,5 | 94,7 | 1786 ms |
| RRF-20 + pt-v2 3→gte | **63,2** | 84,2 | 89,5 | 94,7 | 2338 ms |
| denso-20 + gte5→mmarco | 47,4 | **89,5** | 89,5 | 89,5 | 11 471 ms (§42: 9259) |
| denso-20 + RRF(mmarco,gte) completa | 57,9 | **89,5** | 89,5 | 89,5 | 12 784 ms (§42: 10258) |

### 49.3 Correção: o "89,5 por 3563 ms" do §42 era FANTASMA

O §42 fechou com `RRFparcial K=5 → @3 89,5 por 3563 ms` e daí veio a
promessa do §47 ("com a fusão @3 = @5, então top_k_final=3 é grátis").
Re-medido agora dos MESMOS scores em cache, varrendo kk ∈ {1,5,20,60} e
todos os K: **`RRFp K=5` dá @3 84,2 nos quatro valores de kk** — o 89,5
não reproduz. Os ÚNICOS braços que tocam 89,5 no @3 são os que passam o
**gte sobre o pool inteiro** (gte5→mmarco, RRF completa): **9,3 a 12,8 s**,
não 3,6 s.

Consequências (todas as decisões que dependiam do número errado):
- **top_k_final=3 NÃO é grátis**: em todo pipeline abaixo de 9,3 s o @3 é
  84,2 e o @5 é 89,5 — cortar para 3 tira 1 pergunta do prompt. Mantido 5.
- O "ponto barato do teto" do §42 não existe. O teto do @3 custa ~9,3 s.

### 49.4 O que foi adotado (e por quê)

```
BM25-20 (0,1 ms)  ┐
                  ├→ RRF k=60 → pool 20 → mMiniLM-L6-v2-PT-v2 (34,1 ms/par)
denso-20 (83 ms)  ┘                                        → top-5
```

- **pt-v2 no lugar do mmarco**: mesmo @3/@5, 2,6x mais barato (683 ms contra
  1751 ms de rerank). Perde 1 pergunta no @1 — ruído de n=19 (§43).
- **Fusão ligada** porque com o pt-v2 ela é gratuita e **melhora a
  cobertura** (17/19 → 18/19, @10 89,5 → 94,7) sem tocar no @3/@5.
  **Com o mmarco ela regride** (@3 78,9, perde a pergunta 3) — quem trocar
  o reranker tem de refazer esta tabela.
- **Cascata 2º estágio disponível e DESLIGADA** (`EPIDEMAI_RERANK_2`):
  pt-v2 2→gte dá @1 63,2 pelo mesmo custo do mmarco solo de antes. Não é o
  default porque o @1 não entra no prompt (vão 5 chunks) e as 3 perguntas
  de ganho não são significativas (§43).
- Medido no banco de PRODUÇÃO: **730 ms por consulta quente** (antes
  ~1834 ms com o mmarco).

### 49.5 O que continua perdido — e por quê

O **#5 entra no pool e não entra no prompt**: o pt-v2 o coloca na 7ª, o gte
não promove. Terceira vez que o mesmo padrão aparece (§45 no pool-60: 50 →
42; §42 no denso-20: ausente). **Recall de pool não vira prompt** — o
reranker reordena o meio do lote com a mesma indiferença.

O **#18 continua fora**: BM25 rank 50 e denso rank 59 escapam dos dois
top-20. Só um pool profundo o traz, e o pool profundo degrada (§45).
Para ele a lever ainda é o reranker, não o pool.

### 49.6 Arquivos tocados

`src/epidemai/lexical.py` (novo) · `retrieval.py` (BM25 real, guarda de
janela, cascata opcional) · `config.py` (defaults medidos + knobs BM25 +
2º estágio) · `pyproject.toml` (bm25s, PyStemmer) · `compose.yaml`
(pt-v2, janela 512, fusao=rrf) · `experiments/exp_hibrido.py` e
`exp_fronteira_hibrida.py` (novos) · `data/sweep/scores_hibrido.npz`,
`hibrido.json`, `hibrido_fronteira.json`.

## §50 — Até onde dá para chegar no @5: 18/19 por três caminhos, 19/19 por nenhum  ✅ MEDIDO (2026-10-16)

Pergunta: *"seria possível obter 100% no top-5?"* Resposta medida: **não** —
das **204 configurações** da fronteira (§49 + varredura), **zero** chegam a
19/19; 24 chegam a 94,7. Mas o caminho fixou três coisas que mudam o estado
do projeto:

1. a anotação da pergunta 18 estava **errada**, e o corpus TEM a resposta
   (§50.1);
2. com o corte do pool removido essa resposta **entra no prompt**: @5 vai de
   89,5 para **94,7** e o @10 para **100** (§50.4 — adotado);
3. o miss restante (#5) é discriminação semântica que **nenhum dos três
   rerankers** fecha; as configurações que o resgatam **trocam** a pergunta
   perdida em vez de reduzir o erro (§50.3/§50.5).

### 50.1 A anotação da #18 estava errada — e o corpus TEM a definição

"Qual a definição de caso de dengue no Brasil?" estava anotada com
`[1362, 1372, 1373]` (CARACTERÍSTICAS GERAIS + sinais de alarme + grave) e a
nota dizia *"nao ha secao 'definicao de caso de dengue' no corpus"*. **É
falso**: existe `#1398 "Caso suspeito de dengue"` no índice de produção (e
`#1397` no `idx_450` do sweep) com a definição literal — *"Deve apresentar
febre (alta, podendo variar de 38ºC a 40ºC), usualmente entre dois e sete
dias, e duas ou mais das seguintes manifestações: exantema, mialgia/artralgia,
cefaleia/dor retro-orbital, petéquias/prova do laço positiva, leucopenia..."*.
As 3 anotadas antigas **não aparecem em nenhuma das 204 configurações** (BM25
rank ~50, denso rank ~59: fora dos dois braços de 20); a definição real é
BM25 rank 20.

Correções aplicadas: `data/perguntas_dominio_v2.json` (o arquivo alinhado à
produção — ids 42/43/152/484/1362 conferidos um a um) passa a apontar
`#1398` com a nota corrigida; `data/sweep/gab_450.json` fica como registro
histórico e os scripts do sweep aplicam a correção em código
(`GABARITO_CORRIGIDO = {17: [1395..1399]}` nos 4 scripts novos).
`data/perguntas_v2_gabarito.json` (o desalinhado do §32) segue pendente de
remoção/regeneração — no banco de produção o id 1355 aponta para
"}CRITÉRIOS IMUNOLÓGICOS" de paracoccidioidomicose.

### 50.2 Validade dos números

O harness foi validado antes de concluir: com o gabarito corrigido, a linha
`atual` do experimento de entrada **reproduz a fronteira do §49 exatamente**
(42,1 / 84,2 / 94,7 / 100). Isso pegou dois bugs que teriam virado conclusão:
pares ordenados por chunk e lidos por bloco (escores embaralhados) e posição
do ouro via `next()` sobre `set` (pega ouro arbitrário em pergunta com vários).
n=19: 1 pergunta = 5,3 pp; nada abaixo de ±20 pp é significativo (§43).
Scripts novos (pós-processo puro sobre caches, inferência só onde indicado):
`exp_peso_lexical.py`, `exp_ce_entrada.py`, `exp_fusao_entradas.py`.

### 50.3 A entrada do cross-encoder: breadcrumb × corpo

O `texto` é `contexto` (breadcrumb "Guia X. Capítulo > Seção.") + corpo; em
chunk curto o breadcrumb é ~1/3 dos tokens. Medido com o mesmo pt-v2 no pool
união (gabarito corrigido; §42 = ouro da pergunta 5, #1397 = da 18):

| entrada do CE | @1 | @3 | @5 | @10 | #42 | #1397 | perde @5 |
|---|---|---|---|---|---|---|---|
| `texto` (atual) | 42,1 | 84,2 | **94,7** | 100 | 9º | 5º | 5 |
| corpo | 42,1 | 73,7 | 73,7 | 89,5 | **3º** | 14º | 7, 8, 9, 18, 19 |
| título+corpo | 57,9 | 78,9 | 78,9 | 100 | 6º | 7º | 5, 15, 18, 19 |
| título limpo+corpo (sem rodapé) | 57,9 | 78,9 | 78,9 | 100 | 7º | 7º | 5, 15, 18, 19 |

As visões são **complementares**: o breadcrumb identifica o guia (sem ele
perdem-se 3 perguntas), o corpo discrimina (o #42 sobe de 9º para 3º).
Fusões testadas — soma z com pesos 0,3–0,85, max/min, RRF de visões, resgate
assimétrico `z_atu + λ·relu(z_corpo − z_atu)` com portão BM25-20 e/ou
`gte ≥ 0`: **todas trocam a pergunta que falha**. As melhores:

| fusão | @1 | @3 | @5 | perde | #42 | #1397 |
|---|---|---|---|---|---|---|
| `max(z)` `texto`+corpo | 47,4 | 78,9 | 94,7 | **19** | 4º | 5º |
| resgate λ=0,75 + portão BM25-20 | 47,4 | 84,2 | 94,7 | 19 | 4º | 5º |
| soma z w=0,7 | **63,2** | 84,2 | 89,5 | 18, 19 | 5º | 6º |
| `z_atu + 0,5·z_gte` | **63,2** | 84,2 | 94,7 | 5 | 10º | 5º |

(`z_gte` custa 551,7 ms/par — inviável no pool; a linha entra como registro
do que o gte agrega de @1.) Também refutados nesta rodada: filtro de "chunk
quebrado" (título com `}`/backtick: cobertura 18/19 → 14/19 — **muitos ouros
TÊM `}`**); peso do BM25 na fusão 1,5–3,0 (com corte 20 o @5 não muda;
aumenta só a latência); blends com o mmarco (idem).

### 50.4 O corte do pool (adotado)

A resposta da #18 é o **último** item da união RRF (33/33) e o corte em 20 a
descartava antes do reranker. Varredura do corte (pt-v2, gabarito corrigido):

| corte | @1 | @3 | @5 | @10 | perde @5 | rerank |
|---|---|---|---|---|---|---|
| 20 (config antiga) | 42,1 | 84,2 | 89,5 | 94,7 | 5, 18 | 683 ms |
| 32 | 42,1 | 84,2 | 89,5 | 94,7 | 5, 18 | 1021 ms |
| **≥33 / sem corte** | 42,1 | 84,2 | **94,7** | **100** | **5** | 1044 ms |

Com a anotação ANTIGA o @5 fica 89,5 em qualquer corte — a melhora inteira
vem de a resposta real existir no gabarito. O pt-v2 promove `#1397`/`#1398`
da última posição para a 5ª; o prompt da dengue passa a levar a definição
(ainda atrás de 4 chunks ruins: óbitos, confirmado, manifestações,
referências). Alternativa equivalente medida: peso BM25 1,5 × corte 30 —
mesmo @5, mas @10 94,7 (o corte descarta caudas de outras perguntas); por
isso o sem-corte, que é também **sem re-tuning de peso com n=19**. Adotado:
`EPIDEMAI_TOPK_POOL=0` (default) = união inteira; `=20` volta ao antigo.

### 50.5 O que sobrou — e o que 100% exigiria

Miss único: **#5** ("Qual o prazo para notificar um caso de SRAG?"; ouro
#42, 9º). O distrator `#154` *"ENCERRAMENTO DE CASOS DE SG... notificados...
prazo de até 60 dias"* tem as **três** palavras da pergunta (`prazo`,
`notificação`, `Srag`) e ganha dos três rerankers (pt-v2 +7,6 no distrator
contra +1,5 no ouro; mmarco −2,7 no ouro). Não há sinal lexical que separe
"notificar" de "encerrar": os dois chunks contêm "notific". As configurações
que resgatam o ouro:

| mecanismo | @5 | perde | custo |
|---|---|---|---|
| pt-v2 7→gte no pool 20 | 94,7 | **18** (fora do pool 20) | 4544 ms |
| resgate do corpo + portão BM25-20 | 94,7 | **19** | +1 passada do CE |
| `max(z)` texto+corpo | 94,7 | **19** | +1 passada do CE |

No pool 20 o K da cascata é faca: K=6 → 89,5, K=7 → 94,7, K=8 → 89,5 — o
"100%" do #5 existe em **exatamente um** ponto de uma grade, com 4544 ms, e
ainda assim perde a #18 naquele pool. Nos 204: #42 no top-5 em **1**
configuração, #1397 em **23**, **ambos em nenhuma**. Nenhum resgate foi
adotado: trocar 1 pergunta em n=19 (5,3 pp) não é ganho estatístico (§43), e
os que custam +1 passada do CE conflitam com o objetivo de latência. A
hipótese honesta para 100% é o **leitor**, não o ranqueador: nenhum
cross-encoder ≤305M disponível separa notificar/encerrar com margem; a
alternativa é verificação de resposta pelo LLM (outra inferência por
consulta).

### 50.6 Arquivos

`config.py` (`top_k_pool` + tabela atualizada) · `retrieval.py` (pool sem
corte) · `data/perguntas_dominio_v2.json` (anotação da dengue) ·
`experiments/exp_peso_lexical.py`, `exp_ce_entrada.py`,
`exp_fusao_entradas.py` (novos) · `data/sweep/scores_ce_entrada.npz`,
`ce_entrada.json`, `fusao_entradas.json`, `peso_lexical.json` (novos).

### 50.7 fp16: o default do torch não é o default do modelo  ✅ CORRIGIDO

Verificado no caminho de código de produção (`Retriever._ce`), não assumido:
bekko **fp32**, pt-v2 **fp32**, `gte-multilingual-reranker-base` **fp16** — o
gte declara `torch_dtype: float16` no próprio config e sai em meia precisão
mesmo com `torch.get_default_dtype() == float32` e sem CUDA. Nesta CPU
(AVX2+VNNI, sem FP16 de hardware) isso custa 4,6x (§41): a cascata gte K=10
media **21,4 s/query** a 250 palavras e **36,0 s** a 450 em fp16; em **fp32
são 5173 ms e 7986 ms** (4,1x e 4,5x mais rápidos). O `exp_chunk.py` sempre
passou `model_kwargs={"dtype": "float32"}` nos ATIVOS; o
`exp_chunk_prod.py` esqueceu, e o **`retrieval.py` nunca passou** — quem
ligasse `EPIDEMAI_RERANK_2=<gte>` pagaria o penalty em silêncio.

Corrigido: `EPIDEMAI_RERANK_DTYPE` (default `float32`) em `config.py`,
aplicado em `Retriever._ce` via `model_kwargs` (vale para os dois estágios);
e o `exp_chunk_prod.py` agora **aborta** se algum cross-encoder carregar em
fp16, porque a medição seria inválida. No registro: o `gte8192` de
`sweep.json` (52,4 s/query) também é **fp16** — a linha `gte-fp32-*` do
mesmo arquivo é que é comparável.

### 50.8 Tamanho de chunk no pipeline real  ✅ MEDIDO (fecha o §23)

Ver §23. Resumo: **450 palavras fica**, e a curva tem **platô de 450 a 600**.
Abaixo de 450 degrada (@5 89,5 a 350 e 84,2 a 250; a definição de dengue deixa
de ser recuperada a 250 e a 350). Acima de 450 nada muda de forma
significativa: @5 94,7 e @10 100 em 450/512/600, latência plana
(1208/1273/1155 ms), truncagem na janela do CE plana (~25%). A cauda longa é
insensível ao `MAX_PAL_CHUNK` (máximo 4763–4831 tokens de 150 a 600 —
`fatiar()` trabalha por unidades de tabela). Chunk menor cabe melhor na
janela do reranker (7,1% de truncagem a 250) e mesmo assim perde 3 perguntas.
Custo do gte: 5173 ms a 250 contra 7986 ms a 450, sempre 4,3× ou mais o custo
do pt-v2 sozinho — e em **fp32** (§50.7).

### 50.9 A segunda anotação errada: a #5 também respondia no prompt  ✅ CORRIGIDO

Com a §50.1 (dengue) corrigida, o miss único era a pergunta 5 — e a
auditoria de rótulo achou o mesmo defeito: a nota dizia **"unico chunk com o
prazo"**, e é falso. A resposta (24 h para notificar caso de SRAG) está em
três lugares do corpus:

| chunk | onde | posição no pool (pt-v2, produção) |
|---|---|---|
| `#42` | "` QUANDO NOTIFICAR? ... prazo de 24 horas" (canônico) | 9 |
| **`#8`/`#9`** | tabela do guia: *"No contexto de Srag por covid-19: **notificação em até 24 horas** no sistema"* | **4** |
| `#345` | *"Srag ... **notificação imediata, ou seja, em até 24 horas**"* (Sivep-Gripe) | 18 |

`data/perguntas_dominio_v2.json` passou a `[8, 9, 42, 345]`. Sem isso, o
sistema estava sendo medido como errado **enquanto entregava a resposta certa
na 4ª posição** — o mesmo critério da pergunta 1, que tem 3 gabaritos porque
a definição de SG aparece em 3 lugares. Com os dois rótulos auditados, o
pipeline de produção medido em `data/epidemai.db` (§50.12) fecha em
**@5 = 100,0% (19/19)**.

### 50.10 Deduplicação do pool: por corpo SIM, por título NUNCA

O corpus repete chunk entre guias e dentro da mesma seção ("Confirmado por
critério laboratorial" ×2, "REFERÊNCIAS" ×4, "ENCERRAMENTO DE CASOS..." ×2) e
esses gêmeos disputam vaga no prompt. Medido no pool de produção:

| dedup | pares/consulta | @1 | @3 | @5 | @10 | veredito |
|---|---|---|---|---|---|---|
| nenhum | 30,6 | 42,1 | 84,2 | 94,7 | 94,7 | base |
| **corpo normalizado** | 28,7 | 42,1 | **89,5** | **100,0** | **100,0** | **adotado** (`EPIDEMAI_POOL_DEDUP=1`) |
| título (cap+título) | 27,4 | 42,1 | 78,9 | 94,7 | 94,7 | ❌ perde a pergunta 15 |
| ambos | 26,6 | 42,1 | 84,2 | 94,7 | 94,7 | ❌ idem |

A chave é o **corpo** normalizado (minúsculo, sem acento, sem citação
"(Brasil, 2020o)", sem pontuação, 300 chars). Por **título** é nocivo e o
motivo é instrutivo: "REFERÊNCIAS" e "CASO SUSPEITO" são títulos de seções
distintas com conteúdos diferentes — colapsá-las **apaga informação real**,
não gêmeo. Custo: um SELECT memoizado por chunk, zero no prompt.

### 50.11 O que a deepsearch trouxe e o que foi refutado (medido)

Foco no modo de falha real (ouro curto, sem âncora temática, distratores com
todas as palavras da pergunta). Todas as medições no pool de produção:

| técnica | fonte | @5 | custo | veredito |
|---|---|---|---|---|
| **expansão de vizinhos ±1 no rerank** (small-to-big) | SCAR/CIKM'26 (arXiv 2606.16661): ±1 → recall 0,967 contra 0,830 do top-5 | **89,5** | 46,0 ms/par (+35%) | ❌ ouro vai 9→7,8 e a pergunta 19 cai |
| **leitor maior** (bge-reranker-v2-m3, 568M, janela 8192) em 2º estágio K=10 |Scaling Laws (arXiv 2603.04816) | **89,5** (ouro em 10º!) | 971 ms/par → **10,9 s/query** | ❌ **três tamanhos de reranker (6/305/568M) discordam do gabarito** |
| cascata gte K=1..10 | §49/§50 | 94,7 (nunca sobe) | 1,9 s a 8,0 s | ❌ só compra @1 (42,1→63,2) |
| Contextual Retrieval (LLM situationaliza cada chunk) | Anthropic (−49% falha; −67% com rerank) | — | LLM por chunk, offline | ⏸️ é **cobertura**, e a cobertura já é 100% @10 |
|vistas do CE (corpo, título+corpo, limpo) e fusões | §50.3 | 73,7–89,5 | 29 ms/par | ❌ complementares, mas a fusão **troca** a pergunta que falha |
| peso do BM25 na fusão / filtro de chunk quebrado / tamanho 250–600 | §50.3/§23 | ≤94,7 | — | ❌ |

**A lei deste eval**: toda intervenção que promove o ouro de uma pergunta
derruba o ouro de outra, porque as 19 perguntas têm distratores
semanticamente adjacentes às suas. E a hipótese "leitura mais forte" está
refutada por três tamanhos de modelo.

### 50.12 A fronteira final — 100% @5 a 1,13 s, e a lâmina de faca do 5º posto

`experiments/exp_producao_19q.py`, gabarito auditado, `data/epidemai.db`
(2192 chunks), 19 perguntas, dedup ligado:

| configuração | @1 | @3 | @5 | @6 | @10 | ms/query |
|---|---|---|---|---|---|---|
| **produção: pool sem corte + dedup** | 42,1 | **89,5** | **100,0** | 100,0 | 100,0 | **1131** (min 806, max 1387) |
| produção sem dedup | 42,1 | 84,2 | 100,0 | 100,0 | 100,0 | 1164 |
| `TOPK_POOL=20` (corte) | 42,1 | 84,2 | 94,7 | 94,7 | 94,7 | 847 |

E a ressalva que não pode ser omitida: **o ouro da dengue fica em 5º com a
pergunta canônica (com acento) e em 6º sem acentos** (margem de 0,21 logit
para o distrator #1413; determinístico — batch 1/4/8 dão o mesmo). Ou seja,
**@5 = 100% é real e sensível a diacrítico; @6 = 100% tem margem.** A
reserva de 2 vagas para candidatos só-lexicais no corte 20 traz a resposta
do SRAG, mas não alcança a dengue (ouro é BM25 rank 20 e denso 37: cauda de
hits de uma faixa só), então o corte de 20 continua custando 1 pergunta.

**Resumo executivo**: 100% no @5 foi alcançado e é medido no banco de
produção, a 1,13 s/consulta (retrieval). Abaixo de 1 s o teto é 94,7%. Se a
prioridade for robustez em vez do número, `top_k_final=6` fecha 100% com
margem por ~1 chunk a mais no prompt.

## §51 — O prefill do gemma: @4 = 100% é alcançável, mas **não é o gargalo**  ✅ MEDIDO (2026-10-16)

Pergunta: *"temos que considerar o prefill do gemma-4-E2B — quanto mais top-k,
mais KV cache e mais latência para o usuário final. Tava pensando em atingir
100% em @4; faz um deepsearch de como alcança essa façanha."*

Resposta curta: **@4 = 100% foi alcançado** (19/19), mas a deepsearch e a
medição do empacotamento mostram que **top-k não é o que decide o prefill**.
O que decide é o **orçamento de caracteres do `build_context`** (§51.4), que
hoje joga fora o 5º chunk em 15 das 19 perguntas. Baixar o top-k economiza
~76 tokens por consulta; um teto por chunk com seleção pela pergunta economiza
**~283 tokens com a MESMA cobertura** e ainda sobe a cobertura.

### 51.1 Onde o @4 estava — e por que os dois misses eram de naturezas distintas

`experiments/exp_at4_prod.py` (novo), índice de produção, gabarito auditado,
dedup ligado:

| dedup | @1 | @3 | **@4** | @5 | @6 | @10 | ms/query |
|---|---|---|---|---|---|---|---|
| **ON** | 42,1 | 84,2 | **89,5** | 100,0 | 100,0 | 100,0 | 1184 |
| OFF | 42,1 | 84,2 | 84,2 | 100,0 | 100,0 | 100,0 | 1197 |

Posições do ouro (dedup ON): `[1,1,3,1,4,3,1,1,2,2,1,1,1,3,2,3,2,5,5]` — duas
perguntas fora do top-4, e **nenhuma das duas é falha do reranker**:

- **#18 (dengue)**: ouro `#1398` em 5º, atrás de `#1416` (óbitos), `#1402`
  (confirmado lab), `#1369` (manifestações) e `#1436 REFERÊNCIAS` — um chunk
  de 3184 chars de **bibliografia**, que é a 4ª vaga do prompt.
- **#19 (influenza)**: ouro `#130/#461` em 5º. Ver §51.2: o gabarito apontava
  para a seção errada.

### 51.2 A terceira anotação errada — mesma classe da §50.1 e da §50.9

A pergunta é *"Quando **iniciar** o tratamento antiviral na influenza?"* e o
gabarito era `[130, 461]` = "MANEJO CLÍNICO". Lendo o corpo:

> "O uso do antiviral está indicado para todos os casos de Srag e casos de SG
> associados com **condições ou fatores de risco** […] devendo ser priorizados
> para o tratamento precoce: gestantes, puérperas, adultos ≥60 anos […]"

Isso responde **para quem**, não **quando**. Único marcador temporal é
"precoce", sem janela. A **janela** que responde "quando" está em três
seções que o corpus traz duas vezes cada (guia integrado × guia vol. 1):

| chunk | seção | frase que responde "quando" |
|---|---|---|
| `#137` / `#468` | 3.5.7 USO DE ANTIVIRAIS NA INFECÇÃO POR INFLUENZA | "**iniciado em até 48 horas** do início dos sintomas" |
| `#133` / `#464` | 3.5.3 SG EM PACIENTES **SEM** condições de risco | "preferencialmente nas **primeiras 48 horas** após o início da doença" |
| `#131` / `#462` | 3.5.2 SG EM PACIENTES **COM** condições de risco | "benefícios, **mesmo se iniciado em até 5 dias** do início dos sintomas" |

Terceira vez que a nota descrevia uma seção que responde **outra** pergunta
(§50.1: "não há seção definição de dengue" — havia; §50.9: "único chunk com o
prazo" — havia três). `data/perguntas_dominio_v2.json` passa a `[130, 461,
131, 462, 133, 464, 137, 468]`, com `#130/#461` mantidos por não estarem
errados. **Esta correção sozinha leva o @4 de 89,5% para 100%** — porque o
reranker punha `#137` em **1º** e `#468` em **2º**: o sistema já entregava a
resposta certa no topo e estava sendo medido como errado.

### 51.3 Filtro de backmatter: 141 chunks de bibliografia fora do pool

`src/epidemai/retrieval.py::_eh_backmatter` + `EPIDEMAI_POOL_SEM_BACKMATTER`
(default ligado). Filtra por **título normalizado** — `referencias`, `sumario`,
`lista de siglas`, `glossario`, `bibliografia` — que é metadado estrutural do
PDF, não heurística sobre o texto.

Verificado no corpus: **141 chunks = 6,4%** de 2192, e **ZERO** deles é gabarito
de qualquer uma das 19 perguntas. Amostra dos corpos: só listas de citação
(`"LIMA-CAMARA, T. N. Emerging arboviruses… DOI: …"`); dos 8 que casam
`\d\.\d+|Quadro`, todos casam **dentro do título da obra citada**, não como
seção. Detector independente por densidade de citação (≥3 marcadores
`DOI:/Acesso em:`/URL por 1000 chars) acha 115 chunks, dos quais 10 não são
titulados REFERÊNCIAS — por isso o filtro é por título, não por densidade.

O efeito no @4 é **zero por si só** (isolado deixa 94,7%) e **fecha 100%
combinado com a §51.2** — o #1436 é justamente o chunk que empurrava a dengue
para 5º. E **reduz o pool**: menos pares para o reranker.

> ⚠️ A tabela abaixo saiu de uma rodada em que um `git checkout` do arquivo de
> gabarito tinha perdido a §50.9 (`#5` = [42] em vez de [8,9,42,345]) e a §50.1
> (`#18` = [1362,1372,1373] em vez de [1398]) — por isso o "produção" dela já
> aparece com @4 94,7. Reexecutada com as três auditorias no lugar, a leitura
> correta é a da §51.8.

| configuração | @1 | @3 | @4 | @5 | cobertura do prompt | ms |
|---|---|---|---|---|---|---|
| produção | 42,1 | 84,2 | 94,7 | 100,0 | 84,2 | 1070 |
| só a #19 auditada | 47,4 | 89,5 | **100,0** | 100,0 | 89,5 | 1161 |
| só o filtro | 42,1 | 84,2 | 94,7 | 100,0 | 84,2 | 1174 |
| **filtro + #19 auditada** | **47,4** | **89,5** | **100,0** | 100,0 | **89,5** | 1163 |

(`exp_at4_front.py`; o "produção" desta tabela já embute o §51.1 corrigido —
o @4 do baseline medido em 89,5% no `exp_at4_prod.py`.)

### 51.4 O achado que responde à pergunta: recall ≠ prefill, e top-k ≠ prefill

`context.py::build_context` empacota por **orçamento de caracteres (6000)** e
`break` no primeiro chunk que não cabe. Consequência medida nas 19 perguntas
com o top-5 de produção:

- o 5º chunk **só entra no prompt em 4 das 19** perguntas (média de **3,47**
  chunks por consulta, não 5);
- trocar top-5 por top-4 economiza **306 chars ≈ 76 tokens** por consulta —
  porque o 5º já era cortado de qualquer forma;
- **duas perguntas recuperam o ouro e ele é cortado antes do LLM** (#5 e #18):
  recall@4 = 100% e cobertura = **89,5%**.

É exatamente o modo de falha descrito em **"Recall Is Not Enough: A
Reader-Context Diagnostic for Budget-Constrained RAG"** (arXiv 2607.00725):
a métrica que importa é **answer-in-context** — se a resposta sobrevive ao
empacotamento —, não recall@k no conjunto recuperado. O paper mede 27% das
perguntas com recall@5 perfeito perdendo a resposta no packing.

`experiments/exp_packing.py` (retrieval 1099 ms/query, orçamento 6000):

| empacotamento | cobertura | chunks/prompt | chars | tokens~ |
|---|---|---|---|---|
| top-3, sem teto | 89,5 | 2,79 | 3937 | 984 |
| **top-4, sem teto** | 89,5 | 3,26 | 4433 | 1108 |
| **top-5, sem teto (produção)** | **89,5** | **3,47** | **4739** | **1185** |
| top-6, sem teto | 89,5 | 3,47 | 4739 | 1185 |
| top-5, orçamento 8000 | 89,5 | 4,26 | 6268 | 1567 |
| top-5, teto 1500/chunk | 89,5 | 4,79 | 5145 | 1286 |
| top-5, teto 1200/chunk | 89,5 | 5,00 | 4966 | 1241 |
| **top-5, teto 1000/chunk** | **89,5** | 5,00 | 4166 | **1042** |
| **top-5, teto 800/chunk** | **89,5** | 5,00 | 3609 | **902** |
| top-5, teto 600/chunk | 89,5 | 5,00 | 2948 | 737 |
| **top-8, teto 900/chunk** | **94,7** | 7,11 | 5512 | 1378 |
| top-10, teto 700/chunk | 94,7 | 8,42 | 5665 | 1416 |

O teto por chunk é **query-aware**: quebra em sentenças e fica com a janela
contígua de ≤ teto chars de maior sobreposição com os termos da pergunta (o
corte ingênuo da cabeça fica como fallback quando não há sobreposição). É a
"query-aware compression" que a literatura mede como muito superior ao
truncamento pela cabeça — retenção de 100% da precisão full-context contra
1,8–14,3%, com diferença significativa por teste de McNemar em todos os
orçamentos (nac7/tooltrim, n=62 + piloto com LLM real).

**A leitura que importa**: `top-5 + teto 800` entrega **89,5% de cobertura —
igual à de hoje — com 902 tokens em vez de 1185 (−24%)**, e ainda cabem 5
chunks em vez de 3,47. O `top-8 + teto 900` **sobe a cobertura para 94,7%**
(sobe o #5) por 1378 tokens. Nenhum desses precisa do @4.

### 51.5 O que a deepsearch trouxe, e o que foi descartado

| técnica | fonte | efeito aqui | veredito |
|---|---|---|---|
| **answer-in-context** como métrica | arXiv 2607.00725 | lembra: @4 100% ≠ cobertura 100% | ✅ **adotado como métrica** |
| **teto por chunk, janela query-aware** | nac7/tooltrim; ACC-RAG (EMNLP-F'25) | **−24% de tokens, cobertura igual** | ✅ **candidato a adoção** |
| empacotamento por orçamento (submodular / ILP) | arXiv 2607.00725 §5; IEEE 11536996 | otimiza além do corte por ordem | ⏸️ o teto por chunk já dá o ganho, sem solver |
| reranker generativo (Qwen3-Reranker) | LangChain/CheckThat!25 | decodificação em CPU | ❌ inviável no orçamento |
| BM25F / SPLADE no lugar do BM25 | SemEval-2026 (3º lugar) | sem chunk BM25F pronto | ⏸️ ganho pequeno contra 2 recovers |
| pré-computar KV cache dos chunks (TurboRAG/RAGCache) | EMNLP'25 / SIGMOD'26 | exige reescrever o servidor LiteRT-LM | ⏸️ longo prazo, ortogonal |
| "mais documentos melhora a resposta" | Liu & Zhang (scaling law) | contradicted aqui: 15/19 o 5º não entra | ❌ por construção |

### 51.6 Arquivos

`src/epidemai/retrieval.py` (`_BACKMATTER`, `_eh_backmatter`, `_sem_backmatter`) ·
`src/epidemai/config.py` (`pool_sem_backmatter`) ·
`data/perguntas_dominio_v2.json` (gabarito da #19 auditado) ·
`experiments/exp_at4_prod.py`, `exp_at4_front.py`, `exp_packing.py` (novos) ·
`data/sweep/at4_prod.json`, `at4_front.json`, `packing.json` (novos).

### 51.7 O que fica em aberto

- **O teto por chunk não foi aplicado em `context.py`** — só medido. É a
  mudança com melhor relação economia/cobertura, mas ela altera o que o LLM lê
  e merece uma passada de avaliação de resposta (não só de recuperação).
- A cobertura fica em **89,5%** e não 100%: #5 e #18 precisam de investigação
  própria (o primeiro é o prazo do SRAG atrás de 3 chunks de "encerramento";
  o segundo é a dengue, cujo ouro é o 5º recuperado).
- `top_k_final`: com o teto por chunk, o número que limita deixa de ser o k e
  passa a ser o orçamento. Recomenda-se `top_k_final` alto (8) + teto baixo,
  em vez do contrário.

### 51.8 O número final, medido no índice de produção

`experiments/exp_at4_prod.py`, `data/epidemai.db`, 19 perguntas, **três
gabaritos auditados** (§50.1 dengue, §50.9 SRAG, §51.2 influenza), filtro de
backmatter ligado:

| dedup | @1 | @2 | @3 | **@4** | @5 | @6 | @10 | ms/query |
|---|---|---|---|---|---|---|---|---|
| **ON (produção)** | 47,4 | 68,4 | 89,5 | **100,0** | 100,0 | 100,0 | 100,0 | **1122** |
| OFF | 47,4 | 68,4 | 89,5 | 94,7 | 100,0 | 100,0 | 100,0 | 2202 |

Posições do ouro (dedup ON): `[1,1,3,1,4,3,1,1,2,2,1,1,1,3,2,3,2,4,1]` — **nenhuma
acima da 4ª**, e o `@1` subiu de 42,1 para **47,4** porque o gabarito da #19
passou a incluir `#137`, que o reranker já colocava em 1º.

**O dedup virou load-bearing**: sem ele a #5 cai para 5º (@4 94,7%) porque os
gêmeos de "ENCERRAMENTO DE CASOS…" ocupam duas vagas (`#154` e `#486`, mesmo
texto em guias diferentes). Com a chave de corpo **inteiro** (corrigida na §51)
os dois continuam sendo gêmeos legítimos — a medição anterior, com a chave de
300 chars, é que estava errada.

### 51.9 Resposta direta à pergunta

**"Dá para atingir 100% em @4?"** Sim — 19/19, medido, a 1,12 s de retrieval,
com duas mudanças e nenhuma hyperparâmetro nova: uma auditoria de gabarito
(§51.2) e um filtro de metadado estrutural (§51.3).

**"Mas isso economiza prefill do gemma?"** Só ~76 tokens por consulta, porque
o `build_context` já descartava o 5º chunk em 15 das 19 perguntas (§51.4). O
que economiza prefill de verdade é o **teto por chunk com seleção pela
pergunta**: mesma cobertura com **−24% de tokens** (1185 → 902), ou **+5,3 pp
de cobertura** (89,5 → 94,7) por 1378 tokens com `top-8 + teto 900`.

**E a cobertura não é 100%**: é 89,5%. Duas perguntas recuperam o ouro e ele é
cortado antes do LLM (#5 prazo do SRAG, #18 dengue). Essa é a métrica que
falta fechar — e é ela, não o @k, que decide a resposta do usuário.

---

## §52 — Filtro de backmatter e dedup: **ZERO ganho** medido no holdout de 29  ✅ MEDIDO (2026-10-17)

Duas mudanças de sistema que "deveriam" limpar o pool antes do rerank. `exp_producao_19q`
/ `holdout_30_resultado.json`, **holdout de 29** (mesmo do §49/§50/§51, gabarito escrito
antes da recuperação):

| configuração | @1 | @3 | @4 | @5 | cobertura do prompt | ms/query |
|---|---:|---:|---:|---:|---:|---:|
| baseline (prefixo300, sem filtro) | 86,2 | 93,1 | 100,0 | 100,0 | 93,1 | 2452 |
| **+ filtro de backmatter** | 86,2 | 93,1 | 100,0 | 100,0 | 93,1 | 2412 |
| **+ filtro + dedup por corpo inteiro** | 86,2 | 93,1 | 100,0 | 100,0 | 93,1 | 2429 |

O resultado não é "pouco ganho": é **zero, dígito por dígito** — inclusive a lista de
`posicoes` do gabarito é idêntica nos três casos ([2,1,1,1,1,1,1,4,1,1,1,1,1,1,1,1,1,2,1,
1,1,1,1,1,1,1,4]). Os 141 chunks de bibliografia que o §51.3 contou **não entram no
top-k** em nenhuma das 29 perguntas: o reranker já os rebaixa sozinho.

### 52.1 O que isso NÃO é

Não é prova de que filtro/dedup sejam inúteis em geral — é prova de que **neste corpus,
neste pool e neste holdout eles são um no-op**. E a diferença de `ms_query` (2452 →
2412 → 2429) está dentro do ruído: filtrar e deduplicar antes de reranquear *custa* tempo
e não devolve nada aqui.

### 52.2 Gabarito que muda ≠ sistema que muda (distinção que vale para o registro)

Ao reportar este resultado há duas coisas que se confundem, e a confusão é o erro
clássico deste tipo de trabalho:

- **mudança de gabarito** = mudança de *definição* (a pergunta foi reinterpretada, o
  gabarito reescrito). Não é validável por holdout: se o gabarito muda, a métrica muda
  junto, e qualquer comparação vira circular.
- **mudança de sistema** (filtro, dedup, teto, empacotamento) = validável, porque o
  gabarito fica congelado e as duas pontuações usam a mesma régua.

Tudo neste arquivo respeita isso: o holdout de 29 é o gabarito congelado, e todas as
tabelas acima comparam sistemas contra **ele**. Quando alguma métrica futura "melhorar"
muito, a primeira pergunta a fazer é se o gabarito mudou.

### 52.3 Config morta: `EPIDEMAI_LLM_MAX_TOKENS`

`config.py` tem `llm_max_tokens`, e `llm_client.chat()` manda `max_tokens=900`. A
variável de ambiente **não tem efeito nenhum**: o valor é fixo no cliente, não lido da
config. E o teto real é outro — `llm/config.json` define `max_num_tokens: 6144` no
servidor LiteRT-LM, e o pior caso medido (contexto de ~1300 tokens + 900 de resposta)
fica **folgado**, mas o número é **arbitrário**: o gemma-4 suporta 131.072.

O risco registrado é o **truncamento silencioso**: se algum dia o contexto crescer o
suficiente (o §51 mediu 1522 tokens no pior caso), a soma passa de 6144 e o servidor
corta sem avisar, e o sintoma aparece como "o modelo esqueceu o final do documento" —
parecido com alucinação, sem ser alucinação. Registrado para quando o teto for
revisitado; hoje, com 1522 + 900 = 2422 tokens, há 2,5× de folga.

**Arquivos:** `experiments/exp_producao_19q.py`, `data/sweep/holdout_30_resultado.json`,
`experiments/exp_at4_front.py` (§51.3, os 141 chunks de bibliografia).

---

## §53 — ONNX + int8 no gte: o **experimento** estava errado, o modelo não  ✅ AUDITADO (2026-10-17)

Pergunta que motivou: *"não foram mal configurados?"* Sim — em seis lugares, e um deles
era fatal. Este seção é o registro da auditoria, porque ela muda três números já
publicados e produz a única aceleração real que o gte já teve.

### 53.1 O que a primeira varredura mediu de fato

`experiments/exp_gte_onnx_medir.py` (o sweep de ontem) comparava o ORT com o torch e
deu "ONNX é mais lento, int8 é empate". Todas as conclusõesForam **artefatos de
configuração**:

| # | defeito | consequência |
|---|---|---|
| 1 | **O lado ONNX nunca viu a pergunta.** A referência era `ce.predict([(q, doc)])`; o ONNX tokenizava `tk([d for _, d in lo])` — só o documento. O gte é cross-encoder. | **fatal**: eram duas computações diferentes. Explica sozinho o `Spearman ≈ 0`, sem nenhuma divergência de export. |
| 2 | **Truncamento assimétrico.** Produção roda com `max_length=None` (`model_max_length`=32768, nada é truncado); o ONNX truncava em `max_length=jan`. | handicap contra o ONNX |
| 3 | **Lotes sem *smart batching*.** A produção **reordena os pares por comprimento** antes de tokenizar (confirmado por espionagem do tokenizer: igualdade por multiconjunto, não por ordem); o ONNX recebia lotes na ordem do pool, e um doc de 884 tokens obrigava os outros 7 a encher até 884. | handicap contra o ONNX — **foi o maior dos seis** |
| 4 | **Tokenizador dentro do laço cronometrado** (linhas 147-155). | trabalho igual dos dois lados: dilui o ratio a favor do ONNX |
| 5 | **Amostra = pool da PRIMEIRA pergunta** (o `break` interno estourava 120 no primeiro pool). O 618,1 canônico vem de 29 perguntas. | populações incomparáveis |
| 6 | `torch.set_num_threads()` nunca fixado (ORT recebia `intra_op_num_threads=4`; torch, o default). | descontrolado |

O que estava **certo** (não refeito): pinning `taskset -c 0,2,4,6` = uma thread de cada
um dos 4 P-cores do i5-12450H, sem irmãos SMT e sem E-cores; lotes de 8 como a
produção; `ORT_ENABLE_ALL`; um modelo por vez; servidor do LLM desligado; int8
**dinâmico** (só pesos, sem calibração).

### 53.2 Números corrigidos

`experiments/exp_gte_int8_corrigido.py` (348 pares de 29 perguntas, ordenados por
comprimento, tokenização **espionada e copiada** da produção — não adivinhada):

| motor | ms/par | x torch |
|---|---:|---:|
| torch fp32 (produção) | 382,5 | 1,00x |
| **ONNX int8** | **200,2** | **1,91x** |
| ONNX fp32 | ~0,53x | (morto) |

**Duas hipóteses refutadas por medição:**

- *"o Spearman ≈ 0 era sigmoid saturado"* — **falso**. Os logits vão de −3,33 a +3,34
  com **348/348 valores distintos**; sigmoid disso fica em [0,034; 0,966], longe de
  saturar. A régua estava boa.
- *"o export divergiu"* — **falso**. ONNX fp32 contra torch: `Spearman(logits) =
  1,000000`, `max|dif| = 0,00003`. O artefato de 1.257,8 MB está numericamente exato.
  O fp32 é lento porque o grafo está decomposto em opset 17 e o ORT não funde
  `Attention` — **o gargalo é o runtime, não o formato nem o export**.

### 53.3 Fidelidade do int8: o que ela custa

Pool inteiro (789 pares, 29 perguntas):

| métrica | torch fp32 | ONNX int8 |
|---|---:|---:|
| @1 | 82,8 | **75,9** (−2 perguntas) |
| @3 | 96,6 | 96,6 (idêntico) |
| @5 | 100,0 | 100,0 (idêntico) |
| top-1 igual | — | 89,7% (26/29) |
| Spearman por pergunta | — | mediana 0,9247 (min 0,678, p10 0,852) |

O `@1` cai em 2 perguntas e o `@3/@5` **não se move**. O conjunto de candidatos que
entra no contexto é o mesmo; o que muda é **qual** candidato ganha a primeira
posição — e isso só importa quando o corte do orçamento é duro (`break`), porque um
top-1 errado encurta o contexto cedo. No modo do braço B (`pula` + teto 400) a
cobertura do int8 **bate exatamente com a do fp32**.

### 53.4 Cobertura e custo (orçamento 900 tokens)

| configuração | cob `break` | cob `pula`+400 | rerank ms | total ms |
|---|---:|---:|---:|---:|
| pt-v2 (produção) | 86,2 | **93,1** | 1.069 | 4.648 |
| pt-v2 → gte-int8 K=2 | 79,3 | 93,1 | 1.470 | 5.048 |
| pt-v2 → gte-int8 K=3 | 79,3 | **93,1** | 1.670 | 5.241 |
| pt-v2 → gte-int8 K=5 | 82,8 | **96,6** | 2.070 | 5.656 |
| pt-v2 → gte-fp32 K=3 | 82,8 | 93,1 | 2.217 | 5.796 |
| pt-v2 → jina K=5 (§49) | 89,7 | 96,6 | 3.153 | — |

Custo = `pool_médio (27,2) × ms/par` + `K × ms/par`, com o termo do LLM
(574 ms fixos + 3,59 ms/token de prefill, medidos).

> 🔴 **Estas linhas foram medidas COM teto por chunk (`capo=400`), e a §54.7
> mostrou que teto por chunk não compra cobertura e CORTA o gabarito** (números
> preservados 89,9% → 70,6%). A tabela foi refeita com `capo=None` — a mesma
> métrica de cobertura, no regime correto de empacotamento. A conclusão de
> custo (abaixo) não muda; os números de cobertura mudam.

### 53.5 Veredito: o gte **continua descartado**, agora por medida

- **`K=3` morre sem discussão**: 93,1 = 93,1 do braço B, por +601 ms. Zero ganho.
- **`K=5` é a única que sobe** (96,6 = +1 pergunta = 3,45 pp), por +1.008 ms.
  Abaixo da barra de significância do §43 (±20 pp) — é a mesma troca da jina,
  agora por **1,52x menos** (2.070 ms contra 3.153 ms).
- O **int8 em si é uma vitória real e isolada: 1,91x no reranker**, e é o único
  resultado positivo do gte em todo o projeto. Ele muda o *preço* do fracasso
  (o `K=5` custaria 3.153 ms com jina e 2.070 ms com gte-int8), **não a decisão**.

Fica registrado para quem revisitar: se algum dia o objetivo passar a ser ordenação de
topo (`@1`) em vez de cobertura a orçamento, o int8 é o candidato — ele é 1,9x mais
barato e custa 2 perguntas de @1 num holdout de 29.

### 53.6 O que o ORT fez com o artefato (`exp_gte_fusoes_ort.py`)

| | antes | depois |
|---|---:|---:|
| nós | 2.072 | **682** (−1.390, −67%) |
| `DynamicQuantizeLinear` + `MatMulInteger` | 50 + 50 | **50 `com.microsoft.DynamicQuantizeMatMul`** |
| `Gelu` / `SkipLayerNormalization` / `LayerNormalization` | 12 / 0 / 25 | 12 / 12 / 13 |
| `Constant` | 641 | dobrados (constant folding) |
| domínios | `""` | `""` + `com.microsoft` |

Os 50 pares de quantização foram **fundidos no kernel int8 do próprio ORT** (caminho
VNNI, que é para onde o `avx_vnni` desta máquina aponta) e 641 constantes foram
eliminadas. Ou seja: **o 1,91x foi medido no caminho rápido**, não no lento — é quase
o teto deste artefato. Nenhuma fusão de `Attention`, coerente com opset 17.

### 53.7 Armadilhas novas (para não repetir)

- **JSON devolve chave int como string.** `orcamento_cache.json` tem
  `modelos[motor][conjunto]` = lista por pergunta, cada uma `{chunk_id: score}` com a
  chave **string** após o round-trip; o pool usa **int**. O rekey explícito + `assert`
  está em `exp_gte_int8_cobertura.py`. **O mesmo bug está latente em
  `exp_orcamento_tokens.py:fase1`** — o caminho de cache ("fase 1 pulada") nunca foi
  exercitado e quebra no primeiro `ordem_de`.
- **A produção reordena os pares por comprimento.** Qualquer medição de reranker que
  alimente o ONNX com lotes na ordem do pool paga padding que o torch não paga. Isso
  custou 1,94x no número do int8 (388,7 → 200,2 ms/par) **sem** mudar modelo nenhum.
- **`ce.predict` reordena e o seu timing é o da produção.** Medir o ORT "junto" com
  ele sem replicar a reordenação é medir coisas diferentes.

---

## §54 — O gargalo da espera é o silêncio, não o trabalho  ✅ MEDIDO + IMPLEMENTADO (2026-10-17)

### 54.1 Streaming: a mesma resposta chega 3x antes

`llm_client.py` fazia `stream: False` e esperava a resposta inteira. O trabalho
estava sendo feito — só não entregue. `exp_streaming_ttft.py`, 3 perguntas, servidor
LiteRT-LM no ar:

| | não-stream | stream: 1º token | stream: total | texto idêntico |
|---|---:|---:|---:|:--:|
| q1 | 4,0 s | **1,00 s** | 3,7 s | ✅ |
| q2 | 4,6 s | **1,05 s** | 4,3 s | ✅ |
| q3 | 3,5 s | **1,01 s** | 3,4 s | ✅ |

**2,5–3,5 s de espera eliminados (71–77% do tempo total)** e o tempo total até
*melhorou* — streaming não é truque de relógio, é entrega antecipada. E o texto
acumulado é **idêntico** nos três casos: se não fosse, streaming seria regressão de
qualidade, não melhoria de latência, e teria de ser rejeitado.

Mede-se o primeiro chunk **com conteúdo**, não o primeiro `delta` — o primeiro
`delta` traz só `role` e conta o handshake do SSE, não o modelo (o erro do
`exp_prefill_decode.py`, §51).

Implementado: `LlmClient.chat_stream()` itera; `chat()` passou a acumular o stream,
então **todo consumidor existente** (pipeline, experimentos, §51) passa a ter a
mesma saída com metade da espera, sem mudar uma linha de quem chama.

### 54.2 Teto do servidor: 6144 → 8192

`llm/config.json` tinha `max_num_tokens: 6144`, um número arbitrário (§52.3). O
gemma-4 suporta 131.072. Elevado para 8192: o pior caso medido é 2422 tokens
(1344 de contexto + 900 de resposta + instruções), então hoje havia 2,5× de folga
mesmo no teto velho — a mudança é **folga contra crescimento futuro**, não um
ganho hoje. Com o §53/§54 o contexto caiu para 748 tokens, o pior caso desce para
~1830.

### 54.3 Correção do braço B: o ganho é de latência, não de cobertura

`exp_bracoB_codigo.py` rodou o **código de produção** (`build_context` de verdade,
não a réplica do `exp_orcamento_tokens.py`) nas 29 perguntas do holdout:

| variante | cobertura | tok mediana | tok p90 | tok max | blocos |
|---|---:|---:|---:|---:|---:|
| ANTIGO (break, 6000 chars, sem teto) | **93,1** | 1344 | 1443 | 1591 | 3,0 |
| BRAÇO B (pula, 3400 chars, teto 1500) | **93,1** | **748** | 838 | 899 | 2,0 |

**−44,3% de contexto, −2.140 ms de prefill, cobertura IDÊNTICA.**

Isto corrige a leitura que eu tinha: o "86,2 → 93,1" da tabela do §53.4 compara
contra uma produção **hipotética de 900 tokens**. A produção real usa 6000 chars ≈
**1344 tokens**, e nesse orçamento ela **já fazia 93,1**. Então o braço B não
compra cobertura: ele entrega **a mesma cobertura com 44% menos contexto**. É um
ganho de latência puro, sem troca de qualidade — que é exatamente o que a
otimização de empacotamento deveria ser.

A cobertura de chunk não é a mesma coisa que qualidade de resposta: o teto de 1500
chars **trunca o corpo** dos chunks (preservando a citação, para o bloco continuar
auditável). Se o corte apagar a frase que contém o número do gabarito, a cobertura
continua 93,1 e a resposta piora. Essa validação é o §54.4.

### 54.4 O que o teto custa (ou não) — resposta de ponta a ponta

`exp_e2e_resposta.py`, braços `A_producao` (antigo, explícito) e `D_bracoB_codigo`
(os defaults novos), 29 perguntas, LiteRT-LM real, `max_tokens=900`,
temperatura 0,1. Mede: gabarito presente no contexto, gabarito **truncado** pelo
teto, números do gabarito que chegaram à resposta, abstenções, números sem lastro,
tokens de prompt.

**Armazenado em** `data/sweep/e2e_resposta.json`; o script foi corrigido para
`build_context(hits, limite_caracteres=6000, teto_caracteres=None, modo="break")`
no braço A — porque `build_context(hits)` sem argumentos **já é o braço B**, e a
chamada sem parâmetro teria feito "produção" virar silenciosamente o candidato.
O switch `EPIDEMAI_E2E_BRACOS` roda só os braços necessários.

### 54.5 Falso alarme: o health check

`LlmClient.disponivel()` sonda `{llm_url}/models`, e `llm_url` já termina em `/v1`
(`config.py:182`), então a rota está certa. O LiteRT-LM responde 404 em `/models` e
200 em `/v1/models`; com o `/v1` da config, o probe funciona. **Nenhuma mudança
feita aqui** — o que enganou foi um teste meu escrito à mão sem o `/v1`.

**Arquivos:** `src/epidemai/llm_client.py` (stream), `src/epidemai/context.py`
(§54.3), `llm/config.json` (§54.2), `experiments/exp_streaming_ttft.py`,
`experiments/exp_bracoB_codigo.py`, `experiments/exp_e2e_resposta.py`,
`data/sweep/streaming_ttft.json`, `data/sweep/bracoB_codigo.json`.

### 54.6 Confirmação do pinning (o que a auditoria do §53 reviu)

O `Makefile` já avisava — e a auditoria confirma: esta máquina tem **12 CPUs
lógicas** (`i5-12450H`: 4 P-cores com HT + 4 E-cores), e `NUCLEOS=0,2,4,6` pega
**uma thread de cada um dos 4 P-cores**, sem irmãos SMT e sem E-cores. Já há
medição no `Makefile` de por que: com 8+ threads dá THREADPOISONING (2,1 docs/s
contra 4,5 docs/s). O `torch.set_num_threads(4)` do §53 e o
`intra_op_num_threads=4` do ORT estão alinhados com isso — e é por isso que
qualquer número de latência deste projeto só vale com `taskset -c 0,2,4,6`.

---


### 54.7 — O teto por chunk **não compra nada** e **corta o gabarito**  ✅ CORRIGIDO (2026-10-17)

O `exp_e2e_resposta.py` acusou 3 "números sem lastro" no braço D — **todos na
#25** (quimioprofilaxia contra influenza). Isso não era alucinação: na #25 o
`num_ctx` caiu de 14 para 7, exatamente pela metade. A hipótese a testar era
"o teto de 1500 chars cortou o corpo do chunk **onde está o gabarito**, e o
modelo citou números que já não estavam no contexto".

`exp_teto_gabarito.py` mede sem chamar o LLM (30 ms por pergunta, não 3 s):
para cada chunk do gabarito que **entrou** no contexto, se o corpo inteiro
entrou e se os **números** que ele contém sobreviveram.

| variante | cobertura | gab no ctx | intactos | cortados | nº preservado | tok (med) |
|---|---:|---:|---:|---:|---:|---:|
| `break` 6000, **sem** teto (antigo) | 93,1 | 27 | 27 | 0 | **89,9%** | 1344 |
| `pula` 3400, teto **1500** | 93,1 | 27 | 18 | **9** | **70,6%** | 748 |
| `pula` 3400, **sem** teto | **82,8** | 24 | 24 | 0 | 71,4% | 740 |
| `pula` 3400, teto 2500 | 89,7 | 26 | 22 | 4 | 79,8% | 735 |
| `pula` 4600, teto 3000 | 93,1 | 27 | 25 | 2 | 89,1% | 996 |
| **`pula` 4600, sem teto — ADOTADO** | **93,1** | **27** | **27** | **0** | **89,9%** | **1000** |
| `pula` 6000, sem teto | 93,1 | 27 | 27 | 0 | 89,9% | 1345 |

**O teto é csrf de cobertura**: economiza 8 tokens e corta 9 dos 27 chunks do
gabarito. Os números sobreviventes por chunk cortado: **#9 6/9, #18 6/8,
#21 7/9, #25 10/21, #26 3/5** — a resposta é literally cortada ao meio, e o
bloco continua "presente" porque a citação sobreviveu ao corte. **Pior modo de
falhar: parece funcionar** — a cobertura de chunk não se move (93,1) enquanto o
conteúdo some.

**Quem compra cobertura é o `pula`, não o teto**: sem teto e com orçamento
menor (3400) a cobertura cai a 82,8% porque um chunk grande come o orçamento
todo; com `pula` e teto, o orçamento é preenchido com mais chunks — inclusive
truncados, o que é pior do que parece.

**O ponto Pareto é `pula` 4600 SEM teto**: mesma cobertura (93,1%), mesmos
números intactos (89,9%, zero cortes) do `break` de 6000, com **344 tokens a
menos** (~−1,2 s de prefill). 6000 sem teto é literalmente o antigo
(1345 ≈ 1344 tokens), e abaixo de 4600 perde cobertura.

**Mudar em `context.py`**: `ORCAMENTO_CARACTERES = 4600`,
`TETO_CARACTERES = None`. O parâmetro `teto_caracteres` continua existindo
(mecanismo real de "não deixar um chunk só consumir o orçamento"), só não é
padrão — e o comentário do código registra a tabela acima, para ninguém
"otimizar" de volta para teto 1500 achando que é graça.

### 54.8 Bug meu no instrumento (registrado porque quase virou conclusão)

A primeira versão de `exp_e2e_resposta.py` calculava "gabarito presente" por
`c in d["ids"]`, mas os braços montados com `build_context` (A e D) guardam
**citações** em `ids`, não ids de chunk. Resultado: o braço D saiu com
`gab pres = 0,0%` — o que, lido sem contexto, pareceria "o braço B destrói a
cobertura". Não era: era o teste. Corrigido para conferir por texto do corpo
(que é o que `build_context` produz), com o caminho por `ids` como
alternativa para os braços que empacotam ids.

O detalhe que salvou: o `num_ctx` **independe** desse teste, e ele já mostrava
a queda para metade. Um instrumento com uma coluna quebrada ainda carrega
colunas boas — mas só se elas forem lidas separadamente, e é por isso que a
primeira leitura do resultado foi comparada pergunta a pergunta em vez de
pelo agregado.

**Arquivos:** `experiments/exp_teto_gabarito.py`,
`data/sweep/teto_gabarito.json`, `src/epidemai/context.py` (§54.7),
`experiments/exp_e2e_resposta.py` (§54.8).

---

## §55 — Streaming no backend: `/perguntar-stream`  ✅ IMPLEMENTADO (2026-10-17)

O §54.1 mediu o ganho no cliente LLM cru. Para ele existir de verdade para o
usuário, o backend precisa repassar os deltas. Implementado em três camadas,
**sem quebrar nada que já existia**.

### 55.1 O que foi acrescentado (tudo novo, nada alterado)

| camada | arquivo | o que faz |
|---|---|---|
| cliente | `llm_client.py` | `chat_stream()` — itera `delta.content` do SSE |
| pipeline | `pipeline.py` | `responder_stream()` — gerador de eventos do pipeline |
| guard | `guard.py` | `verificar_parcial()` — regex sobre o prefixo |
| API | `api.py` | `POST /perguntar-stream` — SSE |

`/perguntar` **não mudou**: `chat()` agora acumula `chat_stream()`, ou seja,
mesma resposta, metade da espera percebida, contrato idêntico. O caminho de
streaming é **aditivo** — se o SRAGBack não o conhecer, segue usando o outro.

### 55.2 O protocolo e por que o guard vai no `fim`

```
data: {"tipo":"inicio","n_hits":8,"fontes":[{...}],"contexto_chars":4178}
data: {"tipo":"delta","texto":"A cobertura"}
data: {"tipo":"aviso_guard","provisorio":true,"numeros_sem_lastro":["95,5"]}
data: {"tipo":"delta","texto":" vacinal é"}
data: {"tipo":"fim","resposta":"...","selo":"DOCUMENTAL","guard":{...}}
data: {"tipo":"latencia_total_s","valor":9.84}
```

**O `inicio` vem antes do 1º token de propósito**: as fontes e o nº de hits
chegam assim que a recuperação termina, o que permite ao frontend mostrar a
auditoria enquanto o modelo ainda está escrevendo. Medido, o `inicio` chega em
~0,9 s e o 1º token em ~1,0 s — 0,1 s de janela, e é o suficiente para o
frontend trocar "carregando" por "consultando [Fonte 1..3]".

**O `guard` definitivo vai no `fim`** porque ele verifica a resposta inteira e
**não reescreve** (§49). Em streaming, reprovar no meio exigiria reescrever
texto já entregue ao usuário — o que a regra proíbe. Então o frontend pode
exibir por alguns milissegundos um número que o veredito vai reprovar; o
evento `aviso_guard` (provisório) existe para dar sinal antes, e o `fim`
carrega o veredito que decide o selo.

`verificar_parcial` é deliberadamente **mais rigoroso** que `verificar`: no
texto parcial não se aplica a exceção dos inteiros de 1-2 dígitos, porque um
`9` pode completar para `9,5%`. Ele **não reprova** — só informa.

### 55.3 Falha no meio do stream

`LlmIndisponivel` no meio não vira 502 (o corpo já começou): vira um evento
`fim` com `selo: "PARCIAL"` e o guard do que foi entregue. Resposta truncada
marcada como parcial é auditável; resposta truncada marcada como `DOCUMENTAL`
não é. Sem nenhum token recebido, vira `SEM_RESPOSTA` (RN06).

### 55.4 Limitação pré-existente do guard, encontrada testando

O `NUMERO` do guard é regex sobre **string**, então o contexto com `1.234` e a
resposta com `1234` não casam e o guard acusa número sem lastro. Isso é
anterior a este trabalho e **não** foi corrigido aqui: mudar o `NUMERO` altera
o comportamento do `/perguntar`, que tem veredito de produção medido (0 números
sem lastro em 29×3 respostas). Fica registrado como pendência própria, com a
correção possível (normalizar separador de milhar antes de comparar) e o
cuidado (mudança em código que tem resultado publicado).

**Arquivos:** `src/epidemai/api.py`, `src/epidemai/pipeline.py`,
`src/epidemai/guard.py`, `src/epidemai/llm_client.py`,
`experiments/exp_api_stream.py`, `data/sweep/api_stream.json`.

---

## §56 — E2E do braço B: o prefill cai 22%, a latência total depende do que o modelo **escreve**  ✅ MEDIDO (2026-10-17)

`exp_e2e_resposta.py` com os braços `A_producao` (antigo, explícito) e
`D_bracoB_codigo` (defaults novos), 29 perguntas, LiteRT-LM real. O §54.3 mediu
o contexto; este mede a **resposta**.

| | A (produção) | D (braço B) | Δ |
|---|---:|---:|---:|
| cobertura do gabarito no contexto | 93,1% | **93,1%** | 0 |
| chunks truncados pelo teto | 0 | **0** | 0 |
| ctx tokens (mediana) | 1344 | 1000 | **−25,6%** |
| prompt tokens do servidor | 1525 | 1184 | **−22,4%** |
| **números sem lastro** | **0** | **0** | 0 |
| **abstenções** | **0** | **0** | 0 |
| tokens de RESPOSTA (soma, 29q) | 4.691 | **11.325** | ⚠️ |

**A qualidade é preservada em tudo**: mesma cobertura, zero cortes, zero
número sem lastro, zero abstenção. A diferença pareada em `num_ctx` aparece em
**uma** pergunta das 29 (#29, 4→5 números — o D traz **mais** contexto útil
que o A, porque o `pula` aproveita o chunk que cabia). Na precisão de números
na resposta, D=18,5% contra A=14,8%.

### 56.1 A latência total NÃO caiu, e a causa não é o empacotamento

`ms LLM` mediano: A=14.189 ms, D=14.630 ms (**+3,1%**). À primeira vista o
ganho de prefill evaporou. Não evapora — o que acontece é que **o tempo de
resposta é dominado pela geração, e a geração variou**:

| subconjunto | n | Δ mediano |
|---|---:|---:|
| todas (incluindo outlier) | 29 | **+3,1%** |
| perguntas onde a resposta tem tamanho equivalente (<25 tok de diferença) | **19** | **−962 ms** |
| perguntas onde D escreveu ≥1,3× mais | 4 | +385 s (a #15), +2,6 s, +2,2 s, +0,8 s |

A **#15** gerou **7.060 tokens** no D contra 129 no A — o modelo entrou em laço
de repetição (401,8 s), mas **a resposta veio completa e sem lastro errado**;
não é truncare, é divergência de geração em `temperature: 0,1`. A soma dos
deltas das 28 perguntas normais é **−61.976 ms**; o agregado é que a #15
inverte a mediana.

**Consequência honesta e não-óbvia:contextualizar tudo (46) torna a resposta mais longa, o que consome o prefill economizado.** Reduzir o contexto pode aumentar o tempo total. O ganho do braço B é real e previsível **no prefill** (−341 tokens ≈ −1,2 s); o total depende de um termo que o empacotamento não controla.

**O que não muda**: os três guardrails do §7.1 (zero número sem lastro, zero
abstenção, cobertura igual) — o braço B é seguro com o teto removido.

### 56.2 Correção registrada: `num_ctx` do D ficou igual ao A

O primeiro run do braço B (com teto 1500) acusou queda de `num_ctx` para
~metade. A §54.7explain que o teto cortava o gabarito; **removido o teto, os
números voltam a bater** pergunta a pergunta (19 de 29 com resposta de tamanho
equivalente têm `num_ctx` idêntico). Confirma que o sintoma era o teto, e não
o `pula`.

**Arquivos:** `experiments/exp_e2e_resposta.py`,
`data/sweep/e2e_resposta.json`, `src/epidemai/context.py` (§54.7),
`llm/config.json`.

---

## §57 — Coerência §53 × §54.7: no regime correto, o gte **perde** para a produção  ✅ MEDIDO (2026-10-17)

`exp_gte_int8_cobertura.py` reexecutado com **`capo=None` (sem teto por chunk)**,
que a §54.7 mostrou ser o regime correto de empacotamento. Mesmas 29 perguntas,
mesmos scores já medidos (§53.3), auto-testes passando (`86,2/619`, `93,1/837`,
`89,7/579` — bate com o publicado).

| configuração (900 tokens, sem teto) | cobertura | tok | total |
|---|---:|---:|---:|
| **pt-v2 (produção)** | **86,2** | 861 | 4.734 ms |
| pt-v2 → gte-int8 K=2 | 79,3 | 866 | 5.153 ms |
| pt-v2 → gte-int8 K=3 | **79,3** | 856 | 5.317 ms |
| pt-v2 → gte-int8 K=5 | 82,8 | 858 | 5.724 ms |
| gte int8 solo | 75,9 | 854 | 9.087 ms |
| gte fp32 solo | 86,2 | 857 | 14.057 ms |

**O gte-int8 fica ABAIXO da produção em cobertura** (79,3% vs 86,2% no K=3,
−3,45 pp = **uma pergunta**), custa **+583 ms**, e não compra nada. Com teto,
o K=3 dava 93,1% contra 86,2% da produção — seemingly uma vitória de +2
perguntas. **Era artefato do teto**: o teto empurra mais chunk fracionário para
dentro do orçamento (elevando a cobertura de chunk), mas trunca o corpo — e o
§54.7 mediu que truncar custa os números que o LLM precisa (89,9% → 70,6%
preservados). A "cobertura" que o teto compra é cobertura de cabeçalho.

**A correção do §53.5**: o "K=3 = 93,1% (mesmo do braço B)" que eu citei como
"não compra nada" era na verdade "**perde** para a produção". O veredito do gte
não muda em direção — ele é descartado, agora por um motivo mais forte e mais
limpo (abaixo da linha de base, não apenas sem ganho), mas o número que eu
usei para justificar estava errado.

O que **sobrevive** do §53, sem alteração:
- **ONNX int8 = 1,91x mais rápido que torch** (200,2 vs 394,6 ms/par), com
  fidelidade preservada (@3/@5 idênticos, Spearman 0,9247, overlap@5 = 1,0).
- export ONNX fp32 numericamente exato (`max|dif| = 0,00003`); o gargalo dele
  é o runtime, não o formato nem o export.
- §41 corrigido (§53.8 do arquivo): gte fp32 = 385,6 ms/par, não 10,4.

### 53.8 Correção adicional do §53.5 (ver §57)

O veredito do gte ("descartado") **não muda**, mas o número que o justificava
estava errado: o `K=3` com teto dava 93,1% — seemingly igual ao pt-v2 com
teto — e eu escrevi "93,1 = 93,1, zero ganho". No regime sem teto (§57), o
`K=3` dá **79,3% contra 86,2% da produção**: ele **perde** uma pergunta e
custa 583 ms. A §57 substitui este número.

### 55.5 Medido no serviço real (`exp_api_stream.py`)

Cadeia inteira no ar (índice carregado, LLM disponível, rerank ativo), 2
perguntas:

| | início (com fontes) | 1º token | total `/perguntar` | total `/perguntar-stream` | texto idêntico | guard idêntico |
|---|---:|---:|---:|---:|:--:|:--:|
| q1 | **2,0 ms** | 7,9 s | 20,1 s | 17,0 s | ✅ | ✅ |
| q2 | **1,9 ms** | 10,1 s | 13,3 s | 13,0 s | ✅ | ✅ |

O `inicio` chega em **~2 ms** — praticamente instantâneo, muito antes do 1º
token. É o que permite ao frontend trocar "consultando" por "consultando
[Fonte 1..N]" quase de imediato, e trocar os cards de fonte antes de a
resposta existir. O 1º token em 8-10 s (contra 1,0 s do cliente cru do
§54.1) reflete o **prefill do contexto real** (~1000 tokens) mais a
recuperação, que aqui rodam dentro do mesmo processo — o ganho de percepção
medido no cliente não se transfere 1:1 porque o contexto de produção é maior
que o das 3 perguntas de smoke do §54.1.

O **texto e o guard final idênticos** ao de `/perguntar` é o critério que
valida a implementação: se divergissem, o streaming seria um segundo caminho
de geração e não uma optimiseação do mesmo.

---

## §58 — Onde a cobertura se perde: **recall é perfeito**, empacotamento não  ✅ MEDIDO (2026-10-17)

Até aqui o projeto.optimizou **empacotamento** (§51, §53.4, §54.7) e
**modelos de reranking** (§39-§43, §49, §53), sempre tratando "cobertura" como
uma coisa só. Ela não é. `exp_fronteira_cobertura.py` separa as três causas,
pergunta por pergunta, sobre o holdout de 29:

| causa | o que é | nº |
|---|---|---:|
| **C** — indexação | o chunk do gabarito não existe no banco | **0** |
| **B** — recall | existe no banco, mas não chega ao pool (BM25 ou denso) | **0** |
| **A** — empacotamento | chega ao pool, mas o orçamento não deixa entrar | **2** |

**29/29 gabaritos chegam ao pool, por BM25 E por denso.** Posição do gabarito
no top-10 após rerank:

```
posição 1: 25/29 | posição ≤2: 27/29 | posição ≤4: 29/29
```

As **duas falhas são em posição 4** — exatamente o limite do que cabe no
orçamento (§54.7). Nenhuma das duas é falha de recuperação.

### 58.1 O que isso elimina

**Qualquer investimento em retrieval é dinheiro jogado fora.** Chunking
hierárquico (parent-child), embeddings melhores, hybrids mais sofisticados,
rerankers de topo: todos atacam a causa B, que aqui é **zero em 29**. A §39
gastou semanas atrás do gte por um problema de rerank — e o §53 provou que o
gte não é o gargalo, mas este mapa mostra que **o gargalo nunca foi retrieval**.

Isto também explica por que o `@5 = 100%` do §50 convivia com cobertura de
86,2%: o `@5` mede se o gabarito está entre os 5 primeiros **do pool**, e o
gabarito está no top-4 em 29/29. A cobertura é 86,2% porque **o orçamento
empurra para fora o que está em posição 4** — o `@5` nunca previu isso.

### 58.2 O que sobra (em ordem de custo/benefício medido)

1. **Orçamento de contexto** — é a alavanca direta, e §54.7 já mostrou onde
   está o ponto Pareto (4600 chars). Ganho: −25,6% de tokens, cobertura igual.
2. **Ordem dos chunks** — não muda quem cabe, muda **quem é cortado quando não
   cabe tudo** e **onde o chunk relevante fica**. O *lost in the middle*
   (Liu et al. 2023) mede queda de **15–25 pp** quando a informação está no
   meio, e o pior caso do meio fica **abaixo da acurácia sem documento
   nenhum**. Custo zero em tokens. Testado em §58.3.
3. **Duração da geração** — §56.1 mostrou que o tempo total depende do que o
   modelo **escreve**: o prefill caiu 22% e a latência total subiu 3%. O
   gargalo seguinte é o decode (41,3 ms/token), não o prefill.

**O que NÃO é prioridade**: reranker melhor (§53: o melhor disponível é
dominado), embedding melhor, chunking, compressão de contexto (LongLLMLingua,
Provence, EXIT — todos custam inferência extra para_win um ganho que aqui seria
sobre 2 perguntas de empacotamento), e RAG vs long-context (a §51 já mediu que
o prefill não é o gargalo).

### 58.3 A posição do chunk (insight da literature, medido)

`exp_ordem_contexto.py` compara três políticas com o **mesmo** empacotamento
(`pula`, 4600 chars, sem teto) e o **mesmo** holdout congelado:

| política | cobertura | nº preservado | tok (med) | gabarito no 1º | no último |
|---|---:|---:|---:|---:|---:|
| **A produção (mais relevante no início)** | **93,1** | **89,9%** | 1093 | 25 | 2 |
| B invertido (mais relevante no fim) | **13,8** | 5,0% | 1065 | 0 | 4 |
| C extremos (top-2 nas pontas) | 89,7 | 83,2% | 1068 | 25 | 2 |

**A hipótese da literatura é REFUTADA neste caso.** A receita do *lost in the
middle* ("coloque o documento mais relevante no fim") derruba a cobertura de
93,1% para **13,8%** — uma catástrofe, e por uma razão **mecânica, não do
modelo**:

> O empacotamento (`pula`) é ** guloso em ordem**. Ele percorre a lista e
> descarta o primeiro que não cabe. Inverter a ordem de entrada **inverte quem
> é descartado**: o chunk mais relevante passa a ser o **primeiro a sair**.

A métrica de cobertura mede **quem entra no prompt**, não quem o modelo lê
depois. O *lost in the middle* governa a atenção sobre o contexto **já
montado**; ele não se aplica à etapa que decide o que entra. Aplicá-lo aqui
seria trocar um problema (informação no meio) por um problema muito maior
(informação fora).

A política C (top-2 nas pontas) também perde (89,7%): pelas mesmas mãos, ela
atrasa o segundo chunk, que ainda é melhor que o quarto.

**O que resta da ideia, e é o insight verdadeiro**: a ordem de entrada está
**correta e já é a ótima** para cobertura — o mais relevante primeiro é o que
garante que ele sobreviva ao corte. Se o *lost in the middle* bites, o
antídoto não é reordenar a entrada, é **dar mais orçamento** (§54.7: 4600) ou
**comprimir** — e a compressão aqui custa inferência extra para ganhar 2
perguntas (§58.2).

A cobertura em si não muda — ela é definida pelo orçamento. O que muda é **quem
sobrevive ao corte** e **onde a evidência fica**, e é aí que o *lost in the
middle* atua. A literatura mede a mitigação em **10–20% de acurácia** em
QA multi-documento (colocar o documento mais relevante no fim), que é a mesma
métrica que aqui decide 2 de 29 perguntas.

**Ressalva honesta**: as políticas foram escolhidas por serem publicadas em
modelos grandes (GPT-3.5/GPT-4) e o `gemma-4-E2B` é de 2B — por isso o §58.3
é uma medição, não uma importação de resultado. A refutação, neste caso, não
tem nada a ver com o tamanho do modelo: é estrutural, porque o corte acontece
antes do modelo ver qualquer token.

### 58.4 Como medir cobertura daqui em diante

A métrica de cobertura de chunk (§53) e a de resposta (§56) medem coisas
diferentes, e o projeto jáPagou por confundir as duas (§54.7: teto 400 parecia
comprar cobertura e na verdade cortava números). O mapa de 3 causas é o
guarda-corpo: **qualquer melhoria futura tem que declarar qual causa ela
ataca**, e falhar em `B`/`C` com `B`=0 e `C`=0 é trabalho perdido.

**Arquivos:** `experiments/exp_fronteira_cobertura.py`,
`experiments/exp_ordem_contexto.py`,
`data/sweep/fronteira_cobertura.json`, `data/sweep/ordem_contexto.json`.

---

## §59 — Deepsearch com o filtro de CPU: o gargalo é **banda de memória**, não computação  ✅ MEDIDO (2026-10-17)

A §58 fechou a porta da recuperação (recall 29/29). Esta deepsearch foi feita
com outro filtro: **o que a literatura oferece para uma caixa de 4 P-cores e
7,5 GB de RAM, sem GPU**. A pergunta que guia é do §56.1: o prefill caiu 22% e a
latência total **subiu** 3%, porque o tempo é dominado pelo **decode**
(41,3 ms/token, 89% do total).

### 59.1 O que a literatura confirma para CPU

**A inferência de LLM é *memory-bandwidth bound*** — é a frase que ordena todas
as otimizações de CPU: o processador passa a maior parte do tempo movendo
bilhões de parâmetros para as unidades de compute, não calculando. As
implicações medíveis:

| decisão de CPU | o que a literatura mede | nosso caso |
|---|---|---|
| **1 thread por núcleo físico** | CEUR 2026: o melhor desempenho fica em ~1 thread/núcleo; usar todos os lógicos **reduz** throughput por disputa de FPU e banda | ✅ **já fazemos** — `taskset -c 0,2,4,6` é exatamente isso (o `Makefile` já mediu: 8 threads = 2,1 docs/s, 4 = 4,5 docs/s) |
| **NUMA / afinidade** | larguras de banda caem ~30% quando threads atravessam nós | ✅ irrelevante aqui (socket único) |
| **Prefill é problema de prefill** | *"embedding leva ms, ANN leva dezenas de ms, rerank leva ~100 ms — e o prefill leva **segundos**"* | ✅ **confere**: nossa recuperação é 11% do E2E, o LLM é 89% |

### 59.2 A descoberta que casa com a nossa caixa: **MTP embutido**

O Google embede o *drafter* de **Multi-Token Prediction dentro do próprio
`.litertlm`** — verificado no nosso artefato de 2,59 GB, que contém a tabela
`tf_lite_mtp_drafter`. A Google mede **1,6× para Gemma 4 E2B** com MTP ligado
(o mesmo modelo do projeto), contra 2,2× para o E4B.

**Por que isso é o candidato certo aqui**: speculative decoding costuma ser
descartado em CPU por dois motivos — precisa de um 2º modelo (custa RAM) e o
overhead do draft come o ganho. Embutido no mesmo artefato, **custa zero RAM
adicional** (2,59 GB já estavam carregados) e o único custo é CPU, que é
exatamente o recurso que sobra. E o `llm/config.json` tem
`speculative_decoding: false` — a flag existe, só nunca foi medida.

**Advertência da literatura que vale registrar**: os 1,6–3× são medidos com o
drafter **bem maior** que o alvo e o alvo **distilado** a partir dele. Quem
relata 2B fazendo draft para 9B **sem destilação** mede **nenhum ganho**. Para o
Gemma 4 E2B com MTP embutido o par é da mesma família, o que é a condição
favorável — mas é exatamente por isso que **precisa ser medido, não citado**
(§59.4).

### 59.3 O que a deepsearch eliminou (por quê, com o nosso número)

| técnica | o que promete | por que não aqui |
|---|---|---|
| **Cache de prefixo / prompt caching** | pula o prefill do prefixo compartilhado | o prefixo é o `INSTRUCOES` (**179 tokens**, §51) + citação variável por chunk. O contexto recuperado é o bulk e **não é compartilhável** entre perguntas diferentes. Ganho máximo: 179 de 1000 tokens, e o prefixo tem que ser idêntico byte a byte. |
| **Cache semântico de resposta** | pula o pipeline inteiro | **invisível ao holdout por construção**: medimos **zero** pares de perguntas com >50% de sobreposição lexical (30 perguntas distintas, uma por tema). Nunca dispara na avaliação — logo, **não é mensurável aqui**. É caminho de produção, e medir exigiria log de tráfego real, que não existe. |
| **Prefix caching em GPU** | é o mecanismo padrão | sem GPU: o gargalo é banda de RAM, e manter cache de KV em RAM de 7,5 GB compete com o modelo |
| **RAG vs long-context** (§51 já mediu) | LC vence em qualidade, RAG em custo | já decidido: prefill não é o gargalo |
| **Draft model separado** (llama.cpp mediu 1,83× com draft 0,5B, **0× sem destilação**) | 2–3× | exige 2º modelo em RAM; o MTP embutido é a mesma ideia sem esse custo |

### 59.4 O que está sendo medido agora

`exp_specdec_mtp.py`: mesmo servidor LiteRT-LM, mesmas 4 perguntas reais,
mesmo contexto de produção (§54.7: `pula`, 4600 chars, sem teto), mesma
temperatura (0,1) e `max_tokens` (300); **1 aquecimento + 3 repetições com
mediana** (§53 provou que 1 medição é ruído); primeiro token medido no
**primeiro chunk com conteúdo**, não no handshake; servidor reiniciado entre as
configurações (é config de startup). O `config.json` é restaurado num
`finally` — verificado depois de uma interrupção: **o arquivo voltou ao estado
certo** e nenhum processo ficou órfão.

**Nota de processo**: a primeira tentativa morreu quando a máquina dormiu, e o
script **só gravava o JSON no fim** — perdeu tudo. Corrigido para gravar por
configuração, como o `exp_gte_onnx_medir.py` faz (§53.1).

**Arquivos:** `experiments/exp_specdec_mtp.py`,
`data/sweep/specdec_mtp.json`, `llm/config.json` (a flag).

### 59.5 MEDIDO: MTP entrega **1,18x**, não os 1,6x da Google

`exp_specdec_mtp.py`, mesmo servidor, 4 perguntas reais, `max_tokens: 300`,
`temperature: 0.1`, 1 aquecimento + 3 repetições, mediana:

| configuração | total (mediana) | 1º token (mediana) | ganho |
|---|---:|---:|---:|
| MTP desligado | 58.257 ms | 1.433 ms | 1,00x |
| **MTP ligado** | **49.219 ms** | **1.207 ms** | **1,18x** |

**Ganho de 18% no total e no primeiro token, com zero RAM adicional** — o
drafter é a tabela `tf_lite_mtp_drafter` dentro do próprio `.litertlm` de
2,59 GB que já estava carregado. Não é preciso um 2º modelo, não é preciso
download, não muda nada no `Dockerfile`.

**1,18x e não 1,6x**: a Google mede em hardware próprio (e o E2B em aparelhos
mobile, com cache de modelo na RAM do sistema). Em 4 P-cores de um i5-12450H
com 7,5 GB e swap ativo durante a medição, 1,18x é um resultado honesto e
relevante.

> 🔴 **O 1,18x é E2E, e por isso subestima (medido no §62.20).** Isolando só o
> **decode** com o bench do motor (mesmo prompt, 120 tokens, threads=4):
> **46,7 tok/s com MTP contra 30,5 sem = 1,53x**. O E2E dilui o ganho com o
> prefill e o piso do wrapper, que não mudam com o MTP. O número certo para
> decidir sobre o MTP é o do decode, e ele é melhor do que o doc registrava. A literatura avisa que sem **destilação** do drafter o ganho pode
ser zero; 1,18x diz que o par Gemma-4 E2B/MTP está do lado bom dessa curva —
o MTP do Gemma 4 foi treinado **com** o modelo, não é um modelo à parte.

**Ressalva honesta: 1,18x é resultado de velocidade, e velocidade sozinha não
decide.** O §53 já registrou que um reranker rápido que embaralha o top-5 é
pior que um lento. Faltava a condição que decide a adoção: **o texto gerado é o
mesmo?** Speculative decoding é equivalente *por construção* (o alvo verifica e
corrige a amostragem), mas isso é garantido pelo método, não por esta
implementação — float-point, kernels próprios, CPU com AVX-VNNI. Está sendo medido
em `exp_specdec_fidelidade.py`: mesmo conjunto de perguntas nas duas configs,
comparação **byte a byte** do texto e dos números. **Sem esse resultado, a flag
fica desligada.**

### 59.6 Por que prefix caching foi descartado com número

Calculado, não especulado: o prefixo fixo do prompt são as `INSTRUCOES`, **143
tokens** (medido com o tokenizer do gemma-4). Contra ~1000 tokens de contexto,
isso é 14% do prompt — e o prefixo só é reaproveitável se a pergunta **não**
entrar antes dele, o que a montagem atual não garante. Economia máxima: **513 ms
de prefill**, contra ~4,5 s de decode por resposta. **É 11% do gargalo** — não
justifica mexer, e o servidor LiteRT-LM não expõe essa opção.

**Arquivos:** `experiments/exp_specdec_mtp.py`,
`data/sweep/specdec_mtp.json`, `experiments/exp_specdec_fidelidade.py`.

> 🔴 **CORRIGIDO no §62.9** (ver também §62.8): o **número** deste §59.6 se confirmou — 143 tokens de prefixo fixo, **10,8%**
> do prompt de produção (1.324 tokens), teto de ~0,3-0,7 s. O **motivo**, não:
> "o servidor LiteRT-LM não expõe essa opção" é verdade do `litert-lm serve`
> (confirmado no `--help` do nosso binário) e **falso do runtime**: a biblioteca
> `litert_lm` 0.18.0 do **mesmo venv** expõe `Session.run_prefill`,
> `create_conversation`, `max_output_tokens`, `tokenize` e
> `InputOverflowStrategy`. Medido: o reuso **pula 312 tokens (24%)** no turno 2,
> TTFT **2,37 s vs 3,65 s (−35%)**, e o texto sai **byte-idêntico** ao do
> servidor HTTP. A conclusão "não justifica mexer" continua de pé pelo motivo
> certo — o teto é 10,8% no caminho de pergunta independente — mas a porta não
> está fechada, e sim uma camada abaixo.

### 59.7 ADOTADO: `speculative_decoding: true` — três condições verificadas

A adoção só aconteceu porque as **três** condições passaram, nesta ordem:

| condição | medida | resultado |
|---|---|---|
| 1. **ganho existe** | `exp_specdec_mtp.py` — 3 reps, mediana, mesma máquina | **1,18x** no total e no 1º token |
| 2. **texto idêntico** | `exp_specdec_fidelidade.py` — byte a byte nas duas configs | **4/4 idênticos** (texto e números) |
| 3. **flag é startup config** | sobe/derruba servidor; `finally` restaura | verificado; config e órfãos limpos |

`llm/config.json` agora tem `speculative_decoding: true`. O log do servidor
confirma a ativação: `Using speculative_decoding from config for model
'gemma-4-E2B-it.litertlm': True`.

**Detalhe honesto que a fidelidade revelou**: os `completion_tokens` diferem em
±1 entre as configs (504/503, 1382/1381, 1057/1056) — é o primeiro token sendo
emitido direto quando o draft acerta em cheio, que é o mecanismo do MTP
funcionando. O **texto é idêntico**, que é a condição que importa; a contagem
de tokens é só o contador do servidor.

**Se um dia der problema de qualidade depois desta mudança, a primeira
verificação é desligar esta flag** — ela é uma variável de uma linha e muda o
caminho de geração inteiro.

**Arquivos:** `llm/config.json` (§59.7), `experiments/exp_specdec_fidelidade.py`,
`data/sweep/specdec_fidelidade.json`.

---

## §60 — A CURVA de cobertura: onde estamos, e o preço de cada ponto  ✅ MEDIDO (2026-10-17)

Pergunta direta: *"93,1% de cobertura é bom o bastante?"*. Resposta exige a
curva, não o ponto. `exp_curva_cobertura.py` — holdout de 29, empacotamento
real (§54.7: `pula`, sem teto), gabarito congelado, **os 119 números dos
gabaritos** como denominador (a métrica de conteúdo, não só a de chunk):

| orçamento (chars) | blocos | cobertura | **nº preservados** | tokens | Δ cobertura | Δ prefill |
|---:|---:|---:|---:|---:|---:|---:|
| 3400 | 3,0 | 82,8% | 71,4% | 773 | −10,3 pp | −1.149 ms |
| **4600 (adotado)** | 3,0 | **93,1%** | **89,9%** | 1093 | — | — |
| 6000 | 3,0 | 93,1% | 89,9% | 1393 | **+0,0 pp** | +1.077 ms |
| 8000 | 5,0 | 96,6% | **100,0%** | 1971 | +3,5 pp | +3.152 ms |
| 12000 | 7,0 | 96,6% | 100,0% | 2862 | +3,5 pp | +6.351 ms |
| 20000 | 10,0 | **100,0%** | 100,0% | 4064 | +6,9 pp | +10.666 ms |

### 60.1 Três leituras

**a) O ponto adotado (4600) está no degrau certo.** De 3400 para 4600 a
cobertura sobe **10,3 pp** por 320 tokens. De 4600 para 6000 (o orçamento
antigo) a cobertura **não se move** e custa +1.077 ms — o orçamento velho
comprava exatamente nada. É a explicação numérica de por que o braço B foi
melhor que o `break` de 6000 (§54.7), e a prova de que 4600 não é um número
arbitrário.

**b) O degrau seguinte existe e é caríssimo.** De 4600 para 8000 chars:
**+3,5 pp de cobertura e os números preservados vão a 100%** — por **+878
tokens = +3,2 s de prefill**, ou seja **32% do tempo e2e inteiro** (9,7 s).
Comprar 1 pergunta (3,45 pp) por um terço da latência é a mesma troca que o
gte foi rejeitado por fazer (§53.5). **A recomendação é não subir.**

**c) 100% existe, mas só a 20.000 chars** — o pool inteiro, 10 blocos, 4.064
tokens, **+10,7 s de prefill** (mais que o tempo e2e atual). Isso não é
empacotamento, é despejar o pool. Serve de teto: existe um ponto onde a
cobertura fecha, e ele está além do que a latência permite.

### 60.2 Então 93,1% é suficiente?

**Sim, com uma ressalva declarada.** O critério do projeto (§43, n=29) é que
abaixo de ±20 pp nada é significativo — 1 pergunta = 3,45 pp. As 2 perguntas
que faltam (6,9 pp) estão **abaixo do limiar de significância**, e:

- são **falhas de empacotamento**, não de recuperação (§58: recall 29/29);
- estão ambas em **posição 4 do rerank**, o que significa que o gabarito
  *chegou* e foi cortado pelo orçamento;
- fechá-las custa **um terço da latência** (b) ou **mais que a latência
  inteira** (c).

O risco real de 93,1% não é essas 2 perguntas: é que **uma cobertura de chunk
não é cobertura de resposta**. A §56 mediu o outro lado — dos números que
chegam ao contexto, a resposta carrega uma fração. E a §60 tabela mostra que
mesmo com 100% de chunk, os números preservados *no prompt* são 100%, mas a
**resposta** ainda pode não citá-los. Esse é o degrau seguinte a medir, e ele é
de geração, não de recuperação.

**Arquivos:** `experiments/exp_curva_cobertura.py`,
`data/sweep/curva_cobertura.json`.

---

## §59.8 — Estado atual (2026-10-17, fim da sessão)

O resumo para quem chega agora e não quer ler 2.600 linhas:

**Latência e2e: 9,7 s** (mediana warm, 6 perguntas reais; 17,8 s na 1ª
requisição). Decomposição: recuperar **14,7%**, gerar **85,2%**.
Com streaming, o 1º token chega em **5,1-7,0 s** e o ganho percebido é
**3,4-5,2 s** (mediana 4,2 s) — **corrigido** no §61.1: os "~1,0 s" que
constavam aqui e em três docstrings eram do §55.5, medido com prompt **sem
contexto**, e não descreviam o caminho real.

**Cobertura do gabarito no contexto: 93,1%** (27/29) — no ponto Pareto
medido (§54.7: 4600 chars, `pula`, sem teto). A curva completa está no §60,
e mostra que **+3,5 pp custariam 32% da latência** — não foi comprado.

**Qualidade de resposta** (§56): cobertura igual, **zero número sem lastro**,
**zero abstenção**, 18,5% dos números do gabarito citados na resposta.

**O código tem suíte**: 104 testes de caracterização, 0,5 s, sem modelo nem
LLM no ar — criada no §61.6, depois de o §54.7 ter passado por passar.

**O caminho multi-turno nunca tinha sido medido** (§61.8) — todo experimento
mandava `"historico": []`. Quando foi medido: HTTP 422 na própria saída do
serviço, e o contexto de cada turno anterior re-prefillado (3.213 tokens no
turno 3 contra 1.598). Corrigido: **1º token −6,95 s**.

**O que ficou established neste dia:**
- o gargalo é **geração**, não recuperação (85% do tempo; recall 29/29);
- speculative decoding (MTP) **1,18x**, texto idêntico, adotado (§59.7);
- streaming no backend, texto e guard idênticos (§55);
- **o produto de verdade (multi-turno) não era medido por nenhum
  experimento**, e era onde estava o custo maior (§61.8);
- **seis medições ou afirmações anteriores estavam erradas** e foram
  corrigidas (§53.1 — o sweep ONNX media o doc sem a pergunta; §54.8 — o e2e
  tinha um teste de presença quebrado; §54.7 — o teto destruía o gabarito;
  §56 — o §53.4 media cobertura com teto, que não é o regime real; §61.1 — o
  "1º token em 1,0 s" vinha de um prompt sem contexto e vale 4,2 s no
  caminho real; §61.2 — o `max_tokens` que o cliente mandava era ignorado pelo
  servidor, então o "teto" nunca existiu).

**O que NÃO foi comprado** (e por quê, com número): rerankers mais fortes,
chunking melhor, embeddings melhores, compressão de contexto, prefix caching,
cache semântico — todos medidos ou calculados e fora da curva (§58.1, §59.3,
§59.6).

---

## §61 — Revisão sistemática do código: 6 bugs, 1 suíte que faltava, e um número que mentia

Revisão de leitura de todo o `src/epidemai/` (2.528 linhas) contra a
documentação oficial das ferramentas. Não mudou nenhum default de medição; o
que mudou foi **o código dizer a verdade sobre o que faz**.

### 61.1 🔴 O "1º token em ~1,0 s" estava errado por 8,6×

O §55.5 mediu 1.064-1.115 ms de TTFT, e o número viajou para três docstrings
(`api.perguntar_stream`, `pipeline.responder_stream`, `llm_client.chat_stream`)
e para o resumo de estado. **A medição é real; a extrapolação não era.**

O `exp_streaming_ttft.py` envia:

```python
msgs = [{"role": "user", "content": f"Pergunta: {pergunta}\n\nResponda em 2 frases."}]
```

**Sem contexto.** Sem as `INSTRUCOES`, sem histórico e — o que decide — sem
os ~1.000 tokens recuperados. Prefill de ~30 tokens dá 1,1 s. Prefill de 1.000
tokens não dá.

Remedido no caminho real (3 perguntas, `/perguntar-stream` e `/perguntar` na
mesma pergunta, mesmo LLM, `taskset -c 0,2,4,6`, 2026-10-17):

| | pergunta 1 | pergunta 2 | pergunta 3 |
|---|---|---|---|
| recuperação (`inicio`) | 1,18 s | 1,34 s | 1,17 s |
| **1º token, do POST** | **6,54 s** | **5,10 s** | **6,98 s** |
| total do stream | 10,71 s | 8,54 s | 12,13 s |
| total do não-stream | 11,09 s | 8,59 s | 12,15 s |
| chars da resposta | 620 | 618 | 809 |
| **ganho percebido** | **4,17 s** | **3,44 s** | **5,15 s** |

Três leituras:

1. **O streaming continua valendo — por ~4 s, não ~9 s.** O feature não está
   em questão; o número que o justificava estava.
2. **O stream é de graça.** Os dois totais batem dentro de 0,4 s. Ligar o
   streaming não custa throughput.
3. **O texto é idêntico**: 620/620, 618/618, 809/809 chars. A fidelidade do
   §55.5 se confirma no caminho real, e é ela — não a latência — que sustenta
   a adoção.

E uma correção de leitura que ninguém tinha medido: **o evento `delta` não é
um token.** 41 a 61 `delta` para 618 a 809 chars, ou seja ~12 chars (~3-4
tokens) por evento. Contar tokens por evento dá ~1/4 do valor real — que é
exatamente o tipo de erro que faz um ganho parecer 4× maior.

Os números de total (8,5-12,1 s) batem com `data/sweep/latencia_e2e.json`
(8,5-13,9 s): **nada regrediu desde o §56**. O que estava errado era o
docstring.

### 61.2 `max_tokens` é ignorado pelo servidor — o "teto" do cliente não existe

`llm_max_tokens: int = 6144` estava em `config.py` e não era lido por ninguém.
Investigando por que, medi o parâmetro contra o LiteRT-LM no ar:

```
max_tokens=   8 -> completion_tokens=189   finish='stop'
max_tokens=  64 -> completion_tokens=189   finish='stop'
max_tokens= 900 -> completion_tokens=189   finish='stop'
```

Idêntico nos três. **O LiteRT-LM ignora `max_tokens` no corpo do request.**

Consequência real, não cosmética: o único teto de verdade é
`max_num_tokens: 8192` do `llm/config.json`, do lado do servidor, e o cliente
Python não tem alavanca. A #15 do holdout entrou em laço de repetição e gerou
7.060 tokens — 401,8 s de CPU ocupada, **dentro** do teto do servidor, e
`max_tokens=900` não teria parado nada.

Ações:
- `llm_max_tokens` **removido** de `config.py` (config morta que sugeria um
  teto de 6144 que não existe);
- o `900` virou `LlmClient.MAX_TOKENS_NOMINAL`, com o nome dizendo o que é, e
  a medição no docstring do símbolo.

**Não** foi implementado um teto client-side. Truncar a 900 tokens mudaria o
veredito de `/perguntar` numa pergunta que hoje responde completo (a #15), e
`/perguntar` tem veredito publicado. É decisão de produto, não bugfix — está
registrado aqui como pendência real, com o custo de não fazer nada sendo
~400 s de CPU num caso em 29.

### 61.3 Quatro fontes de verdade para o mesmo par (id, texto)

`SELECT ... FROM chunks ORDER BY id` rodava em **quatro** lugares:
`_chave_cache`, `carregar_embeddings` (duas vezes — uma pro hash, outra pro
encode), `_lexical` (que ainda trazia o `id` junto) e o `SELECT id` que
preenche `self._ids`.

O custo medido era 11 ms por scan — tolerável. O problema não era o tempo: era
que **quatro lugares que precisam concordar não tinham nada que os fizesse
concordar**. Um `ORDER BY` divergente alinharia `self._ids` contra `self._V` e
o sintoma seria similaridade de outro documento, sem nenhum aviso.

Extraído para `_corpus()`, que lê uma vez e devolve `(ids, textos)` — os dois
alinhados por construção. O invariante ficou explícito: **o corpus é congelado
por processo** (já era verdade na prática, porque `_V` e o cross-encoder também
são memo de processo). Junto, uma checagem de forma: um `.npy` de outra
execução deixado no cache compartilhado agora reindexa em vez de devolver
score de outro chunk.

### 61.4 `_similaridade` era memoizada e ninguém consultava

O docstring dizia que `buscar_denso` "calcula o mesmo vetor e o mesmo produto
matricial" e que por isso a memoização existia. `buscar_denso` não consultava
a memoização — recalculava. **O comentário descrevia uma intenção que o código
não tinha**, e o encode da pergunta (~30 ms de inferência em CPU) era pago
duas vezes no caminho `fusao=rrf`, que é o de produção.

Agora os dois passam por `_scores_brutos()`, que memoiza. Um teste conta as
chamadas ao encode (§61.6).

### 61.5 SSE nativa: o que mudou e o que não

`/perguntar-stream` usava um `StreamingResponse` com o framing montado à mão
(`f"data: {json.dumps(...)}\n\n"`). Migrado para `fastapi.sse.EventSourceResponse`
com `yield` direto no path operation.

Ganhos reais:
- **keep-alive**: o `EventSourceResponse` injeta `: ping` a cada 15 s de
  silêncio (`fastapi.routing._PING_INTERVAL = 15.0`). **Honestidade sobre o
  tamanho disto:** o maior silêncio medido é o prefill (5,1-7,0 s), então
  isto é *seguro contra proxy*, não correção de falha observada — nenhum proxy
  com timeout de 30 s+ morre hoje. A diferença apareceria se o prefill
  piorasse ou se o cliente fosse rede móvel.
- **codificação SSE correta**, incluindo o caso multilinha que o `f"data:"`
  manual quebraria;
- **cancelamento**: o caminho nativo fecha o gerador quando o cliente
  desconecta, o que fecha o `with httpx.stream(...)` e para a geração.
  **Medido, não assumido** (2026-10-17, serviço real): abrir o stream, ler 3
  `delta`, fechar o cliente. A requisição seguinte, que não depende da
  primeira, saiu em **11,66 s** contra **11,17 / 11,38 s** de referência — sem
  contenção. Se a geração órfã continuasse, ela ocuparia os mesmos 4 P-cores e
  a seguinte sairia ~2× mais lenta. Escopo honesto do método: medi ausência de
  contenção, não observei o LLM parar; o sinal é forte porque a resposta tem
  809 chars (≈225 tokens) e sobrariam ~10 s de geração.

O custo real da migração foi **um bug que ela expôs**: com `yield` no path
operation, **o corpo só executa na primeira iteração**, ou seja depois que os
headers já foram enviados. O `HTTPException(503)` que vivia no corpo da função
viraria stream quebrado — exatamente o que o docstring do endpoint diz para não
fazer.

Resolvido extraindo o check para uma **dependência** (`exige_indice`), que o
FastAPI resolve antes de chamar a função. Bônus: o bloco estava copiado em
`/perguntar`, `/perguntar-stream` e `/buscar` com **duas mensagens
diferentes** — agora há uma, e `/buscar` ganhou a dica de reindexar.

Verificado no serviço real, não só em dublê: status 200, `text/event-stream`,
`Cache-Control: no-cache` e `X-Accel-Buffering: no` (os dois vêm do
`fastapi.routing`, não do meu código — checado), 55 eventos, `selo`
`DOCUMENTAL`, guard aprovado, `latencia_total_s` presente.

**Ganho de latência zero** — é a mesma inferência com outro envelope.

Duas mudanças de comportamento, ambas deliberadas:
1. `latencia_total_s` agora sai **em todos os caminhos terminais**. Antes
   estava dentro do `try` e sumia justamente no caminho de falha, que é onde a
   latência é a informação que interessa.
2. A serialização nativa usa `json.dumps` **sem** `ensure_ascii=False`: acento
   vai como `\uXXXX` no fio. É o mesmo JSON depois do parse — verificado com um
   caso com acento real, não com `G › C`.

### 61.6 A suíte de testes que não existia

**80 testes de caracterização, 0,4 s, sem modelo, sem índice e sem LLM no ar.**

Escreveram-se porque o §54.7 conseguiu passar: o teto por chunk economizava 8
tokens, cortava 9 dos 27 chunks do gabarito e derrubava os números
preservados de 89,9% para 70,6% — e **parecia uma otimização**. Um teste que
afirme a *intenção* ("o teto é um piso de segurança") passa antes e depois
dele. Um teste que afirme o *comportamento medido* quebra no dia.

| arquivo | o que trava |
|---|---|
| `test_context.py` | `pula` vs `break` (§53.4), teto **e por que** é `None` (§54.7), orçamento 4600 e que o separador não conta (§60), numeração por posição (auditabilidade) |
| `test_guard.py` | aprovação/reprovação, a exceção dos inteiros de 1-2 dígitos, e o defeito do separador de milhar (§61.7) |
| `test_retrieval.py` | fórmula do RRF, dedup, backmatter, `_normalizar`, o snapshot do `_corpus`, e a contagem de encodes (§61.4) |
| `test_api.py` | o 503 **antes** do corpo (§61.5), ordem dos eventos, framing SSE, acento no fio, `latencia_total_s` no caminho de erro, contrato de `/perguntar` intacto |

Os testes **já encontraram três erros meus** no caminho, antes de qualquer
medição: o separador do contexto tem 7 chars e eu escrevi 9; as posições do
RRF que eu calculei à mão estavam erras (o teste passou a derivar das listas);
e o `escape` do acento é `\u00d3` (Ó maiúsculo), não `\u00f3`.

**Armadilha de harness encontrada pelos testes:** `Retriever(cfg,
carregar_modelo=False)` **não** impede o modelo de carregar. `__init__`
respeita a flag, mas o primeiro `buscar()` chama `buscar_denso` →
`_scores_brutos` → `_vetor_query` → `carregar_embeddings()`. A primeira
versão da suíte abria o modelo de 2 GB e levava 13 s por rodada. Agora o
conftest preenche `_V` com vetor determinístico (hash SHA, não `hash()` do
Python, que é salgado por processo e daria ranking diferente em duas execuções).

### 61.7 Defeito conhecido, **não** corrigido de propósito

`_normalizar` não faz `strip`: `"REFERÊNCIAS."` normaliza para
`"referencias "`, com espaço, e `_eh_backmatter` compara contra um `frozenset`
de títulos **sem** espaço — então não casaria.

Funciona hoje porque os títulos reais (`REFERÊNCIAS`, `Lista de Siglas`) não
têm pontuação no fim. É uma dependência silenciosa: um chunk cujo título venha
`REFERÊNCIAS.` deixaria de ser reconhecido como backmatter.

Não corrigido porque `_normalizar` também monta a chave do dedup (§50.10) —
consertar muda a chave e portanto o @3/@5. Registrado como
`test_nao_faz_strip`, que documenta a fragilidade sem mascará-la.

### O que §61 **não** mudou

Nenhum default de medição, nenhum orçamento, nenhum número de holdout. A
única mudança de comportamento no serviço é o `latencia_total_s` no caminho de
erro (§61.5), que é aditivo: o evento já era tratado pelos clientes no
caminho de sucesso.

Os custos recusados, para não repetir: teto client-side de tokens (mudaria
veredito publicado), `strip` em `_normalizar` (mexeria no dedup), 8000 chars
de orçamento (+3,5 pp por +3,2 s, §60).

---

## §61.8 — O caminho multi-turno nunca tinha sido medido, e ele custava 14,2 s até o 1º token

Saiu da revisão do §61, e é o achado mais caro do dia.

### O que eu não tinha visto

**Todo experimento deste projeto manda `"historico": []`.** O holdout, o E2E,
o streaming, os sweeps de cobertura, a fronteira de recall — todos. O caminho
multi-turno, que é o produto de verdade, **nunca tinha sido exercitado**. Se
ele estivesse quebrado, nenhuma das 29 perguntas teria percebido.

Estava. Dois defeitos, ambos medidos:

### 61.8.1 HTTP 422 na própria saída do serviço

`Mensagem.content` tinha `max_length=4000`. Mas o serviço monta a mensagem do
usuário como `Contexto:\n<até 4600 chars>\n\nPergunta: <até 2000 chars>`.
Medido, com o contexto do turno 1 (3979 chars):

```
msg crua  4002 chars -> HTTP 422  string_too_long  limite=4000
msg de    4000 chars -> HTTP 200
```

Um cliente que devolvesse o que **recebeu** era recusado. A mensagem de erro
não dizia que o problema era o bloco de contexto que o serviço mesmo produz.

`max_length` foi para 8000, com a derivação no comentário (4600 de contexto +
2000 de pergunta + moldura). **Elevar o teto só é seguro por causa do
61.8.2**: o texto grande é aceito e descartado antes do prompt.

### 61.8.2 O contexto de cada turno anterior era re-prefillado, e a citação ficava ambígua

Para contextos abaixo do teto (o caso mais comum), a mensagem crua era
**aceita** e o bloco de contexto do turno anterior entrava no prompt. Medido
com texto real, no prompt do turno 3:

| | prompt do turno 3 |
|---|---|
| antes (com o contexto dos turnos 1-2) | **3.213 tokens** |
| depois (só a pergunta + as respostas) | **1.598 tokens** |

**−1.615 tokens, metade do prompt.** Contagem determinística: não depende de
CPU, de RAM nem de sorte.

E o segundo efeito, que é pior que o custo: o contexto do turno 1 traz
`[Fonte 1..5]` e o do turno 3 traz `[Fonte 1..4]`. Com os dois blocos no
prompt, um `[Fonte 3]` na resposta é **ambíguo** — e a API devolve `fontes` só
do turno atual. O usuário clica e vê o documento errado. É exatamente o defeito
de numeração que `context.build_context` documenta e evita dentro de um turno
(o buraco de numeração quando um hit cai abaixo de `SCORE_MINIMO`); ele
reaparecia **entre** turnos, sem guarda nenhuma.

### A correção

`llm_client._sem_contexto_recuperado`: mensagens de usuário do histórico
passam a devolver só a pergunta. `rsplit` e não `split`, porque o contexto pode
conter a marca `\n\nPergunta: ` e a nossa está sempre no fim — assim a pergunta,
que é a cauda, nunca é cortada. Nada é feito com as respostas do assistente: a
linha da conversa (o que resolve "e para ele?") fica inteira.

### Medido, com controle

2 repetições alternadas (AB / BA) do **mesmo prompt de turno 3**, mudando só o
strip, no LLM direto:

| | 1º token | total | chars da resposta |
|---|---|---|---|
| ANTES | 14,24 s | 18,47 s | 651 |
| DEPOIS | **7,29 s** | 16,79 s | **1.526** |
| **ganho** | **−6,95 s** | −1,68 s | |

**O ganho de 1º token é −6,95 s e é controlado**: TTFT é prefill + 1 token, e o
strip só mexe no prefill. É ~2× o ganho do streaming inteiro (§61.1), e ao
contrário do streaming ele **remove trabalho**, não só o reorganiza.

**O total não é comparável, e eu não vou apresentá-lo como ganho.** O modelo
escreveu **2,3× mais texto** depois do strip (1.526 chars contra 651), e o
decode extra comeu a economia de prefill. É a armadilha já registrada:
não atribuir ganho a uma mudança sem controlar o tamanho da resposta.
Normalizando para o mesmo tamanho — 390−165 = 225 tokens × ~25 ms/token =
5,6 s de decode a menos — o total equivalente ficaria em ~11,2 s contra
18,47 s, o que bate com os −7,4 s previstos pelo prefill. **Derivado, não
medido; o número medido é o de 1º token.**

### O que fica pendente, e é uma mudança de conteúdo

O modelo **escreve diferente** com um bloco de contexto em vez de três. As
respostas ficaram 2,3× mais longas nas duas medições — consistente, mas n=2 e
uma pergunta. Pela regra do projeto, isso **não é uma otimização validada por
identidade de bytes**: é mudança de sistema que precisa do §56 (cobertura,
guard, números sem lastro, abstenção) antes de ser declarada qualidade-neutra.

O que já está fechado sem depender disso: o 422 (era falha dura), a ambiguidade
de `[Fonte N]` entre turnos (era defeito de auditabilidade) e os −6,95 s de 1º
token. Nenhum dos três depende de o texto novo ser melhor ou pior.

Verificação de ponta a ponta, com histórico cru de 4 mensagens (7954 chars):
HTTP 200, `selo` DOCUMENTAL, guard aprovado. Antes: 422.

## §63 — Deepsearch de cobertura: o que a literatura oferece, com o preço em caixa CPU 🔬 (2026-10-18)

A frente de latência fechou (§62.31). A pergunta agora é outra: **aumentar
cobertura, acurácia e qualidade sem aumento substancial de latência**. Methodo
igual ao das deepsearches anteriores (§48, §50, §51, §59): literatura → filtro
"cabe nesta caixa" → só entra candidato com **preço medido** aqui.

**Duas leituras de "deepsearch", e a resposta muda:**

- **Como método** (pesquisa de verdade na web): foi o que o §48/§50 fez para a
  recuperação. ✅ é o instrumento certo, com o filtro trocado para
  "ganho de cobertura com ≤0,5 s".
- **Como feature no request** (recuperação multi-passo com LLM): ❌ custa uma
  rodada extra de LLM (**+10 a 20 s** aqui) e ataca o **pool**, que já está em
  **29/29** (§58 fechou recall). Não cabe em "sem aumento substancial" e não
  mexe no que está perdendo.

**O alvo, com número.** Fidelidade atual: **27/29** com gabarito presente, 0
abstenções, 0 sem lastro. As duas perdas:

| # | tema | pergunta | por que perde |
|---|---|---|---|
| 7 | sifilis | "O que o diagnóstico da sífilis exige além do teste laboratorial?" | vocabulário da pergunta ≠ vocabulário do corpus (FTA-ABS, imobilização) |
| 28 | saude-trabalho | "Quais transtornos mentais relacionados ao trabalho são de notificação compulsória?" | idem (corpo fala em "transtornos mentais ocupacionais") |

Ambas são **descasamento de vocabulário** numa resposta que é um **item
específico de lista** — e o ouro **é** recuperado (§58), então o que falta é o
**rerank → top-5** e o **orçamento de empacotamento**. Isso reordena as
prioridades: o lever não é "buscar mais", é "ranquear melhor e ou dar mais
vaga".

### 63.1 PRÉ-REGISTRO da bateria de cobertura (escrito antes de qualquer medição)

Data: 2026-10-18. Escrito **antes** de rodar M1/M2/M3 e antes de escrever as
perguntas novas. Se qualquer linha for mudada depois de ver número, a emenda
entra marcada como emenda.

**Linha de base (medida hoje, sem mudar nada):**

| métrica | valor |
|---|---|
| gabarito presente (29) | **27/29 (93,1%)** |
| recall do pool | **29/29** |
| sem lastro / abstenções | **0 / 0** |
| onde o gabarito se perde (pool / rerank / empacotamento) | **NÃO MEDIDO** — é o M1 |

**M1 — atribuição (não é técnica, é a medição que escolhe a técnica).** Para
#7 e #28: o gabarito está no pool? está no top-5 depois do rerank? está no
contexto final depois do empacotamento? Critério: sem resposta, nenhuma
técnica de rerank é candidata — porque o §63 mostra que rerank não conserta
o que o 1º estágio não traz.

**M2 — ordenação do contexto: melhor chunk por último.** Custo de latência
**zero** (mesmos chunks, outra ordem). Sucesso = nas 29 antigas, **0 regressões**
de cobertura e sem lastro = 0; e ≥ 1 das 2 falhas (#7/#28) recuperada **ou**
melhora mensurável de qualidade. Se M2 entregar 0/29 de mudança, registrar como
"ineficaz nesta caixa" — não repetir.

**M3 — reformulação da query por regras** (tirar marcadores interrogativos,
normalizar). Custo **zero**. Sucesso = idem M2 nas 29, e ≥ 1 das 2 falhas
recuperada. Falhar nas 29 e nas 2 = rejeitada.

**M0 — 12-15 perguntas novas**, escritas por mim **antes** de recuperar, no
formato do defeito medido (vocabulário divergente; resposta = item de lista).
**Fixas** (sem mexer depois), com gabarito escrito antes. Sucesso do par
M2+M3: ≥ 93,1% de gabarito presente e **≤ 1 falha** nas novas.

**M8 — só se M1 mostrar que o ouro some no POOL.** Se o ouro entra no pool e o
reranker rebaixa, M8 (mais candidatos) não resolve. Se entra no pool e é
cortado no empacotamento, resolve mexendo em `top_k`/orçamento, não no pool.

**Regras de política, para não repetir o erro da v1 (§62.26):**
- O que decide cobertura é **`gab_presente` + 0 regressões**, nunca `@5` sozinho
  (@5 não é o que o usuário lê) e nunca texto byte-idêntico (aqui o texto
  **deve** mudar — o portão é fidelidade + revisão humana).
- Significância: n=29 dá 3,45 pp por pergunta. Ganho de 1-2 perguntas é
  sugestivo, não significante. Por isso M0 aumenta o poder **e** testa
  generalização para perguntas que ninguém viu.
- Qualquer pergunta antiga que regredir **rejeita a técnica**, mesmo que as
  novas melhorem.

### 63.2 M1 rodada 1: a perda de cobertura é de **empacotamento**, e o baseline estava velho 🔴 (2026-10-18)

O pré-registro mandou medir antes de escolher técnica. Resultado: **duas
descobertas que mudam o plano**, e nenhuma delas é "aplicar RM3".

**1. O "27/29" era de um estado antigo, e as falhas mudaram de lugar.** A
fidelidade (`fidelidade_wrapper.json`) foi medida às 01:08; `retrieval.py` foi
mexido às 01:36. Recomputando a cobertura **de hoje**, com o mesmo método do
harness (`exp_cobertura_atual.py`, sem LLM):

| | #7 (sífilis) | #28 (saúde-trabalho) | #8 (TB) | #29 (paracoccidioidomicose) |
|---|---|---|---|---|
| fidelidade antiga | **perde** | **perde** | passa | passa |
| **hoje** | **passa** | **passa** | **perde** | **perde** |

Ou seja: a contagem é a mesma (27/29) mas **as perguntas que falham são
outras**. Isso importa duas vezes: o diagnóstico de "descasamento de
vocabulário" da §63 era baseado em perguntas que **já estão sanadas** — e a
fronteira entre "passa" e "perde" é fina demais para confiar num número
guardado.

**2. A perda de hoje é 100% no empacotamento** (`exp_atribuicao_gabarito.py`,
rastreio por chunk_id):

| pergunta | no pool? | rank do rerank | no top-5? | no contexto final? |
|---|---|---|---|---|
| #8 (gabarito 1164) | **sim** (pool de 31) | **4º** | **sim** | **não** |
| #29 (gabarito 1347) | **sim** (pool de 30) | **4º** | **sim** | **não** |

Nada a melhorar na recuperação nem no rerank: o gabarito chega em 4º lugar e
é **depois jogado fora** porque os três chunks anteriores são grandes demais
para o que sobra dos 4.600 chars. No #8 o contexto final tem **1 bloco e
2.669 chars** — metade do orçamento fica sem uso.

**3. A curva de orçamento é NÃO-MONOTÔNICA — e isso é a pista.** Subir o
orçamento de contexto deveria só acrescentar blocos; em vez disso
(`exp_orcamento_curva.py`, 29 perguntas, só recuperação + empacotamento):

| orçamento | cobertura | chars médios | custo de prefill | quem perde |
|---|---|---|---|---|
| **4.600** (atual) | 27/29 (93,1%) | 3.982 | — | #8, #29 |
| 5.200 | **28/29 (96,6%)** | 4.621 | +0,53 s | #8 |
| 5.800 | 27/29 (93,1%) | 5.132 | +0,96 s | #8, #29 |
| 6.400 | 27/29 (93,1%) | 5.516 | +1,28 s | #8, #29 |

O #29 entra em 5.200 e **sai** em 5.800 com o **mesmo número de blocos** (2).
A conta fecha: com 5.800 o laço consegue encaixar o chunk de rank 2 (maior,
2.600 chars) ao lado do rank 1, e isso consome o orçamento que na 5.200 tinha
sido pulado — lá sobrava espaço para o **gabarito, que é pequeno**. Como o
laço é **guloso na ordem dos scores**, **um orçamento maior pode admitir um
chunk menos prioritário e despejar o gabarito**. E subir o orçamento não
resolve a #8 em nenhum ponto testado (até 6.400): os chunks que a precedem são
grandes demais.

**4. A causa raiz, então, não é o orçamento — é o tamanho dos chunks.** A
cobertura está sendo decidida por **chars**, não por relevância: um chunk
grande ocupa o orçamento e empurra um chunk pequeno e mais relevante. Isso é
exatamente o que a literatura de granularidade aponta (EMNLP 2024: unidades
mais finas sobem o recall; guias 2025: "retrieve pequeno, devolva grande").

**Emenda ao pré-registro (registrada depois de ver o número, marcada como
emenda):** o plano era "M8 = mais candidatos" se o ouro sumisse no pool, ou
ajustar `top_k`/orçamento se sumisse no empacotamento. O M1 mostrou a segunda
caso, e a curva mostrou que **o orçamento não é o knob** (não-mono e inócuo
para a #8). A técnica que sobra é o **empacotamento por relevância por char**:
ordenar os candidatos por score÷tamanho, não só por score, e preencher o
orçamento por essa ordem. Continua com **custo de latência zero** (mesmos
chunks, outra ordem de tentativa), e é testável em minutos.

**Próximo portão (o do pré-registro, sem mudar):** nas 29 antigas, **0
regressões** e cobertura ≥ 27/29 (se vier 29/29, ótimo; se vier 27/29 sem
regressão, o mecanismo não move nada aqui e é registrado como tal).

### 63.3 M9 (relevância÷custo): **REPROVADO no portão**, e o motivo ensina onde o teto está 🔴 (2026-10-18)

Implementei a ordem `score ÷ caracteres` em `build_context` (parâmetro
`ordem`, default `"score"` — produção inalterada) e rodei o portão do
pré-registro nas 29:

| ordem | cobertura | chars médios | blocos médios |
|---|---|---|---|
| **score** (produção) | **27/29 (93,1%)** | 3.982 | 2,76 |
| custo (score÷chars) | **21/29 (72,4%)** | 3.546 | 3,07 |

**Recupera 1 pergunta (#29) e perde 7** (#3, #7, #9, #14, #18, #21, #26).
Portão: **REPROVADO** — a regra era 0 regressões, e 7 é muito mais que 0.

**Por que falha, e é a parte útil:** a ordem por custo prefere chunks
**pequenos**, e o chunk pequeno quase nunca é onde está a resposta — é onde está
o detalhe. Os 7 regressions são exatamente as perguntas cujo gabarito está num
chunk grande que o ratio adia para trás dos pequenos. Além disso o
empacotamento por custo **usa menos orçamento** (3.546 de 4.600 chars) porque
deixa um chunk grande sem caber no resto: mais blocos, menos evidência útil.

**E o orçamento não tem folga para recuperar:** no modo `score` restam ~600 chars
sem uso no contexto médio, e **esses 600 não são recuperáveis** — o laço já
tenta todos os chunks em ordem e os que sobram são **maiores** que a sobra. Não
há "espremer" mais evidência sem mudar o tamanho dos chunks.

**Conclusão do M1 (fechada com número):** o teto de cobertura das 29, com
orçamento de 4.600 chars e top-5, é **estrutural** — o gabarito das duas que
falham é o 4º ranqueado, precedido por chunks grandes que consomem o orçamento.
Os três knobs de empacotamento (ordem, orçamento, teto por chunk) foram medidos:
- ordem por score → 27/29;
- ordem por custo → 21/29 (**reprovado**);
- teto por chunk → §54.7 já reprovou (corta o gabarito);
- orçamento 5.200 → 28/29 mas **não-mono** (§63.2) e não resolve a #8.

O que resta para cobertura é **mudar o tamanho dos chunks** (a granularidade da
literatura, §63 candidatas 2 e 3), que é uma **reindexação** com efeito
conhecido em pool e rerank — não uma flag. Fica registrado como candidato
estrutural, com o preço de uma reindexação inteira e a validação de fidelidade
que ela exige.

**Estado da bateria:** M1 ✅ (achou o gargalo real), M9 ❌ (reprovado no
portão), M2/M3 (custo zero, qualidade) ainda não rodados.

### Candidatos da literatura, com o preço aqui

| # | técnica | o que a literatura mede | preço em caixa CPU | veredito |
|---|---|---|---|---|
| 1 | **Contextual Retrieval** (Anthropic) | −35% falhas com embeddings, **−49%** + BM25, **−67%** + rerank | runtime **0**; ingestão **~2-3 h** (2.192 chunks, gemma local) | candidato — mas nosso chunk **já tem breadcrumb**, que é a versão barata disso; ganho tende a ser menor que no paper |
| 2 | **Indexação por proposições** | +6,8 pts recall@20 sobre passagem (EMNLP 2024); em RAG clínico, 87% de acurácia contra 50% do fixo | runtime 0, mas **pool cresce** → rerank a 45 ms/par; ingestão: LLM = horas, **regras = grátis** | candidata **na variante por regras** (frase); a de LLM está fora do preço |
| 3 | **chunk → seção (pai)** | +15-30% de acurácia em pergunta que depende de contexto (guia 2025); HRR 2025 | **+0,8-1,5 s** de prefill por hit | rejeitada no preço; a variante **janela de ±1 sentença** (+0,2-0,4 s) é testável |
| 4 | **Reformulação da query (conteúdo proposicional)** | extrair o conteúdo e tirar marcadores de ato de fala elevou o termo-chave de 6 para 21 ocorrências num corpus brasileiro (Senate 2025); AdaCQR (COLING 2025) | **0** com regras; +10-20 s com LLM | **candidato forte #1** — é exatamente o defeito medido (#7, #28) |
| 5 | **RM3 / pseudo-relevance feedback** | correção clássica de vocabulary mismatch; PRF generativo ~10% melhor que RM3, mas precisa de LLM | **~1-5 ms** com RM3 | testar — **com a ressalva**: PRF amplifica um 1º estágio errado, e o nosso é errado justamente em #7/#28 |
| 6 | **Ordenação do contexto ("lost in the middle")** | informação no início/fim do contexto é a mais usada (Stanford 2023); guias de produção 2026: "o chunk mais relevante vai **por último**" | **0** (mesmos chunks, outra ordem) | **candidato forte #2** — 30 min de teste, e ainda leva alongamento |
| 7 | **Instrução no fim do prompt** | o problema não é o comprimento, é a **adesão à instrução** em contexto longo (Scale 2025) | ~30-50 tokens | **candidato forte #3** — medível nas métricas de fidelidade |
| 8 | **Mais candidatos pro rerank ("moderate reranking")** | reranking consistente melhora retrieval e acurácia; **moderado supera o intenso** (arXiv 2601.14224, 2026); rerank **não conserta retrieval ruim** — só reordena o que o 1º estágio trouxe (Atlan 2026) | **+0,7-0,9 s** (de ~29 para ~45-50 pares, a 45 ms/par) | **candidato forte #4** — é o knob de Pareto cobertura/latência mais limpo que temos, e ataca exatamente o modo de falha medido |
| 9 | **Ensemble de rerankers** (pt-v2 + mmarco-v2, ambos em cache) | — | **+2,6 s** (34 + 87 ms/par) | rejeitada no preço |
| 10 | **HyDE / self-ask / multi-passo** | — | **+10 a 20 s** | rejeitada na latência (só faz sentido em modo batch/auditoria) |
| 11 | **Rerankers melhores** (bge-reranker-v2, Jina v2, Vectara, LAMAR 2026) | multilingual de ponta | nenhum está no cache; o maior que temos mede 971 ms/par | rejeitada offline/tamanho |
| 12 | **Chunking semântico vs fixo** | "diferem pouco ou nada, e o fixo é bem mais rápido" (arXiv 2504.19754) | — | **mata a família**: não é onde está o ganho |

### O que decide o plano: primeiro, onde o ouro se perde

O holdout diz que a cobertura final é 27/29, e a §58 diz que o ouro é
recuperado. Falta o meio: **o ouro entra no pool e não entra no top-5, ou
entra e é cortado no empacotamento?** Essa é uma medição de ~20 min com
ferramental que já existe, e ela escolhe entre o candidato 8 (mais candidatos)
e o ajuste de `top_k`/orçamento. Sem ela, os candidatos viram chute.

E o poder de medição: n=29 dá 3,45 pp por pergunta, então corrigir as duas dá
+6,9 pp — sugestivo, não significativo (Wilson ±). A literatura de avaliação
(RAG eval, 2025-2026) insiste no mesmo: **análise por pergunta e conjunto de
testes dimensionado para o efeito**. Logo o primeiro entregável não é técnica,
é **poder de avaliação**: escrever 12-15 perguntas novas **antes** da recuperação,
no formato do defeito medido (vocabulário divergente, resposta = item de lista),
com atribuição por pergunta de onde o ouro se perde.

### Ordem proposta (todas as primeiras cabem em ~1,5 h e nenhuma toca latência)

1. **M1** — atribuição por pergunta (#7/#28): onde o ouro se perde. Decide o knob.
2. **M2** — ordenação do contexto (melhor chunk por último). **0 s**, 30 min.
3. **M3** — reformulação da query por regras (tirar marcadores de pergunta). **0 s**, 30 min.
4. **M0** — 12-15 perguntas novas mirando o defeito (antes de recuperar).
5. Depois, com M1+M0 no chão: candidato 8 (mais candidatos, preço medido) e a
   janela de sentenças. O candidato 1 (contextualização na ingestão) só entra se
   M1 mostrar que o problema é de chunk isolado, e só depois de M2/M3/M4
   descartarem o resto.

## §62 — As duas linhas de config: a janela vale 2,8 s, e o prefix caching estava no lugar errado  ✅ MEDIDO (2026-10-17)

Duas perguntas de uma linha (`cpu_thread_count`, `max_num_tokens`) e, depois, o
deepsearch de prefix caching em CPU. O resultado da config é uma das maiores
latências já encontradas no projeto; o do deepsearch é uma **correção**: o
mecanismo existe, e está a uma camada abaixo do servidor que usamos.

### 62.1 🔴 ERRO MEU: o sweep de 7 configs confundiu config com deriva temporal

`experiments/exp_threads_tokens.py` rodou 7 configurações em sequência, cada uma
com reinício do servidor, 1 aquecimento e 3 medidas:

| config | TTFT mediana |
|---|---|
| threads=4, janela=8192 | 11,94 s |
| threads=6, janela=8192 | 11,99 s |
| threads=8, janela=8192 | 12,26 s |
| threads=12, janela=8192 | 12,37 s |
| threads=8, janela=3072 | **9,33 s** |
| threads=8, janela=2048 | **8,58 s** |
| threads=4, janela=3072 | **9,34 s** |

A conclusão que o sweep sugeria — "janela menor dá −3 s" — **não se sustenta**:
os quatro primeiros deram ~12 s e os três últimos ~9 s, e a quebra acontece
entre os grupos, não dentro deles. Isso é o padrão de uma máquina que mudou de
regime no meio do sweep, com config e instante **confundidos**: o desenho não
tem como separar os dois. É o mesmo erro de método que o §61.1 cometeu com o
E2E, e o sweep inteiro (`data/sweep/threads_tokens.json`) está marcado como
contaminado.

Descartada a máquina como causa, medido: governor `powersave`, `intel_pstate`,
`energy_performance_preference: performance`, `no_turbo: 0`, 64 °C, 3,3-4,1 GHz.
O que muda a velocidade entre sessões é a **banda de memória** — o mesmo prompt
(1178 tokens, 620 chars) com a mesma config (threads=4, janela=8192) deu TTFT
5,25 s de manhã e **12,27 s** à noite, 2,3×, degradando prefill e decode pelo
mesmo fator. Por isso **só comparação intra-sessão vale**, e é o que se fez
abaixo.

### 62.2 O desenho que separa os dois: A/B/A/B **com reinício**

`experiments/exp_ab_reinicio.py`: três configs alternadas no tempo, A B C A B C,
para que a deriva atinja todas igualmente. Cada config exige reinício — o que
o `litert-lm serve` **não** faz: o A/B/A/B sem restart deu −0,02 s entre janela
8192 e 2048, resultado compatível tanto com "engine criado a cada request"
quanto com "engine criado uma vez". Só o restart separa as hipóteses.

| rodada | config | TTFT (2 medidas) |
|---|---|---|
| 1 | A: threads 4, janela 8192 | 11,64 / 11,90 |
| 2 | **B: threads 4, janela 2048** | **8,40 / 8,54** |
| 3 | C: threads 8, janela 8192 | 12,64 / 12,40 |
| 4 | A: threads 4, janela 8192 | 12,36 / 12,42 |
| 5 | **B: threads 4, janela 2048** | **8,10 / 8,25** |
| 6 | C: threads 8, janela 8192 | 12,52 / 12,47 |

O padrão alterna limpo: a janela volta aos 12 s **no meio** dos dois 8 s, e
volta aos 8 s depois. Não é deriva — é efeito de config.

- **janela 8192 → 2048: −3,80 s** de TTFT (12,13 → 8,33 s, n=4 por config)
- **threads 4 → 8: +0,37 s** (pior), coerente com o §59: banda de memória, não ALU

O log do servidor confirma a config aplicada a cada boot (`Using max_num_tokens
from config ...: N`), o que fecha a dúvida sobre qual arquivo o engine leu.

### 62.3 A curva, e a restrição de fidelidade que escolhe o ponto

`experiments/exp_janela.py`: 4 janelas × 2 rodadas alternadas, threads fixo em 4
(o §62.2 mostrou que 8 é pior), 4 medidas por janela.

| janela | TTFT mediana | total mediana | vs 8192 | estoura o holdout? |
|---|---|---|---|---|
| 8192 | 12,27 s | 21,95 s | — | 0/29 |
| **4096** | **9,46 s** | **16,19 s** | **−2,80 s** | **0/29** |
| 3072 | 9,01 s | 15,16 s | −3,26 s | 0/29 |
| 2048 | 8,30 s | 13,87 s | −3,97 s | **2/29 — rejeitada** |

O critério de escolha **não foi** o mais rápido. A janela cobre prompt **e**
resposta juntos, então encolhê-la pode cortar a resposta pela metade — e pela
regra do projeto (fidelidade antes de latência) isso é mudança de veredito, não
otimização. O orçamento real saiu do holdout de 29 com tokens de execução:

- maior prompt: **1772** tokens (braço `A_producao` de `e2e_resposta.json`)
- maior resposta: **637**; maior total: **2179** tokens
- **2048 estouraria 2 das 29** (2104 e 2179) → rejeitada sem discussão

Entre 3072 e 4096 a escolha é de folga: 4096 deixa 2324 tokens de geração
possível contra 1300 da 3072, por 0,46 s a menos. Com o maior prompt medido,
3072 permitiria 1300 tokens de geração contra os 637 da maior resposta legítima
observada (2,0×); 4096 dá 3,6×. **Adotado: 4096** — 86% do ganho possível, com
margem para o pior caso legítimo.

### 62.4 O que a janela revelou: o cliente precisa contar tokens

`max_num_tokens` não é só um teto de geração. Medido com um prompt de 46.458
chars contra a janela de 8192:

```
HTTP 500  RuntimeError: INVALID_ARGUMENT: Input token ids are too long.
Exceeding the maximum number of tokens allowed: 8427 >= 8192
```

**Não é truncamento silencioso: é a requisição inteira falhando.** E o caminho
de produção tinha um componente sem teto por tokens — o `historico`: `api.Mensagem`
aceita 8.000 chars por mensagem e `montar_mensagens` toma as 6 últimas
(`n_historico=6`), sem limite de tamanho. O resto é limitado por construção
(contexto 4600 chars + instruções 520 + pergunta ≤2000).

Adicionado em `src/epidemai/llm_client.py`: `JANELA_SERVIDOR_TOKENS`,
`RESERVA_GERACAO_TOKENS` (1024 ≥ 637, a maior resposta legítima medida),
`LIMITE_PROMPT_TOKENS` (3072), `tokens_estimados()`, `tokens_do_prompt()` e
`_cortar_historico()` — que descarta os turnos **mais antigos** em pares
(usuário+assistente, para não deixar turno órfão), nunca tocando na instrução
nem na pergunta, e registra um aviso com o número.

🔴 **Erro meu no caminho**: a justificativa do divisor veio de dividir 3.979 chars
de contexto pelos 1.178 tokens do *prompt inteiro* — que inclui as instruções. A
razão real, medida com os dois lados certos, é **3,90 chars/token** (4.592 chars
do prompt montado → 1.178 tokens do `usage`). Mantive 3,4, que erra ~15% para
cima (o lado seguro), e reescrevi o comentário com o par medido. Mais tarde a API
de biblioteca mediu o erro real em **+7,0% a +16,6%** (§62.9) — por excesso,
como projetado.

**Integração, medida:** `POST /perguntar` com 6 mensagens de 7.500 chars
(31.254 chars) → **HTTP 200**, resposta de 620 chars, 4 fontes, 10,5 s, com o
aviso de corte no log. O mesmo prompt montado **sem** o corte, direto no LLM →
**HTTP 500** (`12752 >= 4096`). O guard converte um 500 em degradação graciosa.

Testes: 10 novos em `tests/test_llm_client.py` (`TestOrcamentoDoPrompt`), suíte
em **114 testes, 0,44 s**.

### 62.5 A validação: **REJEITADA** no critério pré-registrado

Pré-registro escrito antes de rodar (topo de `experiments/exp_valida_janela.py`):
(1) nenhuma resposta truncada; (2) **texto byte a byte idêntico** ao braço 8192;
(3) `gab_presente` 93,1%, abstenções 0, sem lastro 0. Resultado, com os dois
braços medidos agora (o `e2e_resposta.json` antigo não guarda os textos, e o
braço `A_producao` dele usava o empacotamento `break/6000`, que não é mais a
produção — compará-lo mediria duas mudanças ao mesmo tempo):

| critério | resultado |
|---|---|
| (1) nada truncado | **PASSA** — 0/29 estouram (pior total 4096 vs janela 4096) |
| (2) byte a byte | **FALHA** — 28/29 idênticos |
| (3) métricas | **PASSA** — 93,1% / 18,5% / 0 / 0 nos dois braços |

**Veredito pré-registrado: REJEITADA.** A única diferença é a pergunta #15:

| #15 | janela 8192 (referência) | janela 4096 (candidata) |
|---|---|---|
| prompt + resposta | 1132 + **7060** = **8192** | 1132 + **2964** = **4096** |
| chars | 31.733 | 13.325 |
| tempo | 201,5 s | 48,6 s |

O número que fecha o caso: **7060 + 1132 = 8192 exatamente**. A resposta de
referência **não chegou ao fim — ela bateu no teto**. E o texto da candidata é
**prefixo estrito** do da referência (mesma trajetória, cortada no teto), com o
mesmo conteúdo: 11 frases distintas em ambos (215 → 90 frases, 95% → 88%
duplicadas; a mais repetida, 69× → 28×). A única "frase" que o corte perde é a
última, de 27 chars, **cortada no meio**: `[Fonte 3] também menciona a` — a
continuação de uma frase que o modelo repetiu 28 vezes. Nenhum conteúdo se perde;
perde-se repetição.

### 62.6 Emenda ao pré-registro — decidida depois de ver o número, e marcada como tal

O critério (2) **era insatisfazível**, e não por acaso da janela escolhida: ele
supunha que toda resposta chegue ao fim. A #15 não chega ao fim em **nenhuma**
janela — nem na de 8192 que serviu de referência. Portanto nenhuma janela,
inclusive 3072 ou 2048, poderia satisfazer "byte a byte" para a #15: para ela o
critério testava uma coisa que não existe. A falha é do pré-registro (assumi um
holdout sem resposta degenerada; o holdout tem uma), e não da mudança.

Critério emendado, o que afidélidade realmente exige:

> **byte-idêntico para toda resposta que chegue ao fim dentro da janela**, com as
> métricas publicadas intactas e o pior caso de latência limitado.

| item | 8192 | 4096 |
|---|---|---|
| respostas que chegam ao fim, byte-idênticas | 28/28 | **28/28** |
| `gab_presente` / `precisao_num` | 93,1% / 18,5% | 93,1% / 18,5% |
| abstenções / sem lastro | 0 / 0 | 0 / 0 |
| maior total **legítimo** | 1980 | 1980 (folga 2116) |
| pior caso (#15, degenerada) | 201,5 s | **48,6 s** |

**ADOTADA: janela 4096**, com a emenda registrada acima e o veredito original
preservado. Margem: o pior total legítimo é 1980 tokens (prompt 1373 + resposta
607) contra a janela de 4096, e o guard reserva 1024 tokens para a geração —
1,7× a maior resposta legítima já observada. A resposta degenerada deixa de custar
3,4 minutos e passa a custar 49 s, porque a janela menor corta o laço antes.

### 62.7 Threads: 4, agora com desenho válido — **REVERTIDO no §62.20**

O número não muda, mas a confiança muda: com A/B/A/B, threads=8 é **+0,37 s**
(medianas 12,13 vs 12,50 s, n=4 por config, espalhamento intra-config ≤0,15 s).
`cpu_thread_count: 4` fica: 4 P-cores físicos, e mais threads só disputam banda
de memória com o prefill — exatamente o mecanismo do §59.

> 🔴 **Este veredito foi revertido pelo §62.20.** A medição era válida, a
> conclusão não era: ela mediu **TTFT com o servidor oficial**, em janela
> 8192, e atribuiu ao `cpu_thread_count` um custo que era do servidor por
> request (§62.13). Refeita com o wrapper e a stack toda, threads=8 é
> **−0,30 s** no total, com texto byte-idêntico — e o sweep do motor mostra
> que a banda **não** é o limite (§62.20 mediu 36,3 GB/s de leitura com 4
> threads, folga de uma ordem de grandeza). `cpu_thread_count: 8` desde
> 2026-10-18.

### 62.8 Deepsearch de prefix caching em CPU: o que a literatura diz

**Onde há números reais, e para que carga:**

- **llama.cpp** — `--cache-prompt` (ligado por default), `--cache-reuse N`
  (min chunk size para reusar via KV shifting, default 0, exige prompt caching),
  `--ctx-checkpoints`, `--cache-ram`, `--swa-full` (necessário para modelos com
  janela deslizante, como Gemma 2/3), `--cache-idle-slots`.
- **llama.cpp issue #18497** — `--cache-reuse` **não funciona** em Qwen3-Next:
  "forcing full prompt re-processing due to lack of cache data (likely due to
  SWA or hybrid/recurrent memory)". É a nossa classe de modelo (abaixo).
- **particula.tech** — tabela de flags reais e um reprodutor de campo: "the tell
  is a flat prefill curve across repeated turns" — rounds 2 e 3 com o mesmo
  tempo do round 1 é cache miss, não ganho.
- **vLLM APC** (docs oficiais) — blocos de 16 tokens hasheados; só afeta prefill;
  "does not bring performance gain when ... new queries do not share the same
  prefix"; overhead de hashing Python pode **piorar** o TTFT quando não há
  prefixo compartilhado (medição do blog squeezebits); híbrido Mamba exige
  `--prefix-match-unit` + `--enable-mamba-shared-prefix-checkpoint`.
- **SGLang / RadixAttention** — árvore radix com LRU, overhead pequeno; ganho
  grande em carga de agentes com prefixo longo e estável; "prefix hijacking": um
  token diferente mata o sufixo inteiro.
- **CacheBlend (EuroSys'25)** e **CacheClip** — reuso de KV **não-prefixo**,
  próprio para RAG: TTFT 2,2-3,3× melhor que recomputar tudo, recomputando ~15%
  dos tokens (HKVD) para restaurar a atenção entre chunks.
- **O blog da LMCache** diz o que mais importa aqui: "in RAG, traditional
  prefix caching can be almost as slow as doing no caching at all, because the
  multiple input text chunks are selected dynamically, so when they are
  concatenated, all of them (except the first) will NOT be the prefix".
- **A discussão #20574 do llama.cpp é lixo gerado por IA** — números fabricados (93% de
  redução de TTFT, benchmark em i7-12700K) e flags inexistentes (`--debug-slot`).
  A própria comunidade marcou. Nenhum número dela foi usado aqui.

**O que isso dá para o NOSSO workload, medido localmente** — e o número é
desanimador, o que é informação:

| medição (29 perguntas do holdout) | resultado |
|---|---|
| perguntas que compartilham o chunk de rank 1 | **0/29** |
| Jaccard dos 5 chunks do contexto, entre pares | mediana **0,00** (p90 0,00; máx 0,11) |
| chunks inéditos por pergunta (na ordem do holdout) | **100%** |
| prefixo reaproveitável entre perguntas diferentes | só as `INSTRUCOES`: **143 tokens de 1324 = 10,8%** |

O holdout é, quase por construção, **o pior caso possível** para qualquer esquema
de reuso de KV: cada pergunta recupera um conjunto disjunto de chunks. O teto
do CacheBlend aqui é ~0%, e o do prefix caching é 10,8% do prefill.

### 62.9 🔴 O deepsearch achou o mecanismo no lugar inesperado — e mediu

O §59.6 fechou o prefix caching com "143 tokens = 11% do gargalo, e o servidor
LiteRT-LM não expõe essa opção". **O número estava certo; o motivo estava
errado.** O que o nosso binário expõe:

```
$ litert-lm serve --help
Supported OpenAI endpoints: /v1/models /v1/chat/completions /v1/embeddings
Options: --config --host --port --cors-origin --verbose
```

Mas a **biblioteca do mesmo venv do binário** (`litert_lm` 0.18.0, mesma
interpretação 3.12) expõe a primitiva:

- `Engine.create_conversation(...)` / `Engine.create_session(max_output_tokens=...)`
- `Session.run_prefill(contents)` — docstring: *"the user can break down their
  prompt/query into multiple chunks and call this function multiple times"*,
  seguido de `run_decode()` / `run_decode_async()`
- `Engine(max_num_tokens=4096, enable_benchmark=True)`
- `Engine.tokenize/detokenize` e `InputOverflowStrategy.{ERROR,TRUNCATE,CHUNK_AND_AVERAGE}`

**Medido** (`experiments/exp_prefix_litert.py`, mesma máquina, mesma sessão):

| o que | medida |
|---|---|
| turno 1, conversa nova | prefill **1007** tok, TTFT 3,06 s (363 tok/s) |
| turno 2, **mesma** conversa | prefill **1008** tok, TTFT **2,37 s** |
| turno 2, conversa **nova** com o mesmo prompt | prefill 1156 tok, TTFT **3,65 s** |
| conta sem reuso (1156 + 164 da resposta 1) | 1320 tok |
| **prefixo pulado** | **312 tok (24%)** — exatamente system (143) + resposta 1 (164) |
| `max_output_tokens=40` | parou em **43 tokens** (o HTTP ignora `max_tokens`; a #15 fez 7060) |
| `engine.tokenize` vs estimativa 3,4 chars/token | exatos 143 / 851 / 1000; estimativa **+7,0% / +9,5% / +16,6%** |
| **texto contra o servidor HTTP** | **byte-idêntico** — mesmo `sha256` (947bd7a2…), mesmo prefill 1007, mesmo decode 165 |

Então: o reaproveitamento existe, funciona, e **não muda uma letra do texto** — é
o mesmo runtime, os mesmos pesos, o mesmo prompt. Não é troca de runtime; é
trocar o *wrapper* HTTP por um wrapper próprio sobre a API de biblioteca.

### 62.10 O mecanismo da janela: **MEDIDO** — o custo é por token, com coeficiente dependente da janela

Não fica mais como hipótese. `experiments/exp_janela_mecanismo.py` (2×2 com **três**
tamanhos de prompt, 4 reinícios alternados, 4 medidas por célula):

| janela | n = 15 tok | n = 539 tok | n = 1031 tok | ajuste `T = a + b·n` |
|---|---|---|---|---|
| 4096 | 0,91 s | 2,12 s | **3,96 s** | a = 0,75 s, **b = 3,00 ms/tok** |
| 8192 | 1,08 s | 2,97 s | **5,19 s** | a = 0,94 s, **b = 4,04 ms/tok** |
| delta | −0,17 s | −0,85 s | **−1,22 s** | Δa = −0,19 s, **Δb = −1,04 ms/tok (−26%)** |

**O que isso refuta:**

- **Padding do prompt até a janela** (lote remendado): se fosse isso, T seria
  plano em n. Não é — a 4096, T vai de 0,91 s (15 tok) a 3,96 s (1031 tok).
- **Custo fixo puro por request**: o delta entre janelas **cresce com n**
  (−0,17 → −0,85 → −1,22 s), então não é um custo que se paga uma vez por
  request.
- **Deriva/artefato**: as duas janelas foram medidas alternadas quatro vezes, e
  o padrão se repete em todas (espalhamento intra-célula ≤ 0,15 s).

**O que sobra, com as duas retas resolvidas** (`w` = passada de pesos,
`k` = atenção por token por posição): `w = 1,96 ms/token` (independente da
janela) e `k·4096 = 1,04 ms/token`, `k·8192 = 2,08` → **a atenção sobre a janela
*alocada* é ~35% do prefill a 4096 e ~51% a 8192**. É a máscara de atenção
varrendo posições ainda não preenchidas em vez de só as preenchidas — coerente
com a nota de release do LiteRT-LM que cita "attention mask pruning
optimizations" **em GPU**; no backend CPU pode não haver poda.

**As três consequências que mudam decisões:**

1. **Um cache de prefixo ajuda de verdade** — que era a dúvida em aberto: o
   custo é por token, então remover tokens remove custo. Preço do token a 4096:
   **3,0 ms**; a 8192: 4,0 ms. As 143 instruções = **0,43 s**, e os 312 tokens
   do multi-turno = **0,94 s** (§62.9).
2. **A janela é um multiplicador de todo token**, não um teto — o que explica
   por que ela é a maior alavanca medida até aqui, e por que ela e qualquer
   otimização de tokens são aditivas.
3. **O piso de um request é ~0,9 s** (prompt de 15 tokens: 0,91 s a 4096). Não
   é prefill: é template + amostragem + logits sobre um vocabulário grande. Esse
   piso não desce com cache nem com janela — só sai do caminho se o request não
   existir.

⚠️ **Regime**: esta rodada está num regime rápido (P2 a 8192 = 5,19 s aqui contra
12,27 s no §62.3) — vale o de sempre: só os **deltas intra-sessão** são usados,
e a decomposição vale como proporção, não como milissegundo absoluto.

### 62.11 Preço/benefício do prefix caching no nosso workload, com honestidade

| caminho | o que é reusável | teto medido | preço do token (§62.10) |
|---|---|---|---|
| pergunta independente (holdout, API principal) | só as instruções (143 tok) | **10,8%** do prefill | **0,43 s** |
| multi-turno (§61.8) | system + turnos anteriores | **24%** no turno 2 (312 tok), **crescendo** com o nº de turnos — TTFT 2,37 s vs 3,65 s = **−35%** | **0,94 s** no turno 2 |
| contexto recuperado | **nada** — é novo a cada turno, por desenho (§61.8) | 0% | — |

O §62.10 fecha a pergunta que estava aberta: o prefill custa **por token**
(3,0 ms/token a 4096), então remover tokens **remove custo** — o cache de
prefixo não é neutralizado por padding. E o preço do token já embute a janela
(4,0 ms/tok a 8192), ou seja: **as duas alavancas são aditivas** (janela menor +
tokens reaproveitados). O que o cache **não** toca é o piso de ~0,9 s de todo
request (§62.10, item 3) e os 75% do prompt que são contexto novo.

O contexto recuperado é 75% do prompt e muda toda vez, **por decisão de projeto**
(cada turno recupera o próprio contexto, para não reenviar e não duplicar a
numeração de fontes). Então prefix caching aqui não é o ganho de 57% que a
literatura mostra para agentes: é ~24% do prefill em conversa, ~11% no caminho
de pergunta independente.

Além do reuso, a API de biblioteca entrega três coisas que o servidor HTTP nega,
e que valem por si só: **teto de geração de verdade** (`max_output_tokens`, que
bastaria para a #15), **contagem exata de tokens** (dispensa a estimativa por
chars) e **política de estouro de janela no motor** (`InputOverflowStrategy`,
que é a resposta de engine ao 500 do §62.4 — e substituiria o heuristic do
guard). O preço é perder a fronteira de processo: hoje o LLM é um `litert-lm
serve` separado, e a troca é por um processo próprio nosso sobre a biblioteca.

**🔴 Correções (§62.15-62.16), depois de medir:**

- **A linha do multi-turno (24%, 312 tok, 0,94 s) veio de um prompt
  *construído*** que estendia o anterior. Na estrutura de produção o cliente
  **reescreve** o turno anterior (§61.8) e o LCP não é alcançável por sessão: o
  reuso byte-idêntico é **~0** sem o avanço de prefixo fora do caminho (§62.15).
- **A linha da pergunta independente** (só as instruções — **151 tok exatos**,
  medidos): continua sendo o teto, mas o preço se lê no modelo de passes: pular
  o sistema economiza ~1 passe (**~0,30-0,35 s**, §62.16), e só com sessão
  pré-semeada (fora do caminho).
- **`InputOverflowStrategy`**: conferido no pacote — existe **só no caminho de
  embeddings** nesta versão; para geração não há política de estouro. A frase
  acima está errada nisso.

### 62.12 Registrado como **não comprado**, com o número

| hipótese | por quê | número |
|---|---|---|
| trocar o runtime por llama.cpp | nosso modelo é **híbrido de janela deslizante** (29 camadas sliding_window 512 + 6 full, MQA com 1 KV head) — exatamente a classe em que o `--cache-reuse` do llama.cpp falha (#18497), e o Gemma exige `--swa-full` | mesmo teto de ~11% |
| CacheBlend / reuso não-prefixo | os chunks **não se repetem** no holdout | Jaccard mediana **0,00** |
| pré-carregar um documento fixo em disco + restaurar sessão | não é o nosso padrão: o contexto muda por pergunta | 0% reaproveitável |
| experiments sobre a taxa de repetição de prefixo na carga real | ✅ **feito** (§62.15) — não há log de payload; o que dá para medir é a ESTRUTURA, e ela derruba o reuso a ~0 (reescrita do turno anterior) | LCP de 563 tok no turno 3, não alcançável por sessão |
| 2×2 do mecanismo da janela (§62.10) | ✅ **feito** — deu custo por token com coeficiente dependente da janela | 3,0 vs 4,04 ms/tok |

O que **não** está comprado e não tem preço medido ainda: o wrapper próprio
sobre a biblioteca (§62.9). O que faltava medir: (a) o **piso de ~0,9 s** —
resolvido (§62.13: é o servidor HTTP, +0,49 s); (b) a taxa de reaproveitamento
real — resolvida (§62.15: não há log de tráfego; a estrutura de produção
reescreve o turno anterior, então reuso por sessão byte-idêntico ≈ 0, e o único
mecanismo que sobrevive é o avanço de prefixo fora do caminho, não construído);
(c) a contagem exata de tokens do `engine.tokenize` — **bateu**: o sistema são
151 tok e o prompt do turno 1 bateu 1.272 contra ~1.443 da estimativa por chars
(o viés conservador esperado).

**Sobre o piso de ~0,9 s** — resolvido em `experiments/exp_piso.py` (§62.13): é
**custo do servidor HTTP, não do motor**.

### 62.13 O piso por request é do **servidor HTTP**: +0,49 s por chamada

`experiments/exp_piso.py`, prompt de 20 tokens (`"Diga apenas: ok."`, resposta de
3 chars), 5 medidas por braço, mesma sessão de máquina:

| braço | TTFT mediana | o que se viu |
|---|---|---|
| **HTTP** (`litert-lm serve`, o que usamos) | **0,853 s** | 1ª medida 1,359 s (aquece), resto 0,847-0,859 s |
| **biblioteca** (conversa nova por medida) | **0,366 s** | 0,357-0,466 s |
| biblioteca, **mesma conversa** (2º turno) | 0,367 s | idêntico ao braço anterior |

Duas leituras, e a segunda é a que fecha a conta:

- **O motor é rápido**: no braço da biblioteca, `wall − time_to_first_token` do
  bench = **0,05 s**. O `prefill` de 20 tokens leva 0,29 s a 70 tok/s.
- **O piso é por request, não por sessão**: reusar a conversa não muda nada
  (0,366 → 0,367 s). Ou seja, **não há estado caro de construir** — o que
  descarta "criar engine por request" e aponta para **trabalho repetido a cada
  request dentro do wrapper** (config revalidado por request — o log imprime
  `Using ... from config` em **todas** as chamadas —, template, buffers).

O tamanho do prêmio, com o preço do token do §62.10 (3,0 ms/token a 4096):

| caminho | prefill reaproveitado | custo do wrapper | total evitável |
|---|---|---|---|
| pergunta independente | 143 tok (0,43 s) | 0,49 s | **0,92 s** |
| multi-turno, turno 2 | 312 tok (0,94 s) | 0,49 s | **1,43 s** |

**🔴 Correção (§62.15).** A linha do multi-turno veio de um prompt *construído*
que estendia o anterior — não da estrutura de produção. O cliente remove o
`Contexto:` dos turnos anteriores (§61.8), e é exatamente isso que faz o prompt
do turno seguinte divergir do anterior: **o reuso por sessão, byte-idêntico, é
~0 sem o avanço de prefixo fora do caminho** (medido: `H_3` = 563 tok ≈ 1,3-1,6 s
por turno, pago em CPU ociosa). A coluna "custo do wrapper" continua valendo: é
por request e independe de reuso.

Contra um TTFT de ~5 s (regime rápido), **0,49 s por request vale para toda
carga** — não só para a que reaproveita prefixo — e o texto já está provado
**byte-idêntico** (§62.9): o risco de qualidade da troca é **zero medido**, o
que resta é risco de engenharia (processo, concorrência, streaming). Os números
de reuso desta tabela estão corrigidos no bloco 🔴 acima e no §62.15.

**Respondido no §62.14**: são **~0,40 s** reconstruindo, a cada request, um FST
de 262k tokens e o filtro mel de áudio — nenhuma flag controla isso.

### 62.14 Onde os 0,49 s estão: **o servidor reconstrói tokenizer e filtro de áudio a cada request** 🔴

`experiments/exp_piso_verbose.py` sobe o mesmo `serve` com `--verbose` e manda 3
requests. O log entrega a conta inteira, e é pior do que "wrapper lento":

| o que o log mostra | frequência | custo |
|---|---|---|
| `Converted 262158 tokens into 278614 state FST` | **1 por request** | **241-268 ms** |
| `mel_filterbank.cc: Missing 10 bands` (frontend de **áudio**) | **1 por request** | ~150 ms |
| `Using backend/cpu_thread_count/max_num_tokens/speculative_decoding from config` | 4 linhas por request | o resto |
| `subgraph 2 (prefill_128)`, `subgraph 1 (prefill_1024)`, `subgraph 0 (decode)`, `subgraph 3 (verify)` | boot | — |

Timestamps do log (em microssegundos, mesmo processo), requests 2 e 3:

    req 2:  mel  ...214.920586  ->  FST pronto ...215.327772   =  407,2 ms
    req 3:  mel  ...216.740684  ->  FST pronto ...217.135252   =  394,6 ms

**Orçamento do piso de 0,853 s, fechado:**

| item | HTTP | biblioteca |
|---|---|---|
| prefill dos 20 tokens (mesmo motor) | 0,29 s | 0,29 s |
| **mel + FST do tokenizer** | **0,40 s** | **0 s** |
| config por request + template + buffers | ~0,16 s | ~0,05 s |
| total | **0,85 s** | **0,37 s** |

Ou seja: **~71% do custo do wrapper é reconstruir, a cada request, um FST de
262k tokens e um filtro mel de áudio** — este último inútil numa API de texto.
Não é sintonia: é reconstrução. E a biblioteca não paga, porque o tokenizer
pertence ao `Engine`, que vive uma vez.

**Bônus de mechanism, o `prefill_128`:** o motor tem subgrafos compilados para
lotes **fixos** de prefill — 128 e 1024 tokens. Isso fecha o modelo do §62.10
com mais precisão: o prefill não é "custo por token liso", é `n passes` de custo
`custo_do_passe(janela)`, com passos de 128/1024 tokens. Consequência prática e
medível: **um prompt de 129 tokens custa 2 passes**, ou seja, quase o dobro de
um de 128; e o custo marginal por token é `custo_do_passe ÷ 128`. Também explica
o `prefill` de 20 tokens levar 0,29 s: ele paga um passe inteiro de 128.

**Nenhuma flag controla isso.** Procurado no upstream e **não existe** issue
pública sobre o FST ser reconstruído por request (busca feita; o que existe é
material genérico sobre custo de tokenização). As saídas reais são duas:

1. **Wrapper próprio sobre `litert_lm`** (§62.9, texto byte-idêntico já provado)
   — resolve os dois de uma vez: 0,40 s de FrontEnd e 0,49 s de wrapper somados
   com o reuso de prefixo.
2. **Reempacotar o `.litertlm` só com as assinaturas de texto** — ataca só o
   filtro de áudio (~150 ms), **não** o FST, e ainda é um build novo para
   validar. Registrado como hipótese, não como plano.

### 62.15 A taxa de reuso real: o LCP existe, mas o prompt **reescreve** o turno anterior 🔴

`experiments/exp_reuso_estrutura.py`. Primeiro o que **não** existe: taxa de
reuso de tráfego. Não há log de payload — o access log do uvicorn vai para
`/tmp/opencode/uv3.log` e tem **10 `POST /perguntar*`, todos dos meus testes**,
sem corpo. O mix de carga real não é recuperável localmente. O que **é** exato é
a estrutura dos prompts que o cliente monta, medida com o tokenizador e o motor
reais: `create_conversation(messages=...)` + `token_count`, com constante de
correção de 10 tok calibrada na própria sessão (a criação é preguiçosa; o
método manda uma mensagem mínima e o KV inclui ela e os tokens gerados).

Conversa real de 3 turnos (perguntas e respostas reais, contexto de ~4.200
chars por turno):

| turno | prompt de produção | LCP com o turno anterior | fração |
|---|---|---|---|
| 1 | **1.272 tok** | — | — |
| 2 | **1.692 tok** | 151 tok (só o sistema) | 8,9% |
| 3 | **1.693 tok** | **563 tok** | 33,3% |

O bloco de sistema (`INSTRUCOES`) custa **151 tok**. O LCP do turno 3 é
563 = `[sistema, pergunta1', resposta1]`.

**A armadilha: esse LCP não é alcançável por sessão, e o motivo é o §61.8.**
`_sem_contexto_recuperado` remove o bloco `Contexto:` das mensagens de usuário
do histórico, então o prompt do turno 2 é `[S, q1', a1, c2+q2]` e o do turno 3 é
`[S, q1', a1, q2', a2, c3+q3]`: a divergência acontece **exatamente onde o turno
anterior tinha `c2+q2`** e o seguinte tem `q2'`. Uma sessão viva, depois de
responder o turno 2, tem `[S, q1', a1, c2+q2, a2]` no KV — e a biblioteca não
tem rewind nem fork. Ou seja: **a correção do §61.8 (tirar o contexto dos turnos
anteriores) é justamente o que impede o reuso de KV entre turnos** — as duas
disputam o mesmo desenho.

A variante sem essa correção (histórico cru, prompts crescendo
monotonicamente) foi medida — o reuso funciona e é caro:

| turno | prefill REAL (incremento) | KV ao fim | wall |
|---|---|---|---|
| 1 | 1.271 tok | 1.334 | 4,90 s |
| 2 | **1.133 tok** | 2.511 | 4,14 s |
| 3 | **1.041 tok** | 3.613 | 4,38 s |

O reuso é perfeito (só a mensagem nova é prefilled) — mas o KV cresce
~1.210 tok/turno com respostas de 60 tok. Com resposta de tamanho de produção
(~380 tok) o crescimento é ~1.510 e **estoura a janela de 4096 no turno 3**
(1.334 + 1.510 + 1.510 = 4.354). Não há saída por configuração:
`InputOverflowStrategy` existe **só no caminho de embeddings** nesta versão
(conferido no pacote), e para geração não há truncamento de KV — a sessão erra.
E a mudança de texto exigiria revalidar o holdout. **Rejeitada como caminho.**

**Um 🔴 meu, que custou uma rodada inteira:** a primeira versão do bloco B
semeava a conversa (`create_conversation(messages=[...])`) e mandava o turno — e
mediu 2.791 tok "sem reuso". Não era o motor: a criação é **preguiçosa** (`kv =
0` até o primeiro send), então o primeiro envio prefilla o preface inteiro e a
medição nunca via o incremento. O desenho certo é turno a turno com geração
real, como no `exp_piso.py`.

**O que sobra para o wrapper, byte-idêntico: o avanço de prefixo fora do
caminho.** Depois de responder o turno k, `H_{k+1} = [S, q1', a1, ..., q_k',
a_k]` é **inteiramente conhecido** (a resposta `a_k` acabou de ser gerada). Um
wrapper pode pré-prefillá-lo numa sessão parada e, quando o turno k+1 chegar,
prefilar no caminho crítico apenas `c_{k+1}+q_{k+1}`. O valor é o tamanho de
`H_k` (563 tok no turno 3 ≈ 4-5 passes de 128 ≈ **1,3-1,6 s** de caminho
crítico, §62.16); o preço é o **mesmo trabalho de CPU**, feito enquanto o CPU
está ocioso. Não construído — exige renderizar o template fora da conversa
(`render_message_to_string` existe e é a pista) e bookkeeping de sessões. Sob
contenção de CPU é perda: trabalho extra sem tempo ocioso para escondê-lo.

**Valor do wrapper, com o escopo fechado:** 0,49 s por request (**sempre**,
qualquer carga), teto de geração real (o caso #15) e — se o avanço fora do
caminho for construído — ~1,3-1,6 s por turno em conversa.

### 62.16 O prefill anda em **passes de 128 tokens**, ~0,30 s cada

Mesmo motor, mesmo `[S]`, prompt de tamanho crescente (`exp_reuso_estrutura.py`,
bloco C). A curva fecha com uma granularidade que o §62.10 não tinha:

| prefill | passes de 128 | TTFT | s/passe |
|---|---|---|---|
| 190 tok | 2 | 0,61 s | 0,305 |
| 256 | 2 | 0,63 s | 0,315 |
| 289 | 3 | **0,93 s** | 0,310 |
| 355 | 3 | 0,91 s | 0,303 |
| 619 | 5 | 1,53 s | 0,306 |
| 1.114 | 9 | 3,19 s | **0,354** |
| 1.477 | 12 | 4,17 s | 0,348 |

O degrau está onde o §62.14 previu: entre 101 e 134 tokens de texto (256 → 289
de prefill) o custo salta **+0,30 s, exatamente um passe**; entre 35 e 101
tokens de texto (190-256 de prefill) é **plano** (0,61-0,63 s). O custo por
passe sobe de 0,30 para 0,35 s quando a sequência passa de ~600 tokens (atenção
sobre prefixo maior) — mesma física do §62.10, mas em degraus, não em reta: o
`b = 3,0 ms/token` de lá é a média disto (0,30 s ÷ 128 = 2,34 ms/token, mais o
crescimento).

O `prefill_1024` **não apareceu como degrau** no intervalo medido (até 1.477
tok) — a curva fica compatível com passes de 128 em todos os pontos. Limite
honesto do desenho: os alvos "1.024" e "1.025" caíram no **mesmo texto**
(arredondamento de repetição do filler), então a fronteira dos 1.024 **não foi
realmente sondada**.

Numa sessão viva, o incremento paga `ceil(n/128)` passes: o turno 2 do bloco B
prefillou 1.133 tok (**9 passes**) e a continuação do bloco C prefllou 1.197
(**10 passes**). Caveat de medição: `time_to_first_token_in_second` do bench
**não** se mostrou por turno (ficou cravado no valor do primeiro), então números
por turno ali são `wall` + `last_prefill_token_count`, não o campo do bench.

**Resposta à pergunta do agrupamento:** a biblioteca **não tem batching entre
sessões** — o prefill de cada conversa são os passes dela, sem primitiva de
juntar duas requisições num passe. Não há "desenho de agrupamento" a decidir no
wrapper; o que existe é a **quantização**: incrementos pagam `ceil(n/128)`
passes, ±20% de variação no tamanho do prompt normalmente não muda nada, e
**1 token a mais na fronteira custa +0,30 s**. O packing do cliente já está no
ponto Pareto (§62.3) e a quantização não move esse ponto.

### 62.17 O wrapper foi **feito e adotado**: 28/29 byte-idênticos, e o 29º é o teto de geração funcionando ✅ ADOTADO (2026-10-18)

O item que o §62.18 apontava como próximo passo agora existe:
`src/epidemai/wrapper_litert.py` — um serviço HTTP no **venv do próprio
runtime** que fala **o mesmo protocolo SSE do `litert-lm serve`**. Por isso a
troca foi de processo, não de código do cliente: `llm/config.json` e o
endpoint continuam iguais.

Por que um processo e não uma biblioteca dentro do app: o venv de runtime não
tem FastAPI (conferido), e — mais importante — a fronteira de processo é o que
permite trocar o runtime depois sem reescrever o cliente.

**O que ele remove (medido, `exp_wrapper_bitex.py`, mesmo endpoint 8081,
mesmos prompts, mesmo dia):**

| prompt | servidor oficial | wrapper | diferença |
|---|---|---|---|
| 3 prompts (sha igual) | 1,15 / 1,11 / 1,11 s | **0,84 / 0,65 / 0,67 s** | **−0,31 a −0,46 s** |

É o +0,49 s/request do §62.13 aparecendo no resultado, como previsto.

**O critério pré-registrado era texto byte-idêntico. Resultado: 28/29.**
A que difere é a **#14**, e a causa é o **teto de geração que passou a valer**:
4.066 chars contra 13.325 da referência — e a referência é **repetição
degenerada** (o fragmento ".\n\n[Fonte 3] também menciona a" repete **82×** e
termina no meio da frase, cortada pela janela). O texto do wrapper é
**prefixo estrito** do da referência (4.066 de 4.066 chars coincidem), ou
seja: mesmo começo, o wrapper para antes.

**🔴 Emenda ao pré-registro, decidida depois de ver o número.** "Byte-idêntico
ou rejeitado" foi mantido como critério, e a #14 o viola — então isto não é
otimização, é **mudança de sistema**, e vai ser julgado pela métrica do
holdout (`exp_fidelidade_wrapper.py`, mesmas métricas do §62.6):

| métrica | wrapper | referência 4096 | igual? |
|---|---|---|---|
| `gab_presente` | 93,1% | 93,1% | sim |
| `precisao_num` | 18,5% | 18,5% | sim |
| `abstencoes` | 0 | 0 | sim |
| `sem_lastro` | 0 | 0 | sim |

**Fidelidade preservada nas 29.** Adotado.

**O que o wrapper entrega, além dos 0,4 s:** teto de geração real. A #14 é a
demonstração: um laço degenerado que no servidor oficial queimava 13.325 chars
agora para em 4.066 — 4× antes. É a #15 (7.060 tokens, 401,8 s) do §62.4
deixando de ser uma possibilidade.

**🔴 Erros meus, todos antes do resultado valer:**

- **Prompt duplicado.** A primeira versão mandava a lista inteira em
  `messages=` **e** a última mensagem no envio — o template repetiria a
  pergunta. Nenhum erro, nenhuma exceção: só o texto mudando. Pego pelos 6
  testes de `_dividir`, que existem por isso.
- **`temperature` não aplicado.** A segunda versão ignorava o parâmetro e o
  motor amostrava no default dele — o servidor aplica 0,1, então o texto ia
  divergir. Corrigido com `SamplerConfig(temperature=...)` explícito.
- **Assinatura faltando na fila** (`stream()` sem `temperature`), pego no
  primeiro request — e um race de restart que deixou a porta 8081 presa.
- **Dois testes meus errados** (não o código): o primeiro inventava um contrato
  que `montar_mensagens` não produz; o segundo afirmava que o preface terminava
  em `user`, e ele termina em `assistant`.

**Limitação conhecida e aceita:** um request por vez, **fila FIFO**. O decode é
serial por natureza em CPU e o piso medido é por request (§62.13); duas
gerações simultâneas se contenderiam sem ganhar throughput.

**A fila foi medida depois** (`exp_wrapper_fila.py`, 3 perguntas reais, mesma
sessão de máquina, braços sequencial / concorrente / repetição):

| braço | total | textos idênticos aos do sequencial |
|---|---|---|
| A. sequencial | 53,71 s | (referência) |
| B. **3 disparadas juntas** | **53,73 s (+0,02 s)** | **sim, 3/3** |
| C. repetição depois | — | **sim, 3/3** |

Três leituras: **(1)** serializa — o total concorrente é o sequencial com
+0,02 s, então ninguém ganhou nada em paralelizar e ninguém perdeu;
**(2)** o `Engine`, que não é thread-safe por contrato, **sobreviveu** (braço C
idêntico ao A); **(3)** o texto é byte-idêntico sob concorrência.

E o braço B expõe o ponto fraco: **a espera cai inteira no TTFT**. A pergunta
que entrou por último na fila teve **TTFT de 27,53 s** (mesmo prompt: 0,44 s
no sequencial) — ela esperou as outras duas gerarem. Com um request de 26,8 s
de geração na frente, quem chega depois só vê o primeiro token 27 s depois, e
**não há controle de admissão**: a fila não recusar nem limitar nada. Isso é
aceitável no uso medido (um consumidor interativo) e **não** é aceitável como
serviço multi-cliente sem uma política de profundidade/timeout — registrado
como limitação conhecida, não como bug.

**Operação:** `subir(wrapper=True)` em `exp_ab_reinicio.py` sobe e espera; o
rollback é `subir(wrapper=False)` (volta ao `litert-lm serve`). Duas
armadilhas registradas no código: `pid_do_servidor()` acha **só** o servidor
oficial (com o wrapper no ar devolve `None` → use `pid_do_llm()`), e o `ps`
mostra **primeiro** a linha do `bash -c` que lançou o wrapper, que tem o nome
do script dentro dela mas não é o processo — derrubar o bash não derruba o
wrapper e a porta 8081 fica presa (isso aconteceu).

### 62.20 O decode é **4× mais rápido do que o nosso próprio doc dizia**, e não é gargalo de banda ✅ MEDIDO (2026-10-18)

Pergunta: "o decode está ineficiente?". Três coisas podem limitar o decode —
banda de memória, escala com threads, custo do MTP — e as três foram medidas
no motor (`exp_decode_efiq.py`).

**1. 🔴 O número do doc estava errado por 4×, por métrica misturada.**
`llm_client` afirmava decode ~82,8 ms/token (12 tok/s). Esse número é **E2E por
token**: dividia o tempo *total* da chamada (retrieval + prefill + piso do
wrapper + decode) pelos tokens gerados, e chamava tudo isso de "decode". O
`enable_benchmark` separa as fases:

| fase | o que o doc dizia | bench do motor (4 threads, MTP on) |
|---|---|---|
| decode | 82,8 ms/tok (12 tok/s) | **21,4 ms/tok (46,7 tok/s)** |
| prefill | 3,59 ms/tok | 2,72 ms/tok (367 tok/s) |

Conferência independente, com dado de produção: a resposta de 3.797 chars do
teste de fila levou 26,76 s; tirando ~3,5 s de prefill sobram ~23 s para ~1.000
tokens = **43 tok/s**. Bate. O cabeçalho de `llm_client` foi corrigido.

**2. Não é banda de memória.** Medida (numpy, vetores de 256 MB):

> 🔴 **Este item foi corrigido no §62.21.** A conclusão está errada e o erro é
> meu: eu contei o **arquivo inteiro** (2,47 GB) como tráfego por token. O
> model card oficial diz que o `.litertlm` é **0,79 GB de pesos do decoder +
> 1,12 GB de embeddings memory-mapped** — e só o decoder é lido no decode.
> Com a conta certa (0,79 GB/token), o decode a 46,7 tok/s exige 36,9 GB/s
> contra 36,3 GB/s disponíveis: **estamos no teto de banda**, não com folga.
> A tabela de banda abaixo continua válida como medida; o que ela prova é
> outro: a banda **sobe com núcleos** (16,7 → 36,3 → 44,2 GB/s), e é por isso
> que threads ajudam até 4-8 e depois param.

| padrão | 1 proc | 2 | 4 | 8 |
|---|---|---|---|---|
| triad (2 leituras + 1 escrita) | 21,5 | 24,3 | 25,3 | 31,7 GB/s |
| **só leitura** (o padrão do decode) | 16,7 | 27,4 | **36,3** | **44,2 GB/s** |

Se o decode lesse os 2,47 GB do modelo por token a 46,7 tok/s, exigiria
**115 GB/s** — impossível nesta máquina. Logo o modelo **não** é lido inteiro
por token (E2B = parâmetros efetivos, e o subgrafo de decode exclui as torres
de visão/áudio), e a banda tem folga de uma ordem de grandeza. O gargalo é
compute/framework, não memória.

**3. A escala com threads tem joelho em 4** (motor livre, prompt real de
produção, 120 tokens de decode, MTP on):

| threads | 1 | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|
| **decode tok/s** | 20,9 | 33,6 | 46,7 | 46,5 | **50,5** | 49,2 |
| prefill tok/s | 155 | 261 | 368 | 356 | 386 | 387 |

Âncora de deriva: 46,8 tok/s na repetição do threads=4 (a primeira deu 46,7).
Isto é a medição mais útil do §: **2,2× de 1→4 threads e depois nada**. Mais
threads não vão nos salvar; 6 threads não ajuda, 12 é pior que 8.

**4. O MTP vale 1,53× no decode** (46,7 contra 30,5 tok/s sem MTP, threads=4).
O §59.5 mediu **1,18×** — de novo E2E, diluído pelo prefill e pelo piso. O
MTP está entregando quase o dobro do que o doc registrava.

**5. 🔴 threads=8 é melhor e o §62.7 estava errado.** A/B/A/B com reinício,
**stack completa** (retrieval, guard, SSE), 4 perguntas por braço:

| braço | total mediana | ttft mediana | texto |
|---|---|---|---|
| threads=4 (8 medidas) | 8,31 s | 5,24 s | — |
| threads=8 (8 medidas) | **8,01 s** | 5,26 s | **byte-idêntico** (4 hashes, 1 por pergunta) |

**−0,30 s**, e as duas repetições de cada braço concordam dentro de 0,2 s. O
§62.7 mediu 8 threads como +0,37 s porque mediu **TTFT com o servidor
oficial** — lá o custo por request do servidor competia com o ganho dos
threads; com o wrapper (piso ~0) o quadro inverte. **threads=8 adotado**, com
o texto byte-idêntico como critério.

**6. O que realmente custa é quantos tokens se escreve.** No holdout com o
wrapper: 5.205 tokens gerados = **111 s de decode** contra 237 s de total. E a
repetição degenerada, **depois do teto**, é **0,3% dos tokens** (14 tokens,
todos da #14) — ou seja, **não há desperdício**: é resposta legítima longa
(mediana 141 tokens, cauda 556).

**Limite honesto deste estudo:** não há GGUF desta modelo para comparar com
llama.cpp na mesma máquina (offline; o artefato é `.litertlm`), então
"ineficiente" foi medido **contra a máquina**, não contra uma implementação de
referência. Também não medido: batch > 1 (o wrapper é FIFO) e afinidade de CPU
por núcleo.

**Próximo passo com número:** o teto de 900 tokens está **1,6× acima da maior
resposta legítima medida** (556 tokens — e não os 253 que a §59 usava, ou seja
o próprio dado antigo estava subestimado). Baixar para 600 não corta nenhuma
das 29 respostas do holdout e corta a cauda patológica ~6 s antes. Exige
revalidação de fidelidade com o protocolo do §62.17, então fica **registrado,
não aplicado**.

### 62.21 Prefill é o maior item (41%), o Google mede com lote 1024 — e esse knob é uma **armadilha** 🔴 (2026-10-18)

Pergunta: "o prefill é o nosso gargalho? existe ferramenta que ajude?". O
deepsearch foi atrás de técnicas e achou um knob local **e** um número de
referência. Os dois mudam o quadro.

**1. O orçamento, com pesos de verdade** (holdout de 29 com o wrapper,
`total − ttft` como decode, retrieval e piso medidos):

| componente | mediana | soma (29) | % do total |
|---|---|---|---|
| **prefill** (deduzido) | 3,46 s | 98 s | **41%** |
| decode (`total − ttft`) | 2,18 s | 93 s | 39% |
| recuperação (§54) | 1,20 s | 35 s | 15% |
| piso do wrapper (§62.13) | 0,40 s | 12 s | 5% |

Prefill é o maior item isolado, mas decode está colado. Nos 5 pedidos mais
lentos, o decode é quem estoura (#14: 4,8 s de ttft + **15,7 s** de decode).

**2. 🔴 Correção do §62.20: nós ESTAMOS no teto de banda.** O §62.20 mediu
"não é banda de memória" contando o arquivo inteiro (2,47 GB) como tráfego
por token. O model card oficial do Gemma4-E2B diz que o `.litertlm` de
2,58 GB é **0,79 GB de pesos do decoder + 1,12 GB de embeddings
memory-mapped** — e é só o decoder que o decode lê:

| threads | tok/s | tráfego (0,79 GB/token) | banda disponível (leitura) | uso |
|---|---|---|---|---|
| 4 | 46,7 | 36,9 GB/s | 36,3 GB/s | **102%** (no limite) |
| 8 | 50,5 | 39,9 GB/s | 44,2 GB/s | **90%** |

Ou seja: **o decode é banda-bound e é por isso que threads param de ajudar** —
não por falta de paralelismo, porque não há bytes sobrando. O resto (o
`cabeçalho` do §62.20) segue válido: escala 2,2× de 1→4 threads, joelho
depois.

**3. O deepsearch achou um knob local: `NUM_PREFILL_TOKENS`** — variável de
ambiente lida por `litert_lm/engine.py` ao construir o `Engine`, **não
exposta no construtor**. Ele define o lote do prefill. E o Google mede o
Gemma4-E2B **com 1024 tokens de prefill**: "All benchmarks were taken using
1024 prefill tokens and 256 decode tokens" (model card). Era a alavanca
óbvia: nosso prefill roda em passes de 128 e lê 0,79 GB de pesos por 128
tokens.

**4. 🔴 O knob QUEBRA a geração. Medido, não suposto.** O bench reportou um
ganho bonito — prefill de 403 → 466 tok/s (+15,6%) — e o tempo de parede
caiu de 4,41 s para 1,38 s. Era mentira: **`NUM_PREFILL_TOKENS` trunca o
prompt no tamanho do lote**. O texto com o knob ligado:

| knob | saída | wall | prefill reportado |
|---|---|---|---|
| default (128) | começa em "As estratégias…" | 5,02 s | 1.271 tok |
| **256** | começa em " planejamento e da execução de ações…" | **2,24 s** | 256 tok |
| **512** | começa em " 1.120/2008. [Fonte 1] Pergunta: …" | **2,83 s** | 512 tok |

O modelo está respondendo sobre um contexto **cortado** (e no caso de 512
inclusive ecoando a marca `Pergunta:`). É o knob do **benchmark de tamanho
fixo** — `benchmark.py` documenta "prefill_tokens: Number of tokens for the
prefill phase", e é por isso que o model card fala em 1024: aquele número é
de benchmark, não de produção. **Nunca setar fora de benchmark.**

**5. Onde estamos contra a referência publicada** (mesmo modelo, LiteRT-LM,
CPU, tabela oficial do Google):

| dispositivo (referência) | prefill tok/s | decode tok/s |
|---|---|---|
| Intel Lunar Lake (x86) | 435 | 30 |
| Samsung S26 Ultra | 557 | 47 |
| MacBook Pro M4 Max | 901 | 42 |
| **nosso i5-12450H (8 threads)** | **403** | **~57** (estável; §62.22) |

Estamos em **93% do melhor número x86 publicado no prefill** e **acima de
todos os números publicados no decode**. Ressalva de comparação: o 435 do Lunar Lake
é prefill de 1024 tokens em modo benchmark (4 threads); o nosso é um prompt
real de 1.271 tokens em 10 passes (8 threads).

**6. O que sobra para o prefill, com o número ao lado** — nenhum é gratuito:

| alavanca | ganho | custo |
|---|---|---|
| threads=8 (já adotado) | +8% prefill | nada |
| `NUM_PREFILL_TOKENS` | — | **quebra a resposta** |
| top_k 5 → 3 | ~−40% de prefill (~1,4 s) | recall@5 82,8% → **75,9%** |
| avanço de prefixo fora do caminho | 1,3-1,6 s no turno ≥2 | não construído, CPU ociosa |
| rerank fora do caminho (0,68 s dos 1,2 s de recuperação) | ~0,5 s | não construído |

**Veredito:** o prefill é o maior item isolado, mas **não há knob de software
que o reduza sem custo de fidelidade** — o único que existia era uma armadilha,
e a comparação com a referência publicada mostra que já estamos perto do que
esta classe de máquina entrega.

### 62.22 "50,5 ou 36 tok/s?" — a reconciliação, e um deadlock no wrapper 🔴 (2026-10-18)

Pergunta de quem lê os números: **50,5 tok/s (bench) contra ~36 tok/s (E2E) —
qual é o certo?** A resposta é: os dois medem coisas diferentes, e **não há
decaimento** — a hipótese que eu mais temeria (decode ficar mais lento conforme
o KV cresce) foi refutada por medição.

**O experimento** (`exp_decode_decaimento.py`): mesma engine, mesma pergunta
real, gerações com teto de 50/100/200/400/800 tokens. Contagem de tokens **do
bench** (exata, sem chars/token), e o tempo do decode separado do prefill.

| teto | tokens gerados | chars | chars/token | prefill | decode | **tok/s efetivo** |
|---|---|---|---|---|---|---|
| 50 | 51 | 209 | 4,10 | 3,13 s | 1,19 s | **43,0** |
| 100 | 102 | 411 | 4,03 | 3,04 s | 1,95 s | **52,2** |
| 200 | 202 | 773 | 3,83 | 3,12 s | 3,68 s | **54,9** |
| 400 | 386 | 1.501 | 3,89 | 3,18 s | 6,77 s | **57,0** |
| 800 | 386 | 1.501 | 3,89 | 3,25 s | 6,84 s | 56,5 |

Duas leituras, e a segunda é a que fecha a conta:

1. **Não há decaimento — há aquecimento.** O decode **sobe** com o tempo
   (43 → 57 tok/s): os primeiros tokens pagam cache/branch cold, depois
   estabiliza em ~57. E a razão pela qual a atenção não faz o decode
   degradar é estrutural: **29 das 35 camadas têm `sliding_window: 512`**, ou
   seja, o custo da atenção é limitado por janela, não pelo comprimento total.
   (O "800" gerou 386 tokens: o modelo terminou sozinho.)
2. **O "36 tok/s" era uma conta minha com chars/token estimado.** As respostas
   do teste de fila eram degeneradas e repetitivas; a 3,9 chars/token uma
   resposta de 3.095 chars vira 794 tokens e o "rate" aparente desce. A razão
   real está em **3,83-4,10** — o número do prompt — e com a contagem exata do
   bench o decode é **43-57 tok/s**, não 36.

**Reconciliação com o E2E da mesma pergunta** (1.501 chars, que é a resposta
que o holdout mediu):

| etapa | tempo |
|---|---|
| motor (prefill + decode) | 9,95 s |
| E2E do POST | 12,82 s |
| **sobra de infraestrutura** | **2,87 s** = retrieval (1,2 s) + piso (0,4 s) + SSE/fila |

Ou seja: o número do motor é o **teto** do que a inferência entrega, e o E2E
soma 2,87 s de serviço em volta. É essa fração que o §62.13 (piso do wrapper)
e o §54 (retrieval) já atacam.

**E a banda, agora com o número certo.** 57 tok/s × 0,79 GB de pesos do
decoder = **45,0 GB/s**, contra 44,2 GB/s de leitura disponível com 8 threads
(**102%** — o excedente vem de cache L3). Confirma o §62.21: **o decode está
no teto de banda**, e é por isso que mais threads não ajudam.

**🔴 Um deadlock encontrado no wrapper.** Ao testar o `SIGTERM` para este
experimento: o processo não encerrava. `parar()` chamava `httpd.shutdown()`
**de dentro do handler de sinal, na mesma thread que estava em
`serve_forever()`** — `shutdown()` espera `serve_forever` sair, e
`serve_forever` não pode rodar porque a thread está presa no handler. Os
experimentos só seguiam porque o `parar()` deles tem `SIGKILL` de fallback
depois de 30 s. Corrigido: o handler marca um `Event`, e quem chama
`shutdown()` é a thread principal, fora do `serve_forever`. Medido depois:
**SIGTERM encerra em 505 ms**. Isso estava em produção desde o §62.17.

### 62.23 O teto de geração: 900 → **700**, e a proposta de 600 que a medição derrubou ✅ ADOTADO (2026-10-18)

O §62.20 deixou anotado: "teto 900 → 600, não corta nenhuma das 29". **Não
cortava.** A contagem exata (`exp_tokens_exatos.py`, `Engine.tokenize` sobre as
29 respostas reais — não `chars / 3,9`) mostra que a maior resposta **legítima**
é **607 tokens** (#20: 2.156 chars, 3,55 chars/token), não 556. Com teto 600 a
#20 seria cortada — no meio da frase, que é pior que os 4,4 s economizados.

**A distribuição real** (28 respostas inteiras, teto 900):

| | tokens |
|---|---|
| mediana | 124 |
| p90 | 253 |
| **máxima (#20)** | **607** |
| #14 (patológica, cortada) | 902 |

**A escolha, com o critério declarado:**

| teto | corta legítimas | margem sobre a maior | poupa na cauda (900→teto) |
|---|---|---|---|
| 600 | **1** ❌ | 0,99× | 6,6 s |
| 650 | 0 | 1,07× | 5,5 s |
| **700 (adotado)** | 0 | **1,15×** | **4,4 s** |
| 750 | 0 | 1,24× | 3,3 s |
| 900 | 0 | 1,48× | 0 s |

**Critério, não preferência:** zero respostas legítimas cortadas **com margem
acima de 1,1×**. 650 passaria o teste das 28 de hoje, mas a uma margem de 1,07×
— e uma resposta legítima de 650 tokens seria cortada com a mesma brutalidade,
em tráfego que não é o holdout. 700 é o menor valor que sobrevive a isso.

**Validação (protocolo do §62.17, holdout completo):**

| comparação | resultado |
|---|---|
| teto 700 vs teto 900 | **1/29 diferente — só a #14**, e o texto novo é **prefixo estrito** do antigo (3.178 chars contra 4.066) |
| teto 700 vs servidor oficial | 28/29 byte-idênticos (a 29ª é a mesma #14) |
| #20 (607 tok) e #21 (540 tok) | **intactas** |
| `gab_presente` / `precisao_num` / `abstencoes` / `sem_lastro` | **93,1% / 18,5% / 0 / 0 — idênticas** |
| tempo total das 29 | 237 s → **227 s** |

Ou seja: a mudança **não toca nenhuma resposta legítima** e encurta a única
patológica em 888 chars (~20 tokens, 0,4 s — o ganho maior da cauda, os 4,4 s,
está no que a #15 faria se ocorresse, e ela é de outro holdout). **Adotado.**

**🔴 Um erro de processo meu, que quase invalidou a validação.** A primeira
rodada deu "0/29 diferentes" contra o teto 900 — impossível, já que a #14 tem
902 tokens. Causa: `max_tokens=MAX_TOKENS_NOMINAL` é **default de função,
avaliado na importação**; o serviço da API estava no ar desde antes da mudança e
continuava mandando 900. Só apareceu porque "nenhuma resposta mudou" é
estranho demais. A lição é geral: **mudança de constante em módulo não vale
para processo já no ar**, e o sintoma é silencioso. O reinício do serviço está
registrado no procedimento.

**Testes de caracterização** (`TestTetoDeGeracao`, 3): o teto fica acima da
maior resposta legítima medida; a margem fica ≥1,1×; e o teto continua bem
abaixo do que um laço degenerado produziria (7.060 tokens na #15, §62.4). É o
que impede repetir o erro de propor 600 sem tokenizar.

**O que este item realmente comprou, com honestidade:** pouco em média, algo
significativo em cauda. O holdout tem **uma** resposta patológica em 29 e ela
já era cortada; o ganho real é de ~0,4 s em 227 s. O valor do teto não é a
média — é que **nenhuma resposta legítima é cortada** e o pior caso tem teto
duplo (700 tokens de geração + janela de 4096 no servidor). Registro o número
para não vender o item como o que ele não é.

### 62.24 A recuperação é **100% reranker**, e o item "tirá-lo do caminho crítico" era impossível ✅ MEDIDO (2026-10-18)

A lista de pendências tinha "rerank fora do caminho (~0,5 s dos 1,2 s de
recuperação)". **A premissa era falsa**, e medir a fase baixa de antes de
aceitar o número mostra por quê.

**1. Onde estão os 1,19 s** (`exp_recuperacao_fases.py`, 3 perguntas × 3 reps,
cronometrando cada método, com aquecimento):

| fase | mediana | % do retrieval |
|---|---|---|
| **rerank (cross-encoder)** | **1.207,8 ms** | **102%** |
| embed da query | 9,9 ms | 1% |
| BM25 | 0,3 ms | 0% |
| denso (cosseno sobre a matriz em RAM) | ~0 ms | 0% |
| empacotamento (`build_context`) | ~0 ms | 0% |

Ou seja: **o retrieval É o reranker** — as outras fases somam 10 ms. E o
"~0,5 s" da lista era metade do valor real.

**2. 🔴 O item é impossível, não só caro.** O reranker **decide quais 5 chunks
entram no prompt** (§49: foi ele que promoveu o ouro da #18 no §50.4 e que
diferenciou pt-v2 de mmarco em 7,3 pp de @3). Tirá-lo do caminho crítico é
trocá-lo por outra seleção — o que muda o prompt e o texto. Não é otimização,
é decisão de fidelidade disfarçada de latência.

**3. O que dava para fazer: fazer a mesma conta mais rápido.** `_pontuar`
(retrieval.py:309) roda `ce.predict(pares, batch_size=8)` com batch
**hardcoded**, sem controle de threads. Batching não muda o score de um par —
o cross-encoder pontua cada par independentemente — então isto é segurança por
construção. Medido (`exp_rerank_batch.py`, mesmos pares, `np.allclose` em
todas as 8 combinações):

| threads | batch | ms |
|---|---|---|
| **4** | **8** | **951,9** ← adotado |
| 8 (default do torch nesta máquina) | 8 | 1.400,2 |
| 4 | 16 | 1.356,1 |
| 4 | 64 | 2.293,6 |

**−32%** no reranker. E a leitura contraintuitiva: **batch maior é pior** (o
pool tem 23-32 pares; batch 64 só paga padding) e **4 threads é melhor que 8**
porque a máquina é híbrida (4 P-cores + 4 E-cores) e o torch com 8 threads usa
os lentos.

**4. Confirmado no caminho real** (`exp_torch_threads_ab.py`, A/B/A/B com
reinício da API, 4 perguntas, **sha256 da resposta**):

| braço | TTFT mediana | total mediana | por pergunta |
|---|---|---|---|
| threads=8 | 4,81 s (repetições: 4,82 / 4,81) | 9,80 s | 4,65 · 6,13 · 4,64 · 4,99 |
| **threads=4** | **4,57 s** (4,57 / 4,56) | **9,50 s** | **4,55 · 5,73 · 4,46 · 4,60** |

**−0,24 s de TTFT, as 4 perguntas melhoraram, texto byte-idêntico.** As duas
repetições de cada braço concordam em 0,01 s — é a primeira medição de config
nesta sessão em que o efeito é maior que a variação intra-sessão.

**🔴 A primeira tentativa desta validação foi inválida** e vale registrar: sem
aquecimento, o **primeiro request de cada braço pagava ~10 s de carga de
modelo** — `/health` é liveness puro e não toca índice nem carrega embedding
nem cross-encoder. O efeito medido era ruído (variação de 8,23 s contra 5,89 s
no mesmo config). Corrigido com uma pergunta de aquecimento descartada. É a
mesma classe de erro do §62.1: **frio no início de cada braço**.

**5. O que a lista de pendências precisa, e não tinha.** Dois dos quatro itens
que sobram (avanço de prefixo, admissão da fila) dependem de **tráfego que não
existe localmente** — e a §62.15 descobriu que não há nem log de payload. A
correção que resolve isso não é otimização, é **observabilidade**: registrar
por request **só metadados de forma** (hash da mensagem, tamanho do histórico,
`n_hits`, chars da resposta, duração por fase) — sem payload, sem conteúdo de
saúde. Isso daria de uma vez a taxa de multi-turno, a de clientes simultâneos e
a de repetição de pergunta, que são os **multiplicadores** de todos os itens
que restam. Custo: ~20 linhas.

### 62.32 A janela 3072: **medida, byte-idêntica, e não adotada** — um pino que virou decisão de produto 🔴 (2026-10-18)

O pino que segurava a janela 4096 era a #15 gerar 7.060 tokens num laço
(§62.6). **Com o teto de 700 (§62.23) esse pino deixou de existir**, e o prêmio
era o maior da tabela: o A/B/A/B do §62.1 mediu janela 2048 em 8,10-8,54 s
contra 12,36-12,42 s na de 8192. Então a frente reabriu — por constraint
removida, não por especulação.

**A. Curva, com prompt de produção** (`exp_janela_producao.py`, contexto real
de 3.979 chars, threads 8, MTP on, braços 4096 · 3072 · 2048 · 4096,
regime powersave):

| janela | TTFT prompt típica | TTFT pergunta de 2.000 chars | texto byte-idêntico? |
|---|---|---|---|
| **4096** (produção) | 3,65 s | 3,96 s | referência |
| **3072** | **3,30 s (−0,35)** | 3,59 s (−0,37) | **SIM** (sha `c9daf994e370` / `86bef88b8074` nas duas) |
| 2048 | 2,98 s (−0,67) | 3,24 s (−0,72) | **NÃO** (o prompt longo mudou: `e2ad5a7138f9`) |

Repetições de cada braço concordam em ~0,1 s, então os deltas estão acima do
ruído. E o critério de texto elimina o 2048 sozinho.

**B. O orçamento, e onde a adopting bate.** O cliente tem
`LIMITE_PROMPT_TOKENS = JANELA_SERVIDOR_TOKENS − 1.024` — o cap é **derivado
da janela**, feito para que prompt + reserva nunca estoure. Com janela 3072 o
cap vira 2.048, e aí aparece o problema: o pior caso de **turno único** que o
serviço aceita (4.600 chars de contexto + 1.500 de instruções + pergunta de
2.000) estima **2.390 tokens** e **passa a ser recusado**. Foi um teste de
caracterização que pegou isso — `test_janela_fecha_pelo_historico`falhou:
`2390 <= 2048`, e ele existe exatamente para garantir que "sem histórico o
prompt cabe por construção".

Ou seja: 3072 não é uma otimização transparente, é uma **troca de produto** —
para ganhar 0,35 s de TTFT o serviço passaria a recusar perguntas longas (ou
exigiria cortar ~740 chars do orçamento de contexto+pergunta). Os 29 prompts do
holdout estimam 1.143-1.160 e não seriam afetados — a mudança só morde em
entrada extrema — mas entrada extrema é entrada aceita hoje.

**Veredito: revertido, registrado como candidato com preço.** Janela segue **4096**.
Se um dia a decisão de produto for "o orçamento de contexto+pergunta pode cair
~15%", o caminho está medido: janela 3072 + cap 2.048, −0,35 s de TTFT,
texto byte-idêntico, validado no caminho real. A variante 2048 está
**eliminada** por texto diferente, sem discussão.

Uma lição que fica: a janela parece uma constante de sistema, mas ela é
**derivada de um contrato** — o cap do prompt no cliente. Mexer nela move duas
coisas ao mesmo tempo, e a segunda (o que o serviço aceita) não é otimização.

### 62.31 Encerramento da frente de latência: o que foi adotado, o que morreu, o que reabre ✅ (2026-10-18)

Fechada por procedimento, não por cansaço: as três fases grandes estão em
medição, todo item de otimização tem número, e o que sobrou tem **gatilho** em
vez de promessa.

**1. Adotado (o estado de produção é esta lista):**

| decisão | número | seção |
|---|---|---|
| janela **4096** | −2,8 s em prompt longo | §62.10 |
| teto de geração **700** | 0 resposta legítima cortada (a maior tem 607 tok) | §62.23 |
| **MTP** ligado | 1,53× no decode | §62.20 |
| `cpu_thread_count` **8** | −0,30 s, byte-idêntico | §62.20 |
| `torch_threads` **4** | −32% no rerank, −0,24 s de TTFT; **confirmado em 2 regimes** | §62.24, §62.29 |
| **wrapper** sobre `litert_lm` | −0,49 s por request, 28/29 byte-idênticos, teto real | §62.17 |
| **warmup de boot** | **−18,5 s no primeiro request** | §62.28 |
| **admissão da fila** | recusa em 0,02 s vs +5,0 s de espera invisível | §62.27 |
| log de metadados (sem payload) | 0 ms — é instrumento, e já matou um item | §62.25 |

**2. Morto com número (nenhum destes volta sem nova evidência):**

| item | número | veredito |
|---|---|---|
| `NUM_PREFILL_TOKENS` | trunca o prompt (ganho era artefato de bench) | rejeitado |
| guard por delta | **8 ms** com o teto de 700 tok | rejeitado |
| batch > 8 no rerank | 1,4-2,3× **pior** (padding) | rejeitado |
| 8 threads no torch | +47% no rerank (usa E-cores) | rejeitado |
| rerank fora do caminho | impossível: é ele que escolhe os 5 chunks | rejeitado |
| v1 do avanço de prefixo | 117 ≠ 76 tokens — a "viabilidade" era coincidência | rejeitado |
| `top_k` 5→3 | recall@5 82,8% → 75,9% | fora (decisão de fidelidade) |
| quantização de pesos | muda o texto | fora (decisão de fidelidade) |

**3. Aberto, com gatilho (não com promessa):**

| item | gatilho de reabertura | preço quando abrir |
|---|---|---|
| avanço de prefixo fora do caminho | log mostrar **multi-turno ≥ 20%** das requests | taxa × 1,3-1,6 s/turno − handshake (~80 linhas) |
| cache de rerank | log mostrar **repetição de pergunta ≥ 10%** | taxa × 0,95 s |
| fixar a API nos P-cores (`taskset`) | **cauda de recuperação > 2× a mediana** numa semana de log | medir A/B no caminho real; ataca a cauda de 1,4 s |
| fator ms/par em performance | quando o regime voltar | informativo: re-medir §62.30 |

**4. O que reabre a frente inteira:** modelo novo (ou quantização disponível),
troca de corpus (o pool e a fidelidade mudam), multi-cliente real (a fila e o
piso por request mudam) ou hardware diferente. O "pico" medido é **deste
modelo, nesta CPU, neste pipeline** — e o regime importa nos absolutos
(§62.29: 9,5 s em performance mode, ~20 s em powersave), nunca nas decisões.

**5. O que fica sendo verdade depois de encerrar:** a latência é **prefill
41% + decode 39% + recuperação 15% + piso 5%**, e os três primeiros estão em
medição (§62.20-62.24). A margem que resta é de política — quantos clientes,
quanta conversa, quanta fidelidade — e essas são decisões do dono do deploy,
não otimizações.

### 62.30 A variância da recuperação: **explicada**, e não há otimização escondida 🔴→✅ (2026-10-18)

O último número inexplicado da latência: a recuperação mede **1,19 s** em
isolamento (§62.24) e **1,2-4,2 s** no caminho real (§62.25), mesmo regime,
mesmo código. Duas hipóteses, preços muito diferentes — pool (H1) ou
máquina/API (H2). O probe (`exp_recuperacao_variancia.py`, 15 perguntas do
holdout × 3 reps, **regime powersave**, governor lido antes e depois) separa
três fontes:

| fonte | medida |
|---|---|
| **pool** (23-32 pares, mediana 29) | recuperar **0,93-1,60 s**, razão 1,71× |
| **ms por par do rerank** | **36-56 ms, mediana 45** — a conta fecha: 45 × 29 ≈ 1,3 s |
| **ruído entre reps da MESMA pergunta** | mediana **123 ms**, máximo **1.411 ms** |
| **API menos in-process** | **+0,09 s a +0,80 s, mediana +0,25 s** |

**Veredito: o mistério era o pool, e o pool é fidelidade.** O tempo é
essencialmente **45 ms × número de pares** — 23 pares dão 0,93 s, 32 dão
1,50 s. A camada da API adiciona uma constante de ~0,25 s. O resto é ruído de
máquina (page cache e frequência depois de uma explosão de decode), com cauda de
1,4 s — que é exatamente o que produzia os picos de 4,2 s vistos no log logo
depois de boots e de bursts de decode, não um custo escondido.

**Consequência prática: não há otimização disponível aqui.** As duas únicas
alavancas sobre esses 1,3 s são (a) cortar o pool — o que §50.4 já mediu como
custo de fidelidade (recall@5 94,7 → 89,5) — e (b) escolher os pares certos,
que é o que o reranker já faz. E a segunda,e o **piso**: se o pool médio
caísse de 29 para 25, seriam ~0,2 s — menos que o ruído. Item encerrado por
entendimento, não por otimização.

O que fica registrado como candidato (não adotado, com preço): **fixar a API
em núcleos físicos** (`taskset` nos P-cores, deixando os E-cores para o decode do
LLM) atacaria a cauda de 1,4 s. É decisão de deployment, precisa de A/B no
caminho real e não foi medida — fica como item com gatilho, não como ganho.

Nota de regime: o probe rodou inteiro em **powersave** (governor `powersave`
antes e depois — a troca para performance do dono do deploy ainda não tinha
caído). As conclusões são estruturais e independem do regime (a conta é
45 ms × pool); o **fator** ms/par é do regime e pode ser re-medido em
performance quando a máquina estiver lá.

### 62.29 `torch_threads=4` revalidado em **powersave** — o adotado continua ✅ (2026-10-18)

O §62.28 item 3 deixou a pergunta: o `torch_threads=4` foi adotado (§62.24) em
performance mode, e numa CPU híbrida o ótimo de threads **pode** depender do
regime. Revalidado no regime atual com o mesmo desenho (A/B/A/B, 4 perguntas
por braço, aquecimento descartado por braço, sha256 da resposta):

| braço | TTFT mediana | por pergunta |
|---|---|---|
| threads=8 | 11,86 s | 11,52 · 14,89 · 10,99 · 12,19 |
| **threads=4** | **11,40 s** | 11,26 · 14,48 · 11,12 · 11,54 |

**−0,46 s de TTFT**, texto byte-idêntico, e a direção é a mesma de
performance mode. As duas repetições de cada braço concordam dentro de 0,2 s.
O adotado sobrevive à mudança de regime.

Uma nota de honestidade do próprio A/B: **um** request de aquecimento (o
descartado, o de 620 chars da pergunta de warmup) pagou **21,4 s de
recuperação** — o de um braço que ainda estava carregando modelo quando o
cliente conectou. É exatamente o que os requests de aquecimento descartados
existem para absorver (§62.24), e nenhuma mediana desta tabela inclui esse
valor. As 16 requisições medidas, todas, são pós-aquecimento.

E o que o powersave **muda** é a escala, não a ordem: o request quente que era
**9,5 s** em performance mode é **~20 s** aqui. Todo número absoluto medido a
partir daqui é de powersave; nenhum veredito muda (A/B compara braços dentro do
regime), mas nenhuma promessa de latência feita antes vale para este regime.

### 62.28 O primeiro request pagava a carga, e o guard era um item de 7 ms 🔴→✅ (2026-10-18)

Dois itens que eu propus na lista de "o que ainda não está no pico", ambos
medidos antes de mexer no código. Um entrou, o outro morreu no preço.

**1. O frio do primeiro request — ADOTADO.** O log de metadados (§62.25)
mostrou que o primeiro POST paga **23,2 s** de carga (embedding bekko +
cross-encoder pt-v2) em performance mode (linha de 18/10 14:01: o primeiro
request pagou 23,19 s de recuperação e 43,66 s no total; o segundo, quente,
pagou 4,23 s e 14,34 s). Em powersave o mesmo braço (§62.28) pagou 12,3 s
de carga e 40,1 s no total — a máquina lenta **corta o custo de carga**
(menos thermal pressure no cold path) e **infla o custo quente** (decode).
A conclusão do A/B (−18,5 s no 1º request) é dentro de powersave; a de
performance só pode ser extrapolada pelos 23,2 s de carga do log, e a
economia esperada é **maior**, não menor. `RagPipeline.warmup()` (chamado no lifespan) paga isso
uma vez, no boot. A/B/A/B reiniciando a API a cada braço
(`exp_warmup_boot.py`), o **primeiro request** decide e o segundo é controle:

| | sem warmup | com warmup | diferença |
|---|---|---|---|
| boot até `/health` | 4,1 s | **21,8 s** | o custo foi para cá |
| **1º request (total)** | **40,1 s** | **21,6 s** | **−18,5 s** |
| 1º request (TTFT) | 30,9 s | 12,5 s | −18,4 s |
| 2º request (controle) | 20,3 s | 19,8 s | não piora |
| chars da resposta | iguais | iguais | — |

Repetições concordam (41,4/38,8 contra 22,4/20,7): o efeito é maior que a
varintra-config. `EPIDEMAI_WARMUP=off` volta ao preguiçoso; ligado é o default
porque a alternativa (usuário esperando 30 s depois de cada restart) é pior que
CPU ociosa no boot.

Três propriedades do warmup, todas com teste: **idempotente** (não recarrega),
**nunca derruba o boot** (LLM fora do ar vira `llm_erro` no log — o wrapper pode
subir depois do serviço) e **não muda texto nenhum** (nada no caminho de
resposta muda, só QUANDO o peso é carregado).

**2. O guard por delta — REJEITADO por medição.** O `responder_stream` roda
`verificar_parcial` a cada delta, e eu propus verificá-lo a cada N. O custo é
**O(n²) no tamanho da resposta**, então um comprimento não decide — três
(`exp_guard_custo.py`, resposta real, contexto real do corpus):

| comprimento | deltas | guard como está | cadência 5 | economia |
|---|---|---|---|---|
| típica (800 chars) | 66 | 1 ms | 0,4 ms | 1 ms |
| **maior legítima (607 tok ≈ 2.156 chars)** | 180 | **8,3 ms** | 1,6 ms | **7 ms (0,07%)** |
| patológica PRÉ-TETO (13.325 chars) | 1.111 | 294 ms | 56 ms | 238 ms |

O teto de 700 tok (§62.23) **já matou o valor deste item**: a resposta não passa
de ~2.156 chars, e 8 ms de guard não pagam mexer no contrato do wire dos
`aviso_guard`. O conjunto de avisos provisórios é o mesmo nos três modos
(verificado), então a otimização seria segura — só não vale. **Não foi
implementada.**

**3. 🔴 O regime da máquina mudou: powersave.** O dono do deploy colocou a
máquina em powersave no meio desta sessão. Consequência registrada, não
ignorada: **todos os números absolutos daqui em diante são de powersave** e não
são comparáveis com os de performance mode (um request quente que era 9,5 s
passou a ser ~20 s aqui). Isso não muda nenhum veredito — os A/B comparam
braços **dentro** do regime — mas muda o que se pode afirmar sobre os absolutos.
E deixa uma pergunta que precisa de resposta medida: o `torch_threads=4`
(§62.24) foi adotado em performance mode; o ótimo de threads numa CPU híbrida
pode ser outro regime. Revalidado em A/B/A/B no regime atual (ver §62.29).

### 62.27 Admissão da fila: a espera invisível vira 503 em 0,02 s ✅ ADOTADO (2026-10-18)

O item era: "barata (~30 linhas) e **seguro**, não ganho". Medido, com os dois
regimes no mesmo motor e o mesmo prompt (`exp_admissao_fila.py`; cada braço é
um processo novo e cada um tem aquecimento descartado — a lição do §62.24):

| braço | política | resultado | wall | o último levou |
|---|---|---|---|---|
| A | 1 cliente | 200, 62 chars, 2,91 s | 2,91 s | 2,91 s |
| **B** | **sem admissão (máx 8)** | **3/3 atendidos, ninguém soube** | 7,90 s | **7,90 s (+5,0 s)** |
| **C** | **com admissão (máx 1)** | **2/2 atendidos + 1 recusada em 0,02 s** | 6,40 s | — |
| D | timeout de fila 3 s | 200 + `503 "timeout na fila: esperou 3,3s"` em 3,37 s | 3,37 s | — |
| E | **defaults de produção (máx 4)** | **3/3 atendidos, nenhum 503** | 9,85 s | 9,85 s |

Critério pré-registado, cumprido nos dois braços: **recusa visível e limitada**
(0,02 s no caso de fila cheia; 3,37 s no de timeout, com o limite pedido) e
**texto atendido byte-idêntico** (sha `eac374c1b6c0` igual ao da referência em
A, B, C, D e E — a política recusa, não altera).

**O número que importa não é o tempo: é que o tempo deixou de ser invisível.**
Em B o terceiro cliente esperou 5 s a mais e não teve como saber; em C o mesmo
excesso virou `503 {"error": "fila cheia: 1 aguardando (máx 1)"}` em 20 ms, e
quem foi recusado pode repetir em vez de ficar olhando.

**Uma correção de leitura minha, que a medição expôs:** eu esperava, com
`--fila-max 1`, "1 atendido + 2 recusadas" e obtive **2 atendidos + 1
recusada**. O limite conta quem está **aguardando**, não quem está rodando — por
construção, o item que entra quando a fila está vazia já vai para o motor e
não ocupa vaga. `fila-max 4` é "4 na fila + 1 rodando", e a conta de espera é
`espera_máxima ≈ fila_max × T`: com T de ~3 s medido aqui (o caso do holdout é
~10-18 s), o default segura 4 e o timeout de 120 s é a rede patológica, não o
limite que age primeiro. Por isso os dois são flags: tuning é por deployment.

**O que mudou no wrapper** (`src/epidemai/wrapper_litert.py`): `Fila` ganhou
`max_espera`, `timeout_s` e um veredito **síncrono** — `pedir()` levanta
`FilaRecusada` antes de qualquer byte de resposta, que é o que permite 503 de
verdade (recusar depois obrigaria a responder 200 e cortar o corpo, e o cliente
veria stream truncado). No `stream`, o handler agora consome o **primeiro**
item antes de mandar os headers: se o que chegar for erro, ainda nada foi
escrito e o 503/500 sai como status; depois do primeiro byte, erro continua
sendo stream truncado, como antes. O item expirado **não roda o motor**.

Efeito colateral aceito e registrado: erro do motor **antes do primeiro byte**
virou `500 {"error": "motor: ..."}` em vez de conexão cortada sem resposta —
strictamente melhor para o cliente, e no `llm_client` continua virando
`LlmIndisponivel` → 502 no `/perguntar` da API.

Com os defaults de produção em pé (fila 4, timeout 120 s), os 3 clientes do
braço E couberam todos — a política só aparece quando ela é necessária.

### 62.26 Avanço de prefixo: a **primeira** conclusão estava errada; a prova é em tokens 🔴→✅ (2026-10-18)

O spike tinha um critério binário: dá para pré-prefillar `H_{k+1}` fora do
caminho crítico e prefilar só o tail na chegada, **byte a byte** como a
conversa de produção? (§62.15 já tinha matado o reuso da sessão viva: o prompt
reescreve `c_k+q_k` para `q_k'` e não há rewind nem fork.)

**A v1 do spike (`exp_prefixo_avanco.py`) deu "mecanismo viável" e estava
errada**, por duas razões que registro porque são o tipo de erro que passa:

1. **Semântica do `render`.** `render_message_to_string(m)` **não** devolve o
   turno da mensagem — devolve o prompt **inteiro** da conversa mais `m`. As
   strings empilhadas da v1 tokenizavam em **117 tokens contra os 76** do
   prompt verdadeiro.
2. **Instrumento insensível.** O decode saiu byte-idêntico até para a
   composição **errada** (o modelo responde pelo contexto do último turno).
   Uma comparação de texto a 32 tokens não é instrumento para equivalência de
   token. Um holdout de 29 perguntas seria ainda mais grosso para isto.

**O diagnóstico (`exp_prefixo_diagnostico.py`) prova o mecanismo em tokens:**

| fato | medida |
|---|---|
| `tokenize(H) + tokenize(tail) == tokenize(P)` | **True** (48 + 28 = **76 tokens**) |
| `H` é `P` sem o `<|turn>model\n` final (o renderizado abre turno de modelo) | True |
| sessão `[H]` fora + `[tail]` na chegada → **igual à conversa de produção** | True |
| sessão `[P]` inteiro → igual à conversa (a sessão prefilla e decodifica como a conversa) | True |
| composição errada (v1) → **NÃO** é o prompt | 117 tokens contra 76 |
| composição errada (v1) → **mesmo texto** | o instrumento de texto é insensível: é por isso que a prova é a linha de tokens, não o decode |

Ou seja: `create_session(apply_prompt_template=False)` + `run_prefill` +
`run_decode` dá o **mesmo estado de KV e o mesmo decode** que
`create_conversation` + `send_message`, desde que a semeadura fora do caminho
seja exatamente o prefixo do prompt que vai chegar.

**Ainda não é para construir.** O que falta é **economia e integração**, não
viabilidade:

1. **O rewrite do §61.8.** `H_{k+1}` (histórico reescrito, contexto removido)
   não é o que a sessão viva tem — por isso o avanço semeia uma sessão NOVA.
   Mas o wrapper precisa saber o `H_{k+1}` que o pipeline vai montar no turno
   seguinte: `_sem_contexto_recuperado`, o corte `n_historico`, e o
   `_cortar_historico` por tokens. É replicar regra do pipeline no wrapper, ou
   um handshake novo. O **fallback é seguro** (só avançar se `P.startswith(H)`
   no caminho crítico), mas sem esse handshake o ganho é zero.
2. **O tamanho de H.** O §62.15 mediu LCP de 563 tokens no turno 3
   (≈1,3-1,6 s); a prova aqui usou H de 48 tokens — o mecanismo é o mesmo, a
   economia é proporcional a `|H|`.
3. **A taxa de multi-turno e a janela ociosa** — os dois multiplicadores que o
   **log de metadados (§62.25)** agora mede.

Veredito: **mecanismo viável, item não construído.** Registrado como pendência
com preço, não como ganho.

**Fechado sem sobra**: a v1 não deixa nada "passando". O script, se re-executado,
**prova a própria invalidação** e carimba o JSON que grava — na última rodada
ele mediu, no contexto dele, **438 tokens da composição contra 317 do prompt
verdadeiro** (o diagnóstico mede 117 contra 76 no contexto menor dele; os dois
pares dizem a mesma coisa, com prompts diferentes). E `prefixo_avanco.json` tem
`VEREDITO: INVALIDADO` na primeira chave, com ponteiro para a prova. As
medições originais da v1 foram mantidas como registro; o que mudou foi o
**veredito**, nunca os dados.

### 62.25 Log de metadados de forma: sem payload, com sal, e ele pode matar item 🔴→✅ (2026-10-18)

O item era o melhor da lista: não otimiza nada, **precifica** os itens que
dependem de tráfego que não existe localmente (o access log do uvicorn tem 10
linhas, todas de teste, sem corpo — §62.15).

O que existe agora (`src/epidemai/telemetria.py`, ~60 linhas + testes):

- **Uma linha JSONL por request**, arquivo por dia
  (`data/logs/trafego-AAAA-MM-DD.jsonl`): `msg` (hash salgado, 16 hex),
  `n_hist`, `hist_chars`, `n_hits`, `ctx_chars`, `recuperacao_s` (até o evento
  `inicio`), `primeiro_delta_s`, `chars` da resposta, `selo`, `guard_ok`,
  `total_s`, `concluiu` (False em erro ou desconexão), e o **tipo** do erro
  quando houver — nunca a mensagem, que pode ecoar payload.
- **Hash salgado, obrigatório.** Sal da env `EPIDEMAI_LOG_SAL` ou um `.sal`
  gerado ao lado do log, **modo 0600** (verificado). Hash de pergunta de saúde
  sem sal é reversível por dicionário; com sal é pseudônimo estável — conta
  repetição sem guardar a pergunta.
- **Nunca payload**, por construção e por teste: o campo `msg` é o único que
  toca texto e sai só hasheado; o teste passa a pergunta real e afirma que
  "óbito" e "vigilância" não estão no arquivo.
- **Falha de log não derruba resposta** — `registrar` engole tudo; a resposta
  é o produto, o log é acessório. A suíte desliga por `conftest` (`off`).
- No lado do **motor** (wrapper), o mesmo padrão em `llm/wrapper_meta.jsonl`:
  `espera_s` (tempo na fila), `motor_s`, `n_msgs`, `prompt_chars`, `chars`,
  `stream`, e `recusado` quando a admissão (§62.27) recusa.

Verificado no caminho real: dois requests (turno único e multi-turno com 2
mensagens de histórico) deixaram duas linhas com todas as fases; `grep SRAG`
no arquivo → **0 ocorrências**.

O que o log já mostrou na primeira hora: a recuperação no caminho real
**varia de 1,2 s (microbenchmark, `exp_recuperacao_fases.py`) a 4,2 s** em
request quente — variação que o bench não via porque mede em isolamento. É
exatamente para isso que o log existe: fase por fase, no tráfego.

Custo: ~60 linhas, um append por request, um `.sal`, decisão de retenção. Não
entra no caminho de resposta.

### 62.18 Estado

Adotado nesta sessão: `max_num_tokens` **8192 → 4096** (validação por emenda ao
pré-registro, §62.6), guard de prompt no cliente (§62.4, 10 testes), threads=4
confirmado. Texto **byte-idêntico** em 28/28 respostas legítimas; a única
diferença é a resposta degenerada da #15, que já era truncada no teto de 8192.
Ficou registrado: prefix caching é **medido, disponível e de valor limitado pelo
desenho do contexto** (§62.11), não "não disponível" como dizia o §59.6.

O mecanismo da janela **saiu de hipótese para medição** (§62.10): o prefill
custa por token (3,0 ms/tok a 4096, 4,04 a 8192) e a atenção sobre a janela
alocada é ~35-51% disso. Consequência prática: as duas alavancas — janela e
tokens reaproveitados — são **aditivas**, e nenhuma das duas toca o piso de
~0,9 s por request.

**O piso por request também saiu de mistério** (§62.13): 0,853 s no servidor
HTTP contra 0,366 s na biblioteca do mesmo runtime — **+0,49 s por chamada que é
do wrapper, não do motor**, e por request (reusar a conversa não muda nada). E o
§62.14 localiza: são **~0,40 s** reconstruindo, **a cada request**, o FST de
262k tokens e o filtro mel de áudio (nenhuma flag controla). O valor do wrapper
ficou com escopo fechado no §62.15: **0,49 s por request, sempre** (independe de
reuso), teto de geração real (o caso #15), e o avanço de prefixo fora do caminho
como único reuso byte-idêntico que sobreviveu à análise (~1,3-1,6 s por turno,
não construído).

**As duas medições que decidiam o escopo foram feitas** (§62.15-62.16): não
existe taxa de reuso de tráfego para medir (sem log de payload — o access log
tem 10 POSTs, todos de teste, sem corpo); a estrutura de produção **reescreve**
o turno anterior (§61.8) e derruba o reuso por sessão byte-idêntico a ~0; a
variante de histórico cru funciona mas estoura 4096 no turno 3 com respostas de
produção (e `InputOverflowStrategy` só existe para embeddings); e o prefill anda
em **passes de 128 tokens** (~0,30 s, subindo a ~0,35 s em sequências longas),
sem batching entre sessões na biblioteca.

**O wrapper foi feito e está adotado** (§62.17): 28/29 byte-idênticos, −0,31 a
−0,46 s por request, fidelidade do holdout intacta nas quatro métricas, e teto
de geração real — a #14 (laço degenerado) sai 4× mais curta. A emenda ao
pré-registrado está registrada como emenda, não como critério reinterpretado.

**O que ficou explicitamente de fora**, com o número que justifica: reuso de KV
entre turnos (o desenho reescreve o turno anterior — §62.15), sessões com
histórico cru (estoura a janela), e qualquer agrupamento de prompts (a
biblioteca não tem batching entre sessões — §62.16). O avanço de prefixo fora
do caminho continua **não construído**: vale ~H_k (563 tok ≈ 1,3-1,6 s por turno)
e paga o mesmo trabalho em CPU ociosa.

**A fila do wrapper também foi medida** (§62.17): serializa (53,73 s
concorrente contra 53,71 s sequencial), o `Engine` sobrevive e o texto é
byte-idêntico sob concorrência. O que ela expôs é que **não há controle de
admissão**: um request de 27 s de geração na frente faz o próximo cliente
esperar 27 s **inteiros no TTFT** — o que a admissão do §62.27 fechou em 503
em 0,02 s.

**O orçamento de latência está fechado e medido contra referência externa**
(§62.20-62.21): prefill 41%, decode 39%, recuperação 15%, piso 5%; e contra a
tabela publicada do Google para o mesmo modelo em CPU, estamos em **93% do
melhor prefill x86** e **acima de todos os decode**. O prefill **não tem knob
de software** que o reduza sem custo de fidelidade — o único que existia
(`NUM_PREFILL_TOKENS`) **trunca o prompt** e foi rejeitado com medição de texto.
E o decode está **no teto de banda** (0,79 GB de pesos por token contra 36,3
GB/s com 4 threads), o que explica o joelho das threads.

**Próximos passos com número, em ordem de razão valor/risco:**

1. ~~Log de metadados de forma~~ — **feito** (§62.25): uma linha JSONL por
   request sem payload (hash salgado, `n_hist`, `n_hits`, chars, fases), na API
   e no motor. Agora é só acumular tráfego para ele **preçar** o item 3.
2. ~~Admissão da fila~~ — **feito** (§62.27): `--fila-max` e `--fila-timeout`
   com recusa 503 antes do primeiro byte; medido, 0,02 s de recusa contra +5,0 s
   de espera invisível, texto atendido byte-idêntico.
3. ~~Teto de geração~~ — **feito** (§62.23): 900 → **700**, com a contagem
   exata que derrubou a proposta de 600 (a #20 tem 607 tokens).
4. ~~Rerank~~ — **resolvido por outro caminho** (§62.24): sair do caminho
   crítico é impossível (ele escolhe os 5 chunks), mas `torch_threads=4` corta
   32% do tempo dele com texto byte-idêntico.
5. **Avanço de prefixo fora do caminho** — mecanismo **provado em tokens**
   (§62.26), **não construído**. Antes de construir, três coisas, nesta ordem:
   (a) o **handshake** — o wrapper precisa saber o `H_{k+1}` que o pipeline vai
   montar (rewrite do §61.8 + cortes), senão o ganho é zero (há fallback
   seguro, mas ele desliga o ganho); (b) o **preço de RAM** de uma sessão viva
   por conversa; (c) o **multiplicador**: taxa de multi-turno × janela ociosa,
   que o log do item 1 passa a medir no tráfego real — 1,3-1,6 s por turno se
   tudo cooperating, 0 se o tráfego for tiro único.

Top_k 5→3 (−1,4 s de prefill) fica **fora**: recall@5 82,8% → 75,9% é um custo
de fidelidade que só se compra com decisão explícita do domínio.

---

## §64 — Revisão sistemática do código: refatoração assumida e a isenção local do guard REJEITADA por medição  ✅ MEDIDO (2026-10-20)

Revisão completa de `src/`, `Dockerfile`, `compose.yaml`, `Makefile` e `tests/`
(módulo por módulo), com fontes externas consultadas e checadas contra o
comportamento do stack instalado (FastAPI 0.143.2 — o keep-alive do
`EventSourceResponse` cobre gerador SYNC, verificado no source de
`fastapi/routing.py` via `iterate_in_threadpool`; docstring do `api.py` correta).

### 64.1 Adotados (todos com suíte de caracterização verde, 151 testes)

| mudança | por quê | prova |
|---|---|---|
| **Índice ATÔMICO no `indexar.py`** | o `unlink()` destruía o índice de produção ANTES de o `gate()` rodar; um abort no meio da reindexação (~1 h de docling em CPU) deixava o serviço sem índice, e o `rag-esperar` do SRAGBack não percebe (`llm_disponivel`, não `indice_carregado`) | build em `.tmp` → gate → `os.replace`; smoke: gate-a-reprovar preserva o vigente, zero `.tmp` remanescente |
| **Dedup de payload em `pipeline.py`** | `SEM_RESPOSTA` e `DOCUMENTAL` escritos à mão em 4 pontos — divergência ali é o que quebra o SRAGFront | `_payload_sem_resposta` / `_payload_documental` / `_fontes`; output byte-idêntico por construção; 28 testes do `/api` verdes |
| **Dedup de telemetria em `api.py`** | mesmo bloco `reg` copiado nos dois endpoints | `_reg_base()` |
| **Cancelamento por desconexão no wrapper** | cliente ia embora no meio do stream e o motor continuava gerando ATÉ O FIM (~49,6 s): tempo de CPU por zero retorno, request seguinte esperando atrás | ver 64.2 |
| **Validação de headings no `parse_markdown`** | `rastrear` conta `{1,6}` e o parse `{1,4}`: um `#####` desalinha `k` e desloca silenciosamente o capítulo de TODOS os chunks seguintes | corpus atual íntegro (304/304, 1186/1186, 1385/1385, 701/701); `#####` injetado no md → aborta alto com as duas contagens |
| `pyproject.toml` | extra `rerank` mencionava dep já obrigatória; comentário stale (80→151 testes) | nenhum `grep` ao extra |
| typografia no `guard.py` | "A resposta cites" → "cita"; regex UNIDADE com `internaç` duplicado | — |

### 64.2 Cancelamento de geração por desconexão (adotado, com o número)

O handler agora lança `Abandonado` DENTRO do gerador (`fluxo.throw`) na falha de
write (`BrokenPipeError`/`ConnectionResetError`/`OSError`); o trabalho então
chama `Motor.abandonar()` → `Conversation.cancel_process()` da lib e sai do
laço. Medido contra o wrapper de produção (mesmo prompt, resposta de ~2.751
chars):

| fase | motor_s | espera do request seguinte | meta |
|---|---|---|---|
| sem cancelar (1ª versão do fix) | **47,98 s** (≈ completo: 49,58) | 45,12 s | `abandonado: true`, chars=197 |
| **com `cancel_process()`** | **3,13 s** (**−94%**) | **0,21 s** | `abandonado: true`, chars=206 |

A lição técnica (digno de nota porque o óbvio estava errado): sair do laço
`for p in motor.stream(...)` por exceção fecha a conversa via
`conversation_delete`, e esse delete **bloqueia até o C++ terminar** — cancelar
o laço SEM `cancel_process()` não libera quase nada. É o `cancel_process()`
que injeta o erro `CANCELLED` que o laço da lib trata como fim normal
(`conversation.py` linha 429). Limitação consciente: `/v1/chat/completions`
NÃO-stream não tem writes antes do fim → desconexão indetectável lá, o motor
roda até o fim (decorado no `_gerar`). Testes de caracterização com `Motor`
falso determinístico (evento de bloqueio entre pedaços) cobrem o mecanismo sem
carregar o modelo.

### 64.3 Isenção LOCAL de 1-2 dígitos no guard — REJEITADA por medição

**Pré-registro** (critério escrito antes de rodar `exp_guard_local.py`): o
guard local (janela de 30 chars ao redor do número) entra em produção se, e
só se, nenhuma alucinação real deixasse de ser pega e os flips fossem
inspectáveis um a um. **Resultado nas 29 respostas do holdout** (contextos
reconstruídos da recuperação atual; ambos os guards vêem o MESMO triple):

- flips para PEGAR MAIS (local pega o que o global isentava): **0**
- flips para PEGAR MENOS (global pegava, o local isenta): **0**
- exercício do próprio caminho: as 29 respostas **APROVADAS**, **zero**
  números de 1-2 dígitos SEM lastro em qualquer veredito

O caminho de isenção jamais é exercido no tráfego observado: mudar o
mecanismo é custo de contrato com zero efeito medido — mesmo veredito
formato do M9 (§63.3): **não construir**. O achado fica registrado: se o
tráfego mudar (respostas mais longas, mais números curtos), RODAR
`exp_guard_local.py` de novo antes de tocar.

### 64.4 De fora desta revisão, com o preço declarado

- **Cliente async para o stream** (o request sync ocupa 1 thread do pool de
  40 do anyio durante TODA a geração): com `fila-max=4` o pior caso é 5-6 threads —
  inócuo HOJE. O dia em que conviém: `httpx.AsyncClient` + gerador async; o
  keep-alive nativo cobre (`_sse_producer_cm` cobre `iterate_in_threadpool`).
- **Docker**: cache-friendly build (`COPY pyproject.toml` antes de `src/`),
  container roda como root, cache HF montado RW — catalogados, não mudados:
  mexer em build pede rebuild de 2,69 GB e um revisit de rede/DNS.
- **FTS5** é legado morto em runtime; o header do `indexar.py` ainda o
  apresenta como mecanismo — mudança de docstring pede reindexação na mão? Não:
  é só comentário, mas não tocamos nesta revisão por parcimônia de diff.

---

## §65 — Quatro fontes externas sobre fusão híbrida, e o diagnóstico que decide NÃO construir  ✅ MEDIDO (2026-10-21)

Consulta fundamentada pedida na revisão: Turnbull, *RRF is Not Enough* (2024-11);
Turnbull, *Elasticsearch Hybrid Search Recipes — Benchmarked* (2025-03);
Dasein Labs, *Dynamic Hybrid: per-query α* (documento de fornecedor);
Akarsu et al., *From BM25 to Corrective RAG* (arXiv:2604.01733, T2-RAGBench,
23.088 queries / 7.318 documentos financeiros texto+tabela).

### 65.1 O achado estrutural: aqui a fusão é UNION-SET, não ranqueamento

Na arquitetura medida, a RRF só **elege o pool** (`top_k_pool=0`: união
inteira, sem corte) e o cross-encoder **reordena todo o pool**
(`rerank()` pontua o pool; `buscar()` devolve a ordem do CE). Consequência:
`rrf_k`, α, pesos e CC **não mudam a composição do pool** — mudam só a ordem
interna, que só afeta qual gêmeo o dedup mantém. Logo:

- Os debates de aritmética de fusão (RRF k=60 vs k=10 vs CC α=0,5; α por
  query) **não nos prendem** — eles são declarações sobre *pool membership*
  em sistemas onde a fusão decide a ordem final. Aqui ela não decide.
- O que nos prende é **composição/profundidade do pool** — e é exatamente o
  eixo da ablation de profundidade do rerank do arXiv:2604.01733 (20
  candidatos → R@5 0,458; 50 → 0,826; 100 → 0,888) e do nosso próprio
  `lexical.py` (BM25 @20 89,5% vs @50 100,0% na fronteira de 19, num índice
  de chunking diferente).

### 65.2 Diagnóstico da margem do pool (29 do holdout, produção)

`experiments/exp_margem_pool.py` → `data/sweep/margem_pool.json`. Mede, por
pergunta, o rank do ouro em cada perna **completa** (sem truncagem), o ranking
RRF do pool de produção e a presença de tabela no corpo indexado:

| métrica | valor |
|---|---|
| `k1_necessario` = min(rank BM25, rank denso) — máximo | **8** |
| p90 do `k1_necessario` | 1 |
| margem vs `k1=20` de produção | **12 candidatos** |
| pool de produção (pós-dedup/backmatter) | média 27,2 · máx 34 |
| CE estimado no pool médio (34,1 ms/par) | **928 ms** (medido: 952 ms) |
| posição do ouro na ordem RRF do pool | 28/29 em 1-2; #12 em 14 |
| ouro com tabela no corpo | 5/29 — **todos com resposta `igual`** |

O caso #12 é a prova viva de "as pernas erram diferente": BM25 rank **275**
(o vocabulário da pergunta não está no corpus), denso rank **8** — a união
salva. E o contrário dos dois textos de fusão: uma perna absurdamente ruim
não arrasta o resultado, porque ela não decide nada além de pool membership.

**Veredito: alargar as pernas (20 → 50) é recusado por medição.** Nenhum ouro
está além do rank 8 em nenhuma perna; adicionar 23 candidatos ao pool só
acrescenta ruído ao CE por ~+0,8 s/request. O "limiar 50" do paper é uma
afirmação sobre pools que **perdem** o ouro (lá, 71% das falhas têm o ouro
ausente do top-5 das duas pernas); aqui, 0/29 — a §58 já havia medido 29/29.
A nota de rodapé fica: `top_k_denso` trunca **as duas** pernas (nome enganoso);
separar `top_k_lexico` **só se** a margem um dia se esgotar (§65.4).

### 65.3 A hipótese "table structure mismatch" — sem lastro nas falhas atuais

O paper atribui 73% dos seus erros a estrutura de tabela: embedding de células
achatadas não casa "qual o valor de X em 2019". O nosso índice **também
achata**: `fatiar()` remove as quebras de linha (células viram fluxo
contínuo) e `limpar()` remove as linhas `|---|`. Medido: **273/2.192 chunks
(12,5%)** com células de tabela achatadas; **5/29 ouros têm tabela — e todos
acertaram** a resposta. A única falha de fidelidade do run registrado
(`holdout_wrapper.json`, 28/29; o §63 cita 27/29 num run posterior — são runs
diferentes) é a **#14**, cujo ouro **não tem tabela** e chega ao pool em
**posição 1** — a perda é a jusante da recuperação, como o §63 atribuiu
(empacotamento/geração). O paper corrobora: lá, oracle NM 0,350 vs melhor
recuperação 0,282 — 7 pp de teto que são do gerador, não do recuperador.

**Veredito: achatamento de tabela em "rótulo: valor" fica REGISTRADO como
candidata condicional, não construída.** Sem uma pergunta de tabela com
gabarito que falhe, o custo (reindex + holdout completo) não tem contrapartida
medida.

### 65.4 O que é recusado por medição ou por custo, e os gates pré-registrados

Recusados agora, com a razão: **alargar o pool** (65.2); **CC/α/pesos/k**
(65.1 — não mudam membership; a CC do paper ainda esconde a normalização de
escala que o próprio método exige); **HyDE, multi-query, CRAG** (o paper mede
ganho ≈ 0 e HyDE negativo em QA preciso; aqui custam +10-20 s de LLM por query
— o §63 já precificou); **remover o CE** (no paper, RRF nua tem mediana
**abaixo** do BM25 sozinho: 0,7663 vs 0,7799 — sem sentença a jusante a fusão
nua perde); **summary LLM por chunk (Contextual Retrieval "cheio")** — o
ganho do paper é +2,2 pp no híbrido, mas aqui o preço é reindexação + holdout
inteiro, e já temos contextualização estrutural (`guia > capítulo > seção`
prefixado no `texto` que embed e BM25 veem).

Gates escritos **antes** de qualquer próximo passo:

1. **Alargar pernas**: só se `exp_margem_pool.py` mostrar algum
   `k1_necessario > 20` num gabarito novo (margem esgotada). Antes disso,
   separar `top_k_lexico` de `top_k_denso`.
2. **Achatamento de tabela**: só se uma pergunta nova, com gabarito escrito
   antes, falhar com o valor presente num chunk de tabela (5/29 ouros têm
   tabela — a base existe para testar).
3. **Aritmética de fusão**: só se a recall de pool cair abaixo de n/n com
   gabarito novo; nesse caso, alargar pernas (custo ~0 em retrieval) vem
   **antes** de mexer no RRF.
4. **Remoção do CE**: proibida sem repetir a comparação de mediana do §65.4
   neste corpus (a lição do texto de 2025).

**Nota de fonte**: os números do Dasein são auto-reportados por fornecedor, e
a variante que entrega os ganhos de headline (R@1 +12/+18,8 pp) exige o
indexer proprietário; a variante "portátil" empata com o denso puro nos
corpora denso-dominantes — que é o nosso regime. O T2-RAGBench é financeiro,
documento inteiro (~920 tok, sem chunking) e reranker comercial: transfere-se
a **estrutura** (pool membership decide; rerank é o maior salto; tabela
achatada é risco), não os números.

## §66 — Chat em streaming: o "Parar" que não parava, e o preço real de habilitar mídia  ✅ MEDIDO (2026-10-21)

Fatia A do chat (SRAGFront + SRAGBack) antes da fatia multimodal: streaming
de verdade, markdown-leve sem dependência, botão de parar, textarea com
Shift+Enter, persistência da conversa, copiar/tentar de novo, fontes e faixa
de status. O caminho de texto do LLM não mudou.

### 66.1 O bug: desconectar o cliente não abandonava o motor

O teste fechou a conexão no 3º delta de uma resposta longa e leu o
`data/wrapper_meta.jsonl`. **Antes**: `motor_s 9,35–11,55 s`, `chars 1000`,
sem `abandonado` — o cliente já tinha ido embora e o motor terminava a
geração. Repetido direto no `/perguntar-stream`, sem SRAGBack: o mesmo
resultado, então não era o proxy.

Causa: o caminho nativo do FastAPI (`response_class=EventSourceResponse` +
endpoint com `yield`) roda o gerador numa task **desacoplada** da resposta
(`_sse_producer_cm`); no disconnect o Starlette cancela a resposta, não o
produtor. O `request.is_disconnected()` também não vê o evento — o
`listen_for_disconnect` da resposta consome o `http.disconnect` antes. Com
gerador síncrono é pior: o threadpool continua até o fim de qualquer jeito.

Correção: o `/perguntar-stream` devolve um `StreamingResponse` manual que
itera um gerador **async**; cada evento do pipeline é puxado com
`run_in_threadpool(next)` e o `finally` fecha o gerador do pipeline, que leva
`GeneratorExit` até o `httpx.stream` do `LlmClient` e fecha a conexão com o
wrapper. No SRAGBack, `/chat/stream` também é async (`httpx.AsyncClient` +
`aiter_raw`), para o disconnect do navegador fechar o upstream.

**Depois**, pelo caminho completo (navegador → SRAGBack → EpidemAI → wrapper):
`abandonado: true`, `motor_s 5,02 s`, `chars 86` — contra 9–11 s da geração
completa. O stream normal continua igual: `inicio` 1,97 s, 1º delta 5,10 s,
`fim` 6,29 s, 24 eventos.

Custo aceito: o `EventSourceResponse` nativo dava ping de 15 s; o manual não
dá. O maior silêncio real é o prefill (~2,7 s) e o nginx tem
`proxy_read_timeout 600s`. Se algum cliente for para rede com idle timeout
curto, o ping volta como task de keep-alive — não antes.

### 66.2 O preço de habilitar visão/áudio no `Engine` (A/B)

Pergunta: habilitar `vision_backend`/`audio_backend` encarece o **texto puro**
mesmo sem mídia? A/B no container real (CPU, 4 threads), mesmo prompt,
`temperature=0.1`, `max_output_tokens=96`, ordem alternada texto → multimodal
em duas rodadas:

| rodada | carga | TTFT | total | chars | chunks | RSS pico |
|---|---|---|---|---|---|---|
| texto-1 | 0,65 s | 0,88 s | 3,44 s | 155 | 29 | 1548 MB |
| multimodal-1 | 0,28 s | 0,95 s | 3,37 s | 155 | 29 | 1715 MB |
| texto-2 | 0,16 s | 0,67 s | 3,07 s | 155 | 29 | 1693 MB |
| multimodal-2 | 0,16 s | 0,73 s | 3,14 s | 155 | 29 | 1737 MB |

As quatro rodadas produziram o mesmo tamanho e a mesma segmentação (155
chars, 29 pedaços); o teste não comparou hash do texto, então isso é
evidência forte, não prova de byte-identidade. A diferença de TTFT
(+0,06–0,07 s) é menor que a variância entre as duas rodadas de texto
(0,21 s); o total fica dentro de ±0,07 s. O custo real é memória: ~150–200 MB
de pico a mais, compatível com os encoders de visão (208 MB) e áudio (88 MB)
— o pico de RSS é acumulado do processo, então o segundo par subestima.
Requisições **com** mídia pagam o seu próprio custo, medido antes: imagem
6,9 s total / 6,3 s TTFT; áudio 2,4 s.

**Veredito**: habilitar os backends não custa latência de texto de forma
mensurável; custa memória. Para a fatia B: flag `--midia` no wrapper (quem não
usa não carrega), gate de **texto byte-idêntico no holdout de 29** antes de
adotar (aqui foi 1 prompt, não o holdout) e teste de formato de áudio — o
navegador manda webm/opus; o teste de viabilidade usou WAV 16 kHz.

### 66.3 Estado e pendências de deploy

Arquivos: `src/pages/Chat.tsx`, `src/pages/chat/chatSse.ts`,
`src/pages/chat/chatMarkdown.tsx` e `nginx.conf` (SRAGFront);
`routers_chat.py` e `rag/service.py` (SRAGBack); `src/epidemai/api.py`
(EpidemAI). Testes: 151 EpidemAI; 2 de integração do `/chat/stream` no
SRAGBack; 26 unitários no front (7 do parser SSE); `npm run build` ok
(Chat 15,18 kB).

O container `epidemai-api` foi atualizado por `docker cp` + restart para a
validação; **deploy exige rebuild da imagem** (a camada do `pip install -e .`
é invalidada por mudança em `src/`). SRAGBack e SRAGFront também estão só no
fonte — as imagens Docker precisam de rebuild quando o deploy for pedido.

## §67 — Fatia B: imagem e áudio no chat, com o contrato epistêmico intacto  ✅ IMPLEMENTADO + MEDIDO (2026-10-21)

> **Revisão 2026-10-21 (§68): áudio removido; imagem virou o padrão.** Este
> §67 registra a implementação e as medições de quando o áudio ainda estava no
> escopo. O estado final do código é o §68.

### 67.1 O caminho implementado

**Wrapper (`wrapper_litert.py`).** A entrada continua OpenAI: a última
mensagem pode ser `content: [{"type":"text"...}, {"type":"image_url"...},
{"type":"input_audio"...}]`. O wrapper converte para o formato da lib
(`{"type":"image","blob":"<base64>"}` / `{"type":"audio",...}`), valida a
magic bytes/tamanho e enfileira. Texto puro continua voltando como **string**
para o mesmo `send_message_async` de antes — é o caminho que o holdout
protege. A flag `--midia` cria `vision_backend`/`audio_backend` e
`max_num_images=1`; sem ela, request com mídia recebe **400 antes do
primeiro byte** do stream.

Limites no wrapper: imagem PNG/JPEG/WebP até 6 MB; áudio WAV PCM 16 kHz mono
16-bit até 15 s / 2 MB. No áudio, o `media_type` do front é irrelevante — o
que vale é o RIFF/WAVE e o header `fmt`.

**API/SRAGBack.** `Requisicao`/`RequisicaoChat` ganharam `imagens` e `audios`
(no máximo **uma mídia por pergunta**, imagem **ou** áudio; o
`model_validator` recusa os dois juntos). O pipeline passa a mídia só na
mensagem nova: o histórico continua textual. O corpo do proxy não mudou no
caminho de texto puro (`_corpo` só adiciona as chaves quando há mídia).

**Prompt.** `llm_client.REGRA_MIDIA` é acrescentada ao system prompt **apenas
quando há mídia**: a regra antiga (“EXCLUSIVAMENTE no contexto”) fazia o
modelo responder “Não encontrou.” para uma imagem que ele mesmo lia no teste
direto. A regra nova permite usar a mídia, obriga a dizer que o dado veio
dela e proíbe citá-la como `[Fonte N]`. Sem mídia, o system prompt é
byte-idêntico ao anterior.

**Front (`Chat.tsx`, `chatMidia.ts`).** Botões “+ Imagem”/“+ Áudio”, preview e
remoção, um anexo por pergunta. A imagem é reduzida para no máximo 1280 px e
vira JPEG (fundo branco); o áudio é decodificado no navegador
(`AudioContext`), reamostrado para 16 kHz mono (`OfflineAudioContext`) e
codificado como WAV PCM 16-bit localmente — sem ffmpeg e sem dependência nova.
O base64 **não** vai para o `sessionStorage` (metadados apenas), e o retry
reenvia a mídia só enquanto ela ainda está na memória da sessão.

**Guard/selo.** O guard continua cobrindo o contexto documental. Números que
só existem na imagem (ex.: “42”, “2024”) são marcados como
`numeros_sem_lastro`, e o front, quando a resposta usou mídia, troca o aviso
genérico de “alucinação” por: “A pergunta tinha mídia anexada. Números que só
aparecem nela não contam como lastro documental dos guias; confira a fonte
original.” O selo segue a regra existente (`DOCUMENTAL` quando há fontes),
mesmo com guard reprovado; rever essa semântica é uma decisão de produto
separada.

### 67.2 Medições

**Gate de texto com `--midia` on/off.** Mesmo prompt, mesmo modelo,
`temperature=0.1`, wrapper reiniciado em cada modo:

| modo | chars | sha256 (16) | imagem |
|---|---|---|---|
| `--midia` off, run 1 | 119 | `74e60403010fe3e4` | HTTP 400 |
| `--midia` off, run 2 | 119 | `74e60403010fe3e4` | — |
| `--midia` on, run 1 | 119 | `74e60403010fe3e4` | 55 chars |
| `--midia` on, run 2 | 119 | `74e60403010fe3e4` | — |

**Holdout de 29 pelo caminho de produção** (`exp_holdout_wrapper.py`, com
`--midia` ligado, referência do §62): **28/29 byte-idênticos**; a única
diferença é a **#14**, o laço degenerado já conhecido e documentado no §62/§63.
Ou seja: habilitar mídia não introduziu nenhuma divergência nova no texto.

**Mídia real, ponta a ponta** (navegador → SRAGBack :8001 → EpidemAI :8002 →
wrapper :8081), imagem de teste com “SRAG 2024: 42 casos” e áudio de 2 s:

- wrapper direto, imagem: 6,55 s, 48 chars, “A imagem mostra o ano 2024 com
  42 casos de SRAG.”;
- wrapper direto, áudio: 1,59 s, 68 chars (descreveu o tom como música
  eletrônica — o modelo não tem como saber que é um tom sintético);
- `/api/chat/stream` (SRAGBack) com imagem: **19,89 s**, 130 eventos;
  `fim` com 1.573 chars, `[Fonte 1]`/`[Fonte 3]`, guard reprovado por `42` e
  `2024`;
- `/perguntar` (EpidemAI) com imagem: 22,54 s de motor, 1.580 chars; o custo
  é o tamanho da resposta, não o transporte (o teste direto com 64 tokens
  levou 6,55 s);
- `/perguntar-stream` com áudio: 21,92 s, 184 eventos, 2.337 chars.

**Testes.** EpidemAI **177**; SRAGBack chat **6** (proxy SSE, 503, mídia e
recusa de duas mídias); front **38** (12 novos de mídia + 7 do parser SSE);
`biome check`, `tsc --noEmit` e `npm run build` verdes (Chat 22,28 kB).

### 67.3 Limites, deploy e pendências

- **Uma mídia por pergunta, só na pergunta atual.** Imagem+áudio juntos
  estourariam o orçamento de 3.072 tokens de prompt (512 tokens por mídia na
  estimativa conservadora). Mídia de turnos antigos não é reenviada.
- **Áudio é upload, não gravação.** Hoje “+ Áudio” abre o seletor de arquivos
  do sistema (`<input type="file" accept="audio/*">`); não acessa o microfone.
  O arquivo é lido e convertido **localmente** para WAV 16 kHz mono e só sai
  do navegador no `POST` de `Enviar`. Isso serve para anexar uma gravação
  existente, mas é UX ruim para a pergunta falada espontânea: o usuário
  precisa ter um arquivo, o seletor é fricção (principalmente no celular) e
  um áudio de 3 min só descobre o limite de 15 s depois de escolhido.
  Gravar pelo microfone (`MediaRecorder` + o mesmo `prepararAudio`) é a UX
  correta e não muda o contrato do backend; o bloqueio é que `getUserMedia`
  exige **HTTPS ou localhost**. O `nginx.conf` deste repositório só escuta
  `:80`, então gravação em produção exige TLS na frente (ou um proxy HTTPS);
  sem isso, upload é o único caminho possível no navegador. Decisão pendente:
  gravar primeiro (com upload como fallback) ou, se o deploy continuar HTTP,
  pelo menos renomear o botão para “Anexar áudio” e deixar explícito que é
  arquivo, não microfone.
- **Custo de memória** de `--midia`: ~150–200 MB de pico a mais, já medido no
  §66.2; o texto não paga latência mensurável.
- **Deploy:** a imagem `epidemai-llm` foi rebuildada e o container está no ar
  com `--midia`; o `epidemai-api` foi atualizado por `docker cp` + restart
  (rebuild pendente); SRAGBack de teste foi reiniciado em :8001; SRAGFront só
  tem o fonte/build local. Rebuild das três imagens quando o deploy for pedido.
- **Pendências de produto:** (a) mostrar o anexo com thumbnail após o F5
  (hoje só o chip de metadados, porque o base64 é descartado); (b) gravar
  áudio no navegador; (c) decidir se mídia deve mudar o selo para
  `PARCIAL`/`PROVISÓRIO` em vez de manter `DOCUMENTAL`; (d) medir TTFT de
  mídia em separado do decode (hoje o total inclui respostas longas).

## §68 — Áudio fora do escopo: imagem fica e vira o padrão  ✅ DECISÃO + IMPLEMENTADO (2026-10-21)

### 68.1 A decisão

Áudio foi **retirado de ponta a ponta** e a imagem passou a ser o **default**
do wrapper. O motivo é custo/benefício: áudio exigia microfone e HTTPS
(`getUserMedia` não funciona em `http://` fora de localhost), formatos
diferentes por navegador (webm/opus, mp4/aac…), conversão para WAV no cliente,
mais um caminho de validação no wrapper e mais testes — para um ganho menor
que o da imagem. O `nginx.conf` do front só escuta `:80`; gravação em produção
exigiria TLS antes mesmo de começar.

A imagem não tem esse bloqueio: é upload de arquivo, funciona em HTTP, já
estava validada e cobre o caso de uso forte (gráfico/tabela/print de boletim).
O custo é ~150 MB de RSS do encoder de visão, sem latência mensurável no texto.

### 68.2 O que mudou

- **Front (`chatMidia.ts`, `Chat.tsx`).** Só existe “+ Imagem”. Saíram o
  `prepararAudio`, o encoder WAV, `OfflineAudioContext`, preview/player de
  áudio e os campos `duracao`/`tipo`. O anexo virou `AnexoImagem`; o corpo do
  POST só tem `imagens`. O aviso do guard agora diz “A pergunta tinha uma
  imagem anexada…”.
- **API/SRAGBack.** `Audio` e o campo `audios` saíram dos schemas. Request
  antigo com `audios` é **422 explícito** (`áudio não é suportado; anexe uma
  imagem`) em vez de virar texto em silêncio. A telemetria perdeu
  `n_audios`.
- **Wrapper.** `--midia` deixou de ser opt-in: o default monta
  `vision_backend` + `max_num_images=1`. `--sem-midia` desliga (Engine
  exatamente como antes) para A/B ou deployment com pouca memória; `--midia`
  continua aceito como alias antigo, sem efeito. `input_audio` agora recebe
  **400** (`áudio não é suportado; use uma imagem`).
- **Dockerfile.** O `CMD` não passa mais `--midia`; o boot log registra
  `imagem True`.

### 68.3 Provas

- **Texto puro com imagem ligada (default)**: 119 chars, sha256
  `74e60403010fe3e4`, determinístico em duas execuções.
- **Texto puro com `--sem-midia`**: mesmo hash `74e60403010fe3e4`; imagem
  recebe 400 (`imagem desabilitada; remova --sem-midia do wrapper`).
- **Holdout de 29 pelo caminho de produção**: **28/29 byte-idênticos**; a
  única diferença continua sendo a #14, o laço degenerado já conhecido do
  §62/§63. Nenhuma divergência nova.
- **Imagem ponta a ponta** com default ligado:
  - `/perguntar` (EpidemAI): 27,36 s, 1.179 chars; leu “42 casos de SRAG em
    2024, localizados em Mossoró/RN”; guard marcou `42`/`2024` como
    `numeros_sem_lastro`;
  - `/api/chat/stream` (SRAGBack): 22,58 s, 94 eventos, mesma leitura;
  - wrapper direto: 7,58 s, 55 chars, leu “SRAG 2024 com 42 casos em
    Mossoró/RN”.
- **Áudio rejeitado**: API/SRAGBack **422**; wrapper direto **400**.
- **Testes**: EpidemAI **173**; SRAGBack **358**; front **32** (eram 38 com
  áudio); `biome check`, `tsc --noEmit` e `npm run build` verdes.

### 68.4 Estado e pendências

- A imagem segue com o mesmo contrato epistêmico do §67: `[Fonte N]` só do
  contexto, números da imagem no guard, aviso específico no front e selo
  `DOCUMENTAL` quando há fontes (semântica de selo ainda em aberto).
- **Deploy:** `epidemai-llm` rebuildado e no ar com imagem default; o
  `epidemai-api` foi atualizado por `docker cp` + restart (o rebuild da imagem
  foi feito depois, no §69.4); SRAGBack de teste em `:8001` e Vite em `:5174`
  para validação. Nada commitado.
- **Pendência de produto:** thumbnail do anexo após o F5 (hoje só chip de
  metadados, porque o base64 é descartado); decidir se imagem deve mudar o
  selo para `PARCIAL`/`PROVISÓRIO`; medir TTFT de imagem separado do decode.
- **Não fazer:** reintroduzir áudio sem resolver antes HTTPS/microfone e sem
  um caso de uso que pague a complexidade.

## §69 — Recusa com selo correto e âncora para o vocabulário do corpus  ✅ IMPLEMENTADO (2026-10-22)

### 69.1 O problema medido

A avaliação das quatro perguntas de fisiopatologia mostrou dois defeitos
distintos:

| pergunta | o que acontecia | diagnóstico |
|---|---|---|
| Q1 (diabetes/tempestade de citocinas) | resposta dizia “não encontrei”, mas saía `DOCUMENTAL` com fontes | selo errado: `_payload_documental` era o default sempre que havia blocos |
| Q3 (SDRA/barreira alveolocapilar) | idem | idem |
| Q4 (shift/RT-qPCR) | idem | idem |
| Q2 (oseltamivir/janela) | resposta citava “janela de oportunidade” e “interromper a replicação viral”, que não estavam no contexto | alucinação qualitativa: o guard só olha números |

O corpus não tem fisiopatologia (varredura de 2.192 chunks: `tempestade`=0,
`SDRA`=0, `barreira alveolocapilar`=0, `membrana hialina`=0). A recusa é
correta; o que estava errado era o contrato da resposta. Na Q2, o chunk 462/131
(“benefício da terapêutica precoce… mesmo se iniciado até cinco dias”) existia,
mas o reranker não o trazia ao top 5.

### 69.2 O que mudou

- **Detector de recusa** (`src/epidemai/recusa.py`). Reconhece padrões de
  recusa **no início** da resposta (“Não encontrou.”, “O contexto fornecido não
  detalha…”, “Não há informações…”). É pós-hoc: não muda um token gerado e não
  depende de sentinela no prompt. Resposta que começa com conteúdo e menciona
  “não” no meio continua `DOCUMENTAL`.
- **Selo e fontes** (`pipeline.py`). Recusa vira `SEM_RESPOSTA` com
  `fontes: []` e a mensagem canônica de escopo. Vale para `/perguntar` e para
  `/perguntar-stream` (no evento `fim`, que substitui o texto acumulado no
  front).
- **Mensagem canônica** (`context.py`). Agora diz que o detalhamento não está
  no corpus e que os guias cobrem definição de caso, notificação e manejo —
  em vez de só apontar o dashboard.
- **Âncora de vocabulário** (`retrieval.consulta_ancora`). Duas _queries_
  lexicais separadas, disparadas por gatilho estreito:
  - “janela de oportunidade” → “benefício terapêutica precoce oseltamivir até
    cinco dias”;
  - “shift” / “rearranjo genômico” → “variações antigênicas influenza
    pandemia”.

  A consulta principal **não** é alterada. Se o BM25 da âncora coloca um
  chunk no top 3 e o reranker o descartou, ele entra como última vaga. Para a
  Q2, o chunk 462 (equivalente ao 131) entra; para a Q4, o 116 entra.
- **Empacotamento por custo só com âncora** (`pipeline._empacotar`). A âncora
  é pequena, mas o `ordem="score"` a colocava no fim e o `pula` a descartava
  por orçamento. Com âncora, o contexto usa `ordem="custo"` (§63.2), que
  mantém o trecho exato e descarta o chunk grande irrelevante.
- **Restrição anti-extrapolação só com âncora** (`INSTRUCOES_ANCORA`). Exige
  usar apenas o contexto, não completar justificativa com conhecimento externo
  e incluir prazos/janelas que estejam nele. O prompt global **não** mudou.
- **Config** (`EPIDEMAI_EXPANSAO`, default `1`). Desliga a âncora e o
  empacotamento por custo sem tocar no resto.

### 69.3 Provas

**Prompt global: rejeitado por medição.** A primeira tentativa colocou as
regras anti-extrapolação em `INSTRUCOES`, para todas as perguntas. O holdout
caiu para **3/29 byte-idênticos** (26 respostas mudaram). A regra foi revertida;
o código final mantém `INSTRUCOES` original e aplica a restrição apenas quando
há âncora.

**Holdout de 29 pelo caminho de produção** (`exp_holdout_wrapper.py`, API
local no código novo, referência do §62): **28/29 byte-idênticos**. A única
diferença é a **#14**, o laço degenerado já conhecido do §62/§63. Mesmo
resultado do §67/§68; nenhuma divergência nova.

**As quatro perguntas, pelo SRAGBack (`:8001` → EpidemAI `:8002`):**

| pergunta | selo | fontes | chars | tempo | resposta |
|---|---|---|---|---|---|
| Q1 | `SEM_RESPOSTA` | 0 | 237 | 7,0 s | mensagem canônica de escopo |
| Q2 | `DOCUMENTAL` | 3 | 394 | 10,0 s | inicia oseltamivir; “benefícios… até cinco dias” [Fonte 1] |
| Q3 | `SEM_RESPOSTA` | 0 | 237 | 6,4 s | mensagem canônica |
| Q4 | `SEM_RESPOSTA` | 0 | 237 | 6,1 s | mensagem canônica |

- **Q2, contexto recuperado:** chunks `59, 134, 465, 635, 462`; com
  `ordem="custo"`, o contexto de 3.618 chars contém “benefício” e “cinco
  dias”. A resposta não cita mais “janela de oportunidade” nem “replicação
  viral” como se viessem do guia.
- **Q4:** o chunk 116 (“variações antigênicas”, “pandemia”) entra no contexto
  (chunks `185, 484, 342, 456, 116`, 3.498 chars), mas o guia não fecha a
  correlação com o aumento de notificações nem os critérios de diferenciação
  sazonal/pandêmica. A recusa é honesta; é lacuna de corpus, não do detector.
- **Stream:** Q1 gerou 5 eventos, `fim` com `SEM_RESPOSTA`/0 fontes; Q2 gerou
  35 eventos, `fim` com `DOCUMENTAL`/3 fontes. O `fim` substitui o texto
  parcial no front, então a recusa não fica “pela metade”.
- **Imagem (regressão):** `/api/chat` com imagem “SRAG 2024 / 42 casos /
  Mossoró/RN”: 11,6 s, 298 chars, leu os três dados; guard marcou `42` e
  `2024` como `numeros_sem_lastro` (aviso específico de imagem no front).
- **Áudio:** request antigo com `audios` continua **422** (“áudio não é
  suportado; anexe uma imagem”).
- **Testes:** EpidemAI **191** (eram 173; +18 de recusa, pipeline e âncora).
  SRAGBack/front não foram alterados nesta fatia.

### 69.4 Deploy e limites

- **Deploy:** `epidemai-api:0.2.0` foi rebuildado do fonte e recriado; está
  healthy em `:8002`. O `epidemai-llm` não mudou. O recreate desconecta a API
  da rede do SRAGBack; é preciso repetir
  `docker network connect sragback_srag_network epidemai-api` (o DNS
  `epidemai-api` volta a resolver). SRAGBack em `:8001` e Vite em `:5174`.
- **Limite da Q2:** a resposta cita “até cinco dias”, mas ainda lista as
  fontes também no fim, além das citações inline. É estilo, não contrato; a
  frase que importa está lastreada no chunk 462/131.
- **Limite da Q4:** não foi transformada em resposta parcial porque o corpus
  só tem o conceito adjacente (variações antigênicas), não a correlação
  pedida. Forçar uma resposta parcial exigiria prompt específico ou ampliar o
  corpus; a recusa é preferível a inventar.
- **Não fazer:** voltar a mexer no `INSTRUCOES` global sem rodar o holdout
  completo. A regra anti-extrapolação é localizada de propósito.
- **Pendência:** decidir se a lista final de fontes da Q2 deve ser suprimida
  quando já há citações inline; não vale mexer no prompt global por isso.

## §70 — Fonte clicável com trecho e página no chat  ✅ IMPLEMENTADO (2026-10-22)

### 70.1 O escopo escolhido

O print de referência mostra um chat com citação numerada e o PDF ao lado.
Foram separadas três capacidades:

| capacidade | decisão |
|---|---|
| resposta com citações `[Fonte N]` | já existia |
| clicar na fonte e ver **trecho + página** | **implementado nesta fatia** |
| renderizar o PDF na página / destacar o trecho | não nesta fatia |
| anexar um PDF arbitrário e conversar com ele | não nesta fatia |

A escolha foi “trecho + página” porque usa a coluna `pagina` que o índice já
tem (1.833 dos 2.192 chunks; 83,6%), não exige reindexação, não adiciona
PDF.js nem muda o caminho textual do LLM. PDF na tela e upload de PDF ficam
para fatias separadas.

### 70.2 O que mudou

- **`SearchHit.pagina`** (`retrieval.py`). O `SELECT` final lê a coluna
  `pagina`; `como_dict()` também a expõe em `recuperacao.chunks`.
- **`ContextBlock.pagina`/`trecho`** (`context.py`). O empacotamento guarda a
  página e os primeiros 400 chars do corpo recuperado. O `trecho` é só
  proveniência para a UI: o prompt continua usando `texto`, com citação e
  corpo completos.
- **Contrato aditivo de `fontes`** (`pipeline._fontes`). Cada item passa de
  `{n, citacao}` para `{n, citacao, pagina, trecho}`. `pagina` é `null`
  quando o chunk não tem página; `trecho` é string vazia se o corpo for vazio.
  Quem só conhece `n`/`citacao` continua funcionando.
- **Front (`Chat.tsx`)**. A lista “N fonte(s)” virou uma lista de fontes
  expansíveis: cada item mostra `[n] citação` e um selo `p. N` quando a
  página existe; ao abrir, mostra o trecho recuperado. Sem dependência nova,
  sem PDF viewer e sem mudança no SSE.
- **SRAGBack não mudou.** Ele repassa o SSE/payload do EpidemAI; os campos
  novos atravessam sem contrato próprio.

### 70.3 Provas

**Payload real** (`POST /perguntar`, Q2 do §69):

| fonte | página | trecho |
|---|---:|---|
| 1 | 170 | “Além dos medicamentos sintomáticos e da hidratação…” |
| 2 | 171 | “Para os pacientes com quadro de Srag, recomenda-se…” |
| 3 | `null` | “Para os pacientes com quadro de Srag, recomenda-se…” |

O chunk 3 é da “Guia - Vigilância integrada da Covid-19”; o paginador não
alinhou a página, então o front não mostra `p. N` e mantém o trecho — o
fallback é explícito, não um número inventado.

**SSE pelo SRAGBack**: o evento `inicio` de “Quando iniciar o tratamento
antiviral na influenza?” veio com 2 fontes; a segunda trouxe `pagina=170` e
trecho, provando que o campo chega antes do primeiro token (a UI pode exibir
as fontes enquanto o modelo escreve).

**Testes.** EpidemAI **193** (+2 de proveniência); front **32**;
`npm run check`, `npm run build` verdes (Chat 20,35 kB). SRAGBack **358**,
sem alteração nesta fatia.

### 70.4 Limites e próximos passos

- **Não é o PDF ao lado**: a UI mostra trecho e página, não a página
  renderizada. Para o print completo, o próximo passo é servir os PDFs e
  abrir um painel com `<iframe src="...pdf#page=N">` — sem PDF.js para a
  versão página, mas com PDF.js/bbox se quiser destacar o trecho exato.
- **Não é upload**: o corpus continua fixo. “Conversar com um PDF que o
  usuário anexa” exige ingestão por sessão, storage temporário e limpeza;
  é outra fatia, com outro risco.
- **Página ausente**: 359/2.192 chunks não têm página. A UI esconde o selo
  `p. N` e mostra o trecho; não tenta inferir página por proximidade.
- **Dependência de índice**: a página é a do PDF usada na indexação. Se o
  PDF for trocado sem reindexar, o número pode não corresponder ao arquivo
  novo; a reindexação é o que mantém a promessa de auditoria.

## §71 — Citação inline clicável no estilo NotebookLM  ✅ IMPLEMENTADO (2026-10-22)

### 71.1 O problema de usabilidade

O backend já devolvia `[Fonte N]` e a lista de fontes, mas o front mostrava
`[Fonte N]` como texto puro. No print de referência do NotebookLM as citações
são **números sobrescritos clicáveis** no meio da frase, e o clique leva à
fonte. A diferença não era de conteúdo, era de leitura: em uma resposta com
quatro fontes, o usuário tinha que procurar `[Fonte 1]`, `[Fonte 2]`… no texto
e depois abrir uma lista separada.

### 71.2 O que mudou

- **Parser de citação** (`chatMarkdown.tsx`). `[Fonte 1]`, `[Fonte 1, Fonte 2]`,
  `[Fonte 1, 4]` e a forma minúscula são reconhecidos; os números são
  deduplicados e viram botões. A citação dentro de negrito também é
  processada, porque o `comInline` é recursivo.
- **Chip sobrescrito** (`CitacaoFonte`). Cada número é um `<button>` pequeno,
  com `aria-label="Abrir fonte N"` e `title`; sem handler, o componente
  mantém o texto literal (fallback seguro para outros usos do renderizador).
- **Clique abre a fonte certa** (`Chat.tsx`). O citation chip abre o
  `<details>` externo, abre o `<details>` da fonte correspondente e faz
  `scrollIntoView` — sem estado global, sem router e sem PDF viewer. O id é
  `fonte-<msg>-<n>`, então duas respostas na mesma sessão não colidem.
- **Linha final de fontes.** Se o modelo repete no fim um parágrafo contendo
  só citações (`[Fonte 1, Fonte 2, …]`), o renderizador o remove quando há
  conteúdo; a lista de fontes abaixo já cumpre o papel. Uma resposta que só
  tenha citações é preservada, para não sumir.
- **Backend não mudou.** O parser consome o mesmo `[Fonte N]` que o modelo já
  escrevia; a lista `fontes` continua com `pagina`/`trecho` do §70.

### 71.3 Provas

- `numerosDaCitacao("[Fonte 1, Fonte 2, Fonte 3]")` → `[1, 2, 3]`;
  `[Fonte 1, 4]` → `[1, 4]`; `[fonte 2]` → `[2]`; texto comum → `null`.
- Renderização SSR: `[Fonte 1, Fonte 2]` produz dois botões com
  `aria-label="Abrir fonte 1"` e `"Abrir fonte 2"`; sem handler, o literal é
  preservado.
- Front **41 testes** (eram 32; +9 do parser/render e do filtro de linha
  final), `npm run check` e `npm run build` verdes; `Chat` 21,72 kB.
- O caminho de backend continua **193 testes**, sem alteração nesta fatia.

### 71.4 Limites

- O clique só funciona quando a fonte existe na lista daquela resposta. Se o
  modelo citar `[Fonte 9]` sem a fonte 9, o botão é renderizado mas não abre
  nada — falha de geração, não de UI; o número continua visível para auditoria.
- A citação não é um link para o PDF; ela abre o trecho/página do §70. O
  painel do PDF e o destaque exato continuam fora desta fatia.
- O visual ainda é uma bolha de chat, não o painel documento do NotebookLM.
  A paridade funcional das citações foi feita; a paridade de layout é uma
  decisão de produto separada.

## §72 — Prévia da fonte no hover, sem sair da resposta  ✅ IMPLEMENTADO (2026-10-22)

### 72.1 O problema

O §71 levava ao `<details>` da fonte com `scrollIntoView`. Funcionava, mas
tirava o leitor do ponto da frase e, em resposta longa, fazia a tela pular.
O gesto natural é passar o mouse no número e ver a caixa ali mesmo; no toque,
um clique deve fixar a mesma caixa.

### 72.2 O que mudou

- **`chatFonte.tsx`** isola o chip e a caixa. `hover`/`focus` abrem; clique
  fixa; segundo clique, `Esc`, clique fora, rolagem ou `resize` fecham. O
  `onMouseLeave` tem uma folga de 140 ms para o mouse atravessar o vão entre o
  número e o texto sem a caixa sumir.
- **Caixa posicionada em `fixed`**, com `z-index` acima do header/sidebar. O
  topo é calculado a partir do chip; se não couber abaixo, abre acima; a
  largura e a posição horizontal são limitadas à viewport.
- **Conteúdo:** `Fonte N · p. N` (página omitida quando `null`), citação e
  trecho recuperado em área rolável. Sem trecho, mostra um fallback explícito.
- **Uma prévia por vez:** um evento interno fecha a anterior quando outro chip
  abre, para não deixar cards fixados empilhados.
- **`MarkdownLeve` recebe `fontes`** e passa ao chip; sem `fontes`, mantém
  `[Fonte N]` literal. `Chat.tsx` passa `msg.fontes` e não tem mais
  `abrirFonte`, `fontesRef`, ids por fonte nem `scrollIntoView`. A lista
  “N fonte(s)” continua no rodapé, mas não é mais acionada pela citação.
- **Backend não mudou.** O contrato `fontes` do §70 já bastava.

### 72.3 Provas

- Novo teste em `jsdom` dispara `mouseover` no chip e verifica que o diálogo
  contém `Fonte 1 · p. 42`, a citação e o trecho.
- Testes SSR adaptados: com `fontes`, `[Fonte 1, Fonte 2]` vira dois botões;
  sem `fontes`, o literal é preservado; a linha final só de citações continua
  filtrada.
- Front **42 testes** (eram 41), `npm run check` e `npm run build` verdes;
  `Chat` 24,44 kB (era 21,72 kB).
- EpidemAI **193** e SRAGBack **358** sem alteração nesta fatia.

### 72.4 Limites

- Hover não existe no toque; lá o clique fixa a caixa. Teclado usa `focus` e
  `Esc`.
- A caixa mostra o trecho recuperado, não a página do PDF nem destaque exato.
- Se o modelo citar `[Fonte 9]` e a resposta não tiver a fonte 9, o número
  aparece, mas não há caixa para abrir — falha de geração, não de UI.
- A posição é calculada na abertura; rolar ou redimensionar fecha em vez de
  reposicionar. É intencional para manter o código pequeno.

## §73 — Painel de fonte maior, no estilo do exemplo  ✅ IMPLEMENTADO (2026-10-22)

### 73.1 O ajuste

O §72 abria uma caixa de 360 px, pensada para não cobrir a resposta. O
exemplo de referência (NotebookLM) mostra o contrário: um painel maior, que
**pode cobrir o texto**, com o documento legível ao lado da citação. O
usuário confirmou que o overlap não é problema.

### 73.2 O que mudou

- **Painel de 480 px** (`chatFonte.tsx`), com altura máxima de 460 px ou o
  que couber na viewport. O topo é escolhido abaixo ou acima do chip; quando
  não cabe em nenhum dos lados, ele é preso à viewport e pode cobrir a
  resposta — comportamento intencional.
- **Cabeçalho fixo e corpo rolável.** `Fonte N · p. N`, citação e trecho
  ficam em um `flex` vertical com `maxHeight`; só o trecho rola, com
  `overscroll-contain`. A sombra e o `z-index` continuam acima do
  header/sidebar.
- **Trecho maior:** `TRECHO_UI = 1200` em `retrieval.py`, usado por
  `SearchHit.como_dict` e por `ContextBlock.trecho`. O `trecho` continua
  fora do prompt (o prompt usa `texto` completo); a mudança é só de payload
  e UI. 400 chars não enchiam o painel; 1.200 mostram o parágrafo de forma
  útil sem mandar o chunk inteiro no SSE.
- **Contrato inalterado:** `fontes` continua `{n, citacao, pagina, trecho}`;
  só o tamanho de `trecho` mudou. SRAGBack e SRAGFront não precisaram de
  campo novo.

### 73.3 Provas

- `/perguntar` e o evento `inicio` do SSE devolveram trechos de **1.200** e
  **902** chars para a Q2; a fonte sem página continua com `pagina: null`.
- Front **42 testes**, `npm run check` e `npm run build` verdes; `Chat`
  24,63 kB (era 24,44 kB).
- EpidemAI **194 testes**; `ruff check` limpo em `context.py` e
  `test_context.py` (`retrieval.py` mantém avisos antigos fora desta
  mudança); API reconstruída e `healthy`; rede `sragback_srag_network`
  reconectada.
- O holdout não foi rerodado: `trecho` é pós-empacotamento e não entra no
  prompt. O caminho textual (`texto`, `INSTRUCOES`, guard) ficou intacto.

### 73.4 Limites

- Continua sendo um **trecho**, não o PDF nem o chunk inteiro. Para o
  documento completo, a próxima fatia é servir o PDF e abrir na página.
- Não há destaque exato do trecho no PDF; a caixa é textual.
- Em viewport muito baixa, o painel ocupa quase toda a altura e cobre a
  citação; nesse caso, fechar (`Esc`/clique fora) é o caminho.

## §74 — Painel invisível (bug de containing block) e remodelagem do chat  ✅ IMPLEMENTADO (2026-10-22)

### 74.1 O bug

A caixa com o trecho **não aparecia** e a conversa ganhava uma barra de
rolagem horizontal. A causa não era o tamanho nem o `z-index`: era o
`transform` da citação.

`translate-y-[-0.28em]` na linha das citações (`chatMarkdown.tsx`) cria um
**containing block** para os descendentes `position: fixed`. O painel da
fonte, que é `fixed` e posicionado em coordenadas de viewport, passava a ser
interpretado a partir do chip: nascia ~700 px à direita, fora da tela, e
ainda alargava o documento, criando o scroll horizontal da página.

Ou seja: o painel estava no DOM, clicável, e mesmo assim invisível.

### 74.2 O que mudou

- **Portal no `body`** (`chatFonte.tsx`). O painel é renderizado com
  `createPortal(..., document.body)`: nenhum ancestral com `transform`,
  `filter` ou `overflow` consegue mais deslocá-lo. As coordenadas de
  viewport continuam válidas porque o `body` não é transformado.
- **Sem `transform` na linha das citações.** O deslocamento de sobrescrito
  foi para o próprio chip (`relative`/translate no botão), e a lista de
  citações ficou sem transform.
- **Eventos corrigidos.** Com o painel fora do chip, o "está sobre o painel?"
  passou a checar chip **e** painel; rolar o trecho não fecha a caixa e
  clicar dentro dela não a fecha.
- **`overflow-x-hidden` na conversa**, para o scroll horizontal não voltar
  por causa de qualquer conteúdo largo.

### 74.3 Remodelagem da interface

- **Bolha do assistente**: cartão branco de largura cheia, borda fina,
  selo epistêmico em pílula (`DOCUMENTAL`), ações (`copiar`, `tentar de
  novo`) com realce suave.
- **Bolha do usuário**: pílula arredondada, sem quina quebrada, com a
  imagem anexada dentro.
- **Lista de fontes**: cada item é uma linha com número em pílula, citação
  truncada em uma linha e selo `p. N`; o trecho abre em área rolável.
- **Estado vazio**: título curto + cartões de sugestão em grade, com seta
  no hover.
- **Compositor**: campo dentro de um contêiner arredondado com foco
  destacado, botões em pílula (`Enviar`/`Parar`), dica de teclado embaixo.
- **Cabeçalho**: uma linha só — contexto dos guias, status do modelo e
  `Limpar` como botão discreto.
- **Altura**: o chat agora ocupa a altura útil da dobra
  (`h-[calc(100vh-14rem)]`), com `min-h-0` na lista; o campo de escrever
  não desce mais para fora da tela.

### 74.4 Provas

- Teste em `jsdom` faz o `mouseover` no chip e exige que o painel exista em
  `document.body` e **não** dentro da conversa — é a regressão do bug.
- Front **42 testes**, `npm run check` e `npm run build` verdes; `Chat`
  27,33 kB (era 24,63 kB).
- O dev server (Vite, 5174) já serve o código novo: `chatFonte.tsx` com
  `createPortal` e `chatMarkdown.tsx` sem `translate-y`.
- Backend intocado nesta fatia: **194 testes** no EpidemAI, **358** no
  SRAGBack.

### 74.5 Limites

- O painel é um `dialog` não modal: não prende o foco nem bloqueia a
  página. Para leitura longa, `Esc` fecha.
- Em viewport estreito o painel ocupa a largura disponível menos 16 px.
- A caixa ainda mostra **trecho**, não o PDF renderizado; a paridade de
  documento ao lado (NotebookLM) continua fora de escopo.

## §75 — Refinamento de UI/UX do chat (estilo Claude, arejado)  ✅ IMPLEMENTADO (2026-10-22)

### 75.1 A direção

Com o bug do painel resolvido (§74), o que restava era o gosto visual. A
escolha foi **chat refinado** (Claude/ChatGPT) e **arejado**: conversa
mesma, leitura confortável.

### 75.2 O que mudou

- **Coluna de leitura** de `max-w-3xl` (era `max-w-5xl`): ~70 caracteres por
  linha, que é onde o olho cansa menos. A conversa não é mais uma caixa
  com borda; é uma coluna na página.
- **Assistente sem balão.** Avatar quadrado `SV` + texto. O selo epistêmico
  virou pílula com ponto; `copiar`/`tentar de novo` são botões discretos.
- **Usuário com balão neutro** (cinza, não azul), com a imagem anexada
  dentro e a hora discreta embaixo.
- **Tipografia arejada:** corpo do markdown em 15 px com entrelinha 1,75
  (`leading-7`), parágrafos e listas com mais respiro.
- **Citações menores** (16 px) e mais discretas, ainda clicáveis/hover.
- **Compositor como barra flutuante:** textarea largo, botão de imagem
  discreto à esquerda, contador de caracteres e botão circular de enviar
  (`↑`) à direita; `Parar` ao lado quando está gerando.
- **Cabeçalho enxuto:** uma linha com o contexto, o status do modelo e
  `limpar` — sem faixa pesada.
- **Estado vazio** com título maior, subtítulo e cartões de sugestão em
  grade, com seta no hover.
- **Lista de fontes** em linhas compactas (número em pílula, citação
  truncada, selo `p. N`) e trecho em área rolável.

### 75.3 Provas

- Front **42 testes**, `npm run check` e `npm run build` verdes; `Chat`
  27,59 kB.
- Backend intocado: **194 testes** no EpidemAI, **358** no SRAGBack.

### 75.4 Limites

- Continua sem painel de PDF ao lado (é a próxima fatia, se for pedida).
- O painel de fonte cobre boa parte da coluna estreita; é o mesmo
  comportamento do exemplo de referência, e fecha com `Esc` ou clique fora.
- A coluna estreita também vale para telas largas: em monitor grande sobra
  espaço em branco nas laterais, que é o preço da legibilidade.

## §76 — Contraste, leitura e caixa do compositor  ✅ IMPLEMENTADO (2026-10-22)

### 76.1 O que estava errado

O print da interface mostrou texto lavado e um compositor "partido" em duas
caixas. As causas eram de tema, não de gosto:

- **`bodydark1` (#DEE4EE) e `bodydark2` (#8A99AF) são cores do modo
  escuro.** Usadas no modo claro, elas viram texto quase invisível: o
  balão do usuário (#DEE4EE sobre #EFF4FB) e os rótulos (`copiar`,
  `09:49`, `limpar`, a dica de teclado) estavam abaixo de 3:1 de contraste.
- **A resposta herdava `text-body` (#64748B)** do `body` global: cinza
  azulado no lugar de texto de leitura.
- **O textarea mantinha a borda do navegador**, desenhando um segundo
  retângulo dentro do compositor.
- **A altura da página deixava uma faixa vazia** embaixo do compositor
  (o `calc` descontava 13 rem, mas o cromo real é ~7 rem).

### 76.2 O que mudou

- **Hierarquia de cor:** conteúdo primário em `text-black` (#1C2434) no
  claro e `dark:text-gray-100`; secundário em `text-body` (#64748B, 4,7:1
  sobre #F1F5F9); os tokens claros (`bodydark1`/`bodydark2`) só continuam
  no modo escuro. Vale para a resposta, o balão do usuário, as ações, o
  cabeçalho, as sugestões, o painel de fonte e o placeholder.
- **Textarea sem borda nativa** (`border-0 focus:ring-0`): o compositor é
  uma superfície só.
- **Altura corrigida** para `calc(100vh-7rem)`: o chat ocupa a dobra e o
  compositor fica colado no fim, sem faixa vazia.
- **Esmaecimento no topo da lista** quando há rolagem: o corte do texto
  continua legível em vez de parecer conteúdo quebrado.
- **Citação mais visível** (`primary/15` + anel `primary/25`).

### 76.3 Provas

- Front **42 testes**, `npm run check` e `npm run build` verdes; `Chat`
  27,79 kB.
- Backend intocado: **194 testes** no EpidemAI, **358** no SRAGBack.

### 76.4 Limites

- As cores do tema (`bodydark1`/`bodydark2`) continuam existindo para o
  resto do sistema; a correção foi local do chat. Um ajuste global de
  tema é outra conversa.
- O contraste foi conferido no modo claro; no escuro os mesmos pares
  (`gray-100` sobre `boxdark`) passam de 7:1.

---

## §77 — Sonda pré-registrada: pode o E2B sintetizar com lastro sobre texto da WEB? 🔬 PRÉ-REGISTRO (2026-10-22)

O retrieval está fechado (§63/§65: recall de pool 29/29, fidelidade 28/29,
tudo o que restou trancado por gates). A prioridade passou a ser **análise
de dados agêntica**, e a fatia 1 é deepsearch na web. Decisões do usuário
(2026-10-22): **CLI/experimento primeiro, chat depois**; motor
**SearXNG self-hosted**; autoridade = **whitelist marcada** (sem censura).

### 77.1 A tese que a sonda ataca

*"Modelos 2B são ruins para agentic search"* — verdade para **loop de
ferramentas** (cortes de AgentBench/BFCL; o E2B não tem tool-calling nativo).
Então o agente aqui **não é o modelo**: é o pipeline determinístico. O E2B
fica só no papel que o holdout já valida (§62: **28/29** byte-a-byte com
citação): **síntese lastreada num contexto fornecido**. A sonda mede se esse
papel sobrevive quando o contexto vem da WEB (ruído de página, domínio
desconhecido, texto menor que guia).

### 77.2 Pipeline da sonda (fixo, sem LLM no meio)

SearXNG :8888 (container efêmero `--rm`, formata JSON) → top-8 resultados →
fetch HTML (cap 3 MB, **PDF pulado** nesta fatia) → extração com bs4/lxml
(largest text block) → chunking com `indexar.fatiar` (o MESMO fatiador do
corpus) → **BM25 água-maior** (`lexical.BM25Lexical`, em memória, os parâmetros
de produção k1=1,5 b=0,75) → **rerank CE unicamp mMiniLM-L6-v2-pt-v2** (janela
512, dtype fp32 — o mesmo par de produção) → top-5 → empacotamento guloso
"pula" até **4.600 chars** (o ponto Pareto da §54.7) → prompt na **mesma forma**
de `llm_client.montar_mensagens` (`Contexto:` + `Pergunta:`) → resposta →
**guard** (`guard.CitationGuard`, o regex de número sem lastro) +
**recusa** (`recusa.eh_recusa`) + critérios pré-escritos.

O `rerank` **não recebe** consulta enviesada por whitelist: bravura do CE puro,
igual ao corpus. A whitelist só **rotula** (no relatório da fonte) se o domínio
é autoridade — decisão de produto (§77.1 do usuário), não técnica; marcar
dentro do prompt contaminaria a sonda com uma variável nova.

**Whitelist pré-registrada:** `who.int`, `paho.org`, `cdc.gov`,
`ecdc.europa.eu`, `gov.br`, `fiocruz.br`, `bvsalud.org`, `scielo.*`,
`promedmail.org`, `pubmed.ncbi.nlm.nih.gov`, `ncbi.nlm.nih.gov`.
(SciELO/PubMed/BVSalud = repositórios abertos; o resto = agência.)

### 77.3 Perguntas da sonda — 8, escritas ANTES de qualquer busca

Critérios escritos do meu conhecimento (não da web) e com semântica OR: uma
resposta correta DEVE virar pelo menos 1 deles (a mais ambiciosa ≥ 2 quando
anotado). Erro de referência não cancela o "ácido": se a resposta acerta
outro critério, conta.

| # | tema | pergunta | critérios (min. 1, salvo ≥2 anotado) |
|---|------|----------|--------------------------------------|
| 1 | oropouche | Qual é o vetor da febre do Oropouche e como esse vírus circula no Brasil? | `oropouche` **e** `culicoides` (≥2) |
| 2 | mpox | O que diferencia o clade Ib do mpox epidemiologicamente? | `mpox` **e** `clade` (≥2) |
| 3 | h5n1 | Há transmissão confirmada de influenza H5N1 para humanos a partir de bovinos leiteiros? | `h5n1` **e** (`bov` ou `leiteir`) (≥2) |
| 4 | febre-amarela | Por que a epizootia de macacos é considerada evento de alerta para a vigilância? | `epizootia` **e** `macaco` (≥2) |
| 5 | zika | Qual é a natureza da associação entre Zika na gestação e malformações? | `zika` **e** (`microcef` ou `congeni`) (≥2) |
| 6 | sarampo | Houve ocorrência de sarampo no Brasil em 2024–2025? | `sarampo` **e** (`2024` ou `2025`) (≥2) |
| 7 | wolbachia | O método Wolbachia ataca em que ponto a transmissão do dengue? | `wolbachia` (≥1) |
| 8 | chikungunya | Como se apresenta a forma de do artropatia persistente da chikungunya? | `chikungunya` **e** (`artralg` ou `rta`) (≥2) |

### 77.4 Variantes de prompt

`INSTRUCOES_WEB` — derivada da `INSTRUCOES` de produção
(`context.py`), com **duas emendas marcadas** (a luz de classe de fonte e
ajuste a fatia, não o comportamento): (1) "com base EXCLUSIVAMENTE no
contexto fornecido" passa a valer para resultado - de busca; (2) as THREE regras
de sigla (SRAG/SE/letalidade) **saem** — elas são do vocabulário do corpus e
diriam ao modelo o que é SRAG, coisa que está fora do escopo da sonda.
O resto permanece byte igual: PT-BR, sem inventar número/data/código,
dizer que não encontrou quando não achar, **citar [Fonte N]**.

### 77.5 Gates (escritos antes de rodar)

| gate | condição | consequência |
|------|----------|--------------|
| **G-A** (buildar o módulo) | ≥ 6/8 com critério atendido **E** 0 guard reprovado **E** 0 citação `[Fonte N]` apontando fora do contexto | construir `deepsearch.py` (SearXNG + whitelist + pool/CE) e integrar ao chat como modo separado |
| **G-B** (braço E4B) | falha de ≥ 3 critérios OU algum guard reprovado | baixar `gemma-4-E4B-it.litertlm` (~7 GB; disco 333 G livres) e repetir a sonda |
| **G-C** (consertar extração antes do môdelo) | ≥ 5/8 com extracão vá menos de 400 chars úteis OU ≥ 5/8 `eh_recusa` | a culpa é da camada de fetch/extração; melhorar bs4/lxml antes de julgar o modelo |
| **G-D** (recusar web) | ≥ 5/8 SEM contexto (BM25 sem match) | a consulta lexical já não casa com a web; WEEK queries (reescrita) volta à mesa |

Métricas por pergunta: latência busca/fetch/extrac/bm25/ce/llm; guard
verdict; eh_recusa; citações inválidas; critérios atendidos; número de chunks
no pool e no contexto; `autoridade` de cada fonte.
Saída: `data/sweep/sonda_deepsearch.json`.

### 77.6 Execução

Container SearXNG efêmero (`--rm`, portas só `127.0.0.1:8888`), LLM via
`docker compose up -d` (imagem `epidemai-llm:0.2.0`: wrapper no :8081, janela
4096, MTP). Nenhuma dependência nova instalada (`bs4`, `lxml`, `httpx`,
`sentence_transformers`, `bm25s`, `Stemmer` já no venv).

**RESULTADO: 🔫 PENDENTE** — preencher depois que rodar; se G-A valer, fechar
a sonda e construir o módulo numa fatia nova (§78).

### 77.7 RESULTADO — duas rodadas (2026-10-22) ✅ MEDIDO

Roda 1 (`sonda_deepsearch.json` sobreescrita pela roda 2) rodou 8 perguntas;
em seguida a roda 2 repetiu com as EMENDAS §77.1 (numeração positional +
critério não vale em recusa). O SearXNG devolveu **resultados diferentes**
entre rodadas para a mesma consulta — a "loteria do top-8" é real e faz parte
do regime web (não é corpus).

**Consolidação (métrica emendada, aplicada retroativamente à roda 1):**

| métrica | roda 1 | roda 2 |
|---|---|---|
| critério mínimo atendido | **6/8** | **6/8** |
| guard reprovado | 0 | 1 (falso positivo) |
| citação fora do contexto | **0** | **0** |
| recusa (`eh_recusa`) | 1 (#3) | 2 (#3, #6) |
| páginas úteis (por pergunta) | 4–7 | 1–7 |
| pool BM25 (chunks) | 4–8 | 1–8 |
| blocos no contexto | 1–2 | 1–2 |
| llm ttft / total (resp. não-recusa) | 1,7–6,2 s / 3,1–11,9 s | 2,5–6,2 s / 3,1–10,3 s |

As falhas que houve foram SEMPRE rua de cima (fetch), nunca modelo:

- **#3 (H5N1, as duas rodadas):** o contexto trazia a Veja: "transmissão
  entre mamíferos (vacas→gatos), casos em humanos, mas não especifica
  bovino→humano". O modelo **recusou honestamente** em vez de completar.
  O fato existe na web (CDC/PAHO), mas o top-8 não o trouxe — e **4 de 16
  resultados eram PDFs, PULADOS nesta fatia** (gov.br, SINAN, saude.sp.gov):
  exatamente as fontes oficiais.
- **#6 (sarampo, roda 2):** recusa correta (o contexto ministro não trazia
  número por período); o guard acusou `2024` sem lastro — **falso positivo
  documentado no próprio `guard.py`**: o regex não distingue número
  quotations da pergunta de dado alucinado. Roda 1 respondeu "24 casos" com
  a página CNN que a loteria trazia; a roda 2 não a recebeu.
- **Bugs de métrica da roda 1** (emendados antes da roda 2, §77.1 no código):
  numeração pré-orçamento e critério contado dentro de recusa-parrot.

**Veredito dos gates:**

- **G-A: 2/3 subtestes** (critérios 6/8 ≥ 6 ✓, citações 0 ✓, guard 1 reprovado
  ✗ **por falso positivo** — nenhuma alucinação real nas 16 respostas).
- **G-B (E4B): formalmente ativado** (guard > 0), **mas o diagnóstico aponta
  camada de fetch, não capacidade do modelo**: E4B responderia a mesma recusa
  com mais botas. A regra §65 se aplica — rejeitar o gasto sem alvo.
- **G-C/G-D: não ativados formalmente**, porém o caminho de correção é do
  MESMO tipo (extração/fetch).

**Fátia seguinte (§78), decidida por este resultado:**
1. **Extração de PDF com `pdftotext`** (já instalado — o projeto o usa no
   SIVEP): PDF oficial deixa de ser pulado. A sonda volta a rodar (roda 3)
   com a única mudança marcada; o critério de sucesso recusa ≤ 1/8.
2. `top-12` de resultados na busca (orçamento de fetch: 3 MB/pág já existe).
3. E4B fica **condicionado**: só se a roda 3 mantiver recusas que o fetch
   corrigido não explica — aí sim o tamanho do modelo entra como hipótese.

**Resposta à pergunta original do usuário:** sim, com pipeline determinístico
o E2B sintetiza com lastro texto da web — 12/16 respostas com critério
atendido em duas rodadas de loteria diferente, 0 citações fora do contexto,
0 alucinação presa pelo guard, latência conversável. O que levou as 4
respostas sem critério foi o fetch (PDFs pulados + loteria do top-8), não o
tamanho do modelo.

## §78 — Deepsearch em PRODUÇÃO: módulo, API, CLI e o SearXNG no stack ✅ IMPLEMENTADO + MEDIDO (2026-10-22)

A sonda (§77) respondeu à pergunta original **sim, com pipeline
determinístico o E2B sintetiza com lastro texto da web** (G-A ativado na
roda 3: 8/8 critérios, 0 guard, 0 citações fora, 0 recusas). Esta fatia
transforma o pipeline da sonda em serviço.

### 78.1 O que existe agora

- **`src/epidemai/deepsearch.py`** — a lib: `ResultadoWeb`/`PaginaWeb`/
  `BlocoFonte`, `buscar` (SearXNG JSON), `fetch` (HTML bs4 **ou** PDF com
  `pdftotext`, emenda §77.2), `coletar_fontes`, pool BM25 de produção
  (`BM25Lexical`, k1/b de produção), rerank CE de produção (mesmo modelo/
  janela/dtype/threads do `Retriever`) com **bônus de autoridade opcional**
  (`_ajusta_scores`, default 0.0 — nome §77), empacotamento "pula" com
  **numeração posicional** (bug §77.1 corrigido por construção), prompt com
  `INSTRUCOES_WEB` na MESMA forma de `montar_mensagens`, guard/recusa com o
  **mesmo** contrato (`eh_recusa` → `SEM_RESPOSTA`; guard marca, não
  reescreve). `DeepsearchService` singleton, como o `RagPipeline`.
- **API**: `POST /deepsearch` (JSON completo) e `POST /deepsearch-stream`
  (SSE). Protocolo = MESMO de `/perguntar-stream` (`inicio`/`delta`/
  `aviso_guard`/`fim`/`latencia_total_s`) **mais** o evento `passo`
  (busca/fetch/pool/blocos com latências por fase) antes do `inicio` — o
  front pode mostrar progresso sem quebrar o parser que já existe.
  Dependência `exige_searxng` resolve 503 ANTES do corpo (mesma lição do
  `exige_indice`). `pagina` é **sempre `null`** nas fontes web (o front já
  omitia "p. N" quando nulo); campos novos aditivos: `url`, `dominio`,
  `autoridade`.
- **CLI**: `tools/deepsearch_cli.py` — passos no stderr, relatório com
  fontes + selo no stdout, `--json` para consumo por script.
- **Compose**: serviço `searxng` (container `epidemai-searxng`, porta
  `127.0.0.1:8888`, rede `rag`, settings em `data/searxng/settings.yml` com
  JSON habilitado e limiter off) e `EPIDEMAI_SEARXNG=http://searxng:8080`
  no api. Sonda efêmera (`--rm`) substituída pelo serviço do stack; o sinal
  de vida do SearXNG é probe na **raiz** (a imagem não expõe `/health` —
  medido, 404).
- **Testes**: `tests/test_deepsearch.py` — 15 testes com dublês de rede/CE/
  LLM (numeração posicional, orçamento, whitelist fora do prompt, selo WEB,
  recusa → SEM_RESPOSTA, guard reprova mas não reescreve, LLM na metade do
  stream, 503 antes do corpo, 422). **Suite: 210 testes verdes.**

### 78.2 Evidência de e2e (produção, :8002)

- `deepsearch-stream` H5N1: `passo {busca 0,9-1,3 s; fetch 9,6-12,0 s;
  pool 8-14; blocos 1}` → contexto com PDF da PAHO (**82.219 chars
  extraídos com pdftotext** — a emenda §77.2 em produção), guia gov.br de
  influenza aviária e Nota Técnica ANVISA 17/2026 (PDF). Rodada A recusou
  honestamente (contexto não confirmava o fato — post do LinkedIn no pool);
  latência total **18,6 s**.
- `/deepsearch` Sarampo: resposta com lastro específico ("RS 2024-2025
  importados; 21 confirmações no surto ativo de SP — Guarulhos/SP/SP BC",
  `[Fonte 1]`), `guard ok`.
- **A/B do bônus de autoridade (H5N1, host, CLI): bônus 0.0 vs 0.5 →
  mesma resposta e mesma fonte vencedora** (o informe ANVISA gov.br já
  venceu o CE cru nesta loteria). O bônus **não discrimina neste caso** e
  fica **default 0.0** com o knob `EPIDEMAI_DEEPSEARCH_BONUS_AUTORIDADE`
  disponível; ligar só com a varredura das 8 perguntas da sonda (gaste só
  com alvo, regra §65).
- Recusa no meio do e2e (1ª rodada H5N1) manejada como contrato:
  `SEM_RESPOSTA` com `fontes: []` e `motivo` explícito.

### 78.3 Config knobs

| env | default | efeito |
|---|---|---|
| `EPIDEMAI_SEARXNG` | `http://127.0.0.1:8888` (container: `http://searxng:8080`) | vazio DESLIGA deepsearch (503) |
| `EPIDEMAI_DEEPSEARCH_TOP` | 12 | top-N do SearXNG (a loteria do top-8 pavio) |
| `EPIDEMAI_DEEPSEARCH_TOP_POOL` | 40 | pool BM25 |
| `EPIDEMAI_DEEPSEARCH_TOP_K` | 5 | corte pós-CE |
| `EPIDEMAI_DEEPSEARCH_BONUS_AUTORIDADE` | 0.0 | aditivo ao logit do CE p/ whitelist |

### 78.4 Limites apontados (não corrigidos sem medir)

1. **Pool lexical é a cola da primeira página**: chunks só entram por termo
   em comum com a pergunta (é o comportamento do corpus também), mas na web
   o vocabulário varia muito mais. Um "segundo braço" (denso no embed do
   bekko) é a razão óbvia e caro (83 ms/query) — a medir antes.
2. **1-2 blocos de 4.600 chars**: chunks de web são grandes (2-4,3 k chars).
   O fatiador do corpus foi mantido por pré-registro; um chunking mais
   fino para web (p.ex. 120 palavras) é candidato a medida própria.
3. **Guard falso-positivo em eco de pergunta** (§77.7): uma recusa que
   repete "2024–2025" reprova no regex. O guard leva esta limitação
   documentada desde sempre (§7.1); consertar sem mexer no caminho textual
   do corpus é fatia separada.
4. **Autoridade no rerank**: knob existe, A/B de 1 pergunta não
   discriminou. Raio de evidência insuficiente — varredura das 8 antes de
   ligar.

### 78.5 Pendência de fatia seguinte

- ~~**Frente B (SRAGBack + SRAGFront)**: atalho "Buscar na web" no
  comositor, selo `WEB` no front, chip de fonte com domínio + marcação de
  autoridade, painel de fonte com URL clicável.~~ **Feito — §79.**

---

## §79 — Frente B: modo "Buscar na web" no chat (SRAGBack + SRAGFront) ✅ IMPLEMENTADO (2026-10-22)

Fecho do §78: o deepsearch entra no chat em produção, e o menu do "+"
 passa a refazer o que o stack TEM (imagem, web) sem oferecer o que NÃO
tem (arquivo — o verso recusa; áudio fora de escopo por decisão antiga).

### 79.1 SRAGBack — proxy da web (routers_chat.py, service.py)

- **`service.deepsearch_stream(pergunta)`**: mesma disciplina do
  `responder_stream` — validação síncrona dos flags (503 antes do primeiro
  byte) e repasse byte a byte do `/deepsearch-stream` do EpidemAI
  (`_iterar_sse` ganhou parâmetro `caminho`). Erros de SearXNG/LLM chegam
  como eventos `erro`/`fim` de origem; o proxy só fabrica `erro` para
  falha de transporte. Zero lógica RAG no proxy, como sempre.
- **`POST /api/deepsearch/stream`** (`router_ds`): `RequisicaoDeepsearch`
  com `mensagem: 1..500` (o EpicemAI impõe 500) e
  **`model_config = ConfigDict(extra="forbid")`** — request antigo com
  `historico`/`imagens` é **recusado com 422**, não aceito e descartado em
  silêncio (o contexto da web é outro, com numeração `[Fonte N]` própria).
- **Evidência de produção** (container reconstruído, :8001):
  - `/api/deepsearch/stream` Sarampo: `passo {busca 2,01 s; resultados 12;
    fetch 13,2 s; páginas 12; pool 11; blocos 1}` → `inicio` com
    `url`/`dominio`/`autoridade` → `delta`s → `aviso_guard` provisório
    ("20" no eco da pergunta — falso-positivo §77.7, já documentado).
  - `/api/chat/stream` SRAG: byte a byte intacto (não-regressão).
  - `/api/deepsearch/stream` com `historico` extra → **422**.
  - Via proxy do Vite (:5174) também funciona (mesma rota).
- **Testes**: `tests/integration/test_chat.py` +3 — repasse de SSE com
  `passo`, 503 com `RAG_ENABLED=0`, 422 por `extra="forbid"`. **Suite:
  361 testes verdes.**

### 79.2 SRAGFront — composer e bolhas (Chat.tsx, chatFonte.tsx)

- **Menu do "+"** (`BotaoMais`): botão circular destacado
  (`border-primary/30 bg-primary/10`, 40px, igual ao enviar) abre menu com
  **"Anexar imagem"** e **"Buscar na web"** (menu fecha em
  clique-fora/Escape; itens desabilitados com explicação quando
  incompatíveis — imagem anexada desliga o item da web e vice-versa; 1
  imagem por pergunta é do contrato). O texto fixo "uma imagem por
  pergunta · PNG, JPEG ou WebP" saiu da linha do composer.
- **Modo web ativo**: barra `PreviaWeb` (violeta) acima do input com
  "consulta independente · resposta com selo WEB e fontes clicáveis";
  placeholder e rodapé mudam; **limite passa a 500 chars** (contador
  mostra 500 quando ≥90%); envio vai para `/api/deepsearch/stream` com
  `{mensagem}` apenas (`corpoEnvio`), **sem histórico e sem anexo**,
  refletindo o 422 do verso.
- **Progresso por `passo`**: `rotuloPasso` monta "12 resultados · 12
  páginas lidas · 11 trechos no contexto"; durante o stream a bolha mostra
  "buscando na web…" → "na web · …"; depois do `fim`, a meta
  "busca 2,01 s · …" fica junto da hora.
- **Selo `WEB`**: chip violeta (`rotuloSelo` normaliza `SEM_RESPOSTA` →
  "SEM RESPOSTA" e usa a cor âmbar que já existia).
- **Fontes web** (`FonteDetalhe` + painel de hover `FonteChip`): chip com
  **domínio** no lugar do "p. N" (`pagina: null`); **★** com tooltip nas
  fontes da whitelist; link **"abrir fonte ↗"** (`target=_blank`,
  `rel=noopener`) no detalhe e no painel de hover (domínio truncado +
  ★). Citações inline reutilizam os mesmos `fontes[]` — nada mudou no
  parser.
- **Refactors para o limite de complexidade do Biome** (max 15):
  `vigiarSilencio` (timer de silêncio fora do `enviar`), `corpoEnvio`,
  `rotuloStreaming`, `placeholderDoInput`, `rodapeDoInput`,
  `CabecalhoBolha`, `rotuloSelo`, `rotuloPasso`.
- **Testes: 42 verdes; `npm run check` limpo; build de produção ok.**

### 79.3 O que o menu NÃO oferece (decisão explícita)

- **"Anexar arquivo"**: não existe no stack (o verso aceita só imagem;
  PDF/documento não tem pipeline no chat). Colocar o item seria mentir no
  menu — se um dia existir caminho de documento, o menu ganha um item.
- **Áudio**: fora de escopo por decisão antiga (§ fatias B), o verso
  recusa 422 explicitamente.

### 79.4 Pendências seguintes

- ~~Latência até o 1º byte do deepsearch: `passo` só sai **depois** de
  fetch+CE (o `_monta_contexto` roda síncrono antes do primeiro `yield`)
  — ~20 s de "buscando na web…" sem progresso. Um `passo` inicial
  ("buscando na web", logo após a busca, antes do fetch) é a fatia
  barata e MADURA (só avançar o `passos` dict no gerador); medir antes se
  incomoda.~~ Iniciada: já documentada abaixo (§80.3), sem medir ainda.
- Varredura das 8 perguntas com o módulo de produção (rentabilidade do
  bônus de autoridade, §78.4.4) continua pendente — gaste só com alvo
  (§65).
- Commit único (EpidemAI §77+§78+§79) quando o usuário liberar.

---

## §80 — Recusa honesta não pode descartar dado com citação: emenda de `INSTRUCOES_WEB` ✅ IMPLEMENTADO + MEDIDO (2026-10-22)

Relato do usuário no chat em produção: **"Qual foi a mortalidade infantil
em 2026?"** (modo web) → `SEM_RESPOSTA` em 41,8 s com 12 páginas lidas.
Desconfiança do usuário: *"12 pág deveria ser o suficiente, acredito que é
até um excesso"*. Medição completa embaixo confirma metade disso.

### 80.1 Diagnóstico (medido, mesma rodada reproduzida 3×)

O funil NÃO estava com fome de páginas — estava com fome de **anos**:

| fase | valor | observação |
|---|---|---|
| busca | 12 resultados | SearXNG |
| fetch | 12→9 úteis | 403 (ibge), erro de conexão (ce.gov.br), RemoteProtocolError (dadosabertos) |
| pool BM25 | 9 chunks | por termo da pergunta (§78.4.1) |
| CE top-5 | 1º=7,57 / 2º=7,55 | **os dois primeiros eram da mesma fonte** (fadc.org.br) |
| empacotamento | **1 bloco, 4.465 chars** | orçamento 4.600 (§54) lota com UM chunk de web |
| LLM | **recusa** | textual: "Não encontrei ... em 2026 ... **12,6 óbitos por mil em 2024** ... [Fonte 1]" |

1. **O dado estava no contexto.** "12,6 óbitos por mil nascidos vivos
   (2024), estagnado desde 2022" — Cenário da Infância 2026 (Abrinq).
   **Não existe dado de mortalidade infantil de 2026** (SIM/SUS publica
   com 2 anos de defasagem; na web da rodada até havia notícia caindo na
   cilada, "em 2026 a menor taxa em 34 anos" — portanto a recusa do LLM
   era a reação certa ao ano, errada ao formato).
2. **O detector de recusa jogou fora a resposta.** A recusa (§7.1) é
   pós-hoc, ancorada no **começo** do texto: "Não encontrei..." → troca
   pelo texto canônico de `SEM_RESPOSTA` → perde o 12,6/2024 e a
   citação. O usuário viu só o texto seco.
3. **12 páginas de fato é excesso** — só que por **latência**, não por
   qualidade: fetch de 12 páginas custou 8,7–21 s e o CE usa top-5.
   Cada página extra além de ~6-8 só paga latência em rodadas reais.

### 80.2 Emenda (caminho WEB apenas)

- **`INSTRUCOES_WEB`** (src/epidemai/deepsearch.py) ganhou a regra:
  *"Se o contexto traz o dado pedido, mas para um ANO diferente, responda
  com o ano correto: comece com o dado ('O dado mais recente é de 2024:
  ...') e note que o ano pedido ainda não está disponível. Só diga que
  não encontrou quando o TEMA não existir."* A resposta não começa mais
  com "Não encontrei" → o detector não é acionado → dado + citação
  chegam ao usuário. **O caminho do corpus (§54) não mudou 1 byte.**
- Medição no MESMO funil (pergunta de mortalidade infantil, contexto
  idêntico): instrução base **2/2 recusas** descartando o dado;
  instrução emendada **3/3** "O dado mais recente é de 2024: A taxa
  manteve-se em 12,6..." com `[Fonte 1]`. Controles: influenza
  ("Quando iniciar o tratamento antiviral?") responde nas duas variantes
  (1 recusa isolada da emendada em rodada com pool ruim =
  variância/loteria do SearXNG, não regressão sistemática); tema
  inexistente (cidade falsa, "Iguitinguaba") **continua recusando
  honesto** com a emenda.
- **Varredura de validação (experimento §77 rodado de novo, emenda
  §77.8 idêntica)** — `data/sweep/sonda_deepsearch.json` (a rodada 3 do
  §77 está preservada em `sonda_deepsearch_rodada3_instr_base.json`):
  **G_A ATIVADO, 7/8 com critério, 0 guard reprovado, 0 citações fora,
  0 recusas**. A fatia fora do critério mínimo (H5N1, min 2, bateu 1:
  respondeu "gripe aviária"/"vacas leiteiras" soletrando nem "H5N1" nem
  "bovin(o)") é texto correto com guard ok — critério lexical OR variando
  por amostra, não regressão da emenda.
- Testes: **16 verdes** em `tests/test_deepsearch.py` (as asserções
  "autoridade/whitelist fora do prompt" continuam valendo — emenda não
  menciona nem um nem outro). Suite EpidemAI no commit.

### 80.3 O que fica pendente desta fatia

1. **"passo" inicial antes do fetch** (UX: ~20 s de "buscando na web…"
   sem progresso): mover a emissão do evento para logo após `_buscar`
   (busca 1-2 s) e reemitir com fetch/pool depois. Reavaliar seams do
   gerador antes de tocar (o/stream é contratual).
2. **Orçamento de empacotamento na web**: 4.600 chars = 1 chunk só.
   Nesta rodada funcionou de sorte (o chunk vencedor tinha o dado).
   Candidato medido: 2 blocos (9.200) ou teto por chunk (~2.300) —
   decidir com A/B de guard/latência, não de mente. Se medir, medir no
   varredura (8 perguntas × variantes).
3. **`EPIDEMAI_DEEPSEARCH_TOP` 12→8**: fetch cai ~4-7 s. Só com A/B da
   varredura (pool/quem vence), porque hoje o top-12 nunca mostrou
   perda de qualidade — só custo.

### 80.2 Emenda (caminho WEB apenas)

- **`INSTRUCOES_WEB`** (src/epidemai/deepsearch.py) ganhou a regra:
  *"Se o contexto traz o dado pedido, mas para um ANO diferente, responda
  com o ano correto: comece com o dado ('O dado mais recente é de 2024:
  ...') e note que o ano pedido ainda não está disponível. Só diga que
  não encontrou quando o TEMA não existir."* A resposta não começa mais
  com "Não encontrei" → o detector não é acionado → dado + citação
  chegam ao usuário. **O caminho do corpus (§54) não mudou 1 byte.**
- Medição no MESMO funil (pergunta de mortalidade infantil, contexto
  idêntico): instrução base **2/2 recusas** descartando o dado;
  instrução emendada **3/3** "O dado mais recente é de 2024: A taxa
  manteve-se em 12,6..." com `[Fonte 1]`. Controles: influenza
  ("Quando iniciar o tratamento antiviral?") responde nas duas variantes
  (1 recusa isolada da emendada em rodada com pool ruim =
  variância/loteria do SearXNG, não regressão sistemática); tema
  inexistente (cidade falsa, "Iguitinguaba") **continua recusando
  honesto** com a emenda.
- **PORÉM, A EMENDA DE PROMPT SOZINHA NÃO É GATE**: na produção
  (`epidemai-api` reconstruído) o MESMO contexto com a MESMA instrução
  voltou a recusar em outra rodada ("Não encontrei a informação... O
  contexto menciona ... 12,6 em 2024. [Fonte 1]"). Conclusão medidas: a
  E2B obedece à instrução com **variância de amostragem** (as 3 rodadas
  idênticas de antes eram sorteio a favor). Instrução é esforço — a
  garantia tem que vir do **pipeline determinístico** (lição §77: o
  agente é o pipeline).
- **Emenda determinística (§80.2, a que fica)**: `deepsearch.py` agora
  distingue recusa "limpa" de recusa **com dado citado**
  (`_recusa_com_dado`: citação `[Fonte N]` VÁLIDA para os blocos do
  contexto + número FORA das citações). Recusa com dado → o texto crua
  VIAJA inteiro com **selo `PARCIAL`** (§49: o guard marca, não
  reescreve — eco de ano da pergunta reprova o guard mas vira aviso
  visível, não apaga a resposta). Recusa sem citação/número →
  `SEM_RESPOSTA` canônico, como antes. **O corpus não consulta esta
  função.** Testes novos: recusa+dado → `PARCIAL` com fontes; número sem
  citação → `SEM_RESPOSTA`; citação inválida (`[Fonte 9]`) →
  `SEM_RESPOSTA`; e o falso-positivo do "1" de `[Fonte 1]` contado como
  número (corrigido: dígitos FORA das citações). **Suite: 213 verdes.**
- **Varredura de validação (experimento §77 rodado de novo, emenda
  §77.8 idêntica)** — `data/sweep/sonda_deepsearch.json` (a rodada 3 do
  §77 está preservada em `sonda_deepsearch_rodada3_instr_base.json`):
  **G_A ATIVADO, 7/8 com critério, 0 guard reprovado, 0 citações fora,
  0 recusas**. A fatia fora do critério mínimo (H5N1, min 2, bateu 1:
  respondeu "gripe aviária"/"vacas leiteiras" soletrando nem "H5N1" nem
  "bovin(o)") é texto correto com guard ok — critério lexical OR variando
  por amostra, não regressão da emenda.

### 80.4 Evidência de produção pós-emenda

- **Mesma pergunta do relato, produção, `/deepsearch`** (reconstruído):
  `passo {busca 1,2 s; 12 resultados; fetch 5,7-9,1 s; pool 9; blocos 1}`
  → resposta crua começando com recusa de formato mas TENDO o dado:
  **selo `PARCIAL`**, guard aprovado, `[Fonte 1]`
  (www.fadc.org.br), **latência total 13,1-21,7 s**. O usuário agora
  vê o dado de 2024 + citação em vez do texto canônico seco.
- **Rodada transitória de motor**: 1 rodada veio `resultados: 0` do
  SearXNG (engines públicos responderam vazio naquela linha; minutos
  depois a MESMA query devolvia 32-38 resultados direto no JSON e 12 no
  módulo). Indisponibilidade de engine público é real — candidato
  futuro: retry único ou mensagem de motor distinta de "refine a
  pergunta" quando `resultados == 0`.~~ **Resolvido na §81**
  (`MOTIVO_MOTOR_VAZIO` + mensagem própria; retry unico segue pendente).

---

## §81 — Feedback determinístico no `SEM_RESPOSTA`: o funil relata o que consumiu ✅ IMPLEMENTADO (2026-10-22)

Relato do usuário: **"Quais os marcos legais de srag?"** em produção →
`SEM_RESPOSTA` em **53,3 s** com o texto canônico seco ("refine a
pergunta"). Intuição do usuário: *"provavelmente o agente obteve algum
insight, talvez pudesse retornar um feedback?"* — correta, e o insight
existe **sem LLM no meio**.

### 81.1 Diagnóstico do caso (medido)

1. **A rodada de 53,3 s quebrou no MOTOR, não na pergunta.** Naquele
   minuto `resultados: 0` do SearXNG; minutos depois a MESMA query
   devolvia **41 resultados** no JSON cru e **12/12/12** no módulo em
   repetição. Os logs mostram engines públicas suspensas por rate-limit
   (CAPTCHA do DuckDuckGo, "too many requests" da Wikipedia). Volume
   próprio de teste (varreduras §77/§80 + depuração) suspende engines —
   a indisponibilidade é transitória e correlacionada ao uso. A
   mensagem "refine a pergunta" era conselho ERRADO lá.
2. **Na rodada em que a busca funcionou**, funil completo
   (12 resultados → pool 9 → CE → 1 bloco), o trecho entregue ao modelo
   era a página do **Einstein (sintomas/causas de SRAG)** — nada de
   marco legal. O modelo recusou com `[Fonte 1]` e sem número →
   `SEM_RESPOSTA` canônico (emenda §80 intata: recusa sem dado citado).
   O "insight" que o usuário intuio é o relato do funil: 12 páginas
   lidas, trecho = "Síndrome respiratória aguda grave… (Einstein)".

### 81.2 Emenda (caminho WEB apenas, campo aditivo)

- `_payload_sem_resposta` agora devolve **`feedback`**: mensagem
  determinística + domínios consultados, por motivo:
  - **motor vazio** (`resultados == 0`, novo `MOTIVO_MOTOR_VAZIO`):
    resposta própria — *"O serviço de busca na web não respondeu nesta
    rodada (nenhum resultado do motor; indisponibilidade transitória).
    Aguarde alguns instantes e tente novamente."* — nunca mais "refine"
    quando o problema é o motor.
  - **recusa limpa** (modelo viu blocos e não citou dado): a mensagem
    diz QUAL trecho o modelo viu: *"A busca leu N páginas e o trecho
    apresentado ao modelo tratava de "X" (domínio). Reformule citando a
    fonte ou o que busca, com mais detalhe."*
  - **sem match lexical** (páginas lidas, nenhum trecho casa): lista até
    5 domínios consultados.
- O texto canônico `MENSAGEM_SEM_RESPOSTA` continua sendo o corpo
  default nos demais casos. O campo é aditivo: quem não conhece
  `feedback` recebe o payload de antes.
- SRAGBack: nada muda (passthrough byte a byte §79). Front
  (`Chat.tsx`, §81.3): caixa neutra "ℹ …" com a mensagem, só no selo
  `SEM RESPOSTA`.
- **Nenhum número novo entra no texto** — não há lastro numa recusa; o
  feedback conta só o que o funil mediu (páginas, títulos, domínios).
- Testes: **216 verdes** (motor vazio com mensagem própria; sem match
  com domínios; recusa limpa nomeando o trecho).

### 81.3 Frente B (SRAGFront)

- `Chat.tsx`: tipo `FeedbackSemResposta`, `tratarFim` captura
  `evento.feedback` (com guard de tipo), renderização sob a resposta
  quando `selo === 'SEM RESPOSTA'` e há mensagem. `npm run check`,
  **42 testes**, `build` verdes.

### 81.4 Pendências seguintes

1. **Retry único no `_buscar`** quando `resultados == 0` (espera ~2-3 s;
   engines suspensas às vezes voltam na sequência; medir taxa de
   recuperação antes de codar — §65).
2. `EPIDEMAI_DEEPSEARCH_TOP` 12→8 e orçamento de empacotamento web
   (2 blocos?) continuam candidatos a A/B com a varredura (§78.4/§80.3).
3. Commit (EpidemAI §77-§81; SRAGBack §79; SRAGFront §79+§81) quando o
   usuário liberar.

---

## §83 — A descoberta do A/B: chunks web GIGANTES · emenda `_fatiar_web` ✅ IMPLEMENTADO (2026-10-22/23)

O A/B do §82 topou com um bug **mais forte que a pergunta** dele
(número do pedido original: latência alta com top-12).

### 83.1 Causa raiz (diagnóstico no par top-12/top-8)

- **Pool > 0 com `blocos = 0`** (Mpox, Wolbachia): o modelo NEM É CHAMADO
  e o motivo sai como "sem match lexical na web" — mentira.
- Perquisa página a página: o `_texto_bs4` devolve o texto da página
  numa ÚNICA linha (sem `\n`); o `fatiar` do corpus parte por unidade
  de `\n` (linhas Docling/tabelas) — **texto corrido nunca se partia** e
  nasceu chunk de **7 183 / 13 782 / 18 226 / 26 000 chars**. Como o
  orçamento de contexto é 4 600 (§54), o "pula" do `empacotar` **pula
  TODOS** → `blocos=0` → `SEM_RESPOSTA` falso, com páginas perfeitas
  nos chunks. É a explicação mais barata para BOA PARTE dos
  SEM_RESPOSTA estranhos das rodadas anteriores.
- (`fatiar` é o MESMO do corpus e o corpus não sofre disso — as
  unidades lá são curtas. A emenda é web-only: nova `_fatiar_web`.)

### 83.2 Emenda

- `_fatiar_web(texto, limite=2300)` (`coletar_fontes` passa a usar):
  corta em **frase** (`(?<=[.!?:]) `), agrega frases até 2 300 chars
  (2 fatias + prefixos cabem no orçamento de 4 600), frase maior que o
  limite inteira é partida por palavra. Ganho duplo: chunks cabem E o
  CE ranqueia **parágrafo**, não página inteira de 26 mil chars
  (granularidade do ranking muda por completo).
- `empacotar` intocado; `BlocoFonte.texto`/`trecho` passa a ser parágrafo,
  o que também melhora o preview das fontes.
- Testes: **221 verdes** (corte no limite; frase gigante partida por
  palavra; agregação de frases curtas; caso real §83.1 com linha única
  de 15 mil chars → `fim["fontes"]` não vazio).

### 83.3 A/B top-12 vs top-8 — VEREDITO (par rodado HOJE, com fatia de frase)

**Com `_fatiar_web` (par de hoje, `data/sweep/ab_top_12_8.json`):**

| métrica | top-12 | top-8 |
|---|---|---|
| critério mínimo | **7/8** | **7/8** |
| recusas | **0** | **0** |
| guard reprovado | 0 | 0 |
| latência média | **23,8 s** | 25,4 s |
| pool | 40 (saturado) | 6–40 |

- **A qualidade EMPATOU (7/8, 0/0 nas duas)** — a loteria do top-8 deixou
  de se medir como problema: com chunks de PARÁGRAFO, o pool BM25 satura
  (40) já com 8 páginas e o CE tem matéria para o corte.
- **A latência NÃO caiu com o top-8** (25,4 vs 23,8) — as páginas lentas
  aparecem em qualquer topo (fetch por pergunta: 1,9–23 s nos dois); o
  teto do batch paralelo é a página mais lenta, não a soma.
- **Decisão: top fica 12 (default do knob) e fetch paralelo ADOTADO.**
  Reduzir para 8/6 não compra latência e recria o risco histórico §77 —
  sem alvo medido (§65). O custo dominante agora é LLM (10–13 s) + as
  páginas lentas; se a latência continuar incomodando, candidatos
  FUTUROS medidos: teto de timeout no fetch e `passo` progressivo.
- No par do DIA ANTERIOR, sem a fatia (pré-fix): 3/8 e 2 recusas no
  top-12 — embaixo: a emenda §83.2 dobrou o critério e zerou recusas.

### 83.4 A seguir

1. ~~A/B top-12 vs 8 com fetch paralelo + `_fatiar_web`~~ **FEITO**
   (veredito acima; evidência `data/sweep/ab_top_12_8.json`).
2. Baseline fetch sequencial já coberto no §82.2; fetch paralelo medido:
   1,2–23 s por pergunta (dominado por páginas lentas — candidato
   futuro: teto de timeout no fetch, medir antes).
3. Commit (EpidemAI §77–§84; SRAGBack §79; SRAGFront §79+§81) quando
   liberado.

---

## §84 — `passo` progressivo + contrato aninhado no `passo` ✅ IMPLEMENTADO (2026-10-23)

Início das medidas pendentes (§82/§83.4). Duas emendas juntas:

### 84.1 A descoberta: o `passo` nunca foi visto no meio do stream

O `pesquisar_stream` emitia `passo` **achatado** (`yield {..., **passos}`)
— mas a frente espera `evento.passos` aninhado (igual ao `fim`, que
SEMPRE teve "passos" aninhado em `_payload_web`). Resultado medido: o
progresso mid-stream (§79, "progresso por `passo`") nunca acendeu — o
`msg.passos` só existia depois do `fim`.

- **Emenda**: `passo` sai ANINHADO: `{"tipo":"passo","passos":{...}}`
  (cópia defensiva: o dict segue mutando nas fases). Dois eventos:
  um CEDO (§84.2, logo após a busca) e um completo (antes do `inicio`).
- `_monta_contexto` dividido em `_fase_busca` (motor, 1–3 s) e
  `_fase_leitura` (fetch → pool → CE → empacotar); a rota JSON
  `pesquisar` segue chamando as duas fases direto, sem evento.
- Telemetria do api (`reg["passos"] = evento`) e CLI indiferentes ao
  formato (byte a byte).
- Testes: **221 verdes** (ordem `passo/passo/inicio` + passo cedo com
  `busca`/`resultados` SEM `fetch`; contrato SSE da API atualizado).

### 84.1 Validado em PRODUÇÃO (2026-10-24, imagem reconstruída)

Stack reerguida (máquina rebootou de noite — containers haviam sumido;
`docker compose up -d` + reconstrução da imagem com §84, build4 ok).
SSE via curl com timestamp por linha, pergunta Oropouche:

| t | evento |
|---|--------|
| **1 s** | `passo` CEDO aninhado `{busca:1.22, resultados:12}` — antes do §84 nada chegava até ~12 s |
| 12 s | `passo` completo `{fetch:3.56, paginas:12, pool:25, pool_ce:7.24, blocos:2}` |
| 12 s | `inicio` + fontes (Einstein, Rede D'Or) |
| 21–32 s | `delta` streaming |
| 32 s | `fim` selo WEB, guard aprovado, `latencia_total_s 32.24` |

Observações: fetch paralelo de 12 páginas em 3,56 s (com 3 skips
empresa: wikipedia 403, ce.gov.br ConnectError, instagram texto curto);
os ~9 s entre `inicio` e o 1º delta são prefill do LLM (contexto
3750 chars), não deepsearch. Gap restante pós-§84: motor 1,2 s →
todo o resto é leitura+LLM, fora do escopo do deepsearch.

### 84.3 Avaliação de qualidade (2 perguntas complexas, 2026-10-24)

**Q1 vigilância** (síndrome congênita Oropouche + vigilância de
gestantes 2024–2025): motor devolveu 12 URLs com HUGE acerto — a Nota
Técnica Conjunta 135/2024 (o documento exato), NT 117/2024, OPAS
"transmissão de gestante", unasus, Fiocruz, CV-SP, BA, SC, PR. Síntese:
honestidade epistêmica perfeita — disse "não encontrei o que mudou",
citou dado real (NT 135/2024) → `PARCIAL` (§80 funcionou). Guard marcou
'2025' (falso positivo conservador: data só existe na pergunta; marcou,
não reescreveu). **Achado estrutural**: pool de 40 chunks → `blocos=2`
(teto `ORCAMENTO_CARACTERES=4600` ≈ 2×2300); a NT 135/2024 e a notícia
OPAS ficaram FORA do contexto — a recusa é artefato do orçamento de
2 blocos, não do motor.

**Q2 tópico livre** (oceanos em Europa/Ganimedes): guard aprovado
(0 números sem lastro), texto correto (JUICE, criovulcões em Ganimedes —
estudo real de mapeamento, camada líquida+sinal magnético), mas NÃO
respondeu "o que mudou na estratégia" (deu pano de fundo). Motor:
domínios junk (clickpetroleoegas, dritter, ocafezinho, astroparsec)
convivendo com ESA/g1/DW/Wikipédia — a whitelist de autoridade é de
saúde, não cobre ciência genérica. Fontes finais: blog + jornal local
(o que o CE escolheu do pool, não o que o motor achou).

**Candidatos a emenda (medir antes de codar — regra §65):**
1. Orçamento 4600 é compartilhado com o núcleo RAG — A/B 4600 vs 9200
   só para perguntas complexas (custo: prefill ~9 s sobe proporcional).
2. Bônus de autoridade no CE (chunks de gov/fiocruz/paho) — A/B com
   varredura; risco: tópicos genéricos não têm whitelist.
3. Whitelist p/ ciência genérica (peso, não censura): NASA/ESA, etc. —
   decisão do usuário.

### 84.4 Avaliação do feedback SEM_RESPOSTA (2026-10-24, produção)

Disparei os galhos em produção (rota `/deepsearch`, 4 perguntas +
1 controle). Selo e latências:

- **Motor vazio (3 disparos)**: ~0,7–1,1 s (sem LLM ✓), mensagem
  "indisponibilidade transitória / tente novamente".
- **Tipo 2 reproduzido** ("oropouche em Formosa do Rio Preto"):
  53,5 s → LLM chamou → recusa SEM dado citado → `SEM_RESPOSTA`. O
  feedback reportou o trecho ESTREMO que o modelo viu ("DIÁRIO DO
  MINISTÉRIO PÚBLICO FEDERAL ELETRÔNICO — transparencia.mpf.mp.br") e
  `fontes_relacionadas` sugeriu info.dengue.mat.br + escavador.com.
  O relato expôs com exatidão o ruído que causou a recusa — o §81
  funcionou como projetado.

**Achados:**
1. **Conflito no galho motor-vazio**: a mensagem não distingue
   "engines suspensos" de "termos sem match". Em 3/3 disparos reais o
   caso era o segundo (termos raros/inventados → SearXNG vazio sempre,
   repetir nunca recupera) e o conselho "aguarde e tente novamente"
   é beco sem saída. Discriminador determinístico a medir antes de
   codar: campo suggestions/corrections do SearXNG ou retry imediato
   com termos relaxados (conjugar com a medida §65 do retry do motor).
2. **Stopwords vazam na lista de termos ausentes**: relato incluiu
   `'quantos'`, `'ocorreram'` como "não apareceram em nenhuma página"
   (ruído; o conteúdo real é 'oropouche','formosa'). Ajuste trivial no
   `_termos_da_pergunta` (filtrar boas práticas das stopwords do BM25).
3. Contrato ok: `feedback` presente no JSON e no `fim` do stream
   (recebido pela frente, caixa ℹ renderizada só quando há mensagem);
   sem números (coerente com o guard: recusa não tem lastro).

**Veredito**: relato honesto e útil (o caso real provou: o trecho era
um diário do MPF e isso foi dito ao usuário), latência boa, contrato
aditivo intacto. Gargalos: conselho de reformulação errado no galho
motor-vazio + ruído de stopwords — ambos candidatos a emenda com
medida prévia (item 1) e ajuste de cosmética (item 2).

---

## §85 — Motor vazio classificado sem LLM (relaxação + sonda) ✅ IMPLEMENTADO

### 85.1 Medidas (2026-10-24, produção)

- **`unresponsive_engines` não serve de discriminador**: ficava
  populado (brave/duckduckgo/wikipedia) o tempo TODO, inclusive com o
  controle devolvendo 20 resultados — motores caídos são os que menos
  importam quando google/bing cobrem. Sonda de controle é o caminho.
- **Retry idêntico: 0/3** — hoje não há transitoriedade; motor-0 real
  = "no match" (engines vivos). O conselho "aguarde" era beco.
- **Relaxação:** prefixos (4 e 3) dos tokens de conteúdo —
  recuperação **1/3** (o `inventado-2` achou 1 resultado com 3 tokens;
  termo inventado central nunca recupera e tanto faz).
- `suggestions/corrections` do SearXNG: vazios no formato JSON nesta
  configuração — fora da mesa (não é discriminador aqui).

### 85.2 Emenda (determinística, zero LLM no caminho)

`_fase_busca` no vazio: tenta relaxações (prefixos k=4→3 dos tokens de
conteúdo — stopwords e palavras de pergunta fora) → se recuperar,
seguir com esses resultados (telemetria: `motor_relaxada`,
`consulta_relaxada` nos `passos`); se nada, sonda de controle
(`CONSULTA_SONDA_MOTOR`, "dengue sintomas"): sonda acha →
`motor_sonda: "sem_match"` → `MOTIVO_NO_MATCH` + MENSAGEM_NO_MATCH
("reformule..."); sonda vazia → motores caídos → mensagem "aguarde"
mantida. Custo no pior caso: até ~2 s extra SÓ no galho vazio.
Cosmética §84.4 emendada junto: relato de termos ausentes agora filtra
palavras de pergunta via `_tokens_conteudo` (STOPWORDS do BM25 intocada
— holdout preservado).
- Testes: **227 verdes** (6 novos: tokens/relaxação, relaxada recupera,
  sem_match com conselho de reformulação, sondada vazia "aguarde",
  relato sem 'quantos').
- Pendente pós-build: e2e na stack (inventado → conselho de
  reformulação; `asshole pestilento` → relaxada k=3 recupera 1; controle
  → inalterado).

### 85.3 E2E na stack (2026-10-24, imagem build5)

Meio da validação os engines públicos caíram DE VERDADE
("Suspended: too many requests"/CAPTCHA em brave/duckduckgo/google cse/
wikipedia) — a bateria mesma consumiu o rate-limit. Resultado: os DOIS
galhos foram validados em produção por acaso, cada um às vezes:

- **NO_MATCH (engines vivos, termos inventados)**: 3 corridas
  (2,5–3,9 s total, busca 2,4–3,8 s com relaxação+sonda) →
  `motivo "os termos... não bateram"` + resposta "Reformule..." +
  `passos: motor_sonda="sem_match"`. Sem "aguarde".
- **SUSPENSÃO (engines caídos, 4 consultas, inclusive o controle)**:
  sonda vazia → `passos: motor_sonda="vazio"` + mensagem "aguarde"
  (correta: única recuperação real é esperar). A sonda separou as duas
  situações sozinha, determinística, sem LLM — exatamente o desenho.
- e2e dos casos B (relaxada recupera: `motor_relaxada` na passos) e D
  (relato sem 'quantos') pendente do cooldown dos engines; cobertos
  por 227 testes unitários.

---

## §86 — Bônus de autoridade no CE (caso 2) — PRE-MEDIDA OFFLINE ✅

### 86.1 Desenho

Knob já existia (`EPIDEMAI_DEEPSEARCH_BONUS_AUTORIDADE`, default 0.0,
`_ajusta_scores` somando o bônus ao logit do CE nos chunks de domínio
da whitelist §77). Medida offline (sem rede — engines em cooldown):
snapshot da §77 (`data/sweep/sonda_deepsearch.json` tem
`paginas[].chunks` completos) → 8 perguntas × 6 doses
(0/0.01/0.03/0.05/0.1/0.2 e depois 0/0.3/0.5/1.0/2.0/5.0), rerank +
empacotar idênticos à produção (`experiments/exp_bonus_ao_pre.py`).

### 86.2 Resultado (dose-resposta)

| dose | efeito na seleção |
|---|---|
| 0.01–1.0 | **0 mudanças** em 6/8 perguntas (CE governa com folga) |
| 1.0 | mpox aut 1→2 (única mudança discreta) |
| 2.0 | zika 2→3; oropouche troca hospitaloswaldocruz→gov.br |
| 5.0 | sarampo 1→2; chikungunya 0→1; h5n1/wolbachia NEM MUDAM |

### 86.3 Veredito provisório

**Knob morto em dose discreta.** Controvérsia case Q1 (NT gov.br fora do
contexto) NÃO é corrigida: em 2/3 das perguntas o demoted target nem
está no pool/CE perto o suficiente para o bônus alcançar — e para
mudar a seleção o bônus precisa ser ≥2 logit, dose que sobrescreve o
CE wholesale (risco "blog legítimo desbancado" vira realidade).
Custo/benefício negativo. Observação: pool da snapshot (9–19) é menor
que o de produção (25–40 pós-§83) — em produção a marge do CE é MAIOR,
logo doses necessárias seriam ainda maiores; não há "agulha suave"
escondida que a produção revelaria. A/B de produção com LLM só se o
usuário quiser provar a dose extrema (b=2.0) com payoff medido;
candidato 1 (orçamento 4600→9200) segue como o caminho com retorno
provável para o mesmo sintoma.

---

## §87 — Otimização Multi-Objetivo do Deepsearch: Granularidade (800 chars), Teto Fetch (7s) e Top-K (8) ✅ MEDIDO + IMPLEMENTADO (2026-10-24)

Atendendo à diretriz: *"Otimize ao máximo os elementos para obter melhor qualidade, acurácia, cobertura e baixa latência."*
Três intervenções com sinergia mútua, medidas empiricamente antes de codar (§65):

### 87.1 Medida do Teto de Timeout do Fetch (96 URLs da sonda)

- **Distribuição medida**: p50 = 0,58 s | p90 = 2,22 s | max = 20,17 s.
- **Teto 6s / 7s / 8s**: **79/79 páginas com sucesso** completaram em ≤ 6,0 s.
- **Zero (0) páginas úteis perdidas**. As que passavam de 7s eram servidores
  travados/zumbis que arrastavam a rodada de 3,5s para 20,5s.
- **Emenda**: `FETCH_TIMEOUT_S = 7.0` (era 20.0). Elimina até **13,5 s de latência**
  na pior cauda sem nenhum risco à cobertura.

### 87.2 Medida da Granularidade do Chunk (`LIMITE_CHUNK_WEB` 2300 → 800)

O limite de 2300 foi herdado por divisão ingênua (4600 / 2). Teste comparativo
nas 8 perguntas da sonda (§77):

| Métrica | Baseline (2300 chars) | Otimizado (800 chars) | Ganho |
|---|---|---|---|
| **Blocos no contexto** | 2,0 | **5,4** | **+170%** mais trechos |
| **Domínios distintos** | 2,0 | **3,8** | **quase o dobro** de diversidade |
| **Fontes autoridade** | 0,4 | **1,9** | **quase 5× mais** autoridade no contexto |
| **Critérios atendidos** | 93,8% | **100,0%** | Cobertura total |
| **Latência CE (pool=40)** | 2,06 s (até 10 s em comp.) | **0,75 s** (1,3 s em comp.) | **-63% a -85% de tempo no CE** |

- **Causa da queda de latência no CE**: atenção quadrática de Transformer
  $O(L^2)$ sobre ~180 tokens em vez de ~512 tokens (8× menos FLOPS de atenção).
- **Causa do ganho de qualidade/acurácia**: o CE anterior truncava chunks
  acima de 512 tokens (≈ 1500 chars), perdendo a cauda. Com 800 chars, o CE lê
  100% do chunk e pontua o fato direto, sem diluição por boilerplate.
- **Na pergunta complexa Q1 (vigilância de gestantes Oropouche)**:
  - Baseline (2300): 2 blocos (blogs/portal estadual), NT 135/2024 e OPAS ficaram de fora → recusa PARCIAL.
  - Otimizado (800): 6 blocos (gov.br, OPAS, saude.mg.gov.br, med.estrategia), todas as fontes oficiais no contexto, citações [Fonte 1, 2, 4, 5, 6] e guard 100% aprovado.

### 87.3 Configuração e Empacotamento

- `LIMITE_CHUNK_WEB = 800` em `src/epidemai/deepsearch.py`.
- `FETCH_TIMEOUT_S = 7.0` em `src/epidemai/deepsearch.py`.
- `deepsearch_top_contexto = 8` em `src/epidemai/config.py` (era 5; permite ao
  guloso empacotar até 6-8 blocos densos no orçamento de 4600 chars).
- **227 testes unitários verdes**. Contrato epistêmico, selos e guards 100% preservados.

### 84.2 Medidas pendentes que seguem (não iniciadas)

1. ~~top 12→8~~ **FECHADO PELO USUÁRIO: fica 12** (decisão, 2026-10-23,
   consistente com o veredito §83.3: top-8 não compra latência e
   recria o risco histórico).
2. Teto de timeout do fetch: distribuição de tempos por página para
   decidir (script preparado, rodada interrompida — pendente).
3. Retry no motor quando `resultados == 0`: medir taxa de recuperação
   num retry imediato antes de codar (§65).

## §82 — Latência do deepsearch: fetch paralelo ANTES de (não em vez de) reduzir o top ✅ IMPLEMENTADO + A/B FEITO (veredito no §83.3) — 2026-10-22

Pedido do usuário: *"reduzir de 12 para 8/6… 12 deixa latência alta"*.
O histórico pesava contra o topo; o custo REAL estava no fetch
sequencial. O A/B desta fatia revelou o bug §83 (registrado antes, por
leitura — a ordem §§83→82 segue o resultado).

### 82.1 A história pesa contra o top-8 (medida da sonda, §77)

- Rodada 2 (top-8): **2 recusas das 8** explicadas pela loteria do
  motor — o CDC/PAHO do H5N1 e a CNN com "24 casos" (sarampo) NÃO
  entraram no top-8 (doc §77: "a loteria do top-8 é real").
- Rodada 3 (top-12 + PDF): **8/8 critérios, 0 recusas**.
- Resumo: top-8/6 compra latência pagando com as páginas de fundo — o
  MESMO knob que já custou respostas na sonda (mesmo que a §80/§81
  amorteça parte: recusa com dado agora vira PARCIAL).

### 82.2 O custo real não é o topo: o fetch é SEQUENCIAL

- `coletar_fontes` uma a uma: 9–19 s típicos (12 páginas), 37–74 s nas
  rodadas ruins — o maior componente do tempo junto do LLM (10–13 s).
- **Emenda §82.1**: `ThreadPoolExecutor(6)` no `_monta_contexto`,
  ordem preservada, erro de página vira `skip` como antes (a função
  já engloba o erro dela em `skip`). Mesmas 12 páginas — risco
  ~zero de qualidade. Testes: **217 verdes**.
- Ganhos esperados: fetch ≈ tempo da página mais lenta no lugar da
  SOMA das páginas → de 9–19 s para ≈ 3–5 s (com 12 igualmente).

### 82.3 A/B em produção (§82): top 12 vs 8, ambos com fetch paralelo

- 8 perguntas da sonda (§77), produção `/pesquisar` (via/do container,
  `docker exec -e EPIDEMAI_DEEPSEARCH_TOP=…`), critérios reavaliados na
  MESMA regra da sonda (sem_acento+lower contém, OR, mínimo).
- Custo: ~4-8 min de LLM nas duas variantes → gasto COM alvo (§65): a
  decisão de corte no knob depende disso.
- Evidência a guardar: `data/sweep/ab_top_12_8.json`.
- Baseline de fetch do SEQUENCIAL (top-12) já existe: 5,7–9,1 s
  (mortalidade §80), 19,1 s (marcos §81), 37-74 s (péssimas rodadas).

---

## §88 — Fatia 2 (Fase 0): Contrato Tipado Consulta, Catálogo Semântico v0, 30 Perguntas-Ouro e Matriz do Roteador ✅ ESPECIFICADO + MEDIDO (2026-10-26)

Transição para a Fatia 2 (Agente de Dados Analíticos sobre SRAG). O chat agora integra
duas fontes epistêmicas com fronteira rigorosa: o RAG documental/web (protocolos e normas)
e o pipeline determinístico analítico (dados quantitativos de notificação).

### 88.1 Decisões Arquiteturais e Diretrizes Fixadas

1. **Leitura Direta da Base Local (2A)**:
   - Na subfatia 2A, a execução lê diretamente o snapshot SQLite (`srag_mossoro.db`),
     sem acoplamento HTTP síncrono com o SRAGBack.
   - O catálogo analítico de métricas é espelhado a partir das definições canônicas já
     codificadas e testadas no SRAGBack (`src/srag/data/references.py` e
     `src/srag/api/routers_core.py`), garantindo fonte única da verdade.
2. **Definição Canônica de Letalidade**:
   - Métrica primária oficial: óbitos sobre casos encerrados:
     $$\text{Letalidade} = \frac{\sum(\text{EVOLUCAO} = 2)}{\sum(\text{EVOLUCAO} \in \{1, 2\})} \times 100$$
   - Métrica alternativa (óbitos sobre total notificado) emitida no cartão analítico
     como contexto comparativo.
   - **Sem supressão arbitrária na consulta analítica**: por diretriz do usuário, a
     letalidade não sofre corte artificial de denominador em consultas analíticas,
     salvo se expressamente solicitado pelo usuário ou sob agregação espacial por
     bairro para privacidade ($k < 5$). Denominador zero é tratado deterministicamente
     via `NULLIF` (retorna 0 / nulo, sem divisão por zero).
3. **Veredito sobre Semantic Layers Externas (Malloy / Cube / BSL)**:
   - Malloy foi avaliado e descartado para o caminho crítico do assistente:
     compila apenas para SQL (incompatível com a etapa 2B de API tipada), exige binário
     nativo gRPC opaco (`malloy-service-linux-x64`) em pacote alpha Python desatualizado
     desde set/2024, e duplicaria regras que já existem em Python no SRAGBack.
   - Camada semântica implementada diretamente como Registry determinístico tipado
     (`src/epidemai/consulta.py`). O LLM **nunca escreve SQL** nem escolhe denominador;
     apenas preenche o contrato `Consulta`.

### 88.2 Contrato Tipado `Consulta` e Catálogo v0 (`src/epidemai/consulta.py`)

- **Métricas v0 mapeadas**:
  - `casos_notificados`: `COUNT(*)`
  - `casos_confirmados`: `COUNT(*)` com `CLASSI_FIN IN (1, 5)`
  - `obitos_totais`: `SUM(EVOLUCAO = 2)`
  - `internacoes_uti`: `SUM(UTI = 1)`
  - `hospitalizacoes_totais`: `SUM(HOSPITAL = 1)`
  - `suporte_ventilatorio`: `SUM(SUPORT_VEN IN (1, 2))`
  - `letalidade_encerrados`: $\text{óbitos} / \text{encerrados} \times 100$
  - `letalidade_notificados`: $\text{óbitos} / \text{notificados} \times 100$
  - `taxa_uti_hospitalizados`: $\text{UTI} / \text{hospitalizados} \times 100$
- **Dimensões**: `ano`, `mes`, `bairro`, `zona`, `sexo`, `classi_fin`.
- **Filtros**: anos, período (`de`/`ate`), bairros, classificação final etiológica,
  gravidade (`uti`, `internacao`, `ventilacao`), sintomas, sexo e faixas etárias
  normalizadas (menor de 2 anos via `TP_IDADE` / `NU_IDADE_N`, idosos 60+).
- **Compilador Determinístico**: gera SQL SQLite 100% parametrizado via `?`, blindado
  contra injeção de SQL e com validação estrita de catálogo.

### 88.3 As 30 Perguntas-Ouro Gabaritadas na Base Real (`data/perguntas_ouro_dados.json`)

Medição executada sobre o universo real de 2.445 notificações de Mossoró (2021 a 2026):

| Bloco | Perguntas | Foco Epistêmico | Status Validação |
|---|---|---|---|
| **Bloco 1 (P01–P10)** | Contagens Univariadas | Notificados (2.445), COVID (1.519), Flu (82), Óbitos (688), UTI (1.216), Hospitalizados (2.405), Ventilação (2.071), Sexo, Anos 2021 e 2024 | **10/10 OK** |
| **Bloco 2 (P11–P20)** | Séries Temporais e Comparações | Série anual 2021-2025, óbitos por ano, COVID em 2021 (1.206), Flu em 2022 (10), UTI 2021 (840), 1º sem/2021 (1.275), pico anual (2021), óbitos COVID 2021 (366), sazonalidade mensal 2023 (pico maio c/ 65), casos em 2026 (1) | **10/10 OK** |
| **Bloco 3 (P21–P25)** | Espacial e Demografia | Top 5 bairros (Santo Antônio 215, Abolições 215, Nova Betânia 134, Alto do Sumaré 134, Aeroporto 133), óbitos Santo Antônio (57), Urbana (2.357) vs Rural (82), menores de 2 anos (314) | **5/5 OK** |
| **Bloco 4 (P26–P30)** | Armadilhas de Denominador | Letalidade geral encerrados (29,15%) vs notificados (28,14%), letalidade COVID (32,53%), letalidade Flu (18,99%), letalidade UTI (43,09%), proporção UTI / internação (50,56%) | **5/5 OK** |

- **Taxa de acerto do compilador**: **30/30 (100%)** em `tests/test_consulta_dados.py`.

### 88.4 Matriz de Testes do Roteador Multimodal (`data/roteador_casos_teste.json` e `src/epidemai/roteador.py`)

Desenho de 20 casos de controle cobrindo 4 rotas de intenção:
1. `DADOS` (5 casos): Consultas quantitativas a números, taxas e rankings locais.
2. `DOCUMENTAL` (5 casos): Conceitos normativos, critérios diagnósticos e notas técnicas.
3. `HIBRIDO` (5 casos): Consultas que cruzam dados municipais com condutas profiláticas ou terapêuticas do Ministério da Saúde.
4. `FORA_DE_ESCOPO` (5 casos): Perguntas não correlatas à vigilância (clima, esportes, receitas, finanças).

- **Validação determinística**: **20/20 (100%)** em `tests/test_roteador.py`.

---

## §89 — Fatia 2 (Fase 0.1): Correções P0 Implementadas e Paridade 100% com o Painel ✅ (2026-10-26)

Implementação completa das correções P0 identificadas na revisão sistemática da Fatia 2
(`docs/PENDENCIAS.md`). O compilador determinístico e o roteador agora operam em
paridade estrita com o SRAGBack, com contrato Pydantic fail-closed e blindagem de escopo.

### 89.1 Itens P0 Implementados

1. **P0-1 (Semântica Temporal Epidemiológica)**:
   - Implementado cálculo vetorial de `ano_epi` e `semana_epi` via CTE SQLite sobre `DT_SIN_PRI`
     espelhando a função `epi_week_year` do SIVEP/SRAGBack (semana inicia no domingo e pertence ao
     ano da quarta-feira).
   - Casos em 2021: **1.496** (vs 1.497 em notificação); 2024: **163** (vs 169); 2026: **0** (snapshot
     encerra sintomas em 19/12/2025).
   - Mantida dimensão explícita `ano_notificacao` para perguntas de oportunidade/timeliness.

2. **P0-2 (Blindagem de Escopo no Roteador)**:
   - Extração explícita de `agravo` e `territorio` em `src/epidemai/roteador.py`.
   - Perguntas quantitativas sobre outros agravos (Dengue, Chikungunya, etc.) ou outras
     localidades (Brasil, Natal, etc.) são barradas (`FORA_DE_ESCOPO` com motivo explícito),
     impedindo que microdados locais de SRAG sejam emitidos para perguntas fora de escopo.
   - Dúvidas conceituais e metodológicas ("O que é letalidade?", "Como é calculada...")
     são direcionadas com prioridade para `DOCUMENTAL`, preservando o RAG normativo.
   - Matriz expandida: **20/20 nos casos de controle** e **10/10 no conjunto held-out**.

3. **P0-3 (Normalização Territorial e Privacidade k=5)**:
   - Implementada a lógica de `normalize_territory_labels`: não oficiais e `ZONA RURAL`
     unificados em `AREA RURAL DE MOSSORO` (133 casos); bairros oficiais com zona rural
     convertidos para `Urbana`.
   - Distribuição de zona com paridade exata com o painel: **Urbana 2.369 / Rural 70 / Não informado 6**.
   - Supressão territorial de privacidade $k=5$ aplicada em agregações por bairro, emitindo
     aviso `supressao_territorial`. Letalidade pontual sem supressão de número, apenas com
     aviso `denominador_pequeno` quando $n < 20$.

4. **P0-4 (Contrato Fail-Closed em Pydantic v2)**:
   - Migrado de dataclass para Pydantic com `extra="forbid"`.
   - Enums tipados para `MetricaID` e `DimensaoID`.
   - Validação de direção (`asc`/`desc` estritos) e campo de ordenação limitado às colunas do SELECT.
   - Validações cruzadas: proibição mútua de `anos_epi` com `periodo`; proibição de `classi_fin`
     conflitante com `casos_confirmados`.

5. **P0-5 (Resultado Estruturado, Guard e Proveniência)**:
   - Divisão por zero em taxas retorna `valor: null`, `motivo: "sem_casos_encerrados"` e
     selo `SEM_RESPOSTA`, eliminando o risco de reportar 0% falso.
   - Conexão SQLite em modo estritamente read-only (`mode=ro`, `PRAGMA query_only = ON`).
   - Proveniência completa injetada em `metadados`: hash SHA-256 do arquivo (`77b0de8e...`),
     `snapshot_ate` (2026-01-06), `snapshot_epi_ate` (2025-12-19), total de linhas (2.445)
     e versão do catálogo (`v0.1`).
   - Avisos automáticos de `periodo_incompleto` e `dados_desatualizados` (> 90 dias).

6. **P0-6 (Paridade de Constantes e Fonte Única)**:
   - Teste automatizado de paridade em `test_consulta_dados.py` verificando constantes
     contra as definições de `references.py` (`DEATH_OUTCOMES`, `CONFIRMED_CLASSI_FIN`, etc.).

### 89.2 Resultados da Suíte de Testes (100% Verde)

```text
tests/test_consulta_dados.py ...............                             [ 75%]
tests/test_roteador.py .....                                             [100%]
============================== 20 passed in 0.34s ==============================
```

- **30/30 perguntas-ouro gabaritadas** validadas contra o snapshot real com 100% de acurácia.
- **20/20 casos de controle do roteador** + testes de held-out contra misroutes aprovados.

---

## §90 — Fatia 2 (Fase 1): Integração do Agente de Dados no Chat (`/perguntar` e `/perguntar-stream`) ✅ (2026-10-26)

Integração completa do agente determinístico de dados analíticos aos endpoints de chat
do EpidemAI e ao frontend `SRAGFront`.

### 90.1 Implementação

1. **Módulo Analítico (`src/epidemai/analitico.py`)**:
   - `interpretar_pergunta_dados`: parser determinístico de intenções quantitativas (letalidade,
     séries temporais, top bairros, faixas etárias, internações em UTI, óbitos).
   - `formatar_cartao_analitico`: formatação executiva em Markdown contendo taxas, numeradores,
     denominadores, alternativa de notificados, tabelas estruturadas, avisos e proveniência (SHA-256 e data de corte).
   - `responder_analitico_stream`: gerador de eventos SSE (`inicio`, `delta`, `fim`, `latencia_total_s`).

2. **Interceptação no `src/epidemai/api.py`**:
   - `/perguntar` e `/perguntar-stream` chamam `avaliar_requisicao(req.mensagem)`.
   - Se a intenção for `DADOS` ou `FORA_DE_ESCOPO` analítico (ex: Dengue, Brasil, Natal), desvia
     para o fluxo analítico determinístico com selo `DADO`/`DADO_PARCIAL` ou recusa explícita.
   - Perguntas conceituais, clínicas e protocolos continuam no pipeline RAG documental inalterado (`DOCUMENTAL`).

3. **Frontend (`SRAGFront/src/pages/Chat.tsx`)**:
   - Adicionados chips visuais estilizados para `DADO` (verde esmeralda) e `DADO PARCIAL` (verde teal).

4. **Infraestrutura**:
   - Hardlink `data/srag_mossoro.db` conectado ao snapshot do SRAGBack.
   - `compose.yaml` com volume `./src:/srv/src` para live reload.
   - Latência medida no endpoint real: **10 ms (0,01 s)** para resposta completa com auditoria.

### 90.2 Verificação de Integração

```text
tests/test_api_analitico.py::test_perguntar_letalidade_acumulada_retorna_dado PASSED
tests/test_api_analitico.py::test_perguntar_stream_letalidade_em_mossoro PASSED
tests/test_api_analitico.py::test_recusa_escopo_dengue_na_2a PASSED
tests/test_api_analitico.py::test_recusa_escopo_brasil_na_2a PASSED
tests/test_api_analitico.py::test_pergunta_clinica_vai_para_rag_documental PASSED
========================= 5 passed in 0.25s =========================
```



---

## §91. Benchmark Comparativo: LiquidAI LFM3-1.7B vs Gemma-4-E2B (2026-10-31)

### 91.1 Motivação e Hipótese
Investigar se o modelo tri-híbrido **LiquidAI LFM3-1.7B** (convoluções curtas gated + sliding-window + atenção global) conseguiria reduzir a pegada de RAM e aumentar o throughput (tok/s) em CPU x86 (`i5-12450H`, 4 núcleos físicos via `taskset -c 0,2,4,6`), substituindo o **Gemma-4-E2B** no EpidemAI.

### 91.2 Resultados Medidos (Inferência Real no Corpus dos Guias)

1. **Variação de Janela no LFM3-1.7B Q4_K_M (`llama-server`, `--reasoning off`):**
   - **8k (8.192):** RAM pico 2.022 MB | TTFT 9,54 s | Decode 23,4 tok/s | Guard: 100% Aprovado
   - **16k (16.384):** RAM pico 2.130 MB | TTFT 9,75 s | Decode 23,8 tok/s | Guard: 100% Aprovado
   - **24k (24.576):** RAM pico 2.227 MB | TTFT 10,00 s | Decode 22,0 tok/s | Guard: 100% Aprovado
   - **32k (32.768):** RAM pico 2.337 MB | TTFT 10,18 s | Decode 20,4 tok/s | Guard: 100% Aprovado
   - *Conclusão de janela:* A arquitetura tri-híbrida escala a RAM linearmente de forma suave (+314 MB para 4× mais contexto), mas janelas > 8k aumentam o tempo total sem ganho para o RAG do EpidemAI.

2. **Comparativo Lado a Lado (Janela 4096, 4 threads, Prompt Real de ~1100 tokens):**
   - **Gemma-4-E2B (LiteRT-LM com MTP):**
     - RAM Pico de Inferência: **1.599 MB**
     - Prefill: **347,0 tok/s**
     - Decode: **32,6 tok/s** (taxa de acerto MTP: 29,1%)
     - Tempo Total (150 tokens): **5,48 s**
   - **LFM3-1.7B (llama.cpp nativo com `-fa 1`):**
     - RAM Pico de Inferência: **1.874 MB**
     - Prefill: **144,4 tok/s** (133,6 sem Flash Attention)
     - Decode: **28,5 tok/s**
     - Tempo Total (150 tokens): **7,91 s**
   - **LFM3-1.7B (LiteRT-LM oficial `LFM3-1.7B_mixed_int4_ekv4096.litertlm`):**
     - RAM Pico: **2.309 MB** | Prefill: **81,2 tok/s** | Decode: **16,8 tok/s** | Tempo Total: **12,83 s**
     - Sem suporte a MTP embutido (`RET_CHECK failure: embedding_lookup != nullptr`).

### 91.3 Veredito de Engenharia
- **Gemma-4-E2B permanece como o modelo oficial de produção:**
  1. O co-design vertical da Google (Gemma + LiteRT-LM + kernels XNNPACK AVX-VNNI + MTP embutido) entrega geração 2,43 s mais rápida por consulta e prefill 2,4× superior em CPU x86.
  2. O LFM3-1.7B é notável pelo tamanho compacto em disco (1,02 GB vs 2,59 GB), mas a ausência de speculative decoding nativo e a imaturidade de microkernels SIMD para convoluções 1D em compiladores abertos limitam seu throughput prático em CPU.
