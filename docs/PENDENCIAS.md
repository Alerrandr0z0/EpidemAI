# Coisas measurement pendentes (2026-10-15)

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

## §25 — BM25 de verdade  ⏳ NÃO FEITO

Hoje "BM25" é FTS5 com termos unidos por OR e **sem stemming**. Não casa
"notificação" com "notificado". Não é BM25 em sentido nenhum — o número
medido (52,6% @5) é o do FTS5-OR, não o da técnica.

Literatura 2026 medindo BM25 **ganhando** de dense forte em domínio
institucional: T2-RAGBench (arXiv 2604.01733) BM25 0,644 vs text-embedding-3-large
0,587; JUÁ (arXiv 2604.06098) BM25 melhor first-stage em JurisTCU.

Ação: `bm25s` ou `rank_bm25` + stemmer português (Snowball PT), reindexar o
FTS ou trocar de backend, remapear o gabarito, reavaliar o híbrido.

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

Medido em文献 (não no nosso corpus):
- `granite-embedding-97m-multilingual-r2` — melhor encaixe estrutural
  (menor, 32K ctx, ModernBERT, ONNX/INT8) mas **perde para o bekko** no único
  número de PT disponível (MNanoBEIR-pt 0,522 vs 0,558)
- `embeddinggemma-300m` — melhor em PT nativo (0,599) mas 4,3× mais CPU e
  MTEB-Medical 51,2, o ponto fraco num corpus de guias epidemiológicos
- moBERTo / NorBERTo / BERTomelo / Albertina — todos MLM, sem treino
  contrastivo para retrieval. MTEB-BR mede essa classe em 0,258 contra 0,517.

**Conclusão: bekko fica.** Se um dia um modelo ganhar no nosso gabarito v2,
troca-se com métrica, não com ranking de leaderboard.