# Design: Otimização de Pool e Batch do Reranker

**Data:** 2026-11-02  
**Tamanho:** Pequena mudança (ajuste de parâmetros e configurações em `src/epidemai/`).

---

## 1. Intenção e Justificativa

O estágio de *Cross-Encoder* responde pelo maior gargalo de tempo na recuperação. Atualmente, `top_k_pool = 0` faz a fusão RRF enviar todos os candidatos encontrados (até 34) para o reranker pontuar em lotes fixos de 8 (`batch_size=8`). Mapeamos que 100% dos chunks ouro presentes no pool aparecem até a 17ª posição. Cortar o pool em 20 candidatos e inferir em lote único elimina ~40% das avaliações desnecessárias, reduzindo o tempo de resposta em ~34% (de ~1.380 ms para ~911 ms) sem perder nenhuma pergunta ou evidência ouro.

---

## 2. Metas, Não-Metas e Restrições

- **Metas:**
  - Reduzir a latência do pipeline em pelo menos 30% em p50.
  - Manter 100% dos acertos nos 19 casos ativos: Success@3 (89,5%), Success@5 (94,7%) e Contexto Ouro (84,2%).
  - Tornar o tamanho do lote de rerank configurável via `Settings.rerank_batch` (default 20), eliminando o literal hardcoded `8`.
  - Definir `Settings.top_k_pool = 20` como padrão de produção.
- **Não-Metas:**
  - Não reduzir `rerank_max_length` (mantido em 512 após comprovação de que 38,8% dos pares ouro têm mais de 384 tokens).
  - Não alterar a lógica de scoring RRF ou os pesos de autoridade.
- **Restrições:**
  - Preservar integridade de todos os 634 testes existentes.
  - Zero alteração no contrato de dados HTTP / `SearchHit`.

---

## 3. Abordagens Consideradas

1. **Abordagem 1 (Escolhida): Corte fixo calibrado (`top_k_pool = 20`) + lote único (`batch_size = 20`)**
   - *Por que foi escolhida:* Máxima estabilidade e determinismo; reduz a latência em ~34% com zero risco de cortar candidatos ouro intermediários.
2. **Abordagem 2 (Descartada): Corte dinâmico por score threshold da fusão**
   - *Por que foi descartada:* Em distribuições de score achatadas, pode descartar chunks ouro inesperadamente ou permitir inchaço do pool sem previsibilidade de latência.

---

## 4. Mudanças Planejadas

- `src/epidemai/config.py`:
  - `top_k_pool`: default alterado de `0` para `20`.
  - Adição de `rerank_batch: int = _int("EPIDEMAI_RERANK_BATCH", 20)` com validação para garantir valor positivo.
- `src/epidemai/retrieval.py`:
  - Método `_pontuar()` passa a usar `batch_size=self.cfg.rerank_batch`.
- `tests/`:
  - Testes unitários para a validação de `rerank_batch`.
  - Verificação de que o corte do pool e o batch são respeitados no fluxo de recuperação.
