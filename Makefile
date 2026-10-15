# EpidemAI — infraestrutura de RAG para vigilância epidemiológica
#
# Divisão de responsabilidade (decidida 2026-10-15):
#   EpidemAI ......... este repo. Indexação, recuperação, avaliação.
#   SRAGBack ......... expõe POST /api/chat. Casca fina importando esta lib.
#   SRAGFront ........ consome a API. Nenhum ML no browser.
#
# O LLM NÃO é responsabilidade desta lib. Ele roda separado (LiteRT-LM em
# 8081) e o backend fala HTTP com ele. `make doctor` verifica a cadeia toda.

PY        := ~/rvenv/bin/python
DOCS      ?= docs
DB        ?= data/epidemai.db
CACHE     ?= data/cache
# 4 núcleos físicos. A máquina tem 12 lógicos; usar os 8+ entrega
# THREADPOISONING (medição: 8 threads = 2,1 docs/s; 4 = 4,5 docs/s).
NUCLEOS   ?= 0,2,4,6
CPU       := taskset -c $(NUCLEOS)

export PYTHONPATH      := src
export EPIDEMAI_DOCS   := $(DOCS)
export EPIDEMAI_INDEX  := $(DB)
export EPIDEMAI_CACHE  := $(CACHE)

.PHONY: help indexar embeddings avaliar sweep doctor stop limpar-cache \
        llm llm-instalar llm-parar benchmark

llm:  ## sobe o LiteRT-LM com o gemma-4-E2B (:8081, ~2 min de carga)
	@$(CPU) env GGML_VK_VISIBLE_DEVICES=-1 TMPDIR=$(CURDIR)/llm \
	  nohup ./llm/lrt/bin/litert-lm --config llm/config.json \
	  serve --port 8081 > /tmp/epidemai-llm.log 2>&1 & \
	  echo "  LLM subindo (Espere ~2 min). Log: /tmp/epidemai-llm.log"

llm-parar:  ## derruba o servidor do LLM
	@pgrep -f "litert-[l]m" | while read p; do kill $$p 2>/dev/null; done; \
	  echo "  LLM parado"

llm-instalar:  ## instala a lib no venv do SRAGBack (modo editável)
	@uv pip install --python ~/rvenv/bin/python -q -e . && echo "  ok"

help:  ## lista os alvos
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

indexar:  ## reindexa os PDFs e roda o gate (aborta se algo sujar)
	@$(PY) $(CPU) -m epidemai.indexar --docs $(DOCS) --db $(DB)

embeddings:  ## pré-computa os embeddings do corpus (247 s; 909 s antes do fix)
	@$(PY) $(CPU) -c "from epidemai import Retriever; \
	                   r = Retriever(carregar_modelo=False); \
	                   r.carregar_embeddings(); print('  corpus', r._V.shape)"

avaliar:  ## recall@k no gabarito verificado
	@$(PY) $(CPU) -c "import sys; from pathlib import Path; \
	                   from epidemai.avaliar import run; \
	                   run(Path('data/perguntas_dominio_v2.json'), \
	                       Path('$(DB)'), Path('$(CACHE)'))"

sweep:  ## mede o tamanho ideal de chunk (150/250/350/450/600 palavras)
	@echo "  cuidado: reindexa 5 vezes e re-embute cada uma (~20 min total)"
	@$(PY) $(CPU) -m epidemai.exp_chunk

doctor:  ## verifica a cadeia inteira e diz o que falta
	@bash scripts/doctor.sh

benchmark:  ## roda os experimentos abertos (rerankers, MonoPTT5)
	@$(PY) $(CPU) -m epidemai.exp_rerank

limpar-cache:  ## apaga os embeddings em cache (recalcula do zero)
	@rm -f $(CACHE)/emb_*.npy && echo "  cache limpo"

stop:  ## derruba o servidor do LLM se estiver rodando
	@pkill -f "lrt/bin/litert-lm" 2>/dev/null && echo "  LLM parado" || echo "  LLM não estava no ar"