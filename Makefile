# EpidemAI — serviço de RAG para vigilância epidemiológica
#
# Cadeia (quatro processos, nenhum acoplamento de código entre os repos):
#   LiteRT-LM  :8081  modelo local (gemma-4-E2B)
#   EpidemAI   :8002  este repo. Recupera, monta contexto, chama o LLM,
#                     roda o guard. É o dono da resposta.
#   SRAGBack   :8001  expõe POST /api/chat como proxy do EpidemAI
#   SRAGFront  :5174  consome a API. Nenhum ML no browser.
#
# `make` cobre as DUAS peças deste repo. O SRAGBack pertence a outro repo e
# não tem alvo aqui de propósito: subir o backend daqui reintroduziria o
# acoplamento que a revisão de 2026-10-15 desfez. `make subir` diz o comando
# exato; `make doctor` verifica se ele está no ar.
#
# O caminho rápido:
#   make subir     sobe LLM + serviço e ESPERA cada um ficar pronto
#   make doctor    diz o que falta na cadeia inteira
#   make parar     derruba os dois

PY        ?= uv run --locked --all-extras python
DOCS      ?= docs
DB        ?= data/epidemai.db
CACHE     ?= data/cache
# 4 núcleos físicos. A máquina tem 12 lógicos; usar os 8+ entrega
# THREADPOISONING (medição: 8 threads = 2,1 docs/s; 4 = 4,5 docs/s).
NUCLEOS   ?= 0,2,4,6
CPU       := taskset -c $(NUCLEOS)

HOST      ?= 127.0.0.1
PORT      ?= 8002
LOG       ?= /tmp/epidemai.log
LOG_LLM   ?= /tmp/epidemai-llm.log
# O modelo leva ~2 min para carregar; 240 s dá folga sem parecer travado.
ESPERA_LLM  ?= 240
ESPERA_SERV ?= 90
# O engine só carrega na 1ª inferência. AQUECER=0 pula o aquecimento.
ESPERA_AQUECER ?= 300
AQUECER        ?= 1
LLM_MODELO     ?= gemma-4-E2B-it.litertlm
# Perfis de tuning do server (um server por vez, nunca dois):
#   LLM_CONFIG=llm/perfis/maki.json     make llm   (agente de código, 8k)
#   LLM_CONFIG=llm/perfis/rag-leve.json make llm   (RAG puro, 4k, 4 threads)
# O default é o config.json canônico (8k/8 threads), que o Docker COPYa.
LLM_CONFIG     ?= llm/config.json

# src para o pacote; experiments para os scripts de medição (não entram no wheel)
export PYTHONPATH      := src:experiments
export EPIDEMAI_DOCS   := $(DOCS)
export EPIDEMAI_INDEX  := $(DB)
export EPIDEMAI_CACHE  := $(CACHE)

.PHONY: help subir parar reiniciar serve serve-parar llm llm-parar \
        indexar embeddings avaliar avaliar-evidencia benchmark-estagios sweep \
        benchmark doctor instalar limpar-cache limpar-legado status dev-chat chat chat-parar \
        test-fast test-all build lint format-check type-check audit arquitetura complexidade profile-memory export-openvino \
        verificar-testes

# ---------- caminho rápido ----------
subir:  ## sobe LLM e serviço e espera os dois ficarem prontos
	@$(MAKE) --no-print-directory llm
	@$(MAKE) --no-print-directory serve
	@echo
	@echo "  EpidemAI no ar. Falta o backend (outro repo):"
	@echo "    cd ../PET-SRAG/SRAGBack && PYTHONPATH=src .venv/bin/python -m uvicorn srag.api.main:app --port 8001"
	@echo "  Depois:  make doctor"

parar:  ## derruba o serviço, o LLM e o chat frontend
	@$(MAKE) --no-print-directory serve-parar
	@$(MAKE) --no-print-directory llm-parar
	@$(MAKE) --no-print-directory chat-parar

reiniciar: parar  ## derruba e sobe de novo
	@sleep 2
	@$(MAKE) --no-print-directory subir

status:  ## mostra o que está no ar agora
	@for p in "8081 LiteRT-LM" "8002 EpidemAI" "8001 SRAGBack" "5174 SRAGFront"; do \
	  set -- $$p; \
	  if ss -lnt 2>/dev/null | grep -q ":$$1 "; then echo "  ok     :$$1 $$2"; \
	  else echo "  fora   :$$1 $$2"; fi; \
	done

# ---------- serviço ----------
serve:  ## sobe a API do RAG (:8002) e espera o /health
	@if ss -lnt 2>/dev/null | grep -q ":$(PORT) "; then \
	  echo "  EpidemAI já no ar (:$(PORT)) — não subi segundo"; \
	else \
	  $(CPU) nohup $(PY) -m uvicorn epidemai.api:app \
	    --host $(HOST) --port $(PORT) --log-level info > $(LOG) 2>&1 & \
	  bash scripts/esperar.sh http://$(HOST):$(PORT)/health $(ESPERA_SERV) EpidemAI \
	    || { echo "  veja: tail -20 $(LOG)"; exit 1; }; \
	fi

serve-parar:  ## derruba a API do RAG
	@pids=$$(pgrep -f "uvicorn epidema[i].api:app" 2>/dev/null); \
	for p in $$pids; do kill $$p 2>/dev/null; done; \
	for p in $$pids; do \
	  for i in $$(seq 1 20); do kill -0 $$p 2>/dev/null || break; sleep 0.5; done; \
	  kill -9 $$p 2>/dev/null || true; \
	done; \
	echo "  EpidemAI parado"

# ---------- modelo ----------
llm:  ## sobe o LiteRT-LM (:8081), espera o /v1/models e aquece o engine
	@echo "  LiteRT-LM: perfil em uso: $(LLM_CONFIG)"
	@if ss -lnt 2>/dev/null | grep -q ':8081'; then \
	  echo "  LiteRT-LM já no ar (:8081) — não subi segundo"; \
	else \
	  $(CPU) env GGML_VK_VISIBLE_DEVICES=-1 TMPDIR=$(HOME)/.litert-lm \
	    nohup $(HOME)/.litert-lm/lrt/bin/litert-lm --config $(LLM_CONFIG) serve --port 8081 \
	    > $(LOG_LLM) 2>&1 & \
	  bash scripts/esperar.sh http://127.0.0.1:8081/v1/models $(ESPERA_LLM) LiteRT-LM \
	    || { echo "  veja: tail -20 $(LOG_LLM)"; exit 1; }; \
	fi
	@# /v1/models NÃO prova que o modelo está carregado: o engine do
	@# LiteRT-LM inicializa "upon the arrival of the first incoming inference
	@# request" (docstring de get_or_initialize_server_engine). Sem este
	@# aquecimento, a primeira pergunta do usuário paga a carga. Medido:
	@# ~3 s com os pesos no page cache do SO; ~2 min com o cache frio.
	@if [ "$(AQUECER)" = "1" ]; then \
	  printf "  LiteRT-LM: aquecendo o engine (primeira inferência) "; \
	  t0=$$(date +%s); \
	  if curl -s -f --max-time $(ESPERA_AQUECER) http://127.0.0.1:8081/v1/chat/completions \
	       -H 'Content-Type: application/json' \
	       -d '{"model":"$(LLM_MODELO)","messages":[{"role":"user","content":"ok"}],"max_tokens":1}' \
	       -o /dev/null; then \
	    echo "pronto em $$(( $$(date +%s) - t0 ))s"; \
	  else \
	    echo "FALHOU em $$(( $$(date +%s) - t0 ))s — o engine não sobe"; exit 1; \
	  fi; \
	fi

llm-parar:  ## derruba o servidor do LLM
	@pids=$$(pgrep -f "litert-[l]m" 2>/dev/null; pgrep -f "wrapper_[l]itert" 2>/dev/null); \
	for p in $$pids; do kill $$p 2>/dev/null; done; \
	for p in $$pids; do \
	  for i in $$(seq 1 40); do kill -0 $$p 2>/dev/null || break; sleep 0.5; done; \
	  kill -9 $$p 2>/dev/null || true; \
	done; \
	echo "  LiteRT-LM/wrapper parado"

# ---------- indexação ----------
indexar:  ## constrói candidato, valida, benchmarka e publica atomicamente
	@$(CPU) $(PY) experiments/publicar_indice.py --docs $(DOCS) --db $(DB) \
	  --gabarito data/perguntas_dominio_v2.json --cache $(CACHE)

indexar-candidato:  ## constrói candidato isolado (exige CANDIDATO)
	@test -n "$(CANDIDATO)" || (echo "  defina CANDIDATO no diretório do índice"; exit 1)
	@$(CPU) $(PY) -m epidemai.rag.indexacao.indexar build --docs $(DOCS) --output "$(CANDIDATO)"

validar-indice:  ## valida o candidato (exige CANDIDATO)
	@test -n "$(CANDIDATO)" || (echo "  defina CANDIDATO"; exit 1)
	@$(PY) -m epidemai.rag.indexacao.indexar validate --db "$(CANDIDATO)"

publicar-indice:  ## primitva manual: só após benchmark e gates aprovados
	@test -n "$(CANDIDATO)" || (echo "  defina CANDIDATO"; exit 1)
	@$(PY) -m epidemai.rag.indexacao.indexar publish --candidate "$(CANDIDATO)" --db "$(DB)"

embeddings:  ## pré-computa os embeddings do corpus (247 s; 909 s antes do fix)
	@$(CPU) $(PY) -c "from epidemai import Retriever; \
	                   r = Retriever(carregar_modelo=False); \
	                   r.carregar_embeddings(); print('  corpus', r._V.shape)"

instalar:  ## sincroniza o ambiente gerenciado pelo projeto
	@uv sync --locked --all-extras

test-fast:  ## roda testes rápidos (sem modelos pesados nem rede)
	@$(PY) -m pytest -m "not slow and not integration"

test-all:  ## roda suíte completa de testes
	@$(PY) -m pytest

build:  ## constrói pacote wheel e sdist
	@uv build

lint:  ## regras iniciais de alto sinal em todo o repositório
	@uv run --locked --all-extras ruff check src tests experiments --select E9,F63,F7,F82,F401,F811,F841

format-check:  ## verifica formatação no escopo incremental documentado
	@uv run --locked --all-extras ruff format --check tests/test_llm_tipagem_regressao.py

type-check:  ## tipagem incremental dos contratos; imports externos ignorados
	@uv run --locked --all-extras mypy --follow-imports=skip --ignore-missing-imports \
	  src/epidemai/config.py src/epidemai/guard.py src/epidemai/context.py \
	  src/epidemai/telemetria.py src/epidemai/index_contract.py \
	  src/epidemai/compat.py src/epidemai/reranker.py \
	  src/epidemai/core/config.py src/epidemai/core/telemetria.py \
	  src/epidemai/core/contratos.py src/epidemai/nlu/contratos.py \
	  src/epidemai/rag/contratos.py src/epidemai/consultas/contratos.py \
	  src/epidemai/aplicacao/contratos.py \
	  src/epidemai/rag/contrato_indice.py src/epidemai/rag/recuperacao/compat.py \
	  src/epidemai/rag/recuperacao/reranker.py src/epidemai/rag/geracao/guard.py \
	  src/epidemai/rag/geracao/contexto.py \
	  src/epidemai/consultas/catalogo.py src/epidemai/consultas/orquestrador.py \
	  src/epidemai/aplicacao/orquestrador_chat.py src/epidemai/aplicacao/container.py

audit:  ## audita vulnerabilidades em dependências
	@uv run --locked --all-extras pip-audit

arquitetura:  ## verifica conformidade do grafo de imports (DAG sem ciclos)
	@uv run --locked --all-extras lint-imports

complexidade:  ## verifica complexidade ciclomática em src/epidemai (bloqueante)
	@uv run --locked --all-extras xenon --max-absolute C --max-modules C --max-average B src/epidemai

verificar-testes:  ## garante que nenhuma assercao existente foi enfraquecida
	@uv run --locked --all-extras pytest tests/test_integridade_suite.py -v

# ---------- avaliação (scripts em experiments/, fora do wheel) ----------
AVALIAR_VARIANTES ?= default
AVALIAR_SAIDA ?= data/sweep/avaliacao_atual.json
avaliar:  ## métricas no caminho real em processo isolado
	@$(CPU) $(PY) experiments/avaliar.py --db "$(DB)" \
	  --compare "$(AVALIAR_VARIANTES)" --saida "$(AVALIAR_SAIDA)"

AVALIAR_EVIDENCIA_SAIDA ?= data/sweep/avaliacao_evidencia.json
avaliar-evidencia:  ## evidência por span + rubrica de respostas (conjunto de desenvolvimento)
	@$(CPU) $(PY) experiments/avaliar_evidencia.py --db "$(DB)" \
	  --saida "$(AVALIAR_EVIDENCIA_SAIDA)"

BENCH_ESTAGIOS_SAIDA ?= data/sweep/benchmark_estagios.json
benchmark-estagios:  ## p50/p95 por estágio, throughput e RSS em 1/2/4 processos
	@$(CPU) $(PY) experiments/benchmark_estagios.py --db "$(DB)" \
	  --gabarito data/perguntas_dominio_v2.json \
	  --concorrencia 1,2,4 --saida "$(BENCH_ESTAGIOS_SAIDA)"

profile-memory:  ## executa profiling de memória com memray
	@uv run --locked --extra profile memray run --native --follow-fork -o data/sweep/memray.bin experiments/benchmark_estagios.py --worker --db "$(DB)" --gabarito data/perguntas_dominio_v2.json --cache "$(CACHE)" --limite 5 --saida data/sweep/memray-worker.json
	@uv run --locked --extra profile memray summary data/sweep/memray.bin

export-openvino:  ## exporta INT8 em ambiente uv isolado (exige OUTPUT vazio)
	@test -n "$(OUTPUT)" || (echo "  defina OUTPUT como diretório vazio"; exit 1)
	@uv run --project tools/openvino-export --locked python src/epidemai/rag/recuperacao/openvino_export.py --db "$(DB)" --gabarito data/perguntas_dominio_v2.json --output "$(OUTPUT)"

sweep:  ## mede o tamanho ideal de chunk (150/250/350/450/600 palavras)
	@echo "  cuidado: reindexa 5 vezes e re-embute cada uma (~20 min total)"
	@$(CPU) $(PY) experiments/exp_chunk.py

benchmark:  ## roda os experimentos abertos (rerankers, MonoPTT5)
	@$(CPU) $(PY) experiments/exp_rerank.py

limpar-cache:  ## apaga os embeddings em cache (recalcula do zero)
	@rm -f $(CACHE)/emb_*.npy && echo "  cache limpo"

limpar-legado:  ## remove artefatos locais nao versionados (exige CONFIRMAR=1)
	@test "$(CONFIRMAR)" = "1" || { echo "  nada removido. Rode: make limpar-legado CONFIRMAR=1"; exit 1; }
	@rm -f *.blob data/epidemai_v4_backup.db data/pool.json data/perguntas_v2_gabarito.json data/wrapper_meta.jsonl data/sweep/idx_*.db
	@rm -rf data/sweep/cache .superpowers
	@find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache .mypy_cache .ruff_cache .hypothesis
	@echo "  legado local removido"

# ---------- interface / chat standalone ----------
dev-chat: chat  ## atalho para 'make chat'

chat:  ## inicia o SRAGFront no modo Chat Standalone (:5174/assistente)
	@bash tools/dev_chat_ui.sh

chat-parar:  ## derruba o processo do Chat Standalone (Vite na porta 5174)
	@pids=$$(pgrep -f "[v]ite.*chat" 2>/dev/null || true); \
	pids_port=$$(fuser 5174/tcp 2>/dev/null || lsof -ti:5174 2>/dev/null || true); \
	todos=$$(echo "$$pids $$pids_port" | tr ' ' '\n' | sort -u | grep -v '^$$' || true); \
	for p in $$todos; do kill $$p 2>/dev/null || true; done; \
	for p in $$todos; do \
	  for i in $$(seq 1 10); do kill -0 $$p 2>/dev/null || break; sleep 0.2; done; \
	  kill -9 $$p 2>/dev/null || true; \
	done; \
	echo "  Chat/Vite parado"

# ---------- diagnóstico ----------
doctor:  ## verifica a cadeia inteira e diz o que falta
	@bash scripts/doctor.sh

help:  ## lista os alvos
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
