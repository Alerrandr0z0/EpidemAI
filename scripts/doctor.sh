#!/usr/bin/env bash
# doctor.sh — verifica a cadeia inteira e diz o que falta
#
# Existe porque a integração envolve 4 processos em 3 repositórios,
# e cada etapa pode falhar isoladamente. Um "não funciona" do usuário não
# informa qual elo quebrou.

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_ENV="${PY_ENV:-$RAIZ/.venv/bin/python}"
if [ ! -x "$PY_ENV" ]; then
  PY_ENV="uv run --locked --all-extras python"
fi
LLM_MODELO="${LLM_MODELO:-Qwen3.5-0.8B-Q4_K_M.gguf}"
LLM_GGUF="${LLM_GGUF:-$HOME/.local/share/epidemai/models/$LLM_MODELO}"

cd "$RAIZ" || exit 1

falha=0
verde() { printf "  \033[32mok\033[0m     %s\n" "$1"; }
verm()  { printf "  \033[31mFALTA\033[0m  %s\n" "$1"; }
aviso() { printf "  \033[33maviso\033[0m   %s\n" "$1"; }

echo
echo "  EpidemAI — diagnóstico da cadeia"
echo "  ────────────────────────────────────────────────────────────"
echo "  gwenedeg/llama:8081 → EpidemAI:8002 → SRAGBack:8001 → SRAGFront:5174"
echo

# 1. ambiente Python gerenciado pelo uv
if $PY_ENV -c "import openvino, epidemai" 2>/dev/null; then
  ver=$($PY_ENV -c "import epidemai, openvino; print(f'epidemai v{epidemai.__version__} | openvino {openvino.__version__}')" 2>/dev/null)
  verde "ambiente Python uv ($ver)"
else
  verm "ambiente Python incompleto — rode: make instalar"
  falha=$((falha+1))
fi

# 2. dependências da API
faltam=$($PY_ENV -c "
import importlib.util as u
print(' '.join(m for m in ('fastapi','uvicorn','httpx','openvino','safetensors') if not u.find_spec(m)))" 2>/dev/null)
[ -z "$faltam" ] && verde "fastapi + uvicorn + httpx + openvino + safetensors presentes" \
                 || { verm "faltam no venv: $faltam — rode: make instalar"; falha=$((falha+1)); }

# 3. índice
if [ -f data/epidemai.db ]; then
  n=$($PY_ENV -c "
import sqlite3;print(sqlite3.connect('data/epidemai.db').execute('SELECT COUNT(*) FROM chunks').fetchone()[0])" 2>/dev/null)
  com_cap=$($PY_ENV -c "
import sqlite3;c=sqlite3.connect('data/epidemai.db')
print(c.execute(\"SELECT COUNT(*) FROM chunks WHERE contexto LIKE '% | %' OR contexto LIKE '% > %'\").fetchone()[0])" 2>/dev/null)
  pct=$(( 100 * com_cap / (n > 0 ? n : 1) ))
  if [ "$pct" -lt 70 ]; then
    verm "só ${pct}% dos chunks com capítulo no contexto (índice de $n)"
    falha=$((falha+1))
  else
    verde "índice com $n chunks, ${pct}% com capítulo"
  fi
else
  verm "sem índice — rode: make indexar"
  falha=$((falha+1))
fi

# 4. embeddings em cache
npy=$(ls data/cache/emb_*.npy 2>/dev/null | wc -l)
[ "$npy" -gt 0 ] && verde "$npy cache(s) de embeddings" \
                || aviso "sem cache de embeddings — o 1º /perguntar paga o encode inicial"

# 5. modelos OpenVINO INT8 locais
if [ -f data/models/colibri-32k-ov-int8/openvino_model_int8.xml ]; then
  verde "embedding OpenVINO INT8 (colibri-32k-ov-int8)"
elif [ -f data/models/bekko-ov-trim64k-int8/bekko_int8.xml ]; then
  verde "embedding OpenVINO INT8 (bekko-ov-trim64k-int8)"
else
  aviso "embedding OpenVINO INT8 ausente (fallback PyTorch)"
fi
[ -f data/models/mMiniLM-L6-v2-pt-v2-ov-trim64k-int8/openvino_model_int8.xml ] \
  && verde "reranker OpenVINO INT8 (mMiniLM-L6-v2-pt-v2-ov-trim64k-int8)" \
  || aviso "reranker OpenVINO INT8 trim64k ausente"
[ -f data/models/gliner2-ov-int8/gliner2_encoder_int8.xml ] \
  && verde "planejador OpenVINO INT8 (gliner2-ov-int8)" \
  || aviso "planejador GLiNER2 OpenVINO INT8 ausente"
if [ -f data/models/nlu-caminho-b-v7/openvino_int8/norberto_encoder_int8.xml ]; then
  verde "NLU OpenVINO INT8 (nlu-caminho-b-v7)"
elif [ -f data/models/nlu-caminho-b-v6/openvino_int8/norberto_encoder_int8.xml ]; then
  verde "NLU OpenVINO INT8 (nlu-caminho-b-v6)"
else
  aviso "NLU OpenVINO INT8 v6/v7 ausente"
fi

# 6. LLM (gwenedeg --repack padrão + llama-server fallback + GGUF Qwen3.5-0.8B)
if [ -f "$LLM_GGUF" ]; then
  verde "modelo LLM GGUF presente ($LLM_GGUF)"
else
  verm "modelo LLM ausente em $LLM_GGUF"
  falha=$((falha+1))
fi
if [ -x "$HOME/.local/bin/gwenedeg" ] || command -v gwenedeg >/dev/null 2>&1; then
  verde "binário gwenedeg presente ($(command -v gwenedeg 2>/dev/null || echo "$HOME/.local/bin/gwenedeg"))"
else
  aviso "binário gwenedeg não encontrado no host (ok se usar Docker jeko/gwenedeg)"
fi
if command -v llama-server >/dev/null 2>&1; then
  verde "fallback llama-server presente ($(command -v llama-server))"
else
  aviso "fallback llama-server não encontrado no host (ok se usar Docker)"
fi
if ss -lnt 2>/dev/null | grep -q ':8081 '; then
  verde "servidor LLM no ar (:8081)"
else
  aviso "LLM fora do ar (:8081) — o /perguntar vai dar 502. Suba com: make llm ou docker compose up -d"
fi

# 7. o serviço (esta peça)
if st=$(curl --noproxy '*' -s --max-time 10 http://127.0.0.1:8002/status 2>/dev/null) && [ -n "$st" ]; then
  verde "EpidemAI no ar (:8002) → $st"
else
  verm "EpidemAI fora do ar (:8002) — suba com: make serve ou docker compose up -d"
  falha=$((falha+1))
fi

if [ "${DOCTOR_CONSUMIDORES:-0}" = "1" ]; then
# 8. consumidor externo (opt-in)
if curl --noproxy '*' -s -o /dev/null --max-time 5 http://127.0.0.1:8001/api/chat/status 2>/dev/null; then
  st=$(curl --noproxy '*' -s --max-time 5 http://127.0.0.1:8001/api/chat/status)
  verde "Consumidor no ar (:8001) → $st"
elif curl --noproxy '*' -s -o /dev/null --max-time 5 http://127.0.0.1:8001/chat/status 2>/dev/null; then
  st=$(curl --noproxy '*' -s --max-time 5 http://127.0.0.1:8001/chat/status)
  verde "Consumidor no ar (:8001) → $st"
else
  aviso "Consumidor fora do ar (:8001)"
fi

if [ -n "${SRAGBACK:-}" ] && [ -d "$SRAGBACK/src" ]; then
  if grep -rqE "^\s*(from|import)\s+epidemai" "$SRAGBACK/src" 2>/dev/null; then
    verm "SRAGBack importa 'epidemai' — acoplamento reintroduzido. Deve falar HTTP."
    falha=$((falha+1))
  else
    verde "SRAGBack não importa epidemai (desacoplado por HTTP)"
  fi
fi

if curl --noproxy '*' -s -o /dev/null --max-time 5 http://127.0.0.1:5174/assistente 2>/dev/null; then
  verde "Frontend no ar (:5174) → http://localhost:5174/assistente"
else
  aviso "Frontend fora do ar (:5174)"
fi
fi

echo "  ────────────────────────────────────────────────────────────"
if [ "$falha" -gt 0 ]; then
  echo "  $falha item(ns) bloqueiam o uso. Veja acima."
else
  echo "  cadeia completa."
fi
echo
