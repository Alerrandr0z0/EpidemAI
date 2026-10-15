#!/usr/bin/env bash
# doctor.sh — verifica a cadeia inteira e diz o que falta
#
# Existe porque a integração envolve 4 processos em 3 repositórios e 2 venvs,
# e cada etapa pode falhar isoladamente. Um "não funciona" do usuário não
# informa qual elo quebrou.

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAIZ" || exit 1

ok=0; falha=0
verde() { printf "  \033[32mok\033[0m    %s\n" "$1"; }
verm()  { printf "  \033[31mFALTA\033[0m %s\n" "$1"; }
aviso() { printf "  \033[33maviso\033[0m  %s\n" "$1"; }

echo
echo "  EpidemAI — diagnóstico da cadeia"
echo "  ────────────────────────────────────────────────────────────"

# 1. venv
if ~/rvenv/bin/python -c "import torch" 2>/dev/null; then
  verde "venv ~/rvenv com torch ($(~/rvenv/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null))"
else
  verm "venv ~/rvenv sem torch — é onde roda a lib"
  falha=$((falha+1))
fi

# 2. lib importável de fora do repo (o SRAGBack precisa)
if ~/rvenv/bin/python -c "import epidemai" 2>/dev/null; then
  verde "lib epidemai instalável (import ok)"
else
  aviso "lib epidemai NÃO instalada fora do repo — rode: make llm-instalar"
  falha=$((falha+1))
fi

# 3. índice
if [ -f data/epidemai.db ]; then
  n=$(~/rvenv/bin/python -c "
import sqlite3;print(sqlite3.connect('data/epidemai.db').execute('SELECT COUNT(*) FROM chunks').fetchone()[0])" 2>/dev/null)
  verde "índice com $n chunks"
  com_cap=$(~/rvenv/bin/python -c "
import sqlite3;c=sqlite3.connect('data/epidemai.db')
print(c.execute(\"SELECT COUNT(*) FROM chunks WHERE LENGTH(contexto)-LENGTH(REPLACE(contexto,' > ',''))>=1\").fetchone()[0])" 2>/dev/null)
  pct=$(( 100 * com_cap / (n > 0 ? n : 1) ))
  [ "$pct" -lt 70 ] && verm "só ${pct}% dos chunks com capítulo no contexto" \
                    || verde "${pct}% dos chunks com capítulo no contexto"
else
  verm "sem índice — rode: make indexar"
  falha=$((falha+1))
fi

# 4. embeddings em cache
npy=$(ls data/cache/emb_*.npy 2>/dev/null | wc -l)
[ "$npy" -gt 0 ] && verde "$npy cache(s) de embeddings" \
                || aviso "sem cache de embeddings — o 1º request paga ~4 min"

# 5. schema SIVEP
[ -f data/schema_sivep.json ] && verde "schema_sivep.json presente (lido pelo agente)" \
                            || aviso "sem schema_sivep.json — dicionário não virou schema"

# 6. runtime do LLM + servidor no ar
if [ -x llm/lrt/bin/litert-lm ]; then
  verde "runtime LiteRT-LM em llm/lrt (repo)"
else
  verm "runtime ausente — copie de ~/.cache/llm-bench/lrt e corrija o shebang"
  falha=$((falha+1))
fi
if ss -lnt 2>/dev/null | grep -q ':8081'; then
  verde "LiteRT-LM no ar (:8081)"
else
  aviso "LLM fora do ar (:8081) — suba com: make llm"
fi

# 7. backend
if curl -s -o /dev/null --max-time 2 http://127.0.0.1:8001/chat/status 2>/dev/null; then
  st=$(curl -s --max-time 2 http://127.0.0.1:8001/chat/status)
  verde "backend de chat no ar (:8001) → $st"
else
  aviso "backend de chat fora do ar (:8001)"
fi

# 8. frontend
if curl -s -o /dev/null --max-time 2 http://127.0.0.1:5174/assistente 2>/dev/null; then
  verde "frontend no ar (:5174) → http://localhost:5174/assistente"
else
  aviso "frontend fora do ar (:5174)"
fi

echo "  ────────────────────────────────────────────────────────────"
if [ "$falha" -gt 0 ]; then
  echo "  $falha item(ns) bloqueiam o uso. Veja acima."
else
  echo "  cadeia completa."
fi
echo