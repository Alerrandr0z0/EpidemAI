#!/usr/bin/env bash
# doctor.sh — verifica a cadeia inteira e diz o que falta
#
# Existe porque a integração envolve 4 processos em 3 repositórios e 2 venvs,
# e cada etapa pode falhar isoladamente. Um "não funciona" do usuário não
# informa qual elo quebrou.

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Caminho do repo vizinho por variável, não hardcoded: o doctor roda em 3 repos
# e quem clonar em outro lugar não deve editar o script.
SRAGBACK="${SRAGBACK:-$(cd "$RAIZ/../PET-SRAG/SRAGBack" 2>/dev/null && pwd)}"
PY_RVENV="${PY_RVENV:-$HOME/rvenv/bin/python}"

cd "$RAIZ" || exit 1

falha=0
verde() { printf "  \033[32mok\033[0m     %s\n" "$1"; }
verm()  { printf "  \033[31mFALTA\033[0m  %s\n" "$1"; }
aviso() { printf "  \033[33maviso\033[0m   %s\n" "$1"; }

echo
echo "  EpidemAI — diagnóstico da cadeia"
echo "  ────────────────────────────────────────────────────────────"
echo "  LiteRT-LM:8081 → EpidemAI:8002 → SRAGBack:8001 → SRAGFront:5174"
echo

# 1. venv do serviço
if $PY_RVENV -c "import torch" 2>/dev/null; then
  verde "venv ~/rvenv com torch ($($PY_RVENV -c 'import torch;print(torch.__version__)' 2>/dev/null))"
else
  verm "venv ~/rvenv sem torch — é onde roda o serviço"
  falha=$((falha+1))
fi

# 2. pacote importável
if $PY_RVENV -c "import epidemai" 2>/dev/null; then
  verde "pacote epidemai importável (v$($PY_RVENV -c 'import epidemai;print(epidemai.__version__)' 2>/dev/null))"
else
  verm "pacote epidemai não importável — rode: make instalar"
  falha=$((falha+1))
fi

# 3. dependências da API
faltam=$($PY_RVENV -c "
import importlib.util as u
print(' '.join(m for m in ('fastapi','uvicorn','httpx') if not u.find_spec(m)))" 2>/dev/null)
[ -z "$faltam" ] && verde "fastapi + uvicorn + httpx presentes" \
                 || { verm "faltam no venv: $faltam — rode: make instalar"; falha=$((falha+1)); }

# 4. índice
if [ -f data/epidemai.db ]; then
  n=$($PY_RVENV -c "
import sqlite3;print(sqlite3.connect('data/epidemai.db').execute('SELECT COUNT(*) FROM chunks').fetchone()[0])" 2>/dev/null)
  com_cap=$($PY_RVENV -c "
import sqlite3;c=sqlite3.connect('data/epidemai.db')
print(c.execute(\"SELECT COUNT(*) FROM chunks WHERE LENGTH(contexto)-LENGTH(REPLACE(contexto,' > ',''))>=1\").fetchone()[0])" 2>/dev/null)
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

# 5. embeddings em cache
npy=$(ls data/cache/emb_*.npy 2>/dev/null | wc -l)
[ "$npy" -gt 0 ] && verde "$npy cache(s) de embeddings" \
                || aviso "sem cache de embeddings — o 1º /perguntar paga ~4 min"

# 6. schema SIVEP
[ -f data/schema_sivep.json ] && verde "schema_sivep.json presente (lido pelo agente)" \
                            || aviso "sem schema_sivep.json — dicionário não virou schema"

# 7. runtime do LLM + servidor no ar
if [ -x ~/.litert-lm/lrt/bin/litert-lm ]; then
  verde "runtime LiteRT-LM em ~/.litert-lm/lrt (fora do repo)"
else
  verm "runtime ausente — mova/copie o venv para ~/.litert-lm/lrt"
  falha=$((falha+1))
fi
if ss -lnt 2>/dev/null | grep -q ':8081'; then
  verde "LiteRT-LM no ar (:8081)"
else
  aviso "LLM fora do ar (:8081) — o /perguntar vai dar 502. Suba com: make llm"
fi

# 8. o serviço (esta peça)
if st=$(curl -s --max-time 10 http://127.0.0.1:8002/status 2>/dev/null) && [ -n "$st" ]; then
  verde "EpidemAI no ar (:8002) → $st"
else
  verm "EpidemAI fora do ar (:8002) — suba com: make serve"
  falha=$((falha+1))
fi

# 9. SRAGBack
if curl -s -o /dev/null --max-time 5 http://127.0.0.1:8001/chat/status 2>/dev/null; then
  st=$(curl -s --max-time 5 http://127.0.0.1:8001/chat/status)
  verde "SRAGBack no ar (:8001) → $st"
else
  aviso "SRAGBack fora do ar (:8001) — suba no repo dele (uvicorn srag.api.main:app)"
fi

# 10. desacoplamento: o SRAGBack não pode importar o epidemai
if [ -d "$SRAGBACK/src" ]; then
  if grep -rqE "^\s*(from|import)\s+epidemai" "$SRAGBACK/src" 2>/dev/null; then
    verm "SRAGBack importa 'epidemai' — acoplamento reintroduzido. Deve falar HTTP."
    falha=$((falha+1))
  else
    verde "SRAGBack não importa epidemai (desacoplado por HTTP)"
  fi
  # e o .venv dele tem que continuar sem torch
  if [ -x "$SRAGBACK/.venv/bin/python" ] && \
     ! "$SRAGBACK/.venv/bin/python" -c "import torch" 2>/dev/null; then
    verde ".venv do SRAGBack sem torch (não precisa de ML)"
  else
    aviso ".venv do SRAGBack tem torch — não quebra, mas prova que o desacoplamento "
    aviso "  economizaria ~2 GB. Confira se o import de epidemai não voltou."
  fi
fi

# 11. frontend
if curl -s -o /dev/null --max-time 5 http://127.0.0.1:5174/assistente 2>/dev/null; then
  verde "SRAGFront no ar (:5174) → http://localhost:5174/assistente"
else
  aviso "SRAGFront fora do ar (:5174)"
fi

echo "  ────────────────────────────────────────────────────────────"
if [ "$falha" -gt 0 ]; then
  echo "  $falha item(ns) bloqueiam o uso. Veja acima."
else
  echo "  cadeia completa."
fi
echo