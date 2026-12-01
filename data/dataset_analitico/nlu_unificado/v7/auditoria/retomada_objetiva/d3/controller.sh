#!/usr/bin/env bash
# Par 1 D3: controle e candidata, seed 42. Checkpoints espelhados no Drive a cada epoca.
set -u
d="$HOME/.local/state/epidemai/e41-d3-par1"
runner="$HOME/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v7/auditoria/retomada_objetiva/d3/run_d3.py"
s="nlu-v7-d3-par1"

run_variant() {
  variante="$1"
  inv="$2"
  ind="$d/$variante"
  mkdir -p "$ind"
  if [ -f "$ind/concluido" ]; then echo "$variante ja concluido" >> "$d/controller.log"; return 0; fi
  echo "=== $variante inicio $(date -u +%FT%TZ) ===" >> "$d/controller.log"
  colab upload -s "$s" "$d/pacote_v7_d3_${variante}.zip" "/content/pacote_v7_d3_${variante}.zip" >> "$ind/upload.log" 2>&1
  tentativa=0
  while [ "$tentativa" -lt 40 ]; do
    tentativa=$((tentativa+1))
    echo "--- tentativa $tentativa $(date -u +%FT%TZ) ---" >> "$ind/exec.log"
    colab exec -s "$s" -f "$runner" --timeout 0 \
      --env "D3_VARIANTE=$variante" --env "D3_INVENTARIO_SHA256=$inv" >> "$ind/exec.log" 2>&1
    echo "$?" > "$ind/exec.exit"
    if colab exec -s "$s" --timeout 60 --env "V=$variante" 2>/dev/null <<'PY' | grep -q RESUMO_OK
from pathlib import Path
import os
v = os.environ.get("V", "")
print("RESUMO_OK" if Path(f"/content/drive/MyDrive/epidemai/e41-d3/{v}/resumo_v7.json").is_file() else "SEM_RESUMO")
PY
    then
      colab download -s "$s" "/content/drive/MyDrive/epidemai/e41-d3/$variante/resumo_v7.json" "$ind/resumo_v7.json" >> "$ind/download.log" 2>&1
      echo ok > "$ind/concluido"
      echo "=== $variante concluido $(date -u +%FT%TZ) ===" >> "$d/controller.log"
      return 0
    fi
    sleep 30
  done
  echo "=== $variante exauriu tentativas ===" >> "$d/controller.log"
  return 1
}

run_variant controle 14a39fa66520713571401a73e9188aad756688b87e6f9e706f0b16243c199e56
run_variant candidata f997ef08a2ee758132091d414bb9dccdde2b29a30ee322027352f55476219110
