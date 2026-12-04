#!/bin/bash
set -uo pipefail
unit=epidemai-holdout-residue8.scope
mem() { read -r ram swap < <(awk '/^MemAvailable:/ {m=$2} /^SwapFree:/ {s=$2} END {print m,s}' /proc/meminfo); }
mem
echo "preflight $ram $swap"
(( ram >= 1572864 && swap >= 1048576 )) || exit 75
systemd-run --user --scope --unit="$unit" -p MemoryMax=2500M -p MemorySwapMax=512M .venv/bin/python -u /tmp/opencode/holdout-residue8.n78JNy/run.py data/dataset_analitico/nlu_unificado/v7/auditoria/avaliacao_300/reprocessamento.py &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
  mem
  if (( ram < 786432 || swap < 1048576 )); then
    systemctl --user stop "$unit"
    wait "$pid"
    exit 75
  fi
  sleep 0.5
done
wait "$pid"
rc=$?
echo "scope_rc=$rc"
exit "$rc"
