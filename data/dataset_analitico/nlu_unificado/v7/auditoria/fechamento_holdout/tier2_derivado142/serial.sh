#!/bin/bash
set -euo pipefail
w=/tmp/opencode/holdout-tier2-real.75CDuH
export PYTHONDONTWRITEBYTECODE=1
r=data/dataset_analitico/nlu_unificado/v7/auditoria/avaliacao_300/reprocessamento.py
live=/tmp/opencode/epidemai-reconciliacao.is9VOw/holdout_externo
old=/tmp/opencode/holdout-append-dry.fUvH0R/validated/frozen.json
exec 9<"$live/.lock"
flock -n 9
cp -a "$live" "$w/baseline"
args=(--source /tmp/opencode/holdout-connectives.kkXDAq --baseline "$w/baseline" --out "$w/round")
.venv/bin/python "$r" freeze "${args[@]}"
manifest="$w/round/frozen.json"
for field in units origins baseline inventory; do
  diff <(jq -S ".$field" "$old") <(jq -S ".$field" "$manifest")
done
diff <(jq -S '.judgments|map(del(.authorization_id))' "$old") \
     <(jq -S '.judgments|map(del(.authorization_id))' "$manifest")
sum=$(sha256sum "$manifest" | cut -d' ' -f1)
printf '%s\n' "$sum" > "$w/frozen.sha256"
mapfile -t groups < <(jq -r '.judgments[].key' "$manifest")
[[ "${#groups[@]}" == 11 ]]
for key in "${groups[@]}"; do
  read -r ram swap < <(awk '/^MemAvailable:/ {m=$2} /^SwapFree:/ {s=$2} END {print m,s}' /proc/meminfo)
  echo "judge $key MemAvailable=$ram SwapFree=$swap"
  (( ram >= 1179648 && swap >= 1048576 )) || exit 75
  .venv/bin/python "$r" judge "${args[@]}" --sha "$sum" --key "$key" --allow-model \
    --standalone-profile /tmp/opencode/terra-date-diag.gGBLPr
done
.venv/bin/python "$r" reconcile "${args[@]}" --sha "$sum"
for f in plan.json coverage/accepted.jsonl coverage/status.json; do
  cmp "$live/$f" "$w/baseline/$f"
done
