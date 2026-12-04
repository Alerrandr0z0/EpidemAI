#!/usr/bin/env bash
# Par 1 D3: controle e candidata, seed 42. Checkpoints espelhados no Drive a cada epoca.
set -eu
: "${D3_SESSION:?Defina a sessao Colab verificada}"
: "${D3_DRIVE_ROOT:?Defina o diretorio Drive de retomada verificado}"
d="${D3_LOCAL_ROOT:-$HOME/.local/state/epidemai/e41-d3-par1}"
runner="$HOME/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v7/auditoria/retomada_objetiva/d3/run_d3.py"
s="$D3_SESSION"
mkdir -p "$d"
exec 9>"$d/controller.lock"
flock -n 9 || { echo "Outro controlador esta ativo" >&2; exit 75; }

run_variant() {
  variante="$1"
  inv="$2"
  ind="$d/$variante"
  mkdir -p "$ind"
  if [ -f "$ind/concluido" ]; then echo "$variante ja concluido" >> "$d/controller.log"; return 0; fi
  echo "=== $variante inicio $(date -u +%FT%TZ) ===" >> "$d/controller.log"
  colab upload -s "$s" "$d/pacote_v7_d3_${variante}.zip" "/content/pacote_v7_d3_${variante}.zip" >> "$ind/upload.log" 2>&1 || return 1
  exigir_retomada=0
  if [ "$variante" = controle ]; then exigir_retomada=1; fi
  # Desconexao nao comprova falha remota. Nunca reenfileirar automaticamente.
  if colab exec -s "$s" -f "$runner" --timeout 0 \
      --env "D3_VARIANTE=$variante" --env "D3_INVENTARIO_SHA256=$inv" \
      --env "D3_DRIVE_ROOT=$D3_DRIVE_ROOT" --env "D3_EXIGIR_RETOMADA=$exigir_retomada" >> "$ind/exec.log" 2>&1; then
    rc=0
  else
    rc=$?
  fi
  echo "$rc" > "$ind/exec.exit"
  if [ "$rc" -ne 0 ]; then
    echo "=== $variante interrompido: rc=$rc; verificar remoto antes de retomar ===" >> "$d/controller.log"
    return "$rc"
  fi
  colab download -s "$s" "$D3_DRIVE_ROOT/$variante/resumo_v7.json" "$ind/resumo_v7.json" >> "$ind/download.log" 2>&1 || return 1
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert isinstance(d.get("melhor_epoca"), int) and d["melhor_epoca"] >= 1' "$ind/resumo_v7.json" || return 1
  echo ok > "$ind/concluido"
  echo "=== $variante concluido $(date -u +%FT%TZ) ===" >> "$d/controller.log"
}

run_variant controle 61040f581f75a8bf24a62823ede29ef161c04cf9dc89ee91178566441a7544ee || exit 1
run_variant candidata 518b882905769d413e2b501eab47cbe88187efe8d2c325c80858204644e02ea1
