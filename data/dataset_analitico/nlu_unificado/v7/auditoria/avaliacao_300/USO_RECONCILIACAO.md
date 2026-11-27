# Reconciliar a avaliação sem executar modelos

O `README.md` é histórico. Use o runner atualizado do repositório e uma cópia
externa do snapshot `1fb4f87`. A partir da raiz do repositório:

```sh
set -e
audit=data/dataset_analitico/nlu_unificado/v7/auditoria/avaliacao_300
workspace=$(mktemp -d /tmp/opencode/epidemai-reconciliacao.XXXXXX)
git archive --format=tar "1fb4f87:$audit" | tar -xf - -C "$workspace"
for role in dev_calibracao holdout_externo; do
  rc=0
  .venv/bin/python "$audit/runner.py" collect --workspace "$workspace" --role "$role" || rc=$?
  case "$rc" in
    0|3) ;;
    *) exit "$rc" ;;
  esac
done
printf 'Cópia de trabalho: %s\n' "$workspace"
```

O código `3` indica cobertura parcial. Consulte `$workspace/<role>/coverage/`
para `status.json`, `accepted.jsonl` e `quarantine-pii.jsonl`. Nenhuma saída
é promovida para os caches oficiais. Em novas exportações (`export`, com
`--workspace`, `--role`, `--batch` e uma nova `--attempt`), o runner usa apenas
o cache reconciliado do próprio split para evitar repetir aberturas.

**Atenção antes de retomar a geração:** `write`, `judge` e `run-batch` podem
chamar `opencode run --archived` com `--allow-model`. A chamada atual **não**
inclui `--standalone`; um diretório temporário e uma sessão arquivada não
garantem um servidor privado, pois o CLI pode usar o serviço em segundo plano.
Revise esse isolamento antes de retomar essas fases. `collect` não chama modelos.
