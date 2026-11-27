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

## Retomar fases de modelo

`write`, `judge` e `run-batch` exigem `--allow-model` **e**
`--standalone-profile /caminho/do/perfil-autenticado`. Acrescente ambas as opções
aos argumentos de workspace, role, batch e attempt. Use um perfil confiável,
pré-autenticado, privado (modo `0700`) e fora do repositório e do workspace,
com subdiretórios locais `config`, `data`, `state` e `cache`. O runner aponta
`HOME` e os diretórios XDG para esse perfil; não copia nem mostra credenciais.
Credenciais fornecidas apenas pelo ambiente da sessão pai não são herdadas.

O runner chama `opencode run --standalone --archived` sem fallback para o
serviço em segundo plano. Usa um diretório temporário privado, configuração
de agente deny-all e mensagem inline; o juiz continua recebendo somente o
prompt cego. O perfil escolhido continua sendo confiável: standalone separa
o servidor, mas não é sandbox do sistema operacional, e o CLI pode atualizar
estado no próprio perfil. Eventos e auditorias ficam no workspace externo.
Use uma nova tentativa depois de falha registrada. `collect` e `export`
não chamam modelos nem exigem perfil.

Para acrescentar instruções específicas ao redator, use
`export --orientacao-redator /caminho/orientacao.txt` (UTF-8) junto aos
argumentos normais da exportação. A orientação integra o prompt e seu SHA-256,
sem mudar o hash das instruções-base. Execute `write` depois, para a mesma
tentativa, sem essa opção. O juiz recebe apenas o prompt cego. Para mudar a
orientação de uma exportação existente, use uma nova tentativa.

### Sol 6.1 Low somente para pendências do holdout

No workspace externo, registre **todos e somente** os IDs pendentes do lote
(incluindo os dois membros de cada par) em uma tentativa posterior às já existentes:

```sh
.venv/bin/python "$audit/runner.py" authorize-pending --workspace "$workspace" \
  --role holdout_externo --batch "$batch" --attempt "$attempt" --pending-ids "$ids_csv"
```

O registro não chama modelos nem altera `plan.json` ou a cobertura. Nas fases
seguintes informe o mesmo lote e tentativa; mantenha o `--judge` padrão do
plano. O manifesto da tentativa seleciona `openai/gpt-6.1-sol#low`. Não use
orientação adicional: o redator recebe o prompt oficial e as aberturas do
próprio split. O juiz recebe apenas o prompt cego. Para parar no gate de
primeira passada, execute as fases separadamente e confira a auditoria após
`process`, em vez de usar `run-batch`.

`collect` registra o modelo e UUID nas novas unidades selecionadas e
preserva a atribuição das unidades históricas ao juiz do plano. A cobertura
resultante tem proveniência mista; não é uma avaliação por um único juiz
nem uma auditoria independente entre famílias.

Para autorizar **Sol 6.1 Low redator / Sol 6.2 Low juiz**, acrescente as duas
opções a `authorize-pending`:

```sh
--pending-writer openai/gpt-6.1-sol#low --pending-judge openai/gpt-6.2-sol#low
```

Informe ambas ou nenhuma. O plano histórico mantém seus modelos originais.
O exportador filtra as aberturas pelo redator histórico (Terra); isso não
atribui a ele as novas respostas. Os recibos de execução vinculam os dois
modelos e os hashes de seus respectivos prompts ao UUID da nova tentativa.
O coletor registra ambos os modelos na seleção. Um diagnóstico anterior
sem esse vínculo fica separado: não crie autorizações ou recibos retroativos
para incorporá-lo.
