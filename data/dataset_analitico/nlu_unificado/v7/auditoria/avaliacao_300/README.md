# Avaliação NLU v7: dev e holdout oficiais

Do diretório do EpidemAI, com a `.venv` existente:

```sh
runner=/tmp/opencode/epidemai-avaliacao-300/runner.py
.venv/bin/python "$runner" plan --role dev_calibracao
.venv/bin/python "$runner" plan --role holdout_externo
.venv/bin/python "$runner" run-batch --role dev_calibracao --batch 1 --attempt 1 --allow-model
.venv/bin/python "$runner" run-batch --role holdout_externo --batch 1 --attempt 1 --allow-model
```

`run-batch` executa `export`, `write`, `process`, `tier1`, `export-rt`, `judge`, `audit`.
Cada fase pode ser executada isoladamente com os mesmos parâmetros (`--allow-model`
só é exigido por `write`, `judge` e `run-batch`). IDs de lote são 1–15. Para tentar
novamente um lote (inclusive quando houve resposta parcial, falha ou quarentena),
use o mesmo `--batch` e um `--attempt` novo. Mesmo número retoma fases já concluídas;
não refaz uma chamada registrada com falha. Redator e juiz usam os modelos acordados
por padrão; `--writer`/`--judge`, se usados, devem ser iguais no plano e nas fases.

```sh
.venv/bin/python "$runner" collect --role dev_calibracao
.venv/bin/python "$runner" collect --role holdout_externo
```

Cada papel tem artefatos próprios `batch-NNNN/tK/`. O coletor grava apenas em
`<papel>/coverage/`: `accepted.jsonl` é a união das unidades aprovadas e
`status.json` lista faltas por lote e a tentativa escolhida por unidade.
Seleciona a primeira tentativa auditada que aprovou a unidade inteira;
nunca junta membros de um par de tentativas diferentes. Código 0 significa
cobertura completa, 3 significa cobertura parcial, 1 indica falha de verificação.
Não há promoção para os caches oficiais. Confirme `complete: true` antes de
usar qualquer saída de cobertura como split completo.
