# Fechamento diagnóstico — holdout externo 150/150 (retrabalhado, não promovido)

Registro **contextual e append-only**. Esta pasta não reescreve, renomeia nem
retira evidência de `fechamento_holdout/` ou de
`retentativa_holdout_sem_revisao/`. Nenhum ID, arquivo ou manifesto antigo foi
alterado. Nenhuma nova execução, nenhuma chamada LLM, nenhuma geração de
corpus, nenhuma promoção e nenhuma reserva foram feitas aqui: todos os números
abaixo são **leitura dos artefatos já persistidos**, com hashes em
`ponteiros_sha256.json`.

## Identidade do objeto

- É o **mesmo consolidado de 150 anotações candidatas** produzido pela lane
  `retentativa_holdout_sem_revisao` (commit `4f22791`), tratado aqui apenas como
  **diagnóstico retrabalhado**.
- **Não é confirmação do fechamento original**: o fechamento de 148
  (`fechamento_holdout/`) não foi promovido e seu Shortcut Probe reprovou
  (`V=0,1640 > 0,15`). A retentativa de 2 itens também **não promoveu**: o
  probe oficial registrou `status = NAO_PROMOVIDO`.
- Os primeiros **148 registros foram preservados byte a byte** (hash
  `1f0da7b8…` em `shortcut_probe_oficial.json:entradas.baseline148_sha256`);
  os dois acréscimos são `bp_holdout_externo_00066` e `bp_holdout_externo_00070`.

## Proveniência e integridade (ponteiros, não cópias)

| Artefato lido (relativo a `v7/auditoria/`) | SHA-256 |
|---|---|
| `retentativa_holdout_sem_revisao/anotacoes_candidatas_nao_oficiais.jsonl` | `97d69af93e32627859d51c19d957f22589aeef4c7e01f9e16863f9c957e26a6c` |
| `retentativa_holdout_sem_revisao/checagens.json` | `fe31097e679da54fd2f2b11a574ac9fd5b3c236bc823d8a041177e7c182508cc` |
| `retentativa_holdout_sem_revisao/shortcut_probe_oficial.json` | `ea723e054a52574c483000dcc427ab46b74f7054ea29138da5dff6b18f9ac888` |
| `retentativa_holdout_sem_revisao/RELATORIO.md` | `eb01836a9c0564c9379fb75aa8bedc789f3ba430d0cc002955cf0c8eb591601d` |
| `retentativa_holdout_sem_revisao/proveniencia_gate_por_anotacao_id.json` | `88c43c8aa2f0c2f31b0df490d28b3e3381e7cce83a44e49d31901f55f8448b24` |
| `retentativa_holdout_sem_revisao/result.json` | `900a3686ca99a18f6654853b51340788a122a3635beffc324757f5184534f26c` |
| `fechamento_holdout/anotacoes_candidatas_nao_oficiais.jsonl` (148) | `1f0da7b8df602d4ee67a17f42231f8d3e91f7a8adb95019224fa6470f5a6c28b` |

O mapa completo em `ponteiros_sha256.json` inclui também o manifesto da lane.
Os hashes de entrada do probe oficial (`97d69af9…`, `88c43c8a…`, baseline
`1f0da7b8…`) conferem com os valores recomputados.

## Tentativas e gate (valores lidos, não reexecutados)

- Histórico aceito: **135**; baseline do fechamento: **148**; retentativa
  isolada dos 2 pendentes: **2/2** processamento, **2/2** Tier 1, **2/2** RT;
  pendentes: **nenhum**; total candidato **150/150**.
- Gates da retentativa: processamento 85% `true`; RT agregado 90% `true`.
  Redator `openai/gpt-6.1-sol#low`, juiz `openai/gpt-6.2-sol#low` —
  **avaliação intrafamília**, não confirmação independente. Não houve fallback
  nem outra retentativa.
- Shortcut Probe oficial, com `incluir_origem=True`, estimador de Pearson sem
  correção, teto `0,15`, primeiro componente textual: **V = 0,1667**
  (`0.16666666666666669`), `n_origens_validas = 150`, tabela
  `v7_par_minimo = [10,5,5,5,5]`, `v7_sintese_manual = [20,25,25,25,25]`,
  `violacoes = ["cramers_v_origem=0.1667 > 0.1500"]`, `aprovado = false`,
  `status = NAO_PROMOVIDO`. Superfície `0,2267` e último componente `0,1583`
  ficaram abaixo de `0,28`.

### Por que 150 não aprova

Completar os dois pendentes **não** reduziu o V: o valor oficial 0,1667 é
exatamente o contrafactual de contagens já documentado em
`../diagnostico_origem_holdout/RELATORIO.md`. A causa é a incidência planejada
`10/5/5/5/5` dos pares mínimos (`planejador_blueprints.py:50-54`), não os itens
pendentes, não a proveniência e não o mascaramento. **Não é medida de primeira
passada**; as taxas de retomada não são estimativas globais.

## Disjunção e PII — leitura das evidências existentes

De `retentativa_holdout_sem_revisao/checagens.json` (valores persistidos,
**sem nova execução nesta tarefa**): `n = 150`, `pii = 0`,
`pares_completos = true`, e, para cada uma das cinco partições
(`treino`, `dev_interno`, `dev_calibracao`, `dev_cal_limiares`,
`reserva_confirmatoria`), `blueprint_id = 0`, `pergunta = 0`,
`familia_id = 0`, `raiz_id = 0`, `raiz_id_plano = 0`, com
`n_referencias/n_com_raiz` = `4000/4000`, `150/150`, `150/150`,
`100/100`, `1000/1000`. Afirmamos apenas o que o artefato registra; não
reexecutamos checagem, não alegamos nova medição.

## Estado

Este é um registro de diagnóstico. Não autoriza promoção, não altera gates,
não cria reserva e não autoriza geração de 1000 itens. A reserva confirmatória
**não foi gerada nesta tarefa**; a existência de artefatos de controle não
implica autorização de nova geração.
