# Diagnóstico documental — `cramers_v_origem` no Shortcut Probe do holdout

Pacote somente de diagnóstico. Escopo de escrita: **apenas** este diretório.
Não há commit, não houve chamada LLM, não houve alteração de código, plano,
anotações, threshold, gabaritos, relabel de origem ou do consolidado de 150 itens. Artefatos de
outras lanes (`0ae9c60` failclosed, `4f22791` retry2 com 150) foram apenas lidos.

## 1. Configuração auditada (explícita, inalterada)

| Parâmetro | Valor |
|---|---|
| `incluir_origem` | `True` |
| estimador | Cramér's V de Pearson **não corrigido**, `sqrt(chi2/(n*min(r-1,c-1)))` (`desenho.py:551-563`) |
| `cramers_v_max` | `0.15` |
| estimand | decisão do **primeiro componente na ordem textual** (`auditoria_vazamento.py:195`; `particoes.py:329`) |
| chave de proveniência | `anotacao.id`, campo `origem_dado` |
| cobertura de origem | **148/148 = 100%**, `n_origens = 2` |
| tabela 2×5 (ordem `DECISOES_K5`) | `v7_par_minimo = [10,5,5,5,5]`, `v7_sintese_manual = [20,24,24,25,25]` |

`checagens.json:21` lista as colunas em outra ordem (`executar, documental,
clarificar, fora_escopo, nao_respondível`); Cramér's V é invariante à permulação
de colunas, e a conversão nominal está em `scripts/reproduzir.py`.

## 2. Correção da frase equivocada ("piso")

A versão anterior deste diagnóstico chamou `sqrt(df/n)` de "piso de viés".
**Isso está errado e foi corrigido neste pacote.**

- `(r-1)(c-1) = 4` para a tabela 2×5. Sob independência, `E[chi2] = df`, logo
  `V² ≈ chi2/n` tem escala RMS assintótica `sqrt(4/n)` ≈ **0,1644** em n=148.
  Trata-se de **escala RMS nula assintótica**, não de mínimo matemático:
  **V = 0 é atingível** (tabela uniforme; ver o controle `dev_cal_limiares`
  e a tabela contrafactual equilibrada). A comparação do V observado com essa
  escala é heurística, não teste e não limite inferior.
- `p(chi2) ≈ 0,4089` (df=4) significa **não rejeitar** a hipótese de
  independência nesta amostra. **Não prova ausência de efeito**; o teste tem
  baixa potência em n≈148. Da mesma forma, a correção de Pearson/Bergsma
  (V' = 0 em 147/148) é um estimador alternativo de diagnóstico, não a
  especificação do gate e não prova de inexistência.
- Permutação de rótulos com margens fixas (20.000 draws, seed 42):
  média 0,1554, mediana 0,1499, `P(V ≤ 0,15) = 0,49745`,
  `P(V ≥ observado) ≈ 0,41`. Isso indica **má calibração do teto fixo 0,15
  para tabelas 2×5 neste n**, não um limite matemático.

## 3. Associação estrutural planejada ≠ inferência

**Prova por contagem/plano (sem inferência estatística):** em
`planejador_blueprints.py:50-54`, `_FRONTEIRAS_PARES_MINIMOS_ASCII` contém
apenas três fronteiras: `(executar,documental)`, `(executar,clarificar)`,
`(fora_escopo,nao_respondível)`. `executar` participa de duas delas; cada
outra decisão, de uma. Com os 15 pares de `historico135/plan.json` resultam
exatamente 30 itens `v7_par_minimo` com primeira decisão `10/5/5/5/5` e as
primeiras decisões das sínteses completando a cota de 30 por decisão. A origem
está, portanto, **acoplada por construção ao estimand do gate**. Isso é fato
de desenho, independente de qualquer teste e independente do modelo redator
ou juiz.

**Inferência (separada):** o teste qui-quadrado e a permutação avaliam a
hipótese de independência *nesta amostra*; não rejeitá-la não contradiz o
acoplamento estrutural, nem estabelece que não haja efeito na população. O
gate mede a associação observada no consolidado; a interpretação causal é de
desenho de plano, não de autoria de texto.

## 4. Proveniência canônica — prova, não inferência por modelo

`proveniencia_canonical_148.jsonl` tem **uma linha por `anotacao.id` (148)**.
A prova é o campo `origem_dado` presente no registro blueprint persistido
(`accepted.jsonl` / `tier1.jsonl` / `isolated.jsonl` / derivado congelado
`tier2_derivado142/round/derived/accepted.jsonl`), com `blueprint_id`,
`par_minimo_id` quando aplicável, `source` do `proveniencia_por_registro.jsonl`,
arquivo relativo, linha, SHA-256 (quando disponível, do `manifesto_sha256.json`;
caso contrário calculado localmente e marcado) e justificativa textual.

- Cobertura: **148/148**, **0 conflitos** entre registros; 30 `v7_par_minimo`,
  118 `v7_sintese_manual`.
- `writer`, `judge`, `model_id` **não foram usados** para inferir origem
  (`modelo_usado_como_evidencia: false`).
- O prefixo `familia_id` (`fam_pm_`) aparece apenas em
  `crosscheck_familia_apenas` com `papel: crosscheck_only_nao_e_prova`;
  148/148 concordam com o campo canônico, mas isso é checagem cruzada.
- O arquivo `proveniencia_por_registro.jsonl` entregue no `fechamento_holdout`
  não contém `origem_dado`/`origem`: usá-lo diretamente como entrada do probe
  gera V=0 por fallback `desconhecida` e matriz degenerada. Isso explica como
  um auditor externo poderia obter zero **sem afirmar qual configuração ele
  usou**; a lane `0ae9c60` corrigiu o failclosed e a lane `4f22791` persistiu
  proveniência com o campo canônico. **Bug de proveniência corrigido é assunto
  distinto da decisão metodológica do confundimento.**

## 5. Resultados persistidos

| Conjunto | Origem | V (não corrigido) | p(χ²) | Situação |
|---|---|---|---|---|
| 148 consolidado (`fechamento_holdout`) | execução real do probe com campo canônico | **0,1639660411591957** | 0,4089 | reprova (`> 0,15`) |
| 147 (menos `v7_bp_holdout_externo_00144`) | reexecução rotulada da amostra | **0,1624881444661495** | 0,4223 | reprova |
| 150 contrafactual de contagens | somente contagens do plano; nenhuma anotação criada | **0,16666666666666669** | 0,3839 | reprova |
| 150 oficial (`retentativa_holdout_sem_revisao/shortcut_probe_oficial.json`, commit `4f22791`) | leitura do artefato publicado | **0,16666666666666669** | — | `NAO_PROMOVIDO` |

O item que difere 147→148 é `v7_bp_holdout_externo_00144` (`rodada_final3/batch-0015`),
origem síntese, primeira decisão `nao_respondível`, concordando com
`checagens.json:22-23`.

**Completar 150 é insuficiente:** o probe oficial de 150 reproduziu exatamente
o contrafactual de contagens e reprovou com `V=0,1667 > 0,15`. Isso confirma
que a causa não são os dois itens pendentes nem a proveniência: é a
distribuição planejada `10/5/5/5/5` das fronteiras. Corrigir isso exige **novo
protocolo e novo planejamento versionado**, não repetir as mesmas redações
sobre o mesmo desenho.

### Controles (`controles_origem.json`)

Campos canônicos reais nos caches: `cache_dev_interno` V=0,200790;
`cache_dev_calibracao` V=0,166667; `cache_reserva_confirmatoria` V=0,168747;
`cache_treino` V=0,167187. `cache_dev_cal_limiares` não contém `origem_dado` e
foi marcado como tal. As reconstruções por prefixo de família em
`dev_*.jsonl`/`reserva_confirmatoria.jsonl` estão marcadas
`inferencia_por_familia: true` e `crosscheck_only_nao_prova_canonical`.
Os manifestos publicados foram **lidos e não reescritos**; seus zeros
publicados não são reproduzidos sob a definição do holdout, sem afirmar
configuração externa não evidenciada.

## 6. Proposta prospectiva (documentada, NÃO implementada)

Ver `PROPOSTA_FRONTEIRAS.md`. Resumo: menor mudança é um **novo plano
versionado** com cotas por fronteira `(executar,documental)=3`,
`(executar,clarificar)=3`, `(fora_escopo,nao_respondível)=6`,
`(documental,clarificar)=3` — 15 pares, 30 itens, incidência 6 por decisão
(trocas: `−2−2+1+3 = 0` pares; `−4+1+1+1+1 = 0` incidências; a fronteira
`fora_escopo×nao_respondível` é **legada 5 + 1**, não 5+3), com
`par_minimo=[6,6,6,6,6]` e **síntese rebalanceada** de `[20,25,25,25,25]`
para `[24,24,24,24,24]` (`+4 executar`, `−1` cada outra) — V=0 para a tabela
equilibrada, com o **mesmo estimador e o mesmo teto**. Preserva as três
fronteiras legadas; o alvo segue 150, mas a composição muda, e **não se
inventa quais itens podem ser realocados/rerealizados**. Requer autorização
para novo planejamento/protocolo; **não executado aqui**.

## 7. Limites e estado

- Nenhuma mudança de método, teto, plano, anotações gabaritos ou do 150 existente.
- Nenhuma geração ou ampliação de alvo; nenhuma chamada LLM.
- Reserva confirmatória **NÃO foi gerada nesta tarefa**. A existência de artefatos
  de controle/reserva não implica autorização para nova geração.
- As lanes de failclosed e dos 2 pendentes são independentes; este pacote não
  interage com elas.
- Reprodução: `uv run --locked --all-extras python .../scripts/reproduzir.py`
  (EXIT=0). Hashes em `MANIFESTO_SHA256.json`.

## 8. Apêndice de retirações (append-only)

A proposta de fronteira `documental×clarificar` em `PROPOSTA_FRONTEIRAS.md`
foi **retirada como implementável no contrato atual**: embora o schema final
da anotação aceite `documental` e `clarificar`, a cadeia de construção do
blueprint não permite uma ambiguidade documental em `clarificar`
(`recursos/sorteio.py:256-262,449-458`; `recursos/clarificacao_ood.py:345-356`;
`realizador/validacao.py:429-439,486-498`). Experimento em memória
(`/tmp/opencode/diag_realizabilidade.py`, EXIT=0) rejeita
`slot_ausente_ou_ambiguo="tema_documental"`. A aritmética de cotas e o
rebalanceamento da síntese permanecem corretos; a viabilidade semântica não.
Nenhuma emenda E0.3 foi adotada ou implementada. Ver
`../fechamento_diagnostico_150/RELATORIO.md` para o fechamento diagnóstico 150.

## 9. Decisão final registrada (append-only)

Aceita a recomendação: a quarta fronteira `documental×clarificar` está
**ENCERRADA como remédio deste problema** — não "pendente de autorização".
Nenhuma extensão de slots/gerador, nenhuma alteração de cotas, threshold,
origem, amostras, plano ou anotações. O 150 segue como diagnóstico
`NAO_PROMOVIDO` em `../fechamento_diagnostico_150/`; failclosed e gate oficial
(Pearson não corrigido, 0,15, primeiro componente) permanecem ativos.

Bug de medição confirmado e conflito desenho/gate comprovado; **dano à NLU
não demonstrado**. `y_all_components` é estimand diagnóstico distinto do probe
primário. Contraprova das três fronteiras com cotas `4/5/6`:
`9/4/5/6/6` + síntese `21/26/25/24/24` → V = `0,13944333775567924 ≤ 0,15`,
mostrando que a nova aresta não é necessária — **não adotada nem autorizada
para mudar cotas**. Registro também que minha exigência anterior de `V=0`
escalou indevidamente o requisito `≤0,15`, e que a restrição do gerador a
ambiguidades analíticas não prova que a rubrica K5 rejeite `clarificar`
documental. Revisão prospectiva do propósito do gate só antes de NOVA reserva;
fine-tuning permanece objetivo, sem execução autorizada neste turno.
