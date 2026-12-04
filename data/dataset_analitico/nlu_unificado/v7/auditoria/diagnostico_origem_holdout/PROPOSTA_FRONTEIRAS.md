# Proposta prospectiva — quebrar o confundimento das fronteiras de pares mínimos

Documento de decisão **não implementada**. Nenhuma linha de código do
planejador foi alterada; nenhum plano, gabarito, anotação, origem ou o
consolidado de 150 itens foi tocado; nenhuma chamada LLM foi feita.

## 1. Problema em uma linha

`planejador_blueprints.py:50-54` define apenas três fronteiras; `executar`
aparece em duas delas. Com os 15 pares do plano, a incidência do primeiro
componente nos itens `v7_par_minimo` é `10/5/5/5/5` em vez de `6/6/6/6/6`.
Como o gate cruza exatamente o primeiro componente textual com `origem_dado`,
o confundimento é introduzido pelo plano, não pelo texto gerado. O probe
oficial de 150 (`4f22791`) deu V=0,16666666666666669 e `NAO_PROMOVIDO`,
confirmando que completar os pendentes não resolve.

## 2. Evidência de código (CodeGraph)

- `_FRONTEIRAS_PARES_MINIMOS_ASCII` — `planejador_blueprints.py:50-54`, único
  chamador em `_fronteiras_canonicas()` (`:76-79`), que realimenta
  `_planejar_pares_minimos_cruzados()` (`:1009-1068`).
- `_coletar_celulas_fronteira` (`:979-993`) exige que **ambas** as decisões da
  fronteira existam na mesma célula `(aridade, topologia)`.
- `_selecionar_pares_rodizio` (`:996-1006`) distribui os pares por célula até
  um teto por fronteira.
- `_construir_reserva_par` (`:917-976`) trata `documental` explicitamente
  (proibição de ordem reversa em certas topologias, pool de agravos com
  âncoras) e é genérico quanto ao par de decisões.
- `_validar_par_unico` / `auditar_pares_minimos` (`:1077-1104`) exigem que os
  dois membros divirjam apenas na decisão-índice, com `canal`,
  `modo_relacao`, `template_id`, `familia_id`, aridade e topologia idênticos.
- `tests/test_corpus_planejador_realizador.py:291-302` **afirma a presença**
  das três fronteiras legadas; portanto elas devem ser preservadas.
- `docs/adr/ADR-007-nlu-v7.md:75` exige o mesmo `canal`/`modo_relacao` em
  pares mínimos e fatorial balanceado; `:76` exige descarte atômico de pares
  incompletos.

## 3. Aritmética de cotas

`n_pares_total = max(3, int(150 * 0.20 // 2)) = 15` (`:1030`). Cada par
consome uma tarefa de cada uma das duas decisões; 15 pares = 30 itens. Exigir
incidência 6 por decisão equivale a um multigrafo de 15 arestas com grau 6 em
cada um dos 5 vértices.

Menor mudança que preserva as três fronteiras legadas (testes) e adiciona uma
única fronteira nova, sem tocar em `executar` nas novas arestas:

| Fronteira | Pares (cota) | Origem da cota |
|---|---:|---|
| `executar` × `documental` | 3 | legada, reduzida de 5 |
| `executar` × `clarificar` | 3 | legada, reduzida de 5 |
| `fora_escopo` × `nao_respondível` | 6 | legada 5 **+ 1 par novo** (5+1=6, não 5+3) |
| `documental` × `clarificar` | 3 | **nova fronteira** |
| **Total** | **15** | 30 itens |

**Contagem de trocas (conferida):** pares por fronteira
`5→3 (−2)`, `5→3 (−2)`, `5→6 (+1)`, `0→3 (+3)`; soma `−2−2+1+3 = 0`, logo
15 pares. Incidências do primeiro componente nos pares:
`executar 10→6 (−4)`, `documental 5→6 (+1)`, `clarificar 5→6 (+1)`,
`fora_escopo 5→6 (+1)`, `nao_respondível 5→6 (+1)`; soma `−4+1+1+1+1 = 0`.

Tabela `v7_par_minimo = [6,6,6,6,6]`. **Não basta trocar os pares e afirmar
que a síntese permanece 120:** para manter a cota de 30 por decisão, a síntese
tem de passar de `[20,25,25,25,25]` para `[24,24,24,24,24]`, ou seja
`executar +4` e `documental/clarificar/fora_escopo/nao_respondível −1` cada
(soma zero; total 120 e alvo 150 inalterados). **V = 0,000000** para essa
tabela equilibrada, com o mesmo estimador não corrigido e o mesmo teto 0,15
(cálculo em `scripts/reproduzir.py`/`/tmp/opencode/diag_fronteiras.py`).

Alternativas maiores, listadas apenas para contexto: ciclo de 5 fronteiras com
3 pares cada (remove fronteiras legadas e quebra os testes) ou 6 fronteiras
completas entre as quatro decisões não-`executar` (mais mudança semântica).
A opção da tabela é a menor.

## 4. Viabilidade de células e cotas (simulação somente-leitura)

Cálculo em `/tmp/opencode/diag_quota_sim.py`, sobre as 150 anotações
publicadas em `retentativa_holdout_sem_revisao/` (nenhuma escrita), replicando
`_coletar_celulas_fronteira` + `_selecionar_pares_rodizio` com as cotas acima:

```
executar|documental:        teto=3 obtidos=3 cells=9
executar|clarificar:        teto=3 obtidos=3 cells=9
fora_escopo|nao_respondível: teto=6 obtidos=6 cells=9
documental|clarificar:      teto=3 obtidos=3 cells=9
total pares 15 itens reservados 30
incidencia: documental=6 clarificar=6 executar=6 fora_escopo=6 nao_respondível=6
EXIT=0
```

Contagem marginal por fronteira (13 células com ambas as decisões; 27-29 pares
disponíveis) está em `/tmp/opencode/diag_fronteiras.py` (EXIT=0). Ou seja, a
viabilidade geométrica/cota não é obstáculo; **o teto uniforme atual
(`ceil(15/4)=4`) não serve** — com 4 fronteiras ele geraria 16 pares. Um novo
plano precisa de **cotas explícitas por fronteira** `(3,3,6,3)`.

## 5. Licitude semântica (critérios de autoria)

- A fronteira `documental` × `clarificar` é suportada mecanicamente:
  `_construir_reserva_par` já trata a presença de `documental` e
  `_materializar_componente_blueprint` já seleciona âncoras documentais
  (`recursos/ancoras_documentais.py`) e motivos CLAMBER de `clarificar`
  (`recursos/clarificacao_ood.py:MOTIVOS_CLARIFICAR_CATALOGO`). A invariante
  de par mínimo (`:1077-1096`) permanece a mesma: diferir só na decisão-índice,
  com canal/modo/template/topologia idênticos.
- Não existe um catálogo explícito de "contrastes permitidos" além da própria
  tupla de fronteiras. Portanto a **licitude semântica da nova fronteira é
  plausível, mas não comprovada por regra escrita**. Ela exige aceitação da
  rubrica/autoria em novo protocolo versionado.
- Se a rubrica considerar `documental` × `clarificar` ilícito como contraste
  mínimo, **não existe correção que preserve simultaneamente as três
  fronteiras legadas, 15 pares e incidência 6 por decisão sem alterar a
  semântica de par mínimo**; nesse caso a ação correta é não proceder e pedir
  autorização, não redefinir o gate.

## 6. Recomendação executável (escopo e consequências)

**Recomendação:** abrir um **novo plano versionado** (ex. `E0.3`/versão de
desenho subsequente) que (i) preserve o desenho legado e o identificador dos
150 itens atuais; (ii) registre cotas por fronteira `(3,3,6,3)` com a nova
fronteira `documental` × `clarificar`; (iii) mantenha `incluir_origem=True`,
estimador não corrigido, teto 0,15, primeiro componente textual e cotas de
30 por decisão; (iv) submeta a mudança a novo protocolo, planejamento e
revisão de cego, **sem presumir de antemão quantos textos são reaproveitáveis**.

**Escopo mínimo honesto (sem inventar matches):** a troca de cotas remove
8 itens dos pares (`4 executar`, `2 documental`, `2 clarificar`) e exige
8 itens novos nos pares (`3 documental`, `3 clarificar`, `1 fora_escopo`,
`1 nao_respondível`), além de alterar 4 posições da síntese (`+4 executar`,
`−1` em cada outra decisão). Alguns itens existentes poderiam, em princípio,
ser **realocados** entre pares e síntese, mas isso só pode ser decidido por um
novo planejamento que verifique a invariante (mesmo `canal`/`modo_relacao`/
`template_id`/`(aridade, topologia)`, divergência apenas na decisão-índice).
**Não foi verificado aqui e não se afirma que "basta rerealizar os pares"**:
se a realocação falhar, será necessária nova redação também na síntese.

**Consequências:** a tabela planejada passa a `[6,6,6,6,6]` /
`[24,24,24,24,24]` e o gate, sob o mesmo estimador/teto, tem V=0 na tabela
equilibrada (a realização real pode flutuar); o legado permanece intacto para
auditoria. O **alvo continua 150** e as cotas por decisão continuam 30, mas a
**composição muda** — não há ampliação autorizada, e a existência de
artefatos de reserva/controle não autoriza nova geração, promoção ou reserva.

**Não fazer:** trocar estimador ou teto; remover `origem_dado` do gate;
excluir amostras; relabel de origem; reinterpretar gabaritos; alterar o 150
existente; reexecutar as mesmas redações como "novo" desenho; implementar a
mudança de planejamento sem autorização.

**Distinção final:** o failclosed de proveniência (`0ae9c60`) e a persistência
do campo canônico (`4f22791`) corrigiram um **bug de instrumentação** — o
gate passou a medir o que já estava especificado. O confundimento das
fronteiras é uma **decisão metodológica de desenho**; corrigi-lo é mudança
científica que depende de autorização e novo protocolo, não de ajuste
automático de código.

---

## 7. RETIRAÇÃO APENDICE — bloqueio de realizabilidade confirmado (não implementar)

Registro **append-only**: o que se segue corrige as seções 3, 5 e 6 deste
documento sem apagar o texto anterior. A cota `fora_escopo×nao_respondível =
legada 5 + 1` e a aritmética `−2−2+1+3 = 0`, a incidência `−4+1+1+1+1 = 0` e
a necessidade de rebalancear a síntese para `[24,24,24,24,24]` **permanecem
corretas**. O que cai é a afirmação de que a fronteira
`documental×clarificar` é realizável no contrato atual.

### Evidência (Blueprint/sorteio, não apenas schema da anotação)

- `recursos/clarificacao_ood.py:345-350`: `documental` exige
  `ancora_manual` + `tema_documental` e proíbe `motivo_ambiguo`;
  `:351-356`: `clarificar` exige `motivo_ambiguo`, `tipo_ambiguidade`,
  `slot_ausente_ou_ambiguo` e **proíbe `ancora_manual`**.
- `recursos/sorteio.py:256-262`: `_preencher_slots_clarificar` seleciona
  motivos apenas com `slot_alvo in _SLOTS_PREENCHIDOS_EXECUTAR_POR_DENSIDADE`
  (agravo, métrica, local, período, subgrupo) — não há slot de documento.
- `recursos/sorteio.py:449-458`: `_validar_slots_clarificar` exige que
  `slot_ausente_ou_ambiguo` pertença aos slots de `executar` e que ele não
  venha preenchido.
- `realizador/validacao.py:429-439,486-498`: o processamento liga
  `evidencias_citadas` a `slots.ancora_manual` de componentes documentais;
  uma perna `clarificar` sem âncora não pode carregar a referência omitida
  como `tema_documental`.
- Experimento somente em memória, `/tmp/opencode/diag_realizabilidade.py`
  (EXIT=0): um slots `clarificar` com
  `slot_ausente_ou_ambiguo="tema_documental"` é rejeitado com
  `ValueError: slot_ausente_ou_ambiguo 'tema_documental' não é exercido em executar/media`,
  tanto com `motivo_ambiguo="referente_documental_sem_ancora"` quanto com
  `tema_documental` preenchido. Nenhuma regra, gabarito ou modelo foi alterado.
- `referente_local_sem_ancora` (`clarificacao_ood.py:92-97`) é ambiguidade
  de **localidade** entre slots de `executar`; não é ambiguidade documental.
  A conclusão anterior de "suporte mecânico" baseou-se apenas no schema final
  (`ComponenteNLU`, `particoes.py`), que é insuficiente: a cadeia de
  construção do blueprint impõe restrições que o schema final não vê.

### Veredito e opções (decisão do usuário, não implementação)

1. **Estender o contrato (OPT-IN, exige autorização/ADR):** novo motivo CLAMBER
   documental, por exemplo `referente_documental_sem_ancora`, com
   `tipo_ambiguidade="referente"`, `slot_alvo="tema_documental"` (ou novo slot
   `referencia_documental`) e ≥2 `leituras_possiveis` (documentos distintos);
   `_preencher_slots_clarificar` e `_validar_slots_clarificar` precisariam
   aceitar esse slot; `EspecificacaoIntencao["clarificar"]` precisaria
   admiti-lo; e o `realizador/validacao.py` precisaria tratar a perna sem
   âncora sem enfraquecer a exigência de evidência da perna documental. Isso
   **muda o contrato semântico**, não é ajuste de cota.
2. **Manter as três fronteiras legadas e emendar o gate** (por exemplo,
   declarar a origem como checagem de desenho com calibração/critério
   dependente de n) — muda a avaliação, também exige autorização explícita;
   **não implementado**.
3. **Não proceder**: manter o 150 como diagnóstico retrabalhado
   (`../fechamento_diagnostico_150/`) e não promover. É o estado atual.

O nome de perfil `E0.3` com namespace `bp_e03/raiz_e03/fam_e03/pm_e03` e
hashes legados idênticos, proposto pela lane de código, **não é adotado aqui**:
depende da resolução semântica acima. Geração de 1000 segue sem autorização.

---

## 8. DECISÃO REGISTRADA (aceita pelo usuário) — quarta fronteira ENCERRADA

A fronteira `documental×clarificar` está **ENCERRADA como remédio deste
problema**. Não está "aguardando autorização": foi **retirada do conjunto de
soluções** para a reprovação de `cramers_v_origem`. Não haverá extensão de
slots, novo motivo CLAMBER documental, nem alteração do gerador/blueprint por
conta deste gate. As seções anteriores permanecem como histórico; esta é a
decisão que as encerra.

Estado preservado, sem alteração nesta tarefa:

- o consolidado de 150 continua **diagnóstico retrabalhado**, em
  `../fechamento_diagnostico_150/`, `status = NAO_PROMOVIDO`;
- o gate de proveniência **failclosed** permanece;
- o gate oficial permanece com `incluir_origem=True`, Cramér's V de Pearson
  **não corrigido**, teto **0,15** e **primeiro componente textual**;
- nenhum limite foi elevado, nenhuma origem ou amostra foi excluída, nenhum
  retry ou nova reserva foi executado, nenhuma geração de 1000 foi autorizada.

### Distinções que a decisão registra

1. **Bug de medição confirmado ≠ dano à NLU demonstrado.** A falha estava na
   instrumentação/na proveniência lida pelo gate (corrigida por `0ae9c60` e
   pelo mapa canônico de 150). O conflito entre o desenho de fronteiras e o
   gate está comprovado por contagem. **Não há evidência de que a NLU v7
   esteja prejudicada**; este diagnóstico não mede desempenho do modelo.
   **Dano à NLU: não demonstrado.**
2. **Associação estrutural ≠ inferência.** A tabela descreve associação
   estrutural; p-valores e permutações por item não estabelecem validade
   inferencial neste desenho com pares e alocação planejada. Não inferir
   ausência de efeito.
3. **`y_all_components` é estimand distinto.** O V usando todos os componentes
   não é o probe primário e não substitui o gate de primeiro componente; foi
   apenas diagnóstico.
4. **Contraprova das três fronteiras (oracle independente, leitura):** com
   cotas `4/5/6` sobre as três fronteiras legadas, a incidência nos pares é
   `9/4/5/6/6` e a síntese é `21/26/25/24/24` (colunas `30/30/30/30/30`),
   resultando **V = 0,13944333775567924 ≤ 0,15**. Isso demonstra que a quarta
   fronteira **não é necessária** para satisfazer o teto. **Não foi adotada e
   não há autorização para alterar cotas**: nenhuma recontagem, replanejamento
   ou redação foi feita por causa disso; o 150 permanece como está.
5. **Correção da minha própria exigência:** formulei a proposta anterior como
   meta `V = 0`, o que **escalou indevidamente** o requisito real, que é
   apenas `V ≤ 0,15`. O limite fixo não foi alterado.
6. **Gerador restrito ≠ rubrica.** O gerador de blueprints hoje só produz
   ambiguidades de `executar`; isso **não demonstra** que a rubrica K5 não
   admita `clarificar` com intenção documental. É uma limitação da ferramenta
   de construção, não uma proibição semântica provada — e ainda assim a
   quarta fronteira fica encerrada como remédio deste gate.

### Encaminhamento futuro (somente registro)

Uma **revisão prospectiva do propósito do gate** pode ser aberta **antes de
qualquer NOVA reserva**, se houver justificativa científica nova. Isso não
autoriza, agora, outro retry, elevar o teto, excluir origem, alterar cotas ou
reabrir a quarta fronteira. O desenvolvimento de fine-tuning segue como
**objetivo**, sem execução e sem autorização de execução neste turno.

A emenda `E0.3` não fica registrada como próxima ação aprovada.
