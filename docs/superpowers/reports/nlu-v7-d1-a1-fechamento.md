# NLU v7 — fechamento diagnóstico da candidata D1-A1

**Estado:** candidata **não promovida**. Nenhum treino, inferência `s42`,
troca de limiar ou alteração do fluxo de aplicação foi executada nesta etapa.

## 1. O que a candidata é

D1 é um pacote isolado de 48 pares mínimos (96 pedidos) que opõe, com a mesma
fonte e a mesma projeção observável:

- o significado documentado de `NDUPLIC_N` (Sinan Net) e de `VACINA`/
  `DT_UT_DOSE` (SIVEP-Gripe);
- uma contagem exata que esses cortes não identificam: casos distintos entre
  linhas sinalizadas com duplicidade e número de doses anteriores à última.

A fonte suplementar do Sinan Net foi admitida apenas na candidata, por resposta
explícita do usuário, sem alterar manifesto canônico nem o treino original.

A versão A1 executou **uma** correção sintática pré-registrada: o contexto
observável passou a integrar a própria oração interrogativa, após vírgula, em
vez de aparecer como enunciado solto separado por `;` ou `:`. Os oito pedidos
do piloto foram preservados byte a byte.

Artefatos:
- `~/.local/state/epidemai/e41-d1-a1.D7xeJA76/`
  (`perguntas.jsonl` SHA-256 `5ddc76ee…`, `ouro.jsonl` SHA-256 `f175e657…`);
- `~/.local/state/epidemai/e41-d1-tier1-a1.F8wL2cQ/`
  (`relatorio.json` SHA-256 `481d9030…`).

## 2. Evidências verificadas

- Estrutura: 96 pedidos, 88 novos, 48 pares de dois membros, 192 spans
  canônicos e saneados, cobertura 4+4 por sistema/estilo/posição, 144
  componentes `documental` e 48 `nao_respondível`, 96 entradas literais
  únicas e zero colisão com os 4.000 registros de treino.
- Replay byte-idêntico e 8/8 testes locais (7 mutações rejeitadas: contexto
  solto, decisão, projeção, fundo, duplicata, par incompleto e validade).
- Custódia: adaptador de oito chaves com 96/96 itens válidos, pares de dois
  membros e zero colisão nos inventários externos opacos. Exportador literal
  somente-máquina: 1.646 hashes opacos de 1.781 registros em 44 fontes
  pinadas; zero colisão com a A1.
- Tier 1 da candidata, com filtro e modelos originais e limiares inalterados
  (`b=0,50`, `nli=0,0` conforme o perfil do runner): **66 aprovados,
  30 em quarentena**, sendo 15 `doc_sem_sustentacao_manual` e 15
  `par_minimo_incompleto`. Resultado por par: **33 aprovados, 15
  quarentenados**. Os oito itens do piloto permanecem aprovados e byte-exatos.
  O veto determinístico que atingia a revisão anterior não apareceu.

Isso é uma melhora em relação à revisão rev1 (62/96 e 31 pares), mas não
atinge o pacote completo exigido pelo pré-registro.

## 3. Decisão

O plano pré-registrou explicitamente: sem descarte, sem redução da cota de
96 itens, sem novo ciclo de paráfrases para perseguir nota e sem treino se
a revisão não passar nos gates. Em 15 pares o cruzador local não encontrou
sustentação para o componente documental mesmo com o excerto próprio
recuperado e pontuado. Portanto **D1-A1 não é admitida ao treino**.

Os 33 pares aprovados não são reaproveitados como candidata reduzida: isso
contradiz o pré-registro e transformaria uma seleção por nota em evidência
confirmatória.

## 4. Por que isso não depende de mais uma reescrita

A ablação com spans e decisões oráculo já estabeleceu um teto contrafactual
para os conjuntos observados:

| Conjunto | Erros | Sem `não respondível` no gabarito | Teto ao corrigir todos os pedidos com `não respondível` |
| --- | ---: | ---: | ---: |
| Holdout 150 | 94 | 29 | 121/150 = 80,7% |
| Reserva 970 | 617 | 224 | 746/970 = 76,9% |

Mesmo a correção perfeita da classe problemática não levaria essas previsões
a 90% de cadeia exata. A causa dominante não é apenas a redação dos pedidos,
e seguir ajustando texto para agradar ao cruzador local repeteria o padrão
das ondas de reparo da reserva, que não transferiram para a métrica alvo.
Nenhum limiar, decoder, política seletiva ou fluxo de aplicação foi mudado
com base nestes dados.

## 5. Revisão cega da A1 — concordância integral

A revisão cega dos 88 pedidos novos foi executada em sessão separada e
congelada antes da leitura pelo autor:
`~/.local/state/epidemai/e41-d1-a1-juizo.blind/` (`judge.jsonl`,
`result.log`, `commands+status`, `SHA256SUMS`, todos os arquivos somente
leitura). Reconciliação pelo autor:

| Métrica | Resultado |
| --- | --- |
| Pedidos | 88/88 |
| Rótulos (`documental` / `nao_respondível`) | 88/88 |
| Spans exatos (início, fim, texto) | 88/88 |
| Dependências e ausência de ambiguidade | 88/88 |

A divergência de spans da revisão rev1 (88/88 alvos) foi, portanto,
eliminada pela correção sintática única da A1. Isso **não** revoga o bloqueio
do Tier 1: os 15 pares seguem sem sustentação documental no cruzador local.
Não foi iniciado treino e não foi aberta nova rodada de reescrita.
