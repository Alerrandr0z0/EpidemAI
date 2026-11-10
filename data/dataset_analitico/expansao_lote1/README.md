# Lote 1 — rascunhos em quarentena

Esta área é independente de `v0`: contém candidatos sintéticos em quarentena, não é export de treinamento e não altera os 60 exemplos nem suas partições. Há 100 candidatos; alguns receberam conferência documental por agente, mas todos têm pendências. Revisão de spans e inspeção de equivalência familiar ainda estão pendentes; não ingerir estes arquivos no treinamento.

## Inventário consultado sem acessar o conteúdo do teste

Em `v0/release/treino.jsonl`: 35 unidades, 22 famílias, 26 executar, 6 clarificar, 2 nao_respondível, 1 fora_escopo. Desenvolvimento: 13 unidades, 9 famílias, 11 executar, 1 clarificar, 1 fora_escopo. As evidências existentes constam em `v0/evidencias.jsonl`; as de data, território, escopo, cobertura e incidência estão marcadas conferidas por agente. `ev-semana-notificacao-conflito` está pendente e não é usada aqui. As fontes devem ser reconsultadas antes de promover um exemplo; os rótulos abaixo são hipóteses, não revisão especializada.

## Reserva provisória por família

As famílias `exp1-t01` a `exp1-t08` foram reservadas para **treino**, antes da redação das perguntas deste arquivo. Uma família por situação; a separação é provisória porque comparações com as famílias existentes, inclusive as reservadas, precisam ser realizadas por uma verificação isolada sem expor o conteúdo de teste ao processo de geração. Se houver colisão entre famílias, não liberar até resolver, sem alterar a partição v0 nem transferir casos de teste para treino. IDs e atribuições não comprovam independência semântica.

Cada item em `rascunhos.jsonl` usa o contrato `Exemplo` 0.2.0 e mantém pendências explícitas; os estados e spans variam por item. As justificativas citam tanto a política do piloto quanto as evidências: uma política de produto não é uma afirmação normativa dos guias. Validação estrutural não comprova correção semântica.

Reserva anterior à redação do próximo sublote: `exp1-t09` a `exp1-t20` destinados provisoriamente a treino. Esta reserva não confirma novidade ou independência em relação às famílias de v0; qualquer colisão deve ficar em quarentena até resolução.

Reserva anterior à redação do sublote executável: `exp1-t21` a `exp1-t30` destinados provisoriamente a treino, sujeitos à mesma auditoria de colisões. Não usar os rascunhos até a revisão documental e a auditoria das famílias.

Reserva anterior à redação do sublote seguinte: `exp1-t31` a `exp1-t40`, provisoriamente treino, com auditoria de equivalência pendente e sem alterar as partições v0.

Reserva anterior ao sublote `exp1-t41` a `exp1-t50`: treino provisório, sujeito à mesma auditoria de equivalência entre famílias e ao bloqueio de liberação.

Reserva anterior ao sublote `exp1-t51` a `exp1-t60`: treino provisório. Agrupamento com famílias existentes e entre os próprios candidatos deve ser auditado antes de qualquer liberação.

Reserva anterior ao sublote `exp1-t61` a `exp1-t70`: treino provisório, sujeito à auditoria de famílias e à revisão documental antes de uso.

Reserva anterior ao sublote `exp1-t71` a `exp1-t80`: treino provisório, sem presunção de independência dos cenários ou de compatibilidade com famílias v0; a auditoria pode exigir realocação dos rascunhos sem mover unidades v0.

Reserva anterior ao sublote `exp1-t81` a `exp1-t90`: treino provisório, condicionado à revisão das fontes, anotações e conflitos de família.

Reserva anterior ao sublote `exp1-t91` a `exp1-t100`: treino provisório; a auditoria pode determinar agrupamento com famílias anteriores ou quarentena permanente.

O arquivo contém 100 candidatos em quarentena, mas a contagem por ID não representa 100 famílias independentes: há variações próximas sobre incidência, cobertura e orientação individual. A reserva individual de IDs de família não substitui agrupamento semântico. A auditoria posterior identificou pares de moldes executáveis semelhantes e conflitos com partições v0; consulte `AUDITORIA-INICIAL.md`. Nenhum candidato foi liberado.
