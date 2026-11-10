# Revisão final independente por IA — NLU unificado

> Revisão histórica de software preservada; não valida um corpus/modelo treinado. Plano ativo: `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`.

Revisão read-only em contexto separado, sem acesso a reservas históricas, pesos externos, rede ou GPU. A revisão avaliou os arquivos do workspace (não rastreados), não apenas commits. Foram apontados três Important e dois Minor, sem Critical; a avaliação inicial foi não aprovar antes de corrigir.

Os dois Minor foram reclassificados pelo implementador como Important pelo efeito: uma configuração com hash de outros bytes quebra proveniência; uma entrada dentro do orçamento que lança `RecursionError` quebra a promessa de esclarecimento conservador. Todos os cinco foram corrigidos, não adiados. Não houve segunda revisão: as correções foram verificadas por regressões RED→GREEN e suíte protegida.

| Achado | Correção | Regressão |
|---|---|---|
| Calibração ignorava desbloqueio por aresta omitida | Contar como risco de execução indevida qualquer pré-requisito obrigatório removido, por associação exata dos endpoints | `test_calibracao_conta_desbloqueio_por_aresta_omitida` |
| Revisão IA liberava famílias/IDs duplicados | Recusar duplicidade antes de liberar em qualquer modo | `test_familias_ia_duplicadas_nao_sao_liberadas`, `test_id_duplicado_nao_aprova_duas_vezes` |
| Desacordo IA liberado só com nome de terceiro | Exigir resolução, modelo adjudicador e identificadores distintos dos três contextos, além da identidade do terceiro | `test_desacordo_ia_exige_resolucao_e_terceiro_contexto` |
| Hash de configuração podia diferir dos bytes interpretados | Ler, interpretar e hashear um único snapshot | `test_config_hash_e_valores_usam_mesmo_snapshot` |
| Grafo profundo excedia limite de recursão | Ordenação topológica iterativa compartilhada pelo contrato NLU, decodificador, contrato misto e resolvedor | `test_ciclo_profundo_dentro_do_orcamento_esclarece_sem_recursao`, `test_cadeia_profunda_valida_nao_depende_de_limite_de_recursao`, `test_cadeia_profunda_pode_ser_validada_e_resolvida_sem_recursao` |

Resultado direcionado pós-correção: **121 passed**; Ruff nos módulos e testes pertinentes sem erros. Suíte completa protegida pós-correção: **1097 passed, 30 skipped, 1 xfailed, 2 warnings** em 98,29 s. Skips incluem a proteção das reservas e não são apresentados como testes executados. Nenhuma falha inesperada.

## Julgamentos de escopo

A revisão não avaliou desempenho/tokenizer real ou segurança clínica, gerador futuro e independência semântica de um corpus que não existe nesta entrega, custódia/permissões externas ou validade especializada de rótulos IA. Esses pontos não foram silenciosamente aprovados: não há alegação de que estejam demonstrados. Software experimental não equivale a validação especializada, confirmação estatística ou autorização de uso operacional.

## Estado de integração

Alterações permanecem no worktree atual, sem commits, merge, push ou descarte de trabalho pré-existente. Ledger e logs locais são preservados para rastreabilidade, pois não foram incorporados em commits. Nenhum minor desta revisão foi deixado para depois.
