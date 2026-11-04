# Revisão de pendências — 2026-11-04

## Rastreabilidade e limites

As medições abaixo usam o commit-base `79f419ea1590bd9e17fb202495a4e29827dcf4c9`
com alterações locais não commitadas (`worktree_dirty: true`). Não representam
um commit limpo. Os artefatos registram também entradas e metadados disponíveis.
Para identificar os fontes da medição inicial, os SHA-256 são:

| Arquivo | SHA-256 |
|---|---|
| `src/epidemai/guard.py` | `61770da3659be861ed59db22ac827b150678c6945e7fcc12ad46e360a9dd6f0d` |
| `experiments/avaliar_evidencia.py` | `f1a7af749277bab00dbc5ff29aaea48b7dd6bb5532ec392aea8214080d92898f` |
| `experiments/benchmark_estagios.py` | `387994f663e180b74d132f6e0832f36e7db9002f42ee112bd207ffd6c3a63c62` |
| `data/avaliacao_evidencia_v1.json` | `80a9f843eb13e652e67810fd9910dc8f4b0a36087cc8f015e7535ab5f16bfd32` |

Não se trata de avaliação independente de generalização: o conjunto é de
desenvolvimento. O LLM estava indisponível; nenhuma conclusão sobre geração
ou TTFT é possível. O uso de hardware e caches locais limita comparações.
Os hashes de contexto são rastreadores, não anonimização: permitem correlação
e confirmação de textos conhecidos. O relatório com contextos explícitos
contém texto integral dos guias e só deve ser publicado após revisão do seu
conteúdo; a opção é desligada por padrão.
O snapshot SQLite é calculado após a recuperação; não prova que um banco
modificado simultaneamente tenha permanecido estável durante toda a execução.
Identificadores de modelos remotos, por si só, não fixam revisão ou cache.

## Avaliação clínica

`data/sweep/avaliacao_revisao_2026-11-04.json` contém a execução da rubrica
1.1: **17/20** contextos completos, cobertura macro **91,2%** e micro
**91,3%**; no conjunto congelado de respostas, guard **9/9** e fatos completos
**2/4**. Persistem lacunas sobre pós-covid, influenza e leptospirose; não se
deve interpretar esse resultado como segurança clínica garantida.

Após a revisão adicional de sinais e frações, a execução atualizada em
`data/sweep/avaliacao_revisao_final_2026-11-04.json` manteve os mesmos totais.
Ela registra os contextos completos dos guias, hashes dos contextos, das
anotações, das respostas, do snapshot SQLite e dos artefatos OpenVINO locais.
Os SHA-256 dos fontes dessa execução são `guard.py`:
`71e750ea8227f6f370d9931058b096187ac331500cdaad7a932dee4bc62b513a`
e `avaliar_evidencia.py`:
`107169e856da8ce0261616d6cdd81e76bbeca7a0346d9114a4a8ff2c936d96af`.

## Benchmark e memória

`data/sweep/benchmark_revisao_2026-11-04.json` contém as amostras por worker.
Com afinidade às CPUs 0,2,4,6, para 1/2/4 processos, respectivamente: p50
quente **1089/1944/4166 ms**, p95 **1195/2143/5040 ms** e throughput
**0,60/0,79/0,80 consultas/s**, incluindo inicialização na janela de throughput.
Essas medições não justificam generalização a outras máquinas.

O profiling executou diretamente o worker com Memray, modo nativo, cinco
perguntas. O resumo exibiu `medir_worker`, `recuperar`, `buscar` e `rerank`;
as estatísticas estão em `data/sweep/memray_revisao_2026-11-04.json`. O
binário completo ficou fora do repositório; seu SHA-256 é
`721a951fec04f14a5bf365127d62cb4cd436889f521b06fef73f8b74af7de0ac`.
O interpretador não tinha símbolos de depuração nativos completos. O perfil
não prova ausência de vazamentos.

## Segurança e dívida de qualidade

Os gates locais são incrementais, não cobrem todo o código; veja
`docs/QUALIDADE_ESCOPO_INICIAL.md`. A auditoria do ambiente principal não
encontrou vulnerabilidades conhecidas nos pacotes consultados, mas não
analisou as distribuições CPU de `torch` e `torchvision` nem o projeto local.
Uma consulta direta à API OSV, ecossistema PyPI e versões exatas
`torch==2.15.0+cpu` e `torchvision==0.29.2+cpu`, retornou listas vazias;
isso não prova que o banco cobre os wheels do índice PyTorch. Elas continuam
exigindo verificação de cobertura por fonte apropriada.

O ambiente de exportação isolado foi sincronizado com lock; `pip-audit` não
encontrou vulnerabilidades conhecidas nos pacotes consultados, mas também
pulou o wheel CPU do Torch. A ferramenta usa uma sobrescrita explícita da
faixa declarada por `optimum-intel` para evitar versões vulneráveis de
`transformers`: ver `tools/openvino-export/README.md`. A exportação offline com
uma amostra e a inferência em lotes pequenos funcionaram, mas não validam a
calibração nem autorizam promoção ao serviço.
