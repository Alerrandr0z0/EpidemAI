# Progresso — NLU unificado e pedidos mistos

> Fotografia histórica da entrega de software, **não** conclusão do objetivo de dados/treino/avaliação e não checklist ativo. Estado atual exclusivamente em `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`.

**Plano vigente:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`; o escopo abaixo é a fotografia histórica da infraestrutura.
**Escopo vigente:** software experimental, revisão por IA autorizada pelo usuário em substituição ao gate humano. Não confundir isso com adjudicação especializada ou desempenho confirmado.

## Entregas

| Task | Entrega de software | Estado |
|---|---|---|
| 1 | Distribuição/documentação e sorteio reprodutível | Implementados; protocolo reconciliado para n fixo, não quotas sequenciais |
| 2 | Contrato versionado, Unicode, offsets e DAG | Implementado com validação estrita |
| 3 | Revisão, proveniência IA e reserva por papel | Implementados; IA libera `exploratorios`, não aprovação humana |
| 4 | Tokenização sem truncamento e encoder compartilhado | Implementados; spans podem cruzar blocos |
| 5 | Inferência em duas passagens e resolução parcial | Implementadas sem fornecer spans ouro à inferência |
| 6 | Treino, seleção de época, calibração e checkpoint | Integrados; testes com encoder/tokenizer falsos em CPU |
| 7 | Métricas de spans/decisões/arestas e apresentação | Implementadas; estrutura e conteúdo apresentados separadamente |

**Estado final:** implementação de software experimental concluída no escopo vigente. Revisão independente por IA realizada; cinco achados corrigidos e cobertos por regressões RED→GREEN. A suíte completa protegida pós-correção passou, sem falhas inesperadas. Não há achado de software conhecido adiado nesta revisão; não confundir a entrega com corpus/modelo real validado.

## Alterações de decisão

- Validação humana dispensada explicitamente pelo usuário. Revisão IA é rotulada como tal; não foram inventados responsáveis, sessões ou rótulos de corpus.
- Desenho sequencial por classe foi retirado; não há reposição silenciosa, quota pós-resultado ou garantia de 618 por classe.
- Intervalos são referências nominais aproximadas apenas sob declaração IID com n fixo; sem declaração há somente contagens. Não certificam verdade dos rótulos, independência, cobertura exata ou segurança clínica.
- A loss de seleção usa spans previstos com associação exata e penalidade explícita de omissão; ouro só supervisiona o treino. Melhor época é restaurada antes da calibração no novo desenvolvimento.
- Manifestos e conteúdo são verificados antes de carregar pesos. Arquivos de outros papéis não são abertos; treino usa snapshots dos bytes conferidos. Diretório de saída não vazio é recusado.
- Novos módulos `inferencia_nlu.py` e `ciclo_nlu.py` mantêm essas responsabilidades fora do CLI.
- `grafos_nlu.py` centraliza ordenação iterativa; a correção mínima alcançou também o contrato e o resolvedor mistos existentes para suportar cadeias profundas sem recursão, mantendo os estados e a ordem de apresentação.

## Verificações

- Testes novos cobrem ciclos, offsets acentuados, abstenções, excesso de tokens, classes/arestas, gradientes compartilhados, resto de acumulação, preflight adversarial, restauração da melhor época e calibração.
- CLI `--help`: executado com sucesso, sem baixar pesos.
- Ruff direcionado aos módulos e testes novos: sem erros.
- Pós-correção dos achados, testes direcionados: **121 passed** em 9,90 s. Ver `2026-11-10-nlu-unificado-revisao.md` para achados, reclassificação e testes correspondentes.
- **Verificação final pós-correção:** `PYTHONPATH=/tmp/opencode:$PYTHONPATH uv run pytest -p reserva_guard -q` → **1097 passed, 30 skipped, 1 xfailed, 2 warnings**, em 98,29 s. As 30 omissões incluem a proteção das reservas e não foram contadas como testes executados. Logs integrais no ledger local, arquivo `suite-final-protegida.log`.
- Suíte completa protegida: `PYTHONPATH=/tmp/opencode:$PYTHONPATH uv run pytest -p reserva_guard -q` → **1090 passed, 30 skipped, 1 xfailed**, em 205,25 s. Os skips incluem proteção de dados históricos; não representam esses testes como executados. Duas advertências de dependências (Starlette/httpx e fork multithread) permanecem, sem falhas de testes.
- Rótulos/gabaritos históricos não são abertos para construir fixtures ou resolver falhas.

## Operações futuras, não realizadas nesta entrega

Gerador populacional G e corpus real não existem neste plano de software. Seu código/hash, probabilidades condicionais, fontes e n elegível precisam ser registrados antes de gerar dados; sem isso não há inferência populacional. Um gerador ou corpus fictício não será declarado pronto só para fechar checklist.

Não foram executados: piloto real, treino de DeBERTinha pré-treinado, GPU, confirmação, publicação ou integração na API. A suíte usa apenas pequenos encoders falsos e dados novos temporários. Treino real continua exigindo autorização específica no CLI; GPU é opt-in separado. V0/v1 e quarentena permanecem intocados.

## Documentos de uso

- Protocolo coerente vigente: `docs/superpowers/specs/2026-11-10-nlu-populacao-anotacao.md`.
- Estado legível por máquina: `data/dataset_analitico/nlu_unificado/protocolo.json`.
- Interfaces, CLI e limitações: `docs/nlu-unificado-experimental.md`.
- Decisões e revisão: `.superpowers/sdd/2026-11-10-nlu-unificado-implementacao-avaliacao/progress.md` (ledger local preservado, sem commits automáticos).
