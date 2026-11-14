# Limpeza e Organização da Codebase — Design

**Data:** 2026-11-05
**Status:** aprovado (opção A da conversa de brainstorming)
**Plano vigente:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md` (backlog de fechamento de qualidade; não reiniciar limpeza já implementada).

## Intenção

A base está estável (776 testes verdes, contratos HTTP congelados). O objetivo
agora é reduzir superfície operacional e dívida estrutural sem alterar
comportamento: remover dependências e código mortos, tirar artefatos pesados do
Git, organizar documentação histórica, endurecer a tipagem de forma incremental
e eliminar uma duplicação real de código.

## Objetivos

- Remover dependências declaradas sem uso real.
- Remover código morto comprovado por ausência de chamadas de produção.
- Impedir regressão por meio de testes de guarda (dependências, artefatos, links).
- Reduzir o repositório versionado em ~48 MB de artefatos experimentais.
- Separar documentação viva de documentação histórica.
- Aumentar a cobertura de `mypy` estrito de 4 para 10 módulos.
- Eliminar a duplicação da fábrica de cross-encoder entre `retrieval` e `deepsearch`.

## Não-objetivos

- Não alterar rotas, payloads ou contratos HTTP.
- Não alterar defaults clínicos, medições ou comportamento de recuperação.
- Não reescrever `PENDENCIAS.md` (diário de medições) nem os PDFs do corpus.
- Não dividir `api.py`, `deepsearch.py` ou `estado_conversacional.py` em vários módulos.
- Não trocar `uv`, `ruff`, `mypy` ou o pipeline de CI.

## Anti-objetivos

- Remover algo apenas porque um `grep` superficial não achou — `lxml` é usado
  como string (`BeautifulSoup(html, "lxml")`) e `torchvision` vem do `docling`.
- Deixar a suíte vermelha em qualquer commit intermediário.
- Arquivar documentação sem atualizar as referências em código/README.
- Refatorar e mudar comportamento no mesmo commit.

## Restrições

- Python `>=3.12`; ambiente hermético com `uv --locked --all-extras`.
- Suíte completa: 776 testes (773 rápidos + 3 marcados).
- Um commit por tarefa, Conventional Commits.
- Branch de trabalho: `chore/limpeza-codebase`.

## Abordagens consideradas

- **A — Incremental por camadas (escolhida):** dependências → código morto →
  higiene do repositório → docs → tipagem → um refactor. Cada camada tem teste
  de guarda e pode ser revertida isoladamente.
- **B — Big-bang:** uma branch, tudo de uma vez. Mais rápido, mas dependências
  indiretas e links quebrados só aparecem no fim.
- **C — Só higiene:** sem tipagem e sem refactor. Menor risco, mas não paga a
  dívida estrutural.

## Decisões travadas

| Item | Decisão | Motivo |
|---|---|---|
| `fastembed` | remover | nenhum import no código; só aparece em planos antigos do ColBERT |
| `onnxruntime` | mover para o extra `dev` | importado apenas por `experiments/`; produção não usa |
| `torchvision` | manter | `docling` depende; `tool.uv.sources` fixa o índice CPU |
| `lxml` | manter | parser passado por string ao BeautifulSoup em `deepsearch.py` |
| `scipy` | manter | HippoRAG é código de produção desligado por flag, mas suportado |
| `tool_definition.py` | remover | só um teste o importa; nenhum caminho de produção |
| `data/sweep/*.db` e `cache/*.npy` | destrackear | 48 MB de artefatos reproduzíveis; não referenciados |
| `PENDENCIAS.md` | manter na raiz | documento vivo de medições, referenciado pelo README e pelo config |
| Docs datados de 2026-11 | mover para `docs/archive/2026-11/` | são registros pontuais, não documentação de uso |
| Planos/specs superpowers até 2026-10-31 | mover para `docs/archive/superpowers/` | histórico concluído |
| Mypy estrito | +`index_contract`, `db_utils`, `registro_campos`, `campos_ativos`, `query_spec`, `compat` | passam ou exigem correções triviais |
| Cross-encoder | extrair `criar_cross_encoder` para `reranker.py` | remove duplicação entre `retrieval` e `deepsearch` |

## O que fica para quem implementa

- A ordem das tarefas do plano.
- O corpo exato dos testes de guarda (o plano dá nome, asserções e valores).
- A decisão de estilo dentro de cada assinatura definida.
