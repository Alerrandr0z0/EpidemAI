# Escopo inicial dos verificadores

O CI e os comandos locais usam o mesmo escopo incremental, ainda incompleto:

- `make lint`: regras Ruff E9, F63, F7 e F82 em `src`, `tests` e
  `experiments`. As demais regras configuradas no `pyproject.toml` não são
  ainda gate de CI; a execução integral acusou 155 ocorrências nesta rodada.
- `make type-check`: Mypy em `config.py`, `guard.py`, `context.py` e
  `telemetria.py`, sem seguir imports. Não implica tipagem de todos os
  módulos; a execução integral acusou 76
  erros em 22 arquivos nesta rodada.
- `make format-check`: somente `tests/test_llm_tipagem_regressao.py`, como
  primeiro arquivo formatado. A formatação do restante deve ser feita em
  alterações separadas das funcionais, antes de ampliar esse gate.

Essa delimitação não deve ser descrita como lint, tipagem ou formatação
completos do projeto. Para medir a dívida integral, execute
`uv run --locked --all-extras ruff check src tests experiments`,
`uv run --locked --all-extras ruff format --check src tests experiments` e
`uv run --locked --all-extras mypy src`.

## Auditoria de dependências

Em ambiente isolado Python 3.12, `pip-audit --path <site-packages>` não
encontrou vulnerabilidades conhecidas entre os pacotes consultados. Contudo,
`epidemai`, `torch==2.15.0+cpu` e `torchvision==0.29.2+cpu` foram pulados
por não serem encontrados no PyPI com essas versões. Não se trata de uma
aprovação de segurança desses três pacotes: é necessária auditoria de outra
fonte para as variantes CPU e revisão do próprio código do projeto.
