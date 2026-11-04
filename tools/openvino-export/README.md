# Ambiente isolado para exportação OpenVINO

Este projeto `uv` separado mantém `nncf`, `optimum-intel` e `transformers`
fora do ambiente de inferência. O `uv.lock` fixa as dependências e, em Linux,
usa a distribuição CPU do PyTorch. Requer Python 3.12.

Na raiz do repositório, escolha um diretório de saída vazio e execute:

```bash
make export-openvino OUTPUT=/caminho/para/saida-vazia
```

O comando pode precisar baixar o modelo informado pelo exportador. Não altera
o modelo em produção; teste o artefato com os gates de avaliação antes de
promovê-lo. Para um identificador de modelo ou número de amostras diferente:

```bash
uv run --project tools/openvino-export --locked python src/epidemai/openvino_export.py --help
```

O ambiente sobrescreve deliberadamente o limite de versão de `transformers`
declarado por `optimum-intel`: a faixa oficialmente suportada apresenta
vulnerabilidades conhecidas. Esta combinação está fora da matriz suportada
pelo fornecedor. Uma exportação offline com apenas uma amostra e inferências
de lotes pequenos foram verificadas, mas isso não comprova equivalência de
ranking nem segurança para promoção. Use somente modelos confiáveis, realize
calibração completa e execute os testes de acurácia antes de usar o artefato.
O `pip-audit` não auditou a distribuição `torch` CPU por não estar no PyPI.
