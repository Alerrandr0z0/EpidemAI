# Correções do lote 01 — contrato 0.2.0

> Histórico da rodada de correções. O piloto foi depois completado em 60 e as seis últimas pendências resolvidas em [RESOLUCAO-PENDENCIAS.md](RESOLUCAO-PENDENCIAS.md); não usar as antigas contagens de rascunho abaixo como estado atual.

Escopo autorizado: corrigir os problemas da revisão, sem gerar mais 150 exemplos nem alterar o serviço. O relatório anterior permanece histórico. Não há adjudicação humana especializada.

## Corrigido

- Domínios categóricos, tipos de valor e compatibilidade de operador/unidade; booleano não é idade. `valor_metrica` não pode ser filtro nem agrupamento.
- Datas ISO reais, períodos ordenados, limites inclusivos explícitos e identificador de calendário obrigatório para semana epidemiológica.
- Coorte comum, numerador e denominador separados; unidade de fração/percentual explícita. Reanotados `016`–`020`, inclusive a coorte territorial compartilhada.
- Políticas versionadas de ignorados/ausentes, operador `informado` e empates, sem confundir não nulo com bairro conhecido.
- Histórico de perguntas sem interpretação fornecida; origem dos filtros herdados registrada e validada.
- Spans nos 30 candidatos; território ambíguo não é rotulado artificialmente como residência.
- Pares de ranking e etiologia reunidos por família; também unificados os contrastes territoriais e temporais. Validador detecta moldes iguais entre partições após abstração de valores.
- `024` normaliza idosos para >=60 anos conforme política explícita e evidência documental. Não manter clarificação artificial para preservar a quota da categoria.
- Fonte adicional para cobertura vacinal (volume 1, PDF 23) e para necessidade de população no denominador de incidência (volume 3, PDF 177), sem extrapolar silenciosamente fórmula de outro agravo.
- Liberação de alvo NLU separada da disponibilidade no snapshot. Razões de limitação tipadas; só alegação de ausência local exige prova de indisponibilidade local.
- A função pública `particionar` valida isolamento antes de dividir; não se pode contornar a CLI para atravessar famílias/conversas.
- Relatório enumera motivos computados por exemplo; revalidação detecta também modelos mutados após construção.

## Não confundir correção com certificação

As 30 unidades permanecem em rascunho/quarentena para não promover automaticamente dados durante uma migração de contrato. É possível agora realizar sua conferência e liberar alvos documentais sem exigir um banco de pacientes. Não existe treinamento autorizado ou realizado nesta entrega.

Pendências substantivas: calendário epidemiológico de `015`; revisão de transferência metodológica em `026` e `030`; política/metodologia causal e encaminhamento em `027` e `028`; adjudicação do limite observacional em `029`. Condições de redistribuição dos PDFs/trechos ainda precisam ser verificadas antes de publicação externa.

As marcações de spans são alvos semânticos em caracteres: sua presença não garante F1 de entidades, cobertura BIO ou portabilidade entre tokenizadores. O futuro export não deve fornecer `origens_contextuais`, justificativas, gabarito ou metadados de revisão como entrada do modelo.

## Verificação das correções

- Ciclos de regressão observados falhando antes das correções: 15 casos de domínio/datas, quatro de semântica de coortes/políticas, cinco de liberação/isolamento/contexto e o aceite do lote antigo. Após as correções, `uv run pytest tests/test_dataset_analitico.py -q`: **39 passaram**.
- `uv run pytest -q`: **889 passaram**, dois avisos de depreciação já presentes antes das mudanças; 153,12 s.
- `uv run ruff check experiments/dataset_analitico tests/test_dataset_analitico.py`: passou.
- CLI `validar`: 30 candidatos, zero liberados, 30 em quarentena; motivos por ID explícitos. Materialização e recusa de sobrescrita também cobertas pelo teste da CLI.
- Revisão independente somente leitura em contexto separado: nenhum achado Important/Critical remanescente no escopo das correções. Não equivale a adjudicação epidemiológica ou autorização de execução local.
- Menor pendente apontado pela revisão: `fontes.json` ainda descreve as fontes 2 e 4 como não utilizadas e tem seções relevantes vazias, apesar das novas evidências. Isso precisa de atualização do inventário bibliográfico; as evidências preservam fonte e página corretas. Não confundir esse inventário pendente com conferência integral dos volumes.

## Próximo ponto de controle

Revisar as anotações contra a política `sivep_nlu_piloto_02`, adjudicar pendências e fazer promoção explícita e rastreável dos exemplos conferidos. Só depois ampliar com novas famílias de cenários, especialmente negação, limites etários, AND/OR e conversas independentes. Os testes automatizados demonstram invariantes e regressões, não fidelidade epidemiológica por si só.
