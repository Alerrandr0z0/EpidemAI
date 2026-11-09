# Dataset analítico NLU — piloto v0

## Objetivo e estado

Piloto fechado em **60 unidades para fine-tuning de interpretação**, não respostas clínicas, SQL livre ou memorização dos guias. Há **60 alvos conferidos documentalmente por agente, sem exemplos pendentes**. As promoções documentais são identificadas por exemplo com autoria/método em 09-11-2026: não são validação humana especializada nem certificação de produção. A versão do contrato mestre é `0.2.0`.

O [relatório de revisão](REVISAO-LOTE-01.md) preserva o diagnóstico da versão anterior. O [registro de correções](CORRECOES-LOTE-01.md) descreve a migração anterior, e [FECHAMENTO-PILOTO-60.md](FECHAMENTO-PILOTO-60.md) registra a expansão final e as promoções. Não houve revisão por especialista humano nem treinamento.

O estado atual e a resolução fundamentada dos seis últimos casos estão em [RESOLUCAO-PENDENCIAS.md](RESOLUCAO-PENDENCIAS.md). Documentos anteriores e `release-54-historico/` são históricos; usar `release/` como versão atual.

Os três formatos de supervisão estão em `exports/`, com manifesto e cobertura: [EXPORTADORES.md](EXPORTADORES.md). Cada um preserva35/13/12. BIO é parcial e mascarado; componentes e JSON permitem reconstrução exata dos alvos. Exportar não implementa os modelos nem inicia fine-tuning.

## Fontes e leitura

Seis PDFs inventariados (cinco locais e o calendário oficial SINAN 2023 por URL) com hash e quantidade de páginas; 14 evidências persistentes. Ler por seções, preservando cabeçalhos e notas. Tabelas exigem conferência visual, pois a extração mistura colunas. `pagina_inicio`/`pagina_fim` usam páginas PDF iniciadas em 1, não paginação impressa. Extrações/imagens em `/tmp/opencode/dataset-analitico/` não são parte do corpus versionado. CS_SEXO foi conferido nas duas páginas que contêm a tabela (PDF 3–4).

O dicionário tem data visível 25/05/2023, apesar do nome “2019-a-2025”. A descrição de SEM_NOT tem conflito no original e permanece pendente. Idade/unidade e códigos de evolução/classificação foram conferidos visualmente. Disponibilidade no snapshot local não foi verificada: o corpus não autoriza executar consultas.

`conferida` significa conferência documental específica por agente, não validação epidemiológica especializada. Fontes metodológicas de cobertura e incidência foram acrescentadas com seus limites: o quadro de incidência é de outro agravo e não prescreve fórmula validada para SRAG.

## Contrato e política `sivep_nlu_piloto_02`

Esta política é uma decisão explícita do piloto corrigido, não uma alegação de que todas as regras provêm literalmente do Ministério da Saúde. Faz parte da configuração da tarefa de NLU; não comparar modelos sem fornecer/documentar a mesma política. Ela não altera a aplicação em `src/epidemai`.

- Campos canônicos distinguem datas de notificação/sintomas, município notificador/residência, bairro residencial, sexo, idade com unidade, etiologia e evolução. `valor_metrica` só existe na ordenação; não é campo da fonte.
- Domínios categóricos: evolução (`cura`, `obito`, `obito_outras_causas`, `ignorado`); classificação (`srag_influenza`, `srag_outro_virus`, `srag_outro_agente`, `srag_nao_especificado`, `srag_covid19`); sexo (`masculino`, `feminino`, `ignorado`). São rótulos semânticos, não códigos físicos DBF. Campos e operadores são validados em conjunto; números de idade não aceitam booleanos ou textos numéricos.
- Filtros têm árvore AND/OR/NOT. `filtros` em `Interpretacao` define a coorte comum; `numerador.filtros` e `denominador.filtros` são restrições adicionais independentes sobre ela. `null` numa parcela significa nenhuma restrição adicional, não parcela desconhecida. Não herdar filtros do numerador no denominador.
- Contagens usam unidade `registros`; proporções exigem `fracao` ou `percentual` explicitamente. Denominador zero não gera valor numérico: execução e apresentação deverão sinalizar insuficiência, fora desta entrega.
- Datas são strings ISO válidas e ordenadas. Inclusividade inicial/final é serializada explicitamente; filtros atômicos `between` são fechados nos dois limites. Ausência de `tempo` significa ausência de restrição temporal, não data imputada. Semana epidemiológica exige identificador de calendário; `nlu-015` explicita 01/01–30/12/2023, intervalo das 52 semanas da tabela oficial SINAN lida em `fonte-6`. O antigo recorte genérico de 2023 foi reescrito para não confundir anos civil e epidemiológico. Não foi implementado executor de calendário nesta entrega NLU.
- Para agrupamento, manter ignorados e ausentes em grupos separados, sem convertê-los em cura. `politica_ignorados` e `politica_ausentes` explicitam isso; perguntas com exclusão devem sobrescrever as políticas ou usar filtros. Não imputar data ausente para caber num período.
- Operador `informado` é distinto de `not_null`: exclui nulos, texto vazio após trim e a categoria semântica `ignorado`. Ausência física normalizada (incluindo branco/vazio após trim) usa `is_null`, sem confundir com categoria ignorada. Negação incide sobre condições verdadeiras em valores conhecidos; exemplos de exclusão incluem `informado` para não depender de semântica SQL de nulos. A normalização de códigos/aliases físicos precisa ser comprovada pelo adaptador de domínio; não assumir que todo valor 9 em qualquer campo seja ignorado.
- Rankings incluem todos os empates na contagem de corte (`incluir_todos_no_limite`), podendo retornar mais linhas que o limite. Não selecionar arbitrariamente um bairro em empate. O piloto não fabrica bairros com zero sem catálogo de domínio.
- Adotar `idosos` como idade >=60 anos, com base no uso explícito do guia e como regra de normalização deste piloto. Termo não é rotulado como ambíguo apenas porque o contrato anterior omitiu a definição. `nlu-024` mudou de clarificação para execução. Quotas iguais não justificam manter rótulos inadequados; a distribuição final prioriza interpretação.
- Esclarecer eixo temporal, papel territorial ou denominador quando não definidos pela pergunta, histórico ou política. “Letalidade” não recebe automaticamente uma fórmula única neste piloto. As políticas de produto devem acompanhar a versão do corpus.
- Não responder causalidade nem prescrição individual neste contrato analítico; essas são restrições de escopo do produto, não provas documentais de impossibilidade de toda pesquisa causal ou protocolos clínicos. Encaminhamento seguro pertence a outra camada.

## Contexto e supervisão

`contexto` é uma lista ordenada das perguntas anteriores do usuário, sem interpretação acumulada ou resposta-oráculo. Há cinco conversas (uma de cinco turnos e quatro de três); o validador confere a correspondência com os turnos anteriores. Nenhum exemplo é uma transcrição de usuário real.

Spans locais usam índices Python, fim exclusivo, texto exato e papel semântico. `origens_contextuais` aponta para o turno histórico, trecho e valor herdado; esse metadado é supervisão/proveniência, não parte da entrada do modelo. Valores herdados podem ser membros de uma condição IN/NOT IN; limites temporais também podem ser herdados. A checagem valida localização e correspondência do valor, não prova sozinha sua derivação semântica. Território ambíguo recebe `territorio_nao_resolvido`, sem inventar residência. Todos os 60 têm spans, mas a anotação é semântica em caracteres, não um export BIO completo: tokenização, relações e sobreposição precisam de adaptador e revisão próprios.

## Famílias, liberação e limites

39 famílias preliminares, com 22/9/8 atribuídas a treino/desenvolvimento/teste. Unificados os pares territorial (`006`/`007`), ranking (`008`/`009`), eixo temporal (`011`/`012`), etiologia (`016`/`019`) e seus novos contrastes. A conversa etária `031`–`033` fica junto com `024`. Molde estrutural igual após abstrair valores atômicos, limites de ranking e literais de datas não pode atravessar partições. Operadores, eixos e inclusividade permanecem na assinatura. A checagem é conservadora e parcial: não substitui revisão de equivalência lógica, paráfrases ou derivações semânticas.

Priorizar integridade de família sobre proporção 60/20/20. Partições efetivamente liberadas: **35 treino, 13 desenvolvimento e 12 teste**; **zero em quarentena**. Não são 60 amostras de treino. Categorias no mestre: 22 contagens/filtros, nove temporais, oito estratificações, oito proporções, oito ambiguidades e cinco limites. Este piloto não constitui teste equilibrado ou independente: os autores conhecem os exemplos, as partições contêm poucas famílias e não cobrem todas as habilidades em todas as partições. Teste final independente é necessário antes de comparar arquiteturas conclusivamente.

Liberação aprova **alvo NLU documental**, não execução local. Exige revisão identificada, evidências conferidas e ausência de pendências. Alegação de ausência local exige estado `indisponivel` com referência; impossibilidade metodológica ou requisito externo não exige consultar um snapshot de pacientes. A disponibilidade é metadado separado e nunca autoriza o executor por estar numa partição de treino. A CLI lista motivos calculados de quarentena por ID.

Sem dados individuais, resultados numéricos inventados ou aprovação especializada fictícia. Revisar condições de reprodução/atribuição antes de publicação externa. Sessenta unidades permitem investigar o processo e sinais iniciais de aprendizado, não demonstram suficiência para fine-tuning nem representatividade de uso real.

## Comandos

```bash
uv run pytest tests/test_dataset_analitico.py -q
uv run python -m experiments.dataset_analitico.cli validar data/dataset_analitico/v0
uv run python -m experiments.dataset_analitico.cli materializar data/dataset_analitico/v0 --saida /tmp/opencode/dataset-analitico/release-02
```

O destino não pode existir. Saídas são derivadas; não editá-las manualmente. As quatro partições e `relatorio.json` ficam também em `release/`, geradas pela CLI a partir do mestre. Não alimentar um treinador diretamente com `candidatos.jsonl`: contém quarentena e metadados-gabarito. Export específico ainda será necessário para fornecer somente pergunta, histórico e política como entrada. Nenhum comando inicia treinamento.
