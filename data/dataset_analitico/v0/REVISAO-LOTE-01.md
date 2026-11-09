# Revisão do primeiro lote — 30 candidatos NLU

> Registro histórico da revisão anterior às correções. Ver [CORRECOES-LOTE-01.md](CORRECOES-LOTE-01.md) para o estado do contrato 0.2.0; reproduções abaixo descrevem os defeitos encontrados, não o comportamento atual.

Data: 08-11-2026. Objeto: `candidatos.jsonl`, IDs `nlu-001` a `nlu-030`, suas fontes e ferramentas. Revisão por agente, não validação humana especializada. Este relatório não altera gabaritos nem libera exemplos para treinamento.

## Parecer documental e semântico

**Não liberar para fine-tuning e não replicar o contrato atual para as outras 150 unidades ainda.** As perguntas são úteis como rascunhos de cenários, mas as anotações ainda não formam um conjunto mestre suficientemente preciso. JSON válido não demonstra qualidade do alvo NLU.

### Achados prioritários

1. **Numerador e denominador não estão estruturalmente separados.** `nlu-016`–`nlu-020`: filtros do numerador ocupam o mesmo campo usado para filtrar a consulta inteira, enquanto denominadores são strings livres. Em `nlu-020`, a residência deve restringir o numerador, não todos os registros do denominador. Correção: modelar coorte comum, numerador e denominador explicitamente; distinguir proporção e percentual. Bloqueia treinamento dessas cinco unidades.

2. **O contexto já entrega a resposta normalizada.** `nlu-002`–`nlu-005`: entradas contêm “Interpretação acumulada” em vez do histórico real de turnos. Isso só seria válido se a interface de produção garantisse esse estado previamente resolvido. Hoje mede condicionamento em estado-oráculo, não compreensão do histórico. Correção: escolher e documentar o contrato de contexto, separar histórico bruto de estado estruturado confiável e não comparar candidatas com entradas diferentes. Não presumir que texto resumido seja diálogo real.

3. **Há semântica explícita na pergunta que desaparece do alvo.** `nlu-008`/`009`: “bairro informado” não equivale apenas a `not_null`; vazios e marcadores de ignorado precisam de política. `nlu-010`: manter ignorado separado não está codificado no alvo. `nlu-014`: inclusividade está só na justificativa. `nlu-015`: calendário e fronteiras da semana epidemiológica estão indefinidos. Correção: representar essas decisões no contrato ou referenciar uma política versionada, em vez de depender de prosa que o executor/export não consome.

4. **Clarificação pode estar sendo ensinada onde existe definição de domínio.** `nlu-024`: o guia integrado, página PDF 43 (impressa 42), usa explicitamente “idosos (60 anos ou mais)”; página PDF 107 também menciona “idosos com 60 anos e mais”. Isso não resolve automaticamente toda aplicação possível do termo, mas impede justificar ambiguidade apenas pela falta de uma definição escrita no corpus. Correção: adjudicar a definição de produto a partir do domínio e então usar execução/normalização ou uma ambiguidade genuína. `nlu-021`–`023` também dependem de políticas temporais, territoriais e de métricas que devem ser versionadas.

5. **Presença no snapshot está sendo confundida com possibilidade de treinar significado.** Todos os exemplos executáveis são bloqueados por disponibilidade local não verificada. É correto não autorizar execução sem dados, mas uma pergunta pode ter interpretação documental correta mesmo assim. Correção proposta ao plano: separar aprovação do alvo NLU, possibilidade de resposta com os recursos informados e autorização de execução num snapshot. Não exigir registros de pacientes para validar o significado de um campo. Não alterar esses critérios silenciosamente: é mudança de contrato/plano, não simples correção de rótulo.

6. **Evidências de escopo não fundamentam sozinhas todas as recusas.** `nlu-026`–`030` usam a mesma passagem sobre notificação. Ela não define cobertura vacinal, inferência causal, incidência nem uma política de prescrição. Os motivos são plausíveis, mas não constituem gabaritos documentalmente demonstrados. Correção: acrescentar referências metodológicas pertinentes e marcar políticas de produto como políticas, não como citações supostamente extraídas do guia. `nlu-028` pertence também à avaliação de roteamento; não deve dominar o treino de parsing analítico.

7. **Ainda não há supervisão de entidades ou relações ligada ao texto.** Todos os 30 exemplos omitem spans; a única evidência de idade vem de um follow-up; não há exemplos diretos suficientes para isolar essa habilidade. Correção: anotar spans locais e origem contextual dos valores herdados; incluir contrastes como “mais de 60” versus “60 ou mais”, negação explícita e combinações AND/OR. Não declarar o lote igualmente pronto para BIO e geração estruturada.

8. **Quantidade por categoria não significa diversidade nem equilíbrio de partições.** As cinco unidades de contagem pertencem a uma única conversa de treino. Não há contagem dessa categoria no desenvolvimento ou teste neste lote. O par de rankings `nlu-008`/`009` precisa de decisão explícita sobre família de cenários e objetivo do teste contrastivo antes da expansão. Correção: desenhar uma matriz de habilidades e famílias antes de completar as quotas; revisar semelhança semântica, não apenas igualdade textual. As partições permanecem provisórias.

## Conferência contra os documentos originais

Inspecionadas visualmente as páginas PDF 1, 2, 4, 6 e 24 do dicionário. Guia integrado: leitura paginada das páginas 43, 104 e 106, além da localização de ocorrência em 107. Não houve leitura integral dos cinco PDFs.

| Evidência | Constatação nesta revisão |
|---|---|
| `ev-data-notificacao` | Página PDF 1: DT_NOTIFIC é data de preenchimento da ficha. Confirmado visualmente. |
| `ev-data-sintomas` | Página PDF 2: DT_SIN_PRI é data de primeiros sintomas; SEM_PRI é semana de início dos sintomas. Confirmado visualmente. |
| `ev-semana-notificacao-conflito` | Página PDF 1: SEM_NOT tem rótulo de notificação e cálculo descrito como a partir dos primeiros sintomas. Conflito visível no original; não resolver por adivinhação. |
| `ev-idade-unidade` | Página PDF 4: NU_IDADE_N e TP_IDADE; 1=dia, 2=mês, 3=ano. A interpretação de idade não pode ignorar unidade. Confirmado visualmente. |
| `ev-territorio-notificacao` | Página PDF 2: ID_MUNICIP ou CO_MUN_NOT refere-se à unidade notificadora. Confirmado visualmente. |
| `ev-territorio-residencia` | Página PDF 6: ID_MN_RESI ou CO_MUN_RES refere-se à residência; NM_BAIRRO também. Confirmado visualmente. |
| `ev-classificacao-evolucao` | Página PDF 24: CLASSI_FIN 1=influenza, 2=outro vírus respiratório, 3=outro agente, 4=não especificado, 5=covid-19. EVOLUCAO 1=cura, 2=óbito, 3=óbito por outras causas, 9=ignorado. Confirmado visualmente; não valida aliases no snapshot local. |
| `ev-escopo-srag` | Guia, PDF 104: notificação individual de SRAG hospitalizada e óbito por SRAG. Não equivale a observação de todas as infecções na população. |
| `ev-ignorado-evolucao` | Guia, PDF 106: ignorado indica desconhecimento de cura/óbito. O parágrafo de “outras causas” menciona especificamente influenza; não extrapolar essa redação como prova etiológica para todas as doenças. |

Uma busca mecânica localizou literalmente cinco dos nove trechos após normalizar espaços; os outros quatro estão em células de tabelas cuja extração mistura colunas. A inspeção visual confirmou o conteúdo pertinente: falha de busca linear não significa fonte inexistente. As citações devem preservar texto e localização da célula em vez de fingir continuidade de texto extraído.

O dicionário exibe data 25/05/2023 na página 1. O nome “2019-a-2025” não comprova versão válida para todos esses anos. A conferência documental acima não altera automaticamente `conferencia` ou `revisao` dos arquivos existentes.

## Rastreio das 30 unidades

| IDs | Encaminhamento após revisão |
|---|---|
| 001 | Manter cenário de contagem; separar significado NLU de disponibilidade/escopo de execução. |
| 002–005 | Revisar contrato de contexto e anotar origem dos valores; conferir/registrar categorias da tabela original. |
| 006–007 | Manter distinção residência/notificação; explicitar política de valores ausentes e aliases locais em etapa própria. |
| 008–009 | Corrigir “informado”, política de empates/famílias e teste contrastivo de ordenação. |
| 010 | Codificar retenção de ignorados separadamente de ausentes. |
| 011–012 | Manter contraste de datas; definir meses sem registros no contrato de execução, sem misturá-lo com o eixo NLU. |
| 013 | Manter totais anuais; decidir se comparação é operação própria ou duas contagens agrupadas canônicas. |
| 014 | Tipar datas e limites inclusivos. |
| 015 | Definir calendário epidemiológico e regra de ano/faixa; não usar SEM_NOT por similaridade de nome. |
| 016–020 | Reanotar com coortes estruturadas e unidade explícita; bloqueio de treino. |
| 021–023 | Revisar contra políticas versionadas de tempo, território e denominadores; evitar clarificação excessiva. |
| 024 | Reconsiderar rótulo à luz da evidência 60+; requer adjudicação de política, não chute. |
| 025 | Cenário útil de falta de contexto; manter pergunta de esclarecimento, sem herança inventada. |
| 026–027 | Acrescentar fundamento metodológico e razão tipada de não resposta. |
| 028 | Identificar como caso de roteamento/escopo; política segura de encaminhamento é distinta do alvo NLU. |
| 029–030 | Manter distinção entre registros observados e população; fundamentar limites e denominadores externamente. |

## Condições antes de expandir

- Resolver contrato de coortes, contexto e política de ambiguidades.
- Separar aprovação semântica de disponibilidade/execução no snapshot.
- Reanotar os 30 com fontes apropriadas, spans/origem contextual e revisão rastreável.
- Corrigir os testes e regras de liberação afetados; exigir falha→sucesso para cada comportamento corrigido.
- Revisar cobertura de habilidades e famílias; só depois ampliar para 180.

Nenhum gabarito foi corrigido ou promovido por este relatório. Mantém-se a quarentena enquanto os bloqueios estiverem abertos.

## Verificações executadas

- `uv run pytest tests/test_dataset_analitico.py -q`: 15 testes passaram nesta revisão. São verificações do comportamento já implementado, não aprovação do conteúdo anotado.
- SHA-256 e quantidade de páginas dos cinco PDFs conferidos contra `fontes.json`: correspondem aos arquivos presentes.
- Citações de tabelas verificadas visualmente conforme quadro acima; quatro trechos exigiram leitura das células em vez de busca linear.
- Revisão independente dos contratos e liberação concluída em contexto separado, somente leitura; veredito concordante: não apto para treino nem expansão imediata. Não se trata de revisão epidemiológica especializada.

## Revisão técnica independente e reproduções

### Importante: valores e datas inválidos podem passar até a liberação

`contratos.py:20–40` aceita categoria inexistente (`evolucao == "srag_malaria"`) e idade booleana (`idade >= true`, unidade ano). `Tempo`, linhas 59–63, aceita `inicio="banana"` e `fim="2023-02-30"`. A revisão independente também identificou operadores incompatíveis, intervalos invertidos e uso de `valor_metrica` como filtro/agrupamento, apesar de documentado como exclusivo de ordenação.

Reproduzi localmente, sem editar os dados, a liberação de uma cópia de `nlu-011` com essas datas inválidas, revisão/disponibilidade artificialmente marcadas como verificadas e pendências removidas: `validar_corpus` aceitou e `particionar` retornou a cópia em treino. Isso prova uma lacuna de validação, não que o lote atual tenha sido liberado. Corrigir com domínios por campo, compatibilidade de operadores/unidades, datas válidas e períodos coerentes; testar rejeição antes da implementação da correção.

### Importante: vazamento por molde gerador já identificado

`nlu-016` (treino) e `nlu-019` (teste) têm alvos idênticos depois de substituir a etiologia por um marcador comum — confirmado por comparação em memória. São variações de entidade do mesmo cenário de proporção, e não cenários independentes conforme a promessa deste piloto. Agrupar antes de congelar partições, ou declarar separadamente um protocolo cujo objetivo seja precisamente generalização por valores de slots. O par `nlu-008`/`009` também requer revisão de família contrastiva.

### Importante: recusas não têm razão tipada suficiente para os gates

`particoes.py:20–23` bloqueia todas as decisões `nao_respondível` com disponibilidade desconhecida, mesmo quando a limitação é metodológica ou explicitamente informada na pergunta (`nlu-030`). Ao mesmo tempo, a estrutura não permite conferir se uma alegação de ausência local é consistente com o estado de disponibilidade. Razões tipadas devem distinguir falta de campo local, denominador externo, causalidade e política de escopo. É também uma correção de desenho/plano: snapshot é necessário para provar executabilidade local, não para todo alvo documental NLU.

### Melhorias secundárias

- `particionar` não impõe sozinho os invariantes de isolamento de conversa/famílias: a CLI valida antes e está protegida, mas chamadas diretas podem contornar a validação. Tornar a pré-condição explícita e verificável ou consolidar as verificações.
- O relatório da CLI enumera pendências autorais, mas não os motivos computados de bloqueio por ID. Por exemplo, `nlu-025` tem lista de pendências vazia e mesmo assim fica corretamente bloqueado por rascunho; o relatório deveria explicar esse motivo.

As reproduções foram apenas em memória. Nenhum rótulo, critério de liberação ou exemplo foi corrigido nesta revisão. Estes achados complementam os oito pontos documentais/semânticos acima e devem integrar a próxima rodada de correções.
