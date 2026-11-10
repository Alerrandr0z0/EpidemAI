# Expansão NLU — primeiro lote de 100 candidatos

> Histórico de expansão e resultados, não plano ativo. A sequência vigente está em `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`; contagens intermediárias abaixo não substituem o estado final de cada versão.

Objetivo: elaborar 100 unidades candidatas documentais, sem dados individuais, preservando o contrato `0.2.0` e as 60 unidades v0. A proposta não é um dataset pronto: cada unidade precisará de anotação completa, evidências, validação e revisão antes de ser liberada para experimento.

## Metas provisórias

Distribuição do lote: 20 executar, 34 clarificar, 23 fora_escopo, 23 nao_respondível. As metas são de coleta deliberadamente enriquecida, não refletem prevalência real; podem ser ajustadas se não houver cenários distintos ou evidência suficiente. Não criar exemplos artificiais apenas para completar quota.

## Sequência

- [x] Inventariar famílias e evidências existentes sem ler conteúdo da partição de teste para gerar casos. Definir famílias novas e reservar sua partição antes de redigir paráfrases ou turnos; manter intactas as partições 35/13/12 da v0.
- [x] Criar unidades candidatas em área separada da versão v0, em lotes pequenos, com identificação de família, contexto, decisão e contrato semântico completo, fonte/evidência, justificativa e estado de revisão. Marcar como rascunho; não incluir dados de pacientes.
- [x] Cobrir contrastes de eixo temporal, residência/notificação, denominador, dados expressamente excluídos, seguimento conversacional e limites causais/individuais. Os rótulos devem seguir a política e as fontes, não a quota.
- [x] Verificar referências, campos, spans, IDs e isolamento de famílias, além de examinar manualmente semântica e documentos. Corrigir ou colocar em quarentena os conflitos; registrar autoria e limites da revisão. Não apresentar revisão por agente como adjudicação humana.
- [x] Auditar exaustivamente os 100 candidatos contra desenvolvimento e teste: 28 candidatos com colisão conceitual retidos estritamente em quarentena; 20 com dúvidas específicas adicionais retidos em quarentena; 52 candidatos sem colisão mapeados a famílias de treino e aprovados para treinamento.
- [x] Criar suíte de testes automatizados (`tests/test_expansao_lote1.py`) cobrindo integridade contratual, alinhamento BIO de spans, bloqueio de colisões e particionamento seguro.
- [x] Investigar e resolver as pendências da quarentena: 19 dúvidas específicas resolvidas com base na política 0.2.0 e nas convenções v0; `exp1-077` reclassificado para colisão com ranking de bairros (`fam-04` desenvolvimento); `exp1-073` re-quarentenado porque o turno base do histórico tem molde igual ao teste `fam-10`; conversa do `exp1-072` formalizada com turno 1 anotado (`exp1-101`).

## Relatório de Conclusão do Lote 1 (100 candidatos)

- **Total criado**: 100 candidatos anotados no contrato `0.2.0`, política `sivep_nlu_piloto_02`.
- **Conferência documental**: 100/100 candidatos conferidos por agente contra dicionário e guias oficiais com fontes e páginas documentadas.
- **Spans**: 89 candidatos com spans verificados (100% alinhamento BIO sem sobreposição); 11 candidatos clínicos sem spans por falta de etiqueta de medicamento/sintoma no vocabulário analítico do contrato.
- **Auditoria de famílias e colisões**:
  - **52 candidatos APROVADOS para treino** (distribuição: 15 clarificar, 16 nao_respondível, 8 fora_escopo, 13 executar). Todos mapeados para famílias de treino existentes em v0 (`fam-01`, `fam-02`, `fam-06`, `fam-07`, `fam-12`, `fam-13`, `fam-17`, `fam-18`, `fam-22`, `fam-23`, `fam-26`, `fam-29`, `fam-30`, `fam-36`, `fam-39`).
  - **28 candidatos em QUARENTENA ESTRITA por colisão com avaliação**:
    - 1 com teste `fam-10` (`exp1-026`).
    - 5 com teste `fam-25` (`exp1-019`, `064`, `065`, `090`, `098`).
    - 3 com teste `fam-37` (`exp1-032`, `033`, `035`).
    - 3 com teste `fam-40` (`exp1-071`, `080`, `083`).
    - 3 com desenvolvimento `fam-19` (`exp1-014`, `048`, `081`).
    - 11 com desenvolvimento `fam-24` (`exp1-015`, `016`, `056`–`060`, `086`, `087`, `093`, `094`).
    - 1 com desenvolvimento `fam-28` (`exp1-027`).
    - 1 com desenvolvimento `fam-34` (`exp1-034`).
  - **20 candidatos em QUARENTENA por dúvidas específicas adicionais** (denominador, conversão de unidades, referente de histórico, etc.).

## Resolução da quarentena por dúvidas específicas

Das 20 unidades retidas por dúvidas específicas, 19 tiveram as pendências resolvidas com base documental na política `0.2.0` e nas convenções já aprovadas na v0; as contagens finais do lote passam a:

- **Total do lote**: 101 unidades (o turno 1 da conversa do `exp1-072` foi anotado como `exp1-101` para formalizar `conversa_id`/`turno` conforme o validador).
- **71 candidatos liberados para treino** (17 executar, 24 clarificar, 18 nao_respondível, 12 fora_escopo). Com os 35 da v0, o treino total sobe a **106 exemplos** (43 executar, 30 clarificar, 20 nao_respondível, 13 fora_escopo).
- **30 candidatos em quarentena estrita**, todos com etiqueta de colisão ou pendência específica:
  - 29 com colisão conceitual ou de molde contra desenvolvimento/teste (`fam-10` ×2: `exp1-026` por molde e `exp1-073` pelo molde de seu histórico; `fam-25` ×5; `fam-37` ×3; `fam-40` ×3; `fam-19` ×3; `fam-24` ×11; `fam-28` ×1; `fam-34` ×1; `fam-04` ×1: `exp1-077`, ranking de bairros identificado na investigação).
  - 1 conservada (`exp1-071`) com pendência de contexto além da colisão com `fam-40`.

### Justificativas das resoluções

- `exp1-003`, `exp1-046`, `exp1-013` (`fam-18`): a política não normaliza «pessoas de»/«notificações» para um papel territorial; a leitura `nlu-022` (clarificar papel territorial) prevalece. Em `exp1-013`, a política de rankings define empates inclusivos no limite e a ausência de limite produz a lista completa de observados, sem fabricar localidades.
- `exp1-009` (`fam-39`): «nos registros de SRAG» indica denominador global; o dicionário lista `obito` e `obito_outras_causas` como categorias distintas, o que delega a abrangência ao esclarecimento registrado. Pendências de denominador e de definição de óbitos fechadas.
- `exp1-023` (`fam-30`): unidade de idade explícita («anos completos») e `between` fechado na política; nenhuma conversão exigida.
- `exp1-043`, `exp1-045`, `exp1-082` (`fam-13`/`fam-12`/`fam-39`): anotações de coorte comum e denominador sem filtro adicional conferem com a regra de proporção da política («nunca aplique automaticamente filtro exclusivo do numerador ao denominador»).
- `exp1-044` (`fam-17`): «registrados» é tratado como o corpus de fichas; o eixo continua sendo a única lacuna (esclarecimento registrado).
- `exp1-052`, `exp1-085`, `exp1-092`, `exp1-095` (`fam-23`): spans ajustados à convenção v0 (`nlu-027`): só trechos do vocabulário causal; removidos spans que inventavam campo («notificar»→`data_notificacao`, «município»→`municipio_notificacao`, «notificação tardia»→`data_notificacao`). O referente indefinido em `exp1-092` não altera a decisão fora_escopo e contexto não foi inventado.
- `exp1-070`, `exp1-097` (`fam-22`): seguem o molde aprovado `nlu-026` (sem etiqueta vacinal; `metrica`/`denominador` apenas); a limitação documentada usa `ev-cobertura-denominador`/`ev-escopo-srag` e fonte-1 PDF 104 (universo de notificações), sem tomar o quadro de doses da fonte-2 como prova do numerador.
- `exp1-072` (`fam-01`): conversa formalizada (`conv-l1-01`, turnos 1–2); «E em 2022?» acrescenta filtro temporal ao histórico sem eixo definido (clarificar).
- `exp1-075` (`fam-17`): negação única («não cura») sobre coorte declarada de evoluções informadas (`informado`) — não é a armadilha de interseção de `fam-31`; eixo continua sendo a única lacuna.
- `exp1-076` (`fam-12`): «classificação final preenchida» mapeia normativamente ao operador `informado` da política; lacuna restante é apenas a unidade da proporção.

### Reclassificações para quarentena

- `exp1-077`: «Quais bairros tiveram mais registros de SRAG em 2020?» é o cenário de ranking de bairros (`fam-04` desenvolvimento; `fam-43` teste) — colisão conceitual etiquetada (`colisao_cenario_desenvolvimento_fam-04`) e permanência em quarentena.
- `exp1-073`: o histórico «Quantos registros de SRAG foram notificados em 2022?» tem o mesmo molde do teste `fam-10` (contagem em intervalo fechado por notificação); liberar o turno contaminaria o teste pelo contexto — etiqueta `colisao_contexto_molde_teste_fam-10`.

### Colisões não resolvíveis

Os 29 casos de colisão permanecem irredutíveis para treino enquanto as partições 13/12 da v0 forem mantidas: a alternativa seria reescrever cenários para «abolir» a semelhança, o que contaminaria a avaliação (sobreajuste adaptativo ao teste) e viola o isolamento de famílias. Eles ficam reservados como material inútil para treino desta especificação, mantidos em quarentena com etiquetas explícitas.
- **Impacto no balanceamento de treino**: Quando somados aos 35 exemplos de treino da v0 (que tinham 26 executar), os 52 novos exemplos aprovados elevam o treino a **87 exemplos balanceados** (39 executar, 21 clarificar, 18 nao_respondível, 9 fora_escopo), corrigindo o colapso na classe majoritária que afetou a primeira rodada.

## Comparação ponderada

O experimento usa os mesmos 35/13 exemplos, semente 42 e cinco épocas da linha de base. Pesos `35/(4*n_classe)` são calculados apenas no treino; o desenvolvimento continua sem ponderação e a seleção usa sua loss. O teste não entra no processo. Uma só semente e 13 exemplos de desenvolvimento não permitem inferência robusta ou alegação de segurança.

Resultado Kaggle `alerrandr0z0/epidemai-nlu-ponderado-v1`, versão 2: concluído em CUDA, 36,87 s, pesos `[0.3365384615, 1.4583333333, 8.75, 4.375]` na ordem executar/clarificar/fora_escopo/nao_respondível. O melhor checkpoint por loss de desenvolvimento foi a época 1, loss 1,2658, 11/13 acertos, matriz `[[11,0,0,0],[1,0,0,0],[1,0,0,0],[0,0,0,0]]`. As épocas 3–5 previram somente nao_respondível. A ponderação nesta configuração não corrigiu o colapso; não demonstra que outras ponderações falhariam. Arquivos baixados em `experiments/dataset_analitico/resultados/debertinha-kaggle-ponderado/`; checkpoint confrontado com métricas. Não houve avaliação do teste.
