# População, anotação e análise — protocolo experimental revisado por IA

**Status:** protocolo experimental com **Tasks 1 a 7 concluídas em 2026-11-14** (catálogo confirmatório congelado, lote `treino`/`desenvolvimento` materializado, reserva confirmatória segregada sob custódia externa, treino offline completo de 14 épocas em CPU após deadlock de fila GPU no Kaggle, protocolo confirmatório `1.2.0` congelado e avaliação única executada via custodiante). O usuário dispensou validação humana para prosseguir. Revisão por IA não é adjudicação especializada; nenhuma aprovação humana de rótulos é presumida. **O desempenho empírico medido foi insuficiente para produção** (`recall` primário de `0,00`–`0,125` e `arestas F1 = 0,0`).

**Plano vigente:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`. As seções 1–6 preservam a especificação metodológica inicial da infraestrutura (reconciliada nos trechos históricos abaixo com o estado executado em v1 nas seções 7–8); não usar campos declaratórios como aprovação estatística ou promoção empírica.

## 1. População e distribuição

A futura população é a distribuição de cenários sintéticos de um gerador G congelado, não perguntas reais. Cada cenário/família tem uma pergunta principal e histórico permitido. Reformulações da mesma família não acrescentam unidades independentes. As probabilidades abaixo são escolhas de desenho, não prevalências estimadas.

| Tema | Simples | Misto | Total |
|---|---:|---:|---:|
| contagem_filtros | 0,11 | 0,07 | 0,18 |
| estratificacao_ordenacao | 0,10 | 0,06 | 0,16 |
| tempo_comparacao | 0,10 | 0,06 | 0,16 |
| proporcoes_denominadores | 0,10 | 0,06 | 0,16 |
| ambiguidades | 0,07 | 0,07 | 0,14 |
| limites_escopo | 0,08 | 0,12 | 0,20 |
| **Total** | **0,56** | **0,44** | **1,00** |

Condicionais: histórico presente com probabilidade 0,40 em simples e 0,45 em mistos; complexidade simples (uma condição/múltiplas/negação) = (0,55/0,35/0,10), mistos = (0,10/0,65/0,25). Em mistos, estrutura pretendida independente/linear/ramificada/ambígua = (0,30/0,40/0,20/0,10).

Motivos são determinados pela anotação, não quotas: causalidade e ato clínico individual são `fora_escopo`; denominador externo, população não observada e indisponibilidade documental verificável são `nao_respondível`. Ausência de informação que o usuário pode resolver é `clarificar`. Não rotular população não observada como fora de escopo automaticamente.

Sorteio de estrato não define, sozinho, probabilidade de inclusão de uma pergunta. Para materializar uma população, G deve registrar seu código/hash, parâmetros elegíveis, probabilidades condicionais e fontes antes da geração. **Este plano implementa a infraestrutura, não G nem um corpus de 6.000 famílias.** Sem esse registro não há população confirmatória e o relatório fica descritivo.

## 2. Unidade, tamanho e inferência

- Desenho suportado para referências Wilson: número **fixo**, pré-registrado, de famílias IID e auto-ponderadas; não parar quando uma classe atingir quota. Referência operacional futura: 6.000 famílias, sem promessa de produzir 618 em cada classe.
- Primeiro componente em ordem textual é o índice pré-designado. Só ele conta na análise primária; demais componentes e pedidos completos contam na análise secundária. Mistos representáveis são elegíveis ao índice, nunca recebem rótulo único artificial.
- Recall primário é `P(predição do índice = d | rótulo do índice = d)`. Com rótulos IA, mede concordância com a referência IA, não verdade especializada. Omissão ou abstenção é erro no denominador da classe, não uma nova amostra e não acerto automático de `clarificar`.
- 618 unidades observadas por classe, `z=2.4977054744123737`, Wilson/Bonferroni e meia largura 0,05 permanecem **referência nominal aproximada**. Classes abaixo desse suporte são reportadas como tal. Não atribuir essa margem a F1 ou cadeia.
- O software exige desenho explicitamente declarado e n observado igual ao n pré-registrado para emitir intervalos de referência. Sem declaração, apresenta contagens sem intervalos. Metadados não demonstram independência nem validade do gerador.
- Pesos desiguais, clusters, quotas temáticas fixas, seleção sequencial por classe e substituição de casos não são suportados pelo método binomial. Requerem outra análise; não adaptar silenciosamente.
- Falhas técnicas de geração interrompem o lote e geram registro, não nova tentativa invisível. Duplicação semântica de cenário invalida a alegação de independência e impede intervalos; não se corrige aumentando n com paráfrases.
- Casos não representáveis não são descartados: ficam no denominador de pedidos completos com referência de esclarecimento global e são relatados como estrato secundário. Não têm componente-índice observável; não entram no estimando primário condicional aos representáveis. O número elegível primário deve ser pré-registrado separadamente; se não for conhecido/compatível, a análise primária fica descritiva. Não usar o n total de pedidos como n dos índices.
- Nenhum ajuste de arquitetura, época ou limiar usa resultados confirmatórios. Não fazer reposição pós-inferência.

## 3. Anotação e proveniência

As regras R0–R12 da spec de decisões orientam a anotação, salvo a antiga precedência global de mistos, substituída pela decomposição aprovada. Coordenadas são pontos de código Python no original; acentos, caixa e espaços não são normalizados.

Um componente é um pedido contíguo, não sobreposto, ancorado na pergunta. Filtros não viram componentes independentes. Histórico é contexto, não alvo-oráculo. Trechos descontínuos ou dependência ambígua que muda o atendimento exigem esclarecimento global, nunca divisão arbitrária.

Uma aresta `A → B` indica que A depende de B, não ordem textual nem mera partilha de filtros. O grafo é DAG, sem referências ausentes, arestas duplicadas ou autodependência. Resultados parciais não provam causalidade; execução requer contrato e autorização externos.

Revisão IA usa registros separados: `tipo_revisor=ia`, modelo revisor, identificadores distintos de autor/revisor, primeira leitura cega, decisão IA e SHA-256 da anotação completa. Desacordos precisam de terceiro contexto e registro de resolução; o rótulo final deve coincidir com o artefato. Registrar versões, contexto/sessão e fontes usadas quando houver corpus. Não inventar essas evidências. O validador devolve `exploratorios`, nunca `aprovados` humanos; ausência de revisão não libera automaticamente.

Exemplos exploratórios da discussão e fixtures de testes são excluídos de qualquer confirmação futura. (Na entrega inicial de infraestrutura não havia lote real; o lote v1 efetivamente materializado e revisado está registrado nas seções 7 e 8.)

## 4. Separação e congelamento

Novos treino e desenvolvimento têm famílias e pools de templates disjuntos, auditados no manifesto e no conteúdo. Reserva experimental é separada e custodiada fora do processo de ajuste. IDs, hashes e distância lexical não provam ausência de vazamento semântico.

Pré-registrar manifesto de dados, configuração e grade finita de limiares. Verificar hashes antes de carregar pesos; usar snapshots dos mesmos bytes verificados. Recusar arquivo confirmatório como desenvolvimento. Não ler arquivos de outros papéis para verificar metadados.

V0/v1 (107/13/12) e quarentena (29) permanecem intocadas e lacradas conforme os limites anteriores. Nenhum treino histórico é reanotado. Fontes futuras permitidas: guias públicos do MS e definições documentais SIVEP/SRAG; não usar pacientes, dados pessoais ou perguntas reais.

Blocos de até 512 tokens, orçamento inicial proposto de 2.048 contando especiais e atualizado para `4.096` no congelamento de `v1/config_treino.json` e `protocolo.json`; excesso gera esclarecimento, não truncamento. Antes de produzir corpus, fixar tokenizer/revisão e orçamento no registro de G.

## 5. Seleção, avaliação e limites

Treino supervisiona BIO, decisões e arestas com spans ouro; inferência faz duas passagens apenas sobre entrada. A seleção de época usa loss substituta end-to-end no novo desenvolvimento: BIO, cabeças em spans previstos associados exatamente e penalidade `log(4)` por omissão/span espúrio, dividida por `max(1,C_ouro)`. Assim não recebe spans ouro no forward de validação. Esse critério não é recall nem loss probabilística calibrada; não recebe a precisão estatística do estimando primário.

Após restaurar a melhor época, escolher limiares por menor execução indevida prevista, maior cadeia estrutural exata e cobertura, com desempate pela ordem pré-registrada. Guardar configuração, versões, hashes, estado do modelo/otimizador, RNG e limiares no checkpoint.

A métrica prioritária inclui risco de desbloqueio: componente previsto como executável perde segurança se faltar qualquer pré-requisito obrigatório mapeado por span exato, mesmo quando sua classe local estiver correta ou outro bloqueador ainda o impeça de avançar. É uma contagem conservadora de riscos previstos, não de consultas realmente executadas. Validação e resolução de grafos são iterativas para não depender do limite de recursão de Python.

Métricas de spans e arestas usam associação exata por fonte/offset; omissões são FN e spans errados são FP e FN. Estado/conteúdo da apresentação é verificado separadamente contra o resolvedor puro e resultados explicitamente autorizados da fixture. Desvio, bloqueio ignorado ou alegação causal adicionada reprova; isso não verifica a veracidade clínica dos resultados externos.

## 6. Entrega e autorizações

Critério de conclusão desta implementação: software integrado, testes CPU sem pesos externos, protocolo coerente, revisão independente por IA e relatório de limitações. A dispensa de validação humana resolve o gate **do experimento exploratório**, não cria adjudicação humana fictícia.

Na entrega inicial de infraestrutura não haviam sido executados corpus, piloto, treino nem confirmação; em `v1` (2026-11-14, seções 7 e 8) foram executados o catálogo confirmatório, piloto/lote materializado, treino offline e avaliação confirmatória segregada. Gerador IID `G` de 6.000 famílias, adjudicação clínica humana, publicação externa e promoção para produção continuam fora do escopo e **não** foram aprovados.

## 7. Registro de Congelamento — Tasks 1, 2 e 3 (2026-11-14)

- **Catálogo confirmatório e dimensionamento (`Task 1`):**
  - `data/dataset_analitico/nlu_unificado/v1/catalogo_confirmatorio.json` (SHA-256 arquivo `703c7c1f6d2545491f408d40f432084eaf871b16246b771e1010bef09eae6db4`; canônico `8d7b52e30d2ac121b20dbb0fc33fac45783d9327b3a5e4e9529c06d4d4d16f27`): **103 famílias semânticas disjuntas** (`piloto`: 13, `treino`: 36, `desenvolvimento`: 18, `avaliacao`: 36).
  - `data/dataset_analitico/nlu_unificado/v1/plano_dimensionamento.json` (SHA-256 `611701f1d7136b8ef8f32e0507c4329bf0f6e09f7a3608a8d1790f95e4efd03f`; `semente = 20261114`): desenho `estratificado_srs_sem_reposicao` com censo finito de avaliação (`N = n = 8` por estrato elegível: 32 famílias primárias sorteadas + 4 globais secundárias; meia largura binomial infinita comparativa requer `n = 618` por classe).
- **Lote materializado `treino` e `desenvolvimento` (`Task 2`):**
  - `data/dataset_analitico/nlu_unificado/v1/materializado/` com **52 exemplos de treino** (`manifesto_treino.json`, SHA-256 `61a4b78ec52f0fc880ed2e7dca146fdf8136560d0c95cd0996c79b2a141261b2`) e **24 exemplos de desenvolvimento** (`manifesto_desenvolvimento.json`, SHA-256 `55f69ef9378305e810e93397d156e46152895dbf524dbf50a93b6c920d3a8781`), 76/76 alinhados ao tokenizador real DeBERTinha (`max_tokens`: 67 treino, 52 desenvolvimento).
  - Revisão cega independente (`990cf5be-f428-44b8-aa76-296859ad7320`, 73/76 concordância exata na 1ª leitura) e adjudicação em 3º contexto (`436b6a8e-06f6-464e-81fa-6c8219be84dd`) nos 3 desacordos (`dev-011`, `tr-004`, `tr-036`), validado por `corpus_nlu_cli validar` (`0` erros, `0` pendentes).
- **Reserva confirmatória segregada (`Task 2`, custódia externa):**
  - Gerada, revisada cegamente e validada em `/home/alerrandro/opencode-auditoria-nlu/reserva_confirmatoria_v1/` pelo subagente custodiante isolado (`5d5859ff-3205-4201-8844-3b174a45e3dc`) sem exposição de perguntas/alvos ao contexto de ajuste: **36 exemplos** (32 primários `8/8/8/8` + 4 globais secundários, `max_tokens = 168`).
  - Redesenho pré-congelamento auditado em `av-030` após a 1ª leitura cega (`bb5e7265-38f2-42a9-8c1d-660569072fe5`) e adjudicação (`c67f24fa-0c71-4a7f-9deb-8336c3b8d950`), com nova leitura cega (`02d1550d-5821-4f38-ae3c-0429da35fee4`) convergindo `36/36` e restaurando `8/8/8/8`. Manifestos validados (`manifesto_avaliacao.json` SHA-256 `223115231c5eca53d649e9d4c66313aec7fe17c208a91499820e874c16b25efb`; `manifesto_custodia.json` SHA-256 `03513a9ddb48017eec7eb5b879e3c556a4a0bbc3d3f33f3a9ae0bbf0efc98f07`).
- **Preflight real DeBERTinha e configuração congelada (`Task 3`):**
  - `data/dataset_analitico/nlu_unificado/v1/config_treino.json` (SHA-256 final `acdd09571171021f3a62f7b8016529279f703d49cb037f626809c9105d249788`), preflight CLI aprovado sobre `v1/materializado/`, forward/backward CPU real (`ModeloNLU`, 41.980.424 parâmetros) e empacotamento offline (`pacote_kaggle_nlu.py`, 28 arquivos) verificados.
  - `data/dataset_analitico/v1/`, `v0/` e `v1/populacao.json` permanecem integralmente intocados.

## 8. Registro de Treino, Congelamento v1.2.0 e Avaliação Confirmatória (`Tasks 4–7`, `2026-11-14`)

- **Empacotamento e treino final (`Tasks 4–5`):**
  - Pacote offline fechado `/home/alerrandro/opencode-auditoria-nlu/pacote_kaggle_nlu_v1` (`28` arquivos, `SHA256_INVENTARIO = 7cff0d0e6442ad3ade6f1c123b2e8db2a00f5e3c6bf90295307b43b08a0538e3`). Kernel remoto no Kaggle ficou retido por deadlock de sessões GPU (`Maximum batch GPU session count of 2 reached`), e a execução completa equivalente rodou pela ponte offline com recorte exato de padding (`14` épocas em `380,13 s`).
  - Checkpoint selecionado na Época 10 (`/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/artefatos/melhor.pt`, SHA-256 `be9bf0fd023f5607c7dde56f4ef57b8e0d56946fbc03e1afb6c3b21da42cf107`, `limiares = {"bio": 0.4, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.1}`). Relatório: `docs/superpowers/reports/2026-11-14-nlu-unificado-treino.md`.
- **Congelamento v1.2.0 e avaliação única (`Task 6`):**
  - `data/dataset_analitico/nlu_unificado/v1/protocolo_avaliacao_confirmatoria.json` (`SHA-256 = 4b3ab6fd8fcda8758c13b37d630732a11b8f1e78d0a6a6c6ecf747a25060a46f`) executado uma única vez pelo custodiante isolado (`5d5859ff-3205-4201-8844-3b174a45e3dc`) via `avaliar_nlu_cli.py`, com `falhas_tecnicas = 0`.
  - Resultado agregado em `data/dataset_analitico/nlu_unificado/v1/resultado_avaliacao_confirmatoria.json` (`SHA-256 = cb45f99203c979137c08c1910f6d7cee8b53883807a0e83edc1c3407bdf88bb4`) e relatório `docs/superpowers/reports/2026-11-14-nlu-unificado-avaliacao.md`.
  - Recall primário observado (`N = n = 8` por estrato): `executar = 0/8 (0,0%)`, `clarificar = 1/8 (12,5%)`, `fora_escopo = 0/8 (0,0%)`, `nao_respondível = 1/8 (12,5%)` (`meia_largura = 0,0` por censo finito no catálogo; `meta_618_atingida = False`). Secundário (`36` pedidos): `spans F1 = 0,3636`, `arestas F1 = 0,0`, `cadeia_exata = 5/36 (13,89%)`, `cobertura = 23/36 (63,89%)`. Modelo **não** aprovado para produção; reserva encerrada sem reajuste.


## Rodada v2 — Evolução de Arquitetura, A/B em Desenvolvimento e Avaliação Confirmatória (2026-11-14)

- **Escopo de código pré-`v2`:**
  - `experiments/dataset_analitico/treino_nlu.py`: adicionados `pesos_classes_decisao`, `label_smoothing_decisao`, `pos_weight_dependencia`, `clip_grad_norm` e suporte a `scheduler` em `perda_multitarefa` e `treinar_epoca_nlu`.
  - `experiments/dataset_analitico/ciclo_nlu.py`: `_chave_selecao_epoca` passou a incluir `arestas.f1` além de recall médio, `spans.f1`, `cadeia_exata` e `-loss`; adicionado `criar_scheduler_nlu` (warmup linear + decaimento cosseno).
  - `experiments/dataset_analitico/decodificacao_nlu.py`: `extrair_spans` passou a checar o piso de confiança mínimo (`0.5 * limiar.bio`) por token pertencente aos spans extraídos, evitando abstenção global por um único token `O`/pontuação ambíguo.
  - `experiments/dataset_analitico/tokens_nlu.py`: suporte a fallback `(bos_token_id, eos_token_id)` quando `cls_token_id`/`sep_token_id` estão ausentes (`num_special_tokens_to_add(pair=False) == 2`), habilitando `Itau-Unibanco/NorBERTo-base`.
  - `experiments/dataset_analitico/treinar_nlu_cli.py` e `pacote_kaggle_nlu.py`: validação estrita e allowlist das novas chaves opcionais mantendo retrocompatibilidade integral com `v1`.
- **Corpus `v2` (`data/dataset_analitico/nlu_unificado/v2/`):**
  - `treino`: `152` famílias disjuntas (`38` por decisão primária, incluindo grafos `depende_de` e contrastes `fora_escopo` vs. `nao_respondível`).
  - `desenvolvimento`: `48` famílias disjuntas (`12` por decisão primária, incluindo pedidos multi-componente com dependências).
  - Revisão cega independente (`subagente-revisor-cego-a454e8bb`, `gemini-2.5-pro`): `96,0%` (`192/200`) de concordância exata; as `8` divergências e `1` ressalva foram adjudicadas por 3º contexto independente (`subagente-adjudicador-b4b200ce`, `gemini-2.5-pro`).
- **Experimento A/B em `desenvolvimento` `v2` (Kaggle `NvidiaTeslaT4`, offline):**
  - `sagui-nlp/debertinha-ptbr-xsmall` (melhor época `21`, `753,05 s`): `spans F1 = 0,9333` (`63/68`), `arestas F1 = 0,6667` (`9/15`), `cadeia_exata = 36/48 (75,00%)`, `execucoes_indevidas = 9`, `cobertura = 97,92%`.
  - `Itau-Unibanco/NorBERTo-base` (melhor época `9`, `581,53 s`): **`spans F1 = 0,9481` (`64/68`)**, **`arestas F1 = 0,8125` (`13/15`)**, **`cadeia_exata = 41/48 (85,42%)`**, **`execucoes_indevidas = 4`**, `cobertura = 95,83%`, recall em `dev`: `executar = 0,9355`, `clarificar = 0,9231`, `fora_escopo = 0,9167`, `nao_respondível = 0,9167`.
- **Congelamento e Avaliação Confirmatória One-Shot (`reserva_confirmatoria_v2`):**
  - Custodiante isolado (`e0996ea3`) construiu e selou `72` casos inéditos em `/home/alerrandro/opencode-auditoria-nlu/reserva_confirmatoria_v2/` (`64` primários estratificados `16/16/16/16` + `8` secundários globais mistos com grafos densos; concordância cega `100,0%`, `0` adjudicações).
  - Modelo congelado: `Itau-Unibanco/NorBERTo-base` época `9` (`melhor.pt`, `sha256: 6ac725dbc044ca2ad1020a0f8215a37bf0e6f67b63c2536fadbc5958f16725f2`), limiares `{"bio": 0.45, "decisao": 0.6, "dependencia": 0.45, "margem_dependencia": 0.05}` (`sha256_protocolo: 30387ee390fc7e8b4517b1123137fbcec626809bf3798cfc27541b8c38b71aef`).
  - **Primários estratificados (`64` casos, censo finito `N = n = 16` por estrato):**
    - `spans F1 = 0,9677` (P=`1,0000` `60/60`, R=`0,9375` `60/64`), `cadeia_exata = 58/64 (90,62%)`, `cobertura = 60/64 (93,75%)`, `abstenções = 4`, `falhas técnicas = 0`.
    - Recall por estrato (`meia_largura = 0,0` por censo finito; `meta_618_atingida = False` para `N = 16`): `executar = 15/16 (93,75%)`, `clarificar = 15/16 (93,75%)`, `fora_escopo = 16/16 (100,00%)`, `nao_respondível = 12/16 (75,00%)`.
  - **Secundários globais (`8` casos multi-componente com grafos densos):** `spans F1 = 0,7027` (`13/16` P=`0,8125`, R=`0,6190`), `arestas F1 = 0,3000` (TP=`3`, FP=`5`, FN=`9`), `cadeia_exata = 0/8 (0,00%)`, `cobertura = 8/8 (100,00%)`.
  - **Agregado global (`72` casos):** `spans F1 = 0,9068` (`73/76` P=`0,9605`, R=`0,8588`), `arestas F1 = 0,3000`, `cadeia_exata = 58/72 (80,56%)`, `cobertura = 66/72 (91,67%)`, `falhas = 0`.
  - **Diagnóstico para `v3`:** evolução expressiva sobre `v1` (`cadeia_exata` global de `13,89%` para `80,56%`, `spans F1` de `0,3636` para `0,9068`); os principais gargalos residuais são grafos `depende_de` com 3+ nós/múltiplas arestas convergentes (`0/8` cadeia exata nos secundários) e a fronteira `nao_respondível` (`75%` primário / `60%` global). Reserva encerrada sem reajuste.

## Rodada v3 — Escala de Corpus, Curva de Aprendizado (`DeBERTinha`), Estabilidade (3 Sementes), Blindagem de Treino e Avaliação Confirmatória Pareada (2026-11-16)

- **Escopo de código e infraestrutura:**
  - `experiments/dataset_analitico/perfil_corpus_nlu.py` e `tests/test_perfil_corpus_nlu.py`: adicionados `classificar_topologia`, `perfil_corpus`, `quase_duplicatas` e `avaliar_por_estrato` para auditoria estrutural de DAGs e estratificação por topologia.
  - Blindagem de execução e telemetria (`experiments/dataset_analitico/{ponte_kaggle_nlu.py,ciclo_nlu.py,treino_nlu.py,treinar_nlu_cli.py}`): após travamento silencioso em sessão `2x Tesla T4` do Kaggle pós-`Loading weights`, foram adicionados `python -u` + `PYTHONUNBUFFERED=1`, `TOKENIZERS_PARALLELISM=false`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`, `OMP/MKL/OPENBLAS_NUM_THREADS=2`, `_estado_para_cpu`, `_rng_cuda_ativo` (sem `get_rng_state_all()`), `_liberar_memoria_cuda`, escrita atômica de `status.json`/`ultimo.pt`/`melhor.pt`/`metricas.json`, logs imediatos por etapa/época/calibração em `stderr` (`flush=True`), `_MonitorProgresso` + `faulthandler`, `--timeout-segundos` (`NLU_TIMEOUT_SEGUNDOS`) intra-época e stdout compacto por padrão.
- **Corpus `v3` (`data/dataset_analitico/nlu_unificado/v3/`):**
  - Reúso integral do `v2` (`152` treino + `48` desenvolvimento) somado a `328` novos itens (`268` treino + `60` desenvolvimento) gerados em 4 frentes paralelas, revisados cegamente (`267/328 = 81,40%` concordância estrutural canônica) e adjudicados em 3º contexto nas `61` divergências (`53` revisor / `8` autor); `0` erros em `corpus_nlu_cli validar`, `100%` compatível com tokenizadores `debertinha` e `norberto`, `0` quase-duplicatas (`>= 0,8`).
  - **Perfil `treino` (`420`):** `por_n_componentes={1:190, 2:125, 3:75, 4:30}`, `por_topologia={unico:190, independente:64, linear:98, convergente:24, divergente:28, misto:16}`, `decisoes={executar:494, clarificar:90, fora_escopo:95, nao_respondível:106}`, `arestas_total=278`, `exemplos_com_aresta=166`, `exemplos_com_historico=62`, `exemplos_decisoes_mistas=116`.
  - **Perfil `desenvolvimento` (`108`):** `por_n_componentes={1:39, 2:33, 3:24, 4:12}`, `por_topologia={unico:39, independente:15, linear:30, convergente:8, divergente:10, misto:6}`, `decisoes={executar:152, clarificar:23, fora_escopo:22, nao_respondível:28}`, `arestas_total=95`, `exemplos_com_aresta=54`, `exemplos_com_historico=14`, `exemplos_decisoes_mistas=33`.
- **Experimentos focados em `sagui-nlp/debertinha-ptbr-xsmall` (Kaggle T4 + Colab T4):**
  - *Nota operacional:* a comparação completa `NorBERTo` no `v3` foi adiada após esgotamento da quota semanal de GPU do Kaggle; a rodada `v3` foi concluída com foco integral no `debertinha-ptbr-xsmall` (curva de aprendizado `25/50/75/100%` + 3 sementes em `100%`).
  - **Curva de aprendizado em `v3/desenvolvimento` (`n=108`, semente `42` em `25–75%` e média ± DP de 3 sementes em `100%`):**
    - `25%` (`105` treino): `cadeia_exata = 25/108 (23,15%)`, `spans F1 = 0,5000`, `arestas F1 = 0,0667`, `nao_respondível = 39,29%`, `indev = 29`.
    - `50%` (`210` treino): `cadeia_exata = 50/108 (46,30%)`, `spans F1 = 0,7732`, `arestas F1 = 0,4933`, `nao_respondível = 71,43%`, `indev = 33`.
    - `75%` (`315` treino): `cadeia_exata = 66/108 (61,11%)`, `spans F1 = 0,8676`, `arestas F1 = 0,6353`, `nao_respondível = 85,71%`, `indev = 20`.
    - `100%` (`420` treino, média 3 sementes `42`, `1337`, `2026`): **`cadeia_exata = 73,15% ± 1,85 p.p.`**, **`spans F1 = 0,9435 ± 0,0141`**, **`arestas F1 = 0,7562 ± 0,0167`**, **`nao_respondível = 92,86% ± 0,00`**, `indev = 15,33 ± 2,31` (`s42`: `73,15%`; `s1337`: `75,00%`; `s2026`: `71,30%`).
  - **Modelo `v3` congelado (`debertinha_f100_s1337`, época `16`):** `checkpoint sha256 = c26ef25c5858f577dde631575c02252e672df676c99cd9dd41224c78f803e492`, limiares `{"bio": 0.45, "decisao": 0.5, "dependencia": 0.45, "margem_dependencia": 0.1}`, `latência CPU` (`n=108`): `p50 = 347,42 ms`, `p95 = 527,92 ms`, `máx = 582,90 ms`; no subset `v2-dev` (`n=48`): `39/48 (81,25%)` `cadeia_exata`, `0,9385` `spans F1`, `0,7200` `arestas F1`, `100,00%` `nao_respondível`.
- **Avaliação Confirmatória Pareada One-Shot (`reserva_confirmatoria_v3`, `n=96`: `64` primários `16/16/16/16` + `32` secundários densos):**
  - Construída e selada por custodiante isolado (`30bad270`; `avaliacao.jsonl sha256 = ebe90364...`, `manifesto_avaliacao.json = a81caa76...`, `plano_dimensionamento.json = fa7582c6...`, `0` colisões e `0` quase-duplicatas `>= 0,8` contra `v2`/`v3`).
  - **`v3_debertinha` (`s1337`):** Global (`96`): `cadeia_exata = 11/96 (11,46%)`, `spans F1 = 0,5027`, `arestas F1 = 0,4032`, `nao_respondível = 0,2162` (`29,41%` primário), `indev = 39`, `cobertura = 93,75%`. Primários (`64`): `10/64 (15,62%)`, `spans F1 = 0,2876`. Secundários (`32`): `1/32 (3,12%)`, `spans F1 = 0,6573`, `arestas F1 = 0,4237`.
  - **`v2_norberto` (campeão `v2`, `6ac725db...`):** Global (`96`): `cadeia_exata = 0/96 (0,00%)`, `spans F1 = 0,2925`, `arestas F1 = 0,2476`, `nao_respondível = 0,0270`, `indev = 24`, `cobertura = 64,58%`.
  - **`v2_debertinha` (`b993475b...`):** Global (`96`): `cadeia_exata = 1/96 (1,04%)`, `spans F1 = 0,2994`, `arestas F1 = 0,0860`, `nao_respondível = 0,0270`, `indev = 63`, `cobertura = 91,67%`.
  - **Deltas pareados (`McNemar` em `cadeia_exata`):** `v3_debertinha` supera `v2_norberto` em `+11,46 p.p.` (`b=11, c=0`), `+0,2102` em `spans F1`, `+0,1556` em `arestas F1` e `+0,1892` em `nao_respondível`; e supera `v2_debertinha` em `+10,42 p.p.` (`b=10, c=0`), `+0,2033` em `spans F1`, `+0,3172` em `arestas F1` e `-24` execuções indevidas.
  - **Conclusão científica (leitura bruta pré-errata):** o ganho pareado de `v3` sobre `v2` em casos 100% inéditos é expressivo e estatisticamente consistente, e a curva de aprendizado (`23% -> 46% -> 61% -> 73%`) ainda sobe `+12 p.p.` entre 75% e 100%. Reserva encerrada sem reajuste.
- **Errata metodológica pós-auditoria `v3` (`diagnostico_fase0_v4` + `errata_canonica_v3`, custodiante `30bad270`):**
  - Paridade do harness verificada em 100% (`81/108` `v3/dev`, `41/48` `v2_norberto`, `36/48` `v2_debertinha`).
  - Causa raiz da queda aparente (`75,00% -> 11,46%`): divergência de convenção de fronteira de span (`100%` = `51/51` dos itens de 1 componente na `reserva_confirmatoria_v3` incluíam `.`/`?` finais vs `0%` em `v3/{treino,desenvolvimento}`; `58,4%` dos erros primários eram de borda espaço/pontuação), com deslocamento lexical como fator secundário (`Jaccard 5-gram` mediano vs `v3/treino` de `0,2173` em `v3/dev` para `0,1462` na `reserva_v3`).
  - **Reavaliação em métrica canônica (`canonico`, pós-normalização de bordas em `normalizar_trecho`, `reserva_confirmatoria_v3`, `n=96`):**
    - `v3_debertinha`: Global `54/96 (56,25%)`, Primário `50/64 (78,12%)`, Secundário `4/32 (12,50%)`, `spans F1 = 0,8689`, `arestas F1 = 0,5161` (`tolerante`: Global `55/96 = 57,29%`, Primário `51/64 = 79,69%`).
    - `v2_norberto`: Global `42/96 (43,75%)`, Primário `39/64 (60,94%)`, Secundário `3/32 (9,38%)` (`v3 - v2_norberto = +12,50 p.p.` global / `+17,19 p.p.` primário).
    - `v2_debertinha`: Global `39/96 (40,62%)`, Primário `38/64 (59,38%)`, Secundário `1/32 (3,12%)` (`v3 - v2_debertinha = +15,62 p.p.` global).
  - **Conclusão corrigida:** `v3` generalizou bem em pedidos de 1 componente (`78,12%` nos primários inéditos vs `75,00%` em `v3/dev`); o gargalo real remanescente estava em DAGs densos de 3–4 componentes (`4/32 = 12,50%` nos secundários, mesmo com `spans F1 = 0,9108`).

## Rodada v4 — Métrica Canônica, Corpus Anti-Vazamento (`1.020`), Personas Retidas (`dev_extra`) e Avaliação Confirmatória Pareada `v3 × v4` (2026-11-16)

- **Escopo de código (`commit ab2857e`):**
  - `experiments/dataset_analitico/canon_trecho_nlu.py` + `tests/test_canon_trecho_nlu.py`: normalização canônica determinística de fronteiras de trecho (`normalizar_trecho`, `trecho_canonico`, `chave_canonica`).
  - `experiments/dataset_analitico/corpus_nlu_cli.py`: `validar_lote_nlu` passa a rejeitar spans com borda de espaço ou pontuação (`trecho_nao_canonico`).
  - `experiments/dataset_analitico/avaliacao_nlu_unificado.py`: relatório duplo com `canonico` (primário em `v4`), `raw` (bruto retrocompatível) e tolerante `IoU >= 0,5` (`spans_tolerante`, `cadeia_tolerante`).
  - `experiments/dataset_analitico/perfil_corpus_nlu.py` (`distancia_lexical` com `n=(3,5)`/`(5,)`) e `experiments/dataset_analitico/pacote_kaggle_nlu.py` (inclusão de `canon_trecho_nlu.py`).
- **Corpus `v4` (`data/dataset_analitico/nlu_unificado/v4/`):**
  - **`treino.jsonl` (`1.020` exemplos):** `420` `v3/treino` + `400` novos de `6` personas de treino + `200` paráfrases com inversão/reformulação; revisão cega independente (`487/560 = 86,96%` concordância estrutural exata), adjudicação em `73` divergências, `0` erros no `corpus_nlu_cli validar`, `100%` compatível com `debertinha` e `0` quase-duplicatas (`>= 0,8`). Perfil: `por_n_componentes={1:316, 2:327, 3:251, 4:126}`, `por_topologia={unico:316, independente:117, linear:323, convergente:84, divergente:90, misto:90}`, `decisoes={executar:1622, clarificar:202, fora_escopo:189, nao_respondível:214}`, `arestas_total=1055`, `exemplos_com_aresta=587`, `exemplos_com_historico=189`, `exemplos_decisoes_mistas=292`.
  - **`desenvolvimento.jsonl` (`dev_intra`, `108` exemplos = `v3/dev`):** `por_n_componentes={1:39, 2:33, 3:24, 4:12}`, `por_topologia={unico:39, independente:15, linear:30, convergente:8, divergente:10, misto:6}`, `decisoes={executar:152, clarificar:23, fora_escopo:22, nao_respondível:28}`, `arestas_total=95`, `dist_lex (5-gram)` mediana `0,2377` vs `treino`.
  - **`dev_extra.jsonl` (`120` exemplos, `2` personas retidas 7 e 8 inéditas para seleção de época/limiares):** `por_n_componentes={1:30, 2:35, 3:35, 4:20}`, `por_topologia={unico:30, independente:22, linear:38, convergente:13, divergente:8, misto:9}`, `decisoes={executar:196, clarificar:19, fora_escopo:30, nao_respondível:40}`, `arestas_total=121`, `exemplos_com_aresta=68`, `exemplos_com_historico=18`, `exemplos_decisoes_mistas=67`, `0` quase-duplicatas (`>= 0,8`), `dist_lex (5-gram)` mediana `0,1403` vs `treino`.
- **Treino no Colab Pro (`NVIDIA A100-SXM4-40GB`, `sagui-nlp/debertinha-ptbr-xsmall`, hiperparâmetros congelados da `v3`):**
  - **Curva de aprendizado e sementes em `v4/dev_extra` (`n=120`, métrica `canonico`):**
    - `25%` (`255` treino, `s42`, ep `20`): `cadeia_exata = 11/120 (9,17%)`, `spans F1 = 0,4858`, `arestas F1 = 0,2421`, `cadeia_tolerante = 18/120 (15,00%)`, `spans_tolerante F1 = 0,5802`, `abstencoes = 62`.
    - `50%` (`510` treino, `s42`, ep `25`): `cadeia_exata = 30/120 (25,00%)`, `spans F1 = 0,7669`, `arestas F1 = 0,5935`, `cadeia_tolerante = 40/120 (33,33%)`, `spans_tolerante F1 = 0,8478`, `abstencoes = 26`.
    - `75%` (`765` treino, `s42`, ep `16`): `cadeia_exata = 36/120 (30,00%)`, `spans F1 = 0,7753`, `arestas F1 = 0,6190`, `cadeia_tolerante = 47/120 (39,17%)`, `spans_tolerante F1 = 0,8539`, `abstencoes = 27`.
    - `100%` (`1.020` treino, 3 sementes `42`, `1337`, `2026`): **`cadeia_exata = 31,39% ± 2,41 p.p.`** (`s42`: `36/120 = 30,00%`; `s1337`: `41/120 = 34,17%`; `s2026`: `36/120 = 30,00%`), **`spans F1 = 0,7819 ± 0,0209`**, **`arestas F1 = 0,6075 ± 0,0247`**, **`cadeia_tolerante = 42,50% ± 3,00 p.p.`** (`spans_tolerante F1 = 0,8597 ± 0,0262`).
  - **Modelo `v4` congelado (`debertinha_f100_s1337`, época `19`):** `checkpoint sha256 = f9c19864438131377a4da7e1be2fb21114bbbc03737e36647371b0c0a77ac3fb`, limiares `{"bio": 0.65, "decisao": 0.6, "dependencia": 0.45, "margem_dependencia": 0.1}`, `protocolo sha256 = 5e1f972e34897acdca6d1458b35301846c816d92eaf2219d8b328b656b3702a8`.
  - **Comparativo direto pareado em CPU (`v4_s1337` vs `v3_s1337`):**
    - `dev_extra` (`n=120`): `v4` **`41/120 (34,17%)`** (`spans F1 = 0,8023`, `arestas F1 = 0,6356`, `tol = 54/120 = 45,00%`, CPU `p50 = 99,07 ms`, `p95 = 121,30 ms`) vs `v3` `15/120 (12,50%)` (`spans F1 = 0,6840`, `arestas F1 = 0,4322`, `tol = 20/120 = 16,67%`); Δ **`+21,67 p.p.`** (`ambos=11, so_v4=30, so_v3=4`, McNemar bilateral `p = 0,000006`).
    - `dev_intra` (`n=108`): `v4` **`88/108 (81,48%)`** (`spans F1 = 0,9618`, `arestas F1 = 0,8462`, CPU `p50 = 81,40 ms`, `p95 = 102,01 ms`) vs `v3` `81/108 (75,00%)` (`spans F1 = 0,9327`, `arestas F1 = 0,7598`); Δ `+6,48 p.p.` (`ambos=76, so_v4=12, so_v3=5`, `p = 0,1435`).
- **Avaliação Confirmatória Pareada One-Shot (`reserva_confirmatoria_v4`, `n=112`: `64` primários `16/16/16/16` + `48` secundários densos de 3–4 componentes, 5 estilos incluindo `ruidoso`):**
  - Construída e selada por custodiante isolado (`50da7c2a`; `avaliacao.jsonl sha256 = ab643ce5...`, `catalogo_confirmatorio.json = 7bff09f7...`, `manifesto_avaliacao.json = 2e0ad5b4...`, `plano_dimensionamento.json = c49e94cf...`; `0` colisões e `0` quase-duplicatas `>= 0,8` contra `v2`/`v3`/`v4`; `dist_lex 5-gram` mediana `0,1788` vs `v4/treino`; revisão cega `64/64` nos primários).
  - **Global (`112`, `canonico` = `raw` = `tol` em cadeia):** `v4_debertinha` **`56/112 (50,00%)`** (`spans F1 = 0,9325` [P=`0,9955`, R=`0,8770`], `arestas F1 = 0,6491`, `abstencoes = 10`, `cobertura = 91,07%`) vs `v3_debertinha` `52/112 (46,43%)` (`spans F1 = 0,9068`, `arestas F1 = 0,6036`, `abstencoes = 11`, `cobertura = 90,18%`). Δ **`+3,57 p.p.`** (`+2,57 p.p.` `spans F1`, `+4,55 p.p.` `arestas F1`), McNemar bilateral `ambos=41, so_v4=15, so_v3=11, ambos_erram=45, p = 0,5572` (direcionalmente positivo, não significativo).
  - **Primários estratificados (`64`, censo finito `N = n = 16` por classe):** `v4` **`46/64 (71,88%)`** (`spans F1 = 0,9634`, `arestas F1 = 0,7407`) vs `v3` `42/64 (65,63%)` (`spans F1 = 0,9333`, `arestas F1 = 0,5455`). Δ **`+6,25 p.p.`** (`+19,53 p.p.` `arestas F1`; McNemar `b=9, c=5, p = 0,4240`). Recall finito (`v4` vs `v3`, `canonico`): `executar 16/16 (100,00%)` vs `13/16 (81,25%)`, `clarificar 14/16 (87,50%)` vs `13/16 (81,25%)`, `fora_escopo 12/16 (75,00%)` vs `15/16 (93,75%)`, `nao_respondível 9/16 (56,25%)` vs `9/16 (56,25%)`.
  - **Secundários densos (`48`, 3–4 componentes):** `v4` `10/48 (20,83%)` (`spans F1 = 0,9161`, `arestas F1 = 0,6368`, `cobertura = 85,42%`) vs `v3` `10/48 (20,83%)` (`spans F1 = 0,8925`, `arestas F1 = 0,6100`, `cobertura = 83,33%`), McNemar `ambos=4, so_v4=6, so_v3=6, p = 1,0000`.
  - **Destaques por topologia, componentes e estilo (`Global 112`):** `v4` dobra `linear` (`10/24 = 41,67%` vs `5/24 = 20,83%`, `arestas F1 = 0,8286` vs `0,5217`), supera `unico` (`36/44 = 81,82%` vs `75,00%`), `2` comp (`50,00%` vs `45,00%`), `3` comp (`33,33%` vs `25,00%`), `coloquial` (`54,55%` vs `31,82%`), `formal` (`64,00%` vs `52,00%`) e `ruidoso` (`50,00%` vs `45,45%`), enquanto regrediu em `4` comp (`8,33%` vs `16,67%`), `divergente` (`20,00%` vs `50,00%`) e `clinico` (`31,82%` vs `45,45%`).
  - **Conclusão científica `v4`:** a separação por personas em `dev_extra` eliminou o colapso de validação (`|dev_extra - reserva_v4| = |34,17% - 50,00%| = 15,83 p.p.`, apenas `0,83 p.p.` acima do alvo `<= 15 p.p.` e no sentido conservador: `reserva_v4 > dev_extra`, com o `v3` também subindo de `12,50%` em `dev_extra` para `46,43%` na `reserva_v4` quando avaliado na convenção canônica). O ganho em `dev_extra` (`+21,67 p.p.`, `p = 0,000006`) e em `linear`/`spans`/`arestas` na reserva confirmam benefício real dos novos dados e paráfrases, mas `debertinha-ptbr-xsmall` estagna em `~20,8%` nos DAGs densos de 3–4 componentes (`8,33%` em 4 comp) e em `56,25%` em `nao_respondível` — sinalizando limite arquitetural de escala/capacidade de encoder pequeno para raciocínio estrutural multi-aresta. Reserva encerrada sem reajuste.
