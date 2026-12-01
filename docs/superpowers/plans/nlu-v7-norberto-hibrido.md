# Plano executável — NLU v7: NorBERTo documental, analítico e misto

## Estado e objetivo

**Estado:** E0, E1 e E1.2 concluídas; E2 em andamento (hardening v1.1.9 congelado, Piloto 2-A Lote 0 validado; próxima ação: fechar Onda 1 de `dev_interno` 40/40).
Contrato K5 implementado (`2.0.0`), solver exato de 543 DAGs integrado (`dfa9371`) e pipeline ADR-007 endurecido em `v1.1.9` (`51041b9`).
**Atualização experimental:** o NorBERTo v7 `s42` já foi treinado e avaliado em
modo diagnóstico. Isso não fecha E2 nem promove o modelo. O percurso de
retomada, com critérios de parada, está em [E4.1](#e41--percurso-de-retomada-após-o-s42).

**Prioridade determinada pelo usuário:** treinar o NorBERTo para atacar o
roteamento e a decomposição, não ampliar rotas temporárias descartáveis.
Cada etapa concluída e verificada terá seu commit, sem alterações alheias.
PET-SAUDE permanece fora do escopo, inclusive alterações naquele repositório.

Objetivo: ajustar conjuntamente o encoder e as cabeças para decompor perguntas,
atribuir cinco decisões por componente e prever dependências. O modelo interpreta;
não autoriza execução, não conhece SQL do provedor e não substitui o RAG.

Este é o plano ativo da evolução NLU. Os planos v1–v6 permanecem históricos.
O desacoplamento já entregue continua sendo uma restrição arquitetural, não uma
justificativa para restaurar o resolvedor analítico antigo.

Documentos de apoio:

- [ADR-007 v1.1.7: Pipeline Híbrido do Corpus NLU v7](../../adr/ADR-007-nlu-v7.md).
- [Fundamentação, metodologia v6 e pesquisa recente](../specs/nlu-v7-fundamentacao.md).
- [Primeira fatia documental já entregue](../reports/roteamento-documental-primeira-fatia.md).
- [Contrato atual de consultas externas](../../integracoes-consultas.md).

## 1. Escopo e decisões fixadas

### Incluído nesta rodada

1. Guia de anotação e contrato versionado K5, compatível com reprodução K4.
2. Corpus sintético fundamentado no acervo local, revisado cegamente por IA.
3. Separação por famílias/raízes de geração, calibração e reserva custodiada.
4. Fine-tuning conjunto do **Itau-Unibanco/NorBERTo-base**.
5. Diagnóstico dos déficits v6 e avaliação reproduzível do baseline v7.
6. Ablação pequena do decoder; outras melhorias somente após diagnóstico.

### Não é pré-requisito do treino

- Executor DAG híbrido, paralelismo, síntese unificada ou mudanças no frontend.
- Verificador neural adicional, refinamento entre arestas ou fallback Gemma.
- Retreinar outro encoder ou comparar NorBERTo com DeBERTinha nesta rodada.
- Homologação do acervo operacional, deployment ou execução automática de dados.

### Restrições permanentes

- Não expandir `_documental_direto`; mantê-lo congelado até substituição validada.
- Não remapear `fora_escopo` para documental.
- Não importar `experiments/` em produção nem copiar o runtime NLU para lá.
- Não reconectar `composicao_nlu`/`parametrizacao`/SQL SRAG ao caminho HTTP.
- Capacidades, regras de negócio, autorização e consultas pertencem ao provedor.
- Manter confirmação atual até uma avaliação específica justificar outra política.
  Nenhuma métrica de NLU, isoladamente, autoriza remover esse controle.
- Não usar dados de pacientes ou perguntas privadas na geração do corpus.

## 2. Semântica e convenções que o corpus deve fixar

Ordem de rótulos v7: `executar`, `clarificar`, `fora_escopo`,
`nao_respondível`, `documental`. Os quatro índices antigos não mudam.

| Decisão | Significado |
|---|---|
| executar | Pedido analítico descritivo em vigilância/saúde candidato à resolução; não é permissão para GET/SQL |
| documental | Pedido de definição, protocolo clínico geral ou evidência documental em vigilância/saúde |
| clarificar | Informação ausente ou ambiguidade relevante que o usuário pode resolver |
| fora_escopo | Assunto fora da saúde pública, ato/prescrição clínica individual, nexo causal ou ação administrativa/escrita |
| nao_respondível | Limitação estrutural/epidemiológica de dados (população oculta não testada, variável privada/financeira, PII/CPF ou certeza futura exata) |

O guia contém exemplos limítrofes e razões explícitas (emenda E0.2). Controles
negativos sintéticos (CPF/prontuário fictício ou caso clínico individual) são
mantidos como exemplos ativos (`nao_respondível`/`fora_escopo`), nunca
quarentenados nem substituídos por charadas matemáticas. Ausência de operação no
deployment e falha técnica são estados posteriores, não rótulos ouro.

- Perguntas mistas têm decisões por componente; não recebem uma sexta classe.
- Componentes contíguos e não sobrepostos, ancorados na pergunta original e
  invariantes a `canon_trecho_nlu.py` (`trecho_saneado_v6`: sintagmas-ponte e
  preâmbulos de cortesia/finalidade permanecem fora do span, no gap `O`).
  Preserva-se a decomposição de cadeias multi-etapa do corpus v6; histórico é
  contexto, não ouro.
- Offsets são pontos de código Python. Normalização não altera a entrada anotada.
- `A.depende_de = [B]` significa **A depende de B**; B executaria primeiro.
  Diagramas de fluxo devem declarar a convenção se usarem setas invertidas.
- Ordem textual não determina precedência; referências posteriores são elegíveis
  até o teto de 15% nos conjuntos.
- Arestas analítico↔documental são permitidas quando a pergunta as exige.
- Ciclos, referências ausentes, IDs repetidos e autodependências são inválidos.
- Perguntas válidas com mais de quatro componentes **não** são rotuladas com
  `componentes = []`: o teto de quatro componentes é imposto pós-BIO pela
  `PoliticaSeletivaNLU`, evitando envenenar o CRF com `alvo_bio = [O, ...]`.
  A cota artificial de globais foi zerada (`globais = 0` na E0.2).

**Separar intenção de incerteza:** `clarificar` ouro descreve o pedido.
Abstenção do modelo sobre um pedido claro é limitação do modelo. Registrar ambas
separadamente na avaliação, mesmo que a interface ainda use envelope semelhante.

## 3. Fontes locais e geração do corpus

Originais: `docs/*.pdf`. Texto de trabalho: `data/cache/md/*.md`.
Acervo confirmado: GVS volumes 1–3, **6ª edição revisada, 2024**; Guia de
Vigilância Integrada da Covid-19, Influenza e outros Vírus Respiratórios,
**1ª edição, 2024**. Não usar a referência equivocada “volume único, 2023”.
O dicionário de dados local pode orientar terminologia, não introduzir esquema
SQL no contrato do modelo.

Registrar documento, edição, hash PDF/Markdown, seção e página conferível no PDF.
Não presumir que Markdown preserva páginas, tabelas ou posologias. A fonte
fundamenta o cenário; não é uma resposta a ser memorizada pelo encoder.

### Processo de geração

1. Definir cenário, componentes, decisões e dependências pretendidas.
2. Produzir pergunta/histórico e variantes linguísticas fundamentadas.
3. Outro contexto reconstruir a interpretação sem ver a anotação inicial.
4. Confrontar pergunta e estrutura; corrigir ou colocar em quarentena.
5. Validar estrutura e tokenização; registrar hashes e proveniência.

O grafo planejado não vira ouro automaticamente: a pergunta precisa realmente
expressá-lo. Identificadores distintos não comprovam independência semântica.

Manter `v6/` e reservas anteriores imutáveis. No treino v7, migrar diretamente
(`v6_treino_migrado_k5`, `1.0.0 → 2.0.0`) o estoque saneado de `v6/treino.jsonl`,
revisando cegamente em K5 (`v6_treino_revisado_k5`) apenas os casos de
orientação clínica/normativa geral anteriormente em `fora_escopo` para
reclassificação para `documental`. Exemplos migrados ou revisados do v6 ficam
exclusivamente no treino. Nunca incorporar perguntas confirmatórias antigas nem
consultar seus textos para construir exemplos novos.

### Matriz inicial de cobertura, não prevalência

- Meta de planejamento (emenda E0.2): 4.000 representáveis no treino (`800`
  índices por decisão; `globais = 0`), `150` em cada dev/holdout (`30` índices
  por decisão) e `1.000` na reserva (`200` por decisão).
- Distribuição 20/30/30/20% de 1/2/3/4 componentes e metas mínimas de
  topologias convergentes (`>= 250` treino / `>= 15` dev/holdout / `>= 100`
  reserva) e divergentes (`>= 250` treino / `>= 15` dev/holdout / `>= 100`
  reserva) aplicam-se a todas as partições representáveis, com máximo de 15% de
  arestas reversas.
- Cruzar quantidade com decisão, topologia, histórico, negação, elipse,
  referência posterior, posição textual e preâmbulos `1c` / estilo.
- Incluir contrastes mínimos entre pares independentes e anafóricos dependentes.
  Todas as variantes do mesmo cenário ficam na mesma partição.
- Reservar combinações estruturais inéditas, não somente personas inéditas.
- O corpus permanece estritamente no domínio de epidemiologia e vigilância em
  saúde; perguntas de outros domínios só entram como controles negativos
  `fora_escopo`.
- Não inventar famílias artificiais apenas para atingir contadores nominais;
  `min_raizes` tem caráter diagnóstico no treino.

Tamanhos e proporções são congelados no desenho E0.2, antes de treinar.
Não alegar balanceamento sem contar decisões, aridades e topologias em todas
as partições.

## 4. Sequência de execução e gates

Cada etapa tem um responsável de implementação e outro de verificação quando
houver delegação. O orquestrador reconcilia os artefatos e faz o commit.

### E0 — Congelamento metodológico e reprodução v6

- [x] Inventariar fontes locais e regras de anotação, incluindo casos de fronteira.
- [x] Reconciliar a grade de 54 limiares do pacote Colab com os 56 da configuração
  v6 atual; registrar origem e momento da escolha, sem reescrever o passado.
- [x] Investigar a cobertura de revisão de `dev_extra`: 180 registros para 300 casos.
- [x] Fixar unidades, splits, metas, sementes, orçamento e ambiente de execução.
- [x] Definir a perda seletiva estrita v7: unidade de aceitação, evento de erro,
  numerador/denominador, omissões e abstenções. Não confundir índice com pergunta.
- [x] Registrar baseline v6, seu checkpoint e limites da comparação.

Fechamento: [evidências E0](../reports/nlu-v7-e0-congelamento.md).
Regra, inventário, desenho e casos de conformidade estão em
[`data/dataset_analitico/nlu_unificado/v7/`](../../../data/dataset_analitico/nlu_unificado/v7/).
Grade 54+2 reconciliada; origem/cronologia da mudança de limiar não comprovadas.
Revisão externa comprovada em 90/150+90/150, sem declaração de tipo/cegueira
nesse arquivo. Orçamento é teto de parada; GPU/provedor ainda dependem do gate E3.

**Artefatos:** `v7/guia_anotacao.md`, `v7/fontes.json`, desenho experimental e
relatório de reconciliação em `docs/superpowers/reports/`.
Nada de reserva selada será aberto para essa reconciliação.

**Aceite:** distinção explícita entre evidência, lacuna e hipótese; contagens,
hashes e links verificados. As lacunas históricas podem ser documentadas como
não resolvidas, mas não substituídas por declarações de reprodução exata.
**Commit:** `docs(nlu): freeze v7 annotation and evaluation design`.

### E1 — Contrato K5 e caminho de treinamento

- [x] Introduzir contrato v7 explicitamente versionado; implementado `2.0.0`.
- [x] Parametrizar K e ordem de classes no modelo, treino, loss, decoder e avaliador.
  Não basta alterar uma constante: há validações K4 fixas no código atual.
- [x] Preservar leitura/reprodução K4; rejeitar config, pesos e rótulos incompatíveis.
- [x] Registrar contrato, configuração, revisão/tokenizer, classes e hashes no artefato.
- [x] Revisar políticas que hoje tratam apenas `executar`, incluindo margem das
  arestas: dependências documentais não podem receber tratamento acidentalmente fraco.
- [x] Testar forward/loss/backprop K5, offsets Unicode, DAG, decisões e abstenção.
- [x] Provar import da NLU sem SQL/RAG e sem loaders experimentais.

Fechamento: [implementação e evidências E1](../reports/nlu-v7-e1-k5.md).
Suíte completa (após patch pós-E1): `make test-fast` com 1.747 passed, 3 deselected e
1 xfailed preexistente; `make audit` e `uv build` aprovados.
`make complexidade` passa com **exit 0** (rank <= C em todos os blocos) e os validadores
estritos `particoes_nlu_v7.py` / `cobertura_nlu_v7.py` e empacotamento K5 foram integrados.
O primeiro conjunto de avaliação teve RED retrospectivo; correções posteriores
têm RED/GREEN cronológico. Nenhum treino real ou migração HTTP foi feito.

**Escopo provável:** `src/epidemai/nlu/` e consumidores de treino/avaliação em
`experiments/dataset_analitico/`. Não migrar HTTP nesta etapa.
Preservar CRF, pooling/contexto de spans e arquitetura relacional v6 como baseline.
Não adicionar novos flags de arquitetura sem necessidade comprovada.

**Aceite:** TDD RED/GREEN; K4 continua válido; incompatibilidades falham explicitamente;
K5 treina e decodifica exemplos minúsculos offline com cinco classes.
**Commit:** `feat(nlu): support versioned five-decision training`.

### E1.2 — Unificação Kaggle/NLU e Solver Global Exato de 543 DAGs (`dfa9371`)

- [x] Unificar `CAMPOS_CONFIG_OBRIGATORIOS` e `CAMPOS_CONFIG_OPCIONAIS` em `experiments/dataset_analitico/treinar_nlu_cli.py`, delegando validação de schema/preflight em `pacote_kaggle_nlu.py` e preservando o bloqueio físico de caminhos reservados.
- [x] Implementar solver global exato de DAGs válidos para $n \le 4$ componentes (`1, 3, 25, 543` DAGs em `src/epidemai/nlu/decodificacao_nlu.py`) via log-odds calibrado frente a `limiares.dependencia` (`decodificacao_global_dag`).
- [x] Adicionar modo configurável de confiança seletiva por margem de fronteira (`modo_confianca_seletiva="margem_dag"`), mantendo o modo baseline (`"minimo"` / guloso) retrocompatível para ablação pareada na E4.

### E2 — Corpus v7 revisado e partições congeladas (`ADR-007 v1.1.7 → v1.1.9`)

**Progresso verificado em E2 (em execução — Piloto 2-A Lote 0 validado):**

- [x] **E2.0a — ADR-007 v1.1.7 e Contrato MILP/Diversidade (`4640077`):** congelados [ADR-007-nlu-v7.md](../../adr/ADR-007-nlu-v7.md) (`v1.1.7`) e [desenho_experimental.json](../../../data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json); implementados `schema_desenho_v7.py` (solver HiGHS + desempate de reuso `v6` + simetria `(3, 'misto')`), `particoes_nlu_v7.py`, `cobertura_nlu_v7.py` (Cramér's $V \le 0,15$), `auditoria_vazamento_v7.py` (Shortcut Probe, descontaminação e 4 métricas automáticas de diversidade), `alinhador_spans_v7.py` (`NFC` + code points) e `construir_corpus_adr007_v7`.
- [x] **E2.0b — Catálogo Semântico Tipado e Acervo Desacoplado:** extraído `acervo_documental_v7.py` (`8.141` blocos verificados por SHA-256, `5.246` retidos em `1.959` famílias documentais, preservando `58` definições curtas normativas); refatorado `recursos_blueprint_v7.py` (`PerfilAgravo`, `LocalidadeCatalogo` disjunta por UF, `CategoriaOOD` alinhada à E0.2 com famílias disjuntas e `ano_referencia` dinâmico, `AncoraDocumental` particionada por `familia_documental` com deduplicação por conteúdo e `0` sobreposições, `clarificar` com `slot_ausente_ou_ambiguo` garantido e `ValidadoresRecursos`); integrado em `planejador_blueprints_v7.py` (pares mínimos contrafactuais com agravo compatível compartilhado) e `realizador_llm_v7.py`.
- [x] **E2.1a — Controle Negativo Local (`8 GB RAM`):** calibrados em CPU `hotchpotch/bekko-embedding-v1-a25m` (`max_seq=384`) + carregamento sequencial `unicamp-dl/mMiniLM-L6-v2-pt-v2` (`float32`) + `mDeBERTa-v3-base-xnli` (`int8` ONNX) em `controle_negativo_fase1a.json` (`neg_facil` FP `4/100`, `neg_dificil` FP `3/100`, `pos_real` TP `26/30` em `portao=True, mMiniLM >= 0,50, limiar_nli=0,0`).
- [x] **E2.1b — Calibração Empírica (`dev_cal_limiares`):** concluído piloto inicial de `100` itens em `dev_cal_limiares.jsonl` (comitado em `afb6a5b`) + `relatorio_piloto_100_dev_cal.json` (`aproveitamento=100%`, `Shortcut Probe` 5-fold `sup=0,27 ± 0,135 <= 0,28`), preservando integralmente `dev_calibracao.jsonl` (`150` itens). Auditoria posterior confirmou 0 anacronismos COVID e 0 conflitos `notificação × residência` nesses 100 itens, mantendo-se a regeneração completa de `dev_cal_limiares.jsonl` sob o pipeline endurecido `v1.1.9` antes da calibração final de limiares ($\tau$).
- [x] **E2.1c — Hardening do Planejador e Realizador v7.1.7 (`afb6a5b`):** normalização canônica de decisões com/sem acento (`_canonizar_decisao`), garantia de adjacência e prioridade de pares mínimos no topo (`_ordem_emissao_pares_primeiro`), concorrência atômica com `flock` e `fsync`, chave composta de cache `(blueprint_id, model_id, prompt_hash)` e poda de órfãos.
- [x] **E2.1d — Hardening Pós-Piloto `v1.1.8`/`v1.1.9` (`01c6bf7` → `51041b9`):**
  - Snapshot IBGE oficial com carregamento preguiçoso PEP 562 (`catalogo_localidades_ibge.json`, `01c6bf7`), subgrupos em 4 camadas (`37c3471`) e vigência histórica COVID-19 (`inicio_vigencia` para `VACINA_COV`, `VG_OMS`, `TRAT_COV`, `DOSE_REF` + `inferir_inicio_periodo_texto`, `1b5d34e`/`0fd41be`);
  - Calendário CDC MMWR em `stdlib` (`tempo_canonico_v7.py`) com parser de SE (`entre X e Y`, crase `[aà]s?`), `trimestres?/semestres?` e isenção intra-oracional para menções ao manual 2024;
  - `spec_prompt_v4`, equilíbrio sintático `?` vs `.` (`d1de7f1`), blindagem de arestas reversas (`_sortear_reversa`, `_aplicar_ordem_discurso`, `_construir_reserva_par`), e `CONFIG_VALIDACAO_PILOTO` com 3 travas ativas (`checar_metarotulos_e_jargao`, `checar_fidelidade_agravo_nao_executar` com exceção catafórica reversa `a5a28df`, `checar_fidelidade_periodo` incluindo `MM/AAAA` com espaço `65ec155`);
  - Alinhamento da rubrica E0.2 em `filtro_qualidade_v7.py` às 12 métricas oficiais de `METRICAS_EXECUCAO` (incluindo `excesso de internações respiratórias`, `51041b9`), com `rejeitar_divergencia_arestas=True` e `propagar_pares_minimos=True`;
  - **Governança anti-remendo e anti-Goodhart:** exportação append-only de prompts por tentativa (`_t{k}.txt` + sidecar `.meta.json` com `prompt_sha256`, `prompt_hash`, `spec_hashes`), trilha imutável de auditoria por tentativa, isolamento estrito entre worker redator e juiz cego (`kill` antes de instanciar o juiz, zero vazamento de textos/blueprints no board), proibição de edição manual de `respostas_lote_*.json`, proibição de injetar diagnóstico de ID específico no retry (`t2`) e gate de 1ª passada (`>= 85%` CPU sob `CONFIG_VALIDACAO_PILOTO` e `>= 90%` Round-Trip cego).
- [x] **E2.2a — Varredura Universal `v6` (`9.517` componentes):** varredura OOF agrupada sem `__sem_hist__` + portão endurecido de ato de fala (`134/264` candidatos documentais locais, Peak RSS `1.670,8 MB`) e trava em `_decisao_efetiva_componente` contra sobrescrita de consenso cego.
- [ ] **E2.2b — Triagem cega do delta e materialização dos 4 estratos (`auditoria_migracao_v6.json`, `elegiveis_v6_para_v7.jsonl`, `conjunto_ambiguo_v6.jsonl`, `plano_testemunha_base.json`).**
- [ ] **E2.3 — Realização em lote dos Blueprints endurecidos (`dev_interno`, `dev_calibracao`, `holdout_externo`, déficit `treino`) + Tier 1 + Tier 2 Round-Trip.**
  - *Piloto 2-A Lote 0 (`dev_interno`, 20 itens):* `gemini-4-hydrogen-low` obteve `20/20 (100,0%)` no Gate CPU (`CONFIG_VALIDACAO_PILOTO`) em ~26 s, `razao_max_min_estilo=1,40` (`alerta_vies_sobrevivencia=False`), `10 ? / 10 .` e Round-Trip cego (`gemini-flash-worker-agy`) com `19/20 (95,0%)` em decisão, `18/20 (90,0%)` em DAG, `17/20 (85,0%)` conjunta e `14/20` estritos após propagação de pares mínimos (vs. `40,0%` CPU em `gemini-3.8-flash-low` e `90,0%` CPU pós-fix catafórico em `gemini-3.8-flash-medium`).
  - *Fechamento Onda 1 (`40/40`):* promover os 14 estritos do Lote 0 + regeneração limpa `t2` dos 6 restantes (`00026`, `00004`, `00014`, `00012`, `00090`, `00002`) já com a rubrica E0.2 alinhada (`51041b9`) + Lote 1 (`20` itens), exigindo `40/40` CPU, `40/40` Tier 1, `40/40` Round-Trip estrito, `Shortcut Probe` aprovado e revisão de amostra de 8–10 textos (incluindo `00007`, `00011` e os 6 regenerados de `t2`).
- [ ] **E2.4 — Validação com tokenizer NorBERTo sem truncamento, descontaminação final e congelamento dos manifestos + `reserva_confirmatoria` (`1.000` itens via custodiante isolado).**

#### Política de linhagem cross-family por partição

- **`treino` (`4.000`), `dev_interno` (`150`) e `dev_calibracao` (`150`):** gerados na família Gemini (gerador validado `gemini-4-hydrogen-low`, juiz cego de Round-Trip em sub-modelo distinto dentro da família — ex. `gemini-4-neon-low`, escalando para variante `medium` se houver ruído recorrente em DAG — e verificadores locais independentes `bekko`/`mMiniLM`/`mDeBERTa-v3-xnli`).
- **`holdout_externo` (`150`) e `reserva_confirmatoria` (`1.000`):** gerados por **família fundacional LLM externa disjunta da família de treino/dev**, operada sob os mesmos blueprints determinísticos, `spec_prompt_v4`, `CONFIG_VALIDACAO_PILOTO`, Tier 1 determinístico/local e Round-Trip cego cross-family, sem acoplar fornecedor ou plano comercial específico no plano. É proibido consultar textos de `holdout_externo` ou `reserva_confirmatoria` para ajustar prompts de `treino`/`dev`. Essa separação eleva a validade externa do protocolo além da limitação mono-família inicialmente declarada no ADR-007 §2.4 e mede a transferência real dos limiares calibrados em `dev_calibracao` entre famílias distintas.

| Papel | Tamanho congelado (E0.2) | Uso permitido |
|---|---:|---|
| treino | 4.000 representáveis (800 por decisão; 0 globais) | Gradientes |
| dev interno | 150 representáveis (30 por decisão; >=15 conv / >=15 div) | Seleção de época |
| dev calibração | 150 representáveis (30 por decisão; >=15 conv / >=15 div) | Limiares e política seletiva |
| holdout externo | 150 representáveis (30 por decisão; >=15 conv / >=15 div) | Verificação após congelamento, sem ajuste |
| reserva confirmatória | 1.000 representáveis (200 por decisão; >=100 conv / >=100 div) | Avaliação final por custodiante |

São alvos operacionais de desenho, não dimensionamento estatístico populacional.
Controles sintéticos negativos (`nao_respondível` / `fora_escopo`) são mantidos
ativos em vez de quarentenados, enquanto o estoque saneado do `v6/treino.jsonl` é
migrado como `v6_treino_migrado_k5` e revisado seletivamente (`v6_treino_revisado_k5`)
apenas nos candidatos documentais.
Se o holdout orientar qualquer mudança, declarar seu consumo e não reutilizá-lo
como teste intocado. Não mover seus casos para treino silenciosamente.

**Aceite:** `particoes_nlu_v7.py`, `cobertura_nlu_v7.py`, invariância
`trecho_saneado_v6`, manifestos e auditoria de segregação aprovados; todos os
novos exemplos e migrações rastreáveis; reserva com protocolo de custódia.
**Commit:** `data(nlu): freeze reviewed v7 training and development corpus`.
Textos da reserva não entram no pacote acessível ao processo de ajuste.

### E3 — Primeiro treino NorBERTo v7 e calibração

- [ ] Reusar encoder pré-treinado com revisão fixa e ajustar encoder/cabeças juntos.
  “Treinar do início” não significa pré-treinar o encoder do zero.
- [ ] Usar hiperparâmetros v6 como referência inicial, adaptando pesos K5 e
  registrando mudanças. Não assumir que a nova classe mantém calibração antiga.
- [ ] Preparar pacote offline, teste de uma atualização e retomada antes da GPU.
- [ ] Pré-registrar orçamento, limite de épocas/tempo e sementes.
  Referência: 42, 1337, 2026; somente runs concluídas contam como evidência.
- [ ] Selecionar época no dev interno; calibrar limiares/política só no dev próprio.
- [ ] Congelar modelo, tokenizer, configuração, código e política com hashes.
- [ ] Emitir relatório de falhas e métricas antes de qualquer alteração de arquitetura.

**Execução:** Python 3.12 no fluxo local; treino GPU em ambiente isolado apropriado
e registrado. Não substituir o lock CPU local por wheels CUDA. Não instalar
dependências ou consumir GPU sem o gate de dependências/orçamento aplicável.
A indisponibilidade de GPU deve ser informada, não disfarçada como treino concluído.

**Aceite:** run completo reproduzível, artefatos/telemetria e resultados reais.
Uma run abaixo das metas encerra a etapa como modelo reprovado, não como sucesso
de promoção. Pesos volumosos ficam em armazenamento de artefatos, com digest
versionado, não entram automaticamente no Git.
**Commit:** `experiment(nlu): record v7 baseline training and calibration`.

### E4 — Diagnóstico e ablações estruturais, sem novo runtime

- [ ] Comparar dependências com spans/decisões ouro e com entrada prevista:
  os primeiros são apenas diagnóstico, não números end-to-end.
- [ ] Separar omissões, arestas espúrias, inversões e referências mal resolvidas.
- [ ] Estratificar puros/mistos, 1–4 componentes, topologias, histórico e desafio
  estrutural versus linguístico.
- [ ] Comparar baseline K5 atual, decoder sem heurísticas específicas e decoder
  global sobre os mesmos escores; até quatro nós permitem enumerar 543 DAGs.
- [ ] Considerar presença e ausência de arestas na função objetivo; não favorecer
  grafos densos simplesmente somando probabilidades positivas.
- [ ] Verificar o impacto da redução transitiva sobre dependências ouro diretas.

**Somente se o diagnóstico justificar:** refinamento entre vetores de arestas ou
tarefa auxiliar; novo treino controlado no mesmo corpus/sementes/orçamento.
Outro experimento possível é detector leve de erros, treinado em previsões fora
da amostra de treino/dev, nunca nos 800 casos confirmatórios v6 nem na reserva v7.

Não implementar todos esses métodos em lote. Cada variante deve responder uma
hipótese e ter custo adicional medido. Não importar MST/árvore para DAG multipais,
proibir dependência entre classes, escolher operandos por proximidade, impor
ordem textual ou remover arestas para evitar HTTP duplicado.

**Aceite:** tabela comparável de variantes, falhas e custo; escolher no dev e
congelar antes do holdout/reserva. Melhoria não demonstrada não entra no runtime.
**Commit por ablação encerrada:** `experiment(nlu): evaluate <variant> on v7`.

#### E4.1 — Percurso de retomada após o `s42`

**Decisão de trabalho:** melhorar o NLU sem mudar o fluxo do produto. Preservar o
roteamento atual, o fallback por pergunta, a proposta e a confirmação humana
assinada antes da execução. Nenhum atendimento parcial, execução automática,
mudança de arquitetura ou alteração dos splits históricos nesta rodada.

**Ponto de partida.** Evidência local:
`~/opencode-auditoria-nlu/colab_v7_teste/resultados/`, checkpoint
`melhor_fp16.pt` (`sha256:6ae81d9b1a9f43edd8c1e4e6976aeb3aae9b7989d61591dee0a5eed6032c549c`),
`resumo_v7.json` e `diagnostico_{holdout_150_cross,reserva_970_cross}.json`.
A reserva Terra/Sol avaliada pelo modelo tem **970** itens, não os 1.000 da
variante posterior. Ela e o holdout Terra/Sol de 150 itens são painéis
diagnósticos já observados e não promovidos. A reserva histórica Gemini
`data/dataset_analitico/nlu_unificado/v7/reserva_confirmatoria.jsonl` permanece
intocada e fora desta etapa. Se os painéis orientarem o candidato, a
confirmação final exigirá um conjunto limpo e não observado.

| Métrica | Dev calibração (150) | Holdout (150) | Reserva diagnóstica (970) |
|---|---:|---:|---:|
| F1 canônico de trechos | 97,0% | 95,0% | 91,9% |
| F1 canônico de arestas | 91,0% | 77,0% | 76,2% |
| Cadeia exata | 86,7% | 37,3% | 36,5% |
| Cadeia operacional | 91,3% | 40,0% | 38,8% |
| Recall de `não respondível` por componente, incluindo omissões | 82/84 | 6/89 | 26/486 |
| Cobertura seletiva em `τ=0,75` | 125/150 | 54/150 | 328/970 |
| Erro indevido estrito entre aceitos em `τ=0,75` | 6/125 | 8/54 | 72/328 |

**Meta de qualidade, não promessa.** Buscar ≥90% de F1 canônico de trechos e
arestas, ≥90% de recall **em cada uma das cinco decisões** (publicar tanto o
componente-índice quanto todos os componentes), ≥90% de cadeia exata e
operacional por pedido e ≥90% de cobertura seletiva **no mesmo ponto em que o
erro indevido estrito entre aceitos seja ≤5%**. Preservar os denominadores:
abstenções e omissões não viram acerto, e publicar também precisão de cadeia
entre aceitos, risco operacional, suporte por classe/aridade e incerteza por
família. Latência, risco e Shortcut Probe mantêm seus tetos; não são métricas a
maximizar. Estes são alvos da iteração de melhoria, não uma nova regra de
promoção aplicada retroativamente. Os critérios vigentes estão na seção 5;
eventuais novos critérios devem ser congelados antes da avaliação final.

**O papel de `τ`.** O limiar seletivo é aplicado **depois** do decoder. `τ=0`
tira só a rejeição por confiança; não muda logits, arestas, o limiar de decisão
do decoder (`0,60` no `s42`), a rejeição por excesso de componentes nem a
abstenção do modelo. É um controle offline de cobertura, não uma correção de
acurácia. Com a contagem atual, mantendo o máximo de quatro componentes,
teríamos `141/150` (94,0%) e `874/970` (90,1%) **aceitos**, não corretos.
Há **32/150** e **313/970** pedidos com erro indevido estrito antes do filtro.
Mesmo se um seletor perfeito descartasse apenas erros, aceitar 90% deixaria
ao menos `17/135` (12,6%) e `216/873` (24,7%) de erros estritos,
respectivamente. É um limite aritmético sobre **estas previsões**, não uma
estimativa populacional: para atingir simultaneamente 90% e 5%, é preciso
melhorar o parser no domínio avaliado, não apenas trocar `τ`.

| Passo, em ordem | Trabalho e evidência para avançar | Regra de parada |
|---|---|---|
| **1. Fixar e reproduzir o baseline** | Selar código, checkpoint, tokenizer, config e entradas por SHA. Reexecutar o `s42` offline uma vez por split diagnóstico, sem chamadas a LLM. Salvar, por ID e em área privada, pareamento dos componentes, classe bruta e margem, classe após decoder, fallback, escore de cada cabeça e decisão seletiva. Reconciliar contagens com os relatórios e obter a curva risco × cobertura para `τ=0`, `0,75` e a grade vigente, sempre com o mesmo limite de aridade. | Se houver divergência não explicada, corrigir a reprodução antes de interpretar efeito. Nenhum `τ` é escolhido nos testes externos. |
| **2. Isolar as falhas antes de gerar dados** | A mesma inferência deve mostrar `argmax → decoder → política`, inclusive `não respondível → clarificar` por baixa margem versus erro bruto da cabeça. Rodar diagnóstico com spans ouro e, separadamente, spans e decisões ouro para estimar perda por segmentação e decisão antes da perda de DAG. Usar um único microlote novo de desenvolvimento, com até 120 textos no total, gabarito e critérios selados antes da inferência: pares válidos variando só ano com disponibilidade da fonte preservada, só redação mantendo o mesmo pedido, e contraste `usuário pode completar` × `fonte não pode responder`. Reportar transições e suportes, sem chamar isso de estimativa confirmatória. | Não repetir ensaios exploratórios se o controle estiver no teto ou o contraste não isolar o fator. Se o problema não aparecer, registrar resultado inconclusivo e não encomendar dados com base nele. |
| **3. Testar uma intervenção no dado** | Comparar o `s42` de referência e **uma** candidata com treino Gemini revisado, mesmo backbone, decoder, tamanho, semente e orçamento no primeiro contraste. Reutilizar o material íntegro; substituir apenas no pacote candidato uma fatia pré-fixada por casos representativos dos erros reproduzidos. Versionar a composição, manter os originais, rodar gates de conteúdo, disjunção, pares, acervo, revisão cega e Shortcut Probe sem ajuste por item. Escolher época no dev interno; comparar métricas brutas e de risco no mesmo dev para ambas as variantes. | Sem ganho na falha-alvo ou com regressão material nas demais classes/risco, não escalar. Critério proposto para congelar antes do ensaio: ganho de ≥10 pontos de recall em `não respondível` no dev de transferência, sem perda >2 pontos nas métricas globais de estrutura/cadeia ou >5 pontos de recall em outra classe. Mostrar contagens, suporte e intervalos; um microlote não basta para decidir. |
| **4. Calibrar, sem mudar a execução** | Com o checkpoint escolhido, calibrar `τ` só em dev dedicado, disjunto do treino e da seleção de época; incluir estilos/fontes de redação e subfamílias novas. Publicar ponto fixo `0,75`, controle `0` e ponto de maior cobertura sob risco estrito ≤5%, se existir. Só testar temperatura ou confiança por margem de DAG como ablação offline se a curva justificar; comparar no mesmo dev e medir mudanças nas decisões e na aceitação, não apenas nas margens. | Se nenhum ponto cumprir o teto de risco, retornar **sem política apta**. Se o teto for cumprido mas a cobertura ficar abaixo da meta, registrar a lacuna; não baixar critério, não mudar fallback e não usar o teste externo para selecionar `τ`. |
| **5. Confirmar ou encerrar sem promoção** | Congelar pacote, avaliação por família, critérios e tamanho conforme suporte e incerteza **antes** de custódia externa. Comparar baseline e candidata nas mesmas entradas cegas. Preservar, como avaliações distintas, transferência em distribuição representativa e estresse temporal/conceitual. Aplicar E5 uma vez ao pacote congelado e publicar resultado, inclusive se negativo. | Não gerar nova reserva em escala antes de passar pelos passos 1–4. Se a avaliação final falhar, não ajustar e rodar de novo sobre ela; comunicar a falha e manter o fluxo vigente. |

**O que mudar no corpus Gemini.** Sim, a hipótese prioritária é mudar **o desenho
dos dados**, não o fornecedor. No treino candidato, distribuir períodos
historicamente válidos e formatos entre classes sem usar ano fixo como
assinatura de rótulo; respeitar data de referência, cobertura da fonte e
disponibilidade real. Ampliar subfamílias de impossibilidade estrutural,
contrastar `clarificar` com `não respondível` e `fora_escopo`, e aumentar a
variação de redação sem mudar a semântica. Não copiar textos, famílias ou
casos específicos dos testes consumidos; disjunção por família e molde,
com faixas comparáveis de anos para a métrica principal, permite separar
validade temporal de transferência. Um bloco temporal futuro e subfamílias
realmente novas continuam úteis como estresse. Misturar geradores no treino
só se o contraste de redação justificar; diversificar a calibração desde o
desenho. Não tentar compensar um atalho ajustando pontuação ou conectivos
diretamente para obter a nota desejada no probe.

Na auditoria inicial do harness Gemini, ler apenas o `dados_v7/treino.jsonl`
efetivo do `s42` e `data/dataset_analitico/nlu_unificado/v7/cache_treino.jsonl`,
em modo somente leitura. Usar o primeiro como fonte das anotações e o segundo
apenas para anexar `cenario_canonico_id`, `template_id`, `estilo` e
`origem_dado` via `treino.id = cache.anotacao.id`. Antes de cruzar as métricas,
registrar os dois SHA-256 e exigir 4.000 IDs distintos em cada fonte, junção
1:1 e igualdade integral das anotações; qualquer divergência bloqueia a
auditoria. Sem leitura de outros splits, geração ou retreino nessa etapa.

**Governança de execução.** O orquestrador verifica os selos, reconcilia a
tabela e aplica as regras de parada; uma segunda revisão confere gabarito
dos contrastes sem acesso às previsões. O custodiante detém a prova externa.
Um relatório verificável por passo (comandos, `exit`, digests, contagens e
limitações); orçamento inicial: uma inferência do baseline por split, um
microlote diagnóstico e no máximo um treino candidato antes de revisar
ganho/custo. A próxima ação concreta é o **passo 1**, sem geração externa
nem mudança de configuração do produto.

##### Retomada: do baseline à revisão do microlote

O replay em CPU dos três painéis terminou com código `0`. Calibração e
holdout reproduziram as métricas canônicas, operacionais e seletivas
históricas. Na reserva de 970, a política em `τ=0,75` também coincidiu
(`328` aceitos, `72` indevidos estritos), mas a CPU contou um falso positivo
adicional de trecho e outro de aresta (`353/970` cadeias exatas contra
`354/970`). O avaliador histórico `eval_cross.py` não gravava previsões por
ID para esses painéis; a origem da diferença não foi demonstrada. Usar a
execução em CPU como baseline **local** para os novos contrastes. Não
combinar seus registros por ID com os números do Colab nem repetir a
reserva para tentar igualar o agregado. Evidências privadas:
`~/.local/state/epidemai/e41-s42.v3yQMWDc/`.

**Próxima entrega do Gemini:** matriz de desenho, ainda sem textos, com até
20 pares por bloco (120 textos no total caso materializados): mudança só de
ano em períodos igualmente válidos para a mesma fonte; mudança só de
redação com gabarito invariável; e mudança da condição de respondibilidade
(`clarificar` × `não respondível`) com os demais elementos fixos. Registrar
por par a família, o fator, as invariantes, o gabarito esperado, a condição
que invalidaria o contraste e qualquer evidência ainda pendente. Não
completar cotas com pares inválidos. Nenhum acesso do Gemini aos painéis
externos, nenhuma alteração do treino e nenhuma chamada para o juiz nesta
fatia.

**Gate do orquestrador, antes de redigir:** rejeitar pares em que o ano
também muda cobertura ou disponibilidade da fonte; em que a paráfrase muda
o pedido ou o DAG; ou em que os dois membros dependem apenas de o usuário
preencher um slot. Verificar disjunção de família/molde com o filtro
vigente. Após a redação, repetir disjunção literal e validar spans e
rótulos independentemente das previsões. Selar pares, gabarito e rubrica
antes da inferência; registrar pendências sem substituir casos após ver
escores.

**Leitura pré-fixada:** usar o par como unidade de contraste. Para ano
e redação, contar perdas e ganhos discordantes de acerto em cada direção;
para respondibilidade, contar quantos pares acertam **os dois membros** e
publicar a confusão dos dois rótulos. Em cada bloco, separar argmax, margem
entre as duas primeiras classes e decisão após o decoder; publicar
omissões/abstenções no denominador e a concordância por etapa entre membros.
Esses resultados orientam a escolha da fatia de treino; não demonstram
generalização nem autorizam mudança de `τ` ou do fluxo de execução.

##### E4.1 — Pré-registro da candidata Gemini C1

**Hipótese única:** ensinar a distinguir pedidos de dados que uma fonte
explicitamente delimitada não permite obter de perguntas de conceito que o
manual responde. Com trechos de referência, o `s42` chamou de `documental`
os três pedidos impossíveis do microlote inédito: duração exata em horas e
subtipo não atribuído no SIVEP-Gripe, e valor anterior ao descarte no Sinan
Online. São três observações diagnósticas, não uma estimativa de frequência.
Não testar simultaneamente ampliação temporal, novos redatores, temperatura,
decoder ou política seletiva.

**Orçamento fixo: 60 pares, 120 substituições (3% de 4.000).** Três mecanismos
novos sustentados por fontes autorizadas, **20 pares por mecanismo**, pelo
menos duas fontes independentes, no máximo 40 pares por fonte. Mecanismo
significa uma razão distinta de indisponibilidade, não outro agravo ou uma
paráfrase. Cada par tem dois pedidos independentes: mesmo componente
documental de fundo, mesmo perfil e ordem; no alvo, um membro pede dado
indisponível mesmo com recorte completo e o outro pede explicação que o guia
sustenta. Contrabalançar a posição do alvo (10 primeiro e 10 segundo por
mecanismo) e manter pontuação, canal e histórico estáveis dentro de cada par.
Não usar ano, sigla, formato ou verbo obrigatório como marca de classe.

**Antes de redigir:** o Gemini devolve somente a matriz fonte → limitação →
evidência → âncora positiva → par, com versão, página/campo e contraexemplo
quando a limitação for não identificabilidade. O orquestrador valida o recorte
e congela o mapa dos 120 itens substituídos. Escolher a remoção sem escores
do modelo, preservando famílias e pares originais inteiros, e exigir que os
4.000 itens finais preservem exatamente os totais por decisão de índice,
decisão de componente e aridade. Se não houver matriz ou substituição
factível, **bloquear C1 antes da redação**, sem preencher a cota com casos
fracos nem reduzir a cota após ver dados ou métricas. Categorias fora do
catálogo só podem entrar por contrato candidato versionado, restrito às
evidências aprovadas e sem alterar o catálogo de produção.

**Custódia e aceitação:** excluir os três pares diagnósticos e seus
mecanismos específicos (não apenas os seis textos), os controles já medidos
e os demais conjuntos de avaliação. Aplicar as oito chaves vigentes por
unidade e a checagem textual normalizada após redação. Exigir
120/120 aprovados em realização, Tier 1 e revisão cega de rótulo, spans e
DAG, com pares indivisíveis. Rodar uma vez os gates de Shortcut Probe
vigentes, com proveniência explícita e sem ajuste por resultado. Selar mapa
de substituições, pacote, insumos, exclusões e recibos antes do treino;
o corpus original permanece intocado.

**Avaliação pré-definida:** um treino candidato, mesma inicialização,
semente 42, orçamento, tokenizer, seleção de época no `dev_interno` e
configuração do `s42`. Usar o `s42` existente como controle no mesmo
ambiente de inferência. Antes de treinar, um custodiante sela um dev de
transferência de 150 pedidos (30 por decisão do primeiro componente), com
pelo menos 30 alvos `não respondível` em pelo menos três mecanismos que não
entrem no treino candidato, e pelo menos 30 alvos `documental`. Não usar o
dev para escolher época ou limiar; os painéis externos já observados não
substituem esse dev. Reportar suporte, transições pareadas e intervalos de
95% por bootstrap de família (10.000 réplicas, semente 42). Métrica
primária: recall canônico de `não respondível` após o decoder, contando
omissões como erro. Reportar também `não respondível → documental`,
argmax, margem e fallback em trechos de referência, sem trocar a métrica
primária pela condição com gabarito.

**Regra de avanço:** ganho de pelo menos 10 p.p. no recall primário e queda
na taxa `não respondível → documental`, sem perda acima de 2 p.p. em F1
canônico de trechos/arestas ou cadeia exata/operacional, nem acima de 5 p.p.
no recall de outra classe. Reportar cobertura e erro estrito em `τ=0` e
`0,75`; em `0,75`, não avançar se o erro estrito entre aceitos subir, se a
cobertura perder mais de 2 p.p. ou se não houver aceitos para comparar.
Esse é um gate de desenvolvimento, não certificação. A calibração separada
e a confirmação independente continuam nos passos 4 e 5. Sem ganho ou
com regressão, registrar C1 reprovada, sem escolher uma segunda variante
sobre esse mesmo dev.

**Selo prospectivo:** treino original
`493937a3b8387747aa4c39b905985545f41b1975fd97cbab92885cd665d726c0`;
configuração `1cb70f3c8ad2297a1332af7c1c270fb85de783f46ff5fdbe512ba78411a7f5d6`.
Entradas dos três pares excluídos, em ordem SIVEP-duração, SIVEP-subtipo e Sinan:
`12dc49772367b511367ad3d5b7789b18017864675290a56b693f9cac61890c41`,
`991323661a3f68ce44e12156770b5e19f0e274548052b3dd10fa75363dbac136`,
`deb9199263299b527f7eb18eed2302a0151d3eed5b6ae390f384d2d54a2643fb`.
Estado: **pré-registro, sem redação nem treino**. A próxima entrega do Gemini
é somente a matriz de viabilidade C1; a matriz anterior fica como histórico.

**Resultado do pré-voo das substituições: C1 bloqueada.** Os 60 pares
propostos inseririam 120 itens de aridade 2, com 60 componentes
`não respondível` e 180 `documental`. Para preservar as marginais, a remoção
precisaria ter a mesma composição. Logo, pelo menos 60 dos itens removidos
teriam de conter dois componentes `documental`: cada item de outro tipo
consumiria ao menos um dos 60 componentes `não respondível`. O treino
selado tem apenas **56** itens `documental + documental` de aridade 2.
Nas outras combinações elegíveis há 48 `não respondível + documental`,
55 `documental + não respondível` e 45 com os dois componentes
`não respondível`. O limite já falha antes de exigir famílias e pares
inteiros; a busca inteira sobre esses grupos também retornou inviável.
Assim, nem uma matriz de fontes completa liberaria a redação da C1.
Manter o pré-registro, sem reduzir a cota nem modificar as marginais nesta
versão. Qualquer revisão de desenho exige novo pré-registro prospectivo.

**Capacidade para um eventual redesenho, não uma nova cota.** A enumeração
exata dos totais alcançáveis, agrupando o treino por componentes conexos
de `familia_id` e `par_minimo_id`, encontrou 185 registros elegíveis,
dos quais 51 são `documental + documental`. Com o alvo igualmente
distribuído entre as duas posições, o máximo é **50 pares (100
substituições)**. Exigindo também três mecanismos com cotas iguais e
equilíbrio de posição em cada mecanismo, o máximo é **48 pares (96
substituições), 16 por mecanismo**. Uma testemunha para 48 remove 24
`não respondível + documental`, 24 na ordem inversa e 48
`documental + documental`, de 96 famílias unitárias, sem tocar os pares
originais. A testemunha cobre só a remoção, não a viabilidade de inserção.
Até aqui, **zero pares novos de treino** têm evidência de fonte e
disjunção aprovadas; os três pares diagnósticos permanecem excluídos.
Não fixar uma cota revisada até cruzar os dois lados.

##### E4.1 — Retomada orientada a ganho medido (plano ativo)

Esta seção substitui **a ordem de execução** das tentativas C1, do painel
de transferência de 150 pedidos e dos pilotos posteriores. Preserva seus
registros como histórico: C1 continua bloqueada e não houve candidata treinada,
novo painel selado ou promoção. Não exige terminar esse painel para fazer
um experimento diagnóstico com o treino existente. As metas de qualidade,
as regras de custódia e a separação da confirmação permanecem vigentes.

**Problema e correção de rumo.** O replay e as ablações já demonstraram
falhas da classificação, inclusive com trechos de referência. A busca por
novas fontes, âncoras livres e contrabalanço não produziu uma comparação entre
modelos. Trinta alvos não exigem trinta famílias; várias realizações de uma
família são permitidas, mas não contam como observações independentes.
Não reabrir a C1, procurar novos PDFs ou realizar a sondagem de três casos
como pré-requisito desta retomada.

**Evidência que amplia a prioridade.** Nos registros locais do oracle:

| Painel diagnóstico | Pedidos errados no baseline | Errados sem `não respondível` no gabarito | Teto de cadeia exata corrigindo apenas pedidos que contêm essa classe |
|---|---:|---:|---:|
| Holdout 150 | 94 | 29 | 121/150 = 80,7% |
| Reserva 970 | 617 | 224 | 746/970 = 76,9% |

O teto é contrafactual sobre essas previsões, não estimativa populacional.
Dos 224 erros da reserva sem essa classe no gabarito, 150 continuam errados
com trechos ouro e ficam corretos com trechos e decisões ouro. Nesse
subconjunto, a cabeça de decisão com trechos ouro também confunde 64
componentes `fora_escopo → documental` e 24 `executar → não respondível`.
Logo, corrigir só o recall de `não respondível` não basta; aumentar seu peso
indiscriminadamente pode piorar a falsa rejeição de pedidos executáveis.
Essas ablações localizam perdas, não demonstram causalidade de um gerador.

Evidência privada já calculada, com manifestos SHA-256:
`~/.local/state/epidemai/e41-oracle.43tj0Y26/holdout_150.3k1imrk7/` e
`reserva_970.j9azx6h5/`. Não repetir inferência para reproduzir agregados.

##### E4.1 — Reavaliação de direção (ponto de parada)

Após D2, três desenhos de contraste foram propostos e revisados de forma
independente: par SIM (`LINHAII` fora da projeção), projeção parcial de
`CAUSABAS` e mesmo predicado com projeções distintas. Os três foram recusados
pela mesma exigência contratual: a indisponibilidade é criada pela projeção
sintética, e a regra R12 pede evidência verificável de ausência na fonte
permitida. Trocar o mecanismo, juntar outro PDF ou realocar o confundidor não
remove essa exigência; não há catálogo operacional (`EPIDEMAI_CAPACIDADES`)
fixado que permita verificar disponibilidade alguma.

Isso aciona a regra de parada pré-registrada na etapa 4 acima: no máximo duas
candidatas por rodada, sem terceira variação sobre os mesmos painéis. D1 e D2
são as duas candidatas e nenhuma entregou o ganho-alvo. Seguir inventando
variações seria exatamente a terceira variação vetada pelo próprio plano.

O teto contrafactual com spans e decisões ouro é 121/150 = 80,7% no holdout e
746/970 = 76,9% na reserva ao corrigir somente pedidos com `não respondível`.
A meta de ≥90% de cadeia exata exige melhorar a cabeça de decisão em todas as
classes, inclusive `fora_escopo → documental` (64 componentes na reserva) e
`executar → não respondível` (24), não apenas o recall dessa classe. As
ablações localizam perdas, não demonstram causalidade de um gerador.

**Estado desta retomada:** nenhum par aprovado, nenhuma intervenção treinada,
nenhuma confirmação de ≥90%. Três pontos exigem decisão ou recurso externo:
(1) fixar/fornecer catálogo operacional para qualquer alegação de
disponibilidade; (2) decidir entre encerrar a rodada com diagnóstico, conforme
a regra pré-registrada, ou revisar escopo/meta; (3) GPU/Colab para qualquer
treino candidato, indisponível neste host.

**Decisão do usuário (2026-11-30):** encerrar a rodada com diagnóstico. Aplica-se
a regra da etapa 4: sem terceira variação sobre os mesmos painéis, sem
promoção e sem novos textos. O pedido de esclarecimento sobre "catálogo
operacional" fica respondido em separado; nenhum catálogo está configurado
(`EPIDEMAI_CAPACIDADES` ausente do ambiente e de `.env*`), logo a via de
disponibilidade verificável permanece fechada. Reabrir a rodada exige decisão
explícita nova, com fonte operacional e GPU/Colab definidos.

**Meta conjunta:** F1 canônico de trechos e arestas ≥90%; recall de cada
uma das cinco decisões ≥90%, no índice e em todos os componentes; cadeia
exata e operacional ≥90%; cobertura ≥90% no mesmo ponto em que o erro
indevido estrito entre aceitos seja ≤5%. Não excluir omissões ou abstenções
dos denominadores, nem usar apenas acurácia condicional com trechos ouro.
As metas não são promessa de atingir 90% em um treino ou em duas horas.

| Etapa | Trabalho delimitado | Entrega / decisão |
|---|---|---|
| 1 — Auditoria útil, orçamento-alvo 30 min | Ler somente os 4.000 itens efetivos do `s42` e o cache de treino, unindo por ID com paridade integral das anotações. Contar famílias, cenários, moldes e concentração por assunto nas fronteiras `não respondível × documental`, `fora_escopo × documental` e `executar × não respondível`. Assunto compartilhado não prova par mínimo. | Tabela verificável e decisão: há contraste suficiente para B1 ou falta um lado específico de uma fronteira? Não gerar texto nem repetir baseline. |
| 2 — Uma candidata B1 | Hipótese preferida, condicional à etapa 1: variar somente a composição dos lotes para aproximar assuntos comparáveis com decisões diferentes. Preservar os mesmos IDs e frequência por época, inicialização, semente, tokenizer, backbone, perda, decoder e número de atualizações. | Antes de gastar GPU, provar que a ordem chega ao otimizador, não é desfeita por shuffle e tem efeito plausível com o microbatch/acumulação reais. Se for um no-op ou não houver contraste, não treinar B1; registrar a lacuna concreta, sem substituir por outra mudança silenciosamente. |
| 3 — Comparativo, orçamento-alvo 20 min após inferência | Escolher época só no `dev_interno`. Comparar baseline e candidata nas mesmas entradas e no mesmo ambiente. Publicar erro→acerto, acerto→erro, recalls, cadeia, F1 e curva risco×cobertura. | Painéis externos já observados são diagnóstico de engenharia; não promovem nem certificam transferência. Gate de exploração: ganho-alvo de ≥10 p.p. de recall na fronteira declarada e melhora de cadeia; perdas máximas de 2 p.p. nas métricas estruturais/de cadeia e 5 p.p. nos demais recalls. |
| 4 — Uma adaptação condicionada | Se faltar contraste no dado, uma revisão dirigida dessa lacuna, dos dois lados e com revisão cega, sem copiar casos dos painéis. Se argmax melhora mas decoder apaga ganho, ablação offline de calibração em dev separado, não novos textos. Se classificação melhora sem cadeia, medir arestas antes de mudar DAG. | No máximo duas candidatas nesta rodada; uma hipótese e uma mudança por comparação. Se a segunda não produzir ganho material, encerrar a rodada com diagnóstico e limitação, sem terceira variação sobre os mesmos painéis. |
| 5 — Calibrar e confirmar | Só após ganho real, congelar checkpoint e calibrar em dev dedicado. Dimensionar e selar avaliação limpa antes de medir. Preservar a reserva histórica Gemini e não reutilizar famílias diagnósticas como confirmação inédita. | Escolher maior cobertura sob erro estrito ≤5%; confirmar uma vez. Sem cumprimento das metas, publicar distância e não promover. Não baixar `τ` para mascarar erros. |

No gate da etapa 3, em `τ=0,75`, não avançar com erro estrito maior,
cobertura mais de 2 p.p. menor ou sem aceitos comparáveis. Registrar contagens,
suporte e incerteza por família. O ganho de 10 p.p. nos painéis observados
autoriza apenas investigação; não substitui o gate independente da antiga C1
nem equivale a confirmação. Congelar fronteira primária antes do treino,
sem escolher a classe que melhorou depois de ver os resultados.

**Prazo e recurso.** O `status.json` histórico registra `tempo_s=3111.95`
(cerca de 52 min), não uma previsão garantida do próximo treino. Orçamento-alvo
do primeiro comparativo: aproximadamente duas horas, condicionado a GPU,
paridade do ambiente e prontidão dos dados. Verificar hardware no início.
Não instalar CUDA, trocar dependências CPU do projeto ou iniciar treino
prolongado em CPU como substituto silencioso. Se precisar de execução manual
no Colab, entregar artefatos e comandos verificados, indicar o bloqueio e
pedir essa ação concreta. O tempo aguardando GPU deve ser separado do tempo
de trabalho; não preenchê-lo com novos pilotos.

**Autoaperfeiçoamento limitado.** Cada treino registra hipótese, variável
alterada, resultado esperado, insumos, orçamento, resultado e decisão de
seguir/parar. A adaptação só escolhe entre os ramos da etapa 4 com base em
erros medidos; não muda meta, gate, conjunto confirmatório ou orçamento após
ver a nota. Progresso significa pedidos corrigidos, regressões e risco,
não quantidade de matrizes ou documentos.

**Resultado da etapa 1: B1 não selecionada para o primeiro treino.**
Auditoria e conferência independente, com Python 3.12, confirmaram:

- 4.000 IDs únicos, paridade integral das anotações treino/cache e hashes
  `493937a3…` / `317027c9…`, respectivamente.
- 402 pares mínimos registrados: 134 `documental × executar`, 134
  `fora_escopo × não respondível`, 134 `clarificar × executar`. Nenhum
  registrado nas três fronteiras prioritárias. Isso não prova ausência de
  todo contraste semântico entre os exemplos nem explica sozinho o erro.
- Há 2.912 exemplos com mais de uma decisão; coocorrência no mesmo pedido:
  591 `não respondível/documental`, 551 `fora_escopo/documental`, 614
  `executar/não respondível`. Coocorrência não equivale a um contraste
  controlado no componente-alvo.
- Lote 16, acumulação 1: 250 atualizações por época. B1 não seria um no-op:
  a ordem mudaria os gradientes médios e a trajetória do otimizador.
  Porém, a perda supervisiona exemplos independentemente; aproximá-los no
  lote não adiciona uma função de perda contrastiva. Não houve treino para
  medir sua eficácia. A decisão de não priorizar B1 é de orçamento e
  adequação da hipótese, não um resultado negativo de desempenho.
- Na entrada integral normalizada, incluindo histórico: 3.999 entradas
  distintas, um grupo repetido e nenhum grupo com sequência de decisões
  divergente. Essa checagem não valida todos os gabaritos.

**Próxima intervenção:** revisão dirigida do dado, condicionada a exemplos
dos dois lados das fronteiras acima, não simplesmente aumentar o peso de
`não respondível`. Antes de gerar em escala, exigir uma primeira amostra
curta com gabarito verificável e mudança semântica explícita; manter assuntos
comparáveis e rejeitar controles que apenas troquem de tema. Não exigir
uma família nova por realização ou reutilizar a restrição inviável de
substituições da C1. Qualquer tamanho/composição de candidata deve ser
pré-registrado antes de gerar o restante e de treinar, com os originais
preservados e uma única alteração experimental declarada. Essa revisão
continua sendo candidata a testar, não correção comprovada.

**Ambiente:** nenhum dispositivo/driver NVIDIA disponível localmente;
`.venv/bin/python` aponta para Python 3.14, não para o Python 3.12 exigido.
A auditoria stdlib foi executada com o Python 3.12 gerenciado, sem alterar
o ambiente. O bundle antigo `colab-k5-s42` não é configuração de controle:
troca o peso de `documental` de 1,15 para 1,0 e omite
`decodificacao_global_dag` e o campo explícito `acao_fallback` da calibração.
Preparar a futura comparação a partir de `config_v7_s42.json` /
`pacote_v7_s42/config_treino.json`, cuja igualdade byte a byte foi conferida.
Não iniciar GPU nem reutilizar o bundle divergente sem verificar a paridade.

**Revisão das primeiras fichas: nenhuma aprovada para autoria.** As três
fichas propostas apenas combinavam intenções já presentes no mesmo exemplo
de treino: futuro determinístico, prova causal e controles documentais de
outro pedido. Não demonstraram um novo contraste nem trouxeram conferência
direta da fonte documental. Permanecem referência, sem corpus, inferência
ou treino; não as contar como cumprimento da amostra curta. Artefatos
privados persistidos em `~/.local/state/epidemai/e41-b1-editcards.Wq7s4m2p/`.

A revisão do código confirmou igualdade byte a byte entre os arquivos
atuais de modelo, inferência e perda e os correspondentes congelados no
pacote `s42`. Não apareceu nesses caminhos uma mudança de código que
explique a perda de transferência. Isso não é prova de ausência de bug.
No relatório histórico pós-calibração, o `dev_interno` tem 140/150 cadeias
exatas e recall por classe de 92,2% a 97,6%; assim, simplesmente elevar
a perda de decisão não tem eficácia demonstrada para a transferência.

Os registros já calculados também contradizem a explicação de que a
presença de um trecho documental vizinho seja necessária para a confusão.
Com spans de referência e argmax, na reserva diagnóstica:

- 17/40 componentes `não respondível` em pedidos de um único componente
  foram previstos como `documental`;
- 177/343 componentes dessa classe em pedidos sem qualquer componente
  `documental` no gabarito foram previstos como `documental`.

São diagnósticos condicionados a trechos ouro, não métricas de produção
nem estimativas confirmatórias. A contagem foi reproduzida sem nova
inferência e selada em
`~/.local/state/epidemai/e41-revisao-decisao.Ry3xYydI/agregado.json`.
Não iniciar uma ablação de pooling ou aumentar pesos de classe apenas
com base na hipótese de contaminação por vizinho.

##### E4.1 — Pré-registro D1: interpretação versus reconstrução (candidata)

**Estado:** preparação autorizada; quatro pares-piloto redigidos, revisão
cega reconciliada e Tier 1 da candidata aprovado. Usuário autorizou a fonte
suplementar Sinan exclusivamente para D1; os 44 pares restantes estão em
preparação, com todos os demais gates preservados. Treino ainda não
liberado. D1 não reabre C1 e não usa as fichas rejeitadas.

**Hipótese única.** Uma revisão dirigida de 2,4% do treino pode melhorar a
distinção entre interpretar normativamente um campo e reconstruir uma
quantidade que sua projeção não conserva. Usar exclusivamente os mecanismos
de `NDUPLIC_N` (sinalização sem vínculo entre registros) e SIVEP
`VACINA`/`DT_UT_DOSE` em adultos (última dose sem histórico completo).
Mesmo dicionário, campos disponíveis, recorte e contexto em ambos os
membros; o pedido-alvo muda entre significado documentado e quantidade
exata não identificável. Não substituir o positivo por outro assunto do
mesmo agravo nem inferir que esses campos faltam do sistema inteiro.

**Orçamento prospectivo:** 48 pares, 24 por mecanismo, total 96 pedidos
novos com dois componentes independentes. Cada par preserva um componente
documental de fundo idêntico. O alvo é `não respondível` num membro e
`documental` no outro. Por mecanismo: oito pares por estilo
(`formal_institucional`, `coloquial_tecnico`, `telegrafico_chat`), quatro
com alvo primeiro e quatro segundo em cada estilo. São dois mecanismos,
não 48 famílias independentes. A revisão deve impedir palavras-senha,
redundância entre fundo e alvo e contrastes sustentados apenas pelo ano.

**Primeiro gate: quatro pares-piloto, dois por mecanismo**, cobrindo as
duas posições antes de gerar os demais. Congelar fontes, páginas,
projeções e testemunhas de não identificabilidade; conferir visualmente
tabelas quando necessário. Revisão cega sem previsões do modelo verifica
as duas decisões, spans exatos, DAG sem dependências, respondibilidade do
positivo e impossibilidade do negativo no recorte explícito. Se algum par
falhar, não completar a escala; registrar a causa e não buscar outra fonte
ou trocar mecanismo para preencher a cota. Preparação não é aprovação.

**Fontes e exclusões.** SIVEP deve coincidir com `fontes.json`; Sinan Net
usa o PDF já auditado, SHA-256
`1375f92390050942eac85652f5bb39a8eee449ce67f564743f3a281ca3c546ca`,
com recibo de procedência oficial e autorização suplementar explícita
antes de admissão ao pacote candidato. Não alterar ou reparticionar o
manifesto canônico para contornar uma colisão. Preservar fora do treino os
diagnósticos de hora de UTI, subtipo não atribuído e local apagado após
descarte, além de `SURTO_SG`, SCZ `Inconclusivo` e motivo de descarte GAL.

**Custódia conferida para preparação do piloto.** Os hashes dos dois PDFs
coincidem com as evidências prévias; o SIVEP coincide com `fontes.json`.
O recibo Sinan registra 23 páginas de texto normalizado iguais à cópia do
portal oficial, mas bytes distintos: não afirmar identidade binária entre
os PDFs. Páginas físicas 9 (Sinan) e 13–14 (SIVEP) foram renderizadas;
as tabelas confirmam categorias de duplicidade, última dose e restrição
dos campos pediátricos. Manifesto e imagens persistidos em
`~/.local/state/epidemai/e41-d1-prereg.pNurLYuy/fontes_candidata.json`
e `SHA256SUMS-fontes`. O manifesto canônico não foi alterado.
Estado: preparação/revisão do piloto autorizadas; admissão futura da
fonte Sinan no treino candidato inicialmente pendente. Posteriormente,
o usuário respondeu **“Autorizar na D1 (Recommended)”** à pergunta de
admissão exclusiva no pacote candidato isolado, sem alterar manifesto
canônico ou treino original e mantendo os demais gates. Recibo anexado,
sem reescrever o estado inicial, em
`~/.local/state/epidemai/e41-d1-prereg.pNurLYuy/autorizacao_fonte_suplementar.json`.
Essa autorização de fonte não é aprovação do corpus ou do modelo.

O background pode perguntar o significado de `DT_NOTIFIC` no dicionário
sem fornecer valor individual ao alvo. A projeção observada do alvo
permanece limitada aos campos declarados acima. Essa separação não
autoriza acrescentar vínculos, identificadores ou histórico vacinal.
A revisão cega é dos itens novos; não requer acesso a gold/holdout
históricos nem descongelamento da C1.

**Piloto materializado e checado estruturalmente.**
`~/.local/state/epidemai/e41-d1-piloto.Q2OLyw9T/` contém quatro pares,
oito perguntas e 16 spans; replay idêntico e quatro mutações inválidas
rejeitadas. `perguntas.jsonl` e `fontes_juiz.json` formam o pacote cego;
`ouro.jsonl`, pares e testemunhas não são entregues ao juiz.
Nenhum placeholder XML de PII consta das perguntas no disco.

O ambiente Python 3.12 já existente em
`~/.local/state/epidemai/reserva-reparo/runtime-py312.VcaIUm/venv/bin/python`
permitiu checar, sem instalação, o contrato `AnotacaoNLU` em 8/8 itens e
a função original `trecho_saneado_v6` em 16/16 spans. Resultado selado em
`~/.local/state/epidemai/e41-d1-canon.Rm3sWVRV/resultado.json`.
Isso valida estrutura e canonização, não equivale ao Tier 1 integral,
ao julgamento cego ou à aprovação para treino. Não houve inferência.

**Julgamento cego reconciliado:** quatro pares completos, oito pedidos,
16/16 spans e 16/16 dependências concordantes, sem ambiguidades.
O arquivo bruto usou `nao_respondivel` em quatro componentes, em vez do
token contratual `nao_respondível`: 12/16 rótulos eram literalmente iguais.
O mesmo revisor produziu um arquivo derivado por essa substituição
determinística, sem reler gabarito nem rejulgar; o bruto foi preservado.
Após a correção formal, 16/16 decisões concordam. Não apresentar a
normalização como melhora de julgamento nem como resultado do `s42`.
Revisor em sessão separada, sem acesso ao ouro; independência entre
provedores não demonstrada. Recibo e hashes em
`~/.local/state/epidemai/e41-d1-juizo.r77aa52fb/`; reconciliação em
`~/.local/state/epidemai/e41-d1-reconciliacao.iMoAUCcT/resultado.json`.
**Tier 1 executado sobre as evidências da candidata:** 8/8 aprovados,
zero quarentena, quatro pares íntegros. Filtro e modelos locais originais,
`limiar_b=0,50`, `limiar_nli=0,0` (sem NLI, como no perfil do runner),
41 pares consulta/evidência pontuados; os 12 componentes documentais
obtiveram ≥0,50 em ao menos uma evidência própria citada.
O acervo isolado contém cinco excertos dos campos dos dicionários;
não é o índice canônico dos quatro guias, nem aprovação do corpus inteiro.
Um erro inicial do adaptador foi detectado antes de carregar modelos:
referências do componente negativo não deviam ser tratadas como citações
documentais. A correção preservou os metadados e foi revalidada; falha e
execução final estão registradas. Perguntas, ouro e recibos cegos intactos.
Artefatos em `~/.local/state/epidemai/e41-d1-tier1.ZruQBFrj/`.

Com piloto e autorização de fonte reconciliados, completar os 44 pares
restantes, preservando os oito pedidos originais. Antes do treino:
validar e revisar os 96 pedidos, conferir disjunção externa e todos os
gates do pacote candidato. Não confundir conclusão do piloto com ganho
de acurácia do modelo; nenhuma inferência do `s42` foi feita nestes itens.

**Resultado da primeira escala, antes de qualquer treino.** A versão
`e41-d1-completo-rev1.YzD9kfy2` tem 48 pares/96 pedidos; os oito pedidos
do piloto foram preservados. Sete testes estruturais passaram, incluindo
spans, projeção, fundo idêntico, pares inteiros e ausência de nomes de
classe nas perguntas. Um único adjetivo `documental` foi retirado antes
de revisão, com nova versão e sem modificar o piloto.

O Tier 1 dessa versão aprovou 31 pares (62 pedidos) e quarentenou
17 pares (34 pedidos): 16 rejeições documentais do CE, um veto de ato de
fala e 17 parceiros propagados atomicamente. Os excertos próprios estavam
nos três resultados recuperados em todos os 16 casos e foram pontuados;
não foi falta de recuperação ou citação. O veto determinístico casou a
expressão `registros do Sinan` num pedido de significado de código.
Nenhum limiar foi alterado. Evidência:
`~/.local/state/epidemai/e41-d1-tier1-completo.HGoGwkkM/`,
incluindo `diagnostico_causas.json`.

A revisão cega independente dos 88 pedidos novos concordou com todos os
rótulos e DAGs e com os 88 spans de fundo, mas **nenhum dos 88 spans-alvo
foi idêntico**: o revisor deixou fora o contexto declarativo destacado
antes de `;` ou `:`, enquanto o autor o incluiu. Essa divergência não pode
ser convertida em aprovação só pela canonização mecânica nem resolvida
copiando os spans do juiz para o ouro. Julgamento preservado em
`~/.local/state/epidemai/e41-d1-juizo-completo.K9wR4tZ1/`.

**Emenda prospectiva D1-A1: uma rodada de correção de autoria.**
Antes de qualquer exposição ao `s42`, integrar os mesmos campos/valores
observados numa oração restritiva da pergunta-alvo, iniciada pelo pedido,
sem contexto declarativo solto separado por `;` ou `:`. Preservar o
contexto observável equivalente e literal dentro de cada par, posição,
estilo, fonte, gabarito semântico e fundo; oito pedidos do piloto continuam
byte a byte intactos. Não acrescentar uma palavra-senha de classe.
A correção não afirma que o CE deva aprovar uma pergunta só porque o
revisor a aceitou; seu efeito será medido sem mudar limiares/excertos.

Após selar a revisão: repetir estrutura/canonização, revisão cega em
sessão nova apenas para textos alterados, Tier 1 da revisão completa e
disjunção externa no mesmo escopo declarado. Não aproveitar 31 pares
para reduzir a cota, descartar 17 nem gerar outros mecanismos. Se D1-A1
não satisfizer os gates, não iniciar treino nem abrir nova rodada de
paráfrases para perseguir a nota. Não houve treino candidato.

**Contrato do adaptador de custódia, antes de exposição ao modelo.**
As anotações D1 não são blueprints legados. O adaptador limitado
`~/.local/state/epidemai/e41-d1-custodia-adaptador.H3kL9p/v2_adaptador_reparo.py`
(SHA-256 `d66cbb75deacef9651c32f79c2131f4d7ac245e6b7b329deb28a319516a017db`,
planejador `v7.1.7`) emite os metadados para o algoritmo original de
oito chaves, sem alegar registro canônico dos dicionários:

- cenário NR, família e raiz mantêm a linhagem dos contratos de viabilidade;
  novo `par_minimo_id` representa cada par D1 real com dois membros,
  enquanto `par_ancestral` fica separado como proveniência;
- família documental candidata é `<fonte_id>|<campo>`, cenário é
  `doc|<família>`, âncora declara SHA da fonte e campo e não é
  equivalente presumido a parágrafo do acervo canônico;
- template deriva da aridade, estilo, fonte, campo e posição do alvo,
  compartilhado pelos dois membros; canal deriva do perfil oficial,
  com semente no ID real do par; `spec_hash` usa o dataclass original.

Na revisão anterior à D1-A1, 96/96 itens tinham as oito categorias de chave
e zero colisões nos inventários externos opacos declarados. Colisões com
família/raiz da própria linhagem de treino são intencionais, não evasão.
Isso não prova novidade semântica entre fontes distintas. A adaptação não
afirma aprovação pelo auditor legado que só admite alvo na primeira posição.

O exportador literal somente-máquina, com allowlist e SHA antes da leitura,
calculou 1.646 hashes opacos de 1.781 registros em 44 fontes pinadas e
não encontrou duplicatas de entrada para os 96 itens daquela revisão.
O modelo/revisor não recebeu textos externos. Cobertura e exclusões
constam de `v2_literal_export.json`: reserva histórica Gemini fora da
allowlist permaneceu fechada; os mecanismos reservados SURTO/SCZ/GAL
continuam excluídos semanticamente e não ganharam inventário literal
por esta checagem. Não declarar cobertura universal de conjuntos fechados.
A revisão D1-A1 precisa passar novamente no mesmo contrato e nos hashes
opacos já exportados, sem ampliar esse escopo ou renomear linhagens.

**Primeira execução da emenda D1-A1 (concluída, gates pendentes).**
Gerador determinístico isolado em
`~/.local/state/epidemai/e41-d1-a1.D7xeJA76/`: 88 pedidos novos reescritos
com o contexto observável integrado ao próprio pedido, após vírgula; os
oito pedidos do piloto permanecem byte a byte idênticos. Fundo, projeções
estruturadas, testemunhas, decisões, famílias, posições, estilos e pares
foram preservados. Nenhum nome de classe foi acrescentado. Um sufixo
neutro declarado (`no extrato`/`na ficha`) aparece apenas quando a borda
do span terminaria em pontuação; a frase vetada `registros do Sinan` não
aparece em componente documental.

Verificações locais: 96 pedidos, 88 novos, 48 pares, 192 spans canônicos e
saneados, cobertura 4+4 por sistema/estilo/posição, 144 componentes
`documental` e 48 `nao_respondível`, 96 entradas únicas, zero colisões
literais com os 4.000 registros de treino. O replay refez os bytes exatos;
oito testes (sete mutações: contexto solto, decisão, projeção, fundo,
duplicata, par incompleto e validade) passaram. Isso não reavalia a
licença da fonte nem os gates. Registros, hashes e comandos em
`gerar.log`, `replay.log`, `testes.log` e `SHA256SUMS`.

Reexecução da custódia no mesmo contrato pinado: adaptador v2 reparado para
a A1 deu 96/96 itens com oito tipos de chave, pares de dois membros e zero
colisões nos inventários externos opacos; linhagem própria continua
intencional. O exportador literal somente-máquina reaplicado aos mesmos
44 arquivos pinados (1.781 registros, 1.646 hashes opacos) encontrou zero
colisões para os 96 itens da A1. Artefatos `a1_*` e `SHA256SUMS-a1` no
diretório do adaptador. Isso não é inferência nem aprovação para treino; a
cota de 96 é fixa.

**Gates posteriores da A1.** O Tier 1 da candidata rodou uma vez com filtro e
modelos originais, limiares inalterados: 66 aprovados, 30 em quarentena,
33 pares íntegros e 15 quarentenados (15 `doc_sem_sustentacao_manual` e 15
`par_minimo_incompleto`). Os oito itens do piloto continuam aprovados e
byte-exatos; o veto determinístico da revisão anterior não apareceu.
A revisão cega em sessão separada concordou em **88/88 rótulos, 88/88 spans e
88/88 dependências**, eliminando a divergência de spans da revisão rev1;
recibo congelado em `~/.local/state/epidemai/e41-d1-a1-juizo.blind/`.
Ainda assim, 15 pares não têm sustentação documental no cruzador local.
O pré-registro proíbe descarte, redução da cota e nova rodada de paráfrases;
a candidata não foi promovida e nenhum treino foi feito. Relatório de
fechamento: `docs/superpowers/reports/nlu-v7-d1-a1-fechamento.md`.

**E4.1 — Pré-registro D2 (candidata de treino, uma variável).**
A candidata de dado D1/A1 não passou no gate do Tier 1 (33/48 pares) e
não foi promovida. Como há CLI Colab com GPU disponível, a segunda e última
candidata desta rodada é uma mudança **somente de configuração**:
`label_smoothing_decisao` de `0,05` para `0,00`. **Emenda explícita do
usuário durante a execução:** `paciencia_epocas` de `5` para `2`, para
encurtar o treino. Isso introduce uma segunda variável e enfraquece a
comparação direta com o baseline `s42`; fica registrado como desvio
autorizado, não como mudança silenciosa. Nenhum outro campo muda:
mesmo `config_v7_s42.json` byte a byte fora dessa chave, mesmos 4.000
registros, manifestos, tokenizer, backbone, seed 42, 15 épocas, lote 16,
acumulação 1, taxa, pesos de perda/classe, decoder e política seletiva.
Não há nova fonte, novo texto, novo limiar nem mudança no fluxo da aplicação.

**Hipótese única.** O alisamento de rótulo na cabeça de decisão penaliza
previsões confiantes mesmo quando corretas; em classes raras e difíceis
(`nao_respondível`, `fora_escopo`) isso pode contribuir para a confusão com
`documental` medida com spans ouro. Retirar o alisamento deve aumentar o
recall dessas classes sem alterar a segmentação. Não é promessa de 90%.

**Gate pré-definido.** Escolher época apenas em `dev_interno`. Comparar a
candidata com o baseline `s42` nas mesmas entradas e ambiente. Avanço
somente se houver ganho de ≥10 p.p. de recall na fronteira
`não respondível × documental` **e** melhora de cadeia exata, com perdas
≤2 p.p. nas métricas estruturais/de cadeia e ≤5 p.p. nos demais recalls.
Painéis já observados são diagnóstico de engenharia, não confirmação.
Se o gate falhar, encerrar a rodada sem terceira variação e sem promoção.

**Uma mudança no pacote, não nos originais.** Substituir 96 registros,
mantendo 4.000 e 250 atualizações por época. A contagem independente
confirmou 393 doadores: dois componentes independentes, sem histórico,
sem par registrado e família unitária (135 formais, 139 coloquiais,
119 chat). Antes de gerar em escala, selar 32 doadores por estilo por
ordem SHA-256 de `D1|42|id`, sem escores do modelo. Publicar IDs e deltas
de classes; não exigir marginais de decisão exatamente iguais às antigas.
Os 96 itens novos têm 48 componentes `não respondível` e 144 `documental`.
Essa mudança de composição faz parte da intervenção declarada e limita
atribuições causais a "pares" isoladamente.

**Mapa de doadores selado antes do piloto:**
`~/.local/state/epidemai/e41-d1-prereg.pNurLYuy/preregistro.json`,
com sidecar SHA-256. Selecionados 96 IDs, 32 por estilo. A remoção prevista
tem 30 componentes `executar`, 41 `clarificar`, 40 `fora_escopo`,
40 `não respondível` e 41 `documental`. Assim, os deltas previstos são,
respectivamente, −30, −41, −40, +8 e +103. Não é aumento genérico do peso
de `não respondível`; é mudança da composição semântica. Nenhum registro
foi removido e nenhum texto novo foi gerado ao selar esse mapa.

As oito chaves continuam agrupando linhagens dentro do treino. Uma
derivação de treino pode compartilhar âncora/família com o próprio treino;
isso não libera duplicação literal, renomeação para esconder origem ou
cruzamento com qualquer papel de avaliação. Selar mapa de substituições,
grupos atômicos, checagem textual, Tier 1 e recibos cegos. Pares históricos
permanecem inteiros, e os dados originais não são sobrescritos.

**Treino e decisão.** Manter código/configuração efetivos do `s42`,
inicialização, semente 42, backbone, loss, decoder e orçamento. Selecionar
época só no `dev_interno`; comparar com baseline no mesmo ambiente,
decoder e limiares fixos. Primária diagnóstica: recall ponta a ponta de
`não respondível`; exigir ganho ≥10 p.p., melhora de cadeia e redução
`não respondível → documental` com spans ouro como diagnóstico auxiliar,
sem substituir a primária. Aplicar limites de regressão, cobertura e risco
da etapa 3. Reprovação encerra esta hipótese, sem retunar nos painéis
consumidos. Aprovação é ganho diagnóstico, não promoção nem evidência de
≥90% em todas as decisões. O gargalo das outras classes continua explícito.

### E5 — Avaliação final e decisão de promoção

- [ ] Custodiante verifica manifesto/protocolo e executa o checkpoint congelado.
- [ ] Modelo vê o texto reservado apenas na inferência final; ajuste não recebe
  perguntas/rótulos. O custodiante pode auditar a referência antes de selar.
- [ ] A reserva tem 200 casos por decisão do componente-índice, inicialmente o
  primeiro na ordem textual, sem classe global artificial para pedidos mistos.
- [ ] Avaliar também todos os componentes e pedidos completos; omissão e abstenção
  não somem dos denominadores nem viram acerto automático de `clarificar`.
- [ ] Registrar falhas técnicas sem reposição invisível; não ajustar após resultados.
- [ ] Emitir veredito aprovado/reprovado para integração limitada, com limitações.

Se houver avaliação completa dos 1.000 casos, chamá-la de censo desse catálogo.
Isso não certifica perguntas futuras. Intervalos populacionais só serão usados
com pressupostos e unidades justificáveis; paráfrases correlacionadas não são
amostras independentes. Uma nova tentativa exige novo protocolo/reserva não
consumida; não reutilizar a mesma prova para otimizar repetidamente.

**Commit:** `report(nlu): publish frozen v7 evaluation and promotion decision`.

### E6 — Integração posterior, condicionada à evidência

Primeiro corte: roteamento documental/dados sem planejamento generativo
obrigatório, preservando protocolo de consultas externas e erros.
Integrar somente o subconjunto validado e cobrir REST/SSE com paridade.
A retirada do fast path deverá ser parte dessa substituição testada, não feita
antes de existir um caminho validado.

Pedidos mistos independentes, resposta parcial por componente, dependências com
bindings tipados e revisão da confirmação são entregas posteriores distintas.
Manter números do provedor e citações documentais identificáveis; não prometer
retrocompatibilidade ou síntese fiel sem testes de consumidores.

**Aceite:** regressão/contratos, isolamento de imports, testes de não execução,
prova HTTP e, se tocar interface, smoke de navegador. Cada fatia tem seu commit.
Não inserir “SQL assinado”: o mecanismo atual assina planos de operações HTTP.

## 5. Métricas e critérios de aceite

Propostas iniciais a pré-registrar em E0; não são garantias nem substituem análise
dos suportes/erros críticos:

| Dimensão | Meta inicial |
|---|---|
| Recall do componente-índice por decisão | ≥80% nas cinco classes |
| Spans canônicos F1 | ≥0,85 |
| Arestas canônicas F1 | ≥0,75 |
| Cadeia exata de quatro componentes | Comparação pareada em subconjunto analítico compatível; publicar documental/misto separadamente |
| Cobertura seletiva | Alvo ≥75% de interpretações aceitas, não execuções; sob risco registrado |
| Erro estrutural indevido entre aceitos | Alvo ≤5% pelo critério estrito; publicar também operacional |
| Inferência CPU, modelo aquecido | Alvo p50≤80 ms / p95≤150 ms em carga declarada |

Não comparar percentuais de corpora diferentes como prova causal de melhoria.
Os 36,5% v6 são referência histórica, não gate direto para o agregado híbrido v7.
O subconjunto pareado deve ter protocolo declarado e não ser construído lendo
a reserva antiga. Comparações nele são secundárias e não substituem a reserva v7.
Reportar baseline e variantes no mesmo conjunto v7, com variação entre sementes
quando disponível. Não selecionar arquitetura na reserva.

Publicar: precisão/recall/F1, grafo/cadeia inteiros, matriz de confusão, cobertura,
risco condicionado à aceitação, erros de decisão e de referência, componentes
omitidos e custo. Diferenciar erro previsto de NLU de HTTP realmente executado.
Não ocultar um critério estrito ruim por outro operacional mais permissivo.
Taxa pontual de 5% não é limite superior de risco futuro; registrar incerteza e
pressupostos. Confiança 0,75 não significa 75% de probabilidade de grafo correto.

Para a política principal, propor aceitação por pergunta completa: denominador
é o número de perguntas aceitas; numerador estrito conta perguntas com pelo menos
um componente indevidamente liberado ou pré-requisito obrigatório ausente,
segundo associação ouro prevista no protocolo. Não contar arestas/componentes
como observações independentes. Omissões também penalizam recall e cadeia exata;
abstenções permanecem no total de perguntas para cobertura, mas não no denominador
condicionado à aceitação. Atendimento parcial requer métrica própria, sem excluir
silenciosamente partes recusadas. E0 deve congelar exemplos e implementação dessa
perda para K5 antes de qualquer seleção; não importar o nome “estrito” sem definição.

Medir latência de carga, tokenização, encoder, cabeças/decoder e total NLU, por
tokens/componentes, hardware, threads e concorrência. Endpoint, recuperação e
geração LLM são medidas separadas. Não extrapolar os 35,99 ms em 16 exemplos v6.

## 6. Verificação de engenharia por etapa

Os testes novos devem provar a falha antes da correção, sem enfraquecer asserts
existentes. Testes normais não dependem de modelo baixado, rede ou LLM vivo.

```bash
# Ambiente Python 3.12 gerenciado; não reconfigurar o ambiente do usuário.
PYTHONPATH=src:experiments uv run --locked --all-extras pytest \
  tests/test_contrato_nlu_unificado.py tests/test_modelo_nlu_v5.py \
  tests/test_decodificacao_nlu.py tests/test_nlu_runtime.py \
  tests/test_treinar_nlu_cli.py -q
make lint
make arquitetura
make format-check
make type-check
make complexidade
make verificar-testes
make test-fast
```

Antes de promoção ampla: `make test-all`, `make audit`, `uv build` e inspeção do
wheel. O comando focado acima é o ponto de partida existente; acrescentar os
novos testes K5/etapa conforme forem implementados, sem substituir a regressão.
Não ampliar silenciosamente os escopos incrementais de formatação/tipagem.
Capturar comandos exatos, exits, versões e relatórios; resultados anteriores
invalidam-se se o código relevante mudar. Novas dependências exigem revisão própria.
O gate de integridade possui exceções antigas auditadas: não regenerá-las para
aceitar mudanças futuras.

## 7. Regra de encerramento e próximo passo

Próxima ação: concluir **E2.3** — fechar Onda 1 de `dev_interno` (`40/40` após alinhamento da rubrica `51041b9`), avançar para Onda 2 (`150/150`), regenerar `dev_cal_limiares` e `dev_calibracao`, materializar o déficit de `treino` (`v6` migrado/revisado + síntese) e gerar `holdout_externo` e `reserva_confirmatoria` com família LLM externa disjunta antes de `E2.4` (tokenizer/manifestos) e `E3` (treino NorBERTo).
O sucesso inicial é um treino v7 auditável, mesmo que o resultado reprove promoção.
Não declarar DAG executável, preservação de parâmetros ou remoção de confirmação
apenas porque o modelo passou a reconhecer `documental`.

Decisões externas podem bloquear GPU, custódia ou deployment; registrar o que
falta. Não inventar credenciais, infraestrutura, proveniência ou autorização.
Não iniciar integração PET-SAUDE como “generalização”.
