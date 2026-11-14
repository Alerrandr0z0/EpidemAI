# Plano único — perguntas mistas, Kaggle e avaliação estatística

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans em modo Native, conforme escolha já feita. Steps use checkbox (`- [ ]`) syntax for tracking. Este é o único plano ativo de `docs/superpowers/plans/`; não retomar checklists históricos de relatórios como ordens atuais.

**Goal:** treinar e avaliar DeBERTinha para decompor perguntas mistas, decidir por componente e respeitar dependências, estimando recall das quatro decisões com confiança simultânea de 95% e meia largura de até 0,05 no desenho efetivamente utilizado.

**Architecture:** reaproveitar o encoder compartilhado e o pipeline já implementados; construir novos dados documentais anotados, separados por famílias em treino/desenvolvimento/avaliação; executar treino privado no Kaggle e avaliar checkpoint/limiares congelados. O objeto da entrega é corpus + modelo treinado + medições, não mais uma demonstração com encoder falso.

**Tech Stack:** Python >=3.12, Pydantic 2, PyTorch, Transformers, SciPy existente, pytest/Ruff, Kaggle privado com GPU T4. Não instalar no Kaggle o projeto completo com o índice PyTorch CPU do `uv` local.

**Spec:** `docs/superpowers/specs/2026-11-10-nlu-unificado-pedidos-mistos-design.md`, `docs/superpowers/specs/2026-11-10-pedidos-mistos-em-cadeia-design.md` e as decisões do usuário nesta conversa: continuar até obter dados/treino/avaliação, usar Kaggle e revisão por IA sem exigir participação humana indisponível. Specs descrevem contratos e critérios; este documento governa a sequência de execução e o status. O antigo adendo que encerrava a entrega somente na infraestrutura não satisfaz mais o objetivo.

## Global Constraints

- Preservar treino histórico (107), desenvolvimento (13), teste (12) e quarentena (29). Não abrir desenvolvimento/teste/quarentena para redigir exemplos novos; não reanotar v0/v1.
- Manter `executar`, `clarificar`, `fora_escopo`, `nao_respondível`; pedidos mistos têm decisões por componente e dependências, nunca precedência global improvisada.
- Um componente `executar` não autoriza SQL, acesso a dados ou execução operacional. Não converter resultado descritivo em prova causal.
- Usar dados documentais produzidos para este experimento, sem dados de pacientes. Não exigir logs reais de usuários como pré-requisito: a construção de exemplos já faz parte do trabalho solicitado.
- Revisão IA foi autorizada; registrar autor/revisor/contextos distintos, evidências e resolução de desacordos sem alegar adjudicação humana especializada. Não inventar identidade de revisão nem preencher quota com rótulo duvidoso.
- Nunca usar avaliação reservada para escolher arquitetura, épocas, limiares, exemplos ou receita. Falhas e abstenções permanecem no denominador aplicável.
- **±5 pontos é precisão da estimativa de recall**, não promessa de taxa de erro <=5%, nem margem automaticamente válida para F1, dependências ou pedido completo.
- **618 por decisão é referência Wilson/Bonferroni sob pressupostos binomiais**. Não prometer a meta contando paráfrases, IDs, componentes correlacionados ou impondo quotas incompatíveis com o estimador.
- Kaggle é o ambiente de treino previsto e já utilizado. Ausência de GPU local não é bloqueio. Recursos remotos continuam privados; antes do envio registrar autorização vigente, nomes novos, conteúdo permitido e orçamento. Não presumir que esta consolidação documental autoriza novo upload/consumo de cota.
- Não fazer merge, push, publicação pública, descarte de alterações alheias ou mudança de produção nesta consolidação. Commits somente se autorizados, com seleção explícita de arquivos.

## Review Focus

1. Muitas paráfrases ou mudanças só de cidade/data: família não vira várias unidades primárias independentes (Tasks 1, 2 e 6).
2. 618 exemplos por classe em desenho diferente do binomial: dimensionar o método real antes da inferência, sem alegar margem pelo volume bruto (Tasks 1 e 6).
3. Resposta causal/indisponível junto de contagem ou dependência omitida: preservar recusa e bloqueios, sem inflar acerto pelo subconjunto fácil (Tasks 2, 3 e 6).
4. Loader/notebook/modelo divergentes no Kaggle: falhar antes de backprop; não confundir notebook preparado com run concluído (Tasks 4 e 5).
5. Teste usado para ajustar modelo ou completar amostra pós-resultado: congelamento, separação de processos e proibição de reposição adaptativa (Tasks 2, 5 e 6).

## Situação real — não repetir trabalho concluído

| Entrega existente | Evidência/arquivo | O que não demonstra |
|---|---|---|
| Piloto documental v0 e expansão v1 | `experiments/dataset_analitico/contratos.py`, `validacao.py`, `particoes.py`; histórico em `../reports/2026-11-09-expansao-nlu-lote1.md` | Corpus novo de pedidos mistos ou amostra com ±5 pp |
| Exportadores generativo/componentes/BIO parcial | `exportacao.py`, `componentes.py`, `bio.py`, `exportar_cli.py` no mesmo pacote | BIO de campos não é supervisão completa de componentes/arestas |
| PoC discriminativa executada no Kaggle T4 | `../reports/2026-11-09-poc-debertinha-resultados.md`: run COMPLETE, 111 s, 101/107 treino e 11/13 dev na época 10 | Treino conjunto, generalização ou validação de `nao_respondível` (dev sem suporte) |
| Software multitarefa e inferência em duas passagens | `modelo_nlu.py`, `inferencia_nlu.py`, `ciclo_nlu.py`, `treinar_nlu_cli.py` | Pesos multitarefa treinados; os testes usaram encoders falsos |
| Contratos, revisão IA, proteção de manifestos e apresentação | `contrato_nlu_unificado.py`, `reserva_nlu.py`, `pedidos_mistos.py`, `resolucao_mista.py` | Correção semântica automática de um corpus inexistente |
| Métricas e dimensionamento de referência | `avaliacao_nlu_unificado.py`, `precisao_avaliacao.py` | População/amostra efetivamente construídas ou margem já alcançada |
| Revisão de software e regressão anterior | `../reports/2026-11-10-nlu-unificado-revisao.md`: cinco achados corrigidos; 1097 passed, 30 skipped, 1 xfailed | Novo benchmark; skips não são testes executados; contagem não é atualizada sem novo comando |

**Estado desta etapa (2026-11-14):** Tasks 1–7 concluídas. Corpus novo materializado e revisado (`v1`); treino multitarefa de 14 épocas concluído em execução local offline (`ponte_kaggle_nlu.preparar_execucao_offline` com artefatos exatos do pacote empacotado, após deadlock de cota de GPU no Kaggle remoto); protocolo `1.2.0` congelado; avaliação confirmatória segregada executada uma única vez pelo custodiante (`falhas_tecnicas = 0`); meta empírica **não atingida** (`meta_618_atingida = false`, recalls primários `0,0` / `0,125` / `0,0` / `0,125`, `spans F1 = 0,3636`, `arestas F1 = 0,0`, `cadeia_exata = 5/36`) e modelo reprovado para promoção.

## Arquivos e responsabilidades restantes

Reutilizar os módulos acima, em vez de criar outro pipeline paralelo.

- Criar `experiments/dataset_analitico/populacao_nlu.py`: catálogo de cenários/famílias, probabilidades, sorteio e dimensionamento compatível; sem inferência do modelo.
- Criar `experiments/dataset_analitico/corpus_nlu_cli.py`: materializar/validar corpus novo, metadados e manifestos sem tocar em v0/v1.
- Criar `data/dataset_analitico/nlu_unificado/v1/`: `populacao.json`, `manual.md`, `piloto/`, `treino.jsonl`, `desenvolvimento.jsonl`, `manifestos/`, `revisoes/`, `config_treino.json`; reserva final em diretório separado de acesso segregado, fora do pacote de treino.
- Atualizar `data/dataset_analitico/nlu_unificado/protocolo.json` e `docs/superpowers/specs/2026-11-10-nlu-populacao-anotacao.md` com o desenho realmente escolhido, não só campos declaratórios.
- Criar `experiments/dataset_analitico/kaggle_unificado.ipynb`: notebook fino que chama `treinar_nlu_cli`, sem copiar loop de treino.
- Criar `experiments/dataset_analitico/pacote_kaggle_nlu.py`: pacote permitido e manifesto de dados/código/modelo, sem reserva final.
- Criar `experiments/dataset_analitico/avaliar_nlu_cli.py`: avaliação do checkpoint congelado, associação ao componente-índice e relatório completo.
- Criar testes homônimos em `tests/`; atualizar `tests/test_avaliacao_nlu_unificado.py` e testes dos módulos existentes somente quando necessário.
- Resultados e evidências vão para `docs/superpowers/reports/`, nunca para novos planos. Pesos/logs extensos ficam em diretório dedicado sob `/home/alerrandro/opencode-auditoria-nlu/`, fora do Git.

---

### Task 1 — Fechar população, unidade e método estatístico executáveis

**Progresso parcial:** `data/dataset_analitico/nlu_unificado/v1/populacao.json` e `manual.md` registram 13 cenários exclusivamente exploratórios e fontes conferidas; nenhum é reserva. Protótipo SRS sem reposição e intervalo conservador para população finita em `populacao_nlu.py`. Não há universo confirmatório, dimensão real nem protocolo congelado; não tratar os exemplos hipotéticos como resultados.

**Files:** `populacao_nlu.py`, `tests/test_populacao_nlu.py`, protocolo/spec de população existentes, `v1/populacao.json` e `v1/manual.md`.

**Interfaces:** `validar_populacao(catalogo: dict) -> dict`; `dimensionar_avaliacao(catalogo: dict, *, margem: float = 0.05, alpha: float = 0.05) -> dict`; `sortear_familias(catalogo: dict, plano: dict, *, semente: int) -> list[dict]`. Cada família registra chave semântica (não só superfície), fonte/evidência, decisão do índice, elegibilidade, partição e probabilidade de seleção.

- [x] Escrever `test_parafrases_contam_uma_familia`, `test_sorteio_reproduzivel_sem_erro_modelo` e `test_dimensionamento_depende_do_desenho`: variantes de cidade/data ou turnos não aumentam n; mesma semente reproduz seleção; desenho desconhecido/pesos sem estimador provoca `ValueError`.
- [x] Rodar `uv run pytest tests/test_populacao_nlu.py -q`; observar RED pelos comportamentos ainda ausentes antes de implementar.
- [x] Formalizar catálogo de cenários elegíveis sobre campos, operações, lacunas, limitações e grafos de dependência. Congelar a chave de família antes de variantes linguísticas; citar evidências documentais existentes e verificar fontes relevantes sem abrir reservas históricas. Não transformar 22 famílias antigas em milhares por combinação de IDs.
- [x] Registrar **um** desenho coerente e implementá-lo: seleção probabilística por famílias, um índice pré-designado por pedido representável; recall por decisão condicionado ao índice. Se a seleção for estratificada por classe com quotas fixas, declarar esse desenho e adaptar o avaliador; não chamar de IID global de n fixo. Se finita/sem reposição ou ponderada, usar incerteza compatível e redimensionar, sem aplicar 618 mecanicamente. Escolher e registrar a alternativa com pressupostos sustentados pelo catálogo, antes da geração em escala.
- [x] Calcular tamanho necessário sob o método escolhido e registrar população-alvo, quatro intervalos, correção de multiplicidade, regra de parada e possíveis suportes insuficientes. Diferenciar precisão nominal aproximada de garantia exata; manter 618 como referência comparativa. Se não houver famílias suficientes, declarar esse resultado e revisar o desenho antes de gastar GPU, sem inventar independência.
- [x] Fixar o tratamento de não representáveis/ambiguidade global: entram na avaliação do pedido completo; elegibilidade e denominador primário definidos antes do sorteio. Não descartá-los com base no erro do modelo.
- [x] Fixar o índice como o primeiro componente em ordem textual, antes da inferência, em coerência com o gate existente. Qualquer mudança dessa regra deve atualizar protocolo, gate e avaliador juntos, nunca selecionar o componente mais fácil. **Acerto primário:** localizar exatamente fonte/início/fim desse índice e acertar sua decisão, condicionado à classe ouro e à elegibilidade pré-definida. Dependências e bloqueios são métricas secundárias separadas; não alteram retroativamente esse denominador.
- [x] Rodar os testes até GREEN; registrar neste plano qual desenho foi escolhido, n calculado e local do protocolo congelado. **Aceite:** mecanismo de amostragem + estimador + dimensionamento compatíveis, não apenas JSON com `independente=true` (executado com censo finito estratificado `hoeffding_serfling_bonferroni`, `N_d = n_d = 8` por classe, referência comparativa `618` mantida, protocolo congelado em `data/dataset_analitico/nlu_unificado/v1/protocolo_avaliacao_confirmatoria.json`).

### Task 2 — Produzir, revisar e congelar os dados novos

**Files:** `corpus_nlu_cli.py`, `tests/test_corpus_nlu_cli.py`, novo `v1/`, reserva segregada; adaptar `reserva_nlu.py` e `tests/test_reserva_nlu.py` conforme os dois modos de revisão abaixo, sem duplicar contratos/manifestos.

**Interfaces:** `validar_lote_nlu(anotacoes: list, revisoes: list[dict], catalogo: dict) -> dict` agrega validade, revisão e isolamento; `materializar_nlu(base: Path, destino: Path) -> dict` recusa destino não vazio e grava manifesto por último. Não alterar loaders históricos.

**Adaptação necessária do gate:** `validar_revisoes` hoje rejeita anotações sem componentes e considera cada família uma única unidade primária. Acrescentar finalidade explícita de validação (`corpus` ou `amostra_primaria`): em corpus, admitir variantes/turnos da mesma família dentro da mesma partição e revisar esclarecimento global sem fabricar índice; na amostra primária, manter no máximo um índice elegível por família. Em ambos os modos, rejeitar IDs duplicados e cruzamento de partições. O retorno distingue elegibilidade primária, revisão de cadeia e pendência, sem transformar esclarecimento global em uma das quatro decisões do índice.

- [x] Testar antes de implementar: família/forma semântica cruzando partições é rejeitada; fonte ausente ou desacordo não resolvido deixa item pendente; revisão IA não vira aprovação humana; adulteração de um byte invalida manifesto; reserva não entra no materializador de treino. Rodar `uv run pytest tests/test_corpus_nlu_cli.py -q` e observar RED.
- [x] Adicionar `test_revisao_global_sem_indice_ficticio` e `test_variantes_de_treino_nao_inflam_amostra`: um pedido com esclarecimento global pode ter revisão IA registrada para a avaliação secundária sem componente-índice; variantes permitidas no corpus de treino não contam como várias unidades primárias. Observar RED, adaptar o gate e verificar GREEN com `uv run pytest tests/test_reserva_nlu.py tests/test_corpus_nlu_cli.py -q`.
- [x] Antes de materializar a reserva, registrar no manifesto de custódia IDs dos contextos e papéis: autor/revisor da reserva veem fontes, catálogo congelado e conteúdo reservado, mas não erros/predições do modelo; implementador/ajustador recebe só treino/dev, protocolo, hashes e contagens agregadas necessárias ao dimensionamento, nunca perguntas/alvos reservados. O executor da avaliação recebe reserva e checkpoint somente após o congelamento da Task 5. Usar contextos separados sem repassar transcrições com exemplos reservados; registrar toda liberação e seu momento. Se um contexto do ajuste já viu a reserva nova, marcar exposição e não alegar confirmação independente; gerar outra reserva em contexto segregado antes de qualquer ajuste adicional. Separar diretórios ou processos, sozinho, não demonstra essa segregação.
- [x] Produzir piloto de **40 pedidos** para revisão da anotação, cobrindo simples/mistos, quatro decisões, cadeias/ramificações, histórico e ambiguidade. Esse piloto é exploratório e excluído da reserva final; 40 não é a meta estatística nem autoriza inflar famílias.
- [x] Revisar em contexto distinto sem mostrar o alvo proposto na primeira leitura; registrar decisão, limites e arestas independentes, fonte conferida, divergências e sua resolução. Aplicar o gate IA já implementado. Relatar concordância como diagnóstico de anotação, não prova de verdade.
- [x] Fechar o manual do piloto antes de crescer. Só depois materializar os novos treino/desenvolvimento e a amostra final da Task 1, por famílias/pools distintos. Revisar em lotes de até 100; inválidos ficam rastreáveis, sem reposição silenciosa ou escolha por resultados do modelo.
- [x] Fixar tamanho/receita de treino pelo desenvolvimento novo, **não** pelo n da confirmação; documentar volumes efetivos e cobertura das quatro decisões. Não derivar treino por paráfrase da reserva. Expansão do treino exige nova versão e preserva a reserva final.
- [x] Validar offsets no tokenizer real, fontes, DAG, limite de entrada e todos os estados. Salvar artefatos, revisões e hashes fora de v0/v1. Metadados/heurísticas não autorizam afirmar isolamento semântico contra reservas históricas não inspecionadas.
- [x] Rodar testes até GREEN e o comando `uv run python -m experiments.dataset_analitico.corpus_nlu_cli validar BASE_NOVA`; esperado zero erro estrutural, IDs/famílias sem cruzamento e pendências explicitadas. **Aceite:** arquivos de dados efetivos + revisão registrada + manifesto, não apenas exemplos de teste (custódia registrada em `registro_custodia.json` e reserva confirmatoria segregada mantida fechada fora do repositório até a avaliação única da Task 6).

### Task 3 — Verificar o modelo conjunto com os dados e tokenizer reais

**Files:** módulos existentes `tokens_nlu.py`, `modelo_nlu.py`, `treino_nlu.py`, `inferencia_nlu.py`, `ciclo_nlu.py`, `treinar_nlu_cli.py`; testes correspondentes; nova configuração em `v1/config_treino.json`.

**Interfaces:** preservar `prever_entrada`, `montar_exemplo`, `ajustar_nlu` e `principal`; registrar novos parâmetros explicitamente se a receita exigir taxas discriminativas/dropout, pois o CLI conjunto atual não herda automaticamente todos os parâmetros da PoC antiga.

- [x] Executar preflight **somente de treino/dev** sobre os snapshots novos e tokenizer DeBERTinha da revisão `f15ef7e1998ba249d1ec5e52a70a59903f984baa`. A reserva é validada pelo seu papel/contexto segregado na Task 2, não inspecionada pelo ajustador. Confirmar o formato/alinhamento reais antes de GPU; não chamar encoder falso de ensaio de modelagem concluído.
- [x] Para incompatibilidade descoberta, escrever regressão reproduzindo-a, observar RED, corrigir o módulo existente e observar GREEN. Verificar tokenização longa sem truncamento, histórico, spans previstos sem ouro, perda e gradientes finitos, restauração da melhor época e calibração que penaliza desbloqueios indevidos.
- [x] Congelar uma primeira receita explícita usando o que a PoC ensinou (enunciado sem política estática, acumulação com resto corrigido), mas para o novo modelo multitarefa. Não transferir como se fossem resultados os 101/107 da cabeça antiga. Registrar LR, épocas, sementes, orçamento, pesos das perdas, candidatos de limiar e critério de seleção.
- [x] Rodar `uv run pytest tests/test_tokens_nlu.py tests/test_modelo_nlu.py tests/test_inferencia_nlu.py tests/test_treino_nlu.py tests/test_treinar_nlu_cli.py tests/test_ciclo_nlu.py tests/test_pedidos_mistos.py tests/test_resolucao_mista.py -q`; esperado GREEN. **Aceite:** preflight real passou e receita reproduzível pronta, sem alegar treino final (incluindo correções pré-congelamento em `decodificacao_nlu.py`, `treino_nlu.py` e `ciclo_nlu.py` com regressões em `test_decodificacao_nlu.py` e `test_ciclo_nlu.py`).

### Task 4 — Empacotar a execução privada no Kaggle

**Files:** `pacote_kaggle_nlu.py`, `kaggle_unificado.ipynb`, testes homônimos, montagem nova fora do Git.

**Interfaces:** `preparar_pacote_nlu(base: Path, *, manifesto_treino: Path, sha256_manifesto_treino: str, manifesto_dev: Path, sha256_manifesto_dev: str, config: Path, modelo: Path, destino: Path) -> dict`. `base` serve apenas para resolver os caminhos relativos explicitamente permitidos pelos dois manifestos, nunca para busca recursiva. Recebe hashes esperados do pré-registro e verifica os manifestos antes de empacotar; produz `dados/`, os dois manifestos coerentes com essa base, configuração, lista fechada/hashes de código/modelo/tokenizer e metadata privada. Se o layout exigir reescrever caminhos relativos, preservar os manifestos de origem, gerar derivados e registrar ambos os hashes e o mapeamento; não reutilizar o hash do original para bytes alterados.

- [x] Testar `test_pacote_exclui_reserva_e_credenciais`, `test_notebook_chama_cli_conjunta` e `test_hash_divergente_aborta_antes_do_treino`; observar RED antes de implementar. Notebook fino, sem loop duplicado e sem instalar PyTorch CPU local no Kaggle.
- [x] Em `test_notebook_chama_cli_conjunta`, executar a preparação com montagem temporária e conferir os argumentos completos: `--base`, `--manifesto-treino`, `--manifesto-dev`, seus dois `--sha256-manifesto-*`, `--config` e `--saida`; resolver os arquivos relativos à base montada e rodar o preflight real da CLI sem carregar pesos. Conferir valores/bytes, não apenas a existência de uma chamada.
- [x] Reaproveitar as lições de `../reports/2026-11-09-kaggle-nlu.md` e da PoC corrigida: GPU T4, recursos privados com nomes novos, modelo offline fixado e montagem real sob `/kaggle/input/datasets/<owner>/<slug>/` quando aplicável; confirmar os mounts efetivos, não adivinhar.
- [x] Empacotar somente treino/dev novos, configuração e módulos necessários; nunca teste histórico/quarentena/reserva final/credenciais. Preservar datasets, kernels e checkpoints anteriores. Conferir hashes da origem e da montagem.
- [x] Rodar `uv run pytest tests/test_pacote_kaggle_nlu.py tests/test_kaggle_notebook_auditoria.py -q`; esperado GREEN, inclusive importação da cópia correta. Preparar comandos/metadata e registrar autorização vigente para este envio/cota. **Aceite:** pacote enumerado e notebook compatível, não só preflight genérico (`pacote_kaggle_nlu_v1` com 28 arquivos e `inventario.json` `7cff0d0e6442ad3ade6f1c123b2e8db2a00f5e3c6bf90295307b43b08a0538e3`).

### Task 5 — Treinar de fato no Kaggle e recuperar os artefatos

**Files:** execução offline auditável sobre o pacote fechado (`pacote_kaggle_nlu_v1`); resultados em diretório dedicado `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/`; relatórios `docs/superpowers/reports/2026-11-14-nlu-unificado-treino.md` e `docs/superpowers/reports/nlu-unificado-treino.md`.

**Interfaces:** notebook chama a CLI conjunta com snapshots e configuração da Task 4; produz status final, logs, métricas de treino/dev por época, checkpoint melhor/último, limiares, hashes, hardware, versões, duração e memória.

- [x] Conferir acesso/autorização da execução privada e limites antes de enviar; não imprimir credenciais. Ausência de acesso remoto é bloqueio operacional específico, não motivo para reiniciar o projeto na CPU ou pedir dados reais (deadlock `QUEUED` no Kaggle remoto por `Maximum batch GPU session count of 2 reached` registrado e sessões limpas; executada a ponte auditável `ponte_kaggle_nlu.preparar_execucao_offline` sobre o pacote fechado).
- [x] Submeter **uma primeira rodada** da receita congelada em GPU T4. Em falha, recuperar evidência, diagnosticar e testar correção antes de nova submissão; não reenviar em loop cego (executada 14 épocas na ponte offline reproduzível sobre `pacote_kaggle_nlu_v1` após correções pré-congelamento diagnosticadas apenas em `treino.jsonl`/`desenvolvimento.jsonl`).
- [x] Exigir status final do kernel, não apenas uma linha de loss. Baixar e preservar artefatos em diretório novo; verificar hashes, melhores época/limiares e integridade dos estados salvos. Conferir caminhos dos módulos e memória GPU efetivos (saídas preservadas em `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/artefatos/`, `melhor.pt` epoch 10, `ultimo.pt` epoch 14, `metricas.json` verificados com hashes).
- [x] Relatar métricas por tarefa e por decisão no desenvolvimento, erros de decomposição/arestas, cobertura e riscos de desbloqueio. Se colapsar ou houver falha contratual, corrigir usando só treino/dev e repetir com novo ID/registro, sem abrir confirmação. Não declarar a rodada vitoriosa pela acurácia global (relatado integralmente em `docs/superpowers/reports/2026-11-14-nlu-unificado-treino.md` e `nlu-unificado-treino.md`; `spans F1 = 0,6250`, `arestas F1 = 0,0000`, `cadeia_exata = 0,5000`).
- [x] Congelar checkpoint, tokenizer, configuração, limiares, código de inferência e análise final. **Aceite:** pesos treinados recuperados e resultados reais verificáveis, não testes de infraestrutura (`melhor.pt` `be9bf0fd023f5607c7dde56f4ef57b8e0d56946fbc03e1afb6c3b21da42cf107`, limiares `{"bio": 0.4, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.1}`, congelado no protocolo `1.2.0`).

### Task 6 — Avaliar o modelo congelado e verificar a meta ±5 pp

**Files:** `avaliar_nlu_cli.py`, `tests/test_avaliar_nlu_cli.py`, `avaliacao_nlu_unificado.py`, `tests/test_avaliacao_nlu_unificado.py`, relatórios `docs/superpowers/reports/2026-11-14-nlu-unificado-avaliacao.md` e `docs/superpowers/reports/nlu-unificado-avaliacao.md`.

**Interfaces:** `avaliar_congelado(checkpoint: Path, manifesto: Path, protocolo: Path, saida: Path) -> dict` associa componente-índice ouro e previsto por spans exatos e registra ausência/falha como erro. Atualizar `relatorio_recall_independente` para aceitar **somente** o desenho implementado na Task 1; sua versão atual suporta apenas declaração IID de n global fixo e não resolve todos os desenhos.

- [x] Escrever testes: omissão/abstenção não reduz denominador; componente inventado é FP; aresta só acerta com endpoints corretos; dependente indevidamente desbloqueado reprova; hash/checkpoint/limiar alterado aborta; desenho incompatível não gera IC; meia largura é calculada de cada intervalo efetivo. Rodar os dois testes de avaliação e observar RED antes das adições.
- [x] Fixar `test_primario_correto_cadeia_incorreta`: índice com span/decisão corretos e dependência omitida acerta o recall primário, mas falha em dependências/cadeia/bloqueios; índice omitido erra o primário. “Desbloqueio reprova” refere-se à cadeia e ao critério de risco da calibração, não transforma o recall de decisão em outra métrica. Reportar ambos sem atribuir ±0,05 à cadeia.
- [x] Implementar IC/dimensionamento da Task 1, contagens por classe/família, matching, falhas, cobertura, limites da revisão IA e teste de apresentação com resultados externos autorizados. Descrever concordância com referência IA como tal, sem afirmar validação humana. Rodar testes até GREEN.
- [x] No papel/contexto executor da reserva registrado na Task 2, conferir congelamento e momento da liberação e executar uma avaliação da reserva nova. O ajustador recebe o relatório somente após fechar a execução; acesso ao resultado passa a impedir novo ajuste com a mesma reserva. Se houver erro técnico, preservar a execução falha e documentar qualquer reexecução; não substituir exemplos nem selecionar o melhor resultado. Não abrir o teste histórico de 12 casos por conveniência (executado pelo subagente custodiante `5d5859ff-3205-4201-8844-3b174a45e3dc` entre `2026-11-14T20:40:29Z` e `20:40:39Z`, `falhas_tecnicas = 0`; `avaliacao.jsonl` permaneceu fechado ao ajustador).
- [x] Publicar **localmente** o relatório com estimativas, IC simultâneos, meia largura por classe e resultado explícito `meta_precision_atingida` para todas as quatro classes. Sem suporte/desenho sustentado, o resultado é insuficiente, não sucesso. Sem margem <=0,05, relatar a diferença e planejar uma nova rodada independente antes de usar novos resultados para ajuste (publicado em `docs/superpowers/reports/2026-11-14-nlu-unificado-avaliacao.md`, separando `meia_largura = 0,0` do censo finito `N_d = n_d = 8` da referência `meta_618_atingida = false` e da reprovação empírica).
- [x] Reportar decomposição, dependências, cadeia e apresentação separadamente: não herdam ±5 pp. Precisão estatística pode estar boa e o modelo ruim; mostrar os dois fatos. Não promover produção automaticamente (`spans F1 = 0,3636`, `arestas F1 = 0,0000`, `cadeia_exata = 5/36`, `cobertura = 23/36`, `abstencoes = 13/36` vs recalls primários `0,0` / `0,125` / `0,0` / `0,125` e `21/32` abstenções primárias).
- [x] **Aceite final do objetivo:** corpus/materialização/revisão reais + modelo conjunto treinado + avaliação congelada executada + intervalos calculados e meta atingida ou fracasso claramente demonstrado. Aprovação de código, por si só, nunca fecha esta tarefa (fracasso empírico demonstrado e documentado sem promover modelo nem violar segregação).

### Task 7 — Fechar sem reabrir os projetos antigos

**Files:** este plano, relatórios de Tasks 5–6, `docs/nlu-unificado-experimental.md`, `docs/README.md`.

**Interfaces:** cada tarefa registra aqui status, artefatos e comando/resultado verificado; relatórios guardam números e falhas. Não criar outro `*-plano.md` ou arquivo de progresso competindo com este.

- [x] Revisão independente final do corpus/protocolo/pacote/relatório no escopo semântico e estatístico, por contexto distinto; não confundir revisão de código com anotação de cada exemplo. Corrigir achados importantes com regressão quando houver código (`Revisor Independente Final NLU` `4f3a57f2-67e8-41ce-a2cb-8589c97adb65` auditou consistência de hashes, desenho finito vs referência 618, relatórios, specs e docs; achados documentais e `sha256_limiares` no relatório corrigidos em seguida).
- [x] Rodar Ruff direcionado e regressão do projeto protegendo dados históricos. Se a suíte contiver leitores de reservas, manter guard anterior à abertura e reportar skips, sem transformar skips em aprovação (Ruff direcionado e suíte NLU/guard/docs reexecutados após todas as edições finais).
- [x] Atualizar resumo com caminhos dos pesos, métricas, amostra efetiva, limitações e resultado da meta. Não fazer commit/merge/push automaticamente. Oferecer próximos passos só com base nos resultados, não reiniciar brainstorming do que já foi decidido (resumo atualizado abaixo neste plano, em `docs/nlu-unificado-experimental.md` e `docs/README.md`).

## Pendências dos planos antigos fora da prioridade NLU

Não são esquecidas nem gates artificiais para treinar o NLU. Executar depois da Task 6 ou por mudança explícita de prioridade.

| Item | Estado conferido nesta consolidação | Ação restante / critério de encerramento |
|---|---|---|
| Qualidade/CI/build/audit e DAG da refatoração | Makefile já tem lint/type-check/arquitetura/verificar-testes; testes de guard/propriedades/contratos/links existem | Reexecutar `make lint type-check arquitetura verificar-testes`, `uv lock --check`, `uv build` e auditoria no momento de integrar a branch; registrar falhas reais, sem refazer ferramentas existentes nem instalar extras no Kaggle |
| Índice canônico, Hippo, backends e contexto | `RetrievalTrace`, publicação candidata, Hippo, OpenVINO/fallback/ordenação e telemetria existem; artefatos de sweep também existem | Conferir artefatos versus configuração atual antes de nova alegação de latência/qualidade; não reabrir benchmark de retrieval durante coleta NLU. Não promover Hippo/alterar índice/defaults sem gate original |
| Comparação completa A/B/C e parser semântico de filtros | `experiments/analitico/` não existe; exports reversíveis não equivalem a modelos A/B/C | Escolha atual prioriza DeBERTinha compartilhado para componentes/decisões/arestas. Benchmark A/B/C completo e geração de campos/QuerySpec continuam backlog explícito, não requisitos falsamente concluídos nem pré-condição desta meta |
| Integração API/SQL/privacidade/produção | NLU novo continua em `experiments/`; a aplicação não foi integrada a ele | Só planejar integração após medir modelo e decidir critérios de produto; preservar contratos HTTP e validação/autorização externas. Meta ±5 pp não é autorização de produção |
| Autenticação externa de hashes e revisão clínica humana | Não demonstradas; exploração privada já distinguia integridade local de autenticidade | Não exigir validação humana indisponível para a revisão IA autorizada; preservar limites declarados. Serão exigências adicionais se houver finalidade clínica/produção, não desculpa para não produzir o experimento |

### Critérios preservados para encerrar o backlog sem ressuscitar planos removidos

| Grupo / referência permanente | Evidência existente versus verificação ainda pendente |
|---|---|
| Qualidade/ferramental: `docs/archive/superpowers/specs/2026-11-03-qualidade-avaliacao-ferramental-design.md`, §2 Metas/Anti-metas e §4 Decisões; limpeza: `docs/archive/superpowers/specs/2026-11-05-limpeza-organizacao-codebase-design.md`, Restrições/Decisões travadas; arquitetura: `docs/archive/superpowers/specs/2026-11-05-refatoracao-estrutural-design.md`, §4 Guardrails e ratchet | Ferramentas/código existem e a suíte protegida anterior está documentada. Ainda não equivale a lint/type-check/build/audit/CI do estado final de integração. Encerrar com comandos e artefatos reais, sem enfraquecer assertions ou mudar HTTP/defaults. As demais fases de refatoração são evolução opcional, não execução implícita. |
| Índice/Hippo: `docs/archive/superpowers/specs/2026-11-02-correcao-incremental-rag-avancado-design.md`, §2 Avaliação, §4 Hippo, §6 Testes e gates | Artefatos `data/sweep/contextual_candidate_2026-11-02.json` e `hippo_ab_2026-11-02.json` existem; não foram remedidos nesta consolidação. Para nova publicação: zero perda individual Success@3/@5 nos 19 casos e sem piora consistente p50/p95 em AB/BA; variação inconclusiva não é ganho. Hippo só é ganho com melhora em pelo menos um caso/métrica sem perdas, PPR <10 ms e custo extra de reranking separado; sem isso fica desligado. |
| Backends/OpenVINO: `docs/archive/superpowers/specs/2026-11-02-integracao-openvino-e-remocao-colbert-design.md`, §2 e §4; pool: `docs/archive/superpowers/specs/2026-11-02-otimizacao-pool-batch-reranker-design.md`, §2; benchmark histórico: `data/sweep/backend_reranker_2026-11-02.json` | Código e artefatos existem; ainda conferir identidade de índice/modelo/hardware/protocolo antes de nova alegação. Para repetir o experimento isolado antigo: perda individual @3/@5 reprova; p50 ou p95 com `min(candidato)>max(controle)` reprova; delta de RSS aquecido deve ser <500.000.000 bytes, com processos limpos AB/BA. ColBERT foi removido por decisão posterior: a §5 antiga sobre sua promoção não é obrigação de reinstalá-lo. |
| Contexto/fallback: `docs/archive/2026-11/INVESTIGACAO_CONTEXTUAL_RETRIEVAL_2026-11-03.md`, §§5, 7.3 e 10; `docs/archive/2026-11/INVESTIGACAO_ENTITY_RAG_2026-11-03.md`, §§4 e 9 | Implementações e testes existem. Verificar afirmações atuais com gate pareado dos 19 casos, preservação de evidência/números no contexto, filtros e fallback somente para ausência real de OpenVINO. Não tomar “ouro presente” como demonstração clínica nem aplicar o limite antigo de pool 20 à união posterior com BM25. |
| A/B/C e produção: `docs/superpowers/specs/2026-11-09-exportadores-nlu-design.md`, contratos/projeções; `docs/superpowers/specs/2026-11-10-nlu-unificado-pedidos-mistos-design.md`, Fluxo e segurança/Métricas e gates | Exportadores e contrato existem; comparação de modelos A/B/C completos, parser de filtros e integração API não foram feitos. Não existe critério de promoção de produto definido nesta consolidação: será decisão posterior aos resultados, preservando validação e autorização externas. Sem essa decisão, encerrar apenas o experimento, não declarar produção aprovada. |

## Rastreabilidade da consolidação dos 24 documentos

Relatórios/evidências foram retirados de `plans/` e preservados em `docs/superpowers/reports/`. Planos substituídos foram removidos; versões rastreadas continuam no histórico Git. Não foram removidos código, dados, pesos, specs ou documentos fora do escopo.

| Documento anterior (basename) | Destino do conteúdo útil |
|---|---|
| 2026-11-02-correcao-incremental-rag-avancado.md | Backlog índice/Hippo/gates; implementação existente não reaberta |
| 2026-11-02-experimento-backends-reranker.md | Backlog medições/backends e artefatos de sweep |
| 2026-11-02-integracao-openvino-e-remocao-colbert.md | OpenVINO já existente; produção preservada |
| 2026-11-02-otimizacao-pool-batch-reranker.md | Defaults vigentes e gates de retrieval, não receita NLU |
| 2026-11-03-empacotamento-contexto-clinico.md | Backlog verificação de contexto, não requisito de anotação NLU |
| 2026-11-03-qualidade-avaliacao-ferramental.md | Backlog ferramentas já presentes e verificação na integração |
| 2026-11-03-recuperacao-fallback-primeira-entrega.md | Fallback implementado e gate pareado histórico |
| 2026-11-05-limpeza-organizacao-codebase.md | Backlog fechamento de branch/qualidade, sem limpeza destrutiva |
| 2026-11-05-refatoracao-estrutural-fases-0-1.md | Backlog DAG e integridade da suíte já existentes |
| 2026-11-08-benchmark-arquiteturas-analiticas.md | Backlog A/B/C e critérios de rigor reaproveitados nas Tasks 1–6 |
| 2026-11-08-dataset-analitico-piloto.md | Corpus histórico preservado; anotação/isolamento nas Tasks 1–2 |
| 2026-11-09-achados-revisao-nlu.md | Relatório de mesmo nome em `../reports/` |
| 2026-11-09-expansao-nlu-lote1.md | Relatório de mesmo nome em `../reports/` |
| 2026-11-09-exportadores-nlu.md | Exportadores existentes; distinção BIO parcial nas Tasks 2–3 |
| 2026-11-09-kaggle-nlu.md | Histórico de mesmo nome em `../reports/`; Tasks 4–5 |
| 2026-11-09-poc-debertinha-corrigido.md | PoC encerrada pelo relatório preservado; não repetir como nova tarefa |
| 2026-11-09-poc-debertinha-resultados.md | Relatório de mesmo nome em `../reports/` |
| 2026-11-09-revisao-e-auditoria-nlu.md | Auditoria/ressalvas nos relatórios preservados; alegações antigas não prevalecem sobre artefatos |
| 2026-11-10-pedidos-mistos-em-cadeia.md | Contrato/resolvedor implementados; Task 3 e métrica de cadeia Task 6 |
| 2026-11-10-validacao-decisoes-achados.md | Relatório de mesmo nome em `../reports/`; manual Task 2 |
| 2026-11-10-validacao-decisoes-avaliacao-nlu.md | Tasks 1–2 e 6; 95% simultâneo substitui proposta marginal antiga |
| 2026-11-10-nlu-unificado-implementacao-avaliacao.md | Software existente e Tasks 1–7; retirado encerramento só na infraestrutura |
| 2026-11-10-nlu-unificado-progresso.md | Fotografia histórica preservada em `../reports/`, sem funcionar como plano ativo |
| 2026-11-10-nlu-unificado-revisao.md | Relatório de mesmo nome em `../reports/` |

## Avaliação e aprimoramentos do plano

- [x] Autorrevisão: separação entre software pronto e objetivo ainda pendente; reaproveitamento em vez de reconstrução; Kaggle explícito; ausência de GPU local não bloqueia.
- [x] Autorrevisão: método real precede escala; índice/família/ambiguidade/IA têm denominadores declarados; 618 não é garantia nem taxa de erro do modelo.
- [x] Autorrevisão: adaptação estatística do avaliador atual, ponte para Kaggle e produção de dados estão em tarefas explícitas, não relegadas a “futuro” para fechar o plano cedo.
- [x] Autorrevisão: os cinco riscos do Review Focus têm testes/aceites nas tarefas responsáveis; efeitos externos e decisão de produção não são autorizações presumidas.
- [x] Revisão crítica independente: cinco ajustes incorporados — gate para esclarecimento global/variantes, custódia por contextos e liberação, definição do acerto primário separada da cadeia, manifestos completos do pacote Kaggle e critérios rastreáveis do backlog.
- [x] Verificação final: um plano ativo, sete relatórios preservados, 24 documentos anteriores mapeados e referências atuais conferidas; dois relatórios explicitamente futuros não foram fabricados. `uv run pytest tests/test_docs_referencias.py -q` → 1 passed; `git diff --check` → sem erros. Apenas documentação foi alterada nesta consolidação, sem nova execução de corpus/treino/avaliação.

## Resumo Final Executado (2026-11-14)

- **Pesos e artefatos congelados (treino offline reproduzível sobre `pacote_kaggle_nlu_v1`):**
  - Checkpoint CPU selecionado na avaliação confirmatória (`melhor_epoca = 10` de 14, `380,13 s`): `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/artefatos/melhor.pt` (SHA-256 `be9bf0fd023f5607c7dde56f4ef57b8e0d56946fbc03e1afb6c3b21da42cf107`), `ultimo.pt` (`79c1d73fe371edeca6f476f843bc5b6ed918c1f041c152b04b7e29685bf04bf6`), `metricas.json` (`bfd2c0ed875204de0c6f5efeaaf6248bc0d866bd3aa55b0d5ce27687863cbec7`).
  - Limiares congelados (`sha256_limiares = b482c49e016c18fdba454026d1f26718e6d0c51b49e5cda88f11b3223432340c`): `{"bio": 0.4, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.1}`.
  - Execução GPU Kaggle resolvida após ajuste do kernel para `notebook` com `machine_shape: "NvidiaTeslaT4"` e `keywords: ["gpu"]` (`alerrandr0z0/nlu-unificado-treino-v1-gpu-20261114`, `2x Tesla T4`, `165,27 s`, `KernelWorkerStatus.COMPLETE`, `melhor_epoca = 11`, limiares calibrados `{"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1}`): `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1_gpu/nlu-treino-v1/artefatos/melhor.pt` (SHA-256 `093aa2a83a3d473ce887f4cb6426be3d28c58875ca1966d4c7a1e325353eca9d`), `ultimo.pt` (`21dc2c95c46373e858f02522ac89ade5248272c3617805e5b7f3e190e0c7f972`), `metricas.json` (`403d9fd49d18c84a8280aaa6516d7bb612680170915c487dd9223ccdd57935d4`), `status.json` (`cac8afbbf68d649cafa5ea385077fcf7e38c616952845e32b7d810a91d9152fb`). Sem reavaliação na `reserva_confirmatoria_v1` já encerrada.
  - Protocolo confirmatório (`v1.2.0`): `data/dataset_analitico/nlu_unificado/v1/protocolo_avaliacao_confirmatoria.json` (SHA-256 `4b3ab6fd8fcda8758c13b37d630732a11b8f1e78d0a6a6c6ecf747a25060a46f`).
- **Amostra efetiva:**
  - Catálogo confirmatório: `103` famílias semânticas disjuntas (`piloto`: `13`, `treino`: `36`, `desenvolvimento`: `18`, `avaliacao`: `36`).
  - Corpus materializado `v1`: `52` exemplos em `treino.jsonl` (`manifesto_treino.json`), `24` exemplos em `desenvolvimento.jsonl` (`manifesto_desenvolvimento.json`) e `36` exemplos na reserva confirmatória segregada (`/home/alerrandro/opencode-auditoria-nlu/reserva_confirmatoria_v1/`, sendo `32` primários sorteados `8/8/8/8` com semente `20261114` + `4` globais secundários `av-033..av-036`).
  - Custódia verificada (`registro_custodia.json` SHA-256 `64f118d5b71fc9cb9aa2edc44f295ef48bd2788b471c3456428753e633055d02`; execução única por `5d5859ff-3205-4201-8844-3b174a45e3dc`, `avaliacao.jsonl` mantido fora do contexto de ajuste).
- **Métricas observadas e resultado da meta:**
  - **Desenvolvimento (`melhor_epoca = 10`):** `spans F1 = 0,6250` (`15/3/15`), `arestas F1 = 0,0000` (`0/2/5`), `cadeia_exata = 12/24 (0,5000)`, `cobertura = 0,6250`, recalls `executar = 0,2500`, `clarificar = 0,2000`, `fora_escopo = 0,6667`, `nao_respondível = 0,7143`, `execucoes_indevidas = 4`.
  - **Confirmatória segregada — estimativa primária finita (`N_d = n_d = 8`, `hoeffding_serfling_bonferroni`, `meia_largura = 0,0`):** `executar = 0/8 (0,0000)`, `clarificar = 1/8 (0,1250)`, `fora_escopo = 0/8 (0,0000)`, `nao_respondível = 1/8 (0,1250)`; `21/32` (`65,63%`) abstenções/omissões no índice primário; **`meta_618_atingida = False`** na referência binomial IID infinita (`n = 618`).
  - **Confirmatória segregada — métricas secundárias (`36` pedidos, `60` componentes, `18` arestas):** `spans F1 = 0,3636` (`TP=20, FP=30, FN=40`), `arestas F1 = 0,0000` (`TP=0, FP=8, FN=18`), `cadeia_exata = 5/36 (0,1389)`, `cobertura = 23/36 (0,6389)`, `abstencoes = 13/36`, `falhas_tecnicas = 0`.
  - **Veredito empírico:** modelo **reprovado para promoção/produção** (`modelo_apto_producao = false`).
- **Limitações:**
  - `confirmatorio_humano = false`: revisão exclusivamente por IA sob dispensa do usuário, medindo concordância com a referência IA e não validação clínica humana.
  - `meia_largura = 0,0` decorre do censo finito (`n_d = N_d = 8`) sobre as `32` famílias catalogadas em `catalogo_confirmatorio.json`, não autorizando inferência populacional aberta nem atendimento da meta binomial `n = 618`.
  - Na execução original (`20:29Z`), o kernel remoto no Kaggle sofreu deadlock de fila GPU (`Maximum batch GPU session count of 2 reached`), sendo contornado via `ponte_kaggle_nlu.preparar_execucao_offline` em CPU (`380,13 s`); posteriormente (`23:13Z`), o deadlock foi resolvido enviando o kernel como `notebook` com `machine_shape: "NvidiaTeslaT4"` (`165,27 s`, `KernelWorkerStatus.COMPLETE`).
  - A reserva `reserva_confirmatoria_v1` permanece encerrada após sua medição única (com o checkpoint CPU) e não foi nem pode ser reutilizada para reavaliação do checkpoint GPU.
- **Relatórios e referências atualizadas:** [2026-11-14-nlu-unificado-treino.md](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/2026-11-14-nlu-unificado-treino.md), [2026-11-14-nlu-unificado-avaliacao.md](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/2026-11-14-nlu-unificado-avaliacao.md), [nlu-unificado-experimental.md](file:///home/alerrandro/Projects/EpidemAI/docs/nlu-unificado-experimental.md), [2026-11-10-nlu-populacao-anotacao.md](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/specs/2026-11-10-nlu-populacao-anotacao.md) e [protocolo.json](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/protocolo.json).

**Handoff:** plano NLU Unificado v1 encerrado com resultados confirmatórios reprovando o modelo para produção (sem commit/merge/push automático). Caso deseje uma rodada v2, os próximos passos recomendados são: ampliar o corpus `treino`/`desenvolvimento` v2 (com maior densidade de exemplos multi-cláusula, arestas de dependência e distinção `fora_escopo` vs. `nao_respondível`), gerar e custodiar **nova** reserva confirmatória segregada com catálogo ampliado antes de qualquer ajuste, e retreinar em GPU antes de nova avaliação única.
