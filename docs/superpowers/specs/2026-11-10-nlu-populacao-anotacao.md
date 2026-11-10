# População, anotação e análise — protocolo experimental revisado por IA

**Status:** protocolo de software experimental. O usuário dispensou validação humana para prosseguir. Revisão por IA não é adjudicação especializada; nenhuma aprovação humana de rótulos é presumida. Este documento substitui o rascunho sequencial anterior, sem autorizar geração de corpus, GPU, treino real ou acesso ao teste histórico.

**Plano vigente:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`. A entrega de infraestrutura descrita aqui foi concluída; a nova etapa precisa materializar dados, treinar no Kaggle e medir a meta. A Task 1 do plano único deve atualizar este protocolo quando o desenho efetivo for fechado; não usar campos declaratórios como aprovação estatística.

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

Exemplos exploratórios da discussão e fixtures de testes são excluídos de qualquer confirmação futura. Não foi criado lote real anotado nesta implementação.

## 4. Separação e congelamento

Novos treino e desenvolvimento têm famílias e pools de templates disjuntos, auditados no manifesto e no conteúdo. Reserva experimental é separada e custodiada fora do processo de ajuste. IDs, hashes e distância lexical não provam ausência de vazamento semântico.

Pré-registrar manifesto de dados, configuração e grade finita de limiares. Verificar hashes antes de carregar pesos; usar snapshots dos mesmos bytes verificados. Recusar arquivo confirmatório como desenvolvimento. Não ler arquivos de outros papéis para verificar metadados.

V0/v1 (107/13/12) e quarentena (29) permanecem intocadas e lacradas conforme os limites anteriores. Nenhum treino histórico é reanotado. Fontes futuras permitidas: guias públicos do MS e definições documentais SIVEP/SRAG; não usar pacientes, dados pessoais ou perguntas reais.

Blocos de até 512 tokens, orçamento total proposto de 2.048 contando especiais; excesso gera esclarecimento, não truncamento. Antes de produzir corpus, fixar tokenizer/revisão e orçamento no registro de G.

## 5. Seleção, avaliação e limites

Treino supervisiona BIO, decisões e arestas com spans ouro; inferência faz duas passagens apenas sobre entrada. A seleção de época usa loss substituta end-to-end no novo desenvolvimento: BIO, cabeças em spans previstos associados exatamente e penalidade `log(4)` por omissão/span espúrio, dividida por `max(1,C_ouro)`. Assim não recebe spans ouro no forward de validação. Esse critério não é recall nem loss probabilística calibrada; não recebe a precisão estatística do estimando primário.

Após restaurar a melhor época, escolher limiares por menor execução indevida prevista, maior cadeia estrutural exata e cobertura, com desempate pela ordem pré-registrada. Guardar configuração, versões, hashes, estado do modelo/otimizador, RNG e limiares no checkpoint.

A métrica prioritária inclui risco de desbloqueio: componente previsto como executável perde segurança se faltar qualquer pré-requisito obrigatório mapeado por span exato, mesmo quando sua classe local estiver correta ou outro bloqueador ainda o impeça de avançar. É uma contagem conservadora de riscos previstos, não de consultas realmente executadas. Validação e resolução de grafos são iterativas para não depender do limite de recursão de Python.

Métricas de spans e arestas usam associação exata por fonte/offset; omissões são FN e spans errados são FP e FN. Estado/conteúdo da apresentação é verificado separadamente contra o resolvedor puro e resultados explicitamente autorizados da fixture. Desvio, bloqueio ignorado ou alegação causal adicionada reprova; isso não verifica a veracidade clínica dos resultados externos.

## 6. Entrega e autorizações

Critério de conclusão desta implementação: software integrado, testes CPU sem pesos externos, protocolo coerente, revisão independente por IA e relatório de limitações. A dispensa de validação humana resolve o gate **do experimento exploratório**, não cria adjudicação humana fictícia.

Geração de corpus, piloto real, treino/GPU, confirmação, publicação e produção não são executados nesta entrega. Continuam operações futuras específicas, não pendências de código ocultas nem resultados presumidos.
