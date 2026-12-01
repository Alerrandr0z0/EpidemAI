# NLU v7 — retomada objetiva rumo às metas de qualidade

**Estado: proposta de nova rodada; não autoriza geração ou treino.**
A rodada D1/D2 permanece encerrada sem promoção. Este documento propõe
uma sequência futura; não reabre os experimentos anteriores nem altera
runtime, corpus original, rótulos ou limiares.

## 1. Corrigir o diagnóstico de partida

1. **D2 melhorou o modelo.** Nos painéis diagnósticos, corrigiu 22 cadeias e
   regrediu 2 no holdout, e corrigiu 245/regrediu 17 na reserva. A cadeia
   exata D2 foi 76/150 (50,67%) e 581/970 (59,90%). Não atingiu a meta,
   mas não é correto descrever a rodada como ausência de ganho.
2. **Decisão é o gargalo principal, não exclusivo.** Com spans ouro D2
   alcançou 78/150 e 622/970; com spans e decisões ouro, 142/150 e
   895/970. Dependências ainda deixam 8 e 75 pedidos incorretos nesse
   último cenário. São diagnósticos oracle, não desempenho alcançável
   garantido nem efeitos causais aditivos.
3. **Não basta melhorar uma classe.** Corrigir perfeitamente os pedidos
   contendo `não respondível`, preservando os demais acertos D2, daria
   no máximo 137/150 (91,33%) e 867/970 (89,38%) nesses painéis.
4. **Catálogo HTTP não é requisito universal de pesquisa offline.**
   `EPIDEMAI_CAPACIDADES` descreve operações autorizadas da aplicação.
   Sua ausência impede comprovar essas operações, não impede fundamentar
   rótulos por fontes, contrato de tarefa e evidência verificável. Um
   dicionário listar campos também não prova, sozinho, uma ausência.
5. Os contrastes SIM recusados não serão reescritos novamente. Seus
   problemas de contrato não são resolvidos com nomes novos, códigos
   reais ou alterações cosméticas das testemunhas.

Fontes de números: [ablação D2](../reports/nlu-v7-d2-ablacao.md) e
[matriz D2](../reports/nlu-v7-d2-matriz-erros.md). Não repetir inferência
para recuperar agregados já disponíveis. D2 mudou smoothing e paciência,
com época selecionada diferente: não atribuir todo ganho ao smoothing.

## 2. Meta e separação das alegações

Manter as metas: F1 canônico de spans e arestas ≥90%; recall de cada uma
das cinco decisões ≥90%; cadeia exata ≥90%; cobertura seletiva ≥90%
no mesmo ponto em que o erro estrito entre aceitos seja ≤5%.
Publicar denominadores, abstenções e intervalos; não substituir a meta
por média de classes ou por resultados oracle.

Aprendizagem, transferência e confirmação são avaliações distintas:

* **Aprendizagem:** medir contrastes conhecidos em famílias e textos
  diferentes dos usados no treino.
* **Transferência:** reservar fontes/mecanismos antes da autoria. Sua
  construção não deve impedir um experimento de aprendizagem legítimo;
  sem esse painel, não alegar transferência.
* **Confirmação:** entradas novas, não usadas em nenhuma seleção, sob
  custódia separada. Painéis históricos são diagnósticos, não confirmação.

Sucesso de desenvolvimento não é promoção. Acurácia de roteamento também
não comprova execução correta de argumentos ou segurança operacional:
essa alegação exige testes de integração próprios, sem ampliar o fluxo.

## 3. Caminho crítico e critérios de parada

Responsável pela execução e reconciliação: agente principal. Revisão cega:
revisor separado com custódia restrita, quando autorizada; revisão por
agentes não equivale automaticamente a independência entre provedores
nem a validação clínica especializada.

| Etapa | Trabalho limitado | Entrega e condição de avanço |
|---|---|---|
| 0 — Consolidar a linha de base | Reutilizar D2, hashes, configs, relatórios e previsões existentes. Reconciliar a terminologia e as correções desta proposta, sem inferir novamente nos painéis. | Ficha única do checkpoint e métricas; preservar a divergência histórica de uma cadeia do baseline CPU/Colab. |
| 1 — Auditoria dirigida de treino e dev | Examinar somente os 4.000 itens efetivos e seus metadados, mais desenvolvimento permitido; amostragem selada por classe, família e casos-limite, não por erros do holdout/reserva. Proposta de teto inicial: 60 pedidos, com pelo menos 12 envolvendo cada fronteira prioritária e controles das demais classes; sobreposição entre fronteiras declarada. Revisar ouro, evidência, estilo e suficiência dos slots. | Separar erro de anotação, cobertura insuficiente, ambiguidade de contrato e falha de aprendizagem. Uma auditoria com até 60 pedidos não estima a qualidade de todo o corpus. Sem evidência suficiente, declarar inconclusivo, não buscar outra fonte indefinidamente. |
| 2 — Tornar a avaliação viável | Fixar unidades de família e papéis. Provar capacidade de dev de aprendizagem separado da seleção de época e da calibração, cobrindo cinco decisões e pedidos compostos. Reservar transferência/confirmatório antes de autoria quando cabível. | Plano de amostragem, fontes e inventários fechados; gate de disjunção executável com controles negativos. Se não houver capacidade sob o contrato vigente, registrar a regra limitante e propor uma única emenda prospectiva antes de aplicá-la. |
| 3 — Fixar uma intervenção | Preferência condicional: revisão controlada do dado, nas fronteiras `não respondível × clarificar`, `não respondível × documental`, `fora_escopo × documental` e `executar × não respondível`, se a etapa 1 demonstrar falhas de supervisão. Se rótulos/cobertura estiverem adequados, não gerar por hábito: propor uma intervenção de aprendizagem baseada nessa evidência. | Um pré-registro: hipótese, variável alterada, dados, tamanho, distribuição, orçamento, comparador e gates. Não alterar simultaneamente corpus, perda, decoder e seletor. A alternativa de aprendizagem não é experimento adicional automático. |
| 4 — Piloto antes de escala | Para intervenção no dado, no máximo 8 pares novos, distribuídos pelas fronteiras selecionadas; autoria e ouro separados da revisão cega, fontes apropriadas, Tier 1, identidade, atomicidade e disjunção. | Exigir 8/8 pares completos aprovados para ampliar aquele desenho. Uma emenda prospectiva no máximo; segunda falha encerra o desenho. Não selecionar só os pares sobreviventes nem baixar o limiar. |
| 5 — Comparação GPU controlada | Produzir pacote candidato só após os gates. Comparar com controle que reproduza a receita D2, desde a mesma inicialização-base, com mesmo orçamento e seed por par de runs. Persistir checkpoints e logs no Drive desde o início e testar retomada antes do treino. | Escolher época no dev interno. Avaliar a comparação uma vez no dev de aprendizagem designado, com ganhos e regressões pareados, cinco recalls, cadeia, spans/arestas e risco/cobertura. Não usar os painéis históricos para escolher a candidata. |
| 6 — Reprodutibilidade e dependências | Somente com ganho no primeiro par de runs, repetir controle/candidata em outra seed pré-fixada. Inspecionar dependências no dev; se decisão melhorar sem cadeia, medir esse déficit antes de propor outra intervenção. | Não atribuir ganho de uma seed a generalização. Nova mudança de DAG exige hipótese e rodada próprias; não aproveitar o oracle como promessa de ≥90%. |
| 7 — Calibrar e confirmar | Checkpoint escolhido, calibração separada, ponto operacional congelado; só então inferência única em painel independente. | Resultado e intervalos por classe/família, cadeia e risco/cobertura. Se qualquer meta falhar, declarar distância e não promover. Não reparar esse painel para tentar passar. |

Os tetos de autoria e auditoria são propostas de orçamento, não fatos de
capacidade. Se a etapa 2 não os comportar, resolver o desenho antes de
escrever textos, em vez de reduzir a amostra depois de observar resultados.

## 4. Disjunção sem tornar aprendizagem impossível

Reutilizar um mecanismo no treino e no dev de aprendizagem é intencional;
reutilizar os mesmos itens, famílias ou realizações não é permitido.
Transferência de mecanismo exige reserva adicional e explícita.

As oito chaves e as verificações por componente continuam vigentes. Se
`cenario` codificar apenas o mecanismo e bloquear toda aprendizagem desse
mecanismo, não renomear IDs nem ignorar a colisão: especificar uma emenda
experimental, com chaves separadas para mecanismo e família, sujeita a
revisão antes da autoria. A extensão isolada anterior não implica autorização
universal para novos papéis e critérios.

Auditor único por desenho, com inventário fechado e hashes: contagem por
fonte, origem da identidade, reconstruções declaradas, autocotejo excluído
somente por identidade do candidato. Colisão por cada classe, componente
omitido, fonte ausente/hash divergente e par órfão devem falhar no caminho
real de decisão. Bytes conferidos não equivalem a autenticação histórica.
Lacuna irrecuperável deve produzir escopo limitado ou bloqueio explícito,
nunca uma aprovação de cobertura total.

## 5. Gates numéricos de desenvolvimento e orçamento

Proposta para congelar antes do treino:

* Ganho de cadeia exata de pelo menos 5 pontos percentuais e de pelo
  menos 10 pontos no recall da classe primária declarada na etapa 3.
* Não perder mais de 2 pontos de F1 de spans/arestas nem 5 pontos de
  recall de outra classe; publicar todas as regressões e suportes.
* Mostrar estimativas pareadas e incerteza por família. Sem suporte para
  distinguir ganho de ruído, ampliar somente por regra fixada antes de
  observar resultados, ou declarar inconclusivo.
* No ponto fixo `τ=0,75`, não aceitar deterioração material de risco ou
  cobertura; definir margens e suportes no pré-registro. Não baixar `τ`
  para fabricar progresso; `τ=0` permanece diagnóstico.
* No máximo uma candidata nesta nova rodada. Se falhar, publicar o motivo;
  não disparar uma segunda troca de fonte, perda ou dataset automaticamente.
* GPU: primeiro um par controle/candidata; segundo par só se passar. São
  até quatro runs, não quatro candidatas. Validar acesso e orçamento do
  Colab; ausência de GPU local não significa ausência de Colab.
* Auditoria inicial e desenho de capacidade: uma passagem cada, com
  prazo e custo combinados antes de execução. Sem novas buscas abertas
  de PDFs nem regeneração dos 1.000 itens históricos.

O gate de +5 pontos é um marco de progresso, não uma previsão de alcançar
90%. Se o ganho ocorrer mas o modelo continuar distante, será preciso nova
decisão experimental; não prometer que esta única rodada resolve o déficit.

## 6. Dimensionamento da confirmação

Definir população, pesos de amostragem, suporte por classe e unidade de
dependência antes de fixar o tamanho. Pares correlacionados não contam
como observações independentes. Para planejamento apenas, 90% em 150
observações independentes tem erro-padrão binomial de cerca de 2,45 pontos;
por classe com pouco suporte, a incerteza é maior. Cálculo binomial não
substitui análise por famílias nem se aplica diretamente ao F1.

Distinguir atingir ≥90% na estimativa pontual de demonstrar limite inferior
≥90%: são critérios distintos. O pré-registro deve declarar qual vale para
cada alegação, sem redefini-lo após a avaliação. O mesmo se aplica ao
limite superior do risco de 5% e à multiplicidade das métricas.

## 7. Próxima ação proposta

Após concordância com esta direção: fechar a ficha D2 com os relatórios
existentes e executar a auditoria dirigida da etapa 1 com seleção selada.
Não reabrir os contrastes SIM; não exigir mecanismos inéditos para medir
aprendizagem; não gerar corpus nem iniciar GPU antes da etapa 2.
