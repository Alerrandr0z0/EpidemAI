# NLU v7 — revisão do desenho dos gates de desenvolvimento

## Resultado da revisão

O percurso recente misturou dois objetivos diferentes: medir se uma intervenção
aprende uma fronteira contrastiva e medir se ela transfere para mecanismos
novos. Exigir fonte, cenário e mecanismo inéditos antes de qualquer medição
transformou a montagem do painel em caminho crítico. Por outro lado, aceitar
uma chave de cenário composto inédita como prova de novidade permitiria esconder
um componente já observado. Nenhum dos atalhos é suficiente.

Esta é uma **proposta de protocolo**, não uma alteração dos gates oficiais, uma
autorização de reabrir D1-A1 ou uma nova candidata treinada. D1 continua
reprovada na íntegra; seus 33 pares não se tornam lote reduzido. D2 continua
referência diagnóstica; não presumir que uma alteração de dados preserve seu
ganho, nem que atinja 90%.

## Contraste prioritário e papéis distintos

Hipótese a investigar: com uma fonte e projeção fixas, distinguir (1) uma
contagem efetivamente identificável na projeção de (2) uma contagem exata que
depende de informação que a projeção não conserva. O mecanismo deve ser
demonstrado por dois mundos compatíveis com a mesma projeção e respostas
distintas; controles devem pedir realmente a quantidade preservada, não um
tema documental relacionado. Restrição de projeção deve ser explícita e não
confundida com ausência em todo o sistema.

Os mecanismos NDUPLIC_N e histórico anterior à última dose já investigados em
D1 são **evidência para desenhar esse tipo de contraste**, não autorização para
reutilizar os pares D1 ou afirmar desempenho. O painel de transferência precisa
reservar outros mecanismos, fontes e famílias; os mecanismos sintéticos de
horas de UTI, subtipo e descarte já expostos não são confirmação limpa.

| Papel | Pergunta respondida | Exigência mínima |
|---|---|---|
| Desenvolvimento de aprendizagem | A fronteira ensinada foi aprendida em novas formulações? | Famílias, textos, raiz, template e controles disjuntos do treino; mecanismo pode ser compartilhado e deve ser declarado. Não chamar de transferência de mecanismo. |
| Desenvolvimento de transferência | O ganho aparece em mecanismos não usados na autoria/treino? | Mecanismos e fontes reservados antes de gerar o treino, além das chaves e checagem semântica por componente. Requer pares válidos, não apenas alvos negativos. |
| Confirmação | O checkpoint congelado satisfaz as metas pré-registradas? | Painel independente, não observado para seleção; amostragem e unidade de análise documentadas antes de gerar ou avaliar. |

O histórico não estabelece que já exista capacidade suficiente para qualquer
uma dessas partições. Um conjunto parcialmente livre não é painel aprovado.
Também não há permissão para fabricar uma operação real a partir do dicionário:
o controle deve explicitar se é uma tarefa sob projeção sintética ou uma
consulta oferecida por provedor. Não misturar seus resultados.

## Gates complementares e sequência

1. **Planejamento cego ao resultado:** reservar mecanismos e fontes por papel,
   inventariar todos os protótipos e fixar política de reutilização de famílias
   por escrito. Nada de consultar os painéis históricos para selecionar textos.
2. **Fonte e rótulo:** prova de dois mundos e controle, escopo e premissas;
   revisão independente, incluindo causalidade clínica onde couber.
3. **Estrutura:** verificar as oito chaves quando aplicáveis e grupo atômico;
   adicionar comparação de componentes isolados e semântica das combinações.
   Uma chave composta livre não autoriza renomear ou ocultar cenário antigo.
4. **Realização:** custódia literal, validação integral, Tier 1 e juiz cego.
   Definir tratamento de falhas antes da geração; não usar subconjunto D1.
5. **Intervenção:** somente após os gates, pré-registrar uma alteração, tamanho,
   substituições e deltas, manter baseline D2 e orçamento comparáveis e escolher
   época exclusivamente no desenvolvimento designado.
6. **Decisão:** comparar por pedido e família, recalls, cadeia, estrutura e
   política seletiva; congelar checkpoint e calibração antes de confirmação
   independente. Sem resultado ≥90%, não promover.

## Precisão e limites

Para ilustração, com uma **amostra independente binomial** por classe e
intervalo Wilson bilateral de 95%, 30/30 acertos dão limite inferior 88,65%;
35/35 dão 90,11%. Com 150 observações independentes, seriam necessários
143 acertos para limite inferior ≥90%. Esses números não estabelecem um novo
gate: agrupamentos por família, seleção não probabilística e múltiplas métricas
exigem desenho e análise próprios. Ter 90% observado não é garantia de 90%
na população, e nenhuma dessas contas valida o painel atual.

## Dependências abertas

Não há ainda pares completos de transferência com evidência, controle e
disjunção comprovados; o catálogo de quatro categorias do papel testado tem
projeções unitárias já ocupadas. Definir com antecedência como admitir um novo
mecanismo experimental sem modificar ou fingir compatibilidade com o catálogo
canônico é uma decisão de protocolo; não fazê-lo pela mera renomeação de
cenário. Nenhuma nova execução, dado ou limite foi alterado por esta revisão.

## Auditoria retrospectiva de viabilidade, não seleção de pares

Uma junção por ID dos arquivos selados `e41-d1-a1.D7xeJA76/ouro.jsonl` e
`e41-d1-tier1-a1.F8wL2cQ/relatorio.json` verificou 96 IDs, 48 pares completos,
concordância de sistema e estilo dentro de cada par, e exclusividade entre
os estados aprovado e quarentena. Distribuição por par:

| Sistema | Estilo | Aprovados | Quarentena |
|---|---|---:|---:|
| SIVEP-Gripe | coloquial técnico | 5 | 3 |
| SIVEP-Gripe | formal institucional | 4 | 4 |
| SIVEP-Gripe | telegráfico chat | 8 | 0 |
| Sinan Net | coloquial técnico | 4 | 4 |
| Sinan Net | formal institucional | 4 | 4 |
| Sinan Net | telegráfico chat | 8 | 0 |

Os totais reproduzem 33 pares aprovados e 15 em quarentena. Essa amostra
contém os oito itens do piloto preservados; ela não é amostra aleatória e não
autoriza generalizar sobre estilos ou causa de reprovação. Mostra, porém, que
uma redução posterior aos aprovados alteraria o equilíbrio: telegráfico
passaria de 16/48 para 16/33 pares. Reforça a proibição pré-registrada de
reaproveitar D1-A1 como lote reduzido. Não houve seleção, inferência, mudança
no juiz ou reabertura da candidata.

Quanto à transferência, os três mecanismos reservados têm testemunhas
parciais, mas a matriz com controles bloqueou 3/3 famílias; o contraste SIM
não teve categoria admitida nem controle operacional. Portanto, a evidência
atual demonstra **capacidade zero de pares completos aprovados** para aquele
painel investigado, não um limite universal. Para aprendizagem, não há ainda
par novo simultaneamente validado e disjunto reservado por papel. O próximo
planejamento precisa demonstrar esses pares antes de fixar tamanho ou compor
treino; não se pode derivar uma cota de 33 da tabela acima.
