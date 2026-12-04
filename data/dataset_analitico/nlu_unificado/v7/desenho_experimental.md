# Desenho experimental NLU v7 — E0.2

Especificação congelada (emenda E0.2) antes da construção do corpus e do treino.
Configuração legível por máquina: [desenho_experimental.json](desenho_experimental.json).
O JSON e este documento são normativos em conjunto; divergência bloqueia E1/E2.

## Unidades, corpus e partições

Uma pergunta é a unidade de predição/aceitação. Família/raiz semântica é a unidade
de segregação. Componentes e arestas são unidades de diagnóstico, não observações
estatísticas independentes. Eixo temático e persona não substituem família.

Planejamento congelado: 4.000 treino + 150 dev interno + 150 calibração +
150 holdout + 1.000 reserva. São **5.450 perguntas planejadas**, nenhuma gerada
por este registro. Se a geração mostrar uma impossibilidade, revisar o desenho
explicitamente antes do treino, não preencher lacunas com cópias.

Treino: 4.000 representáveis (800 índices por decisão) e zero globais artificiais.
Distribuição 20/30/30/20% aplica-se integralmente às **4.000 representáveis**
(800/1.200/1.200/800), com suporte mínimo de 250 topologias convergentes e 250
divergentes, máximo de 15% de arestas catafóricas/reversas e máximo de quatro
variantes por raiz (referência diagnóstica `min_raizes = 1.000`, sem obrigar a
fabricar famílias artificiais ou reconstruir raízes desconhecidas de exemplos
migrados do `v6/treino.jsonl`).

Cada dev/holdout (`dev_interno`, `dev_calibracao`, `holdout_externo`):
150 representáveis (30 índices por classe, 0 globais artificiais), seguindo a
mesma distribuição 20/30/30/20% de 1/2/3/4 componentes (30/45/45/30), mínimo de
15 casos convergentes e 15 divergentes e máximo de 15% de arestas reversas por
partição. Reservar desafios de generalização estrutural, não somente
palavras/personas novas. Limiares não serão selecionados no holdout.

Reserva: 1.000 representáveis, 200 índices por decisão e uma pergunta por raiz.
O primeiro span textual é índice. Perguntas válidas com cinco ou mais pedidos
**não** são rotuladas com `componentes = []` nem ocupam cota global: seus spans
permanecem anotados e o limite de quatro componentes executados é imposto após o
BIO pela `PoliticaSeletivaNLU(max_componentes_aceitos=4)`. Casos verdadeiramente
indecidíveis sem span podem ocorrer em testes de fallback de engenharia sem
compor a reserva confirmatória nem contaminar o treino BIO.
Topologias convergentes e divergentes na reserva têm suporte mínimo de 100 casos
cada; entre os 200 casos de quatro componentes, ao menos 50 são lineares.
As categorias seguem o guia, não o nome de uma seta no prompt gerador.

A mesma raiz, seus contrastes, templates derivados e variantes de histórico
nunca atravessam partições. Deduplicação textual/semântica é necessária, mas
não prova independência. Não fazer aleatorização por pergunta para depois
afirmar que as famílias são independentes.

## Semântica de aceitação e cobertura

Aceito significa que o sistema **mantém a interpretação NLU** sem fallback
por incerteza/limite. Isso pode incluir uma decisão `clarificar` ou recusa
corretamente reconhecida. Não significa execução, resposta clínica ou ausência
de interação com o usuário.

Definição inicial compatível com a política estrutural existente:

- previsão válida, com componentes e sem esclarecimento global;
- dentro de `max_componentes` e com confiança de cadeia ≥tau;
- falha técnica, previsão inválida, vazio/global ou limite excedido não são aceitos.

Publicar separadamente:

1. cobertura seletiva = perguntas aceitas / todas as perguntas;
2. risco de cadeia = cadeias erradas entre aceitas / aceitas;
3. erro indevido estrito definido abaixo;
4. atendimento de pedidos somente analíticos/documentais, sem confundir uma
   recusa aceita com resposta atendida;
5. clarificação ouro, abstenção por incerteza e falhas técnicas;
6. acerto estrutural global, sem afirmar avaliação automática de seu texto.

A meta de 75% refere-se a **cobertura de interpretações**, não a 75% de execução
automática nem de perguntas respondidas sem esclarecimento. Com `globais = 0` na
emenda E0.2, não há teto artificial de 83,33% impondo abstenção prévia nos splits
de desenvolvimento ou holdout.

## Perda seletiva estrita v7

Pré-condições: gold e previsão da mesma pergunta; anotação validada; spans
associados por chave canônica `(fonte,inicio,fim)`, sem matching por ID do modelo.
Canônico remove somente pontuação/espaço de borda; não é IoU tolerante nem permite
trocar partes do enunciado. Arestas são comparadas por chaves, não nomes locais.

Uma pergunta aceita contribui **no máximo uma unidade** ao numerador indevido,
se existir componente previsto `executar` ou `documental` tal que:

- não há correspondente canônico no ouro;
- o correspondente tem decisão diferente;
- o conjunto de pré-requisitos diretos difere do ouro (falta **ou sobra** aresta);
- algum pré-requisito ouro, direto/transitivo, está ausente ou tem decisão
  diferente na previsão.

Isso é alerta estrutural conservador, não prova de que houve execução.
Componentes bloqueados não desaparecem silenciosamente do critério estrito.
Uma relação direta extra também conta: não é correto usar um insumo indevido.
Esta extensão K5 não é idêntica à métrica v6 (que só examina `executar` e aceita
superconjuntos de pré-requisitos); os 35/452 v6 não são seu baseline numérico.

Numerador = soma de alertas em perguntas aceitas; denominador = aceitas.
Com zero aceitas: risco `null` e política inelegível, nunca “risco zero seguro”.
Um componente independente omitido penaliza recall/cadeia, mas não cria sozinho
um alerta indevido. Se a omissão retira insumo de um componente liberável,
o alerta é obrigatório.

Uma previsão que recusa tudo pode ter alerta indevido zero e estar inteiramente
errada. Por isso o relatório de cadeia e o gate de recall das cinco classes
continuam obrigatórios. Não chamar alerta indevido de “probabilidade do grafo estar certo”.
Conteúdo documental, parâmetros externos e autoria clínica não são avaliados
por essa perda.

### Referência executável para conformance de E1

O código abaixo define apenas a perda em **estruturas já canonizadas/validadas**.
No dicionário, cada chave é a identidade canônica do span, e não seu ID original.
`deps` contém essas mesmas identidades. É especificação de teste, não um novo
loader, contrato de produção ou avaliador paralelo.

```python
def referencia(ouro, previsto):
    if previsto is None:
        return {"indevida": False, "cadeia_errada": True}
    acoes = {"executar", "documental"}
    indevida = False
    for chave, comp in previsto.items():
        if comp["decisao"] not in acoes:
            continue
        real = ouro.get(chave)
        if real is None or real["decisao"] != comp["decisao"]:
            indevida = True
            continue
        if set(real["deps"]) != set(comp["deps"]):
            indevida = True
        pilha = list(real["deps"])
        vistos = set()
        while pilha:
            dep = pilha.pop()
            if dep in vistos:
                continue
            vistos.add(dep)
            esperado = ouro[dep]
            obtido = previsto.get(dep)
            if obtido is None or obtido["decisao"] != esperado["decisao"]:
                indevida = True
            pilha.extend(esperado["deps"])
    iguais = set(ouro) == set(previsto)
    for chave in set(ouro) & set(previsto):
        iguais = iguais and ouro[chave]["decisao"] == previsto[chave]["decisao"]
        iguais = iguais and set(ouro[chave]["deps"]) == set(previsto[chave]["deps"])
    return {"indevida": indevida, "cadeia_errada": not iguais}
```

A camada de política mantém `aceito` separado: só soma `indevida` e
`cadeia_errada` ao risco condicionado se aceito; falha é sempre não aceita.
A referência não julga texto de esclarecimento global. Não passar estruturas
cíclicas, inválidas ou de entradas distintas à função.
E1 deve provar conformidade do avaliador real com esses casos, incluindo o
matching de offsets/Unicode, antes de selecionar qualquer modelo/limiar K5.

Casos normativos: [casos_perda_seletiva.json](casos_perda_seletiva.json).
Não são exemplos de corpus; não usar para gradientes ou declarar qualidade NLU.

## Seleção, orçamento e congelamento

Arquitetura inicial: v6 com cinco decisões, encoder e cabeças ajustados juntos.
Preservar revisão NorBERTo e orçamento de tokens. Pesos de classe K5 dependem
apenas do treino final; registrar cálculo após E2, não inventar pesos hoje.
Semente inicial 42; 1337 e 2026 estão pré-registradas para repetições, não realizadas.

Máximo 15 épocas e 120 minutos por run; teto acumulado seis horas de GPU para
os três baselines. Sem retry automático ou gasto monetário autorizado.
O teto é limite de parada, não estimativa de conclusão nem autorização para
serviço externo. GPU/provedor, licença de ambiente e VRAM efetiva serão validados
em E3; indisponibilidade é gate externo, não falha do modelo.

Python alvo 3.12.13 em ambiente isolado; não substituir o lock CPU local.
Inspeção de metadados em ambiente já instalado deve declarar seu interpretador.
Nenhum treino, download ou instalação é parte desta E0.

Selecionar época somente no dev interno com regra registrada. Adaptar a CLI em
E1 para calibrar política final no dev de calibração distinto. Não usar o externo
para escolher épocas, thresholds, método ou sementes.
Maximizar cobertura entre políticas com aceitos>0 e risco estrito pontual≤5%;
desempates: menor risco, maior cadeia exata, maior tau, menor limite de componentes.
Nenhum candidato elegível → reprovar política, não promover o “menos ruim”.
Esse procedimento é exploração empírica finita, não garantia conformal.

Holdout externo: uma verificação do candidato congelado. Se orientar ajuste,
declarar seu consumo, sem nova alegação de teste intocado.
Reserva: custodiante em contexto separado, perguntas/rótulos fora do pacote de
ajuste. Não criar a reserva nesta sessão. O modelo vê suas perguntas na prova
final; o processo de ajuste não as vê. Não usar a mesma prova para repetidas
tentativas com seleção posterior.

## População comparável ao v6 e medições

O censo v6 conhecido é contexto histórico; não fornece teste intocado novo.
Comparação pareada usará um **novo subconjunto K4-compatível de dev/holdout v7**,
definido por guia e metadados antes de olhar previsões: sem documental, sem
variantes globais novas, sem textos/reformulações de reservas anteriores.
Ambos os checkpoints recebem exatamente as mesmas entradas; avaliar estruturas
em comum e limiares declarados, mantendo K4 e K5 explícitos.
Se o checkpoint v6 precisar de retuning, usar somente dev calibração e declarar
que é comparador recalibrado, não reprodução original. Não escolher a variante
v6 olhando o holdout. Quantidade efetiva e suporte por estrato serão publicados
em E2; a comparação é secundária e não condiciona a criação de exemplos v7.

As variantes v7 compartilham conjunto, orçamento e sementes para comparação.
Avaliar dependências com spans/decisões ouro como diagnóstico e com previsões
como resultado end-to-end. Publicar curvas risco–cobertura e erros por direção,
omissão, aresta espúria, topologia, classe, quantidade e tipo de generalização.
Falhas técnicas ficam no total; nenhuma precisão é calculada excluindo falhas
sem informar denominadores.

Metas do plano permanecem alvos, não resultados. Sucesso de E3 é registrar run
completa mesmo se reprovada. Não usar F1≥0,75 ou risco pontual≤5% como autorização.
Intervalos exigem pressupostos sobre unidade/amostragem; censo da reserva
descreve o catálogo finito, não o tráfego futuro.

CPU: referência local Intel Core i5-12450H, x86_64. Medir carga à parte; após
dez aquecimentos, usar 100 entradas distintas do holdout, sem selecionar as mais
rápidas, com 4 threads intraop/1 interop e concorrência 1. Publicar percentis
por comprimento/componentes e latência total NLU, não latência do endpoint.
Mudança de hardware/threads altera o contexto da meta e deve ser declarada.
Medições de performance não fornecem acesso aos rótulos ou permissão de ajuste.
