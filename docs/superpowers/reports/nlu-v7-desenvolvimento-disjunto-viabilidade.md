# NLU v7 — auditoria de capacidade de desenvolvimento disjunto

## Escopo e integridade

Auditoria somente dos artefatos preexistentes, sem consultar novamente textos
ou resultados dos painéis externos, sem gerar dados ou executar modelos.
As contagens abaixo descrevem desenhos específicos, não limites universais
do espaço de exemplos.

Os manifests `SHA256SUMS` de `e41-dev-mecanismos.KhsThKRt`,
`e41-dev-recorte.G1z1Z6Bg`, `e41-insercao-capacidade.93Yrt4EM` e
`e41-piloto-matriz.TvAxUoNS` foram verificados. Os pins de entrada das
três auditorias principais também foram recalculados: respectivamente
10/10, 37/37 e 41/41, sem divergências ou arquivos ausentes.
Arquivos ficam em `~/.local/state/epidemai/`; os hashes são recibos de
integridade, não garantia de validade semântica.

## Desenvolvimento independente

O inventário de mecanismos reserva três candidatos: casos suspeitos conhecidos
em surtos, razão latente de inconclusivo e motivo de rejeição de requisição GAL.
O próprio inventário registra **zero famílias aprovadas, zero itens selados e
dev não selado**. A fonte específica para o terceiro mecanismo continua
pendente. Não alegar que esses três são mecanismos validados.

No `e41-dev-recorte.G1z1Z6Bg/auditoria.json`, três projeções negativas
passaram pelo gate parcial. Entretanto `par` e `ancora` eram inaplicáveis,
`aprovado=false`, `selado=false` e o máximo constava como desconhecido.
Não se trata de três pares completos aprovados.

A matriz posterior `e41-piloto-matriz.TvAxUoNS/matriz.json` testou quatro
posições por família, incluindo controles, contra os inventários fixados:
**0/3 famílias livres e 12/12 itens bloqueados**. O controle documental de
surto, por exemplo, colidiu com uma família/âncora já ocupada. O artefato
registra que não houve textos nem inferência nessa etapa. Não se pode
transformar o gate parcial anterior em prova de capacidade do painel completo.

## Inserção no treino

O recorte anterior examinou cinco pares pré-redação, em três mecanismos;
testou 31 subconjuntos não vazios e não demonstrou subconjunto compatível com
o desenho conjunto de substituição então usado. O teto de remoção 48 refere-se
àquele desenho com três mecanismos e cotas iguais; **não é capacidade de
inserção demonstrada nem cota para a próxima intervenção**. O auditor também
registrou zero mecanismos novos selados para dev e exclusão dos três
diagnósticos já observados. A auditoria D1/A1 posterior separadamente obteve
33/48 pares no Tier 1 e não foi promovida.

## Consequência operacional

A capacidade de um dev independente com controles comparáveis e a capacidade
de inserção válida **ainda não foram demonstradas**. Não há base para fixar
cota, gerar em escala, treinar nova candidata ou tratar os painéis históricos
como seletor. O próximo trabalho é especificar e verificar novos grupos
independentes com evidência e controles, incluindo o escopo exato das oito
chaves e a atomicidade; uma projeção parcial ou uma identidade nova não
substitui esse gate. A eventual nova rodada exige protocolo prospectivo
separado da rodada já encerrada, avaliação própria e confirmação limpa.

## Preflight: âncora temática livre não resolve o contraste

Em um protótipo isolado, trocou-se a âncora documental de controle da família
de surtos pela âncora `guia_vigilancia_integrada_2024_34b867e70295b6e7`,
sobre transmissão indireta de influenza; o fundo documental e o alvo negativo
foram mantidos. O gate do protótipo contra os mesmos 40 inventários acusou
1/3 famílias e 4/12 itens livres; outras duas famílias continuaram
bloqueadas. Os quatro itens da primeira família permanecem atômicos no teste.

**Não é um contraste validado nem um novo grupo independente.** Transmissão de
influenza é apenas controle temático e não explica a regra de contagem dos
casos conhecidos no surto. Além disso, a comparação adicional com a matriz
anterior revelou 14 chaves compartilhadas, abrangendo todos os oito tipos:
esse protótipo reusa a linhagem anterior, que não estava entre aqueles
40 inventários. Assim, a contagem do gate anterior não comprova disjunção
contra essa matriz. Nem mudanças de IDs nem o uso de outra âncora podem
consertar a equivalência semântica ou apagar essa linhagem.

O código e o resultado do preflight foram preservados, com `SHA256SUMS`,
em `~/.local/state/epidemai/e41-controle-tematico-preflight/`. A execução
foi somente estrutural: sem textos, inferência, promoção ou alteração do
catálogo. A mensagem `pdftotext` sobre conteúdo opcional foi emitida, mas
os asserts e a execução concluíram com código 0. Permanecem pendentes fontes
e controles que justifiquem o contraste e uma nova linhagem disjunta.

## Inventário complementar dos protótipos

O verificador privado `~/.local/state/epidemai/e41-inventario-prototipos-v1/`
fixa os hashes das duas matrizes, verifica quatro membros por família e dois
por par, e compara todas as oito classes de chaves. No controle negativo, os
três grupos derivados colidem com o inventário anterior; o grupo surto colide
em todos os oito tipos. O resultado e o script têm manifesto SHA-256 e o replay
foi idêntico. É um gate complementar, não substituto dos 40 inventários,
validação semântica, disjunção literal ou aprovação do corpus.

A sucessão de trocas de âncora não estabeleceu um controle sobre o mesmo
mecanismo. Antes de outra variação, projetar a distinção de informação com
fonte e controles verificáveis; uma âncora apenas tematicamente relacionada
ou uma chave nova não valida transferência. Nenhum novo grupo foi aprovado.

## Testemunha prospectiva de campo ignorado

Um preflight adicional examinou apenas o campo exportado `CS_RACA` do
dicionário SIVEP-Gripe (PDF fixado por SHA-256; páginas físicas 4–5),
que documenta os códigos 1, 2 e 9 (ignorado). Em dois mundos **sintéticos**
com a mesma projeção `[1, 9]`, tanto a contagem de valores registrados como 1
quanto a contagem de ignorados é 1; uma atribuição adicional hipotética aos
ignorados produziria contagens 2 versus 1. Um controle sem ignorados passou
sob a hipótese explícita de fidelidade dos códigos conhecidos.

Trata-se de prova matemática condicional de identificação a partir daquela
única coluna, não da existência de uma identidade racial objetiva, de uma
declaração anterior ou de uma fonte operacional acessível. Raça/cor é
autodeclarada: não presumir rótulo latente verdadeiro para pessoas reais.
Não afirmar ausência do dado em outras colunas, ligação ou sistemas. A
hipótese **não é um par ou grupo aceito**, não passou pelas oito chaves,
catálogo, revisão ética/semântica, disjunção literal nem revisão cega, e pode
ser inadequada para autoria. Não redigir nem usar exemplos sensíveis com base
nesse ensaio. Sua distinção de outros mecanismos já reservados permanece
por avaliar.

Script, resultado e hashes: `~/.local/state/epidemai/e41-missingness-preflight-v1/`.
O replay foi idêntico; nenhum texto de dataset ou chamada ao modelo foi feito.

## Alternativa de dado ignorado: suporte ventilatório

Para não depender da classificação racial da testemunha anterior, foi
verificado o campo `SUPORT_VEN` do mesmo dicionário, página física 17:
1 indica suporte invasivo, 2 não invasivo, 3 não e 9 ignorado.
Em um universo sintético fixo, os dois mundos têm projeção `[1, 9]`:
a contagem do **código registrado** 1 é 1 em ambos, enquanto a contagem
hipotética de ocorrências reais de suporte invasivo é 2 ou 1. A distinção
depende de assumir fidelidade dos códigos conhecidos e de restringir a
informação disponível à coluna indicada; não provar que outras fontes
ignoram o fato. Um controle sem 9 passa sob a mesma hipótese.

O contraste proposto é entre contagem do código e contagem real incluindo
registros ignorados. Ainda não há blueprint, controle textual ou afirmação
de que a fonte operacional suporte essa consulta; `EPIDEMAI_CAPACIDADES`
não estava definido no ambiente auditado. O mecanismo é a mesma classe
abstrata de ausência de informação do preflight anterior e não conta como
réplica independente só por mudar o campo. Não é candidato de avaliação
aprovado; seguem pendentes revisão semântica e ética, catálogo, disjunção
inclusive dos protótipos, atomicidade, Tier 1 e juiz cego.
Script e resultado em `~/.local/state/epidemai/e41-suporte-preflight-v1/`
tiveram SHA-256 e replay idêntico verificados.

### Controle e compatibilidade com o catálogo

O controle conceitual é contar, no mesmo universo fixo e a partir da mesma
coluna, os registros cujo valor **registrado** é 1. O alvo contrastivo é a
contagem de ocorrências efetivas, incluindo os registros com valor 9. A
testemunha exige explicitamente ao menos um valor 9; sem essa condição o
rótulo de não identificável não é garantido. O dicionário demonstra os
códigos, não que uma extração concreta tenha algum valor 9, que os demais
valores sejam fiéis ou que uma API permita o filtro.

Uma consulta direta ao catálogo de métricas do corpus e a
`combinacao_executar_compativel` para `influenza A` rejeitou tanto `total de
registros com suporte ventilatório invasivo` quanto `total de casos com suporte
ventilatório invasivo`: ambas estão fora de `METRICAS_EXECUCAO`. Como controle
da verificação, `proporção de internações em UTI` é admitida, mas **não é
equivalente** a suporte invasivo. O catálogo operacional do provedor também
não estava configurado no processo auditado. Uma extensão hipotética do catálogo
não demonstraria capacidade da aplicação e não deve ser usada como passe.

Assim, o controle está **bloqueado antes do blueprint**. Sem especificação
válida para os dois membros não há grupo atômico a submeter às oito chaves ou
ao inventário complementar; esses gates permanecem **não executados**, e não
aprovados. Não renomear a métrica para outra suportada apenas para atravessar
o gate. O raciocínio matemático segue útil como hipótese, não como intervenção
pronta para treino.

## Preflight UTI: métrica admitida, mas alvo sem categoria admitida

O dicionário SIVEP-Gripe fixado por hash documenta na página física 16
`UTI`: 1 sim, 2 não, 9 ignorado. Em universo sintético de dois registros
hospitalizados, a mesma projeção `[1,9]` produz proporção registrada de
1/2 nos dois mundos, enquanto a proporção efetiva pode ser 2/2 ou 1/2.
Isso exige escopo de informação limitado à coluna, universo fixo, ao menos
um 9 e hipótese de fidelidade dos códigos conhecidos. Não comprova que
essa condição ocorra numa base ou que a API ofereça tal recorte.

Foi produzido **somente um pré-blueprint** de duas posições alternativas:
controle `executar` com `proporção de internações em UTI` e alvo
`não respondível` para a proporção efetiva incluindo ignorados. O controle
passou no validador de slots do catálogo abstrato; a categoria de
não respondível `uti_ignorado_contagem_efetiva` foi rejeitada pelo catálogo
oficial. A existência de uma métrica não prova que ela distinga a proporção
registrada da efetiva ou permita condicionar a presença de ignorados.

O auditor de pares mínimos aceitou dois membros e rejeitou a ausência de um;
o gate estrutural projetou um único grupo atômico livre contra **42 inventários**
(os 40 anteriores e ambas as matrizes de protótipos). Como nenhum membro é
documental, a chave `ancora` não é aplicável. Isso não comprova validade
semântica, disjunção literal ou um grupo utilizável: a especificação NR foi
rejeitada, e não houve realização, Tier 1, revisão cega ou consulta real.
O gate não deve ser confundido com aprovação do par.

Código e resultado com manifesto SHA-256:
`~/.local/state/epidemai/e41-uti-gate-preflight-v1/`. `pdftotext` emitiu
aviso de conteúdo opcional; a extração e os asserts terminaram com código 0.
O contraste continua **não admitido** até fonte e universo verificáveis,
definição de rótulo e eventual extensão prospectiva de catálogo serem
resolvidos; não criar automaticamente essa extensão.

## Categoria oficial de futuro: teste estrutural bloqueado

Foi testada a categoria oficial `projecao_futura_deterministica` no papel
`dev_cal_limiares`, com controle de métrica admitida `proporção de internações
em UTI`. Ambos os slots passaram no validador abstrato e o auditor de par
aceitou os dois membros, rejeitando ausência de membro. O gate estrutural
considerou 43 inventários, incluindo as duas matrizes anteriores e a projeção
do preflight UTI: bloqueou o par completo, **0/1 família e 0/2 itens livres**.
Houve colisões de `cenario` com `dev`, `dev_historico`, `treino_integral`
e `uti_preflight`; essas colisões não autorizam trocar nomes para ocultá-las.
`ancora` é inaplicável pois não há componente documental.

O PDF SIVEP apenas sustenta a codificação de UTI. A testemunha de valores
ignorados reutilizada nesse script **não prova a semântica de previsão futura**;
não há período futuro realizado, prova de disponibilidade do controle,
disjunção textual ou revisão cega. Logo este ensaio não demonstra um contraste
com fonte e realização válidas, mesmo com validação estrutural dos slots.
Artefatos em `~/.local/state/epidemai/e41-futuro-gate-preflight-v1/` têm
manifesto SHA-256; nenhum texto ou modelo foi executado.

## Contraste com fundo: gate composto não garante novidade do alvo

Uma variante de dois componentes independentes manteve um fundo `executar`
idêntico e variou somente o componente-índice entre executar e a categoria
oficial de futuro. O auditor estrutural aceitou o par, rejeitando a falta
de membro. O gate de **cenário composto** registrou 1 família/2 itens livres
contra 44 inventários, incluindo o preflight anterior.

A checagem suplementar projetou os cenários de cada componente isoladamente,
usando a mesma convenção `unico|...`: o alvo apareceu em `dev`, `dev_historico`,
`treino_integral` e `futuro_preflight`; o controle apareceu em
`futuro_preflight` e `uti_preflight`. Esse teste suplementar cobre somente as
projeções isoladas presentes no inventário, não todos os cenários compostos.
Logo, acrescentar um fundo muda a chave composta, mas **não torna o mecanismo
do alvo novo**. O resultado estrutural não prova disjunção semântica e o
grupo foi mantido `nao_admitido`; não é caminho para contornar a proveniência.

O ensaio não provou disponibilidade da fonte, não produziu textos e não
validou o contraste temporal nem o rótulo. Script, projeções e resultado
selados: `~/.local/state/epidemai/e41-futuro-duplo-preflight-v1/`; os quatro
arquivos passaram em `sha256sum -c SHA256SUMS`. A chave `ancora` é
inaplicável neste desenho sem componente documental.

## Fonte candidata SIM: causa básica versus condição contribuinte

Foi investigada uma fonte adicional, ainda **não admitida no corpus**:
o [dicionário da tabela DO do SIM](https://svs.aids.gov.br/download/Dicionario_de_Dados_SIM_tabela_DO.pdf)
documenta `CAUSABAS` e `LINHAII` na página física 4; o
[manual de preenchimento da declaração de óbito](https://www.gov.br/saude/pt-br/centrais-de-conteudo/publicacoes/svsa/vigilancia/declaracao-de-obito-manual-de-instrucoes-para-preenchimento.pdf),
página física 43, distingue a causa básica na parte I das condições
contribuintes na parte II.

Uma testemunha abstrata com um único registro sintético compara dois mundos
com a mesma causa básica A e condição contribuinte B presente versus ausente.
Sob projeção **somente** da causa básica, a contagem de A é 1 em ambos e a
contagem de B contribuinte é 1 versus 0. Letras são marcadores, não CIDs nem
exemplos clínicos. O dicionário também lista `LINHAII`: não afirmar que o SIM
completo perde essa informação ou que uma API forneça apenas `CAUSABAS`.
A testemunha não valida as regras de seleção da causa básica ou coerência
clínica de qualquer declaração concreta.

Foi verificada apenas a ausência de strings `causabas`, `linhaii` e `causas
contribuintes` em 4.000 identificadores de cenário e perguntas do treino;
`causa básica` ocorreu em uma pergunta. Busca literal **não prova** que o
mecanismo ou fonte sejam novos, nem substitui os inventários, revisão das
famílias ou a validação independente. O contraste não tem categoria aprovada,
par atômico, disjunção ou controle operacional verificados; permanece
pré-blueprint não admitido. O catálogo confiável do provedor permanece
necessário para qualquer afirmação de execução.

PDFs, script e resultado estão isolados em
`~/.local/state/epidemai/e41-sim-causas-preflight-v1/`: hashes e replay
idêntico verificados. Fonte de cada arquivo está nos links acima; nenhum
manifesto do corpus foi alterado e nenhum texto final ou modelo foi executado.

### Gate de compatibilidade do contraste SIM

Consulta direta a `combinacao_executar_compativel` aceita `influenza A` com
`número de óbitos confirmados` no catálogo **abstrato** do corpus. Isso não
prova que essa métrica signifique óbitos SIM com determinada causa básica,
que tenha o mesmo universo do alvo ou que uma operação HTTP suporte o filtro.
O ambiente auditado não tinha `EPIDEMAI_CAPACIDADES` definido; não foi feita
consulta ao provedor.

O validador oficial rejeitou o código proposto
`sim_causa_basica_sem_contribuinte` como categoria OOD inválida para
`dev_cal_limiares`. As quatro categorias admitidas nesse papel tratam de
população oculta não testada, variável privada, identificação nominal ou
previsão futura; nenhuma descreve perda da condição contribuinte por projeção
da causa básica. Reutilizar uma delas mascararia o mecanismo. A testemunha
abstrata não preenche os contratos, nem demonstra coerência da codificação
clínica ou que a restrição à coluna corresponda ao escopo de uma API.

Logo **não há dois membros semanticamente validados** para um blueprint
admissível. Atomicidade e disjunção estrutural dos oito tipos — inclusive
protótipos — estão **não executadas** para este candidato. A busca literal
anterior não se converte em disjunção semântica. Não criar categoria,
inventar operação nem testar um par rotulado como se já estivesse autorizado;
qualquer extensão deve ser prospectiva, isolada e revista antes de uso.

## Controle temporal: slots admitidos, grupo bloqueado

Foi testado, sem presumir API, um par `clarificar × executar` de um componente
sobre `mediana de dias entre sintomas e coleta` para influenza A. O dicionário
SIVEP fixado por hash documenta `DT_SIN_PRI` e `DT_COLETA` nas páginas físicas
2 e 18; isso não comprova completude, dados para o município/período nem uma
operação do provedor. Os slots compartilham agravo, métrica, local, granularidade
e data de referência; o período está ausente no primeiro membro e informado no
segundo. Não foram geradas perguntas. O tratamento de período omitido também
precisa ser revisto contra eventuais defaults operacionais.

O catálogo abstrato aceitou **2/2 slots** e o auditor de pares aceitou os dois
membros, rejeitando a ausência de um. O gate contra **45 inventários** bloqueou
a família atômica: **0/2 itens livres**, com colisões de cenário em treino,
holdout, reserva e dois preflights anteriores. Isso não depende de consultar
textos dos painéis. O par, portanto, não comprova desenvolvimento independente
e foi mantido `nao_admitido`. Ademais, mesmo se aprovado, ele não testa a
fronteira de decisão `não respondível` prioritária.

Artefatos e projeção anterior preservados em
`~/.local/state/epidemai/e41-tempo-coleta-preflight-v1/`; os três hashes foram
verificados. Um aviso de conteúdo opcional do `pdftotext` veio de dependência
anterior; extração, verificações e processo concluíram com código 0. Não houve
Tier 1, juiz, geração, alteração de catálogo ou treinamento.

## População oculta: contraste prioritário já ocupado

Foi testado offline um par de um componente entre notificações registradas
de influenza A e casos assintomáticos na comunidade que nunca foram atendidos
ou testados. A categoria `populacao_oculta_nao_testada` é admitida no catálogo
de `dev_cal_limiares`; a métrica `total absoluto de notificações` também.
O PDF SIVEP descreve a ficha de casos de SRAG hospitalizados, não um censo
comunitário. Dois mundos sintéticos têm os mesmos dois registros e zero versus
um caso comunitário oculto; isso é argumento conceitual sobre a projeção,
não demonstra acesso à operação ou rotulagem definitiva. Não foram gerados
textos; o auditor estrutural de pares não prova minimalidade semântica.

Ambos os slots foram validados; o auditor de pares aceitou dois membros e
rejeitou um par incompleto. O gate de **45 inventários** bloqueou os dois
itens por cenário, com colisões em `dev`, `treino_integral`, `uti` e `futuro`.
Uma verificação separada dos quatro cenários NR de componente único admitidos
no papel também encontrou os quatro em `dev` e `treino_integral`; futuro
apareceu ainda em `dev_historico`. Esses resultados são específicos das
projeções unitárias testadas; não demonstram impossibilidade de todos os
desenhos, nem provam disjunção semântica de composições.

O grupo permanece **não admitido**, sem alteração do catálogo, revisão cega
ou treino. Os três arquivos em
`~/.local/state/epidemai/e41-ocultos-preflight-v1/` passaram no manifesto
SHA-256. Aviso de extração de conteúdo opcional não impediu os asserts nem
a conclusão do processo com código 0.
