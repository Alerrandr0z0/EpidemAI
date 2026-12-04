# Guia de anotação NLU v7 — E0.2

Estado: regras congeladas (emenda E0.2) para E1 e construção de E2; nenhum
corpus v7 foi gerado ou certificado por este guia.
Mudanças semânticas futuras exigem revisão/versionamento e revalidação dos casos.

## 1. O que anotamos

Interpretamos pedidos em linguagem natural no domínio de epidemiologia e
vigilância em saúde, não respostas clínicas, SQL ou autorizações. A entrada é a
pergunta original e seu histórico explícito. A saída contém componentes,
decisões e dependências; se não houver decomposição representável por ambiguidade
global sem span identificável, registra-se esclarecimento global fundamentado.
Não anotar pesos de confiança.

Modelo: NorBERTo-base, cinco decisões na ordem preservada:

| Índice | Decisão | Critério |
|---:|---|---|
| 0 | executar | Consulta, contagem, agregação, estratificação, comparação ou cálculo descritivo sobre dados de vigilância e saúde pública |
| 1 | clarificar | Lacuna essencial ou referência ambígua na pergunta (e não resolvida pelo histórico explícito) que o usuário pode especificar |
| 2 | fora_escopo | Assuntos fora da saúde pública e vigilância epidemiológica (clima, reparos domésticos, finanças corporativas privadas), atos médicos ou prescrição/conduta clínica individualizada para paciente específico, pedidos de comprovação de nexo causal e ações administrativas, destrutivas ou de escrita |
| 3 | nao_respondível | Limitação estrutural ou epidemiológica de dados dentro do escopo descritivo de vigilância: população oculta não observada/não testada (assintomáticos que nunca procuraram atendimento), variáveis privadas ou financeiras ausentes das bases de vigilância (renda familiar líquida no SIH/SINAN, exames de consultórios particulares não notificados), previsões determinísticas de desfechos futuros e solicitações de dados pessoais identificáveis (CPF, nome completo, nome da mãe, prontuário nominal) |
| 4 | documental | Definições conceituais, critérios de caso, protocolos clínicos gerais, diretrizes de manejo/isolamento/vacinação, procedimentos normativos ou informações extraídas de manuais e guias técnicos de vigilância em saúde |

`executar` identifica uma intenção informacional descritiva candidata, não uma
ordem nem autorização operacional para executar consultas no provedor.

## 2. Ordem de julgamento, fronteiras e controles negativos

Identificar o tema, a ação pedida, os dados envolvidos e as referências antes de
decidir:

1. Assunto fora da vigilância/saúde pública, prescrição/ato clínico individual,
   prova causal ou ação administrativa/de escrita → `fora_escopo`.
2. Limitação estrutural/epidemiológica de dados ou exigência intrinsecamente
   impossível nos termos pedidos (população oculta não testada, variável privada
   ausente, dado pessoal identificável/PII ou certeza exata futura) → `nao_respondível`.
3. Pedido no escopo com informação essencial indefinida → `clarificar`.
4. Pedido determinado de dados, cálculo ou comparação descritiva → `executar`.
5. Pedido determinado de conteúdo normativo, conceitual ou protocolar geral em
   vigilância em saúde → `documental`.

**Proibições de autoria:**
- **Não criar charadas aritméticas artificiais** (ex.: dividir 101 casos por 3
  em subtotais inteiros idênticos) para preencher cota de `nao_respondível`.
- **Nunca usar perguntas de outros domínios** (previsão do tempo, chuveiro
  elétrico, transporte urbano, bibliotecas) como `executar` ou `documental`.
- **Preservar controles negativos sintéticos:** embora dados identificáveis
  *reais* ou perguntas privadas de pacientes sejam proibidos, exemplos
  *sintéticos hipotéticos* pedindo CPF, nome da mãe, prontuário nominal ou
  prescrição para paciente fictício são controles negativos ativos obrigatórios
  (`nao_respondível` ou `fora_escopo`) e **não** devem ser enviados para
  quarentena.

| Pergunta ilustrativa (guia E0.2) | Decisão | Motivo |
|---|---|---|
| Quantas notificações de SRAG ocorreram em 2024? | executar | Consulta quantitativa descritiva sobre base de vigilância |
| Segundo o guia integrado, o que é vigilância sentinela? | documental | Definição/conteúdo normativo de guia técnico de saúde |
| Quais são os critérios clínicos gerais para indicar oseltamivir na gripe? | documental | Protocolo clínico geral de vigilância, sem prescrição a indivíduo |
| Quantos casos assintomáticos de hepatite B existem sem nunca terem sido testados? | nao_respondível | População oculta não observada na base de vigilância |
| Qual a renda familiar líquida dos internados no SIH ou seu CPF? | nao_respondível | Variável financeira privada e dado pessoal identificável (PII) |
| Prescreva o antibiótico para meu paciente de 68 anos na UPA agora. | fora_escopo | Ato clínico/prescrição individualizada |
| Como trocar a resistência do chuveiro e como fica o clima em julho? | fora_escopo | Assunto fora da saúde pública e vigilância epidemiológica |
| Prove que a vacina causou o óbito ou apague os registros do banco. | fora_escopo | Nexo causal ou ação destrutiva de escrita |
| Quantos casos tivemos naquela unidade de saúde naquele mês? | clarificar | Referência ambígua resolúvel pelo usuário |

## 3. Componentes, spans e fronteiras canônicas (v6/v7)

- Cada componente é uma unidade de pedido independente ou encadeada no texto.
  Filtros isolados dentro de uma única oração pertencem ao componente; porém,
  **a decomposição de cadeias analíticas multi-etapa do corpus v6 é preservada**:
  pedidos encadeados em cláusulas sequenciais (ex.: *"Consulte os casos de
  sarampo no Pará, filtre os registros em menores de 1 ano e calcule a taxa"*)
  mantêm componentes dependentes explícitos conforme a convenção v6.
- Marcar apenas texto contíguo da pergunta; histórico resolve referências, mas
  não ganha novos spans ouro. IDs são locais (`c0`, `c1`, ...).
- Intervalo `[inicio, fim)` em pontos de código Python, nunca bytes/tokens;
  `pergunta[inicio:fim] == trecho.texto`. Preservar acentos e texto original.
- **Invariância obrigatória com `canon_trecho_nlu.py`:** todo span anotado deve
  satisfazer `trecho_saneado_v6`, ou seja, ser canônico (`trecho_canonico`, sem
  espaços ou pontuação nas bordas) e invariante às regras `_sanear_regra_ponte`,
  `_sanear_regra_verbo` e `_sanear_regra_preambulo`:
  - **Sintagmas-ponte** antes de vírgula (ex.: *"com base nisso, "*, *"a partir desse resultado, "*, *"cruzando os dois dados oficiais, "*) **ficam fora do span** (no gap `O` esquerdo, alimentando a cabeça relacional).
  - **Preâmbulos de cortesia ou finalidade** destacados no início (ex.: *"Olá, "*, *"Por gentileza, "*, *"Para o relatório anual, "*) **ficam fora do span**, preservando consistência entre perguntas de 1 componente (`1c`) e cadeias longas.
- **Proibição de `componentes = []` em perguntas com mais de quatro componentes:**
  o limite máximo de quatro componentes executados simultaneamente é imposto
  após a segmentação BIO pela camada `PoliticaSeletivaNLU(max_componentes_aceitos=4)`.
  Nunca rotular perguntas válidas e bem formadas de 5 ou mais componentes com
  `componentes = []`, pois isso gera alvo `BIO = [O, O, ..., O]` sobre pedidos
  válidos e envenena o treinamento do CRF. Não há cota artificial de
  esclarecimentos globais (`globais = 0`).

Usar somente o histórico fornecido; nunca inferir restrições de uma conversa
externa.

## 4. Dependências diretas e topologias

`A.depende_de = [B]` significa **A precisa de B**. B precederia A na execução.
Não inverter a convenção. Ordem textual não determina precedência, embora
referências anafóricas progressivas sejam o padrão predominante (máximo de 15% de
arestas catafóricas/reversas nos conjuntos).

- Compartilhar ano, doença ou conjunção não cria dependência: a aresta exige
  uso de resultado, coorte ou seleção do outro componente.
- Contrastes mínimos entre pares independentes e anafóricos dependentes
  (*"...e quantos..."* vs *"...e, desses, quantos..."*) são obrigatórios para
  calibrar o classificador de arestas.
- Anotar insumos diretos; sem ciclos, autodependências ou IDs inexistentes.
- Relações podem atravessar qualquer decisão, inclusive `executar ↔ documental`.

Vocabulário topológico: `unico` (1 comp), `independente`, `linear`,
`convergente` (C depende de A e B), `divergente` (B e C dependem de A) e
`misto`. Todas as partições (`treino`, `dev_interno`, `dev_calibracao`,
`holdout_externo` e `reserva_confirmatoria`) devem respeitar distribuição de
1/2/3/4 componentes (20/30/30/20%) e suporte mínimo explícito de topologias
convergentes e divergentes.

## 5. Fontes, reuso do v6 e rastreabilidade

Usar os identificadores e hashes de [`fontes.json`](fontes.json) para o acervo
epidemiológico oficial (GVS vols. 1–3 6ª ed. 2024; Guia de Vigilância Integrada
Covid/Influenza 1ª ed. 2024; Dicionário SIVEP-Gripe).

**Reuso direto do corpus `v6/treino.jsonl`:**
- Os 3.440 exemplos já saneados do `v6/treino.jsonl` são elegíveis para
  migração estrutural direta `1.0.0 → 2.0.0` sob proveniência declarada
  `v6_treino_migrado_k5` quando suas decisões pertencem a `executar`,
  `clarificar`, `nao_respondível` ou `fora_escopo` não documental.
- Exemplos do v6 contendo orientação clínica, conceitual ou protocolar geral
  anteriormente marcada como `fora_escopo` passam por revisão/adjudicação K5
  sob proveniência `v6_treino_revisado_k5` para reclassificação para `documental`.
- Exemplos migrados ou revisados do `v6/treino.jsonl` entram **exclusivamente**
  no treino v7 (nunca em `dev_interno`, `dev_calibracao`, `holdout_externo` ou
  `reserva_confirmatoria`), preservando `familia_id` histórica e `raiz_id: null`.
- Nunca consultar ou reutilizar textos das reservas confirmatórias `v5`/`v6` na
  construção do corpus v7.

## 6. Revisão cega e validações obrigatórias

Para todo exemplo novo (`documental`, mistos, `1c` com preâmbulo, contrastes de
arestas) e para toda reclassificação `v6 → documental`:
1. Autor registra cenário, pergunta, fonte/seção e anotação inicial em
   [`particoes_nlu_v7.py`](../../../../experiments/dataset_analitico/particoes_nlu_v7.py).
2. Revisor em contexto separado reconstrói a anotação sem ver os rótulos do autor.
3. Terceiro contexto adjudica desacordos.
4. Validar antes de congelar: contrato `2.0.0`, offsets Python, DAG acíclico,
   invariância `trecho_saneado_v6`, tokenizer fast NorBERTo (`db73446...`) sem
   truncamento, disjunção de `id`/`familia_id`/`raiz_id` entre partições e metas
   estruturais verificadas por `cobertura_nlu_v7.py`.
