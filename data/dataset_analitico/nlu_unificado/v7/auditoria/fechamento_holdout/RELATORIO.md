# Holdout externo — fechamento candidato, não oficial

O consolidado tem **148/150** anotações candidatas: **135** do histórico
inalterado, **7** de reprocessamento sem nova redação, **5** da rodada de oito
pendentes e **1** da rodada final. `00066` e `00070` ficam em revisão.
Não houve promoção; não iniciar a reserva a partir desta cobertura parcial.

O Shortcut Probe **não passou**: V de Cramér por origem de dado foi
**0,1640**, acima do teto de **0,15**. Acurácia de superfície (0,2230)
e do último componente (0,1525) ficaram abaixo do teto de 0,28.

Recalculado com a **mesma definição** no baseline local de 147, o V de
Cramér foi **0,1625** (também acima de 0,15). O probe recebe o registro
completo por `anotacao.id` e lê `origem_dado` (fallback `origem`, depois
`desconhecida`) com `incluir_origem=True`. É a categoria de construção do
dado (`v7_par_minimo` ou `v7_sintese_manual`), não o modelo redator, juiz
ou caminho do artefato. O cruzamento usa a decisão do primeiro componente
na ordem textual. A tabela em `checagens.json` mostra que o item adicional
acrescenta uma observação `nao_respondível` a `v7_sintese_manual`.
O zero relatado pelo auditor externo para 147 não foi reproduzido com essa
definição; sem configuração e proveniências equivalentes não é comparável.
Desabilitar `incluir_origem` ou não fornecer proveniências produz zero no
código, mas não foi usado para avaliar o consolidado.

| Etapa | Processamento / Tier 1 | Round-Trip |
|---|---|---|
| Histórico aceito | Não há aqui uma taxa global de primeira passada comparável | 135 selecionados ao longo de tentativas |
| Reprocessamento de origens históricas | 15 candidatos Tier 1 para 13 unidades | 7/15 (46,7%) |
| Nova redação dos oito pendentes | 8/8 e 8/8 | 5/8 (62,5%) |
| Nova redação final dos três pendentes | 3/3 e 3/3 | 1/3 (33,3%) |

As duas últimas linhas são rodadas de retomada, não estimativas de primeira
passada do split. Os gates micro de 85% passaram em ambas; o RT agregado
ficou abaixo de 90% em cada rodada. Não houve escolha de uma nova origem
histórica por julgamento favorável.

**Correção do relato anterior:** no `summary.json` do reprocessamento,
`all_connective` conta **36 ocorrências: 33 PASS e 3 veto de mascaramento PII**,
nenhuma com o mesmo bloqueio de conectivo. O número 38 do relato anterior
não é o total desse summary. O feedback de auditoria externa confirmou a
correção; não se trata de um novo resultado de avaliação externa produzido
neste fechamento.

As novas redações usaram Sol 6.1 Low, com Sol 6.2 Low em julgamento cego:
avaliação **intrafamília**, não confirmação independente. O par `00083` e
`00090` já exibiu tensão entre escopo de subgrupo ambíguo e a regra de
população padrão do juiz; depois passou completo na rodada dos oito
pendentes. Isso não resolve a incerteza semântica da rubrica. Na última
rodada, `00144` passou; em `00066`, o juiz leu `c1` como `executar` em vez de
`clarificar`, e em `00070` leu `c2` como `clarificar` em vez de `executar`.
As arestas dos dois estavam corretas nessa rodada. Não houve novo retry.

## Como ler o pacote

- `historico135/`: plano e cobertura originais, mais as tentativas selecionadas.
- `reprocessamento_fontes/`: inventário e artefatos selados no manifesto.
- `tier2_derivado142/`: seleção congelada, julgamentos e saída derivada.
- `residuo8/` e `rodada_final3/`: protocolos, prompts e resultados isolados.
- `anotacoes_candidatas_nao_oficiais.jsonl` e `proveniencia_por_registro.jsonl`:
  consolidado de revisão e trilha relativa por registro.
- `checagens.json`: disjunção de IDs de blueprint, perguntas normalizadas,
  famílias e raízes, e Shortcut Probe no consolidado final. Para os splits
  com anotações publicadas, as raízes foram ligadas por ID ao cache; para
  treino, o cache forneceu as anotações. As raízes também foram comparadas
  com os planos. Igualdade de pergunta não mede similaridade textual ou
  semântica.
- `manifesto_sha256.json`: mapeia a origem e o SHA-256 de cada arquivo
  incluído, exceto o próprio manifesto. Sidecars e manifestos de execução
  mantêm seus caminhos originais para preservar os bytes; use o mapa
  relativo para localizar as cópias, não execute scripts históricos daqui.

Perfis, credenciais, diretórios privados, bancos de estado, pesos e caches
de modelos não foram copiados. Os artefatos brutos retêm a evidência de
rejeições; zero marcas de mascaramento PII é uma checagem do consolidado.
