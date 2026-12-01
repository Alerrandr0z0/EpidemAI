# Etapa 1 — auditoria dirigida da supervisão (amostra selada de 60)

**Escopo:** 60 pedidos do `cache_treino.jsonl`, selecionados por regra fixa e
semente `20261201`, antes de qualquer leitura do conteúdo para julgamento.
Não houve consulta a holdout/reserva diagnóstica para escolher itens, nem
inferência, geração de textos, treino, alteração de rótulos ou de limiares.

Artefatos verificáveis em
`data/dataset_analitico/nlu_unificado/v7/auditoria/retomada_objetiva/`:
`amostragem.py`, `selecao.json`, `auditar.py`, `resultado.json` e
`SHA256SUMS` (4 arquivos OK em `sha256sum -c`).

## Seleção

`selecao.json` (SHA-256 da seleção `0676b894…13e4868491`) contém:

| Fronteira presente no pedido | Itens na amostra |
|---|---:|
| `nr_documental` | 12 |
| `fora_documental` | 12 |
| `executar_nr` | 15 |
| `nr_clarificar` | 16 |

Controles de um único componente: executar 3, clarificar 3, fora_escopo 2,
não respondível 2, documental 2. Há 17 itens em mais de uma fronteira; nenhum
item é simultaneamente fronteira e controle. A sobreposição é declarada, não
duplicada. A seleção foi reproduzida integralmente em execução separada.

## Verificações determinísticas

`auditar.py` conferiu, para cada um dos 60 registros:

1. `trecho.texto` igual ao substring da pergunta nos offsets declarados;
2. não sobreposição dos intervalos (a ordem da lista é de discurso e pode ser
   reversa à ordem textual — isso **não** é defeito);
3. decisões dentro do contrato de cinco classes;
4. dependências referem-se a componentes existentes, sem auto-referência ou
   ciclo;
5. número de fatias de `cenario_canonico_id` igual ao de componentes, com
   mapeamento por ordem textual;
6. presença de evidências citadas **se e somente se** houver componente
   documental;
7. marcações `[[cN|...]]` casadas com os IDs dos componentes;
8. mecanismo OOD explícito em cada componente `não respondível` e motivo
   explícito em cada `clarificar`;
9. conectivo/pontuação entre componentes adjacentes em modo `explicita`.

**Resultado: 60/60 sem falha e 60/60 sem aviso** (`resultado.json`, SHA-256
`096c1eeb…4209b5`). Quatro controles negativos injetados em memória — span
corrompido, evidência indevida, dependência inexistente e mecanismo OOD
removido — foram detectados pelo mesmo caminho de checagem. Portanto o passe
não decorre de verificações inertes.

Duas correções foram necessárias **no auditor**, não nos dados: a exigência
inicial de ordem textual crescente produzia falsos positivos em ordem de
discurso reversa, e a checagem de fatias do cenário indexava pela ordem da
lista em vez da ordem textual. Ambos os erros foram identificados e corrigidos
antes de registrar o resultado final.

## Distribuição e suficiência de slots

Mecanismos `não respondível`: dado sigiloso nominal (12), variável
socioeconômica privada não notificada (11), população oculta não testada (10),
projeção futura determinística (5).

Motivos `clarificar`: período indefinido (7), indicador vago (5), agravo
omitido (5), escopo de comparação ambíguo (4), termo de gravidade vago (3),
premissa local conflitante (1), referente sem âncora (1), escopo de subgrupo
ambíguo (1).

Estilos: coloquial técnico 19, formal institucional 16, indireto elíptico
histórico 13, telegráfico/chat 12. Origens: 43 síntese manual e 17 par
mínimo. A amostra cobre oito canais. Não há concentração que impeça a
checagem das quatro fronteiras.

## Revisão semântica das anotações

Os 12 pedidos com `não respondível` e `documental` no mesmo pedido foram lidos
componente a componente. Em todos, a distinção é determinada pelo próprio
enunciado: o membro `não respondível` pede dado sigiloso, população oculta não
testada ou projeção futura; o membro `documental` pede regra, definição ou
orientação de guia. **Não foi encontrada ambiguidade de rótulo nesses 12
itens.** Isso é uma observação sobre a amostra, não uma estimativa da
qualidade dos 4.000 registros.

## O que esta auditoria não demonstra

- Não valida o conteúdo dos parágrafos citados em `evidencias_citadas`
  contra o acervo documental; verifica apenas presença/coerência estrutural.
- Não julga se cada um dos 4.000 itens está correto: 60 pedidos são uma
  amostra dirigida, não censo.
- Não demonstra que a confusão `não respondível → documental` observada em
  D2 vem de rótulo ambíguo. A evidência aqui aponta para falha de decisão do
  modelo, não de supervisão, **dentro da amostra**.
- Não autoriza gerar corpus, rever treino em escala, treinar ou escolher
  limiares.

## Encaminhamento

A amostra não fornece base para uma intervenção de revisão do dado. Conforme
a [retomada objetiva](../plans/nlu-v7-retomada-objetiva.md), o próximo passo é
a **Etapa 2**: provar capacidade de desenvolvimento disjunto para medir
aprendizagem, mantendo separadas seleção de época e calibração. Somente depois
disso será fixada uma intervenção. Nenhum painel histórico foi usado para
selecionar ou avaliar candidatos nesta etapa.
