# Etapa 2 — capacidade de avaliação separada

**Estado: proposta de uma única emenda prospectiva; não aplicada.**
Não houve geração de corpus, treino, inferência, alteração de manifests ou
mudança de papéis. Nenhum item foi promovido a dev de aprendizagem.

## Regra limitante no contrato atual

Fontes verificadas: `desenho_experimental.json` (SHA-256
`ba651524…0bfcec`) e `particoes.py` (`PAPEIS_V7`).

| Alegação | Evidência |
|---|---|
| Não existe papel `dev_aprendizagem` nem `dev_transferencia` | `PAPEIS_V7 = ("treino", "dev_interno", "dev_calibracao", "holdout_externo")`; o catálogo OOD autoriza as quatro famílias base em `treino/dev_interno/dev_calibracao/dev_cal_limiares`, sem partição adicional |
| Época é escolhida em todo o `dev_interno` | `desenho_experimental.json → selecao.epoca = "dev_interno_somente"`; D2 executou inferência em `eval/dev_interno.jsonl` completo |
| Limiares são calibrados em toda a calibração | `selecao.limiares = "dev_calibracao_somente"` |
| Holdout e reserva são painéis já observados | Usados repetidamente como diagnóstico de engenharia; não servem como confirmação limpa |

Portanto **não há capacidade, sob o contrato vigente, para medir aprendizagem
em desenvolvimento separado da seleção de época e da calibração**. Reservar
transferência/confirmação agora também não é possível sem criar papéis e
inventários novos. Isso não prova impossibilidade universal; identifica a
regra que bloqueia o desenho atual.

## Capacidade estrutural que existe

`cache_dev_interno.jsonl` (SHA-256 `33b6217e…2d28b87`) contém 161 pedidos,
135 famílias e **zero famílias em comum com os 4.000 de treino** (SHA-256
`317027c9…d25ef5`). Cobertura: executar 71, não respondível 69, clarificar 68,
fora_escopo 67, documental 59; 123 pedidos têm dois ou mais componentes.

Uma fatia determinística de 40 itens, ordenada por `sha256("20261201|blueprint_id")`
e FIXADA ANTES de qualquer conclusão sobre aprendizagem, tem:

| Propriedade | Valor |
|---|---:|
| Pedidos | 40 |
| Famílias distintas | 36 |
| Executar / clarificar / fora_escopo / não respondível / documental | 19 / 18 / 17 / 18 / 13 |
| Pedidos com 2+ decisões | 33 |
| Interseção de famílias com treino | 0 |

Hash do conjunto de IDs: `94234c7a9ed2e8a21465a2288cbb7d3f5caa0580aa70d249cb5e66f6e3927bee`.
A fatia é uma **proposta**, não um papel criado: os 121 itens restantes
continuariam sendo a base de seleção de época. A calibração não é alterada.

## Uma única emenda prospectiva proposta

1. Declarar `dev_aprendizagem` como papel experimental isolado, com os 40 IDs
   acima, fora do manifesto canônico e sem atribuição a holdout/reserva.
2. Alterar a regra de época de `dev_interno_somente` para
   `dev_interno_menos_dev_aprendizagem` (121 itens).
3. Manter `dev_calibracao` integralmente para limiares.
4. Congelar o hash do desenho original e exigir auditoria de disjunção por
   família e por componente antes de qualquer autoria ou treino.

**Efeito esperado e custo:** a seleção de época perde ~25% da amostra. Isso
pode aumentar a variabilidade da escolha da época e deve ser registrado como
limitação; não há evidência de que 121 sejam insuficientes, mas também não
há demonstração de equivalência. A emenda é reversível por restauração do
hash original e não toca os 4.000 itens de treino.

**Não incluído nesta emenda:** criar categorias OOD, alterar limiares, gerar
textos, treinar, reescorear holdout/reserva ou declarar transferência.
Transferência e confirmação continuam como avaliações futuras separadas; um
painel limpo precisará ser dimensionado **após** a intervenção, sem reutilizar
os painéis já observados.

## Decisão necessária

A emenda modifica um desenho congelado. Ela **não foi aplicada**. É necessária
decisão explícita para autorizá-la antes de prosseguir para a Etapa 3. Sem
autorização, a Etapa 2 encerra com "sem capacidade sob o contrato vigente" e
a sequência do plano permanece suspensa neste ponto — sem busca alternativa
de fontes e sem geração de dados.
