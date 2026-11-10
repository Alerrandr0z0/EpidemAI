# Piloto — alinhamento exploratório com tokenizer real

**Estado:** diagnóstico, não revisão semântica nem liberação para treino. As 40 anotações são hipóteses de autoria e estão excluídas da reserva confirmatória.

Foi carregado somente o tokenizer rápido local da revisão `f15ef7e1998ba249d1ec5e52a70a59903f984baa`, em modo offline e com conexão de socket bloqueada. `config.json`, `tokenizer.json`, `tokenizer_config.json` e `special_tokens_map.json` foram comparados aos hashes históricos documentados em `nlu-unificado-offline-local.md`, copiados para diretório temporário e conferidos novamente. A entrada `anotacoes-autor.jsonl` foi verificada contra SHA-256 `d2c6f31c3facca192845a677a353f94d5ee483d6b6c3b7af386a157dda3cc93c`. Não foram carregados pesos ou partições históricas.

`montar_exemplo(anotacao, tokenizer, limite=512, orcamento_tokens=2048)` concluiu em **35/40 pedidos**: 34 com componentes e um com esclarecimento global. Nesses pedidos concluiu o alinhamento de 36 componentes; os 5 pedidos restantes interromperam na primeira falha, portanto não se pode concluir se os demais componentes desses pedidos estão todos corretos. Entre os 35 concluídos, o total de tokens com especiais variou de 12 a 28. Não houve treinamento.

## Falhas observadas

| Pedido | Componente | Início do span | Primeiro token que cobre o início | Offset do token |
|---|---|---:|---|---|
| `piloto-009` | c2 | 50 | ` prove` | 49–55 |
| `piloto-010` | c2 | 72 | ` mostre` | 71–78 |
| `piloto-029` | c2 | 51 | ` con` | 50–54 |
| `piloto-030` | c2 | 72 | ` a` | 71–73 |
| `piloto-039` | c2 | 69 | ` con` | 68–72 |

Em cada falha observada, o offset do primeiro token inclui o espaço imediatamente anterior ao início do span. A rotina atual de `montar_exemplo` seleciona apenas tokens inteiramente contidos no span e exige início exato; consequentemente, rejeita esses componentes. O tokenizador sintético usado anteriormente não reproduzia offsets com espaço inicial. Alterar o span para incluir espaço ou ignorar a falha silenciosamente modificaria o contrato de associação exata e não é uma resolução comprovada.

Próxima ação técnica: reproduzir o caso com teste regressivo, definir tratamento consistente dos espaços em tokenização **e decodificação**, preservar contiguidade e offsets exatos, e verificar com tokenizer real e suíte protegida. Qualquer mudança na anotação exige nova versão/hash e revisão: não alterar os rascunhos ou a revisão cega já congelados para fazer o teste passar. A causa semântica independente registrada para `piloto-030` continua em aberto.

## Repetição após correção de offsets

O mapa compartilhado de tokens passou a remover apenas espaços das bordas de tokens que também contêm caracteres não brancos; IDs, quantidade de tokens e texto original permanecem intactos. Tokens inteiramente compostos de espaço mantêm seus offsets. Assim, treino e decodificação usam os mesmos limites semânticos; trechos que exijam espaço externo continuam sujeitos a falha de alinhamento, em vez de serem alterados silenciosamente.

Com o mesmo tokenizer e hashes conferidos, sem rede, pesos ou treino: **40/40 pedidos preparados, 47/47 componentes alinhados, um esclarecimento global, zero erros**. Nos 39 pedidos com componentes, um roundtrip com logits artificiais derivados dos próprios alvos reproduziu spans, decisões e dependências exatamente. Isso verifica consistência estrutural, **não** mede previsões do modelo ou correção das anotações. O JSONL e a revisão cega não foram alterados. O problema semântico de `piloto-030` permanece pendente de revisão independente.
