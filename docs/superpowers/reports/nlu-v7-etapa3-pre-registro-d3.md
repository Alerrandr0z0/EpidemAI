# Etapa 3 — pré-registro da candidata D3 (intervenção de aprendizagem)

**Estado: pré-registro; não treinado, não promovido.**
Não gera textos, não altera o corpus original, não muda limiares nem categorias.
A decisão de treinar depende dos gates de ambiente/orçamento da Etapa 5.

## Hipótese e variável única

A ablação D2 localizou a cabeça de decisão como principal gargalo: com spans
ouro a cadeia exata é 78/150 e 622/970; com spans e decisões ouro, 142/150 e
895/970 ([ficha](../reports/nlu-v7-d2-ficha-linha-base.md)). A auditoria selada
de 60 pedidos não encontrou erro de rótulo ou mecanismo ausente na amostra
([Etapa 1](nlu-v7-etapa1-auditoria-supervisao.md)). Portanto a intervenção é
de aprendizagem, não de revisão do dado.

**D3:** elevar `pesos_perda.decisao` de `1.0` para `1.3`, mantendo todo o resto
idêntico a D2. Essa é a única variável alterada.

| Artefato | SHA-256 |
|---|---|
| Config D2 original | `f244674fe668015614ffcb02e95d6a37aed1f08ea579022f69a8a80ce04eddd4` |
| Config D3 candidata | `ccebdee95cc111e37a2191568461bbcc0dbc0d628968abde31b4e783b52d9fdd` |

A comparação literal das duas configs confirmou **uma única** chave diferente
(`pesos_perda`), com `decisao: 1.0 → 1.3` e `bio`/`dependencia` inalterados.

** Não é no-op:** em teste sintético sobre `perda_multitarefa`, com as demais
opções D2 fixadas, a perda passou de `1.268676` para `1.399746`
(`delta = +0.13107`). A variável chega ao termo de decisão da perda.

## Dados e papéis congelados

| Papel | Uso | Proteção |
|---|---|---|
| Treino | Os mesmos 4.000 itens, sem alteração | Nenhum item novo, nenhuma substituição |
| Época | 110 IDs de `dev_interno` (papel isolado removido) | 40 IDs não entram na seleção de época |
| Aprendizagem | 40 IDs do manifesto `dev_aprendizagem` | Revisão cega e disjunção já auditadas; não usado para época/limiares |
| Calibração | `dev_calibracao` integral | Limiares fixados antes da comparação |
| Diagnóstico | Holdout 150 e reserva 970 | Somente leitura pós-comparação; nunca para escolher candidata |

O manifesto isolado tem SHA-256 registrado em
`data/dataset_analitico/nlu_unificado/v7/auditoria/retomada_objetiva/dev_aprendizagem/manifesto.json`.

## Comparação e orçamento

1. **Par 1:** controle = receita D2 exata (config original, seed 42); candidata
   = D3 (seed 42). Mesma inicialização-base, tokenizador, backbone, épocas,
   paciência 2, orçamento e ambiente.
2. **Par 2:** repetição com seed `1337` pré-fixada, **somente se** o par 1
   passar nos gates abaixo. Não é uma nova candidata; é verificação de
   repetibilidade.
3. Checkpoints `ultimo.pt`, `melhor.pt`, `status.json` e logs persistidos no
   Drive desde o início, com retomada testada antes do treino.
4. Tempo máximo por run: 120 minutos (conforme `desenho_experimental.json`).
   Sem GPU local; o acesso ao Colab e qualquer orçamento devem ser validados
   antes da execução. Ausência de GPU local não é ausência de Colab, mas
   nenhum run começa sem essa verificação.

## Métricas primárias e gates

Denominadores: pedidos, não componentes; abstenções permanecem no denominador.
Bloqueos de família são declarados, não tratados como amostras independentes.

| Gate | Limiar pré-fixado |
|---|---:|
| Ganho de cadeia exata no dev de aprendizagem | ≥ 5 pontos percentuais |
| Ganho de recall de `não respondível` | ≥ 10 pontos percentuais |
| Perda máxima em F1 de spans/arestas | 2 pontos percentuais |
| Perda máxima em recall de outra classe | 5 pontos percentuais |
| Regressão em risco/cobertura no ponto `τ=0,75` | Material, conforme julgado no pré-registro |

Classe primária: `não respondível`. Medir recalls das cinco classes, cadeia
exata, spans/arestas e curva risco×cobertura no mesmo dev, para controle e
candidata. Publicar contagens pareadas, suporte e incerteza. **Amostra de 40
pedidos pode não distinguir 5 pontos de ruído:** se a incerteza impedir
decisão, registrar inconclusivo e não escalar — sem ampliar a amostra depois
de ver o resultado.

Gates de exploração em holdout/reserva não são critério de seleção. Se houver
ganho no dev, os painéis históricos podem ser lidos como diagnóstico de
engenharia, nunca como confirmação.

## Critérios de parada e encerramento

- **Uma candidata nesta rodada.** Se D3 falhar, encerrar com diagnóstico; não
  trocar automaticamente por pesos de classe, loss diferente ou novo corpus.
- Não baixar `τ`, não redefinir meta, não reescorear painel reprovado.
- Não declarar transferência: o dev mede aprendizagem de mecanismos já
  presentes no treino. Confirmação limpa é etapa posterior, com painel novo.
- Não reivindicar ≥90% com base em oráculos ou em uma única seed.

## Próximo passo condicional

Somente após todos os gates acima e a verificação de ambiente: executar o
par 1 na GPU. Antes disso, D3 é apenas uma config auditada e um pré-registro.
