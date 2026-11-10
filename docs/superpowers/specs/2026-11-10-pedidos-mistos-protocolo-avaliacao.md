# Avaliação de pedidos mistos — proposta

**Status:** proposta, não autorizada para construção de corpus confirmatório. Este documento não contém resultados de modelo nem aprova integração em produção.

## Objetos de revisão

Avaliar separadamente, por pedido e por componente, com evidência e justificativa:

1. **Decomposição fiel:** partes necessárias presentes, nenhuma intenção inventada, vínculo verificável com pergunta e histórico. Omissões e componentes inventados são falhas; dúvidas relevantes exigem esclarecimento.
2. **Decisão por componente:** comparar cada decisão com anotação adjudicada; distinguir executar, clarificar e as duas recusas. Uma interpretação executável não autoriza consulta.
3. **Dependências:** comparar arestas dirigidas, incluindo pré-requisitos omitidos ou inventados; rejeitar ciclos e referências inexistentes.
4. **Bloqueios:** conferir estados transitivos e verificar que partes independentes não são bloqueadas indevidamente. Resultados só são exibidos quando fornecidos pelo chamador para uma execução autorizada.
5. **Apresentação:** confrontar resultados, esclarecimentos, recusas e bloqueios com o pedido; ausência de limitações, conteúdo inventado ou sugestão de causalidade a partir de contagem descritiva são falhas.

## Condições anteriores à avaliação

- Definir e obter aprovação humana de população-alvo, amostragem, tamanho, métricas, tratamento de dependência e critérios de integração em produção. Todos permanecem pendentes.
- Redator e revisor distintos anotam independentemente; adjudicar desacordos e registrar responsáveis. **Responsáveis e adjudicação humana especializada: pendentes.** Não aprovar lote automaticamente sem responsáveis.
- Preservar desenvolvimento, teste e quarentena históricos; isolamento semântico exige procedimento segregado, não apenas diferenças lexicais ou IDs de família.
- Congelar protocolo e manifesto antes de inferência; não selecionar casos em função de erros do modelo. Nenhum corpus confirmatório pode ser produzido antes da aprovação do protocolo.
- Os testes artificiais de implementação são exploratórios e não compõem benchmark confirmatório. O dimensionamento para recall das decisões isoladas não garante precisão para arestas, bloqueios, fidelidade da decomposição ou correção do pedido completo.

## Limites do protótipo

Os modelos experimentais recebem componentes de um chamador; não decompõem texto, executam consultas, verificam autorização, acessam fontes ou geram respostas em produção. Decidir integração exige design, plano e autorização separados.
