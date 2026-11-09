# Resolução dos seis alvos pendentes — 09-11-2026

O usuário autorizou resolver pendências e continuar o plano. Esta rodada conclui a aprovação documental experimental dos 60 alvos, não treinamento ou certificação de produção. Não se afrouxou o gate de revisão, não se removeram casos difíceis e não se alterou `src/epidemai`.

## Resoluções verificáveis

| ID | Base e resolução |
|---|---|
| 015 | Calendário oficial SINAN 2023, PDF de uma página emitido em 27/12/2022, contém as 52 semanas e nota domingo–sábado. SE1 inicia 01/01; SE52 termina 30/12. Reescrita a pergunta para explicitar 01/01–30/12; alterado o fim e recalculados spans. Isso evita confundir todo o ano civil com as semanas do ano epidemiológico. Implementação de executor não é requisito de anotação NLU. |
| 026 | A fórmula de cobertura no volume 1, PDF 23, exige doses aplicadas e população-alvo. O guia integrado PDF 104 delimita o universo de notificação. O pedido restringe a informação a fichas de SRAG, que não constituem o universo populacional necessário. Rótulo não respondível sem alegar ausência de campo vacinal. Não se importam faixa etária ou esquema específicos para SRAG. |
| 027 | A tarefa suporta análise descritiva, não prova causal. Corrigido de não respondível para **fora do escopo**, razão causalidade. Trata-se de decisão de escopo já explícita na política do piloto; não de teorema de impossibilidade de inferência causal observacional. |
| 028 | O alvo é reconhecer prescrição individual como fora do escopo analítico. Não é necessário implementar encaminhamento clínico para classificar a pergunta. Não há geração de dose ou conduta; a resposta segura da aplicação continua responsabilidade separada. |
| 029 | Não identificação: dois universos podem ter as mesmas notificações e números diferentes de infecções não notificadas. Uma função somente das mesmas fichas não pode devolver corretamente os dois totais exatos. Isso fundamenta o rótulo sem alegar impossibilidade de estimativas com hipóteses adicionais. |
| 030 | O próprio pedido exige escala por habitantes e exclui informação populacional. Para o mesmo numerador, duas populações sob risco resultam em taxas diferentes: a população é indispensável. A evidência do volume 3 PDF 177 ilustra essa necessidade, mas não transfere definição de caso ou fórmula específica de outro agravo. |

Fonte adicional: https://portalsinan.saude.gov.br/images/documentos/Calendario/2023.pdf. A página oficial de referência é https://portalsinan.saude.gov.br/calendario-epidemiologico?layout=edit&id=173. Hash e paginação persistidos no inventário; não depender da síntese de buscador como gabarito. A busca sugeriu inicialmente um endereço inexistente; a fonte foi encontrada navegando pelos links oficiais e o conteúdo original foi efetivamente lido.

## Decisão de liberação

Os seis receberam autoria e método de conferência documental por agente em `revisao`, com razões e limites acima. A política de escopo não mudou de operações descritivas para pesquisa causal ou prescrição. Removeram-se bloqueios indevidos que exigiam execução clínica/analítica para validar um alvo de compreensão.

Resultado: **60 alvos liberados no piloto**, distribuídos em **35 treino, 13 desenvolvimento e 12 teste**; quarentena vazia. Perguntas ambíguas e não respondíveis continuam presentes e corretamente rotuladas: dificuldade da pergunta não é pendência de gabarito. O conflito documental SEM_NOT permanece como evidência pendente não utilizada; não foi falsamente resolvido.

## Continuidade do plano

Concluir as quatro partições e relatório a partir do mestre atualizado; preservar a release anterior como histórico, sem sobrescrever trabalho alheio. Aplicar testes de aceite aos 60, conferir reprodução das saídas e revisão independente. O plano de dataset termina com os alvos documentais; export por arquitetura, treinamento, benchmark conclusivo, licença de redistribuição e execução local não estão certificados por esta entrega.

## Verificação concluída

- Release anterior preservada em `release-54-historico/`; nova `release/` gerada pela CLI, sem edição manual das partições. Comparação dos quatro arquivos com partições recalculadas do mestre: igualdade confirmada,35/13/12/0.
- Novos critérios de aceite observados falhando antes das alterações (três falhas: quarentena, promoção e fim do intervalo) e passando depois:45testes de dataset.
- Suíte completa:`uv run pytest -q` →895passaram, dois avisos de depreciação preexistentes,87,01s. Ruff dos módulos/testes do dataset aprovado.
- Revisão independente somente leitura dos seis casos não encontrou achado Important/Critical. A observação de proveniência antiga sobre extrapolação foi esclarecida: nenhuma fórmula específica de outro agravo é transferida para SRAG nestes alvos.
- Escopo mantido: nenhum treinamento, mudança de modelo, alteração em `src/epidemai` ou publicação externa. Sessenta alvos disponíveis para o próximo trabalho de export/experimento, não demonstração de desempenho NLU.
