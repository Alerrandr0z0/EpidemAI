# Dataset analítico para fine-tuning — desenho do piloto

## Objetivo

Construir um piloto documental para treinar a interpretação de perguntas analíticas do EpidemAI e avaliar seu aprendizado sem vazamento. Não treinar modelos nesta entrega, nem escolher antecipadamente uma arquitetura. O piloto valida o contrato de anotação antes da expansão.

## Abordagens

- Gerar perguntas diretamente em BIO ou em mensagens para um modelo específico: simples para uma candidata, mas condiciona o dataset à arquitetura; descartado como formato mestre.
- Gerar grande volume de paráfrases automaticamente: amplia volume, mas pode replicar erros e causar vazamento; não adotado como ponto de partida.
- **Escolhida na conversa:** construir cenários documentados e anotações semânticas comuns, com contexto, evidências e decisões explícitas; exportar formatos específicos posteriormente.

## Recorte e tamanho propostos

Fechar o piloto em **60 unidades de anotação**, conforme redução aprovada pelo usuário em 09-11-2026. Cobrir contagem e filtros; estratificação e ordenação; tempo e comparação; proporções e denominadores; ambiguidades; limites de resposta e escopo. Priorizar habilidades de NLU, não quotas iguais: incluir negação, AND/OR, limites etários e pelo menos cinco conversas com follow-ups. Cada turno supervisionado conta como unidade; conversas permanecem indivisíveis nas partições.

O tamanho de 60 é uma escolha operacional para inspecionar qualidade e realizar experiências iniciais, não estimativa de suficiência para fine-tuning confiável. Não há alegação de representatividade estatística ou de uso real. Só ampliar futuramente conforme os erros e a curva de aprendizado, em nova decisão.

## Fontes e fidelidade

Usar os PDFs locais dos Guias de Vigilância em Saúde, do guia de vigilância integrada de vírus respiratórios e do dicionário SIVEP-Gripe 2019–2025. Registrar edição e página PDF de cada evidência; página impressa, quando identificável, é adicional. Conferir tabelas no documento original: a extração existente em `data/schema_sivep.json` apresenta indícios de desalinhamento.

O dicionário descreve campos possíveis, não garante sua presença ou qualidade na base local. Distinguir: definição documental, disponibilidade no snapshot e suporte atual da aplicação. Não limitar perguntas às regexes ou ao catálogo atual. Correção autorizada após a revisão: `executar` no alvo NLU representa uma solicitação semanticamente determinada, não autorização operacional. Disponibilidade local permanece metadado separado e é condição para execução no snapshot, não requisito universal para treinar a interpretação documental. Alegações de ausência local exigem evidência específica; limites metodológicos e recursos explicitamente excluídos pela pergunta não dependem de provar ausência em um banco local.

Ler os PDFs por seções semanticamente completas, preservando cabeçalhos, notas e tabelas, não por cortes arbitrários de caracteres. Inventariar primeiro sumários e versões; persistir evidências com páginas e voltar ao original para conferir anotações. Tabelas com extração duvidosa exigem inspeção visual. Não carregar todos os PDFs integralmente na janela de contexto nem tratar resumos intermediários como fonte definitiva.

## Unidade de anotação

JSONL mestre com: identificador; família semântica; conversa/turno quando aplicável; pergunta; contexto anterior; categoria; origem documental/sintética; fontes com página e trecho curto; decisão esperada; interpretação semântica; evidências textuais e spans quando aplicáveis; justificativa concisa; estado de revisão.

Decisões: `executar`, `clarificar`, `fora_escopo`, `nao_respondível`. Interpretação explicita escopo, operação/métrica, população, filtros e relações lógicas, eixo temporal, agrupamento, ordenação, limite e definição do denominador quando necessária. Valores ausentes não recebem defaults silenciosos. Contratos estruturais exatos serão definidos no plano de implementação, antes da anotação.

Para clarificação, registrar a informação faltante ou as alternativas e uma pergunta adequada; não forçar uma consulta única. Para recusas, registrar a limitação verificável. Justificativas e citações são metadados de revisão, não alvos de raciocínio interno do modelo.

Não inventar resultados numéricos. O alvo principal é a interpretação e a decisão, não o resultado de uma consulta ou uma resposta clínica. Não incluir dados individuais, identificadores pessoais ou exemplos copiados de pacientes.

## Separação e exports

Atribuir famílias a treino/desenvolvimento/teste antes de produzir variações linguísticas. Paráfrases, exemplos derivados do mesmo cenário e todos os turnos relacionados ficam juntos. No piloto, usar aproximadamente 60/20/20 por famílias; preservar integridade das famílias tem prioridade sobre proporção exata. O teste pequeno serve para testar o processo, não para selecionar uma arquitetura com segurança.

Manter o teste reservado fora dos arquivos de treino; documentar acesso e impedir sua inclusão em prompts e geração de exemplos. Como os autores podem conhecer o piloto, construir um teste final independente antes da comparação conclusiva.

O formato mestre deve permitir exportar intenções/spans, componentes estruturados e pares de entrada/saída estruturada. Não afirmar que BIO representa todas as relações: registrar campos não representáveis e preservar a semântica no mestre. Exports específicos e treinamento ficam fora desta primeira entrega.

## Qualidade e aceite

Validar IDs, referências, tipos, decisões, consistência dos spans, campos obrigatórios e isolamento de famílias. Revisar manualmente correspondência entre cada pergunta, significado anotado e fonte. Automação pode detectar inconsistências estruturais, não provar correção epidemiológica.

Estados de revisão devem distinguir rascunho gerado, conferido documentalmente e adjudicado por especialista. Somente exemplos com conferência documental concluída entram na versão experimental liberada; exemplos com conflito semântico/documental ficam em quarentena. Disponibilidade operacional incerta não reprova sozinha um alvo semântico correto. Sem revisão independente qualificada, rotular o conjunto como documental experimental, nunca como ouro clínico validado.

O contrato corrigido `0.2.0` explicita coortes comum/numerador/denominador, unidade de razão, datas/inclusividade, políticas de valores ausentes/ignorados, histórico bruto e proveniência contextual. As decisões de normalização estão em `data/dataset_analitico/v0/README.md`, política `sivep_nlu_piloto_02`; são políticas deste experimento, não garantias normativas universais. As 30 unidades não são promovidas automaticamente em uma migração.

Entrega: contrato de anotação, inventário de fontes, 60 unidades com sua situação de revisão, partições por família, validação automatizada e ficha do dataset com limitações e condições de uso. A conferência documental feita por agente pode liberar alvos experimentais, sempre com método e autoria explícitos; conflitos restantes permanecem em quarentena. Não apresentar pendentes como prontos nem conferência por agente como adjudicação humana.

## Fora do escopo

Treinamento, seleção de modelos, benchmark conclusivo, perguntas gerais de RAG, política definitiva de privacidade/supressão e mudanças na aplicação. O plano de benchmark de 08-11-2026 continua como contexto; o próximo plano é específico para a construção deste piloto.
