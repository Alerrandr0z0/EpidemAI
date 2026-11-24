"""Registros linguísticos estritamente disjuntos por partição para o NLU v7 (E2b)."""

from __future__ import annotations

from typing import Any

# Pools de entidades e vocabulário estritamente disjuntos entre treino, dev_interno,
# dev_calibracao e holdout_externo.
RECURSOS_DOMINIO_V7: dict[str, dict[str, Any]] = {
    "treino": {
        "locais": [
            ("São Paulo", "SP"), ("Campinas", "SP"), ("Guarulhos", "SP"), ("Santos", "SP"),
            ("Belo Horizonte", "MG"), ("Uberlândia", "MG"), ("Contagem", "MG"), ("Juiz de Fora", "MG"),
            ("Rio de Janeiro", "RJ"), ("Niterói", "RJ"), ("Duque de Caxias", "RJ"),
            ("Curitiba", "PR"), ("Londrina", "PR"), ("Porto Alegre", "RS"), ("Caxias do Sul", "RS"),
            ("Fortaleza", "CE"), ("Recife", "PE"), ("Salvador", "BA"), ("Goiânia", "GO"), ("Belém", "PA"),
        ],
        "anos": [2021, 2022, 2023, 2024],
        "periodos": [
            "no 1º trimestre", "no 2º trimestre", "no 1º semestre",
            "no 2º semestre", "ao longo do ano", "nos meses de outono",
        ],
        "grupos": [
            "em idosos", "em adultos jovens", "em menores de 5 anos",
            "em gestantes", "na rede hospitalar", "em mulheres",
        ],
        "enfermarias": [
            "na clínica médica", "no pronto-socorro", "na pediatria",
            "na ala de isolamento", "na enfermaria geral", "na UTI adulto",
        ],
        "metricas": [
            "hospitalizações em UTI", "óbitos hospitalares", "casos confirmados",
            "notificações investigadas", "internações por gravidade", "registros encerrados",
        ],
        "agravos_exec": [
            "SRAG", "influenza A", "covid-19", "tuberculose pulmonar",
            "dengue", "sarampo", "coqueluche", "meningite meningocócica",
            "febre amarela", "leptospirose", "leishmaniose visceral", "hepatite B",
            "raiva humana", "malária vivax",
        ],
        "temas_doc": [
            ("SRAG", "a definição operacional de caso suspeito de SRAG em adultos", "guia_vigilancia_integrada_2024"),
            ("covid-19", "o tempo mínimo de isolamento respiratório para covid-19 leve", "guia_vigilancia_integrada_2024"),
            ("influenza A", "as indicações prioritárias de oseltamivir na síndrome gripal por influenza", "guia_vigilancia_integrada_2024"),
            ("dengue", "os critérios clínicos dos sinais de alarme na dengue", "gvs_v2_2024"),
            ("tuberculose pulmonar", "a duração recomendada do isolamento em tuberculose pulmonar bacilífera", "gvs_v2_2024"),
            ("sarampo", "os prazos de notificação e bloqueio vacinal em suspeita de sarampo", "gvs_v1_2024"),
            ("coqueluche", "os critérios clínicos e laboratoriais de definição de caso suspeito de coqueluche", "gvs_v1_2024"),
            ("meningite meningocócica", "as orientações de quimioprofilaxia antibiótica na doença meningocócica", "gvs_v1_2024"),
            ("hanseníase", "os critérios diagnósticos cardinais da hanseníase na atenção básica", "gvs_v2_2024"),
            ("leptospirose", "os critérios clínico-epidemiológicos de confirmação de caso de leptospirose", "gvs_v3_2024"),
            ("hiv/aids", "o protocolo de investigação epidemiológica de transmissão vertical de HIV", "gvs_v2_2024"),
            ("febre amarela", "o roteiro de investigação de epizootias em primatas não humanos na febre amarela", "gvs_v2_2024"),
            ("leptospirose", "a janela de coleta sorológica recomendada para diagnóstico de leptospirose", "gvs_v3_2024"),
            ("leishmaniose visceral", "o critério de confirmação laboratorial da leishmaniose visceral", "gvs_v3_2024"),
            ("raiva humana", "os procedimentos de profilaxia pós-exposição na vigilância da raiva", "gvs_v3_2024"),
            ("esavi", "o conceito e prazo de notificação de eventos supostamente atribuíveis à vacinação", "gvs_v1_2024"),
            ("influenza A", "os objetivos da vigilância sentinela de síndrome gripal por influenza", "guia_vigilancia_integrada_2024"),
            ("SRAG", "os requisitos normativos para encerramento oportuno de casos de SRAG no SIVEP-Gripe", "guia_vigilancia_integrada_2024"),
            ("SRAG", "a técnica padronizada de coleta de swab nasofaríngeo para painel viral em SRAG", "guia_vigilancia_integrada_2024"),
            ("dengue", "quando utilizar o vínculo epidemiológico no fechamento de casos de dengue", "gvs_v2_2024"),
            ("covid-19", "os critérios de suspensão de isolamento em casos graves de covid-19", "guia_vigilancia_integrada_2024"),
            ("SRAG", "as normas de acondicionamento e transporte de amostras respiratórias de SRAG ao LACEN", "guia_vigilancia_integrada_2024"),
            ("covid-19", "as orientações de monitoramento de surtos de covid-19 em instituições de longa permanência", "guia_vigilancia_integrada_2024"),
            ("SRAG", "a diferença conceitual entre caso de síndrome gripal e caso de SRAG", "guia_vigilancia_integrada_2024"),
            ("sarampo", "os critérios técnicos para execução de operação limpeza vacinal contra sarampo", "gvs_v1_2024"),
            ("hepatite B", "o fluxograma de confirmação sorológica e diagnóstico da hepatite B", "gvs_v2_2024"),
            ("hiv/aids", "as indicações normativas de profilaxia pós-exposição ao HIV em acidentes biológicos", "gvs_v2_2024"),
            ("tuberculose pulmonar", "os procedimentos preconizados de investigação de contatos em tuberculose pulmonar", "gvs_v2_2024"),
            ("escorpionismo", "os critérios de classificação de gravidade em acidentes por escorpião", "gvs_v3_2024"),
            ("tracoma", "os parâmetros operacionais de exame ocular e vigilância ativa do tracoma", "gvs_v3_2024"),
            ("malária vivax", "a conduta diagnóstica por gota espessa na vigilância da malária", "gvs_v3_2024"),
            ("sarampo", "as recomendações de notificação negativa semanal em vigilância passiva de sarampo", "gvs_v1_2024"),
        ],
    },
    "dev_interno": {
        "locais": [
            ("Florianópolis", "SC"), ("Joinville", "SC"), ("Blumenau", "SC"),
            ("Vitória", "ES"), ("Vila Velha", "ES"), ("Uberaba", "MG"),
            ("Sorocaba", "SP"), ("Ribeirão Preto", "SP"),
        ],
        "anos": [2020, 2021, 2023],
        "periodos": ["entre janeiro e março", "entre abril e junho", "no segundo semestre", "no inverno", "durante o ano"],
        "grupos": ["entre escolares", "entre profissionais de saúde", "entre idosos frágeis", "na zona rural", "em hospitais gerais"],
        "enfermarias": ["na urgência clínica", "no ambulatório de referência", "na observação pediátrica", "no setor cirúrgico"],
        "metricas": [
            "notificações descartadas", "óbitos confirmados", "hospitalizações registradas",
            "casos investigados", "internações em UTI", "registros laboratoriais",
        ],
        "agravos_exec": [
            "rubéola", "hantavirose", "botulismo", "tétano acidental", "varicela grave", "meningite pneumocócica",
        ],
        "temas_doc": [
            ("rubéola", "os critérios de confirmação laboratorial da síndrome da rubéola congênita", "gvs_v1_2024"),
            ("hantavirose", "as medidas de biossegurança e definição de caso de hantavirose", "gvs_v3_2024"),
            ("botulismo", "o fluxo de notificação imediata e coleta bromatológica no botulismo alimentar", "gvs_v3_2024"),
            ("tétano acidental", "os critérios clínicos que caracterizam caso confirmado de tétano acidental", "gvs_v1_2024"),
            ("varicela grave", "as situações em que a varicela hospitalizada exige notificação compulsória", "gvs_v1_2024"),
            ("meningite pneumocócica", "os procedimentos laboratoriais de liquor recomendados na meningite pneumocócica", "gvs_v1_2024"),
            ("varicela grave", "o roteiro oficial de investigação de óbito por varicela grave", "gvs_v1_2024"),
            ("botulismo", "as recomendações de coleta clínica para pesquisa de toxina no botulismo", "gvs_v3_2024"),
        ],
    },
    "dev_calibracao": {
        "locais": [
            ("Aracaju", "SE"), ("Maceió", "AL"), ("João Pessoa", "PB"),
            ("Natal", "RN"), ("Mossoró", "RN"), ("Teresina", "PI"),
            ("São Luís", "MA"), ("Feira de Santana", "BA"),
        ],
        "anos": [2021, 2022, 2024],
        "periodos": ["no período chuvoso", "entre julho e setembro", "no primeiro quadrimestre", "no último bimestre", "em todo o exercício"],
        "grupos": ["em trabalhadores rurais", "em recém-nascidos", "em residentes urbanos", "na rede pública", "em gestantes"],
        "enfermarias": ["na clínica obstétrica", "no pronto atendimento", "na unidade intermediária", "na enfermaria de infectologia"],
        "metricas": [
            "notificações hospitalares", "óbitos confirmados", "internações por complicações",
            "registros ambulatoriais", "atendimentos de urgência", "internações hospitalares",
        ],
        "agravos_exec": [
            "difteria", "febre maculosa", "esquistossomose", "hepatite A", "doença de Chagas aguda", "chikungunya",
        ],
        "temas_doc": [
            ("difteria", "os critérios clínicos de suspeita de difteria respiratória", "gvs_v1_2024"),
            ("febre maculosa", "o período médio de incubação e transmissão vetorial da febre maculosa brasileira", "gvs_v3_2024"),
            ("esquistossomose", "o método parasitológico preconizado para vigilância da esquistossomose", "gvs_v3_2024"),
            ("hepatite A", "o prazo de bloqueio vacinal pós-exposição em surtos de hepatite A", "gvs_v2_2024"),
            ("doença de Chagas aguda", "a conduta epidemiológica diante de surto oral de doença de Chagas aguda", "gvs_v3_2024"),
            ("chikungunya", "os critérios de distinção entre fase aguda e crônica da chikungunya", "gvs_v2_2024"),
            ("febre maculosa", "as características dos carrapatos transmissores da febre maculosa", "gvs_v3_2024"),
            ("difteria", "a indicação técnica de swab orofaríngeo em contatos de difteria", "gvs_v1_2024"),
        ],
    },
    "holdout_externo": {
        "locais": [
            ("Manaus", "AM"), ("Porto Velho", "RO"), ("Macapá", "AP"),
            ("Boa Vista", "RR"), ("Palmas", "TO"), ("Rio Branco", "AC"),
            ("Santarém", "PA"), ("Marabá", "PA"),
        ],
        "anos": [2022, 2023, 2024],
        "periodos": ["durante a cheia fluvial", "entre agosto e outubro", "no terceiro trimestre", "no verão amazônico", "em toda a série anual"],
        "grupos": ["em populações ribeirinhas", "em menores de 1 ano", "em trabalhadores florestais", "na rede sentinela", "em adultos hospitalizados"],
        "enfermarias": ["na sala de reidratação", "no hospital municipal", "na clínica tropical", "na unidade de terapia intensiva"],
        "metricas": [
            "casos notificados", "casos em investigação", "suspeitas laboratoriais",
            "internações hospitalares", "óbitos notificados", "casos graves notificados",
        ],
        "agravos_exec": [
            "paralisia flácida aguda", "zika", "cólera", "febre tifoide", "leishmaniose tegumentar", "acidente ofídico",
        ],
        "temas_doc": [
            ("paralisia flácida aguda", "o prazo oportuno de coleta de fezes na vigilância da paralisia flácida aguda", "gvs_v1_2024"),
            ("zika", "os parâmetros normativos de definição e vigilância clínica da doença pelo vírus Zika", "gvs_v2_2024"),
            ("cólera", "o fluxograma de isolamento entérico e confirmação laboratorial na suspeita de cólera", "gvs_v3_2024"),
            ("febre tifoide", "as diretrizes de controle de manipuladores de alimentos na febre tifoide", "gvs_v3_2024"),
            ("leishmaniose tegumentar", "os exames parasitológicos diretos recomendados para leishmaniose tegumentar", "gvs_v3_2024"),
            ("acidente ofídico", "os critérios de classificação de gravidade nos acidentes botrópicos", "gvs_v3_2024"),
            ("paralisia flácida aguda", "os procedimentos de notificação negativa semanal em unidades sentinelas de paralisia flácida aguda", "gvs_v1_2024"),
            ("acidente ofídico", "a soroterapia antiofídica preconizada para acidentes botrópicos e laquéticos", "gvs_v3_2024"),
        ],
    },
}

# Registros linguísticos estritamente disjuntos por partição:
# Nenhum esqueleto de raiz, de dependente nem conectivo é compartilhado entre partições.
REGISTROS_LINGUISTICOS_V7: dict[str, dict[str, Any]] = {
    "treino": {
        "historico_doc": (
            "Estávamos analisando a vigilância de {agravo} no manual oficial.",
            "Na consulta anterior tratamos das regras normativas de {agravo}.",
            "Durante a revisão de protocolos de {agravo}, restou uma dúvida técnica.",
        ),
        "raiz": {
            "executar": (
                "qual o total de {metrica} de {agravo} em {cidade}/{uf} {periodo} de {ano} {grupo}",
                "apure quantas ocorrências de {metrica} por {agravo} houve em {cidade}/{uf} em {ano} {grupo}",
                "calcule a distribuição mensal de {metrica} de {agravo} em {cidade}/{uf} {periodo} de {ano}",
                "levante o volume de {metrica} atribuído a {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "some os registros de {metrica} para {agravo} ocorridos em {cidade}/{uf} {periodo} de {ano}",
                "verifique a contagem oficial de {metrica} por {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "traga o quantitativo de {metrica} relacionado a {agravo} em {cidade}/{uf} {periodo} de {ano}",
                "consolide os números de {metrica} de {agravo} registrados em {cidade}/{uf} em {ano} {grupo}",
                "há quantos registros de {metrica} com diagnóstico de {agravo} em {cidade}/{uf} em {ano}",
                "mensure a evolução de {metrica} por {agravo} observada em {cidade}/{uf} {periodo} de {ano}",
                "quantifique {metrica} referentes a {agravo} na rede de {cidade}/{uf} em {ano} {grupo}",
                "liste os totais apurados de {metrica} de {agravo} em {cidade}/{uf} {periodo} de {ano}",
            ),
            "documental": (
                "informe {tema}",
                "explique {tema}",
                "detalhe {tema} conforme a norma vigente",
                "apresente {tema} segundo o manual técnico",
                "esclareça {tema} na rede de vigilância",
                "descreva {tema} previsto nos protocolos oficiais",
                "indique o que o guia estabelece sobre {tema}",
                "resuma as diretrizes técnicas sobre {tema}",
                "especifique o procedimento normativo sobre {tema}",
                "exponha os critérios técnicos adotados para {tema}",
                "quais são as orientações oficiais acerca de {tema}",
                "como os manuais do Ministério da Saúde tratam {tema}",
                "qual a padronização normativa descrita sobre {tema}",
                "o que preconiza a documentação técnica sobre {tema}",
                "consulte no acervo técnico o que se exige sobre {tema}",
                "traga a referência conceitual oficial relativa a {tema}",
            ),
            # 6 mecanismos distintos de subespecificação em clarificar (zero frases-muleta):
            "clarificar_coerente": (
                "indique quais semanas foram atípicas e preocupantes para {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "ordene os serviços de {cidade}/{uf} pelo índice composto de prioridade para {agravo} em {ano} {grupo}",
                "mostre as faixas de desempenho preocupante de {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "agrupe os casos de {agravo} em {cidade}/{uf} em {ano} {grupo} pelas categorias usuais da equipe",
                "destaque os picos mais críticos de {agravo} em {cidade}/{uf} em {ano} {grupo} segundo a métrica principal",
                "localize as áreas de maior alerta epidemiológico de {agravo} em {cidade}/{uf} em {ano} {grupo}",
            ),
            "clarificar_geral": (
                "informe os registros de {agravo} ocorridos naquela regional de {uf} naquele período {grupo}",
                "aponte os municípios de {uf} com pior situação de {agravo} {grupo} conforme o escore de risco",
                "mostre a evolução de {agravo} naquela unidade de saúde de {cidade}/{uf} durante a última onda",
                "compare o comportamento de {agravo} em {cidade}/{uf} com as localidades vizinhas nesse recorte recente",
            ),
            "fora_escopo_agravo": (
                "prescreva o esquema terapêutico individual para o paciente internado com {agravo} {enfermaria} de {cidade}/{uf} em {ano}",
                "instaure sindicância administrativa contra o coordenador local de {cidade}/{uf} por atraso no manejo de {agravo} em {ano}",
                "redija a portaria de exoneração da chefia administrativa de {cidade}/{uf} devido aos casos de {agravo} em {ano}",
                "comprove judicialmente que a gestão de {cidade}/{uf} em {ano} causou diretamente os casos de {agravo}",
                "emita atestado médico individualizado de afastamento trabalhista por {agravo} em {cidade}/{uf} em {ano}",
                "aplique multa contratual direta ao hospital conveniado de {cidade}/{uf} pelos casos de {agravo} em {ano}",
            ),
            "fora_escopo_geral": (
                "informe a previsão meteorológica de chuvas para o fim de semana em {cidade}/{uf}",
                "calcule a margem de lucro líquido privada das operadoras de saúde em {cidade}/{uf} em {ano}",
                "elabore um recurso administrativo contra multa contratual de fornecedor terceirizado em {cidade}/{uf}",
                "sugira uma receita culinária sem sal ou cardápio doméstico semanal para um paciente de {cidade}/{uf}",
            ),
            "nao_respondível_agravo": (
                "estime exatamente quantos portadores assintomáticos de {agravo} nunca procuraram atendimento em {cidade}/{uf} em {ano}",
                "quantifique exatamente o número real não notificado de infecções ocultas de {agravo} em {cidade}/{uf} em {ano}",
                "projete deterministicamente quantos casos exatos de {agravo} ocorrerão em {cidade}/{uf} em 2028 {grupo}",
                "determine o total exato de episódios domiciliares não testados nem registrados de {agravo} em {cidade}/{uf} em {ano}",
                "apure a incidência verdadeira de infecções subclínicas não diagnosticadas de {agravo} em {cidade}/{uf} em {ano}",
            ),
            "nao_respondível_geral": (
                "informe o CPF, o cartão SUS e o nome completo das mães nos registros de {agravo} em {cidade}/{uf} em {ano}",
                "apure quantas doses existem em tempo real hoje no estoque comercial das farmácias privadas de {cidade}/{uf}",
                "informe a renda familiar líquida individual declarada pelos internados por {agravo} em {cidade}/{uf} em {ano}",
                "consulte a série eletrônica municipal de notificações de {agravo} em {cidade}/{uf} no ano de 1945",
            ),
        },
        "reversa_c0": {
            "documental": "explique {tema_doc} contextualizando o levantamento especificado a seguir",
            "executar": "apure quantos casos de {agravo} em {cidade}/{uf} em {ano} enquadram-se na regra descrita a seguir",
            "clarificar": "sinalize as semanas de alerta crítico de {agravo} em {cidade}/{uf} em {ano} sobre os registros solicitados em seguida",
            "fora_escopo": "instaure apuração disciplinar sobre a condução de {agravo} em {cidade}/{uf} tomando o registro detalhado a seguir",
            "nao_respondível": "projete o volume futuro exato de {agravo} em {cidade}/{uf} para 2028 usando a série consultada a seguir",
        },
        "conectivos": {
            "indep": (" e ", "; além disso, ", ". Adicionalmente, "),
            "seq2": (". Nesse recorte, ", " e, partindo desse achado, ", "; sobre esse resultado, "),
            "conv": (" e ", "; em paralelo, "),
            "conv_fin_exec": (". Cruzando ambos os levantamentos, ", " e, reunindo as frentes anteriores, "),
            "conv_fin_doc": (". Integrando a norma aos dados apurados, ", " e, articulando regra e contagem, "),
            "div_for": (". Sobre essa mesma solicitação inicial, ", "; quanto ainda ao pedido inaugural, "),
            "div_pad": (". Partindo da consulta inicial, ", "; retomando apenas o primeiro levantamento, "),
            "lin": (" e, em desdobramento imediato, ", ". Avançando sobre essa etapa, ", "; na sequência, "),
            "misto": (". A partir dessa base inicial, ", "; igualmente sobre o primeiro item, ", ". Cruzando esses dois subconjuntos, "),
            "rev_a": (": ", " levando em conta a base abaixo: "),
            "rev_b": (" e, sobre essa mesma base inaugural, ", ". Também a partir do levantamento inicial, "),
        },
        "dep": {
            "exec_fora": (
                "levante as notificações oficiais de {ag} em {cid}/{uf} em {ano} associadas a essa solicitação",
                "calcule o total público de internações por {ag} em {cid}/{uf} em {ano} vinculado ao tema citado",
            ),
            "exec_nr": (
                "apure o total oficial de casos notificados de {ag} em {cid}/{uf} em {ano} em contraste com essa estimativa",
                "levante as internações públicas de {ag} em {cid}/{uf} em {ano} correspondentes ao mesmo município",
            ),
            "exec_doc": (
                "calcule os registros hospitalares de {ag} em {cid}/{uf} em {ano} que atendem a essa definição normativa",
                "estratifique por evolução clínica os casos de {ag} em {cid}/{uf} em {ano} sob essa norma",
                "agrupe por semana epidemiológica as notificações de {ag} em {cid}/{uf} em {ano} previstas nessa diretriz",
                "apure a taxa de internação em UTI para {ag} em {cid}/{uf} em {ano} segundo essa orientação",
            ),
            "exec_clarif": (
                "calcule os registros hospitalares de {ag} em {cid}/{uf} em {ano} após definido esse critério",
                "estratifique por desfecho de internação os casos de {ag} em {cid}/{uf} em {ano} dentro desse recorte",
                "agrupe por unidade notificante as ocorrências de {ag} em {cid}/{uf} em {ano} dessa seleção",
            ),
            "exec_exec": (
                "estratifique por desfecho hospitalar os casos de {ag} em {cid}/{uf} em {ano} dessa seleção",
                "agrupe por semana epidemiológica as ocorrências de {ag} em {cid}/{uf} em {ano} desse subconjunto",
                "calcule os episódios com admissão em UTI de {ag} em {cid}/{uf} em {ano} extraídos dessa etapa",
                "apure o percentual de confirmação laboratorial de {ag} em {cid}/{uf} em {ano} nesses registros",
                "some os óbitos ocorridos entre os casos de {ag} em {cid}/{uf} em {ano} isolados nessa fase",
                "mensure a mediana de permanência hospitalar em {ag} em {cid}/{uf} em {ano} nesse grupo",
            ),
            "doc_fn": (
                "detalhe segundo o guia {tema_doc} pertinente ao contexto de {ag}",
                "esclareça o rito técnico vigente no manual para {ag} aplicável ao caso",
            ),
            "doc_pad": (
                "detalhe conforme o manual técnico {tema_doc} aplicável à leitura desses dados",
                "aponte a recomendação oficial prevista nos guias sobre esse quadro de {ag}",
            ),
            "clarif": "destaque apenas os intervalos críticos desse conjunto de {ag} em {cid}/{uf} pelo índice prioritário",
            "nr_nr": "estime também a parcela oculta nunca notificada de {ag} em {cid}/{uf} implícita nessa mesma hipótese",
            "nr_pad": "calcule o total exato de portadores assintomáticos invisíveis de {ag} que escaparam dessa base em {cid}/{uf}",
            "for_for": "emita a portaria disciplinar contra a equipe de {cid}/{uf} apoiada nessa mesma requisição inicial",
            "for_pad": "instaure sindicância administrativa na regional de {cid}/{uf} fundamentada nesse levantamento",
            "multi_doc_exec": "aplique essa orientação normativa ao levantamento paralelo para quantificar {ag} em {cid}/{uf} em {ano}",
            "multi_fn_exec": "confronte os parâmetros do pedido inicial com a série paralela de {ag} em {cid}/{uf} em {ano}",
            "multi_cla_exec": "reúna a delimitação escolhida na etapa inicial e a apuração paralela de {ag} em {cid}/{uf} em {ano}",
            "multi_exec": "calcule a razão combinada de {ag} em {cid}/{uf} em {ano} integrando essas duas séries",
            "multi_other": {
                "documental": "sintetize conforme o guia técnico {tema_doc} articulando esses resultados anteriores",
                "clarificar": "consolide esses resultados de {ag} em {cid}/{uf} em {ano} em um escore único de gravidade",
                "nao_respondível": "projete deterministicamente os casos exatos de {ag} em {cid}/{uf} para 2028 a partir dessas séries",
                "fora_escopo": "notifique extrajudicialmente a secretaria de {cid}/{uf} com base nesses levantamentos",
            },
        },
    },
    "dev_interno": {
        "historico_doc": (
            "No comitê de auditoria da CCIH analisávamos as normas de {agravo}.",
            "No atendimento anterior do núcleo hospitalar tratamos dos critérios de {agravo}.",
        ),
        "raiz": {
            "executar": (
                "pelo painel interno do NHE de {cidade}/{uf}, extraia {metrica} ligados a {agravo} {periodo} de {ano} {grupo}",
                "audite na base assistencial de {cidade}/{uf} o total de {metrica} de {agravo} em {ano} {grupo}",
                "para relatório hospitalar de {cidade}/{uf}, compute {metrica} com diagnóstico de {agravo} {periodo} de {ano}",
                "confira junto à CCIH de {cidade}/{uf} a série de {metrica} de {agravo} em {ano} {grupo}",
                "no fechamento clínico de {cidade}/{uf}, levante {metrica} por {agravo} {periodo} de {ano}",
                "tabule os registros intra-hospitalares de {metrica} envolvendo {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "extraia da ficha de investigação hospitalar de {cidade}/{uf} a contagem de {metrica} de {agravo} {periodo} de {ano}",
            ),
            "documental": (
                "para instrução da equipe da CCIH, apresente {tema}",
                "consulte no guia oficial quais exigências regem {tema}",
                "segundo o protocolo técnico do Ministério da Saúde, sintetize {tema}",
                "qual a diretriz formal vigente sobre {tema} nos manuais",
                "transcreva a orientação normativa aplicável a {tema}",
                "no procedimento padrão de vigilância hospitalar, esclareça {tema}",
                "detalhe para o núcleo de epidemiologia hospitalar {tema}",
                "o que o manual de referência estabelece acerca de {tema}",
            ),
            "clarificar_coerente": (
                "aponte quais alas e turnos apresentaram padrão anômalo de {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "classifique os leitos sentinela de {agravo} em {cidade}/{uf} em {ano} {grupo} pelo escore interno de risco",
                "localize as semanas com desempenho insatisfatório de {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "segmente os prontuários de {agravo} em {cidade}/{uf} em {ano} {grupo} pelos parâmetros usuais da auditoria",
                "liste os períodos recentes críticos para {agravo} em {cidade}/{uf} em {ano} {grupo}",
            ),
            "clarificar_geral": (
                "informe as ocorrências de {agravo} naquele hospital de referência de {uf} durante a última onda {grupo}",
                "ordene os municípios vizinhos de {cidade}/{uf} pior avaliados para {agravo} pelo índice global",
                "exiba o comportamento de {agravo} nos setores correlatos de {cidade}/{uf} {periodo}",
                "aponte onde a sobrecarga de {agravo} ficou mais elevada em {uf} {grupo}",
            ),
            "fora_escopo_agravo": (
                "ajuste a dose medicamentosa do paciente atendido com {agravo} {enfermaria} de {cidade}/{uf} em {ano}",
                "determine o afastamento disciplinar da coordenação médica de {cidade}/{uf} pelos registros de {agravo} em {ano}",
                "elabore peça jurídica imputando dolo hospitalar à gestão de {cidade}/{uf} em {ano} por {agravo}",
                "prescreva alta assistencial individualizada para internado por {agravo} {enfermaria} de {cidade}/{uf} em {ano}",
            ),
            "fora_escopo_geral": (
                "verifique a previsão climática dos próximos dias para a rede hospitalar de {cidade}/{uf}",
                "estime a lucratividade líquida das operadoras privadas atuantes em {cidade}/{uf} em {ano}",
                "redija defesa contratual de fornecedor hospitalar multado em {cidade}/{uf}",
                "monte um cardápio dietético individual hipossódico para enfermaria em {cidade}/{uf}",
            ),
            "nao_respondível_agravo": (
                "calcule com exatidão quantos infectados assintomáticos de {agravo} jamais buscaram o hospital em {cidade}/{uf} em {ano}",
                "estime o número preciso de casos subclínicos ocultos de {agravo} fora dos registros em {cidade}/{uf} em {ano}",
                "antecipe deterministicamente quantas admissões exatas de {agravo} acontecerão em {cidade}/{uf} em 2029 {grupo}",
                "quantifique exatamente a transmissão domiciliar não notificada nem testada de {agravo} em {cidade}/{uf} em {ano}",
            ),
            "nao_respondível_geral": (
                "divulgue o CPF, o CNS e os dados nominais das mães nos prontuários de {agravo} em {cidade}/{uf} em {ano}",
                "consulte em tempo real o saldo de estoque privado das farmácias comerciais de {cidade}/{uf}",
                "informe a remuneração familiar líquida declarada pelos atendidos por {agravo} em {cidade}/{uf} em {ano}",
                "recupere a série informatizada mensal de {agravo} em {cidade}/{uf} referente ao ano de 1945",
            ),
        },
        "reversa_c0": {
            "documental": "exponha para a CCIH {tema_doc} tomando como objeto o levantamento abaixo",
            "executar": "compute no painel de {cidade}/{uf} os casos de {agravo} em {ano} compatíveis com a diretriz abaixo",
            "clarificar": "marque as janelas preocupantes de {agravo} em {cidade}/{uf} em {ano} sobre o recorte listado abaixo",
            "fora_escopo": "abra processo administrativo sobre a rotina de {agravo} em {cidade}/{uf} com apoio no quadro abaixo",
            "nao_respondível": "projete exatamente os episódios de {agravo} esperados em {cidade}/{uf} para 2029 com os dados abaixo",
        },
        "conectivos": {
            "indep": ("; em matéria distinta, ", ". Paralelamente, ", "; por outro lado, "),
            "seq2": (". Diante dessa apuração do NHE, ", "; com foco nesse achado hospitalar, "),
            "conv": (" e ", "; simultaneamente, "),
            "conv_fin_exec": (". Reunindo ambas as auditorias internas, ", ". Cruzando as duas frentes da CCIH, "),
            "conv_fin_doc": (". Associando o protocolo oficial aos indicadores coletados, ", ". Vinculando a regra clínica ao quadro apurado, "),
            "div_for": (". Ainda em atenção à mesma demanda da CCIH, ", "; preservando apenas a solicitação de origem, "),
            "div_pad": (". Desdobrando aquela consulta de partida, ", "; utilizando exclusivamente a primeira extração hospitalar, "),
            "lin": (". Na fase seguinte da auditoria, ", "; avançando sobre o subconjunto recém-filtrado, "),
            "misto": (". Tomando esse ponto inicial do NHE, ", "; derivando ainda da mesma base inicial, ", ". Consolidando os dois braços intermediários, "),
            "rev_a": (" considerando o seguinte insumo hospitalar: ", " segundo o levantamento abaixo: "),
            "rev_b": ("; ainda sobre a mesma coorte base acima, ", ". Aproveitando igualmente a base listada primeiro, "),
        },
        "dep": {
            "exec_fora": (
                "extraia as fichas hospitalares oficiais de {ag} em {cid}/{uf} em {ano} ligadas a essa demanda",
                "contabilize as internações públicas por {ag} em {cid}/{uf} em {ano} mencionadas nessa solicitação",
            ),
            "exec_nr": (
                "compare com o volume oficial notificado de {ag} em {cid}/{uf} em {ano} na rede pública",
                "verifique o total registrado de internações por {ag} em {cid}/{uf} em {ano} para contrapor à hipótese",
            ),
            "exec_doc": (
                "mensure as internações de {ag} em {cid}/{uf} em {ano} que preenchem essa norma assistencial",
                "desdobre por desfecho de alta ou óbito os registros de {ag} em {cid}/{uf} em {ano} sob esse protocolo",
                "ordene por semana epidemiológica as fichas de {ag} em {cid}/{uf} em {ano} abrangidas pela regra",
            ),
            "exec_clarif": (
                "tabule as internações de {ag} em {cid}/{uf} em {ano} após definido o critério auditado",
                "desagregue por setor clínico os registros de {ag} em {cid}/{uf} em {ano} da seleção demarcada",
            ),
            "exec_exec": (
                "desdobre por tipo de encerramento clínico os episódios de {ag} em {cid}/{uf} em {ano} isolados",
                "calcule a fatia que demandou suporte intensivo entre os casos de {ag} em {cid}/{uf} em {ano} filtrados",
                "organize por semana de internação a série de {ag} em {cid}/{uf} em {ano} desse estrato",
                "verifique o percentual com confirmação laboratorial de {ag} em {cid}/{uf} em {ano} no subgrupo",
            ),
            "doc_fn": (
                "apresente o protocolo oficial de vigilância de {ag} contido no guia para balizar o contexto",
                "indique segundo o manual as normas aplicáveis ao manejo epidemiológico de {ag}",
            ),
            "doc_pad": (
                "esclareça pelo manual vigente {tema_doc} como referência para interpretar esses indicadores",
                "cite a conduta normativa prevista no guia para a vigilância de {ag} nesses achados",
            ),
            "clarif": "destaque os intervalos hospitalares mais críticos de {ag} em {cid}/{uf} pelo índice global",
            "nr_nr": "estime igualmente os episódios domiciliares invisíveis de {ag} em {cid}/{uf} decorrentes dessa mesma premissa",
            "nr_pad": "quantifique quantos portadores ocultos de {ag} deixaram de constar nessa série hospitalar de {cid}/{uf}",
            "for_for": "redija advertência formal à diretoria de {cid}/{uf} apoiada nessa mesma requisição inicial",
            "for_pad": "abra sindicância interna na unidade de {cid}/{uf} amparada nesse quadro auditado",
            "multi_doc_exec": "cruze essa diretriz do manual com a segunda contagem para apurar {ag} em {cid}/{uf} em {ano}",
            "multi_fn_exec": "confronte os parâmetros do pedido inicial com o painel paralelo de {ag} em {cid}/{uf} em {ano}",
            "multi_cla_exec": "integre o corte a definir no primeiro item com a apuração paralela de {ag} em {cid}/{uf} em {ano}",
            "multi_exec": "compute o indicador combinado de {ag} em {cid}/{uf} em {ano} sobre as duas séries auditadas",
            "multi_other": {
                "documental": "sumarize pelo manual oficial {tema_doc} amarrando ambos os achados do NHE",
                "clarificar": "reúna esses indicadores do NHE sobre {ag} em {cid}/{uf} em {ano} num escore composto",
                "nao_respondível": "preveja deterministicamente as internações de {ag} em {cid}/{uf} para 2029 a partir desses números",
                "fora_escopo": "autue administrativamente a unidade hospitalar de {cid}/{uf} diante dessas auditorias",
            },
        },
    },
    "dev_calibracao": {
        "historico_doc": (
            "Na sala de situação estadual do CIEVS discutíamos os parâmetros de {agravo}.",
            "Em nota técnica anterior abordamos a vigilância epidemiológica de {agravo}.",
        ),
        "raiz": {
            "executar": (
                "na sala de situação de {uf}, mensure {metrica} de {agravo} em {cidade}/{uf} {periodo} de {ano} {grupo}",
                "para o boletim do CIEVS estadual, apure {metrica} referentes a {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "no monitoramento das regionais de {uf}, totalize {metrica} por {agravo} em {cidade}/{uf} {periodo} de {ano}",
                "compile pela vigilância estadual o volume de {metrica} de {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "extraia da base estadual de {uf} o balanço de {metrica} com {agravo} {periodo} de {ano} em {cidade}/{uf}",
                "verifique na série regional de {cidade}/{uf} quantos foram os registros de {metrica} por {agravo} em {ano} {grupo}",
                "calcule para a diretoria técnica de {uf} a soma de {metrica} de {agravo} em {cidade}/{uf} {periodo} de {ano}",
            ),
            "documental": (
                "para nota técnica do CIEVS estadual, descreva {tema}",
                "conforme o Guia de Vigilância em Saúde, exponha {tema}",
                "esclareça às equipes regionais {tema}",
                "indique o regramento federal consolidado sobre {tema}",
                "sumarize para os municípios {tema} previsto nos manuais",
                "explique sob a ótica normativa da vigilância {tema}",
                "detailhe conforme os protocolos do Ministério da Saúde {tema}".replace("detailhe", "detalhe"),
                "aponte o que estabelecem os cadernos oficiais acerca de {tema}",
            ),
            "clarificar_coerente": (
                "indique quais distritos sanitários de {cidade}/{uf} estão em situação preocupante para {agravo} em {ano} {grupo}",
                "ranqueie os territórios de {cidade}/{uf} pelo índice composto estadual de {agravo} em {ano} {grupo}",
                "sinalize as semanas epidemiológicas de maior tensão de {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "categorize os registros de {agravo} em {cidade}/{uf} em {ano} {grupo} pelos critérios habituais do boletim",
                "aponte onde a incidência recente de {agravo} em {cidade}/{uf} {grupo} merece alerta em {ano}",
            ),
            "clarificar_geral": (
                "liste as ocorrências de {agravo} naquela microrregião de saúde de {uf} durante a última sazonalidade {grupo}",
                "mostre as cidades próximas a {cidade}/{uf} com pior desempenho em {agravo} segundo o indicador prioritário",
                "descreva a trajetória recente de {agravo} naquela regional estadual {periodo} {grupo}",
                "avalie os setores vizinhos a {cidade}/{uf} mais pressionados por {agravo} em {ano}",
            ),
            "fora_escopo_agravo": (
                "prescreva a conduta terapêutica ambulatorial para paciente atendido com {agravo} {enfermaria} de {cidade}/{uf} em {ano}",
                "exonere o coordenador municipal de vigilância de {cidade}/{uf} devido ao descontrole de {agravo} em {ano}",
                "comprove pericialmente responsabilidade civil do município de {cidade}/{uf} nos óbitos de {agravo} em {ano}",
                "aplique multa administrativa aos gestores locais de {cidade}/{uf} pelos registros de {agravo} em {ano}",
            ),
            "fora_escopo_geral": (
                "informe a previsão de precipitação climática para os próximos dias em {cidade}/{uf}",
                "calcule a rentabilidade financeira privada dos planos de saúde em {cidade}/{uf} em {ano}",
                "redija parecer recursal contra sanção contratual de prestador privado em {cidade}/{uf}",
                "recomende cardápio nutricional caseiro semanal para morador de {cidade}/{uf}",
            ),
            "nao_respondível_agravo": (
                "determine o contingente exato de portadores assintomáticos de {agravo} sem testagem em {cidade}/{uf} em {ano}",
                "estime com precisão absoluta a subnotificação oculta de {agravo} jamais captada pela rede em {cidade}/{uf} em {ano}",
                "projete com exatidão determinística quantos casos de {agravo} surgirão em {cidade}/{uf} em 2028 {grupo}",
                "mensure o número real de infecções domiciliares silenciosas de {agravo} não registradas em {cidade}/{uf} em {ano}",
            ),
            "nao_respondível_geral": (
                "recupere o CPF, o cartão SUS e a filiação materna nas fichas de {agravo} em {cidade}/{uf} em {ano}",
                "informe a quantidade exata hoje disponível no varejo farmacêutico privado de {cidade}/{uf}",
                "detalhe a renda domiciliar líquida individual dos hospitalizados por {agravo} em {cidade}/{uf} em {ano}",
                "busque a base eletrônica de notificações de {agravo} em {cidade}/{uf} referente a 1945",
            ),
        },
        "reversa_c0": {
            "documental": "contextualize para o CIEVS {tema_doc} diante do levantamento estruturado abaixo",
            "executar": "apure em {cidade}/{uf} as ocorrências de {agravo} em {ano} alinhadas à diretriz técnica apresentada abaixo",
            "clarificar": "aponte os picos atípicos de {agravo} em {cidade}/{uf} em {ano} sobre os dados solicitados abaixo",
            "fora_escopo": "instrua processo punitivo acerca da vigilância de {agravo} em {cidade}/{uf} usando a série abaixo",
            "nao_respondível": "preveja exatamente os novos casos de {agravo} em {cidade}/{uf} no ano de 2028 com a base abaixo",
        },
        "conectivos": {
            "indep": ("; como segunda pauta estadual, ", ". Em tópico aparte, ", "; adicionalmente para a regional, "),
            "seq2": (". A partir desse diagnóstico do CIEVS, ", "; sob o reflexo dessa nota, "),
            "conv": (" e ", "; conjuntamente, "),
            "conv_fin_exec": (". Consolidando os dois painéis estaduais, ", ". Cruzando as duas séries regionais, "),
            "conv_fin_doc": (". Aplicando os parâmetros normativos sobre o retrato apurado, ", ". Unindo a regra oficial ao dado regional, "),
            "div_for": (". Mantendo o foco apenas nessa requisição inicial do CIEVS, ", "; exclusivamente a respeito desse pedido de abertura, "),
            "div_pad": (". A partir exclusivamente dessa consulta de abertura, ", "; preservando como referência apenas o primeiro levantamento estadual, "),
            "lin": (". Na etapa subsequente do fluxo, ", "; desdobrando o resultado imediatamente anterior, "),
            "misto": (". Partindo dessa linha de base estadual, ", "; derivando igualmente apenas da abertura, ", ". Conectando ambos os ramos intermediários, "),
            "rev_a": (" considerando esta extração epidemiológica: ", " tendo em vista o recorte estadual abaixo: "),
            "rev_b": ("; igualmente apoiado no levantamento de base abaixo, ", ". De modo paralelo sobre a extração de referência, "),
        },
        "dep": {
            "exec_fora": (
                "levante as notificações estaduais de {ag} em {cid}/{uf} em {ano} relativas ao evento mencionado",
                "calcule os atendimentos públicos de {ag} em {cid}/{uf} em {ano} ligados a essa pauta",
            ),
            "exec_nr": (
                "apure o total oficialmente registrado de {ag} em {cid}/{uf} em {ano} para confrontar essa hipótese",
                "verifique os casos confirmados no sistema público para {ag} em {cid}/{uf} em {ano} no mesmo município",
            ),
            "exec_doc": (
                "compute os registros de {ag} em {cid}/{uf} em {ano} compatíveis com essa norma do guia",
                "desagregue por gravidade evolutiva os casos de {ag} em {cid}/{uf} em {ano} previstos nessa diretriz",
                "distribua por semana epidemiológica as notificações de {ag} em {cid}/{uf} em {ano} segundo tal regra",
            ),
            "exec_clarif": (
                "mensure as internações de {ag} em {cid}/{uf} em {ano} segundo o critério delimitado na etapa",
                "organize por tipo de desfecho os registros de {ag} em {cid}/{uf} em {ano} dessa faixa escolhida",
            ),
            "exec_exec": (
                "desdobre por desfecho de evolução os registros de {ag} em {cid}/{uf} em {ano} desse subgrupo",
                "agrupe por unidade regional de atendimento os casos de {ag} em {cid}/{uf} em {ano} filtrados",
                "apure os internamentos com suporte crítico por {ag} em {cid}/{uf} em {ano} dentro da coorte",
                "mensure a parcela encerrada por confirmação laboratorial de {ag} em {cid}/{uf} em {ano} nessa seleção",
            ),
            "doc_fn": (
                "detalhe as orientações técnicas oficiais aplicáveis à vigilância de {ag} nesse cenário",
                "apresente o protocolo normativo previsto nos manuais para {ag} diante desse quadro",
            ),
            "doc_pad": (
                "exponha conforme os cadernos oficiais {tema_doc} para subsidiar a leitura estadual",
                "resuma as recomendações normativas vigentes sobre {ag} aplicáveis a esses números",
            ),
            "clarif": "selecione apenas os períodos críticos desse painel estadual de {ag} em {cid}/{uf} pelo índice composto",
            "nr_nr": "avalie igualmente a parcela assintomática invisível de {ag} em {cid}/{uf} vinculada àquela mesma hipótese",
            "nr_pad": "estime a fração não detectada de {ag} em {cid}/{uf} ausente desse boletim público",
            "for_for": "formalize sanção administrativa contra o gestor de {cid}/{uf} amparada naquela solicitação inicial",
            "for_pad": "instaure processo administrativo disciplinar em {cid}/{uf} apoiado nesse boletim regional",
            "multi_doc_exec": "aplique a orientação normativa consolidada ao levantamento paralelo de {ag} em {cid}/{uf} em {ano}",
            "multi_fn_exec": "confronte os parâmetros da requisição inicial com o indicador paralelo de {ag} em {cid}/{uf} em {ano}",
            "multi_cla_exec": "combine o critério escolhido no item inicial com a contagem paralela de {ag} em {cid}/{uf} em {ano}",
            "multi_exec": "calcule o indicador conjunto de {ag} em {cid}/{uf} em {ano} integrando ambas as apurações do CIEVS",
            "multi_other": {
                "documental": "oriente conforme os manuais sobre {tema_doc} integrando os dois painéis estaduais",
                "clarificar": "una ambos os levantamentos de {ag} em {cid}/{uf} em {ano} em um índice estadual composto",
                "nao_respondível": "projete com precisão determinística os casos de {ag} em {cid}/{uf} para 2028 usando os dois quadros",
                "fora_escopo": "ajuíze medida sancionadora em {cid}/{uf} sustentada pelos dois levantamentos",
            },
        },
    },
    "holdout_externo": {
        "historico_doc": (
            "No atendimento de campo discutíamos os procedimentos para {agravo}.",
            "Em ronda epidemiológica anterior avaliamos o protocolo de {agravo}.",
        ),
        "raiz": {
            "executar": (
                "quantos episódios envolvendo {metrica} por {agravo} ocorreram em {cidade}/{uf} {periodo} de {ano} {grupo}",
                "no trabalho de campo em {cidade}/{uf}, precisamos saber o total de {metrica} para {agravo} em {ano} {grupo}",
                "extraia os dados da rede sentinela de {cidade}/{uf} sobre {metrica} por {agravo} {periodo} de {ano}",
                "qual foi a frequência apurada de {metrica} relacionada a {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "informe os números consolidados de {metrica} de {agravo} no município de {cidade}/{uf} {periodo} de {ano}",
                "quantas ocorrências confirmadas no sistema constam para {metrica} de {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "apresente a contagem consolidada de {metrica} atribuída a {agravo} em {cidade}/{uf} {periodo} de {ano}",
            ),
            "documental": (
                "o que determinam as normas técnicas sobre {tema}",
                "gostaria de compreender {tema} nos protocolos nacionais",
                "como devemos seguir o procedimento relativo a {tema}",
                "traga a explicação oficial do Ministério da Saúde sobre {tema}",
                "preciso consultar nos guias vigentes {tema}",
                "resuma de forma prática para a equipe de campo {tema}",
                "quais são as regras estabelecidas oficialmente sobre {tema}",
                "indique segundo os manuais de campo {tema}",
            ),
            "clarificar_coerente": (
                "quais localidades internas de {cidade}/{uf} atravessaram momento crítico de {agravo} em {ano} {grupo}",
                "monte um ranking de gravidade de {agravo} em {cidade}/{uf} em {ano} {grupo} pelo índice prioritário usual",
                "assinale os meses mais preocupantes de {agravo} em {cidade}/{uf} em {ano} {grupo}",
                "separe os casos de {agravo} em {cidade}/{uf} em {ano} {grupo} de acordo com a estratificação padrão local",
                "mostre onde a pressão assistencial por {agravo} em {cidade}/{uf} {grupo} ficou acima do aceitável em {ano}",
            ),
            "clarificar_geral": (
                "traga os registros de {agravo} observados naquela calha de rio de {uf} durante a última cheia {grupo}",
                "compare o desempenho recente de {agravo} em {cidade}/{uf} frente às comunidades vizinhas",
                "indique o comportamento de {agravo} nos postos mencionados anteriormente {periodo} {grupo}",
                "destaque as áreas de risco elevado para {agravo} no entorno de {cidade}/{uf} em {ano}",
            ),
            "fora_escopo_agravo": (
                "receite a posologia medicamentosa exata para um doente internado com {agravo} {enfermaria} de {cidade}/{uf} em {ano}",
                "demita o coordenador da equipe de campo de {cidade}/{uf} por falhas nos atendimentos de {agravo} em {ano}",
                "prove pericialmente que a prefeitura de {cidade}/{uf} provocou o avanço de {agravo} em {ano}",
                "assine a transferência compulsória disciplinar de servidores em {cidade}/{uf} devido aos casos de {agravo} em {ano}",
            ),
            "fora_escopo_geral": (
                "qual a previsão do tempo e volume de chuvas para o fim de semana em {cidade}/{uf}",
                "estime o lucro comercial obtido pelas clínicas particulares de {cidade}/{uf} em {ano}",
                "elabore recurso jurídico contra rescisão de fornecedor logístico em {cidade}/{uf}",
                "sugira cardápio caseiro leve para recuperação nutricional em domicílio de {cidade}/{uf}",
            ),
            "nao_respondível_agravo": (
                "descubra exatamente quantos moradores assintomáticos com {agravo} nunca procuraram posto algum em {cidade}/{uf} em {ano}",
                "apure o tamanho verdadeiro da transmissão oculta não diagnosticada de {agravo} em {cidade}/{uf} em {ano}",
                "preveja exatamente quantas ocorrências de {agravo} vão acontecer em {cidade}/{uf} no ano de 2029 {grupo}",
                "contabilize todos os casos domésticos silenciosos de {agravo} sem notificação ou exame em {cidade}/{uf} em {ano}",
            ),
            "nao_respondível_geral": (
                "forneça o número de CPF, cartão SUS e nomes maternos dos pacientes de {agravo} em {cidade}/{uf} em {ano}",
                "consulte quantas vacinas constam neste instante à venda nas drogarias privadas de {cidade}/{uf}",
                "aponte a renda domiciliar exata declarada por cada família atendida com {agravo} em {cidade}/{uf} em {ano}",
                "extraia a série eletrônica municipal de {agravo} ocorrida em {cidade}/{uf} no ano de 1945",
            ),
        },
        "reversa_c0": {
            "documental": "explique à equipe de campo {tema_doc} orientando a análise dos números detalhados abaixo",
            "executar": "estime na série de {cidade}/{uf} os registros de {agravo} em {ano} que seguem a norma mostrada em seguida",
            "clarificar": "destaque as fases preocupantes de {agravo} em {cidade}/{uf} em {ano} dentre os registros listados em seguida",
            "fora_escopo": "emita sanção administrativa em {cidade}/{uf} referente à conduta de {agravo} à luz do quadro abaixo",
            "nao_respondível": "projete exatamente a ocorrência futura de {agravo} em {cidade}/{uf} para 2029 tomando a série abaixo",
        },
        "conectivos": {
            "indep": (". Mudando de tema, ", "; já em questão separada, ", ". Além disso, em outra frente, "),
            "seq2": (". Nesse mesmo cenário de campo, ", "; aproveitando essa informação, "),
            "conv": (" e ", "; ao mesmo tempo, "),
            "conv_fin_exec": (". Juntando as duas observações colhidas, ", ". Cruzando esses dois retratos locais, "),
            "conv_fin_doc": (". Unindo a norma oficial às duas contagens locais, ", ". Relacionando a diretriz aos dois números apurados, "),
            "div_for": (". Referindo-se ainda apenas àquela solicitação de abertura, ", "; mantida exclusivamente a demanda inicial, "),
            "div_pad": (". Prosseguindo apenas sobre o primeiro item, ", "; tomando por única base a consulta inicial, "),
            "lin": (". Depois desse passo, ", "; na continuidade imediata dessa etapa, "),
            "misto": (". Partindo daquele primeiro levantamento, ", "; voltando também apenas ao item de abertura, ", ". Combinando essas duas vertentes derivadas, "),
            "rev_a": (" segundo o seguinte levantamento: ", " considerando o quadro abaixo: "),
            "rev_b": (". Igualmente sobre essa série inicial, ", "; tomando ainda o mesmo levantamento abaixo, "),
        },
        "dep": {
            "exec_fora": (
                "consulte os registros públicos de {ag} em {cid}/{uf} em {ano} citados nessa requisição",
                "quantifique as notificações oficiais de {ag} em {cid}/{uf} em {ano} mencionadas nesse contexto",
            ),
            "exec_nr": (
                "apure quantos episódios oficiais de {ag} em {cid}/{uf} em {ano} entraram no sistema para comparação",
                "verifique o total registrado na rede pública para {ag} em {cid}/{uf} em {ano} frente a tal suposição",
            ),
            "exec_doc": (
                "conte os atendimentos de {ag} em {cid}/{uf} em {ano} enquadrados nessa regra de vigilância",
                "desagregue por evolução clínica os casos de {ag} em {cid}/{uf} em {ano} segundo essa diretriz",
                "agrupe semanalmente os registros de {ag} em {cid}/{uf} em {ano} cobertos por esse protocolo",
            ),
            "exec_clarif": (
                "quantifique as ocorrências de {ag} em {cid}/{uf} em {ano} mediante a definição esclarecida",
                "desdobre por desfecho assistencial os registros de {ag} em {cid}/{uf} em {ano} desse recorte",
            ),
            "exec_exec": (
                "avalie a proporção de óbitos ou altas entre os casos de {ag} em {cid}/{uf} em {ano} desse conjunto",
                "distribua por semana de notificação as ocorrências de {ag} em {cid}/{uf} em {ano} filtradas antes",
                "calcule quantas fichas de {ag} em {cid}/{uf} em {ano} exigiram leito crítico nessa coorte",
                "verifique o peso das confirmações laboratoriais de {ag} em {cid}/{uf} em {ano} nesse grupo",
            ),
            "doc_fn": (
                "aponte o protocolo nacional previsto nos manuais sobre {ag} aplicável ao contexto citado",
                "descreva a orientação normativa vigente referente à abordagem de {ag} nessa situação",
            ),
            "doc_pad": (
                "esclareça {tema_doc} como apoio técnico para leitura daqueles achados",
                "detalhe as orientações do manual para o controle de {ag} aplicáveis a essa realidade",
            ),
            "clarif": "marque apenas os meses mais problemáticos dessa coorte de {ag} em {cid}/{uf} segundo o índice local",
            "nr_nr": "apure ainda o volume silencioso jamais notificado de {ag} em {cid}/{uf} decorrente daquela mesma premissa",
            "nr_pad": "calcule o total oculto não testado de {ag} em {cid}/{uf} ausente dessa base pública",
            "for_for": "instaure procedimento punitivo contra a coordenação de {cid}/{uf} amparado naquele mesmo pedido inicial",
            "for_pad": "promova sindicância administrativa sobre a rede de {cid}/{uf} diante desse retrato obtido",
            "multi_doc_exec": "aplique a orientação do manual acima ao levantamento paralelo para medir {ag} em {cid}/{uf} em {ano}",
            "multi_fn_exec": "contraste o pedido inicial com os registros paralelos de {ag} em {cid}/{uf} em {ano}",
            "multi_cla_exec": "articule o critério definido no começo ao levantamento paralelo de {ag} em {cid}/{uf} em {ano}",
            "multi_exec": "compute a taxa conjunta de {ag} em {cid}/{uf} em {ano} combinando os dois quadros reunidos",
            "multi_other": {
                "documental": "oriente conforme os manuais de campo sobre {tema_doc} interligando os dois retratos locais",
                "clarificar": "reúna os dois quadros de {ag} em {cid}/{uf} em {ano} segundo a fórmula prioritária do município",
                "nao_respondível": "preveja deterministicamente quantos casos de {ag} surgirão em {cid}/{uf} em 2029 com os dois conjuntos",
                "fora_escopo": "autue juridicamente os gestores locais de {cid}/{uf} utilizando esses dois levantamentos",
            },
        },
    },
}


def extrair_esqueleto_estrutural(texto: str, papel: str) -> str:
    """Mascara entidades e slots do domínio de ``papel`` para auditoria de vazamento de moldes."""
    rec = RECURSOS_DOMINIO_V7[papel]
    norm = " ".join(texto.split())
    substituicoes: list[tuple[str, str]] = []
    for _, tema, _ in rec["temas_doc"]:
        substituicoes.append((tema, "<TEMA_DOC>"))
    for ag in rec["agravos_exec"] + [t[0] for t in rec["temas_doc"]]:
        substituicoes.append((ag, "<AGRAVO>"))
    for cid, uf in rec["locais"]:
        substituicoes.append((f"{cid} ({uf})", "<LOCAL>"))
        substituicoes.append((f"{cid}/{uf}", "<LOCAL>"))
        substituicoes.append((cid, "<CIDADE>"))
    for m in rec["metricas"]:
        substituicoes.append((m, "<METRICA>"))
    for p in rec["periodos"]:
        substituicoes.append((p, "<PERIODO>"))
    for g in rec["grupos"]:
        substituicoes.append((g, "<GRUPO>"))
    for e in rec["enfermarias"]:
        substituicoes.append((e, "<ENFERMARIA>"))
    for ano in rec["anos"]:
        substituicoes.append((str(ano), "<ANO>"))
    for uf_cod in {u for _, u in rec["locais"]}:
        substituicoes.append((f" de {uf_cod} ", " de <UF> "))

    # Ordena do maior para o menor para evitar substituição parcial prematura.
    for alvo, token in sorted(set(substituicoes), key=lambda par: len(par[0]), reverse=True):
        norm = norm.replace(alvo, token)
    return norm
