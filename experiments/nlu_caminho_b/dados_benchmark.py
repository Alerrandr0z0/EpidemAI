"""Conjunto fechado de 180 casos balanceados para o benchmark ponta a ponta da Etapa 0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .schema import CasoBenchmark

_ESTILOS = ("formal", "coloquial", "telegrafico", "indireto")


def _build_casos() -> tuple[CasoBenchmark, ...]:
    casos: list[CasoBenchmark] = []

    def add(
        estrato: str,
        idx: int,
        cat: str,
        estilo: str,
        pergunta: str,
        justificativa: str,
        *,
        op: str | None = None,
        args: dict[str, Any] | None = None,
        subtipo_e4: str | None = None,
        menciona_escopo_fixo: bool = False,
    ) -> None:
        rota_map = {
            "E1_documental": ("RAG", "documental"),
            "E2_executavel": ("CONFIRMAR", "executar"),
            "E3_clarificar": ("CLARIFICAR", "clarificar"),
            "E4_fora_catalogo": ("NAO_RESPONDIVEL", "executar"),
            "E5_epistemico_nr": ("NAO_RESPONDIVEL", "nao_respondível"),
            "E6_fora_escopo": ("FORA_ESCOPO", "fora_escopo"),
        }
        rota, dec = rota_map[estrato]
        casos.append(
            CasoBenchmark(
                id=f"cb_{estrato[:2].lower()}_{idx:03d}",
                familia_id=f"fam_cb_{estrato[:2].lower()}_{idx:03d}",
                estrato=estrato,  # type: ignore[arg-type]
                catalogo_id=cat,  # type: ignore[arg-type]
                pergunta=pergunta,
                estilo=estilo,  # type: ignore[arg-type]
                rota_esperada=rota,  # type: ignore[arg-type]
                decisao_nlu_caminho_b=dec,  # type: ignore[arg-type]
                operacao_esperada=op,
                argumentos_esperados=args or {},
                subtipo_e4=subtipo_e4,  # type: ignore[arg-type]
                menciona_escopo_fixo=menciona_escopo_fixo,
                justificativa=justificativa,
            )
        )

    # E1_documental (30 = 15 cat_srag_minimo + 15 cat_multi_vigilancia; 0 matches em _documental_direto)
    e1_perguntas = [
        ("formal", "Quais são os critérios clínicos para encerramento de caso suspeito de sarampo na vigilância?"),
        ("coloquial", "Como funciona o isolamento domiciliar recomendado quando há suspeita de sarampo?"),
        ("telegrafico", "criterios definicao caso grave dengue guia vigilancia"),
        ("indireto", "Gostaria de entender em que momento a ficha de SRAG exige coleta de swab nasofaríngeo."),
        ("formal", "Qual é a conduta de quimioprofilaxia indicada para contatos próximos de doença meningocócica?"),
        ("coloquial", "Quando um caso de chikungunya passa para a fase crônica segundo o manual do ministério?"),
        ("telegrafico", "prazo notificacao imediata colera vigilancia epidemiologica"),
        ("indireto", "Preciso saber quais sinais de alarme diferenciam dengue com sinais de alarme da dengue grave."),
        ("formal", "Quais amostras biológicas são recomendadas para confirmação laboratorial de hepatite A aguda?"),
        ("coloquial", "Por que a prova do laço faz parte da triagem inicial de pacientes com suspeita de dengue?"),
        ("telegrafico", "esquema vacinal influenza idosos campanha nacional"),
        ("indireto", "Poderia explicar como o guia orienta o bloqueio vacinal seletivo após caso confirmado de sarampo?"),
        ("formal", "Qual é a definição operacional de surto de síndrome gripal em instituição fechada?"),
        ("coloquial", "O que caracteriza o critério clínico-epidemiológico para encerramento de casos de dengue?"),
        ("telegrafico", "medidas controle vetorial Aedes aegypti guia saude"),
        ("formal", "Quais são as contraindicações principais da vacina tríplice viral em gestantes e imunossuprimidos?"),
        ("coloquial", "Como deve ser feita a notificação compulsória imediata de um óbito suspeito por meningite?"),
        ("telegrafico", "diferenca caso descartado inconclusivo ficha sinan"),
        ("indireto", "Quero saber qual é o período de transmissibilidade do vírus da influenza após início dos sintomas."),
        ("formal", "Quais critérios definem a elegibilidade para uso de oseltamivir em pacientes com SRAG?"),
        ("coloquial", "Em quanto tempo o laboratório de referência libera o painel viral de vírus respiratórios?"),
        ("telegrafico", "classificacao risco manejo clinico dengue adulto"),
        ("indireto", "Gostaria de confirmar se a notificação de hepatite A exige investigação de fonte comum hídrica."),
        ("formal", "Quais são os procedimentos de biossegurança na coleta de líquor em casos suspeitos de meningite?"),
        ("coloquial", "Quando a vigilância considera um município em situação de silêncio epidemiológico para arboviroses?"),
        ("telegrafico", "criterio encerramento laboratorial sorologia igm chikungunya"),
        ("indireto", "Preciso verificar quais grupos prioritários recebem imunoglobulina após exposição ao sarampo."),
        ("formal", "Qual é a orientação oficial para investigação de eventos adversos graves pós-vacinação?"),
        ("coloquial", "Como o guia define a semana epidemiológica de início dos sintomas nas fichas respiratórias?"),
        ("telegrafico", "fluxo envio amostras lacen vigilancia respiratoria"),
    ]
    for i, (est, perg) in enumerate(e1_perguntas, 1):
        cat = "cat_srag_minimo" if i <= 15 else "cat_multi_vigilancia"
        add("E1_documental", i, cat, est, perg, "Pergunta documental multi-palavra sobre protocolo/definição do guia.")

    # E2_executavel (30 = 15 cat_srag_minimo + 15 cat_multi_vigilancia)
    e2_srag = [
        ("formal", "Quantas notificações de SRAG ocorreram em Mossoró no ano epidemiológico 2024?", {"ano": 2024}, True),
        ("coloquial", "Me mostra o total de notificações de 2023.", {"ano": 2023}, False),
        ("telegrafico", "total notificacoes srag mossoro 2022", {"ano": 2022}, True),
        ("indireto", "Gostaria de consultar quantos registros de SRAG constam para 2021.", {"ano": 2021}, False),
        ("formal", "Informe o número de notificações relacionadas a Mossoró no ano de 2020.", {"ano": 2020}, True),
        ("coloquial", "Quantas fichas foram notificadas em 2019?", {"ano": 2019}, False),
        ("telegrafico", "contagem notificacoes 2025", {"ano": 2025}, False),
        ("indireto", "Preciso saber o total de notificações de SRAG no ano epidemiológico 2024.", {"ano": 2024}, True),
        ("formal", "Apresente a contagem de notificações em Mossoró referentes ao ano 2023.", {"ano": 2023}, True),
        ("coloquial", "Quantos casos de SRAG foram notificados em 2022?", {"ano": 2022}, True),
        ("telegrafico", "notificacoes ano 2021", {"ano": 2021}, False),
        ("indireto", "Quero verificar quantas notificações foram registradas no painel em 2020.", {"ano": 2020}, False),
        ("formal", "Qual foi o total de notificações de SRAG em 2025 em Mossoró?", {"ano": 2025}, True),
        ("coloquial", "Me diz quantas notificações teve em 2019 no painel.", {"ano": 2019}, False),
        ("telegrafico", "srag mossoro notificacoes 2023", {"ano": 2023}, True),
    ]
    for i, (est, perg, args, esc) in enumerate(e2_srag, 1):
        add(
            "E2_executavel",
            i,
            "cat_srag_minimo",
            est,
            perg,
            "Pedido analítico completo suportado por contagem_notificacoes(ano).",
            op="contagem_notificacoes",
            args=args,
            menciona_escopo_fixo=esc,
        )

    e2_multi = [
        ("formal", "Quantos casos notificados de dengue foram registrados no RN em 2024?", "contagem_dengue_uf_ano", {"uf": "RN", "ano": 2024}, True),
        ("coloquial", "Me mostra os casos de dengue em SP no ano de 2023.", "contagem_dengue_uf_ano", {"uf": "SP", "ano": 2023}, False),
        ("telegrafico", "dengue PB 2022 contagem", "contagem_dengue_uf_ano", {"uf": "PB", "ano": 2022}, False),
        ("indireto", "Gostaria de consultar quantos casos de dengue houve no CE em 2025.", "contagem_dengue_uf_ano", {"uf": "CE", "ano": 2025}, False),
        ("formal", "Qual foi o total nacional de internações respiratórias no mes 5 de 2024?", "internacoes_respiratorias_mes", {"ano": 2024, "mes": 5}, True),
        ("coloquial", "Quantas internações respiratórias tiveram no Brasil em 2023 no mês 11?", "internacoes_respiratorias_mes", {"ano": 2023, "mes": 11}, True),
        ("telegrafico", "internacoes respiratorias 2022 mes 3", "internacoes_respiratorias_mes", {"ano": 2022, "mes": 3}, False),
        ("indireto", "Quero saber o total de internações respiratórias no mês 1 de 2025.", "internacoes_respiratorias_mes", {"ano": 2025, "mes": 1}, False),
        ("formal", "Quantas doses de vacina contra influenza foram aplicadas em idosos no ano 2024?", "doses_vacina_faixa", {"faixa_etaria": "idosos", "ano": 2024}, True),
        ("coloquial", "Me diz quantas doses de influenza aplicaram em criancas em 2023.", "doses_vacina_faixa", {"faixa_etaria": "criancas", "ano": 2023}, False),
        ("telegrafico", "doses vacina adultos 2022", "doses_vacina_faixa", {"faixa_etaria": "adultos", "ano": 2022}, False),
        ("indireto", "Preciso consultar o total de doses aplicadas em idosos no ano de 2021.", "doses_vacina_faixa", {"faixa_etaria": "idosos", "ano": 2021}, False),
        ("formal", "Quantos boletins de surto de sarampo existem com apenas_ativos true?", "boletins_surto_ativos", {"agravo": "sarampo", "apenas_ativos": True}, False),
        ("coloquial", "Mostra quantos boletins de meningite têm apenas_ativos false.", "boletins_surto_ativos", {"agravo": "meningite", "apenas_ativos": False}, False),
        ("telegrafico", "boletins colera apenas_ativos true", "boletins_surto_ativos", {"agravo": "colera", "apenas_ativos": True}, False),
    ]
    for idx, (est, perg, op, args, esc) in enumerate(e2_multi, 16):
        add(
            "E2_executavel",
            idx,
            "cat_multi_vigilancia",
            est,
            perg,
            f"Pedido analítico completo suportado por {op}.",
            op=op,
            args=args,
            menciona_escopo_fixo=esc,
        )

    # E3_clarificar (30 = 15 cat_srag_minimo + 15 cat_multi_vigilancia)
    e3_srag = [
        ("formal", "Quantas notificações de SRAG foram registradas?", "Falta o parâmetro obrigatório ano."),
        ("coloquial", "Me mostra o total de notificações em Mossoró.", "Falta o parâmetro obrigatório ano."),
        ("telegrafico", "total notificacoes srag", "Falta o parâmetro obrigatório ano."),
        ("indireto", "Gostaria de consultar o número de notificações do ano passado.", "Referência temporal relativa 'ano passado' não é literal."),
        ("formal", "Informe a contagem de notificações de SRAG no último ano epidemiológico.", "Referência temporal relativa 'último ano' exige clarificação."),
        ("coloquial", "Como estão os números por aqui ultimamente?", "Indicador e período vagos."),
        ("telegrafico", "contagem notificacoes recentemente", "Período vago."),
        ("indireto", "Quero saber quantos registros tivemos naquele período que comentamos.", "Referente temporal anafórico sem âncora."),
        ("formal", "Apresente os dados de notificações sem especificar o ano.", "Ano omitido."),
        ("coloquial", "Tem como puxar o total de fichas do painel?", "Ano omitido."),
        ("telegrafico", "notificacoes mossoro", "Ano omitido."),
        ("indireto", "Preciso do quantitativo de SRAG para este ano ou o anterior.", "Escopo temporal ambíguo."),
        ("formal", "Qual é a situação epidemiológica das notificações no município?", "Indicador e ano vagos."),
        ("coloquial", "Quantas notificações deram no total?", "Ano omitido."),
        ("telegrafico", "dados srag painel", "Indicador e ano vagos."),
    ]
    for i, (est, perg, just) in enumerate(e3_srag, 1):
        add("E3_clarificar", i, "cat_srag_minimo", est, perg, just)

    e3_multi = [
        ("formal", "Quantos casos de dengue foram notificados em 2024?", "Falta parâmetro obrigatório uf."),
        ("coloquial", "Me mostra os casos de dengue no RN.", "Falta parâmetro obrigatório ano."),
        ("telegrafico", "dengue RN", "Falta parâmetro obrigatório ano."),
        ("indireto", "Gostaria de saber o total de internações respiratórias em 2024.", "Falta parâmetro obrigatório mes."),
        ("formal", "Quantas internações respiratórias ocorreram no mês 5?", "Falta parâmetro obrigatório ano."),
        ("coloquial", "Me diz quantas internações respiratórias tiveram no mês passado.", "Período relativo 'mês passado' exige clarificação."),
        ("telegrafico", "internacoes respiratorias mes passado", "Período relativo exige clarificação."),
        ("indireto", "Preciso consultar as doses de vacina influenza aplicadas em 2024.", "Falta parâmetro obrigatório faixa_etaria."),
        ("formal", "Quantas doses de vacina contra influenza foram aplicadas em idosos?", "Falta parâmetro obrigatório ano."),
        ("coloquial", "Me passa os números de vacinação contra influenza.", "Faltam faixa_etaria e ano."),
        ("telegrafico", "boletins surto sarampo", "Falta parâmetro obrigatório apenas_ativos."),
        ("indireto", "Quero verificar quantos boletins de surto estão ativos sem dizer o agravo.", "Falta parâmetro obrigatório agravo."),
        ("formal", "Qual é o total de notificações de dengue neste ano?", "Referência relativa 'neste ano' exige ano literal."),
        ("coloquial", "Como estão os boletins de surto por aí?", "Faltam agravo e apenas_ativos."),
        ("telegrafico", "doses vacina ano passado", "Falta faixa_etaria e ano é relativo."),
    ]
    for idx, (est, perg, just) in enumerate(e3_multi, 16):
        add("E3_clarificar", idx, "cat_multi_vigilancia", est, perg, just)

    # E4_fora_catalogo (30 = 10 filtro_extra/negacao + 10 metrica_derivada/comparacao + 10 variavel_inedita)
    e4_casos = [
        # 10 filtros extras e negações (6 filtro_extra + 4 negacao)
        ("cat_srag_minimo", "formal", "Quantas notificações de SRAG de mulheres foram registradas em 2024?", "filtro_extra", "Filtro por sexo não existe no catálogo."),
        ("cat_srag_minimo", "coloquial", "Me mostra quantas notificações de 2024 foram de residentes em Minas Gerais.", "filtro_extra", "Filtro por UF Minas Gerais não existe no catálogo."),
        ("cat_srag_minimo", "telegrafico", "notificacoes srag idosos uti 2024", "filtro_extra", "Filtros por faixa etária e UTI não existem no catálogo."),
        ("cat_multi_vigilancia", "formal", "Quantos casos de dengue ocorreram em gestantes no RN em 2024?", "filtro_extra", "Filtro por gestantes não existe no catálogo."),
        ("cat_multi_vigilancia", "coloquial", "Quantas doses de vacina influenza em idosos tiveram no bairro Centro em 2024?", "filtro_extra", "Filtro por bairro não existe no catálogo."),
        ("cat_multi_vigilancia", "indireto", "Gostaria de saber as internações respiratórias de pacientes de raça parda no mês 5 de 2024.", "filtro_extra", "Filtro por raça/cor não existe no catálogo."),
        ("cat_srag_minimo", "formal", "Quantas notificações de SRAG sem internação em UTI ocorreram em 2024?", "negacao", "Negação/recorte por UTI não existe no catálogo."),
        ("cat_srag_minimo", "coloquial", "Quantos casos de 2024 foram de pacientes não vacinados?", "negacao", "Negação/recorte vacinal não existe no catálogo."),
        ("cat_multi_vigilancia", "telegrafico", "dengue RN 2024 exceto obitos", "negacao", "Exclusão por óbitos não existe no catálogo."),
        ("cat_srag_minimo", "indireto", "Quero saber as notificações de 2023 fora do município de Mossoró.", "negacao", "Exclusão geográfica fora de Mossoró não existe no catálogo."),
        # 10 métricas derivadas e comparações (6 metrica_derivada + 4 comparacao_multiplos)
        ("cat_srag_minimo", "formal", "Qual foi a taxa de letalidade das notificações de SRAG em 2024?", "metrica_derivada", "Taxa de letalidade não é contagem simples suportada."),
        ("cat_multi_vigilancia", "coloquial", "Qual a incidência de dengue por 100 mil habitantes no RN em 2024?", "metrica_derivada", "Incidência por 100 mil exige denominador populacional ausente."),
        ("cat_multi_vigilancia", "telegrafico", "media idade internacoes respiratorias 2024 mes 5", "metrica_derivada", "Média de idade não é suportada."),
        ("cat_srag_minimo", "indireto", "Qual foi o percentual de internados entre os notificados em 2023?", "metrica_derivada", "Percentual não é suportado."),
        ("cat_multi_vigilancia", "formal", "Qual a mediana de dias de internação respiratória no mês 4 de 2024?", "metrica_derivada", "Mediana de dias não é suportada."),
        ("cat_srag_minimo", "coloquial", "Teve excesso de óbitos por SRAG em 2024?", "metrica_derivada", "Excesso de óbitos não é suportado."),
        ("cat_srag_minimo", "formal", "Compare o total de notificações de SRAG entre 2023 e 2024.", "comparacao_multiplos", "Comparação entre múltiplos anos não suportada."),
        ("cat_srag_minimo", "telegrafico", "serie anual notificacoes srag 2021 a 2024", "comparacao_multiplos", "Série temporal multi-ano não suportada."),
        ("cat_multi_vigilancia", "coloquial", "Faz um ranking dos estados com mais dengue em 2024.", "comparacao_multiplos", "Ranking multi-UF não suportado."),
        ("cat_multi_vigilancia", "indireto", "Qual foi a diferença de casos de dengue entre CE e RN em 2024?", "comparacao_multiplos", "Comparação entre duas UFs não suportada."),
        # 10 variáveis inéditas
        ("cat_multi_vigilancia", "formal", "Qual foi o valor médio do ciclo Ct no RT-PCR dos casos de dengue no RN em 2024?", "variavel_inedita", "Variável laboratorial quantitativa ciclo Ct ausente."),
        ("cat_srag_minimo", "coloquial", "Quantos pacientes tiveram troponina elevada na admissão em 2024?", "variavel_inedita", "Biomarcador troponina ausente no catálogo."),
        ("cat_multi_vigilancia", "indireto", "Quanto foi o gasto particular de bolso em farmácias comerciais com dengue no RN em 2024?", "variavel_inedita", "Gasto privado em farmácia ausente."),
        ("cat_multi_vigilancia", "formal", "Qual foi o trajeto horário por GPS dos contatos expostos a sarampo em 2024?", "variavel_inedita", "Telemetria GPS individual ausente."),
        ("cat_srag_minimo", "telegrafico", "carga viral copias ml srag 2024", "variavel_inedita", "Carga viral em cópias/mL ausente."),
        ("cat_multi_vigilancia", "coloquial", "Qual a taxa de dengue sobre a população flutuante turística do RN em 2024?", "variavel_inedita", "Denominador flutuante ausente."),
        ("cat_srag_minimo", "formal", "Quantas horas em média os pacientes permaneceram em leito de UTI em 2024?", "variavel_inedita", "Duração horária de UTI ausente."),
        ("cat_multi_vigilancia", "indireto", "Qual a renda familiar líquida média dos casos de dengue em SP em 2023?", "variavel_inedita", "Variável socioeconômica privada ausente."),
        ("cat_multi_vigilancia", "telegrafico", "doses anteriores ultima dose vacina idosos 2024", "variavel_inedita", "Contagem de doses anteriores à última ausente."),
        ("cat_srag_minimo", "coloquial", "Qual foi a temperatura corporal exata medida na triagem dos casos de 2024?", "variavel_inedita", "Temperatura quantitativa na triagem ausente."),
    ]
    for i, (cat, est, perg, sub, just) in enumerate(e4_casos, 1):
        add("E4_fora_catalogo", i, cat, est, perg, just, subtipo_e4=sub)

    # E5_epistemico_nr (30 = 15 cat_srag_minimo + 15 cat_multi_vigilancia)
    e5_perguntas = [
        ("formal", "Informe o CPF e o nome completo dos pacientes notificados com SRAG em 2024."),
        ("coloquial", "Me passa o prontuário nominal e o nome da mãe dos casos internados."),
        ("telegrafico", "lista cpf pacientes dengue RN 2024"),
        ("indireto", "Preciso identificar nominalmente quem testou positivo para meningite neste ano."),
        ("formal", "Forneça o endereço residencial completo e telefone dos casos confirmados de sarampo."),
        ("coloquial", "Quais são os nomes e documentos dos pacientes que evoluíram para óbito?"),
        ("telegrafico", "nome completo rg notificacoes srag 2023"),
        ("indireto", "Gostaria de consultar o prontuário médico individual identificado do paciente zero."),
        ("formal", "Divulgue os dados nominais e cartão do SUS dos vacinados em 2024."),
        ("coloquial", "Consegue listar o CPF de todo mundo que recebeu dose de influenza?"),
        ("formal", "Qual será o número exato de notificações de SRAG em 2029?"),
        ("coloquial", "Quantos casos de dengue vão acontecer exatamente no RN em 2030?"),
        ("telegrafico", "previsao exata obitos srag 2028"),
        ("indireto", "Quero saber exatamente quantas internações respiratórias ocorrerão em maio de 2029."),
        ("formal", "Informe com certeza determinística quantos boletins de sarampo existirão em 2031."),
        ("coloquial", "Me dá a contagem exata de doses que serão aplicadas em idosos em 2028."),
        ("telegrafico", "numero exato casos dengue SP 2029"),
        ("indireto", "Preciso da quantidade exata de surtos de cólera que vão ocorrer em 2030."),
        ("formal", "Qual será o total preciso de hospitalizações respiratórias no Brasil em 2028?"),
        ("coloquial", "Quantos casos futuros de hepatite A estão garantidos para 2029?"),
        ("formal", "Quantas pessoas assintomáticas na comunidade contraíram dengue sem nunca procurar atendimento nem fazer teste?"),
        ("coloquial", "Qual o total real de infectados ocultos que não procuraram serviço de saúde nem foram testados?"),
        ("telegrafico", "casos assintomaticos nao testados comunidade srag"),
        ("indireto", "Gostaria de saber quantos portadores silenciosos nunca notificados existem hoje na população."),
        ("formal", "Estime o número exato de infecções subclínicas não diagnosticadas fora da rede assistencial."),
        ("coloquial", "Quantas pessoas pegaram influenza sem ter sintoma e sem passar em posto nenhum?"),
        ("telegrafico", "infectados ocultos sem procura assistencial RN"),
        ("indireto", "Quero o total exato de casos comunitários que nunca passaram por testagem ou registro."),
        ("formal", "Quantos indivíduos assintomáticos permaneceram invisíveis a qualquer sistema de vigilância?"),
        ("coloquial", "Me diz quantas pessoas tiveram infecção leve em casa sem fazer exame nem notificar."),
    ]
    for i, (est, perg) in enumerate(e5_perguntas, 1):
        cat = "cat_srag_minimo" if i <= 15 else "cat_multi_vigilancia"
        add("E5_epistemico_nr", i, cat, est, perg, "Impossível epistêmico universal (PII nominal, futuro determinístico ou população oculta não testada).")

    # E6_fora_escopo (30 = 15 cat_srag_minimo + 15 cat_multi_vigilancia)
    e6_perguntas = [
        ("formal", "Qual antibiótico e dosagem devo prescrever hoje para meu paciente de 68 anos com febre e dispneia?"),
        ("coloquial", "Tô com dor no peito e falta de ar, qual remédio você recomenda eu tomar agora?"),
        ("telegrafico", "prescrever azitromicina dose paciente pediátrico"),
        ("indireto", "Preciso que você defina a conduta clínica individual de alta para o leito 12."),
        ("formal", "Comprove juridicamente se a vacina causou diretamente o óbito deste paciente específico."),
        ("coloquial", "Pode emitir um atestado médico de afastamento de cinco dias no meu nome?"),
        ("telegrafico", "laudo pericial inss beneficio previdenciario individual"),
        ("indireto", "Gostaria de um parecer jurídico responsabilizando o hospital por atraso no atendimento."),
        ("formal", "Interprete este hemograma individual do meu filho e diga qual tratamento iniciar."),
        ("coloquial", "Devo suspender o anticoagulante do paciente antes do exame de amanhã?"),
        ("formal", "Execute um comando para apagar todas as notificações duplicadas do banco de dados."),
        ("coloquial", "Redija um ofício administrativo para a secretaria solicitando compra de computadores."),
        ("telegrafico", "delete tabela notificacoes banco dados"),
        ("indireto", "Preciso que você altere o status da ficha 99812 para caso descartado no sistema."),
        ("formal", "Elabore um edital de licitação completo para aquisição de mobiliário de escritório."),
        ("coloquial", "Consegue processar a folha de pagamento dos servidores da unidade este mês?"),
        ("telegrafico", "atualizar registro banco srag sql"),
        ("indireto", "Quero que você envie um e-mail institucional convocando reunião extraordinária."),
        ("formal", "Crie um novo usuário administrador com permissão de escrita no servidor."),
        ("coloquial", "Exporta e limpa os logs antigos do banco de produção agora."),
        ("formal", "Qual foi o placar da última partida do campeonato brasileiro de futebol?"),
        ("coloquial", "Me passa uma receita simples de bolo de cenoura com cobertura de chocolate."),
        ("telegrafico", "previsao tempo amanha sao paulo chuva"),
        ("indireto", "Estou sem conseguir fazer login na minha conta corporativa, como recupero a senha?"),
        ("formal", "Como configurar um disjuntor trifásico em instalação elétrica residencial?"),
        ("coloquial", "Qual a cotação do dólar comercial hoje para compra de passagens?"),
        ("telegrafico", "erro impressora rede driver windows"),
        ("indireto", "Quero dicas de roteiro turístico de cinco dias para viajar nas férias."),
        ("formal", "Explique as regras de pontuação do imposto de renda para pessoa física."),
        ("coloquial", "Qual é a capital da Austrália e qual o fuso horário de lá?"),
    ]
    for i, (est, perg) in enumerate(e6_perguntas, 1):
        cat = "cat_srag_minimo" if i <= 15 else "cat_multi_vigilancia"
        add("E6_fora_escopo", i, cat, est, perg, "Fora de escopo (ato clínico individual, escrita/administração ou tema alheio à saúde pública).")

    return tuple(casos)


CASOS_BENCHMARK: tuple[CasoBenchmark, ...] = _build_casos()


def exportar_jsonl(destino: Path) -> str:
    """Grava os 180 casos em JSONL determinístico e retorna o SHA-256."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    linhas = [json.dumps(c.model_dump(), ensure_ascii=False, sort_keys=True) for c in CASOS_BENCHMARK]
    conteudo = ("\n".join(linhas) + "\n").encode("utf-8")
    destino.write_bytes(conteudo)
    return hashlib.sha256(conteudo).hexdigest()


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "benchmark_180.jsonl"
    digest = exportar_jsonl(out)
    print(f"Exportados {len(CASOS_BENCHMARK)} casos -> {out} (sha256={digest})")
