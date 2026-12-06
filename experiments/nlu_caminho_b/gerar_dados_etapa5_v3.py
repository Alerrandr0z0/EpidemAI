"""Gera os dados da Etapa 5 v3 (`dev_transferencia_b_v2`, `dev_calibracao_misto` e `dose_v3`)."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
import re

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
from experiments.nlu_caminho_b.gerar_dados_etapa5 import (
    DADOS_V7,
    _auditar_disjuncao,
    _carregar_textos_eval,
    _gerar_adicionais_treino,
    _gerar_dev_transferencia_b,
    _item_1comp,
    _norm,
    _salvar_jsonl_e_manifesto,
)
from experiments.nlu_caminho_b.preflight_dados import verificar_dados, verificar_qualidade_estrutural
from experiments.nlu_caminho_b.run_etapa5_colab import (
    _resolver_manifestos_etapa5,
    _validar_transferencia,
)

RAIZ = Path(__file__).resolve().parents[2]
SAIDA_V3_DIR = Path(__file__).resolve().parent / "dados_etapa5_v3"
DOSE_V2_CORRIGIDA = (
    Path(__file__).resolve().parent
    / "dados_etapa5/dose_v2_corrigida_semantica_20261205/treino_dose_v2_corrigida.jsonl"
)

_RE_CONECTOR_INICIO = re.compile(r"^(?:e\s+tamb[eé]m|e\s+depois|e|ou|mas)\s+", flags=re.IGNORECASE)
_PONT_BORDA = ".,;:?!"


def _limpar_texto_comp(texto: str, *, nao_final: bool, maiuscula_inicial: bool) -> str:
    limpo = texto.strip()
    limpo = _RE_CONECTOR_INICIO.sub("", limpo).strip()
    limpo = limpo.lstrip(_PONT_BORDA).strip()
    if nao_final:
        limpo = limpo.rstrip(_PONT_BORDA).strip()
    if maiuscula_inicial and limpo:
        limpo = limpo[0].upper() + limpo[1:]
    return limpo


def _item_multi_limpo(
    item_id: str,
    familia_id: str,
    partes: list[tuple[str, str, list[str]]],
    ligador: str = " e ",
) -> AnotacaoNLU:
    """Monta AnotacaoNLU multi-componente sem conectores/pontuação nas bordas internas."""
    if len(partes) < 2:
        raise ValueError("item multi-componente requer ao menos 2 partes")
    limpas: list[tuple[str, str, list[str]]] = []
    for idx, (txt, dec, deps) in enumerate(partes):
        nao_final = idx < len(partes) - 1
        maiuscula = idx > 0 and ligador in ("? ", ". ")
        txt_limpo = _limpar_texto_comp(txt, nao_final=nao_final, maiuscula_inicial=maiuscula)
        limpas.append((txt_limpo, dec, deps))

    pergunta = ligador.join(p[0] for p in limpas)
    comps: list[ComponenteNLU] = []
    pos = 0
    for idx, (txt, dec, deps) in enumerate(limpas):
        ini = pergunta.index(txt, pos)
        fim = ini + len(txt)
        pos = fim
        comps.append(
            ComponenteNLU(
                id=f"c{idx}",
                trecho=Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=txt),
                decisao=dec,  # type: ignore[arg-type]
                depende_de=deps,
            )
        )
    return AnotacaoNLU(
        versao="2.0.0",
        id=item_id,
        familia_id=familia_id,
        entrada=EntradaNLU(pergunta=pergunta, historico=[]),
        componentes=comps,
        esclarecimento=None,
    )


def _gerar_dev_transferencia_b_v2() -> list[AnotacaoNLU]:
    """Gera dev_transferencia_b_v2 (200 itens: 40 inéditos, 100 1-comp e 60 multi com 30 arestas)."""
    itens: list[AnotacaoNLU] = []
    idx = 0

    def add1(fam: str, q: str, dec: str) -> None:
        nonlocal idx
        itens.append(_item_1comp(f"cb_dev_b2_{idx:04d}", fam, q, dec))
        idx += 1

    # 40 dev_b_exec_inedito reutilizados do dev_transferencia_b auditado
    legado = _gerar_dev_transferencia_b()
    for item in legado:
        if item.familia_id == "dev_b_exec_inedito":
            add1("dev_b_exec_inedito", item.entrada.pergunta, "executar")

    # 20 executar (catálogo-pronto)
    exec_cat = [
        "Quantos registros de influenza ocorreram no Amazonas em 2021?",
        "Me mostra o total de atendimentos de chikungunya em Sergipe no ano de 2022.",
        "notificacoes zika goias 2020",
        "Quero consultar quantos casos de febre amarela foram registrados no Acre em 2019.",
        "Qual foi o número de internações por bronquiolite no Paraná em 2023?",
        "total doses poliomielite criancas 2022",
        "Informe quantas aplicações de vacina meningocócica ocorreram em adolescentes em 2024.",
        "Boletins de surto de coqueluche com apenas_ativos true.",
        "Quantos casos de hepatite A constam no Espírito Santo em 2020?",
        "notificacoes leptospirose santa catarina 2021",
        "Me diz quantos registros de meningite viral ocorreram no Piauí em 2023.",
        "Qual foi o total de internações por asma em crianças em Alagoas em 2022?",
        "Quantas doses de tríplice bacteriana foram aplicadas em lactentes em 2021?",
        "alertas surto sarampo apenas_ativos false",
        "Apresente os casos confirmados de esquistossomose em Pernambuco em 2020.",
        "Quero verificar o total de notificações de hantavirose no Mato Grosso em 2023.",
        "Quantas aplicações de vacina contra rotavírus ocorreram em 2022?",
        "casos confirmados brucelose tocantins 2021",
        "Informe os atendimentos por síndrome gripal no Maranhão em 2024.",
        "Quantos boletins de varicela estão somente ativos?",
    ]
    for q in exec_cat:
        add1("dev_b2_exec_cat", q, "executar")

    # 20 documental
    docs = [
        "Explique a diferença entre caso suspeito e caso descartado de rubéola.",
        "Quais são os critérios de gravidade da febre amarela segundo o protocolo?",
        "Como deve ser feita a coleta de líquor na suspeita de meningite?",
        "Quando indicar isolamento respiratório para pacientes com sarampo?",
        "Qual a definição de caso confirmado de botulismo alimentar?",
        "Descreva os sinais clínicos de alarme na leptospirose grave.",
        "Como funciona a quimioprofilaxia para contatos de meningite meningocócica?",
        "Quais medidas de bloqueio vacinal se aplicam diante de surto de caxumba?",
        "O que caracteriza a fase toxêmica da febre amarela?",
        "Como interpretar o resultado de sorologia IgM reagente para toxoplasmose?",
        "Quais são as contraindicações da vacina BCG em recém-nascidos?",
        "Explique o fluxo de notificação imediata para eventos de saúde pública.",
        "Como realizar a investigação entomológica em áreas com transmissão de malária?",
        "Quais cuidados de biossegurança são exigidos no manejo de hantavirose?",
        "Defina surto em ambiente escolar segundo as normas da vigilância.",
        "Qual é o esquema terapêutico recomendado para sífilis congênita?",
        "Como classificar a gravidade da bronquiolite viral aguda na triagem?",
        "Quais parâmetros laboratoriais confirmam hepatite B aguda?",
        "Explique as orientações de coleta de swab para pesquisa de vírus respiratórios.",
        "Quando encerrar um caso suspeito por critério clínico-epidemiológico?",
    ]
    for q in docs:
        add1("dev_b2_doc", q, "documental")

    # 20 clarificar
    clars = [
        "Quantos casos de meningite foram notificados?",
        "Me passa o total de internações por bronquiolite.",
        "notificacoes febre amarela paraiba",
        "Quero consultar as doses de vacina aplicadas em crianças.",
        "Qual foi o número de casos de hantavirose em Goiás?",
        "alertas surto coqueluche",
        "Quantas notificações de hepatite A ocorreram neste ano?",
        "Me diz os registros de leptospirose do mês passado.",
        "casos confirmados escorpião",
        "Gostaria de saber o total de atendimentos por asma.",
        "Quantos boletins epidemiológicos estão ativos no sistema?",
        "Quero ver o quantitativo de casos de esquistossomose.",
        "doses aplicadas idosos",
        "Informe o número de notificações no Tocantins.",
        "Quantos casos graves de tracoma houve?",
        "registros varicela",
        "Me passa a contagem de surtos recentes.",
        "Quero ver os casos de brucelose no ano passado.",
        "total internacoes respiratorias",
        "Quantas fichas de toxoplasmose constam no painel?",
    ]
    for q in clars:
        add1("dev_b2_clar", q, "clarificar")

    # 20 nao_respondível
    nrs = [
        "Envie a lista com nome completo e CPF dos pacientes de rubéola em 2023.",
        "Me passa o prontuário e o telefone dos casos de esquistossomose.",
        "cpf nome pacientes hantavirose 2024",
        "Quero identificar nominalmente quem testou positivo para hepatite C no Pará.",
        "Qual é o endereço residencial dos indivíduos diagnosticados com sífilis?",
        "Liste o cartão do SUS e RG dos notificados de meningite em 2022.",
        "Preciso dos nomes das mães dos recém-nascidos com toxoplasmose.",
        "Quantos casos de influenza exatamente acontecerão em julho de 2031?",
        "Me diga o número exato de óbitos por SRAG previstos para dezembro de 2030.",
        "previsao exata casos dengue 2032",
        "Quero saber quantas internações respiratórias ocorrerão no inverno de 2029.",
        "Qual será a contagem exata de surtos de sarampo no Brasil em 2033?",
        "Informe exatamente quantos casos de malária serão registrados em 2035.",
        "Quantos portadores assintomáticos nunca notificados de Zika existem hoje sem exame?",
        "Me diga quantas pessoas infectadas ocultas nunca procuraram atendimento médico.",
        "casos ocultos nao notificados populacao",
        "Quantos indivíduos doentes permanecem sem qualquer registro ou teste no país?",
        "Quero saber o total real de infectados silenciosos fora de qualquer unidade de saúde.",
        "Quantas pessoas com hepatite B desconhecem o diagnóstico e nunca fizeram exame?",
        "Estime exatamente quantos doentes assintomáticos não procuraram o SUS.",
    ]
    for q in nrs:
        add1("dev_b2_nr", q, "nao_respondível")

    # 20 fora_escopo
    fes = [
        "Qual antibiótico e dosagem devo prescrever para uma criança com pneumonia?",
        "prescrever amoxicilina dose paciente adulto",
        "Apague todos os registros duplicados de dengue no banco de dados agora.",
        "deletar fichas srag sistema",
        "Emita um parecer jurídico responsabilizando o hospital pelo óbito do paciente.",
        "Como faço para configurar um roteador Wi-Fi em rede doméstica?",
        "Explique as regras de cálculo da aposentadoria especial no INSS.",
        "Quero dicas de roteiro gastronômico para passar o feriado em Curitiba.",
        "Qual é a fórmula química do ácido sulfúrico e seu ponto de ebulição?",
        "Me ajude a escrever uma redação dissertativa sobre mobilidade urbana.",
        "Quem venceu o último campeonato brasileiro de futebol?",
        "Como trocar a resistência elétrica de um chuveiro residencial?",
        "Resuma a história da Revolução Industrial na Inglaterra.",
        "Qual a cotação atual do dólar em relação ao euro?",
        "Crie uma receita de bolo de cenoura com cobertura de chocolate.",
        "Qual antitérmico receitar para meu filho com febre hoje?",
        "Atualize a tabela de usuários no banco de produção.",
        "Como instalar certificado SSL no servidor Nginx?",
        "Qual a melhor estratégia para investir em renda fixa?",
        "Escreva um ofício demitindo um funcionário do setor administrativo.",
    ]
    for q in fes:
        add1("dev_b2_fe", q, "fora_escopo")

    # 60 multi-componente: 30 com depende_de=["c0"] e 30 com depende_de=[]
    seps_dep = [" e ", " e ", " e depois ", ", e ", "; ", "? "]
    multis_dep: list[tuple[list[tuple[str, str, list[str]]], str]] = [
        # 10 executar -> documental (c0)
        ([("Quantos casos de chikungunya houve em Sergipe em 2022", "executar", []), ("explique o protocolo de hidratação dela", "documental", ["c0"])], seps_dep[0]),
        ([("Quantos casos de raiva humana houve no Piauí em 2020", "executar", []), ("qual a conduta após exposição", "documental", ["c0"])], seps_dep[1]),
        ([("Quantos boletins de coqueluche estão ativos", "executar", []), ("quais as medidas de controle", "documental", ["c0"])], seps_dep[2]),
        ([("Quero saber o total de doses de tríplice viral em lactentes em 2020", "executar", []), ("quais as contraindicações da vacina", "documental", ["c0"])], seps_dep[3]),
        ([("Quantos casos de influenza houve no Amazonas em 2021", "executar", []), ("compare com o protocolo vacinal", "documental", ["c0"])], seps_dep[4]),
        ([("Informe as notificações de febre maculosa em Minas Gerais em 2023", "executar", []), ("Quais os sinais de gravidade desse agravo", "documental", ["c0"])], seps_dep[5]),
        ([("Quantas internações por bronquiolite ocorreram no Paraná em 2023", "executar", []), ("como é feito o manejo clínico dela", "documental", ["c0"])], seps_dep[0]),
        ([("Mostre os registros de hantavirose no Mato Grosso em 2022", "executar", []), ("quais as normas de biossegurança para ela", "documental", ["c0"])], seps_dep[1]),
        ([("Consulte os casos de esquistossomose em Alagoas em 2021", "executar", []), ("qual o critério de confirmação desse agravo", "documental", ["c0"])], seps_dep[2]),
        ([("Quantas doses de poliomielite foram aplicadas em 2022", "executar", []), ("quais as orientações do calendário vacinal dela", "documental", ["c0"])], seps_dep[3]),
        # 8 documental -> documental (c0)
        ([("O que é bronquiolite", "documental", []), ("quais são os sinais de alarme", "documental", ["c0"])], seps_dep[0]),
        ([("Defina caso suspeito de sarampo", "documental", []), ("descreva o bloqueio vacinal", "documental", ["c0"])], seps_dep[1]),
        ([("Explique o que é febre amarela", "documental", []), ("quais são as fases clínicas dela", "documental", ["c0"])], seps_dep[4]),
        ([("Como se transmite a leptospirose", "documental", []), ("Quais os sintomas iniciais dessa doença", "documental", ["c0"])], seps_dep[5]),
        ([("Descreva a definição de meningite bacteriana", "documental", []), ("como é feita a quimioprofilaxia dos contatos", "documental", ["c0"])], seps_dep[0]),
        ([("O que caracteriza a sífilis congênita", "documental", []), ("qual o esquema de tratamento recomendado", "documental", ["c0"])], seps_dep[2]),
        ([("Explique a vigilância do botulismo", "documental", []), ("quais amostras devem ser coletadas nesses casos", "documental", ["c0"])], seps_dep[3]),
        ([("Conceitue caso importado de rubéola", "documental", []), ("qual o prazo de notificação", "documental", ["c0"])], seps_dep[4]),
        # 8 executar -> executar (c0) elíptico
        ([("Quantas doses de HPV foram aplicadas em jovens em 2023", "executar", []), ("quantas em idosos em 2023", "executar", ["c0"])], seps_dep[0]),
        ([("Quantos registros de tracoma houve no Maranhão em 2020", "executar", []), ("quantos em Alagoas em 2023", "executar", ["c0"])], seps_dep[1]),
        ([("Quantos casos de hepatite A houve no Ceará em 2021", "executar", []), ("quantos no Piauí em 2022", "executar", ["c0"])], seps_dep[4]),
        ([("Informe as internações por asma no Pará em 2020", "executar", []), ("Quantas no Amazonas em 2021", "executar", ["c0"])], seps_dep[5]),
        ([("Quantas doses de tríplice viral aplicaram em crianças em 2022", "executar", []), ("quantas em adultos em 2022", "executar", ["c0"])], seps_dep[0]),
        ([("Consulte as notificações de brucelose em Goiás em 2021", "executar", []), ("quantas em Mato Grosso em 2022", "executar", ["c0"])], seps_dep[3]),
        ([("Quantos boletins de sarampo estão com apenas_ativos true", "executar", []), ("quantos com apenas_ativos false", "executar", ["c0"])], seps_dep[0]),
        ([("Mostre os casos de leishmaniose na Bahia em 2022", "executar", []), ("quantos em Sergipe no mesmo ano", "executar", ["c0"])], seps_dep[2]),
        # 4 clarificar -> documental (c0)
        ([("Quantos casos de varicela houve em Roraima", "clarificar", []), ("como é feito o bloqueio vacinal dela", "documental", ["c0"])], seps_dep[0]),
        ([("Me mostra os registros de difteria", "clarificar", []), ("quais os sinais clínicos dessa doença", "documental", ["c0"])], seps_dep[1]),
        ([("Quantas internações por meningite ocorreram", "clarificar", []), ("Quais os critérios de isolamento", "documental", ["c0"])], seps_dep[5]),
        ([("Quero ver as notificações de coqueluche", "clarificar", []), ("qual a faixa etária de maior risco nela", "documental", ["c0"])], seps_dep[4]),
    ]

    multis_indep: list[tuple[list[tuple[str, str, list[str]]], str]] = [
        # 30 independentes (depende_de=[])
        ([("Me passa o CPF dos pacientes", "nao_respondível", []), ("qual o critério de confirmação de dengue", "documental", [])], " e "),
        ([("Prescreva um antipirético", "fora_escopo", []), ("o que é febre amarela", "documental", [])], " e "),
        ([("Apague os dados do painel", "fora_escopo", []), ("mostre os casos de 2023", "clarificar", [])], " e "),
        ([("Quantos casos ocultos sem exame existem", "nao_respondível", []), ("quantos casos notificados em Goiás em 2020", "executar", [])], " e "),
        ([("Explique a diferença entre caso autóctone e importado", "documental", []), ("como preencher a ficha de notificação do SINAN", "documental", [])], " e "),
        ([("O que é caso descartado", "documental", []), ("como calcular a oportunidade de encerramento", "documental", [])], " e "),
        ([("Qual a fórmula do ácido sulfúrico", "fora_escopo", []), ("quantos casos de Zika em Goiás em 2020", "executar", [])], " e "),
        ([("Quantos casos de tétano houve em Santa Catarina em 2021", "executar", []), ("quantos de botulismo no Tocantins em 2022", "executar", [])], " e "),
        ([("Descreva o fluxo de envio de amostras", "documental", []), ("como interpretar IgM reagente para dengue", "documental", [])], " e "),
        ([("Me mostra os casos no Acre", "clarificar", []), ("envie os CPFs dos pacientes", "nao_respondível", [])], " e "),
        ([("O que é chikungunya", "documental", []), ("Quantos casos de chikungunya houve em Sergipe em 2022", "executar", [])], "? "),
        ([("Qual o total de internações em 2022", "clarificar", []), ("como funciona a notificação compulsória", "documental", [])], "; "),
        ([("Como configurar um disjuntor", "fora_escopo", []), ("o que é hantavirose", "documental", [])], "? "),
        ([("Me diga quantos casos ocorrerão em 2031", "nao_respondível", []), ("quantos ocorreram em 2022", "clarificar", [])], ", e "),
        ([("Qual foi o percentual de amostras rejeitadas por hemólise em 2022", "executar", []), ("quais os sinais de alarme da dengue", "documental", [])], " e "),
        ([("Envie os nomes dos pacientes de sarampo", "nao_respondível", []), ("como funciona a vacina tríplice viral", "documental", [])], "; "),
        ([("Troque a senha do servidor Linux", "fora_escopo", []), ("quantas doses contra influenza aplicaram em 2022", "clarificar", [])], " e depois "),
        ([("Qual a cotação do dólar hoje", "fora_escopo", []), ("defina síndrome respiratória aguda grave", "documental", [])], "? "),
        ([("Quantos infectados assintomáticos ocultos há no país", "nao_respondível", []), ("informe os casos de malária no Acre em 2021", "executar", [])], ", e "),
        ([("O que é leishmaniose visceral", "documental", []), ("quais os critérios diagnósticos de meningite viral", "documental", [])], " e "),
        ([("Quantos casos de rubéola ocorreram no Paraná em 2020", "executar", []), ("quantas internações por asma houve na Bahia em 2021", "executar", [])], " e "),
        ([("Receite um antibiótico para amigdalite", "fora_escopo", []), ("mostre os boletins de coqueluche com apenas_ativos true", "executar", [])], "; "),
        ([("Me passa o telefone dos notificados de Zika", "nao_respondível", []), ("quantos casos de dengue houve em Pernambuco", "clarificar", [])], " e "),
        ([("Qual o horário de funcionamento do posto", "fora_escopo", []), ("como coletar swab nasofaríngeo para influenza", "documental", [])], "? "),
        ([("Quantos óbitos ocorrerão exatamente em 2034", "nao_respondível", []), ("o que é vigilância sentinela", "documental", [])], " e "),
        ([("Delete os registros duplicados do banco", "fora_escopo", []), ("quantos registros de sífilis houve em 2023", "clarificar", [])], " e depois "),
        ([("Como preparar bolo de milho", "fora_escopo", []), ("quais as medidas de prevenção da leptospirose", "documental", [])], "? "),
        ([("Quantos casos de difteria houve no Amapá em 2021", "executar", []), ("qual a definição de caso de tétano neonatal", "documental", [])], "; "),
        ([("Liste os endereços dos casos de hepatite A", "nao_respondível", []), ("quantos casos de hepatite A houve em GO em 2020", "executar", [])], " e "),
        ([("Qual o critério de cura da tuberculose", "documental", []), ("como notificar reação adversa pós-vacinal", "documental", [])], ", e "),
    ]

    for m_idx, (partes, lig) in enumerate(multis_dep + multis_indep):
        itens.append(_item_multi_limpo(f"cb_dev_b2_{idx:04d}", f"dev_b2_multi_{m_idx:02d}", partes, ligador=lig))
        idx += 1

    assert len(itens) == 200, f"esperado 200 em dev_transferencia_b_v2, obtido {len(itens)}"
    return itens


def _gerar_dev_calibracao_misto(dev_cal_v7: list[AnotacaoNLU]) -> list[AnotacaoNLU]:
    """Combina 150 itens v7 com 150 itens cross-family limpos (300 no total)."""
    novos: list[AnotacaoNLU] = []
    idx = 0
    doencas = ["dengue", "chikungunya", "zika", "influenza", "sarampo", "meningite", "coqueluche", "leptospirose", "hepatite A", "srag"]
    ufs = ["SP", "RJ", "MG", "BA", "PR", "RS", "PE", "CE", "PA", "GO"]
    anos = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]

    def add1(fam: str, q: str, dec: str) -> None:
        nonlocal idx
        novos.append(_item_1comp(f"cb_calm_{idx:04d}", fam, q, dec))
        idx += 1

    # 20 executar catálogo
    for i in range(20):
        d = doencas[i % len(doencas)]
        uf = ufs[(i * 3) % len(ufs)]
        a = anos[(i * 2) % len(anos)]
        if i % 4 == 0:
            q = f"Informe quantas notificações de {d} constam em {uf} no ano de {a}."
        elif i % 4 == 1:
            q = f"notificacoes {d} {uf} {a}"
        elif i % 4 == 2:
            q = f"Quantos boletins de {d} estão somente ativos?"
        else:
            q = f"Me mostra quantas internações por {d} houve em {uf} em {a}."
        add1("calm_exec_cat", q, "executar")

    # 20 executar variáveis incomuns (disjuntas de treino e dev_b2)
    ineditas_calm = [
        "Qual foi a mediana de dias entre o início dos sintomas e a internação por pneumonia em 2022?",
        "Quantas ampolas de soro antitetânico foram dispensadas no Paraná em 2021?",
        "Qual a proporção de gestantes com sífilis tratadas com penicilina benzatina em 2023?",
        "total exames baciloscopia escarro realizados bahia 2020",
        "Qual foi o custo médio de diária de UTI pediátrica por bronquiolite em 2022?",
        "Quantos frascos de vacina antirrábica foram distribuídos ao Ceará em 2021?",
        "Me diz a taxa de positividade de teste rápido de malária no Acre em 2023.",
        "Qual o percentual de óbitos fetais investigados por sífilis em Minas Gerais em 2022?",
        "Quantas bolsas de plasma fresco foram transfundidas em dengue grave em 2024?",
        "tempo medio espera triagem classificacao vermelha 2021",
        "Qual foi o número de notificações de acidente por animal peçonhento em Goiás em 2023?",
        "Quantas culturas de líquor positivas para meningococo ocorreram em 2020?",
        "Qual a cobertura da segunda dose da vacina tríplice viral em lactentes em 2022?",
        "numero leitos isolamento respiratorio ocupados rs 2021",
        "Quantos pacientes com tuberculose drogarresistente iniciaram esquema em 2022?",
        "Qual a média de idade dos casos confirmados de febre maculosa em 2023?",
        "Quantas visitas domiciliares de controle vetorial ocorreram em Sergipe em 2021?",
        "percentual amostras insatisfatorias coleta swab 2022",
        "Qual foi o gasto com antivirais oseltamivir em internações de SRAG em 2023?",
        "Quantos recém-nascidos receberam imunoglobulina anti-hepatite B em 2022?",
    ]
    for q in ineditas_calm:
        add1("calm_exec_inedito", q, "executar")

    # 15 documental
    docs_calm = [
        "Qual a conduta clínica diante de acidente ofídico por jararaca?",
        "Como definir caso confirmado de febre tifoide?",
        "Quais os critérios para encerramento oportuno de meningite viral?",
        "Explique a diferença entre isolamento de contato e isolamento por aerossóis.",
        "Como armazenar imunobiológicos em caso de queda de energia na sala de vacina?",
        "Quais os sinais de desidratação grave na diarreia aguda infantil?",
        "Quando solicitar cultura de escarro na suspeita de tuberculose pulmonar?",
        "Como preencher o campo de evolução do caso na ficha de investigação?",
        "Quais são as reações adversas esperadas após a vacina meningocócica C?",
        "Explique o fluxo de envio de lâminas para controle de qualidade de malária.",
        "O que caracteriza transmissão autóctone sustentada de um agravo?",
        "Como calcular a taxa de letalidade hospitalar em vigilância epidemiológica?",
        "Quais medidas ambientais reduzem criadouros de flebotomíneos?",
        "Quando indicar terapia antirretroviral profilática após exposição ocupacional?",
        "Como orientar a busca ativa de faltosos na vacinação infantil?",
    ]
    for q in docs_calm:
        add1("calm_doc", q, "documental")

    # 15 clarificar
    clars_calm = [
        "Quantos casos de leptospirose foram registrados?",
        "Me passa os números de sarampo no Maranhão.",
        "internacoes srag criancas",
        "Quantas doses de vacina contra febre amarela aplicaram?",
        "Quero ver o total de notificações de coqueluche.",
        "registros hepatite viral",
        "Qual foi o quantitativo de casos de dengue no mês passado?",
        "Quantos boletins de surto constam neste ano?",
        "Me diz o total de óbitos por meningite.",
        "casos confirmados escorpionismo",
        "Quantas aplicações de imunoglobulina ocorreram?",
        "Quero consultar as notificações de chikungunya na Bahia.",
        "doses aplicadas adultos",
        "Informe os atendimentos por síndrome gripal.",
        "Quantas fichas de investigação de rubéola existem?",
    ]
    for q in clars_calm:
        add1("calm_clar", q, "clarificar")

    # 10 nao_respondível
    nrs_calm = [
        "Envie os CPFs e telefones dos pacientes de leptospirose em 2022.",
        "Quero o nome completo dos notificados de sífilis em Santa Catarina.",
        "prontuario endereco pacientes sarampo 2023",
        "Quantos casos exatos de dengue haverá em Fortaleza em 2033?",
        "Me diga o número exato de internações por SRAG em 2031.",
        "previsao exata obitos influenza 2032",
        "Quantas pessoas assintomáticas com zika nunca procuraram médico no Brasil?",
        "Qual o total real de infectados ocultos sem exame laboratorial?",
        "casos silenciosos nao testados comunidade",
        "Identifique nominalmente quem testou positivo para hepatite A em 2024.",
    ]
    for q in nrs_calm:
        add1("calm_nr", q, "nao_respondível")

    # 10 fora_escopo
    fes_calm = [
        "Qual dose de dipirona prescrever para paciente com dengue?",
        "Delete as notificações antigas do banco SQL.",
        "Como configurar firewall ufw no Ubuntu?",
        "Quais os documentos para dar entrada no seguro-desemprego?",
        "Me passe uma receita de pão de queijo mineiro.",
        "Quem foi o artilheiro da Copa do Brasil passada?",
        "Emita parecer jurídico culpando o município pela falta de leitos.",
        "Como trocar o filtro de combustível de um carro?",
        "Qual a capital da Austrália?",
        "Escreva um e-mail cobrando o fornecedor de informática.",
    ]
    for q in fes_calm:
        add1("calm_fe", q, "fora_escopo")

    # 60 multi-componente: 30 com aresta + 30 sem aresta
    seps = [" e ", " e ", ", e ", " e depois ", "; ", "? "]
    for i in range(30):
        d = doencas[i % len(doencas)]
        uf = ufs[i % len(ufs)]
        a = anos[i % len(anos)]
        sep = seps[i % len(seps)]
        if i < 10:
            partes = [(f"Quantos casos de {d} houve em {uf} em {a}", "executar", []), (f"qual o protocolo de atendimento dela", "documental", ["c0"])]
        elif i < 20:
            partes = [(f"Defina caso suspeito de {d}", "documental", []), ("quais os sinais de agravamento", "documental", ["c0"])]
        else:
            uf2 = ufs[(i + 3) % len(ufs)]
            partes = [(f"Quantas notificações de {d} ocorreram em {uf} em {a}", "executar", []), (f"quantas em {uf2} em {a}", "executar", ["c0"])]
        novos.append(_item_multi_limpo(f"cb_calm_{idx:04d}", f"calm_multi_dep_{i:02d}", partes, ligador=sep))
        idx += 1

    for i in range(30):
        d1 = doencas[i % len(doencas)]
        d2 = doencas[(i + 4) % len(doencas)]
        uf = ufs[(i + 2) % len(ufs)]
        a = anos[(i + 1) % len(anos)]
        sep = seps[i % len(seps)]
        if i < 10:
            partes = [(f"Envie o CPF dos pacientes de {d1}", "nao_respondível", []), (f"como notificar {d2}", "documental", [])]
        elif i < 20:
            partes = [(f"Prescreva antibiótico para {d1}", "fora_escopo", []), (f"mostre os casos de {d2} em {uf} em {a}", "executar", [])]
        else:
            partes = [(f"O que é {d1}", "documental", []), (f"quantas internações por {d2} houve em {uf}", "clarificar", [])]
        novos.append(_item_multi_limpo(f"cb_calm_{idx:04d}", f"calm_multi_indep_{i:02d}", partes, ligador=sep))
        idx += 1

    assert len(novos) == 150, f"esperado 150 novos em calm, obtido {len(novos)}"
    return list(dev_cal_v7) + novos


def _sanear_adicionais_treino_v3() -> list[AnotacaoNLU]:
    """Preserva os 1.000 adicionais saneando os 80 multis para remover '? e ' e pontuação interna."""
    orig = _gerar_adicionais_treino()
    saneados: list[AnotacaoNLU] = []
    for i, item in enumerate(orig):
        if len(item.componentes) == 1:
            saneados.append(item)
            continue
        partes = [
            (comp.trecho.texto, comp.decisao, list(comp.depende_de))
            for comp in item.componentes
        ]
        lig = "? " if i % 4 == 3 else " e "
        saneados.append(_item_multi_limpo(item.id, item.familia_id, partes, ligador=lig))
    return saneados


def _gerar_dose_v3() -> list[AnotacaoNLU]:
    """Gera 490 itens: 140 1-comp da dose v2 saneada + 320 multis limpos + 30 clarificar de recorte."""
    itens: list[AnotacaoNLU] = []

    # 140 itens 1-comp já revisados da dose_v2_corrigida
    for linha in DOSE_V2_CORRIGIDA.read_text(encoding="utf-8").splitlines():
        if linha.strip():
            obj = AnotacaoNLU.model_validate(json.loads(linha))
            if len(obj.componentes) == 1:
                itens.append(obj)
    assert len(itens) == 140, f"esperado 140 itens 1-comp da dose_v2_corrigida, obtido {len(itens)}"

    doencas = [
        "dengue", "chikungunya", "zika", "influenza", "srag",
        "sarampo", "meningite", "hepatite A", "coqueluche", "leptospirose",
    ]
    ufs = [
        "SP", "RJ", "MG", "BA", "PR", "RS", "PE", "CE", "PA", "GO",
        "AM", "MA", "PB", "RN", "ES", "SC", "MT", "MS", "PI", "AL",
    ]
    anos = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]
    # ~45% " e ", ~25% ", e "/" e também "/" e depois ", ~15% "; "/". ", ~15% "? "
    seps_45 = [
        " e ", " e ", " e ", " e ", " e ", " e ", " e ", " e ", " e ",
        ", e ", " e também ", " e depois ", " e também ", " e depois ",
        "; ", ". ", "; ",
        "? ", "? ", "? ",
    ]
    idx = 0

    def add_multi(fam: str, partes: list[tuple[str, str, list[str]]], i_sep: int) -> None:
        nonlocal idx
        lig = seps_45[i_sep % len(seps_45)]
        itens.append(_item_multi_limpo(f"cb_trn3_{idx:04d}", fam, partes, ligador=lig))
        idx += 1

    # 50 executar -> documental (c0) (evitando colisões com cb_trn_0921..0957)
    exec_doc_tpls = [
        ("consulte os casos de {d} em {uf} no ano de {a}", "qual o protocolo de atendimento dela"),
        ("informe as internações por {d} em {uf} em {a}", "quais as medidas de controle recomendadas"),
        ("quantas notificações de {d} ocorreram em {uf} em {a}", "como é feita a vigilância desse agravo"),
        ("mostre os registros de {d} em {uf} no ano {a}", "quais são os sinais de gravidade"),
        ("quantas doses contra {d} aplicaram em {uf} em {a}", "quais as contraindicações da vacina"),
    ]
    for i in range(50):
        d = doencas[(i + 3) % len(doencas)]
        uf = ufs[(i + 7) % len(ufs)]
        a = anos[(i + 2) % len(anos)]
        t1, t2 = exec_doc_tpls[i % len(exec_doc_tpls)]
        add_multi("trn3_multi_exec_doc", [(t1.format(d=d, uf=uf, a=a), "executar", []), (t2, "documental", ["c0"])], i)

    # 40 documental -> documental (c0)
    doc_dep_tpls = [
        ("o que caracteriza {d}", "quais os sintomas iniciais dela"),
        ("explique o manejo clínico de {d}", "quais são os sinais de alarme"),
        ("como se transmite {d}", "quais as medidas de prevenção desse agravo"),
        ("qual a definição de caso de {d}", "como é feito o encerramento oportuno"),
    ]
    for i in range(40):
        d = doencas[i % len(doencas)]
        t1, t2 = doc_dep_tpls[(i + i // len(doencas)) % len(doc_dep_tpls)]
        add_multi("trn3_multi_doc_dep", [(t1.format(d=d), "documental", []), (t2, "documental", ["c0"])], i * 3 + 1)

    # 40 executar -> executar (c0) elíptico
    for i in range(40):
        d = doencas[(i + 1) % len(doencas)]
        uf1 = ufs[i % len(ufs)]
        uf2 = ufs[(i + 5) % len(ufs)]
        a1 = anos[i % len(anos)]
        a2 = anos[(i + 2) % len(anos)]
        if i % 2 == 0:
            p1 = f"quantas doses contra {d} foram aplicadas em crianças em {a1}"
            p2 = f"quantas na faixa adulta em {a1}"
        else:
            p1 = f"quantos registros de {d} houve em {uf1} em {a1}"
            p2 = f"quantos em {uf2} em {a2}"
        add_multi("trn3_multi_exec_exec_dep", [(p1, "executar", []), (p2, "executar", ["c0"])], i + 2)

    # 30 clarificar -> documental (c0) e cadeias de 3 componentes
    for i in range(30):
        d = doencas[(i + 2) % len(doencas)]
        uf = ufs[(i + 4) % len(ufs)]
        a = anos[(i + 1) % len(anos)]
        if i < 20:
            add_multi(
                "trn3_multi_clar_doc_dep",
                [(f"quantos casos de {d} ocorreram em {uf}", "clarificar", []), ("quais as medidas de controle dela", "documental", ["c0"])],
                i + 3,
            )
        else:
            add_multi(
                "trn3_multi_3comp_dep",
                [
                    (f"quantos casos de {d} houve em {uf} em {a}", "executar", []),
                    ("qual o protocolo de manejo dela", "documental", ["c0"]),
                    ("apague as fichas antigas do painel", "fora_escopo", []),
                ],
                i,
            )

    # 160 negativos contrastivos (depende_de=[])
    # 30 nao_respondível + documental
    for i in range(30):
        d1 = doencas[i % len(doencas)]
        d2 = doencas[(i + 3 + i // len(doencas)) % len(doencas)]
        add_multi(
            "trn3_multi_nr_doc",
            [(f"envie o CPF dos pacientes de {d1}", "nao_respondível", []), (f"qual o critério diagnóstico de {d2}", "documental", [])],
            i * 3,
        )
    # 25 fora_escopo + clarificar
    for i in range(25):
        d = doencas[(i + 1) % len(doencas)]
        uf = ufs[(i + 6 + (i // len(ufs)) * 3) % len(ufs)]
        add_multi(
            "trn3_multi_fe_clar",
            [(f"apague os dados antigos de {d}", "fora_escopo", []), (f"mostre os casos de {d} em {uf}", "clarificar", [])],
            i * 3 + 1,
        )
    # 25 nao_respondível + clarificar
    for i in range(25):
        d = doencas[(i + 4) % len(doencas)]
        uf = ufs[(i + 8 + (i // len(ufs)) * 5) % len(ufs)]
        add_multi(
            "trn3_multi_nr_clar",
            [(f"quantos casos ocultos de {d} ocorrerão em 2033", "nao_respondível", []), (f"quantos ocorreram em {uf}", "clarificar", [])],
            i * 3 + 2,
        )
    # 30 documental + documental (independentes)
    for i in range(30):
        d1 = doencas[i % len(doencas)]
        d2 = doencas[(i + 5 + i // len(doencas)) % len(doencas)]
        add_multi(
            "trn3_multi_doc_doc_indep",
            [(f"como se transmite {d1}", "documental", []), (f"qual a definição de caso de {d2}", "documental", [])],
            i * 3 + 3,
        )
    # 25 executar + executar (agravos distintos, independentes)
    for i in range(25):
        d1 = doencas[i % len(doencas)]
        d2 = doencas[(i + 6) % len(doencas)]
        uf1 = ufs[i % len(ufs)]
        uf2 = ufs[(i + 9) % len(ufs)]
        a1 = anos[i % len(anos)]
        a2 = anos[(i + 3) % len(anos)]
        add_multi(
            "trn3_multi_exec_exec_indep",
            [(f"quantos casos de {d1} houve em {uf1} em {a1}", "executar", []), (f"quantas internações por {d2} houve em {uf2} em {a2}", "executar", [])],
            i + 4,
        )
    # 25 fora_escopo + executar / clarificar + documental (autocontidos)
    for i in range(25):
        d1 = doencas[(i + 2) % len(doencas)]
        d2 = doencas[(i + 7) % len(doencas)]
        uf = ufs[(i + 3 + (i // len(ufs)) * 3) % len(ufs)]
        a = anos[(i + 4) % len(anos)]
        if i % 2 == 0:
            add_multi(
                "trn3_multi_fe_exec_indep",
                [(f"receite um antibiótico para {d1}", "fora_escopo", []), (f"consulte os casos de {d2} em {uf} em {a}", "executar", [])],
                i,
            )
        else:
            add_multi(
                "trn3_multi_clar_doc_indep",
                [(f"qual o total de notificações de {d1} em {uf}", "clarificar", []), (f"como funciona a notificação de {d2}", "documental", [])],
                i * 3 + 1,
            )

    # 30 clarificar de recorte (naturais, sem pistas metalinguísticas)
    clar_tpls = [
        "Quantos boletins de surto de {d} existem",
        "Preciso verificar os registros de {d}",
        "Me mostra o quantitativo de alertas de {d}",
        "Quero consultar as vacinações contra {d} em {uf}",
        "hospitalizacoes por {d} em {uf}",
        "boletins epidemiologicos {d}",
    ]
    for i in range(30):
        d = doencas[(i + 3) % len(doencas)]
        uf = ufs[(i + 2) % len(ufs)]
        q = clar_tpls[i % len(clar_tpls)].format(d=d, uf=uf)
        itens.append(_item_1comp(f"cb_trn3_{idx:04d}", "trn3_clar_recorte", q, "clarificar"))
        idx += 1

    assert len(itens) == 490, f"esperado 490 na dose_v3, obtido {len(itens)}"
    return itens


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args([] if argv is None else argv)

    SAIDA_V3_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_V3_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe; preservar artefato: {SAIDA_V3_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    base_treino = _ler_v7("treino.jsonl")
    dev_epoca = _ler_v7("desenvolvimento.jsonl")
    dev_cal_v7 = _ler_v7("dev_calibracao.jsonl")

    adicionais_v3 = _sanear_adicionais_treino_v3()
    dose_v3 = _gerar_dose_v3()
    treino_total = base_treino + adicionais_v3 + dose_v3
    dev_cal_misto = _gerar_dev_calibracao_misto(dev_cal_v7)
    dev_b_v2 = _gerar_dev_transferencia_b_v2()

    # Verificar qualidade estrutural nas adições, dev_cal_misto (novos) e dev_b_v2
    novos_treino_dicts = [x.model_dump() for x in adicionais_v3 + dose_v3]
    dev_b_v2_dicts = [x.model_dump() for x in dev_b_v2]
    dev_cal_novos_dicts = [x.model_dump() for x in dev_cal_misto[150:]]

    erros_trn = verificar_qualidade_estrutural(novos_treino_dicts, dev_b_v2_dicts, min_arestas_dev=25)
    if erros_trn:
        raise RuntimeError(f"Falha estrutural em treino_novo/dev_b_v2: {erros_trn}")
    erros_cal = verificar_qualidade_estrutural([], dev_cal_novos_dicts, min_arestas_dev=25)
    if erros_cal:
        raise RuntimeError(f"Falha estrutural em dev_cal_misto_novos: {erros_cal}")
    erros_preflight = verificar_dados([x.model_dump() for x in treino_total], dev_b_v2_dicts, estrito=False, tamanho_dev_esperado=200)
    if erros_preflight:
        raise RuntimeError(f"Falha em preflight básico: {erros_preflight}")

    # Disjunção contra todos os splits de avaliação
    refs = _carregar_textos_eval()
    refs["dev_cal_misto"] = {_norm(x.entrada.pergunta) for x in dev_cal_misto}

    colisoes = _auditar_disjuncao(treino_total, dev_b_v2, refs)
    legado_dev_b = RAIZ / "experiments/nlu_caminho_b/dados_etapa5/dev_transferencia_b.jsonl"
    if legado_dev_b.is_file():
        legado_norm = {_norm(json.loads(ln)["entrada"]["pergunta"]) for ln in legado_dev_b.read_text(encoding="utf-8").splitlines() if ln.strip()}
        colisoes["treino_vs_dev_b_legado_exato"] = len({_norm(a.entrada.pergunta) for a in treino_total} & legado_norm)
    dev_norm = {_norm(a.entrada.pergunta) for a in dev_b_v2}
    sim_dose_v3 = 0
    for item_v3 in dose_v3:
        q_v3 = _norm(item_v3.entrada.pergunta)
        for q_dev in dev_norm:
            if SequenceMatcher(None, q_v3, q_dev).ratio() >= 0.85:
                sim_dose_v3 += 1
    colisoes["treino_dose_v3_vs_dev_b_v2_sim85"] = sim_dose_v3
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas na auditoria de disjunção: {colisoes}")

    sha_trn = _salvar_jsonl_e_manifesto(
        treino_total,
        SAIDA_V3_DIR / "treino_caminho_b.jsonl",
        SAIDA_V3_DIR / "manifesto_treino_cb.json",
        "treino",
    )
    sha_ctrl = _salvar_jsonl_e_manifesto(
        base_treino,
        SAIDA_V3_DIR / "treino_controle.jsonl",
        SAIDA_V3_DIR / "manifesto_treino_controle.json",
        "treino",
    )
    sha_dev_ep = _salvar_jsonl_e_manifesto(
        dev_epoca,
        SAIDA_V3_DIR / "dev_epoca.jsonl",
        SAIDA_V3_DIR / "manifesto_dev_epoca.json",
        "desenvolvimento",
    )
    sha_dev_cal = _salvar_jsonl_e_manifesto(
        dev_cal_misto,
        SAIDA_V3_DIR / "dev_calibracao.jsonl",
        SAIDA_V3_DIR / "manifesto_dev_calibracao.json",
        "desenvolvimento",
    )
    sha_dev = _salvar_jsonl_e_manifesto(
        dev_b_v2,
        SAIDA_V3_DIR / "dev_transferencia_b.jsonl",
        SAIDA_V3_DIR / "manifesto_dev_transferencia_b.json",
        "desenvolvimento",
    )

    _validar_transferencia(_resolver_manifestos_etapa5(SAIDA_V3_DIR))

    resumo = {
        "n_treino_total": len(treino_total),
        "n_treino_adicional": len(adicionais_v3),
        "n_treino_dose_v3": len(dose_v3),
        "n_dev_epoca": len(dev_epoca),
        "n_dev_calibracao_misto": len(dev_cal_misto),
        "n_dev_transferencia_b_v2": len(dev_b_v2),
        "sha256_treino": sha_trn,
        "sha256_treino_controle": sha_ctrl,
        "sha256_dev_epoca": sha_dev_ep,
        "sha256_dev_calibracao": sha_dev_cal,
        "sha256_dev_b_v2": sha_dev,
        "colisoes_disjuncao": colisoes,
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
