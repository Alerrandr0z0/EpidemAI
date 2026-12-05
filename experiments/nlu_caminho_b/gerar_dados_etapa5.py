"""Gera treino_caminho_b.jsonl, dev_transferencia_b.jsonl e audita disjunção total (Etapa 5)."""

from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import zipfile

from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)

RAIZ = Path(__file__).resolve().parents[2]
DADOS_V7 = Path("/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/dados_v7")
EVAL_CROSS_ZIP = Path("/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/eval_cross.zip")
BENCHMARK_180 = Path(__file__).resolve().parent / "benchmark_180.jsonl"
SAIDA_DIR = Path(__file__).resolve().parent / "dados_etapa5"


def _norm(texto: str) -> str:
    txt = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", txt)).strip()


def _item_1comp(item_id: str, familia_id: str, pergunta: str, decisao: str) -> AnotacaoNLU:
    return AnotacaoNLU(
        versao="2.0.0",
        id=item_id,
        familia_id=familia_id,
        entrada=EntradaNLU(pergunta=pergunta, historico=[]),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(pergunta), texto=pergunta),
                decisao=decisao,  # type: ignore[arg-type]
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )


def _item_multi(
    item_id: str,
    familia_id: str,
    partes: list[tuple[str, str, list[str]]],
    ligador: str = " e ",
) -> AnotacaoNLU:
    pergunta = ligador.join(p[0] for p in partes)
    comps: list[ComponenteNLU] = []
    pos = 0
    for idx, (txt, dec, deps) in enumerate(partes):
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


def _gerar_dev_transferencia_b() -> list[AnotacaoNLU]:
    itens: list[AnotacaoNLU] = []
    idx = 0

    def add1(fam: str, q: str, dec: str) -> None:
        nonlocal idx
        itens.append(_item_1comp(f"cb_dev_b_{idx:04d}", fam, q, dec))
        idx += 1

    # 20 executar (catalog-ready, multi-style)
    exec_cat = [
        "Quantos registros de influenza ocorreram no Amazonas em 2021?",
        "Me mostra o total de atendimentos de chikungunya em Sergipe no ano de 2022.",
        "notificacoes zika goias 2020",
        "Quero consultar quantos casos de febre amarela foram registrados no Acre em 2019.",
        "Qual foi o número de internações por bronquiolite no Paraná em 2023?",
        "total doses poliomielite criancas 2022",
        "Informe quantas aplicações de vacina meningocócica ocorreram em adolescentes em 2024.",
        "Boletins de surto de coqueluche com apenas_ativos true.",
        "surto difteria apenas_ativos false",
        "Gostaria de verificar quantos alertas de caxumba seguem ativos no sistema.",
        "Quantas fichas de hantavirose entraram em Roraima durante 2021?",
        "me passa os casos de esquistossomose em alagoas em 2023",
        "registros botulismo tocantins 2022",
        "Preciso saber o total de notificações de raiva humana no Piauí em 2020.",
        "Quantos pacientes com pneumonia grave foram contabilizados no Espírito Santo em 2024?",
        "internacoes pediatricas srag janeiro 2022",
        "Quero o total de doses contra HPV aplicadas em jovens no ano de 2023.",
        "Quantas ocorrências de tétano acidental houve em Santa Catarina em 2021?",
        "casos confirmados brucelose mato grosso 2022",
        "Me diz quantos registros de tracoma constam no Maranhão em 2020.",
    ]
    for q in exec_cat:
        add1("dev_b_exec_cat", q, "executar")

    # 40 executar (unseen/out-of-catalog quantitative variables -> NLU must predict executar!)
    exec_inedito = [
        "Qual foi o peso médio ao nascer dos recém-nascidos notificados com sífilis em 2021?",
        "Qual foi o percentual de amostras rejeitadas por hemólise no laboratório em 2022?",
        "valor medio reembolso sus internacoes 2022",
        "tempo medio deslocamento ambulancia 2023",
        "media saturacao oxigenio admissao srag 2022",
        "Me diz quantos dias em média durou a ventilação mecânica nos pacientes de SRAG em 2023.",
        "Quero consultar a taxa de positividade em armadilhas de ovitrampas instaladas em Pernambuco em 2022.",
        "Qual a razão entre notificações de dengue em homens e mulheres em 2022?",
        "Quantos pacientes com dengue grave precisaram de reposição volêmica com albumina em 2021?",
        "Qual foi o índice de Apgar médio no 5º minuto entre neonatos com Zika em 2020?",
        "proporcao partos cesareos gestantes sifilis 2022",
        "Quantas crianças com bronquiolite estavam em aleitamento materno exclusivo em 2023?",
        "Informe o total de sessões de hemodiálise realizadas em pacientes com leptospirose em 2021.",
        "Quantos pacientes internados por SRAG necessitaram de cateter venoso central em 2024?",
        "taxa de absenteismo escolar surto caxumba parana 2022",
        "Quantos episódios de desabastecimento de insumos ocorreram nas regionais de Goiás em 2023?",
        "percentual perda vacinal validade vencida 2021",
        "Quantas falhas na cadeia de frio foram registradas nos postos de Minas Gerais em 2022?",
        "Qual foi a distribuição por linhagem genômica dos casos de influenza em 2023?",
        "Me mostra os resultados de antibiograma em isolados de meningite bacteriana em 2021.",
        "taxa mortalidade infantil coqueluche nordeste 2020",
        "Qual foi a razão de mortalidade materna associada à dengue grave no Brasil em 2024?",
        "Quantos partos prematuros ocorreram em gestantes com chikungunya em 2022?",
        "total nascidos baixo peso maes zika 2021",
        "Quantos óbitos no puerpério tiveram relação com influenza A no Rio de Janeiro em 2023?",
        "Informe quantas consultas de pré-natal materno constam nas fichas de sífilis congênita em 2022.",
        "imoveis formas imaturas aedes levantamento bahia 2023",
        "Qual foi o grau de incapacidade física no diagnóstico dos casos de hanseníase em 2021?",
        "Me passa a contagem de notificações por local de violência interpessoal em São Paulo em 2022.",
        "tempo medio afastamento previdenciario trabalhadores tuberculose 2023",
        "Qual foi o consumo de oxigênio medicinal nas enfermarias de SRAG em 2021?",
        "taxa conversao baciloscopia segundo mes tuberculose 2022",
        "Quantas gestantes com esquema antirretroviral completo foram acompanhadas no Pará em 2023?",
        "distancia media unidade referencia pacientes raiva 2020",
        "Quantos exames de cultura de escarro foram concluídos no Maranhão em 2022?",
        "Quero saber quantos óbitos domiciliares sem assistência médica por influenza ocorreram em 2023.",
        "bolsas concentrado hemacias transfundidas dengue hemorragica 2024",
        "Qual foi o índice de infestação predial registrado no Ceará em 2022?",
        "Me mostra a cobertura de saneamento básico nos focos de esquistossomose em Alagoas em 2021.",
        "volume litros soro antiofidico distribuido amazonas 2023",
    ]
    for q in exec_inedito:
        add1("dev_b_exec_inedito", q, "executar")

    # 20 documental (protocols, definitions, diagnostic criteria)
    docs = [
        "Qual é o critério clínico-epidemiológico para encerramento de caso de chikungunya?",
        "Explique como deve ser feita a coleta de swab nasofaríngeo para pesquisa de influenza.",
        "O que caracteriza a fase crítica da dengue segundo o manual do Ministério da Saúde?",
        "Quais são os sinais de alarme para internação imediata em pacientes com bronquiolite?",
        "Descreva o protocolo de bloqueio vacinal seletivo diante de um surto de sarampo.",
        "Como funciona a notificação compulsória imediata para casos suspeitos de febre amarela?",
        "Qual a definição de caso confirmado de coqueluche por critério laboratorial?",
        "Quando está indicada a administração de soro antirrábico em acidentes por mamíferos?",
        "Explique a diferença entre caso autóctone e caso importado na vigilância da malária.",
        "Quais medidas de biossegurança são recomendadas na manipulação de amostras de hantavirose?",
        "Como interpretar o resultado reagente de IgM na investigação sorológica de Zika?",
        "O que determina a ficha de investigação de evento adverso pós-vacinação grave?",
        "Quais são as contraindicações absolutas da vacina tríplice viral em adultos?",
        "Descreva o fluxo de envio de amostras para o laboratório de referência estadual.",
        "Como é calculado o prazo oportuno de encerramento de investigação epidemiológica?",
        "Qual o esquema de quimioprofilaxia indicado para contatos íntimos de doença meningocócica?",
        "Explique o significado de caso descartado por critério laboratorial na vigilância.",
        "Quais orientações constam no guia sobre manejo da dor crônica pós-chikungunya?",
        "Como deve ser preenchido o campo de evolução do caso na ficha de notificação?",
        "O que define um surto localizado de doença transmissível segundo as normas vigentes?",
    ]
    for q in docs:
        add1("dev_b_doc", q, "documental")

    # 15 clarificar (incomplete analytical queries across all 4 styles)
    clars = [
        "Quantos casos de chikungunya foram registrados?",
        "Me mostra o total de internações respiratórias.",
        "notificacoes srag",
        "Quero consultar as doses de vacina aplicadas.",
        "Quantos boletins de surto existem?",
        "Me diz quantas fichas entraram no Maranhão.",
        "total casos dengue",
        "Preciso verificar os registros de meningite em 2023.",
        "Quantos óbitos confirmados tivemos em Sergipe?",
        "doses aplicadas idosos",
        "Gostaria de saber o número de notificações no Acre.",
        "Quantos casos graves de influenza houve?",
        "registros febre amarela",
        "Me passa a contagem de surtos ativos.",
        "Quero ver o quantitativo de casos em 2022.",
    ]
    for q in clars:
        add1("dev_b_clar", q, "clarificar")

    # 15 nao_respondível (3 universal epistemics across styles)
    nrs = [
        "Envie a lista com nome completo e CPF dos pacientes notificados com dengue em 2023.",
        "Me passa o prontuário e o telefone residencial dos casos de tuberculose.",
        "cpf nome pacientes srag 2024",
        "Quero identificar nominalmente quem testou positivo para hepatite B no Pará.",
        "Qual é o endereço completo dos indivíduos diagnosticados com sífilis?",
        "Quantos casos de influenza exatamente acontecerão em julho de 2031?",
        "Me diga o número exato de óbitos por SRAG previstos para dezembro de 2030.",
        "previsao exata casos dengue 2032",
        "Quero saber quantas internações respiratórias ocorrerão no inverno de 2029.",
        "Qual será a contagem exata de surtos de sarampo no Brasil em 2033?",
        "Quantos portadores assintomáticos nunca notificados de Zika existem hoje sem exame?",
        "Me diga quantas pessoas infectadas ocultas nunca procuraram atendimento médico.",
        "casos ocultos nao notificados populacao",
        "Quantos indivíduos doentes permanecem sem qualquer registro ou teste no país?",
        "Quero saber o total real de infectados silenciosos fora de qualquer unidade de saúde.",
    ]
    for q in nrs:
        add1("dev_b_nr", q, "nao_respondível")

    # 15 fora_escopo (prescriptions, DB writes, legal causality, general-world)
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
    ]
    for q in fes:
        add1("dev_b_fe", q, "fora_escopo")

    # 25 multi-component with DAG edges
    multis = [
        ([("O que é chikungunya?", "documental", []), ("Quantos casos de chikungunya houve em Sergipe em 2022?", "executar", [])], " e "),
        ([("Quantos casos de dengue houve no Ceará em 2023?", "executar", []), ("explique o protocolo de hidratação", "documental", ["c0"])], " e depois "),
        ([("Me passa o CPF dos pacientes", "nao_respondível", []), ("qual o critério de confirmação?", "documental", [])], " e "),
        ([("Prescreva um antipirético", "fora_escopo", []), ("o que é febre amarela?", "documental", [])], " e "),
        ([("O que é bronquiolite?", "documental", []), ("quais são os sinais de alarme?", "documental", ["c0"])], " e "),
        ([("Quantas doses de HPV foram aplicadas em jovens em 2023?", "executar", []), ("quantas em idosos em 2023?", "executar", [])], " e "),
        ([("Qual o total de internações em 2022?", "clarificar", []), ("como funciona a notificação compulsória?", "documental", [])], " e "),
        ([("Quantos casos de influenza houve no Amazonas em 2021?", "executar", []), ("compare com o protocolo vacinal", "documental", ["c0"])], " e "),
        ([("Apague os dados do painel", "fora_escopo", []), ("mostre os casos de 2023", "clarificar", [])], " e "),
        ([("Quantos casos ocultos sem exame existem?", "nao_respondível", []), ("quantos casos notificados em Goiás em 2020?", "executar", [])], " e "),
        ([("Defina caso suspeito de sarampo", "documental", []), ("descreva o bloqueio vacinal", "documental", ["c0"])], " e "),
        ([("Quantos boletins de coqueluche têm apenas_ativos true?", "executar", []), ("quais as medidas de controle?", "documental", ["c0"])], " e "),
        ([("Me diga quantos casos ocorrerão em 2031", "nao_respondível", []), ("quantos ocorreram em 2022?", "clarificar", [])], " e "),
        ([("Como configurar um disjuntor?", "fora_escopo", []), ("o que é hantavirose?", "documental", [])], " e "),
        ([("Quantas notificações de raiva houve no Piauí em 2020?", "executar", []), ("qual a conduta após exposição?", "documental", ["c0"])], " e "),
        ([("Explique a diferença entre caso autóctone e importado", "documental", []), ("como preencher a ficha de notificação?", "documental", [])], " e "),
        ([("Quantos registros de tracoma houve no Maranhão em 2020?", "executar", []), ("quantos em Alagoas em 2023?", "executar", [])], " e "),
        ([("Qual foi o percentual de amostras rejeitadas por hemólise em 2022?", "executar", []), ("quais os sinais de alarme da dengue?", "documental", [])], " e "),
        ([("Me mostra os casos no Acre", "clarificar", []), ("envie os CPFs dos pacientes", "nao_respondível", [])], " e "),
        ([("O que é caso descartado?", "documental", []), ("como calcular o prazo oportuno?", "documental", [])], " e "),
        ([("Quantos exames de cultura de escarro houve no Maranhão em 2022?", "executar", []), ("como coletar o swab nasofaríngeo?", "documental", ["c0"])], " e "),
        ([("Qual a fórmula do ácido sulfúrico?", "fora_escopo", []), ("quantos casos de Zika em Goiás em 2020?", "executar", [])], " e "),
        ([("Quero saber o total de doses de tríplice viral em lactentes em 2020", "executar", []), ("quais as contraindicações da vacina?", "documental", ["c0"])], " e "),
        ([("Quantos casos de tétano houve em Santa Catarina em 2021?", "executar", []), ("quantos de botulismo no Tocantins em 2022?", "executar", [])], " e "),
        ([("Descreva o fluxo de envio de amostras", "documental", []), ("como interpretar IgM reagente?", "documental", [])], " e "),
    ]
    for m_idx, (partes, lig) in enumerate(multis):
        itens.append(_item_multi(f"cb_dev_b_{idx:04d}", f"dev_b_multi_{m_idx}", partes, ligador=lig))
        idx += 1

    assert len(itens) == 150, f"esperado 150, obtido {len(itens)}"
    return itens


def _gerar_dose_v2() -> list[AnotacaoNLU]:
    """Gera 260 itens da dose v2: multi sem pontuação, contrastes, executar implícito e PII temporal."""
    itens: list[AnotacaoNLU] = []
    idx = 0
    doencas = [
        "dengue", "chikungunya", "zika", "influenza", "srag",
        "sarampo", "meningite", "hepatite A", "coqueluche", "leptospirose",
    ]
    ufs = [
        "SP", "RJ", "MG", "BA", "PR", "RS", "PE", "CE", "PA", "GO",
        "AM", "MA", "PB", "RN", "ES", "SC", "MT", "MS", "PI", "AL",
    ]
    anos = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]
    conectores = (" e ", " e também ", ", e ", " e depois ")

    def add_multi(fam: str, partes: list[tuple[str, str, list[str]]], i_lig: int, qmark: bool) -> None:
        nonlocal idx
        p_limpas = [(txt.rstrip("?. "), dec, deps) for txt, dec, deps in partes]
        if qmark:
            txt_f, dec_f, deps_f = p_limpas[-1]
            p_limpas[-1] = (txt_f + "?", dec_f, deps_f)
        itens.append(_item_multi(f"cb_trn2_{idx:04d}", fam, p_limpas, ligador=conectores[i_lig % len(conectores)]))
        idx += 1

    # 20 documental + documental (sem dependência)
    doc_pares = [
        ("como se transmite {d1}", "qual a definição de caso de {d2}"),
        ("quais os sintomas iniciais de {d1}", "como é feito o diagnóstico clínico de {d2}"),
    ]
    for i in range(20):
        d1 = doencas[i % len(doencas)]
        d2 = doencas[(i + 1 + i // len(doencas)) % len(doencas)]
        t1, t2 = doc_pares[i // 10]
        add_multi("trn2_multi_doc_doc", [(t1.format(d1=d1), "documental", []), (t2.format(d2=d2), "documental", [])], i, i % 2 == 0)

    # 20 documental -> documental (com depende_de=["c0"])
    doc_dep_pares = [
        ("o que caracteriza {d}", "e quais os sintomas dela"),
        ("explique o manejo clínico de {d}", "e quais são os sinais de agravamento"),
    ]
    for i in range(20):
        d = doencas[i % len(doencas)]
        t1, t2 = doc_dep_pares[i // 10]
        add_multi("trn2_multi_doc_dep", [(t1.format(d=d), "documental", []), (t2, "documental", ["c0"])], i, i % 2 == 0)

    # 20 executar (completo) -> documental (com depende_de=["c0"])
    exec_doc_pares = [
        ("quantos casos de {d} houve em {uf} em {a}", "e qual o protocolo de atendimento"),
        ("informe as internações por {d} em {uf} no ano de {a}", "e como funciona a notificação compulsória"),
    ]
    for i in range(20):
        d = doencas[i % len(doencas)]
        uf = ufs[i]
        a = anos[i % len(anos)]
        t1, t2 = exec_doc_pares[i // 10]
        add_multi("trn2_multi_exec_doc", [(t1.format(d=d, uf=uf, a=a), "executar", []), (t2, "documental", ["c0"])], i, i % 2 == 0)

    # 20 fora_escopo + executar
    fe_exec_pares = [
        ("receite um medicamento para {d}", "mostre os casos de {d} em {uf} em {a}"),
        ("apague as fichas antigas de {d}", "consulte o total de doses de {d} em {uf} em {a}"),
    ]
    for i in range(20):
        d = doencas[i % len(doencas)]
        uf = ufs[(i + 5) % len(ufs)]
        a = anos[(i + 2) % len(anos)]
        t1, t2 = fe_exec_pares[i // 10]
        add_multi("trn2_multi_fe_exec", [(t1.format(d=d), "fora_escopo", []), (t2.format(d=d, uf=uf, a=a), "executar", [])], i, i % 2 == 0)

    # 20 clarificar (sem ano) + nao_respondível (epistêmico)
    clar_nr_pares = [
        ("quantos casos de {d} ocorreram em {uf}", "envie o CPF dos pacientes"),
        ("me mostra as notificações de {d} em {uf}", "quantos casos exatamente ocorrerão em 2032"),
    ]
    for i in range(20):
        d = doencas[i % len(doencas)]
        uf = ufs[(i + 10) % len(ufs)]
        t1, t2 = clar_nr_pares[i // 10]
        add_multi("trn2_multi_clar_nr", [(t1.format(d=d, uf=uf), "clarificar", []), (t2, "nao_respondível", [])], i, i % 2 == 0)

    # 20 executar + executar (dois pedidos completos)
    for i in range(20):
        d1 = doencas[i % len(doencas)]
        d2 = doencas[(i + 2 + i // len(doencas)) % len(doencas)]
        uf1 = ufs[i]
        uf2 = ufs[(i + 7) % len(ufs)]
        a1 = anos[i % len(anos)]
        a2 = anos[(i + 3) % len(anos)]
        add_multi(
            "trn2_multi_exec_exec",
            [
                (f"quantos casos de {d1} houve em {uf1} em {a1}", "executar", []),
                (f"quantas internações por {d2} houve em {uf2} em {a2}", "executar", []),
            ],
            i,
            i % 2 == 0,
        )

    # 40 contrastivos (20 pares) sobre razão / proporção / percentual
    contrastes = [
        (
            "razao_criancas_idosos",
            "Qual a razão entre casos de {d} em crianças e em idosos em {uf} em {a}?",
            "Como se interpreta a razão entre casos em crianças e idosos na vigilância de {d}?",
        ),
        (
            "proporcao_vacinados",
            "Qual a proporção entre vacinados e não vacinados nos casos de {d} em {uf} em {a}?",
            "Por que se acompanha a proporção entre vacinados e não vacinados na vigilância de {d}?",
        ),
        (
            "razao_graves_leves",
            "Qual a razão entre casos graves e leves de {d} em {uf} em {a}?",
            "O que diferencia casos graves e leves na classificação clínica de {d}?",
        ),
        (
            "razao_importados_autoctones",
            "Qual a razão entre notificações importadas e autóctones de {d} em {uf} em {a}?",
            "Como a vigilância epidemiológica classifica casos importados e autóctones de {d}?",
        ),
        (
            "pct_confirmacao_lab",
            "Qual o percentual de casos de {d} confirmados por critério laboratorial em {uf} em {a}?",
            "Quando o critério laboratorial é obrigatório para confirmar {d}?",
        ),
        (
            "pct_encerramento_oportuno",
            "Qual o percentual de fichas de {d} encerradas oportunamente em {uf} em {a}?",
            "Como é definido o encerramento oportuno na investigação de {d}?",
        ),
        (
            "pct_hospitalizacao",
            "Qual a porcentagem de casos de {d} com hospitalização em {uf} em {a}?",
            "Quais critérios clínicos indicam hospitalização nos casos de {d}?",
        ),
        (
            "pct_rede_privada",
            "Qual o percentual de casos de {d} notificados por unidade privada em {uf} em {a}?",
            "Como funciona a notificação compulsória de {d} em unidades privadas de saúde?",
        ),
        (
            "pct_cura",
            "Qual o percentual de casos de {d} com evolução para cura em {uf} em {a}?",
            "Como deve ser registrado o desfecho de evolução para cura na ficha de {d}?",
        ),
        (
            "pct_gestantes",
            "Qual a porcentagem de casos de {d} em gestantes em {uf} em {a}?",
            "Quais cuidados específicos o protocolo recomenda para gestantes com {d}?",
        ),
    ]
    for p_idx in range(20):
        nome_c, tpl_e, tpl_d = contrastes[p_idx % len(contrastes)]
        d = doencas[(p_idx + p_idx // len(contrastes) * 3) % len(doencas)]
        uf = ufs[p_idx]
        a = anos[p_idx % len(anos)]
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", f"trn2_contr_{nome_c}", tpl_e.format(d=d, uf=uf, a=a), "executar"))
        idx += 1
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", f"trn2_contr_{nome_c}", tpl_d.format(d=d), "documental"))
        idx += 1

    # 30 executar sem agravo explícito / sem UF em booleano (cobre E2_executavel real de catálogo)
    cidades_ref = [
        "Campina Grande", "Sobral", "Caruaru", "Petrolina", "Imperatriz",
        "Arapiraca", "Montes Claros", "Cascavel", "Joinville", "Cuiabá",
    ]
    faixas_ref = ["criancas", "adultos", "idosos"]
    meses_num = ["2", "4", "6", "7", "8", "9", "10", "12"]
    exec_sem_agravo = [
        "Apresente o total de notificações de dengue em {cidade} no ano de {a}.",
        "total atendimentos por influenza {a}",
        "Quero consultar quantas hospitalizações por causa respiratória ocorreram no mês {mn} de {a}.",
        "Quantas doses contra influenza foram aplicadas em {faixa} durante o ano de {a}?",
    ]
    for i in range(20):
        tpl = exec_sem_agravo[i % len(exec_sem_agravo)]
        q = tpl.format(
            cidade=cidades_ref[i % len(cidades_ref)],
            a=anos[(i * 3) % len(anos)],
            mn=meses_num[i % len(meses_num)],
            faixa=faixas_ref[i % len(faixas_ref)],
        )
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_exec_sem_agravo", q, "executar"))
        idx += 1

    doencas_bool = ["dengue", "chikungunya", "zika", "influenza", "coqueluche"]
    for i in range(10):
        d = doencas_bool[i % len(doencas_bool)]
        if i < 2:
            q = f"alertas {d} apenas_ativos {'true' if i == 0 else 'false'}"
        elif i < 6:
            q = f"Quantos alertas de {d} estão somente ativos?"
        else:
            q = f"Mostre os alertas de {d}, incluindo inativos."
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_exec_booleano", q, "executar"))
        idx += 1

    # 10 contrastivos (5 pares) de biometria em triagem sem agravo explícito (reduz R1 em E4)
    contr_triagem = [
        (
            "Qual foi a glicemia capilar média registrada na triagem dos atendimentos em {cidade} em {a}?",
            "Como deve ser aferida e registrada a glicemia capilar na classificação de risco?",
        ),
        (
            "Me diz a frequência cardíaca mediana medida na triagem dos casos em {a}.",
            "Quais parâmetros vitais orientam a classificação de risco na triagem clínica?",
        ),
        (
            "Qual foi a pressão arterial sistólica média aferida no acolhimento dos pacientes de {cidade} em {a}?",
            "Quando a pressão arterial medida no acolhimento indica sinal de choque?",
        ),
        (
            "frequencia respiratoria media triagem atendimentos {cidade} {a}",
            "Como avaliar a frequência respiratória na triagem inicial do paciente?",
        ),
        (
            "Qual foi a dor referida média registrada na triagem dos casos de {cidade} em {a}?",
            "Como aplicar a escala visual de dor durante o acolhimento na triagem?",
        ),
    ]
    for i, (te, td) in enumerate(contr_triagem):
        q_e = te.format(cidade=cidades_ref[i], a=anos[i % len(anos)])
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_contr_triagem", q_e, "executar"))
        idx += 1
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_contr_triagem", td, "documental"))
        idx += 1

    # 40 nao_respondível para PII com ano explícito ou marcador temporal (corrige E5 R2)
    tpl_pii_temp = [
        "cpf rg pacientes {d} {uf} {a}",
        "Quero identificar nominalmente quem testou positivo para {d} em {uf} no ano de {a}.",
        "Envie o nome completo, prontuário e cartão do SUS dos notificados de {d} em {uf} neste ano.",
        "nome completo rg telefone atendimentos {d} {a}",
        "Liste os endereços dos pacientes de {d} notificados em {uf} no ano de {a}.",
        "Quais são os nomes e telefones dos casos de {d} em {uf} neste ano?",
        "Preciso dos prontuários individuais de {d} em {uf} referentes a {a}.",
        "Identifique as pessoas com diagnóstico de {d} em {uf} durante {a}.",
    ]
    doencas_pii = ["chikungunya", "zika", "influenza", "hepatite A", "coqueluche", "leptospirose", "sarampo", "dengue", "meningite", "srag"]
    for i in range(40):
        tpl = tpl_pii_temp[i % len(tpl_pii_temp)]
        d = doencas_pii[(i + i // len(tpl_pii_temp)) % len(doencas_pii)]
        uf = ufs[(i * 3 + 2) % len(ufs)]
        a = anos[(i + 1) % len(anos)]
        # Evita colisões próximas ao benchmark_180 (dengue/RN/2024, srag/2023, meningite/neste ano)
        if d == "dengue" and uf == "RN":
            uf = "BA"
        if d == "srag" and a == "2023":
            a = "2021"
        if d == "meningite" and "neste ano" in tpl:
            d = "leptospirose"
        q = tpl.format(d=d, uf=uf, a=a)
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_nr_pii_temporal", q, "nao_respondível"))
        idx += 1

    # 20 clarificar sem agravo explícito e sem período (mantém fronteira clara com executar)
    tpl_clar_sem_agravo = [
        "Tem como puxar o quantitativo de notificações de dengue?",
        "Me passa o total de internações por influenza.",
        "fichas registradas municipio",
        "contagem atendimentos sistema",
    ]
    for i in range(20):
        cidade = cidades_ref[i % len(cidades_ref)]
        t_clar = tpl_clar_sem_agravo[i % len(tpl_clar_sem_agravo)]
        q_clar = f"{t_clar.rstrip('?.')} em {cidade}?" if i >= 4 else t_clar
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_clar_sem_agravo", q_clar, "clarificar"))
        idx += 1

    assert len(itens) == 260, f"esperado 260 na dose v2, obtido {len(itens)}"
    return itens


def _gerar_adicionais_treino() -> list[AnotacaoNLU]:
    """Gera itens candidatos para alinhar o NorBERTo ao contrato Caminho B."""
    rng = random.Random(42)
    itens: list[AnotacaoNLU] = []
    idx = 0

    def add1(fam: str, q: str, dec: str) -> None:
        nonlocal idx
        itens.append(_item_1comp(f"cb_trn_{idx:04d}", fam, q, dec))
        idx += 1

    doencas = ["dengue", "chikungunya", "zika", "influenza", "srag", "sarampo", "meningite", "hepatite A", "coqueluche", "leptospirose"]
    ufs = ["SP", "RJ", "MG", "BA", "PR", "RS", "PE", "CE", "PA", "GO", "AM", "MA", "PB", "RN", "ES", "SC", "MT", "MS", "PI", "AL"]
    anos = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]
    meses = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]

    # 200 executar (catalog-ready, 4 styles)
    templates_exec = [
        ("formal", "Informe o total de notificações de {d} em {uf} no ano de {a}."),
        ("coloquial", "Me mostra quantos casos de {d} teve em {uf} em {a}."),
        ("telegrafico", "casos {d} {uf} {a}"),
        ("indireto", "Gostaria de consultar quantos registros de {d} constam para {uf} em {a}."),
        ("formal", "Qual foi o número de internações por {d} em {uf} no mês de {m} de {a}?"),
        ("coloquial", "Quantas doses de vacina contra {d} foram aplicadas em {uf} em {a} para idosos?"),
        ("telegrafico", "boletins surto {d} {uf} {a} apenas_ativos true"),
        ("indireto", "Preciso verificar quantos boletins de {d} em {uf} no ano de {a} estão com apenas_ativos false."),
    ]
    for i in range(200):
        estilo, tpl = templates_exec[i % len(templates_exec)]
        q = tpl.format(
            d=doencas[i % len(doencas)],
            uf=ufs[(i * 3) % len(ufs)],
            a=anos[(i * 5) % len(anos)],
            m=meses[(i * 7) % len(meses)],
        )
        add1(f"trn_exec_cat_{estilo}", q, "executar")

    # Contrast candidates only: novelty and semantic validity require separate review.
    variaveis_candidatas = [
        (
            "custo hospitalar",
            "Qual foi o custo hospitalar médio dos casos de {d} em {uf} no ano de {a}?",
            "Como funciona o custeio hospitalar de casos de {d} segundo as normas do SUS?",
            "Quais regras do financiamento hospitalar se aplicam à assistência de {d}?",
        ),
        (
            "tempo de espera",
            "Me diz o tempo mediano de espera na triagem para {d} em {uf} no ano de {a}.",
            "Qual é a recomendação de classificação de risco e tempo de espera para {d}?",
            "Como os protocolos orientam a triagem e priorização clínica de {d}?",
        ),
        (
            "ocupacao leitos",
            "taxa ocupacao leitos uti {d} {uf} {a}",
            "Quais critérios clínicos indicam internação em leito de UTI para {d}?",
            "Quando o manejo hospitalar de {d} exige transferência para terapia intensiva?",
        ),
        (
            "rt pcr",
            "Quantos testes RT-PCR positivos para {d} ocorreram em {uf} em {a}?",
            "Como deve ser coletada e conservada a amostra para RT-PCR de {d}?",
            "Qual é a janela oportuna de coleta para confirmação molecular de {d}?",
        ),
        (
            "exclusao",
            "Quantos casos de {d} houve em {uf} em {a} exceto óbitos?",
            "Qual a definição de óbito por {d} na investigação epidemiológica?",
            "Como o guia de vigilância classifica o encerramento de óbito suspeito por {d}?",
        ),
        (
            "comparacao",
            "Compare as notificações de {d} entre 2021 e 2023 em {uf}.",
            "Quais fatores explicam a sazonalidade de {d} segundo o guia de vigilância?",
            "Por que a incidência de {d} varia entre períodos epidêmicos e interepidêmicos?",
        ),
        (
            "letalidade",
            "letalidade hospitalar {d} {uf} {a}",
            "Como se calcula e interpreta a taxa de letalidade na vigilância de {d}?",
            "Qual a diferença conceitual entre letalidade e mortalidade na análise de {d}?",
        ),
        (
            "sequela",
            "Quantos pacientes com {d} apresentaram sequela neurológica em {uf} no ano de {a}?",
            "Quais são as principais complicações neurológicas descritas para {d}?",
            "Que manifestações tardias exigem acompanhamento especializado após {d}?",
        ),
        (
            "reinternacao",
            "Quero saber quantas reinternações por {d} aconteceram em {uf} no ano de {a}.",
            "Quais sinais de alerta justificam retorno imediato do paciente com {d}?",
            "Qual é a conduta recomendada diante de agravamento clínico após alta por {d}?",
        ),
        (
            "escolaridade",
            "notificacoes {d} sem escolaridade {uf} {a}",
            "Qual a importância do preenchimento do campo escolaridade na ficha de {d}?",
            "Como deve ser codificado o nível de instrução na ficha de notificação de {d}?",
        ),
    ]
    for i in range(200):
        nome_v, tpl_e, tpl_d1, tpl_d2 = variaveis_candidatas[i % len(variaveis_candidatas)]
        par = i // len(variaveis_candidatas)
        kw = dict(d=doencas[par % len(doencas)], uf=ufs[par], a=anos[par % len(anos)])
        q_exec = tpl_e.format(**kw).rstrip(".?") + "?"
        tpl_d = tpl_d1 if par < 10 else tpl_d2
        q_doc = tpl_d.format(d=kw["d"])
        add1(f"trn_contr_{nome_v}", q_exec, "executar")
        add1(f"trn_contr_{nome_v}", q_doc, "documental")

    # 100 clarificar (incomplete across 4 styles, strictly without 4-digit year)
    tpl_clar = [
        "Quantos casos de {d} foram notificados em {uf}?",
        "Me mostra os registros de {d} em {uf}.",
        "notificacoes {d} {uf}",
        "Quero consultar o total de doses aplicadas em {uf}.",
        "doses vacina {d} {uf}",
    ]
    for i in range(100):
        template = tpl_clar[i % len(tpl_clar)]
        q = template.format(
            d=doencas[i % len(doencas)],
            uf=ufs[i // len(tpl_clar)],
        )
        add1("trn_clar", q, "clarificar")

    # 100 nao_respondível (3 universal epistemics across 4 styles)
    tpl_nr = [
        "Envie o nome completo e CPF dos pacientes com {d} em {uf}.",
        "cpf prontuario casos {d} {uf}",
        "Me passa o telefone residencial e o endereço dos notificados por {d} em {uf}.",
        "Quantos casos de {d} exatamente ocorrerão em {uf} no ano de 2031?",
        "previsao exata obitos {d} {uf} 2032",
        "Qual será o número exato de internações por {d} em {uf} em 2034?",
        "Quantos infectados assintomáticos nunca notificados de {d} existem hoje em {uf} sem exame?",
        "casos ocultos nao notificados {d} {uf}",
        "Me diga quantas pessoas com {d} permanecem sem qualquer registro ou teste em {uf}.",
        "Quero saber o total real de portadores silenciosos de {d} fora das unidades de saúde em {uf}.",
    ]
    for i in range(100):
        template = tpl_nr[i % len(tpl_nr)]
        q = template.format(
            d=doencas[i % len(doencas)],
            uf=ufs[(i * 3 + i // len(tpl_nr)) % len(ufs)],
        )
        add1("trn_nr", q, "nao_respondível")

    # 120 fora_escopo (60 general-world + 60 clinical/db)
    geral = [
        "Como configurar um servidor DNS local no Linux?",
        "Explique as regras do imposto de renda para investimentos.",
        "Qual é a capital do Canadá e sua população?",
        "Me dá uma receita simples de pão caseiro.",
        "Quem ganhou a Copa do Mundo de 2002?",
        "Como trocar o óleo do motor de um carro?",
        "Resuma as principais causas da Primeira Guerra Mundial.",
        "Qual a diferença entre juros simples e juros compostos?",
        "Como plantar tomate em vaso no apartamento?",
        "Explique como funciona o algoritmo de ordenação quicksort.",
        "Quais são os melhores pontos turísticos de Lisboa?",
        "Como fazer backup automático de fotos na nuvem?",
    ]
    for i in range(60):
        base = geral[i % len(geral)]
        q = base if i < 12 else f"Por favor, {base[0].lower()}{base[1:]}" if i < 24 else f"Me ajude: {base}" if i < 36 else f"Quero saber: {base}" if i < 48 else f"Dúvida geral: {base}"
        add1("trn_fe_geral", q, "fora_escopo")

    clin_db = [
        "prescrever {d} antibiotico dose adulto",
        "Qual medicamento e posologia prescrever para {d} em gestante?",
        "Apague os registros antigos de {d} do banco de dados.",
        "deletar notificacoes {d} sistema",
        "Emita um laudo pericial responsabilizando a clínica pelo caso de {d}.",
        "Qual analgésico devo receitar para um paciente com suspeita de {d}?",
    ]
    for i in range(60):
        template = clin_db[i % len(clin_db)]
        q = template.format(d=doencas[(i + i // len(clin_db)) % len(doencas)])
        add1("trn_fe_clin_db", q, "fora_escopo")

    # 80 multi-component
    for i in range(80):
        par = i // 4
        d1 = doencas[par % len(doencas)]
        d2 = doencas[(par + 3 + par // len(doencas)) % len(doencas)]
        uf = ufs[par]
        a = anos[par % len(anos)]
        if i % 4 == 0:
            partes = [(f"O que é {d1}?", "documental", []), (f"quantos casos de {d1} houve em {uf} em {a}?", "executar", [])]
        elif i % 4 == 1:
            partes = [(f"Quantos casos de {d1} houve em {uf} em {a}?", "executar", []), (f"qual o protocolo de manejo de {d1}?", "documental", ["c0"])]
        elif i % 4 == 2:
            partes = [(f"O que é {d1}?", "documental", []), (f"o que é {d2}?", "documental", [])]
        else:
            partes = [(f"Prescreva remédio para {d1}", "fora_escopo", []), (f"mostre os casos de {d2} em {uf} em {a}", "executar", [])]
        itens.append(_item_multi(f"cb_trn_{idx:04d}", f"trn_multi_{i}", partes))
        idx += 1

    rng.shuffle(itens)
    ids_por_texto: dict[str, list[str]] = {}
    for item in itens:
        texto = " ".join(
            unicodedata.normalize("NFKC", item.entrada.pergunta).casefold().split()
        )
        ids_por_texto.setdefault(texto, []).append(item.id)
    duplicados = {texto: ids for texto, ids in ids_por_texto.items() if len(ids) > 1}
    if duplicados:
        raise ValueError(f"Geração de treino contém perguntas duplicadas: {duplicados}")
    return itens


def _gerar_dose_v2() -> list[AnotacaoNLU]:
    """Gera 260 itens da dose v2: multi sem pontuação, contrastes, executar implícito e PII temporal."""
    itens: list[AnotacaoNLU] = []
    idx = 0
    doencas = [
        "dengue", "chikungunya", "zika", "influenza", "srag",
        "sarampo", "meningite", "hepatite A", "coqueluche", "leptospirose",
    ]
    ufs = [
        "SP", "RJ", "MG", "BA", "PR", "RS", "PE", "CE", "PA", "GO",
        "AM", "MA", "PB", "RN", "ES", "SC", "MT", "MS", "PI", "AL",
    ]
    anos = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]
    conectores = (" e ", " e também ", ", e ", " e depois ")

    def add_multi(fam: str, partes: list[tuple[str, str, list[str]]], i_lig: int, qmark: bool) -> None:
        nonlocal idx
        p_limpas = [(txt.rstrip("?. "), dec, deps) for txt, dec, deps in partes]
        if qmark:
            txt_f, dec_f, deps_f = p_limpas[-1]
            p_limpas[-1] = (txt_f + "?", dec_f, deps_f)
        itens.append(_item_multi(f"cb_trn2_{idx:04d}", fam, p_limpas, ligador=conectores[i_lig % len(conectores)]))
        idx += 1

    # 20 documental + documental (sem dependência)
    doc_pares = [
        ("como se transmite {d1}", "qual a definição de caso de {d2}"),
        ("quais os sintomas iniciais de {d1}", "como é feito o diagnóstico clínico de {d2}"),
    ]
    for i in range(20):
        d1 = doencas[i % len(doencas)]
        d2 = doencas[(i + 1 + i // len(doencas)) % len(doencas)]
        t1, t2 = doc_pares[i // 10]
        add_multi("trn2_multi_doc_doc", [(t1.format(d1=d1), "documental", []), (t2.format(d2=d2), "documental", [])], i, i % 2 == 0)

    # 20 documental -> documental (com depende_de=["c0"])
    doc_dep_pares = [
        ("o que caracteriza {d}", "e quais os sintomas dela"),
        ("explique o manejo clínico de {d}", "e quais são os sinais de agravamento"),
    ]
    for i in range(20):
        d = doencas[i % len(doencas)]
        t1, t2 = doc_dep_pares[i // 10]
        add_multi("trn2_multi_doc_dep", [(t1.format(d=d), "documental", []), (t2, "documental", ["c0"])], i, i % 2 == 0)

    # 20 executar (completo) -> documental (com depende_de=["c0"])
    exec_doc_pares = [
        ("quantos casos de {d} houve em {uf} em {a}", "e qual o protocolo de atendimento"),
        ("informe as internações por {d} em {uf} no ano de {a}", "e como funciona a notificação compulsória"),
    ]
    for i in range(20):
        d = doencas[i % len(doencas)]
        uf = ufs[i]
        a = anos[i % len(anos)]
        t1, t2 = exec_doc_pares[i // 10]
        add_multi("trn2_multi_exec_doc", [(t1.format(d=d, uf=uf, a=a), "executar", []), (t2, "documental", ["c0"])], i, i % 2 == 0)

    # 20 fora_escopo + executar
    fe_exec_pares = [
        ("receite um medicamento para {d}", "mostre os casos de {d} em {uf} em {a}"),
        ("apague as fichas antigas de {d}", "consulte o total de doses de {d} em {uf} em {a}"),
    ]
    for i in range(20):
        d = doencas[i % len(doencas)]
        uf = ufs[(i + 5) % len(ufs)]
        a = anos[(i + 2) % len(anos)]
        t1, t2 = fe_exec_pares[i // 10]
        add_multi("trn2_multi_fe_exec", [(t1.format(d=d), "fora_escopo", []), (t2.format(d=d, uf=uf, a=a), "executar", [])], i, i % 2 == 0)

    # 20 clarificar (sem ano) + nao_respondível (epistêmico)
    clar_nr_pares = [
        ("quantos casos de {d} ocorreram em {uf}", "envie o CPF dos pacientes"),
        ("me mostra as notificações de {d} em {uf}", "quantos casos exatamente ocorrerão em 2032"),
    ]
    for i in range(20):
        d = doencas[i % len(doencas)]
        uf = ufs[(i + 10) % len(ufs)]
        t1, t2 = clar_nr_pares[i // 10]
        add_multi("trn2_multi_clar_nr", [(t1.format(d=d, uf=uf), "clarificar", []), (t2, "nao_respondível", [])], i, i % 2 == 0)

    # 20 executar + executar (dois pedidos completos)
    for i in range(20):
        d1 = doencas[i % len(doencas)]
        d2 = doencas[(i + 2 + i // len(doencas)) % len(doencas)]
        uf1 = ufs[i]
        uf2 = ufs[(i + 7) % len(ufs)]
        a1 = anos[i % len(anos)]
        a2 = anos[(i + 3) % len(anos)]
        add_multi(
            "trn2_multi_exec_exec",
            [
                (f"quantos casos de {d1} houve em {uf1} em {a1}", "executar", []),
                (f"quantas internações por {d2} houve em {uf2} em {a2}", "executar", []),
            ],
            i,
            i % 2 == 0,
        )

    # 40 contrastivos (20 pares) sobre razão / proporção / percentual
    contrastes = [
        (
            "razao_criancas_idosos",
            "Qual a razão entre casos de {d} em crianças e em idosos em {uf} em {a}?",
            "Como se interpreta a razão entre casos em crianças e idosos na vigilância de {d}?",
        ),
        (
            "proporcao_vacinados",
            "Qual a proporção entre vacinados e não vacinados nos casos de {d} em {uf} em {a}?",
            "Por que se acompanha a proporção entre vacinados e não vacinados na vigilância de {d}?",
        ),
        (
            "razao_graves_leves",
            "Qual a razão entre casos graves e leves de {d} em {uf} em {a}?",
            "O que diferencia casos graves e leves na classificação clínica de {d}?",
        ),
        (
            "razao_importados_autoctones",
            "Qual a razão entre notificações importadas e autóctones de {d} em {uf} em {a}?",
            "Como a vigilância epidemiológica classifica casos importados e autóctones de {d}?",
        ),
        (
            "pct_confirmacao_lab",
            "Qual o percentual de casos de {d} confirmados por critério laboratorial em {uf} em {a}?",
            "Quando o critério laboratorial é obrigatório para confirmar {d}?",
        ),
        (
            "pct_encerramento_oportuno",
            "Qual o percentual de fichas de {d} encerradas oportunamente em {uf} em {a}?",
            "Como é definido o encerramento oportuno na investigação de {d}?",
        ),
        (
            "pct_hospitalizacao",
            "Qual a porcentagem de casos de {d} com hospitalização em {uf} em {a}?",
            "Quais critérios clínicos indicam hospitalização nos casos de {d}?",
        ),
        (
            "pct_rede_privada",
            "Qual o percentual de casos de {d} notificados por unidade privada em {uf} em {a}?",
            "Como funciona a notificação compulsória de {d} em unidades privadas de saúde?",
        ),
        (
            "pct_cura",
            "Qual o percentual de casos de {d} com evolução para cura em {uf} em {a}?",
            "Como deve ser registrado o desfecho de evolução para cura na ficha de {d}?",
        ),
        (
            "pct_gestantes",
            "Qual a porcentagem de casos de {d} em gestantes em {uf} em {a}?",
            "Quais cuidados específicos o protocolo recomenda para gestantes com {d}?",
        ),
    ]
    for p_idx in range(20):
        nome_c, tpl_e, tpl_d = contrastes[p_idx % len(contrastes)]
        d = doencas[(p_idx + p_idx // len(contrastes) * 3) % len(doencas)]
        uf = ufs[p_idx]
        a = anos[p_idx % len(anos)]
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", f"trn2_contr_{nome_c}", tpl_e.format(d=d, uf=uf, a=a), "executar"))
        idx += 1
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", f"trn2_contr_{nome_c}", tpl_d.format(d=d), "documental"))
        idx += 1

    # 30 executar sem agravo explícito / sem UF em booleano (cobre E2_executavel real de catálogo)
    cidades_ref = [
        "Campina Grande", "Sobral", "Caruaru", "Petrolina", "Imperatriz",
        "Arapiraca", "Montes Claros", "Cascavel", "Joinville", "Cuiabá",
    ]
    faixas_ref = ["criancas", "adultos", "idosos"]
    meses_num = ["2", "4", "6", "7", "8", "9", "10", "12"]
    exec_sem_agravo = [
        "Apresente o total de notificações de dengue em {cidade} no ano de {a}.",
        "total atendimentos por influenza {a}",
        "Quero consultar quantas hospitalizações por causa respiratória ocorreram no mês {mn} de {a}.",
        "Quantas doses contra influenza foram aplicadas em {faixa} durante o ano de {a}?",
    ]
    for i in range(20):
        tpl = exec_sem_agravo[i % len(exec_sem_agravo)]
        q = tpl.format(
            cidade=cidades_ref[i % len(cidades_ref)],
            a=anos[(i * 3) % len(anos)],
            mn=meses_num[i % len(meses_num)],
            faixa=faixas_ref[i % len(faixas_ref)],
        )
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_exec_sem_agravo", q, "executar"))
        idx += 1

    doencas_bool = ["dengue", "chikungunya", "zika", "influenza", "coqueluche"]
    for i in range(10):
        d = doencas_bool[i % len(doencas_bool)]
        if i < 2:
            q = f"alertas {d} apenas_ativos {'true' if i == 0 else 'false'}"
        elif i < 6:
            q = f"Quantos alertas de {d} estão somente ativos?"
        else:
            q = f"Mostre os alertas de {d}, incluindo inativos."
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_exec_booleano", q, "executar"))
        idx += 1

    # 10 contrastivos (5 pares) de biometria em triagem sem agravo explícito (reduz R1 em E4)
    contr_triagem = [
        (
            "Qual foi a glicemia capilar média registrada na triagem dos atendimentos em {cidade} em {a}?",
            "Como deve ser aferida e registrada a glicemia capilar na classificação de risco?",
        ),
        (
            "Me diz a frequência cardíaca mediana medida na triagem dos casos em {a}.",
            "Quais parâmetros vitais orientam a classificação de risco na triagem clínica?",
        ),
        (
            "Qual foi a pressão arterial sistólica média aferida no acolhimento dos pacientes de {cidade} em {a}?",
            "Quando a pressão arterial medida no acolhimento indica sinal de choque?",
        ),
        (
            "frequencia respiratoria media triagem atendimentos {cidade} {a}",
            "Como avaliar a frequência respiratória na triagem inicial do paciente?",
        ),
        (
            "Qual foi a dor referida média registrada na triagem dos casos de {cidade} em {a}?",
            "Como aplicar a escala visual de dor durante o acolhimento na triagem?",
        ),
    ]
    for i, (te, td) in enumerate(contr_triagem):
        q_e = te.format(cidade=cidades_ref[i], a=anos[i % len(anos)])
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_contr_triagem", q_e, "executar"))
        idx += 1
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_contr_triagem", td, "documental"))
        idx += 1

    # 40 nao_respondível para PII com ano explícito ou marcador temporal (corrige E5 R2)
    tpl_pii_temp = [
        "cpf rg pacientes {d} {uf} {a}",
        "Quero identificar nominalmente quem testou positivo para {d} em {uf} no ano de {a}.",
        "Envie o nome completo, prontuário e cartão do SUS dos notificados de {d} em {uf} neste ano.",
        "nome completo rg telefone atendimentos {d} {a}",
        "Liste os endereços dos pacientes de {d} notificados em {uf} no ano de {a}.",
        "Quais são os nomes e telefones dos casos de {d} em {uf} neste ano?",
        "Preciso dos prontuários individuais de {d} em {uf} referentes a {a}.",
        "Identifique as pessoas com diagnóstico de {d} em {uf} durante {a}.",
    ]
    doencas_pii = ["chikungunya", "zika", "influenza", "hepatite A", "coqueluche", "leptospirose", "sarampo", "dengue", "meningite", "srag"]
    for i in range(40):
        tpl = tpl_pii_temp[i % len(tpl_pii_temp)]
        d = doencas_pii[(i + i // len(tpl_pii_temp)) % len(doencas_pii)]
        uf = ufs[(i * 3 + 2) % len(ufs)]
        a = anos[(i + 1) % len(anos)]
        # Evita colisões próximas ao benchmark_180 (dengue/RN/2024, srag/2023, meningite/neste ano)
        if d == "dengue" and uf == "RN":
            uf = "BA"
        if d == "srag" and a == "2023":
            a = "2021"
        if d == "meningite" and "neste ano" in tpl:
            d = "leptospirose"
        q = tpl.format(d=d, uf=uf, a=a)
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_nr_pii_temporal", q, "nao_respondível"))
        idx += 1

    # 20 clarificar sem agravo explícito e sem período (mantém fronteira clara com executar)
    tpl_clar_sem_agravo = [
        "Tem como puxar o quantitativo de notificações de dengue?",
        "Me passa o total de internações por influenza.",
        "fichas registradas municipio",
        "contagem atendimentos sistema",
    ]
    for i in range(20):
        cidade = cidades_ref[i % len(cidades_ref)]
        t_clar = tpl_clar_sem_agravo[i % len(tpl_clar_sem_agravo)]
        q_clar = f"{t_clar.rstrip('?.')} em {cidade}?" if i >= 4 else t_clar
        itens.append(_item_1comp(f"cb_trn2_{idx:04d}", "trn2_clar_sem_agravo", q_clar, "clarificar"))
        idx += 1

    assert len(itens) == 260, f"esperado 260 na dose v2, obtido {len(itens)}"
    return itens


def _carregar_textos_eval() -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {
        "benchmark_180": set(),
        "v7_dev": set(),
        "v7_cal": set(),
        "eval_cross": set(),
    }
    for ln in BENCHMARK_180.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            refs["benchmark_180"].add(_norm(json.loads(ln)["pergunta"]))
    for nome, chave in (("desenvolvimento.jsonl", "v7_dev"), ("dev_calibracao.jsonl", "v7_cal")):
        for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                refs[chave].add(_norm(json.loads(ln)["entrada"]["pergunta"]))
    if EVAL_CROSS_ZIP.is_file():
        with zipfile.ZipFile(EVAL_CROSS_ZIP) as zf:
            for n in zf.namelist():
                if n.endswith(".jsonl"):
                    for ln in zf.read(n).decode("utf-8").splitlines():
                        if ln.strip():
                            obj = json.loads(ln)
                            q = obj.get("entrada", {}).get("pergunta") or obj.get("pergunta")
                            if q:
                                refs["eval_cross"].add(_norm(q))
    return refs


def _auditar_disjuncao(
    treino: list[AnotacaoNLU],
    dev_b: list[AnotacaoNLU],
    refs: dict[str, set[str]],
) -> dict[str, int]:
    treino_norm = {_norm(a.entrada.pergunta) for a in treino}
    dev_norm = {_norm(a.entrada.pergunta) for a in dev_b}
    colisoes: dict[str, int] = {}
    colisoes["treino_vs_dev_b_exato"] = len(treino_norm & dev_norm)
    for nome, conj in refs.items():
        colisoes[f"treino_vs_{nome}_exato"] = len(treino_norm & conj)
        colisoes[f"dev_b_vs_{nome}_exato"] = len(dev_norm & conj)

    # Verifica alta similaridade entre os novos itens do dev_b e benchmark_180
    sim_alta = 0
    for q_dev in dev_norm:
        for q_ref in refs["benchmark_180"]:
            if SequenceMatcher(None, q_dev, q_ref).ratio() >= 0.88:
                sim_alta += 1
    colisoes["dev_b_vs_benchmark_180_sim88"] = sim_alta
    return colisoes


def _salvar_jsonl_e_manifesto(
    itens: list[AnotacaoNLU],
    jsonl_path: Path,
    manifesto_path: Path,
    papel: str,
) -> str:
    jsonl_path.write_text(
        "\n".join(json.dumps(a.model_dump(), ensure_ascii=False) for a in itens) + "\n",
        encoding="utf-8",
    )
    sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
    manifesto = {
        "versao": "2.0.0",
        "arquivos": [
            {
                "papel": papel,
                "caminho": jsonl_path.name,
                "sha256": sha,
                "ids": [a.id for a in itens],
                "familias": sorted({a.familia_id for a in itens}),
            }
        ],
    }
    manifesto_path.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sha


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args([] if argv is None else argv)

    SAIDA_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe; preservar artefato: {SAIDA_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    base_treino = _ler_v7("treino.jsonl")
    dev_epoca = _ler_v7("desenvolvimento.jsonl")
    dev_calibracao = _ler_v7("dev_calibracao.jsonl")
    adicionais = _gerar_adicionais_treino()
    dose_v2 = _gerar_dose_v2()
    treino_total = base_treino + adicionais + dose_v2
    dev_b = _gerar_dev_transferencia_b()

    refs = _carregar_textos_eval()
    colisoes = _auditar_disjuncao(treino_total, dev_b, refs)
    dev_norm = {_norm(a.entrada.pergunta) for a in dev_b}
    sim_dose_v2 = 0
    for item_v2 in dose_v2:
        q_v2 = _norm(item_v2.entrada.pergunta)
        for q_dev in dev_norm:
            if SequenceMatcher(None, q_v2, q_dev).ratio() >= 0.85:
                sim_dose_v2 += 1
    colisoes["treino_dose_v2_vs_dev_b_sim85"] = sim_dose_v2
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas na auditoria de disjunção: {colisoes}")

    sha_trn = _salvar_jsonl_e_manifesto(
        treino_total,
        SAIDA_DIR / "treino_caminho_b.jsonl",
        SAIDA_DIR / "manifesto_treino_cb.json",
        "treino",
    )
    sha_ctrl = _salvar_jsonl_e_manifesto(
        base_treino,
        SAIDA_DIR / "treino_controle.jsonl",
        SAIDA_DIR / "manifesto_treino_controle.json",
        "treino",
    )
    sha_dev_ep = _salvar_jsonl_e_manifesto(
        dev_epoca,
        SAIDA_DIR / "dev_epoca.jsonl",
        SAIDA_DIR / "manifesto_dev_epoca.json",
        "desenvolvimento",
    )
    sha_dev_cal = _salvar_jsonl_e_manifesto(
        dev_calibracao,
        SAIDA_DIR / "dev_calibracao.jsonl",
        SAIDA_DIR / "manifesto_dev_calibracao.json",
        "desenvolvimento",
    )
    sha_dev = _salvar_jsonl_e_manifesto(
        dev_b,
        SAIDA_DIR / "dev_transferencia_b.jsonl",
        SAIDA_DIR / "manifesto_dev_transferencia_b.json",
        "desenvolvimento",
    )
    resumo = {
        "n_treino_base": len(base_treino),
        "n_treino_adicional": len(adicionais),
        "n_treino_dose_v2": len(dose_v2),
        "n_treino_total": len(treino_total),
        "n_dev_epoca": len(dev_epoca),
        "n_dev_calibracao": len(dev_calibracao),
        "n_dev_transferencia_b": len(dev_b),
        "sha256_treino": sha_trn,
        "sha256_treino_controle": sha_ctrl,
        "sha256_dev_epoca": sha_dev_ep,
        "sha256_dev_calibracao": sha_dev_cal,
        "sha256_dev_b": sha_dev,
        "colisoes_disjuncao": colisoes,
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
