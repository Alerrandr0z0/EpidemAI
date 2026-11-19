import pytest

from epidemai.parametrizacao import parametrizar_span
from epidemai.resolvedor import resolver_consulta_analitica


@pytest.mark.parametrize("texto", [
    "quantos casos por idade em 2022?",
    "quantos casos por sexo e por bairro em 2022?",
    "quantos casos com 22 anos ate 30?",
    "casos quantos em 2022?",
    "quantos em casos 2022?",
    "quantos casos com >22 anos?",
    "quantos casos com 22+ anos?",
    "quantos casos com - 22 anos?",
])
def test_producao_incompleta_nao_materializa(texto):
    assert resolver_consulta_analitica(texto)[0] is None


def test_slots_materializados_sao_os_consumidos(monkeypatch):
    from epidemai import extrasor_slots
    monkeypatch.setattr(extrasor_slots, "extrair_slots_fechados",
        lambda *args: pytest.fail("não reinterpretar o texto"))
    p = parametrizar_span("Quantos casos de mulheres com 22 anos em 2022?")
    assert p.erro is None
    assert p.filtros.sexo == "F"
    assert p.filtros.idade_anos == 22
    assert p.filtros.anos_epi == [2022]
    assert p.consumidos
    spec, _, erro = resolver_consulta_analitica("Quantos casos de mulheres com 22 anos em 2022?")
    assert erro is None
    assert spec.filtros.sexo == p.filtros.sexo


@pytest.mark.parametrize("texto", [
    "Quantos casos de SRAG foram notificados em Mossoró ao todo?",
    "Quantos casos de COVID-19 foram confirmados no total?",
    "Quantos pacientes foram internados em UTI?",
    "Quantos casos ocorreram no primeiro semestre de 2021?",
    "Qual é letalidade acumulada atual?",
])
def test_producoes_contextuais_completas(texto):
    assert resolver_consulta_analitica(texto)[0] is not None


def test_operador_estrito_nao_vira_faixa_inclusiva():
    assert resolver_consulta_analitica("Quantos casos acima de 60 anos?")[0] is None
    spec, _, erro = resolver_consulta_analitica("Quantos casos 60 anos ou mais?")
    assert erro is None
    assert spec.filtros.faixa_etaria == "idoso_60_mais"


@pytest.mark.parametrize("texto,metrica", [
    ("Qual o número total de óbitos por SRAG registrados?", "obitos_totais"),
    ("Quantos casos de SRAG foram registrados no bairro Santo Antônio?", "casos_notificados"),
    ("Quantos óbitos por SRAG foram registrados no bairro Santo Antônio?", "obitos_totais"),
    ("qual o total de falecimentos por srag?", "obitos_totais"),
    ("quantos pacientes perderam a vida em 2021?", "obitos_totais"),
    ("quantas vitimas fatais tivemos em mossoro?", "obitos_totais"),
    ("quantas pessoas foram intubadas?", "suporte_ventilatorio"),
    ("quantas intubadas em 2022?", "suporte_ventilatorio"),
    ("quantos entubados em 2022?", "suporte_ventilatorio"),
    ("quantos precisaram usar respirador em 2022?", "suporte_ventilatorio"),
    ("quantos pacientes ficaram no ventilador?", "suporte_ventilatorio"),
    ("quantos foram parar na uti?", "internacoes_uti"),
    ("quantos pacientes graves precisaram de terapia intensiva?", "internacoes_uti"),
    ("quantas pessoas ficaram internadas na uti?", "internacoes_uti"),
    ("qual a porcentagem de internados que precisaram de uti?", "taxa_uti_hospitalizados"),
    ("quantas pessoas foram hospitalizadas no total?", "hospitalizacoes_totais"),
    ("qtos casos de srag tivemos em 2023?", "casos_notificados"),
    ("qnts obitos em 2024?", "obitos_totais"),
    ("me mostra quantos morreram no centro", "obitos_totais"),
    ("quero saber quantos casos tivemos em 2022", "casos_notificados"),
])
def test_aliases_em_producoes_de_evento(texto, metrica):
    spec, _, erro = resolver_consulta_analitica(texto)
    assert erro is None
    assert spec.metrica.value == metrica


@pytest.mark.parametrize("texto", [
    "qual a chance de morrer de srag em mossoro?",
    "qual a taxa de morte entre os infectados?",
    "qtos foram entubados esse ano?",
])
def test_alias_nao_inventa_denominador_ou_tempo(texto):
    assert resolver_consulta_analitica(texto)[0] is None


@pytest.mark.parametrize("texto,limite", [
    ("Qual foi o principal agente etiológico?", 1),
    ("Quais os agentes etiológicos?", None),
])
def test_agente_etiologico_tem_medida_e_ordenacao(texto, limite):
    spec, _, erro = resolver_consulta_analitica(texto)
    assert erro is None
    assert spec.metrica.value == "casos_notificados"
    assert spec.dimensoes[0].campo == "classi_fin"
    assert spec.ordenacao.direcao == "desc"
    assert spec.limite == limite


@pytest.mark.parametrize("texto,dominio", [
    ("Quantos obesos foram internados?", "comorbidade"),
    ("distribuição de casos por raça ou cor", "raca_etnia"),
    ("quantos médicos e enfermeiros foram internados?", "ocupacao"),
    ("quantos casos na UBS do centro?", "unidade_micro"),
    ("quantos casos no cep 59000?", "unidade_micro"),
])
def test_dominios_recusados_tem_diagnostico(texto, dominio):
    spec, dominios, erro = resolver_consulta_analitica(texto)
    assert spec is None
    assert dominio in dominios
    assert erro == "criterios_nao_atendidos"
