import pytest

from epidemai.resolvedor import resolver_consulta_analitica
from epidemai.estado_conversacional import resolver_turno_com_historico


def test_sem_encoder(monkeypatch):
    from dataset_analitico import semantica_legada as semantica

    def proibido(*args, **kwargs):
        raise AssertionError("BiEncoder não pode participar da parametrização")

    monkeypatch.setattr(semantica, "obter_classificador_semantico", proibido)
    monkeypatch.setattr(semantica.ClassificadorSemanticoBiEncoder, "classificar_intencao", proibido)
    spec, _, erro = resolver_consulta_analitica("quantos casos em 2022?")
    assert spec is not None and erro is None
    res = resolver_turno_com_historico(
        "E mulheres?", [{"role": "user", "content": "Quantos óbitos em 2022?"}]
    )
    assert res.spec is not None
    assert res.spec.filtros.sexo == "F"
    assert res.spec.metrica.value == "obitos_totais"


@pytest.mark.parametrize("texto", [
    "qual a incidência em 2022?",
    "quantos casos não vacinados em 2022?",
    "quantos casos sem UTI em 2022?",
    "quantos casos no Centro e Abolição em 2022?",
    "quantos casos entre homens e mulheres em 2022?",
    "quantos casos entre 70 e 20 anos?",
    "quantos casos com 130 anos?",
    "quantos casos no primeiro semestre?",
    "série anual de casos",
    "taxa de mortalidade em 2022",
    "proporção de óbitos entre notificados",
    "letalidade entre notificados",
    "quantos casos e óbitos em 2022?",
    "quantos casos com marcador desconhecido?",
])
def test_recusa_sem_ampliar(texto):
    spec, _, erro = resolver_consulta_analitica(texto)
    assert spec is None
    assert erro is not None


@pytest.mark.parametrize("texto", [
    "quantos casos em 2022?",
    "letalidade entre casos encerrados em 2022",
    "taxa de UTI entre hospitalizados em 2022",
])
def test_catalogo(texto):
    spec, sobras, erro = resolver_consulta_analitica(texto)
    assert spec is not None
    assert sobras == []
    assert erro is None


@pytest.mark.parametrize("texto", [
    "E sem UTI?", "E com 130 anos?", "E incidência?", "E no primeiro semestre?",
    "E homens e mulheres?",
])
def test_merge_nao_ressuscita_recusa(texto):
    res = resolver_turno_com_historico(
        texto, [{"role": "user", "content": "Quantos casos em 2022?"}]
    )
    assert res.spec is None


@pytest.mark.parametrize("texto", [
    "quantos óbitos em UTI em 2022?",
    "letalidade entre casos confirmados em 2022",
    "quantos casos menores de 18 anos em 2022?",
    "quantos casos com 22 anos e 40 anos",
    "quantos casos entre 2021 e 2023",
    "percentual de casos encerrados em 2022",
    "quantos casos encerrados em 2022?",
    "quantos casos de covid e influenza em 2022?",
    "quantos casos com -22 anos?",
    "quantos casos de 2021 a 2023?",
    "quantos casos entre homem e mulheres?",
    "quantos casos entre homens e mulher?",
    "quantos óbitos e casos em 2022?",
    "quantos casos por mês em 2022?",
])
def test_combinacoes_nao_representadas(texto):
    assert resolver_consulta_analitica(texto)[0] is None


def test_percentual_eliptico_nao_herda_contagem():
    res = resolver_turno_com_historico("E percentual de óbitos?", [
        {"role": "user", "content": "Quantos casos em 2022?"}])
    assert res.spec is None
    assert resolver_turno_com_historico("E proporção de casos?", [
        {"role": "user", "content": "Quantos casos em 2022?"}]).spec is None


def test_recusa_e_barreira_contextual():
    res = resolver_turno_com_historico("E mulheres?", [
        {"role": "user", "content": "Quantos casos em 2022?"},
        {"role": "user", "content": "Quantos casos sem UTI?"},
    ])
    assert res.spec is None
