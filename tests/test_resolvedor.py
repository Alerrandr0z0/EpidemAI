from epidemai.resolvedor import resolver_consulta_analitica, dividir_oracoes
from epidemai.query_spec import QuerySpec


def test_resolvedor_e_dividir_oracoes():
    spec, sobras, erro = resolver_consulta_analitica("quantos óbitos em 2022?")
    assert isinstance(spec, QuerySpec) and erro is None
    assert len(dividir_oracoes("Casos em 2022. E óbitos em 2023.")) == 2
