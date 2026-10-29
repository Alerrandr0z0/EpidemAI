import pytest
from pydantic import ValidationError

from epidemai.vocabulario import (
    BAIRRO_LABELS,
    CATALOGO_METRICAS,
    CATALOGO_VERSAO,
    CONFIRMED_CLASSI_FIN,
    CONTRATO_VERSAO,
    DEATH_OUTCOMES,
    DefinicaoMetrica,
    DimensaoID,
    Escopo,
    MISSING_BAIRRO_LABEL,
    MetricaID,
    ModeloFechado,
    NOMES_CLASSI_FIN,
    OFFICIAL_BAIRROS,
    Ordenacao,
    RURAL_AGGREGATE_LABEL,
    RURAL_KEYWORDS,
    SUB_BAIRRO_TO_BAIRRO_MAP,
    VALID_CLASSI_FIN,
    VENTILACAO_CODES,
    _ModeloFechado,
    _canonical_bairro,
    _sem_acento,
    _sql_lista,
    canonical_bairro,
    sem_acento,
    sql_lista,
)


def test_canonicaliza_sub_localidades_rurais():
    for entrada in ("ZONA RURAL", "AREA RURAL", "SITIO MAISA"):
        assert canonical_bairro(entrada) == "AREA RURAL DE MOSSORO"


def test_bairro_desconhecido_falha_fechado():
    with pytest.raises(ValueError):
        canonical_bairro("CENTROO")


def test_bairro_vazio_falha_fechado():
    with pytest.raises(ValueError):
        canonical_bairro("   ")


def test_canonicaliza_sub_bairros_e_oficiais():
    assert canonical_bairro("Centro") == "CENTRO"
    assert canonical_bairro("Cigano") == "ABOLICOES"
    assert canonical_bairro("Nao Informado") == "NAO INFORMADO"


def test_catalogo_cobre_as_nove_metricas():
    assert {m.value for m in MetricaID} <= set(CATALOGO_METRICAS)
    assert {d.value for d in DimensaoID}  # enum não vazio
    assert "CENTRO" in OFFICIAL_BAIRROS
    assert len(CATALOGO_METRICAS) == 9
    for m in MetricaID:
        definicao = CATALOGO_METRICAS[m.value]
        assert isinstance(definicao, DefinicaoMetrica)


def test_constantes_vigilancia_e_territorio():
    assert CONTRATO_VERSAO == "0.1.0"
    assert CATALOGO_VERSAO == "v0.1"
    assert DEATH_OUTCOMES == {2}
    assert CONFIRMED_CLASSI_FIN == {1, 5}
    assert VENTILACAO_CODES == {1, 2}
    assert VALID_CLASSI_FIN == {1, 2, 3, 4, 5}
    assert NOMES_CLASSI_FIN[1] == "Influenza"
    assert RURAL_AGGREGATE_LABEL == "AREA RURAL DE MOSSORO"
    assert MISSING_BAIRRO_LABEL == "NAO INFORMADO"
    assert len(OFFICIAL_BAIRROS) > 0
    assert len(SUB_BAIRRO_TO_BAIRRO_MAP) > 0
    assert RURAL_AGGREGATE_LABEL in BAIRRO_LABELS
    assert "RURAL" in RURAL_KEYWORDS


def test_sem_acento_e_sql_lista():
    assert sem_acento("Mossoró") == "Mossoro"
    assert sem_acento("São Paulo") == "Sao Paulo"
    assert sql_lista(["a", "b'c"]) == "'a', 'b'c'"


def test_escopo_e_ordenacao_pydantic():
    escopo = Escopo(agravo="srag", territorio="mossoro", fonte="2A")
    assert escopo.agravo == "SRAG"
    assert escopo.territorio == "Mossoró"
    assert escopo.fonte == "2A"

    with pytest.raises(ValidationError):
        Escopo(campo_desconhecido="invalido")

    ord_default = Ordenacao()
    assert ord_default.campo == "valor"
    assert ord_default.direcao == "desc"

    with pytest.raises(ValidationError):
        Ordenacao(direcao="invalido")


def test_compatibilidade_aliases():
    assert _canonical_bairro is canonical_bairro
    assert _sem_acento is sem_acento
    assert _ModeloFechado is ModeloFechado
    assert _sql_lista is sql_lista


def test_consulta_star_import():
    import epidemai.consulta as mod
    for name in mod.__all__:
        assert hasattr(mod, name), f"consulta.__all__ define {name} inexistente"
