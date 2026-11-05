from epidemai.padroes_consulta import (
    _AGRAVOS_SRAG_NUCLEO,
    _OUTROS_AGRAVOS,
    _PADROES_CONCEITUAIS,
    _PADROES_DADOS,
    _PADROES_DOCUMENTAL,
    _TERMOS_SRAG,
    _eh_pergunta_dependente,
    _normalizar_texto,
    mapear_sexo_slot,
    normalizar_bairro_slot,
    tem_intencao_conceitual_ou_documental,
)


def test_normalizar_texto_basico() -> None:
    assert _normalizar_texto("Óbitos em Mossoró!") == "obitos em mossoro!"


def test_intencao_conceitual() -> None:
    assert tem_intencao_conceitual_ou_documental("O que é letalidade?")
    assert not tem_intencao_conceitual_ou_documental("Quantos casos em 2024?")


def test_pergunta_dependente_sem_historico() -> None:
    assert not _eh_pergunta_dependente("E em 2023?", None)


def test_pergunta_dependente_com_historico() -> None:
    historico = [{"role": "user", "content": "Casos de SRAG em 2024"}]
    assert _eh_pergunta_dependente("E em 2023?", historico)


def test_normalizar_bairro_slot() -> None:
    assert normalizar_bairro_slot("  Santo Antônio  ") == "SANTO ANTONIO"
    assert normalizar_bairro_slot("alto do sumaré") == "ALTO DO SUMARE"
    assert normalizar_bairro_slot("Abolições") == "ABOLICOES"
    assert normalizar_bairro_slot("") == ""


def test_mapear_sexo_slot() -> None:
    assert mapear_sexo_slot("masculino") == "M"
    assert mapear_sexo_slot("Homem") == "M"
    assert mapear_sexo_slot("homens") == "M"
    assert mapear_sexo_slot("feminino") == "F"
    assert mapear_sexo_slot("Mulher") == "F"
    assert mapear_sexo_slot("mulheres") == "F"
    assert mapear_sexo_slot("ignorado") == "I"
    assert mapear_sexo_slot("M") == "M"
    assert mapear_sexo_slot("F") == "F"
    assert mapear_sexo_slot("I") == "I"
    assert mapear_sexo_slot("desconhecido") == "DESCONHECIDO"


def test_vocabularios_e_padroes() -> None:
    assert "dengue" in _OUTROS_AGRAVOS
    assert "srag" in _TERMOS_SRAG
    assert "srag" in _AGRAVOS_SRAG_NUCLEO
    assert "gestante" in _TERMOS_SRAG
    assert "gestante" not in _AGRAVOS_SRAG_NUCLEO
    assert len(_PADROES_CONCEITUAIS) > 0
    assert len(_PADROES_DOCUMENTAL) > 0
    assert len(_PADROES_DADOS) > 0
