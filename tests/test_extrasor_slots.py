from epidemai.extrasor_slots import extrair_slots_fechados, normalizar_texto


def test_extrai_bairro_sexo_ano():
    f, dims, ord_, lim = extrair_slots_fechados("mulheres no Centro em 2023")
    assert f.bairros == ["CENTRO"] and f.sexo == "F" and f.anos_epi == [2023]


def test_normaliza_acento_e_pontuacao():
    assert normalizar_texto("Mossoró, 2023!") == "mossoro 2023"
