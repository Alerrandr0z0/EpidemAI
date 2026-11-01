from epidemai.extrasor_slots import extrair_slots_fechados, normalizar_texto


def test_extrai_bairro_sexo_ano():
    f, dims, ord_, lim = extrair_slots_fechados("mulheres no Centro em 2023")
    assert f.bairros == ["CENTRO"] and f.sexo == "F" and f.anos_epi == [2023]


def test_normaliza_acento_e_pontuacao():
    assert normalizar_texto("Mossoró, 2023!") == "mossoro 2023"


def test_sivep_gripe_nao_ativa_filtro_influenza():
    f, _, _, _ = extrair_slots_fechados("Quais critérios definem a notificação de SRAG no Sivep-Gripe?")
    assert f.classi_fin == []
    f2, _, _, _ = extrair_slots_fechados("dados do sivep gripe em mossoro")
    assert f2.classi_fin == []
    # Mas gripe isolada ou explícita ativa
    f3, _, _, _ = extrair_slots_fechados("casos de gripe em 2024")
    assert f3.classi_fin == [1]

