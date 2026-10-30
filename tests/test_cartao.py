from epidemai.cartao import formatar_cartao_analitico


def test_cartao_rotula_casos_confirmados_e_faixa_etaria():
    res = {
        "selo": "DADO",
        "metrica": {
            "id": "casos_confirmados",
            "rotulo": "Casos confirmados",
            "unidade": "casos",
            "tipo": "contagem_condicional",
        },
        "valor": 314,
        "metadados": {
            "snapshot_registros": 2445,
            "snapshot_ate": "2026-10-01",
            "snapshot_epi_ate": "2026-10-01",
            "snapshot_sha256": "abcdef123456",
        },
        "consulta": {
            "filtros": [],
            "dimensoes": [],
            "idade": {"operador": "menor", "valor": 2, "unidade": "anos"},
        },
        "avisos": [],
        "serie": None,
    }
    texto = formatar_cartao_analitico(res)
    assert "314 casos" in texto
    assert "Menores de 2 anos" in texto
    assert "Casos confirmados" in texto


def test_cartao_rotula_taxa_e_denominador():
    res = {
        "selo": "DADO",
        "metrica": {
            "id": "letalidade_encerrados",
            "rotulo": "Letalidade (casos encerrados)",
            "tipo": "taxa",
            "unidade": "%",
        },
        "numerador": {"rotulo": "óbitos", "valor": 3},
        "denominador": {"rotulo": "casos encerrados", "valor": 11},
        "valor": 27.27,
        "metadados": {
            "snapshot_ate": "2026-01-06",
            "snapshot_sha256": "77b0de8e300af875816d3d66016fdd5cc4abab94960921d58d3ea5882927748e",
        },
        "consulta": {
            "filtros": {"bairros": ["NOVA BETANIA"], "sexo": "F"},
            "dimensoes": [],
        },
        "avisos": [],
        "serie": None,
    }
    texto = formatar_cartao_analitico(res)
    assert "27,27%" in texto
    assert "3 óbitos em 11 casos encerrados" in texto
    assert "Bairro: NOVA BETANIA" in texto
    assert "Sexo: Feminino" in texto


def test_cartao_serie_classi_fin_traduz_etiologia():
    res = {
        "selo": "DADO",
        "metrica": {
            "id": "casos",
            "rotulo": "Casos Notificados",
            "tipo": "contagem",
            "unidade": "casos",
        },
        "valor": None,
        "serie": [
            {"classi_fin": 1, "valor": 45},
            {"classi_fin": 5, "valor": 120},
        ],
        "metadados": {"snapshot_ate": "2026-10-01", "snapshot_sha256": "abc12345"},
        "consulta": {
            "filtros": [],
            "dimensoes": ["classi_fin"],
        },
        "avisos": [],
    }
    texto = formatar_cartao_analitico(res)
    assert "Influenza" in texto
    assert "COVID-19" in texto
    assert "120" in texto
