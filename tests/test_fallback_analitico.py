import pytest

from epidemai.cartao import formatar_cartao_analitico
from epidemai.claims_guard import ClaimTipada, FactPack, ClaimsGuard
from epidemai.extrasor_slots import extrair_slots_fechados
from epidemai.resolvedor import resolver_consulta_analitica
from epidemai.sintetizador import gerar_fallback_determinista, montar_prompt_sintese


pytestmark = pytest.mark.usefixtures("nlu_componentes_independentes")


def _pack_etiologia():
    return FactPack(
        claims=[
            ClaimTipada("COVID-19 (mulheres na Nova Betânia)", "casos_notificados", 34, "2021 a 2025"),
            ClaimTipada("Não Especificada (mulheres na Nova Betânia)", "casos_notificados", 14, "2021 a 2025"),
            ClaimTipada("Influenza (mulheres na Nova Betânia)", "casos_notificados", 5, "2021 a 2025"),
            ClaimTipada("total de Mossoró", "casos_notificados", 2445, "2021 a 2025"),
        ],
        periodo_extenso="2021 a 2025",
        coorte="mulheres na Nova Betânia",
    )


def _resultado_etiologia():
    return {
        "consulta": {
            "dimensoes": ["classi_fin"],
            "metrica": "casos_notificados",
        },
        "metrica": {
            "id": "casos_notificados",
            "rotulo": "Casos notificados",
            "tipo": "contagem",
            "unidade": "casos",
        },
        "serie": [
            {"classi_fin": 5, "valor": 34},
            {"classi_fin": 4, "valor": 14},
            {"classi_fin": 1, "valor": 5},
        ],
    }


def test_fallback_serie_etiologia_em_prosa():
    pack = _pack_etiologia()
    res = _resultado_etiologia()
    texto = gerar_fallback_determinista(pack, res)

    assert "COVID-19" in texto
    assert "34" in texto
    assert "2.445" not in texto
    assert "total de Mossoró" not in texto
    assert "distribuição de registros apurada" not in texto
    guard = ClaimsGuard(pack)
    verdict = guard.verificar(texto)
    assert verdict.aprovado is True, f"Guard reprovou fallback: {verdict.aviso} (sem lastro: {verdict.numeros_sem_lastro})"


def test_prompt_serie_exclui_totais_de_enriquecimento():
    pack = _pack_etiologia()
    res = _resultado_etiologia()
    mensagens = montar_prompt_sintese(
        "Qual o principal agente etiológico?",
        pack,
        res,
    )
    conteudo = "\n".join(m["content"] for m in mensagens)

    assert "COVID-19" in conteudo
    assert "2.445" not in conteudo
    assert "2445" not in conteudo
    assert "total de Mossoró" not in conteudo


def test_fallback_scalar_mantem_coorte_e_numeros_do_guard():
    pack = FactPack(
        claims=[
            ClaimTipada("mulheres na Nova Betânia", "letalidade_encerrados", 21.57, "2021 a 2025"),
            ClaimTipada("numerador (mulheres na Nova Betânia)", "numerador", 11, "2021 a 2025"),
            ClaimTipada("denominador (mulheres na Nova Betânia)", "denominador", 51, "2021 a 2025"),
            ClaimTipada("mulheres na Nova Betânia", "total_casos", 54, "2021 a 2025"),
            ClaimTipada("total de Mossoró", "casos_notificados", 2445, "2021 a 2025"),
        ],
        periodo_extenso="2021 a 2025",
        coorte="mulheres na Nova Betânia",
    )
    resultado = {
        "consulta": {"dimensoes": []},
        "metrica": {
            "id": "letalidade_encerrados",
            "rotulo": "Letalidade (casos encerrados)",
            "tipo": "taxa",
            "unidade": "%",
        },
        "numerador": {"rotulo": "óbitos", "valor": 11},
        "denominador": {"rotulo": "casos encerrados", "valor": 51},
        "valor": 21.57,
    }
    texto = gerar_fallback_determinista(pack, resultado)

    assert "mulheres na Nova Betânia" in texto
    assert "21,57%" in texto or "21,57" in texto
    assert "11" in texto
    assert "51" in texto
    assert "2.445" not in texto
    assert "2445" not in texto
    guard = ClaimsGuard(pack)
    verdict = guard.verificar(texto)
    assert verdict.aprovado is True


def test_cartao_formato_executivo_limpo():
    resultado = {
        "consulta": {
            "dimensoes": [],
            "filtros": {"bairros": ["NOVA BETANIA"], "sexo": "F", "idade_min": 50, "idade_max": 60},
        },
        "metrica": {
            "id": "letalidade_encerrados",
            "rotulo": "Letalidade (casos encerrados)",
            "tipo": "taxa",
            "unidade": "%",
        },
        "numerador": {"rotulo": "óbitos", "valor": 3},
        "denominador": {"rotulo": "casos encerrados", "valor": 11},
        "valor": 27.27,
        "avisos": [{"codigo": "dados_desatualizados"}],
        "metadados": {
            "snapshot_ate": "2026-01-06",
            "snapshot_sha256": "77b0de8e300af875816d3d66016fdd5cc4abab94960921d58d3ea5882927748e",
        },
    }

    card = formatar_cartao_analitico(resultado)
    assert "📊" not in card, "Emoji ruidoso não deve estar presente no cabeçalho executivo"
    assert "### Vigilância Epidemiológica · Mossoró/RN" in card
    assert "27,27%" in card
    assert "3 óbitos em 11 casos encerrados" in card
    assert "Fonte: SIVEP-Gripe Mossoró" in card


def test_regex_faixa_etaria_variacoes_completas():
    variacoes = [
        ("pessoas de 50-60 anos", 50, 60),
        ("entre 50 e 60 mulheres", 50, 60),
        ("na faixa dos 50 aos 60 anos", 50, 60),
        ("mulheres com 50-60 anos", 50, 60),
        ("faixa de 50 a 60", 50, 60),
    ]
    for frase, exp_min, exp_max in variacoes:
        filtros, _, _, _ = extrair_slots_fechados(frase)
        assert filtros.idade_min == exp_min, f"Falha ao extrair min de '{frase}' (obteve {filtros.idade_min})"
        assert filtros.idade_max == exp_max, f"Falha ao extrair max de '{frase}' (obteve {filtros.idade_max})"


def test_regex_nao_captura_numeros_nao_demograficos():
    """Pares numéricos que não são idade não podem virar filtro de coorte."""
    casos = [
        "taxa de 21.57%",
        "de 2.5% de letalidade",
        "entre 5 e 10 casos",
        "de 50 a 60 casos",
        "casos de 5-10",
        "de 05-06-2024",
        "entre 20 e 30 semanas",
        "entre 3 e 5 dias",
        "de 10 a 20%",
        "entre 2021 e 2025",
        "em 2023",
    ]
    for frase in casos:
        filtros, _, _, _ = extrair_slots_fechados(frase)
        assert filtros.idade_min is None, f"'{frase}' gerou idade_min={filtros.idade_min}"
        assert filtros.idade_max is None, f"'{frase}' gerou idade_max={filtros.idade_max}"
        assert filtros.idade_anos is None, f"'{frase}' gerou idade_anos={filtros.idade_anos}"


def test_regex_intervalo_invalido_nao_vira_idade_unica():
    for frase in ["entre 0 e 130 anos", "de 60 a 50 anos"]:
        filtros, _, _, _ = extrair_slots_fechados(frase)
        assert filtros.idade_min is None, f"'{frase}' gerou idade_min={filtros.idade_min}"
        assert filtros.idade_max is None, f"'{frase}' gerou idade_max={filtros.idade_max}"
        assert filtros.idade_anos is None, f"'{frase}' gerou idade_anos={filtros.idade_anos}"


def test_cartao_sem_valor_nao_emite_kpi_card():
    resultado = {
        "metrica": {"id": "casos", "rotulo": "Casos notificados", "unidade": "casos", "tipo": "contagem"},
        "serie": None,
        "valor": None,
        "motivo": "sem_casos_notificados",
        "consulta": {"filtros": {}, "dimensoes": []},
        "metadados": {},
        "avisos": [],
    }
    card = formatar_cartao_analitico(resultado)
    assert "<kpi-card>" not in card
    assert "Nenhum caso registrado" in card


def test_avisos_extras_aparecem_uma_vez():
    resultado = {
        "metrica": {"id": "casos", "rotulo": "Casos notificados", "unidade": "casos", "tipo": "contagem"},
        "serie": None,
        "valor": 42,
        "consulta": {"filtros": {}, "dimensoes": []},
        "metadados": {},
        "avisos": [],
    }
    card = formatar_cartao_analitico(resultado, avisos_extras=["Cobertura vacinal não disponível."])
    assert card.count("> **Nota:**") == 1
    assert card.count("Cobertura vacinal não disponível.") == 1


def test_cartao_com_kpi_card_e_nota_unificada():
    from epidemai.analitico import processar_requisicao_analitica

    q = "Quais são taxa de letalidade entre a faixa 50-60 mulheres no bairro nova betânia? E qual percentagem dos vacinados dessa amostra?"
    res = processar_requisicao_analitica(q)
    card = res["resposta"]
    assert "<kpi-card>" in card
    assert "</kpi-card>" in card
    assert "27,27%" in card
    # Apenas um bloco de nota unificado, sem empilhar múltiplos blockquotes
    assert card.count("> **Nota:**") == 1


def test_resolucao_direta_via_modulo_resolvedor():
    spec, dominios, motivo = resolver_consulta_analitica("quantos óbitos em 2022?")
    assert spec is not None
    assert dominios == []
    assert motivo is None
