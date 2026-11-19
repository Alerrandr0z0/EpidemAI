from epidemai.claims_guard import ClaimTipada, FactPack
from epidemai.sintetizador import (
    compor_resposta_analitica,
    gerar_fallback_determinista,
    gerar_sintese_com_guard,
    montar_prompt_sintese,
)


def test_fallback_sem_claims_retorna_mensagem_padrao():
    texto = gerar_fallback_determinista(FactPack(claims=[], periodo_extenso="", coorte=""), {})
    assert texto == "Consulta processada com base nos registros oficiais de vigilância de Mossoró/RN."


def test_fallback_escalar_contagem():
    pack = FactPack(
        claims=[
            ClaimTipada(
                entidade="bairro Abolição",
                metrica="casos_notificados",
                valor=150,
                periodo="2020 a 2026",
            )
        ],
        periodo_extenso="2020 a 2026",
        coorte="bairro Abolição",
    )
    resultado = {
        "metrica": {"rotulo": "Casos Notificados", "tipo": "contagem"},
        "valor": 150,
        "serie": None,
    }
    texto = gerar_fallback_determinista(pack, resultado)
    assert "foram registrados 150 casos para bairro Abolição" in texto


def test_fallback_obitos_preserva_unidade_do_executor():
    pack = FactPack(
        claims=[ClaimTipada(
            entidade="Mossoró", metrica="obitos_totais", valor=28, periodo="2023",
        )],
        periodo_extenso="2023", coorte="Mossoró",
    )
    resultado = {"metrica": {
        "rotulo": "Óbitos por SRAG", "tipo": "contagem", "unidade": "obitos",
    }}
    texto = gerar_fallback_determinista(pack, resultado)
    assert "28 obitos" in texto
    assert "28 casos" not in texto


def test_montar_prompt_sintese_estrutura():
    pack = FactPack(
        claims=[
            ClaimTipada(
                entidade="bairro Abolição",
                metrica="casos_notificados",
                valor=150,
                periodo="2020 a 2026",
            )
        ],
        periodo_extenso="2020 a 2026",
        coorte="bairro Abolição",
    )
    mensagens = montar_prompt_sintese("Quantos casos em Abolição?", pack, {})
    assert len(mensagens) == 2
    assert mensagens[0]["role"] == "system"
    assert "Fatos autorizados:" in mensagens[1]["content"]
    assert "150" in mensagens[1]["content"]


def test_compor_resposta_analitica_junta_ou_mantem():
    assert compor_resposta_analitica("CARTAO", "SINTESE") == "CARTAO\n\nSINTESE"
    assert compor_resposta_analitica("CARTAO", None) == "CARTAO"
    assert compor_resposta_analitica("CARTAO", "   ") == "CARTAO"


def test_gerar_sintese_com_guard_sem_cliente_llm():
    pack = FactPack(
        claims=[
            ClaimTipada(
                entidade="bairro Abolição",
                metrica="casos_notificados",
                valor=150,
                periodo="2020 a 2026",
            )
        ],
        periodo_extenso="2020 a 2026",
        coorte="bairro Abolição",
    )
    resultado = {
        "metrica": {"rotulo": "Casos Notificados", "tipo": "contagem"},
        "valor": 150,
        "serie": None,
    }
    sintese, verdict = gerar_sintese_com_guard("Quantos casos?", pack, resultado, None)
    assert "150 casos" in sintese
    assert verdict is not None
    assert verdict.aprovado is True
