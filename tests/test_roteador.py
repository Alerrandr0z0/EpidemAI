"""
TESTES DE CARACTERIZAÇÃO DO ROTEADOR MULTIMODAL (FATIA 2)
=========================================================
Garante que a classificação entre DADOS, DOCUMENTAL, HIBRIDO e FORA_DE_ESCOPO
ocorre de forma determinística e com 100% de precisão nos casos de controle,
além de blindagem estrita contra misroutes (P0-2: agravos e territórios externos).
"""
from __future__ import annotations

import json
from pathlib import Path

from epidemai.roteador import (
    RotaIntencao,
    avaliar_requisicao,
    classificar_intencao_rapida,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ROUTER_DATA_PATH = BASE_DIR / "data" / "roteador_casos_teste.json"


def test_roteador_casos_controle():
    """Valida a matriz de 20 casos de controle cobrindo as 4 rotas epistêmicas."""
    with open(ROUTER_DATA_PATH, "r", encoding="utf-8") as f:
        casos = json.load(f)

    assert len(casos) == 20

    for c in casos:
        cid = c["id"]
        pergunta = c["pergunta"]
        esperada = c["rota_esperada"]
        obtida = classificar_intencao_rapida(pergunta)
        assert (
            obtida.value == esperada
        ), f"Caso {cid} falhou: obtida {obtida.value} != esperada {esperada} para '{pergunta}'"


def test_roteador_prior_saude_e_fallback():
    """Testa comportamentos de borda e garantia de fallback seguro."""
    # Pergunta sem menção à saúde -> FORA_DE_ESCOPO
    assert (
        classificar_intencao_rapida("Como consertar um vazamento na pia?")
        == RotaIntencao.FORA_DE_ESCOPO
    )

    # Pergunta vaga apenas com agravo sem pedir número -> DOCUMENTAL
    assert (
        classificar_intencao_rapida("Vírus Sincicial Respiratório")
        == RotaIntencao.DOCUMENTAL
    )


def test_p0_2_perguntas_conceituais_sao_documental():
    """Perguntas sobre definição ou fórmula de taxas não devem ir para DADOS."""
    conceituais = [
        "O que é letalidade?",
        "Como é calculada a taxa de letalidade?",
        "Qual a diferença entre letalidade e mortalidade?",
        "O que significa SRAG?",
        "Qual a definição de Síndrome Respiratória Aguda Grave?",
    ]
    for p in conceituais:
        dec = avaliar_requisicao(p)
        assert (
            dec.rota == RotaIntencao.DOCUMENTAL
        ), f"Pergunta conceitual '{p}' roteada erroneamente para {dec.rota}"


def test_p0_2_blindagem_escopo_2a_agravo_e_territorio():
    """Consultas quantitativas de outros agravos ou outras cidades NÃO vão para DADOS."""
    # Agravos diferentes de SRAG
    dec_dengue = avaliar_requisicao("Quantos casos de dengue foram notificados em Mossoró em 2024?")
    assert dec_dengue.rota == RotaIntencao.FORA_DE_ESCOPO
    assert "agravo_nao_atendido_na_2a" in dec_dengue.motivo

    dec_chiku = avaliar_requisicao("Qual o total de óbitos por chikungunya?")
    assert dec_chiku.rota == RotaIntencao.FORA_DE_ESCOPO

    # Territórios diferentes de Mossoró
    dec_brasil = avaliar_requisicao("Quantos casos de SRAG foram confirmados no Brasil em 2024?")
    assert dec_brasil.rota == RotaIntencao.FORA_DE_ESCOPO
    assert "territorio_nao_atendido_na_2a" in dec_brasil.motivo

    dec_natal = avaliar_requisicao("Qual o número de internações por SRAG em Natal?")
    assert dec_natal.rota == RotaIntencao.FORA_DE_ESCOPO


def test_p0_2_consultas_nominais_e_ocupacao_uti():
    """Consultas nominais diretas com ano ou UTI em Mossoró vão para DADOS."""
    dec_obitos = avaliar_requisicao("Óbitos por SRAG em 2021")
    assert dec_obitos.rota == RotaIntencao.DADOS

    dec_uti = avaliar_requisicao("Qual a taxa de ocupação de UTI em Mossoró?")
    assert dec_uti.rota == RotaIntencao.DADOS


def test_roteador_reconhece_perguntas_coloquiais_de_dados():
    perguntas_coloquiais = [
        "quantos morreram de srag em 2023?",
        "quantas pessoas usaram respirador?",
        "quantos pacientes perderam a vida em mossoro?",
        "quantos foram parar na uti?",
        "tivemos quantos obitos no centro?",
        "Em todos os casos, não nenhum homem com 22 anos em alto do sumare???",
        "Não tem nenhum caso no alto do sumare?",
        "Tem algum caso de homem de 22 anos no alto do sumare?",
        "Existe algum óbito em alto do sumare?",
        "Casos de homens com 22 anos no alto do sumare",
    ]
    for p in perguntas_coloquiais:
        dec = avaliar_requisicao(p)
        assert dec.rota == RotaIntencao.DADOS, f"Falha ao rotear para DADOS: '{p}' (rota={dec.rota}, motivo={dec.motivo})"


def test_roteador_elipse_com_historico_analitico():
    historico = [
        {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
        {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE*..."},
    ]
    # Pergunta que isolada seria ambígua ou documental, mas é elipse com histórico analítico
    dec = avaliar_requisicao("Em todos os anos não há nenhum caso??", historico=historico)
    assert dec.rota == RotaIntencao.DADOS
    assert dec.motivo == "elipse_continuidade_analitica"

    dec_mulheres = avaliar_requisicao("E mulheres?", historico=historico)
    assert dec_mulheres.rota == RotaIntencao.DADOS
    assert dec_mulheres.motivo == "elipse_continuidade_analitica"

    # Se elipse menciona território fora do escopo 2A
    dec_fora = avaliar_requisicao("E em Natal?", historico=historico)
    assert dec_fora.rota == RotaIntencao.FORA_DE_ESCOPO


def test_roteador_continuidade_clinica_vai_para_documental():
    """Perguntas clínicas ou de protocolo após turno analítico NÃO devem ir para DADOS."""
    historico = [
        {"role": "user", "content": "Quantos óbitos tivemos em 2023?"},
        {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\nForam registrados 400 casos e 50 óbitos em 2023..."},
    ]
    perguntas_clinicas = [
        "E como prevenir?",
        "E qual o tratamento de SRAG?",
        "E quais os principais sintomas?",
        "E o que diz o protocolo do Ministério da Saúde?",
        "E quem deve tomar a vacina?",
    ]
    for p in perguntas_clinicas:
        dec = avaliar_requisicao(p, historico=historico)
        assert dec.rota == RotaIntencao.DOCUMENTAL, (
            f"Pergunta clínica '{p}' após turno analítico roteada para {dec.rota} (motivo: {dec.motivo})"
        )


def test_roteador_agente_etiologico_sem_historico():
    dec = avaliar_requisicao("Qual foi o principal agente etiológico?")
    assert dec.rota == RotaIntencao.DADOS


def test_roteador_continuacao_agente_etiologico_com_contexto():
    historico = [
        {
            "role": "user",
            "content": "Qual a letalidade de SRAG em mulheres na Nova Betânia? E a vacinação?",
        },
        {"role": "assistant", "content": "..."},
    ]
    dec = avaliar_requisicao(
        "Qual foi o principal agente etiológico?", historico=historico
    )

    assert dec.rota == RotaIntencao.DADOS
    assert dec.motivo == "continuacao_analitica_contextual"


def test_roteador_vacina_apos_contexto_analitico_vai_para_dados():
    historico = [
        {
            "role": "user",
            "content": "Qual a letalidade de SRAG em mulheres na Nova Betânia?",
        },
        {"role": "assistant", "content": "..."},
    ]
    dec = avaliar_requisicao("E a vacinação?", historico=historico)

    assert dec.rota == RotaIntencao.DADOS
    assert dec.motivo == "elipse_dominio_nao_suportado"


def test_roteador_elipse_materializa_spec_e_roteia_dados():
    historico = [
        {"role": "user", "content": "quantos casos no Centro em 2023?"},
        {"role": "assistant", "content": "Foram registrados..."},
    ]
    dec = avaliar_requisicao("e em mulheres?", historico=historico)
    assert dec.rota == RotaIntencao.DADOS
    assert dec.motivo == "elipse_continuidade_analitica"








# ---------- proteção cross-route OOS via tópico ativo ----------


def test_analitica_sem_agravo_apos_dengue_fora_de_escopo():
    hist = [
        {"role": "user", "content": "Quantos casos de dengue?"},
        {"role": "assistant", "content": "Dados documentais da dengue."},
    ]
    dec = avaliar_requisicao("Quantos casos em 2024?", historico=hist)
    assert dec.rota == RotaIntencao.FORA_DE_ESCOPO
    assert "dengue" in dec.motivo.lower()


def test_analitica_com_agravo_explicito_depende_do_escopo():
    hist = [
        {"role": "user", "content": "Quantos casos de dengue?"},
        {"role": "assistant", "content": "..."},
    ]
    dec = avaliar_requisicao("Quantos casos de SRAG em Mossoró?", historico=hist)
    assert dec.rota == RotaIntencao.DADOS


def test_analitica_sem_historico_continua_local():
    dec = avaliar_requisicao("Quantos casos em 2024?", historico=None)
    assert dec.rota in {RotaIntencao.DADOS, RotaIntencao.DOCUMENTAL}


def test_analitica_apos_conversa_srag_local():
    hist = [
        {"role": "user", "content": "Quantos casos de SRAG?"},
        {"role": "assistant", "content": "215."},
    ]
    dec = avaliar_requisicao("E quantos óbitos?", historico=hist)
    assert dec.rota == RotaIntencao.DADOS


def test_analitica_apos_covid_local():
    hist = [{"role": "user", "content": "Casos de covid?"}]
    dec = avaliar_requisicao("E a letalidade?", historico=hist)
    assert dec.rota == RotaIntencao.DADOS


def test_continuidade_analitica_apos_mudanca_para_dengue_nao_ressuscita_srag():
    hist = [
        {"role": "user", "content": "Quantos casos de SRAG em 2024?"},
        {"role": "assistant", "content": "215 casos."},
        {"role": "user", "content": "E na dengue, quais os sintomas?"},
        {"role": "assistant", "content": "Febre e dores..."},
    ]
    dec = avaliar_requisicao("E quantos óbitos?", historico=hist)
    assert dec.rota == RotaIntencao.FORA_DE_ESCOPO
    assert "dengue" in dec.motivo.lower()
    assert dec.escopo.motivo_inelegibilidade is not None


def test_analitica_fora_de_escopo_configura_motivo_inelegibilidade():
    hist = [{"role": "user", "content": "Quantos casos de dengue?"}]
    dec = avaliar_requisicao("Quantos casos em 2024?", historico=hist)
    assert dec.rota == RotaIntencao.FORA_DE_ESCOPO
    assert dec.escopo.elegivel_2a is False
    assert dec.escopo.motivo_inelegibilidade is not None
    assert "dengue" in dec.escopo.motivo_inelegibilidade.lower()


def test_roteador_continuidade_documental_nao_deve_virar_dados():
    from epidemai.estado_conversacional import extrair_contexto_ativo

    hist = [
        {"role": "user", "content": "Quais critérios definem a notificação de SRAG no Sivep-Gripe?"},
        {"role": "assistant", "content": "Os critérios que definem a notificação de SRAG no Sivep-Gripe incluem..."},
        {"role": "user", "content": "Certo, mas quais são os sintomas que define SRAG?"},
        {"role": "assistant", "content": "Os sintomas que definem a Síndrome Respiratória Aguda Grave (SRAG) são..."},
    ]
    # 1. Diálogo puramente documental não deve gerar contexto analítico ativo (SQL)
    assert extrair_contexto_ativo(hist) is None

    # 2. Continuação ou follow-up conversacional não deve cair em DADOS nem em FORA_DE_ESCOPO
    dec1 = avaliar_requisicao("Mas algum coisa?", historico=hist)
    assert dec1.rota == RotaIntencao.DOCUMENTAL
    assert "continuidade_documental" in dec1.motivo

    dec2 = avaliar_requisicao("Mais alguma coisa?", historico=hist)
    assert dec2.rota == RotaIntencao.DOCUMENTAL
    assert "continuidade_documental" in dec2.motivo

    dec3 = avaliar_requisicao(
        "Há mais algum sintoma além dos apresentados? Ou sintomas específicos para determinadas faixas etárias?",
        historico=hist,
    )
    assert dec3.rota == RotaIntencao.DOCUMENTAL


