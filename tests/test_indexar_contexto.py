"""Contextual Chunking: cabeçalho canônico de escopo do chunk (Fase 1)."""
from epidemai.indexar import montar_contexto

FICHAS_TESTE = {"guia-covid": {"titulo": "Guia de vigilância integrada da Covid-19 e outros vírus respiratórios"}}


def test_cabecalho_completo():
    trilha = ["INFLUENZA SAZONAL", "Manifestações clínicas"]
    esperado = ("[Contexto Clínico: Guia: Guia de vigilância integrada da Covid-19 e outros vírus respiratórios"
                " | Agravo: INFLUENZA SAZONAL | Tipo: SRAG | Seção: Manifestações clínicas]")
    assert montar_contexto("guia-covid", trilha, FICHAS_TESTE) == esperado


def test_capitulo_sem_trilha_completa_e_sem_tipo():
    assert montar_contexto("stem-qualquer", ["Leptospirose"], {}) == \
        "[Contexto Clínico: Guia: stem-qualquer | Seção: Leptospirose]"
