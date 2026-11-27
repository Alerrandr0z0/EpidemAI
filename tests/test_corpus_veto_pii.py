from types import SimpleNamespace

import pytest

from dataset_analitico.corpus.realizador import validacao
from dataset_analitico.corpus.realizador.validacao import _processar_item_unico

TAG = "PII"


@pytest.mark.parametrize(
    ("pergunta", "historico"),
    [
        (f'[[c0]]Desde <{TAG} type="DATE" id="999"/>?[[/c0]]', []),
        ("[[c0]]E nessa data?[[/c0]]", ["Contexto limpo", f"<{TAG} id='2' type='DATE' />"]),
        ("[[c0]]O que é <PII>isso</PII>?[[/c0]]", []),
    ],
)
def test_veta_mascaramento_antes_de_montar_registro(pergunta, historico, monkeypatch):
    monkeypatch.setattr(validacao, "_checar_evidencias_e_vazamento", lambda *_: ("SENTINELA", []))
    bp = SimpleNamespace(tem_historico=bool(historico), componentes=[])
    assert _processar_item_unico(
        {"pergunta_marcada": pergunta, "historico": historico}, bp,
    ) == (None, "MARCA_MASCARAMENTO_PII")


def test_sigla_pii_e_nome_xml_distinto_nao_acionam_veto():
    assert not validacao.contem_marca_mascaramento_pii("O que é PII?", ["<PII_exemplo/>"])
