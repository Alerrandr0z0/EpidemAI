from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _carregar_modulo():
    caminho = RAIZ / "experiments" / "avaliar_evidencia.py"
    spec = importlib.util.spec_from_file_location("avaliar_evidencia_em_teste", caminho)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


avaliar = _carregar_modulo()


def test_normalizacao_ignora_acento_caixa_e_espacos():
    assert avaliar.normalizar("  Síndrome   de  Weil ") == "sindrome de weil"


def test_avaliar_contexto_conta_spans_presentes_e_faltando():
    contexto = "[Fonte 1] Administrar 5 mg. Reavaliar em 2 dias."
    resultado = avaliar.avaliar_contexto(
        contexto, ("5 mg", "2 dias", "99 mg"))
    assert resultado["spans_presentes"] == 2
    assert resultado["spans_total"] == 3
    assert resultado["cobertura"] == pytest.approx(0.6667)
    assert resultado["completo"] is False
    assert resultado["faltando"] == ["99 mg"]


def test_avaliar_contexto_aceita_alternativa_de_redacao():
    contexto = "O benefício ocorre quando iniciado até 48 horas."
    resultado = avaliar.avaliar_contexto(
        contexto, (("primeiras 48 horas", "até 48 horas"),))
    assert resultado["completo"] is True


def test_avaliar_contexto_nao_confunde_span_com_numero_em_citacao():
    contexto = "[Fonte 1] A dose não foi informada."
    resultado = avaliar.avaliar_contexto(contexto, ("5 mg",))
    assert resultado["completo"] is False


def _caso(**mudancas):
    base = dict(id="x", contexto="Administrar 5 mg. [Fonte 1]",
                resposta="Administrar 5 mg. [Fonte 1]", fatos=("5 mg",),
                aprovado_esperado=True)
    base.update(mudancas)
    return avaliar.CasoResposta(**base)


def test_resposta_lastreada_passa_no_guard_e_na_rubrica():
    resultado = avaliar.avaliar_resposta(_caso())
    assert resultado["aprovado"] is True
    assert resultado["guard_correto"] is True
    assert resultado["fatos_completos"] is True


def test_resposta_com_dose_sem_lastro_e_reprovada():
    resultado = avaliar.avaliar_resposta(_caso(
        resposta="Administrar 99 mg. [Fonte 1]", aprovado_esperado=False))
    assert resultado["aprovado"] is False
    assert resultado["guard_correto"] is True
    assert resultado["numeros_sem_lastro"] == ["99"]
    assert resultado["fatos_faltando"] == ["5 mg"]


def test_rubrica_pega_substituicao_qualitativa_que_o_guard_nao_pega():
    resultado = avaliar.avaliar_resposta(_caso(
        contexto="A transmissão ocorre por roedores. [Fonte 1]",
        resposta="A transmissão ocorre por mosquitos. [Fonte 1]",
        fatos=("roedores",),
    ))
    assert resultado["aprovado"] is True
    assert resultado["fatos_completos"] is False
    assert resultado["cobertura_fatos"] == 0.0


def test_citacao_nao_serve_de_lastro_para_numero():
    resultado = avaliar.avaliar_resposta(_caso(
        contexto="O contexto não informa a dose. [Fonte 1]",
        resposta="A dose é 5 mg. [Fonte 1]",
        fatos=(),
        aprovado_esperado=False,
    ))
    assert resultado["aprovado"] is False
    assert resultado["numeros_sem_lastro"] == ["5"]


def test_anotacao_recusa_pergunta_duplicada(tmp_path):
    caminho = tmp_path / "a.json"
    caminho.write_text(json.dumps({
        "schema_version": 1,
        "casos": [
            {"pergunta": "q", "spans": ["a"]},
            {"pergunta": "q", "spans": ["b"]},
        ],
    }, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicada"):
        avaliar.carregar_anotacoes(caminho)


def test_anotacao_recusa_caso_sem_span(tmp_path):
    caminho = tmp_path / "a.json"
    caminho.write_text(json.dumps({
        "schema_version": 1, "casos": [{"pergunta": "q", "spans": []}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="sem spans"):
        avaliar.carregar_anotacoes(caminho)


def test_avaliar_contexto_reprova_termo_generico_quando_exige_faixa_etaria():
    contexto = "A vacinação anual é indicada para grupos prioritários."
    spans = (("crianças na faixa etária de 6 meses a menores de 6 anos",),)
    res = avaliar.avaliar_contexto(contexto, spans)
    assert res["completo"] is False
    assert any("crianças" in f for f in res["faltando"])


def test_rubrica_evidencia_v1_nao_contem_grupos_prioritarios_como_alternativa():
    anotacoes = avaliar.carregar_anotacoes(RAIZ / "data" / "avaliacao_evidencia_v1.json")
    for caso in anotacoes["casos"]:
        for grupo in caso.spans:
            assert "grupos prioritários" not in [s.lower() for s in grupo]


def test_rubrica_evidencia_v1_exige_criterio_temporal_4_semanas_pos_covid():
    anotacoes = avaliar.carregar_anotacoes(RAIZ / "data" / "avaliacao_evidencia_v1.json")
    pos_covid = next(c for c in anotacoes["casos"] if "pós-covid" in c.pergunta)
    grupo_4_sem = next((g for g in pos_covid.spans if any("4 semanas" in s for s in g)), None)
    assert grupo_4_sem is not None
    assert not any("efeitos de longo prazo" in s for s in grupo_4_sem)




def test_arquivos_de_avaliacao_cobrem_perguntas_do_conjunto():
    perguntas = {c["pergunta"] for c in json.loads(
        (RAIZ / "data" / "perguntas_dominio_v2.json").read_text(encoding="utf-8"))}
    anotacoes = avaliar.carregar_anotacoes(
        RAIZ / "data" / "avaliacao_evidencia_v1.json")
    assert len(anotacoes["casos"]) == 20
    assert len(anotacoes["recusas"]) == 4
    for caso in anotacoes["casos"]:
        assert caso.pergunta in perguntas
    for recusa in anotacoes["recusas"]:
        assert recusa["pergunta"] in perguntas
    respostas = avaliar.carregar_respostas(
        RAIZ / "data" / "avaliacao_respostas_v1.json")
    assert len(respostas) == 9


def test_resumo_de_respostas_conta_falsos_aprovados():
    casos = [
        avaliar.avaliar_resposta(_caso(id="ok")),
        avaliar.avaliar_resposta(_caso(
            id="ruim", resposta="Administrar 99 mg. [Fonte 1]",
            aprovado_esperado=True)),
    ]
    resumo = avaliar._resumo_respostas(casos)
    assert resumo["guard_corretos"] == 1
    assert resumo["falsos_aprovados"] == 0
    assert resumo["falsas_rejeicoes"] == 1
    assert resumo["casos_com_fatos"] == 2
    assert resumo["fatos_completos"] == 1


def test_resumo_evidencia_inclui_cobertura_spans_clinicos():
    detalhes = [
        {"evidencia": {"spans_total": 2, "spans_presentes": 2, "cobertura": 1.0, "completo": True}},
        {"evidencia": {"spans_total": 2, "spans_presentes": 1, "cobertura": 0.5, "completo": False}},
    ]
    resumo = avaliar._resumo_evidencia(detalhes)
    assert resumo["casos"] == 2
    assert resumo["casos_completos"] == 1
    assert resumo["cobertura_macro"] == 0.75
    assert resumo["cobertura_micro"] == 0.75
    assert resumo["cobertura_spans_clinicos"] == 0.75

