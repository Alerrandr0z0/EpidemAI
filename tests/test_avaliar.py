from __future__ import annotations

import importlib.util
import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest


def _carregar_modulo():
    caminho = Path(__file__).parents[1] / "experiments" / "avaliar.py"
    spec = importlib.util.spec_from_file_location("avaliar_em_teste", caminho)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


avaliar = _carregar_modulo()


def test_metricas_distinguem_sucesso_de_recall_com_multiplos_relevantes():
    casos = [
        avaliar.Caso("q1", "tema", [1, 2]),
        avaliar.Caso("q2", "tema", [3]),
    ]
    ranks = {"q1": [1, 9, 2], "q2": [9, 3]}

    metricas = avaliar.calcular_metricas(casos, ranks)

    assert metricas["success_at"] == {"1": 50.0, "3": 100.0, "5": 100.0}
    assert metricas["recall_at"] == {"1": 25.0, "3": 100.0, "5": 100.0}


def test_validacao_recusa_id_cujo_corpo_nao_corresponde_a_assinatura(tmp_path):
    db = tmp_path / "indice.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, corpo TEXT)")
    con.execute("INSERT INTO chunks VALUES (1, 'corpo atual')")
    con.commit()
    con.close()
    caso = avaliar.Caso("q", "tema", [1], assinaturas={1: "0" * 64})

    with pytest.raises(ValueError, match="assinatura.*chunk 1"):
        avaliar.validar_gabarito_por_conteudo(db, [caso])


def test_gravacao_atomica_preserva_destino_se_rename_falha(tmp_path, monkeypatch):
    saida = tmp_path / "resultado.json"
    saida.write_text('{"anterior": true}', encoding="utf-8")
    monkeypatch.setattr(avaliar.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("falhou")))

    with pytest.raises(OSError, match="falhou"):
        avaliar._gravar_json_atomico(saida, {"novo": True})

    assert json.loads(saida.read_text()) == {"anterior": True}
    assert list(tmp_path.glob("*.tmp")) == []


def test_run_grava_json_por_rename_sem_deixar_temporario(tmp_path, monkeypatch):
    db = tmp_path / "indice.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, corpo TEXT)")
    con.execute("INSERT INTO chunks VALUES (1, 'resposta documental')")
    con.commit()
    con.close()
    gabarito = tmp_path / "casos.json"
    gabarito.write_text(json.dumps([
        {"pergunta": "pergunta ativa", "tema": "tema", "gabarito": [1]},
        {"pergunta": "fora", "gabarito": [], "excluir": True},
    ]), encoding="utf-8")

    class PipelineFalso:
        def __init__(self, cfg, carregar_modelo):
            assert carregar_modelo is True

        def recuperar(self, pergunta, historico=None, trace=None):
            trace.denso = [1]
            trace.fundido = [1]
            trace.filtrado = [1]
            trace.pool_rerank = [1]
            trace.rerank = [1]
            return [type("Hit", (), {"chunk_id": 1})()]

        def _empacotar(self, pergunta, hits, trace=None):
            trace.contexto = [1]
            return "contexto", []

    monkeypatch.setattr(avaliar, "RagPipeline", PipelineFalso)
    chamadas = []
    replace_real = os.replace

    def registrar_replace(origem, destino):
        chamadas.append((Path(origem), Path(destino)))
        replace_real(origem, destino)

    monkeypatch.setattr(avaliar.os, "replace", registrar_replace)
    saida = tmp_path / "resultado.json"

    resultado = avaliar.run(gabarito, db, tmp_path / "cache", saida_json=saida)

    assert resultado["casos"] == {"total": 2, "ativos": 1}
    assert resultado["metricas"]["success_at"]["1"] == 100.0
    assert chamadas == [(chamadas[0][0], saida)]
    assert chamadas[0][0].parent == saida.parent
    assert json.loads(saida.read_text())["complete"] is True
    assert list(tmp_path.glob("*.tmp")) == []
