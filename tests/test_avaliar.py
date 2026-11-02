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


def _relatorio_worker(*, acerto3=True, p50=100.0, p95=200.0, rss=1000):
    return {
        "complete": True,
        "perguntas": [{"pergunta": "q", "gabarito": [1],
                       "recuperados": [1] if acerto3 else [2]}],
        "latencia_ms": {"busca": {"p50": p50, "p95": p95}},
        "rss_kib": {"aquecido": rss},
    }


def test_variantes_executam_abba_em_workers_separados(tmp_path):
    chamadas = []

    def runner(args, **kwargs):
        variant = args[args.index("--variant") + 1]
        saida = Path(args[args.index("--saida") + 1])
        chamadas.append((variant, saida))
        saida.write_text(json.dumps(_relatorio_worker()))
        return type("Resultado", (), {"returncode": 0})()

    variantes = [avaliar.Variant("default", tmp_path / "a.db"),
                 avaliar.Variant("hippo", tmp_path / "a.db")]
    relatorio = avaliar.executar_variantes(variantes, repeticoes=4,
                                            gabarito=tmp_path / "g.json", runner=runner)
    assert [v for v, _ in chamadas] == ["default", "hippo", "hippo", "default"]
    assert len({p for _, p in chamadas}) == 4
    assert relatorio["complete"] is True


def test_variantes_permitam_comparar_dois_indices_com_mesmo_motor(tmp_path):
    chamadas = []

    def runner(args, **kwargs):
        chamadas.append((args[args.index("--db") + 1], args[args.index("--variant") + 1]))
        Path(args[args.index("--saida") + 1]).write_text(json.dumps(_relatorio_worker()))
        return type("Resultado", (), {"returncode": 0})()

    variantes = [avaliar.Variant("controle", tmp_path / "a.db", motor="default"),
                 avaliar.Variant("candidato", tmp_path / "b.db", motor="default")]
    avaliar.executar_variantes(variantes, 4, gabarito=tmp_path / "g.json", runner=runner)
    assert [motor for _, motor in chamadas] == ["default"] * 4
    assert [Path(db).name for db, _ in chamadas] == ["a.db", "b.db", "b.db", "a.db"]


def test_controle_historico_roda_em_processos_com_source_isolado(tmp_path):
    chamadas = []

    def runner(args, **kwargs):
        chamadas.append((args, kwargs["env"]))
        Path(args[args.index("--saida") + 1]).write_text(json.dumps(_relatorio_worker()))
        return type("Resultado", (), {"returncode": 0})()

    snapshot = tmp_path / "historico" / "src"
    variantes = [avaliar.Variant("controle", tmp_path / "a.db", motor="default",
                                 historical_source=snapshot),
                 avaliar.Variant("candidato", tmp_path / "b.db", motor="default")]
    avaliar.executar_variantes(variantes, 4, gabarito=tmp_path / "g.json", runner=runner)
    for i, (args, env) in enumerate(chamadas):
        if i in (0, 3):
            assert "--historical-control" in args
            assert env["PYTHONPATH"].split(os.pathsep)[0] == str(snapshot)
        else:
            assert "--historical-control" not in args
            assert str(snapshot) not in env.get("PYTHONPATH", "").split(os.pathsep)


def test_workers_recebem_diretorio_de_cache_explicito(tmp_path):
    comandos = []

    def runner(args, **kwargs):
        comandos.append(args)
        Path(args[args.index("--saida") + 1]).write_text(json.dumps(_relatorio_worker()))
        return type("Resultado", (), {"returncode": 0})()

    cache = tmp_path / "cache"
    avaliar.executar_variantes([avaliar.Variant("default", tmp_path / "a.db")], 1,
                              gabarito=tmp_path / "g.json", cache_dir=cache, runner=runner)
    assert comandos[0][comandos[0].index("--cache") + 1] == str(cache)


@pytest.mark.parametrize("comportamento", ["erro", "parcial", "incompleto"])
def test_worker_incompleto_aborta_sem_publicar_relatorio(tmp_path, comportamento):
    saida = tmp_path / "resultado.json"

    def runner(args, **kwargs):
        destino = Path(args[args.index("--saida") + 1])
        if comportamento == "parcial":
            destino.write_text('{"complete":')
        elif comportamento == "incompleto":
            destino.write_text('{"complete": false}')
        return type("Resultado", (), {"returncode": 1 if comportamento == "erro" else 0})()

    with pytest.raises((ValueError, RuntimeError)):
        avaliar.executar_variantes([avaliar.Variant("default", tmp_path / "a.db")],
                                    repeticoes=1, gabarito=tmp_path / "g.json",
                                    saida=saida, runner=runner)
    assert not saida.exists()


def test_gate_recusa_perda_por_caso_mesmo_com_percentual_igual():
    controle = [_relatorio_worker()]
    candidato = [_relatorio_worker(acerto3=False)]
    gate = avaliar.comparar_gate(controle, candidato)
    assert gate.status == "fail"
    assert any("Success@3" in motivo for motivo in gate.motivos)


def test_gate_nao_chama_melhoria_quando_p95_piora():
    controle = [_relatorio_worker(p50=100, p95=200), _relatorio_worker(p50=101, p95=200)]
    candidato = [_relatorio_worker(p50=80, p95=350), _relatorio_worker(p50=81, p95=351)]
    gate = avaliar.comparar_gate(controle, candidato)
    assert gate.status == "fail"
    assert gate.latencia != "melhoria"


def test_gate_latencia_sobreposta_inconclusiva_e_rss_aquecido():
    controle = [_relatorio_worker(p50=100, p95=200, rss=1000),
                _relatorio_worker(p50=110, p95=210, rss=1100)]
    candidato = [_relatorio_worker(p50=105, p95=205, rss=1200),
                 _relatorio_worker(p50=108, p95=208, rss=1300)]
    gate = avaliar.comparar_gate(controle, candidato)
    assert gate.latencia == "inconclusive"
    assert gate.rss_delta_kib == 200


def test_assinaturas_do_baseline_sao_obrigatorias_antes_de_avaliar(tmp_path):
    caso = avaliar.Caso("q", "tema", [1])
    arquivo = tmp_path / "baseline.json"
    arquivo.write_text(json.dumps({"assinaturas_gabarito": {"q": {"1": "a" * 64}}}))
    avaliar.aplicar_assinaturas_baseline([caso], arquivo)
    assert caso.assinaturas == {1: "a" * 64}
    with pytest.raises(ValueError, match="assinatura"):
        avaliar.aplicar_assinaturas_baseline([avaliar.Caso("q", "tema", [2])], arquivo)


def test_worker_aquece_e_mede_requests_reais_com_assinaturas(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    sys.modules["avaliar"] = avaliar
    caminho = Path(__file__).parents[1] / "experiments" / "avaliar_worker.py"
    spec = importlib.util.spec_from_file_location("worker_em_teste", caminho)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    db = tmp_path / "indice.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, corpo TEXT)")
        con.execute("INSERT INTO chunks VALUES (1, 'resposta')")
    perguntas = tmp_path / "perguntas.json"
    perguntas.write_text(json.dumps([{"pergunta": "q", "gabarito": [1]}]))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"assinaturas_gabarito": {
        "q": {"1": hashlib.sha256(b"resposta").hexdigest()}}}))
    chamadas = []

    class Pipeline:
        def __init__(self, cfg, carregar_modelo):
            self._retriever = SimpleNamespace(
                carregar_embeddings=lambda: chamadas.append("embeddings"),
                warmup_reranker=lambda: chamadas.append("reranker"),
                reranker_status=lambda: {"engine": "cross-encoder"},
                fechar=lambda: None,
            )

        def recuperar(self, pergunta, trace):
            chamadas.append("busca")
            trace.pool_rerank = [1]
            trace.rerank = [1]
            trace.tempos_ms["rerank"] = 2.0
            return [SimpleNamespace(chunk_id=1)]

        def _empacotar(self, pergunta, hits, trace):
            trace.contexto = [1]
            return "contexto", []

    monkeypatch.setattr(worker, "RagPipeline", Pipeline)
    resultado = worker.executar_worker(db, perguntas, baseline, "default", tmp_path / "cache")
    assert chamadas == ["busca", "embeddings", "reranker", "busca"]
    assert resultado["complete"] is True
    assert resultado["metricas"]["success_at"]["3"] == 100.0
    assert resultado["rss_kib"]["aquecido"] > 0
    assert resultado["cold_ms"] >= 0


def test_worker_historico_aquece_cross_encoder_sem_adaptar_runtime(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    sys.modules["avaliar"] = avaliar
    caminho = Path(__file__).parents[1] / "experiments" / "avaliar_worker.py"
    spec = importlib.util.spec_from_file_location("worker_historico_em_teste", caminho)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    db = tmp_path / "indice.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, corpo TEXT)")
        con.execute("INSERT INTO chunks VALUES (1, 'resposta')")
    perguntas = tmp_path / "perguntas.json"
    perguntas.write_text(json.dumps([{"pergunta": "q", "gabarito": [1]}]))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"assinaturas_gabarito": {
        "q": {"1": hashlib.sha256(b"resposta").hexdigest()}}}))
    chamadas = []

    class Pipeline:
        def __init__(self, cfg, carregar_modelo):
            ce = SimpleNamespace(predict=lambda *a, **k: chamadas.append("ce_predict"))
            self._retriever = SimpleNamespace(
                carregar_embeddings=lambda: chamadas.append("embeddings"),
                _ce=lambda *args: ce, fechar=lambda: None)

        def recuperar(self, pergunta, trace):
            trace.tempos_ms["rerank"] = 2
            return [SimpleNamespace(chunk_id=1)]

        def _empacotar(self, pergunta, hits, trace):
            return "contexto", []

    monkeypatch.setattr(worker, "RagPipeline", Pipeline)
    monkeypatch.setenv("EPIDEMAI_CONTROL_COMMIT", "historico-verificado")
    resultado = worker.executar_worker(db, perguntas, baseline, "default", tmp_path / "cache",
                                       historical_control=True)
    assert chamadas == ["embeddings", "ce_predict"]
    assert resultado["indice"]["kind"] == "pre_contract_control"
    assert resultado["reranker"]["engine"] == "cross-encoder"
    assert resultado["commit"] == "historico-verificado"
