"""
LOG DE METADADOS DE FORMA — CONTRATO (§62.25)
=============================================

O que estes testes travam, em ordem de importância:

1. **Privacidade**: o texto da pergunta não aparece no arquivo — nem o da
   resposta, nem nada de contexto. É o único teste desta suíte que pode falhar
   por erro grave (um `**campos` amplo demais, um `json.dumps` do request).
2. **Pseudônimo estável**: a mesma pergunta dá o mesmo hash (é o que permite
   contar repetição) e sal diferente dá hash diferente (é o que impede o
   ataque de dicionário).
3. **Desligável e à prova de falha**: `off` não cria nada, e falha de disco
   não sobe — o log é acessório, a resposta não.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from epidemai.core import telemetria


def test_hash_estavel_e_salgado():
    a = telemetria.hash_mensagem("Qual o prazo do SRAG?", b"sal-1")
    b = telemetria.hash_mensagem("Qual o prazo do SRAG?", b"sal-1")
    c = telemetria.hash_mensagem("Qual o prazo do SRAG?", b"sal-2")
    assert a == b and a != c and len(a) == 16


def test_uma_linha_com_a_forma(tmp_path):
    base = tmp_path / "trafego.jsonl"
    telemetria._registrar(base, "", {"rota": "perguntar-stream", "msg": "segredo",
                                     "n_hist": 2, "hist_chars": 30, "n_hits": 5,
                                     "chars": 120, "total_s": 9.9,
                                     "concluiu": True})
    (arquivo,) = list(tmp_path.glob("trafego-*.jsonl"))
    (linha,) = [json.loads(ln) for ln in arquivo.read_text().splitlines()]
    assert linha["rota"] == "perguntar-stream" and linha["n_hits"] == 5
    assert len(linha["msg"]) == 16


def test_o_texto_nunca_chega_ao_arquivo(tmp_path):
    """O teste que importa: hashear é o único tratamento do campo `msg`."""
    base = tmp_path / "trafego.jsonl"
    pergunta = "Quais são as estratégias de vigilância do óbito materno?"
    telemetria._registrar(base, "", {"msg": pergunta, "chars": 999})
    bruto = next(tmp_path.glob("trafego-*.jsonl")).read_text()
    assert pergunta not in bruto
    assert "óbito" not in bruto and "vigilância" not in bruto


def test_campos_aninhados_e_desconhecidos_nao_vazam_consulta(tmp_path):
    base = tmp_path / "trafego.jsonl"
    segredo = "paciente identificavel segredo"
    telemetria._registrar(base, "sal", {
        "msg": segredo, "rota": "perguntar-stream", "n_hits": 3,
        "passos": {"tipo": "passo", "passos": {"consulta_relaxada": segredo}},
        "campo_novo": segredo,
    })
    bruto = next(tmp_path.glob("trafego-*.jsonl")).read_text()
    linha = json.loads(bruto)
    assert segredo not in bruto
    assert "passos" not in linha and "campo_novo" not in linha
    assert linha["n_hits"] == 3


def test_sal_por_instalacao_muda_o_hash(tmp_path):
    base_a, base_b = tmp_path / "a" / "t.jsonl", tmp_path / "b" / "t.jsonl"
    telemetria._registrar(base_a, "", {"msg": "x"})
    telemetria._registrar(base_b, "", {"msg": "x"})
    h1 = json.loads(next((tmp_path / "a").glob("t-*.jsonl")).read_text())["msg"]
    h2 = json.loads(next((tmp_path / "b").glob("t-*.jsonl")).read_text())["msg"]
    assert h1 != h2                                   # sal próprio por diretório
    assert (tmp_path / "a" / ".sal").exists()
    assert (tmp_path / "a" / ".sal").stat().st_mode & 0o777 == 0o600


def test_env_sal_deterministico(tmp_path):
    base = tmp_path / "t.jsonl"
    telemetria._registrar(base, "sal-fixo", {"msg": "x"})
    h = json.loads(next(tmp_path.glob("t-*.jsonl")).read_text())["msg"]
    assert h == telemetria.hash_mensagem("x", b"sal-fixo")
    assert not (tmp_path / ".sal").exists()           # env manda; não gera arquivo


def test_desligado_nao_cria_nada(tmp_path, monkeypatch):
    monkeypatch.setattr(telemetria, "settings",
                        SimpleNamespace(log_metadados=None, log_sal=""))
    telemetria.registrar(msg="x", rota="perguntar")
    assert not list(tmp_path.iterdir())


def test_falha_de_disco_nao_sobe(tmp_path, monkeypatch):
    """Falha no log é acessório: `registrar` engole e a resposta segue."""
    monkeypatch.setattr(telemetria, "settings",
                        SimpleNamespace(log_metadados=tmp_path / "t.jsonl",
                                        log_sal=""))

    def explode(*_a, **_k):
        raise OSError("disco cheio")

    monkeypatch.setattr(telemetria, "_registrar", explode)
    telemetria.registrar(msg="x", rota="perguntar")   # não levanta


def test_nome_do_arquivo_e_por_dia(tmp_path):
    assert telemetria._arquivo(tmp_path / "trafego.jsonl", "2026-10-18").name \
        == "trafego-2026-10-18.jsonl"


def test_registrar_usa_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(telemetria, "settings",
                        SimpleNamespace(log_metadados=tmp_path / "trafego.jsonl",
                                        log_sal=""))
    telemetria.registrar(msg="x", rota="perguntar")
    assert list(tmp_path.glob("trafego-*.jsonl"))


def test_telemetria_emite_spans_sem_conteudo_clinico_sensivel(monkeypatch):
    from contextlib import contextmanager
    from opentelemetry import trace

    registrados: dict[str, object] = {}

    class _SpanFake:
        def set_attribute(self, chave, valor):
            registrados[chave] = valor

    class _TracerFake:
        @contextmanager
        def start_as_current_span(self, nome, **_kwargs):
            registrados["nome"] = nome
            yield _SpanFake()

    monkeypatch.setattr(trace, "get_tracer", lambda _nome: _TracerFake())
    with telemetria.span_otel(
        "rag.recuperar",
        {"latencia_ms": 10.5, "hits": 5, "texto": "paciente em estado grave"},
    ):
        pass
    assert registrados["nome"] == "rag.recuperar"
    assert "texto" not in registrados
    assert registrados["latencia_ms"] == 10.5
    assert registrados["hits"] == 5

