import hashlib

import pytest

from epidemai.nlu.servico import carregar_pesos_verificados


def test_hash_invalido_nao_deserializa(tmp_path, monkeypatch):
    import torch

    arquivo = tmp_path / "pesos.pt"
    arquivo.write_bytes(b"invalido")
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("desserializou"))
    with pytest.raises(ValueError, match="SHA256"):
        carregar_pesos_verificados(arquivo, "0" * 64)


def test_loader_restrito_cpu(tmp_path, monkeypatch):
    import torch

    arquivo = tmp_path / "pesos.pt"
    arquivo.write_bytes(b"pesos")
    chamadas = []
    monkeypatch.setattr(torch, "load", lambda *a, **kw: chamadas.append(kw) or {"modelo": {}})
    carregar_pesos_verificados(arquivo, hashlib.sha256(b"pesos").hexdigest())
    assert chamadas == [{"map_location": "cpu", "weights_only": True}]


def test_predizer_uma_passagem_e_libera_lock(monkeypatch):
    import threading
    from epidemai.nlu import servico
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU

    runtime = object.__new__(servico.ServicoNLU)
    runtime._lock = threading.Lock()
    runtime._timeout = .01
    runtime._config = {"limite": 64, "orcamento_tokens": 32}
    runtime._modelo = object()
    runtime._tokenizer = object()
    runtime._limiares = servico.LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.05)
    runtime._politica = servico.PoliticaSeletivaNLU(limiar_confianca=.75)
    chamadas = []
    monkeypatch.setattr(servico, "preparar_entrada", lambda *a, **kw: object())

    def inferir(modelo, entrada, *a, **kw):
        chamadas.append(entrada)
        return AnotacaoNLU(
            versao="1.0.0", id="runtime", familia_id="runtime",
            entrada=entrada, componentes=[], esclarecimento="Esclareça o pedido.",
        ), None, []

    monkeypatch.setattr(servico, "inferir_preparado", inferir)
    resultado = runtime.predizer("Qual total?", [])
    assert len(chamadas) == 1
    assert resultado.confianca == 0
    assert resultado.seletiva["aceito_seletivo"] is False
    assert not runtime._lock.locked()
    runtime._lock.acquire()
    with pytest.raises(TimeoutError):
        runtime.predizer("Qual total?", [])
    runtime._lock.release()

    def falhar(*a, **kw):
        raise ValueError("falha explícita")

    monkeypatch.setattr(servico, "inferir_preparado", falhar)
    with pytest.raises(ValueError, match="falha explícita"):
        runtime.predizer("Qual total?", [])
    assert not runtime._lock.locked()
