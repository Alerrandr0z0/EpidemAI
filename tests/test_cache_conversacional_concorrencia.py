"""Regressões determinísticas das transações do LRU conversacional."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, current_thread

import epidemai.estado_conversacional as estado


def test_hit_concorrente_com_eviccao(monkeypatch):
    hit_observado = Event()
    concorrente_avancou = Event()
    resultado = (None, ["original"], None)

    class LockObservado:
        def __init__(self):
            self.lock = Lock()

        def __enter__(self):
            if current_thread().name.startswith("eviccao"):
                concorrente_avancou.set()
            self.lock.acquire()

        def __exit__(self, *args):
            self.lock.release()

    class CacheObservado(OrderedDict):
        def __contains__(self, chave):
            presente = super().__contains__(chave)
            if chave == "alvo" and presente:
                hit_observado.set()
                assert concorrente_avancou.wait(5), "evicção não iniciou"
            return presente

    cache = CacheObservado(
        (("alvo" if i == 0 else str(i)), resultado) for i in range(256)
    )
    monkeypatch.setattr(estado, "_CACHE_RESOLVER", cache)
    monkeypatch.setattr(estado, "_CACHE_RESOLVER_LOCK", LockObservado(), raising=False)
    monkeypatch.setattr(estado, "resolver_consulta_analitica", lambda texto: resultado)

    def inserir():
        assert hit_observado.wait(5), "hit não iniciou"
        try:
            return estado._resolver_com_cache("nova")
        finally:
            concorrente_avancou.set()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hit") as hits:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="eviccao") as misses:
            hit = hits.submit(estado._resolver_com_cache, "alvo")
            miss = misses.submit(inserir)
            assert hit.result(timeout=10) == resultado
            assert miss.result(timeout=10) == resultado

    assert len(cache) == 256
    assert "alvo" in list(cache)
    assert "1" not in cache
    assert list(cache)[-1] == "nova"


def test_cache_preserva_copia_profunda_e_lru(monkeypatch):
    cache = OrderedDict()
    spec = estado._materializar_spec(
        estado.ContextoAtivo(filtros=estado.Filtros(bairros=["Centro"]))
    )
    chamadas = []

    def resolver(texto):
        chamadas.append(texto)
        return spec.model_copy(deep=True), ["original"], None

    monkeypatch.setattr(estado, "_CACHE_RESOLVER", cache)
    monkeypatch.setattr(estado, "resolver_consulta_analitica", resolver)
    assert estado._CACHE_LIMITE == 256
    primeira, sobras, _ = estado._resolver_com_cache("alvo")
    primeira.filtros.clear()
    sobras.append("mutação")
    segunda, outras_sobras, _ = estado._resolver_com_cache("alvo")
    assert segunda.filtros
    assert outras_sobras == ["original"]
    assert chamadas == ["alvo"]
    assert segunda is not primeira
    for i in range(255):
        estado._resolver_com_cache(str(i))
    estado._resolver_com_cache("alvo")
    estado._resolver_com_cache("nova")
    assert len(cache) == 256
    assert "0" not in cache
    assert "alvo" in cache
