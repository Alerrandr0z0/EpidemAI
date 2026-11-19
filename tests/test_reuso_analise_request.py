from collections import Counter

import pytest

from epidemai import estado_conversacional as estado


@pytest.mark.parametrize("texto,sexo,anos,metrica", [
    ("E em 2023?", "F", [2023], "casos_notificados"),
    ("Em todos os anos não há nenhum caso??", "F", [], "casos_notificados"),
    ("E óbitos?", "F", [2022], "obitos_totais"),
])
def test_merge_consumo_unico_e_resultado_isolado(monkeypatch, texto, sexo, anos, metrica):
    chamadas = Counter()
    original = estado.parametrizar_span
    def contar(texto, *, permitir_elipse=False):
        chamadas[(texto, permitir_elipse)] += 1
        return original(texto, permitir_elipse=permitir_elipse)
    monkeypatch.setattr(estado, "parametrizar_span", contar)
    def proibido(*args, **kwargs):
        pytest.fail("merge não deve reinterpretar parâmetros já reconhecidos")
    monkeypatch.setattr(estado, "_resolver_com_cache", proibido)
    contexto = estado.ContextoAtivo()
    contexto.filtros.sexo = "F"
    contexto.filtros.anos_epi = [2022]
    for _ in range(2):
        spec, sobras, erro = estado._aplicar_merge(texto, contexto)
        assert erro is None and sobras == []
        assert spec.filtros.sexo == sexo
        assert spec.filtros.anos_epi == anos
        assert spec.metrica.value == metrica
        spec.filtros._f.anos_epi.append(2026)
        assert contexto.filtros.anos_epi == [2022]
    assert chamadas == {(texto, True): 2}
