from collections import Counter

import pytest

from epidemai import estado_conversacional as estado


def test_composicao_uma_analise_por_chave(monkeypatch):
    from types import SimpleNamespace
    from epidemai import parametrizacao, resolvedor, composicao_nlu
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
    chamadas = Counter()
    original = parametrizacao.parametrizar_span
    def contar(texto, *, permitir_elipse=False):
        chamadas[(texto, permitir_elipse)] += 1
        return original(texto, permitir_elipse=permitir_elipse)
    monkeypatch.setattr(parametrizacao, "parametrizar_span", contar)
    monkeypatch.setattr(resolvedor, "parametrizar_span", contar)
    monkeypatch.setattr(estado, "parametrizar_span", contar)
    texto = "E em 2023?"
    anterior = "Quantos casos de mulheres em 2022?"
    anotacao = AnotacaoNLU(
        versao="1.0.0", id="t", familia_id="t",
        entrada={"pergunta": texto, "historico": [anterior]}, esclarecimento=None,
        componentes=[{"id": "c", "trecho": {"fonte": "pergunta", "inicio": 0,
            "fim": len(texto), "texto": texto}, "decisao": "executar", "depende_de": []}])
    neurais = []
    def predizer(*args):
        neurais.append(args)
        return SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})
    for _ in range(2):
        chamadas.clear()
        plano = composicao_nlu.compor_plano(texto,
            [{"role": "user", "content": anterior}],
            preditor=SimpleNamespace(predizer=predizer))
        assert len(plano.validas) == 1
        assert max(chamadas.values()) == 1, chamadas
        assert plano.validas[0][1].filtros.sexo == "F"
        plano.validas[0][1].filtros._f.sexo = "M"
    assert len(neurais) == 2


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


@pytest.mark.parametrize("texto,historico", [
    ("Quantos casos em 2024?", []),
    ("E em 2023?", ["Quantos casos de mulheres em 2022?"]),
    ("Em todos os anos não há nenhum caso??", ["Taxa de letalidade dos homens com 22 anos em alto do sumare?"]),
    ("Qual foi o principal agente etiológico?", ["Quantos casos em 2022? E a vacinação?"]),
    ("E mulheres?", ["Quantos casos em 2022?", "Quantos casos sem UTI?"]),
    ("Quantos casos em 2022?", ["O que é dengue?"]),
    ("Quantos casos de SRAG em 2022?", ["O que é dengue?"]),
    ("Quantos casos em 2022?;Quantos óbitos em 2023?", ["Quantos casos de mulheres em 2021?"]),
])
def test_reuso_equivale_fluxo_sem_memoizacao(monkeypatch, texto, historico):
    from types import SimpleNamespace
    from epidemai import analise_request, composicao_nlu, parametrizacao
    from epidemai.estado_conversacional import _resolver_turno, _extrair_contexto
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
    original = parametrizacao.parametrizar_span
    chamadas = Counter()
    def contar(texto, *, permitir_elipse=False):
        chamadas[(texto, permitir_elipse)] += 1
        return original(texto, permitir_elipse=permitir_elipse)
    monkeypatch.setattr(parametrizacao, "parametrizar_span", contar)
    componentes = []
    inicio = 0
    for i, parte in enumerate(texto.split(";")):
        componentes.append(dict(id=str(i), trecho=dict(fonte="pergunta",
            inicio=inicio, fim=inicio+len(parte), texto=parte), decisao="executar", depende_de=[]))
        inicio += len(parte)+1
    anotacao = AnotacaoNLU(versao="1.0.0", id="t", familia_id="t",
        entrada=dict(pergunta=texto, historico=historico),
        componentes=componentes, esclarecimento=None)
    neurais = []
    def predizer(*args):
        neurais.append(args)
        return SimpleNamespace(anotacao=anotacao, confianca=1., seletiva={})
    kwargs = dict(preditor=SimpleNamespace(predizer=predizer))
    hist = [dict(role="user", content=m) for m in historico]
    plano = composicao_nlu.compor_plano(texto, hist, **kwargs)
    inferencias_primeira = len(neurais)
    assert inferencias_primeira == (0 if plano.decisao.rota.value == "DOCUMENTAL" else 1)
    assert all(n == 1 for n in chamadas.values()), chamadas
    class SemMemo(analise_request._AnaliseRequest):
        def parametros(self, texto, permitir_elipse=False):
            return original(texto, permitir_elipse=permitir_elipse)
        def mesclar(self, texto, historico):
            return _resolver_turno(texto, historico, self)
        def contexto(self, historico):
            return _extrair_contexto(historico, self)
    monkeypatch.setattr(analise_request, "_AnaliseRequest", SemMemo)
    baseline = composicao_nlu.compor_plano(texto, hist, **kwargs)
    assert plano.decisao == baseline.decisao
    assert plano.invalidas == baseline.invalidas
    assert [(t, s.model_dump()) for t, s in plano.validas] == [
        (t, s.model_dump()) for t, s in baseline.validas]
    assert len(neurais) == 2 * inferencias_primeira


def test_empacotador_compartilhado_snapshot_e_roundtrip():
    from epidemai.resolvedor import resolver_consulta_analitica
    from epidemai.query_spec import QuerySpec
    from epidemai.estado_conversacional import _contexto_de_spec, _materializar_spec
    spec, _, _ = resolver_consulta_analitica("Quantos casos de mulheres em 2022?")
    contexto = _contexto_de_spec(spec)
    copia = _materializar_spec(contexto)
    assert copia.model_dump() == spec.model_dump()
    assert QuerySpec.model_validate(copia.model_dump()).model_dump() == spec.model_dump()
    contexto.filtros.sexo = "M"
    assert copia.filtros.sexo == "F"
    copia.filtros._f.anos_epi.append(2026)
    assert spec.filtros.anos_epi == [2022]
    assert copia.metrica == spec.metrica


def test_mescla_request_memoizada_com_copias(monkeypatch):
    from epidemai.analise_request import _AnaliseRequest
    original = estado._resolver_turno
    chamadas = []
    def contar(texto, historico, analise=None):
        chamadas.append((texto, historico))
        return original(texto, historico, analise)
    monkeypatch.setattr(estado, "_resolver_turno", contar)
    hist = [{"role": "user", "content": "Quantos casos de mulheres em 2022?"}]
    request = _AnaliseRequest()
    primeira = request.mesclar("E em 2023?", hist)
    primeira.spec.filtros._f.sexo = "M"
    segunda = request.mesclar("E em 2023?", [dict(m) for m in hist])
    assert segunda.spec.filtros.sexo == "F"
    assert len(chamadas) == 1
    assert _AnaliseRequest().mesclar("E em 2023?", hist).spec.filtros.sexo == "F"
    assert len(chamadas) == 2
