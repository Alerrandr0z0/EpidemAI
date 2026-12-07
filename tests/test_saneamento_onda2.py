"""Testes de caracterização do saneamento da Onda 2."""
from __future__ import annotations

from types import SimpleNamespace

from epidemai.aplicacao.orquestrador_chat import OrquestradorChat
from epidemai.aplicacao.roteador_nlu import RoteadorHibridoNLU
from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.escopo import avaliar_escopo_e_planejar
from epidemai.consultas.orquestrador import ServicoConsultas
from epidemai.consultas.planejador_encoder import PlanejadorEncoder, _PareadorBekkoLazy
from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from epidemai.nlu.servico import ResultadoNLU


def _cat_dois_ops() -> Catalogo:
    return Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "total",
                    "descricao": "Total de casos.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {"ano": {"tipo": "inteiro", "nome_http": "years", "obrigatorio": False}},
                    "campo_resultado": "total",
                    "rotulo": "Total de casos",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                    "escopo_fixo_aceito": ["casos"],
                }
            ]
        }
    )


def test_clarificar_promovida_executa_planejador_uma_unica_vez() -> None:
    cat = _cat_dois_ops()
    chamadas = 0

    class _PlanejadorContador:
        def planejar(self, pergunta: str, historico: object):
            nonlocal chamadas
            chamadas += 1
            return avaliar_escopo_e_planejar(pergunta, cat, cat.operacoes[0], [], [], {})

    servico = ServicoConsultas(cat, planejador=_PlanejadorContador())  # type: ignore[arg-type]
    provedor = SimpleNamespace(obter=lambda: servico)
    q = "Quantos casos em 2024?"
    res_nlu = ResultadoNLU(
        anotacao=AnotacaoNLU(
            versao="2.0.0",
            id="u1",
            familia_id="f1",
            entrada=EntradaNLU(pergunta=q, historico=[]),
            componentes=[
                ComponenteNLU(
                    id="c0",
                    trecho=Trecho(fonte="pergunta", inicio=0, fim=len(q), texto=q),
                    decisao="clarificar",
                    depende_de=[],
                )
            ],
            esclarecimento=None,
        ),
        confianca=0.9,
        seletiva={"aceito_seletivo": True, "motivo_roteamento": "aceito"},
    )
    orq = OrquestradorChat(
        lambda: SimpleNamespace(indice_ok=True, erro_indice=None),  # type: ignore[arg-type]
        provedor,  # type: ignore[arg-type]
        decisor=RoteadorHibridoNLU(lambda: SimpleNamespace(predizer=lambda *_: res_nlu), provedor_consultas=provedor),
        decisor_ativo=lambda: True,
    )
    prep = orq.preparar(q, [], tem_imagem=False)
    assert prep.modo == "consulta"
    assert prep.resposta_consulta is not None
    assert prep.resposta_consulta["rota"] == "CONFIRMAR"
    assert chamadas == 1


def test_planejador_reutiliza_modelo_embedding_injetado() -> None:
    import numpy as np

    cat = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "op1",
                    "descricao": "Casos por ano.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op1",
                    "parametros": {"ano": {"tipo": "inteiro", "nome_http": "years", "obrigatorio": False}},
                    "campo_resultado": "total",
                    "rotulo": "Casos",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                },
                {
                    "id": "op2",
                    "descricao": "Óbitos por ano.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op2",
                    "parametros": {"ano": {"tipo": "inteiro", "nome_http": "years", "obrigatorio": False}},
                    "campo_resultado": "total",
                    "rotulo": "Óbitos",
                    "unidade": "óbitos",
                    "fonte": "provedor-teste",
                },
            ]
        }
    )
    chamadas_encode = 0

    class _ModeloFake:
        def encode(self, textos, normalize_embeddings=True):
            nonlocal chamadas_encode
            chamadas_encode += 1
            return np.ones((len(textos), 4), dtype=np.float32)

    modelo_compartilhado = _ModeloFake()
    pareador = _PareadorBekkoLazy(obter_modelo_embedding=lambda: modelo_compartilhado)
    pl = PlanejadorEncoder(
        cat,
        pareador=pareador,
        extrator=SimpleNamespace(extrair=lambda q, r: []),
    )
    pl.planejar("Quantos casos em 2024?", [])
    assert pareador._modelo is modelo_compartilhado
    assert chamadas_encode == 2


def test_pareador_invalida_cache_quando_parametros_mudam() -> None:
    import numpy as np

    class _ModeloFake:
        def __init__(self) -> None:
            self.chamadas = 0

        def encode(self, textos, normalize_embeddings=True):
            self.chamadas += 1
            return np.ones((len(textos), 4), dtype=np.float32)

    cat1 = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "op1",
                    "descricao": "Mesma descrição.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op1",
                    "parametros": {"ano": {"tipo": "inteiro", "nome_http": "years", "obrigatorio": False}},
                    "campo_resultado": "total",
                    "rotulo": "Op1",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                },
                {
                    "id": "op2",
                    "descricao": "Outra.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op2",
                    "parametros": {},
                    "campo_resultado": "total",
                    "rotulo": "Op2",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                },
            ]
        }
    )
    cat2 = Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "op1",
                    "descricao": "Mesma descrição.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op1",
                    "parametros": {"uf": {"tipo": "texto", "nome_http": "uf", "obrigatorio": False}},
                    "campo_resultado": "total",
                    "rotulo": "Op1",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                },
                {
                    "id": "op2",
                    "descricao": "Outra.",
                    "recorte_publico": "Brasil.",
                    "url": "http://127.0.0.1:9999/op2",
                    "parametros": {},
                    "campo_resultado": "total",
                    "rotulo": "Op2",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                },
            ]
        }
    )
    modelo = _ModeloFake()
    pareador = _PareadorBekkoLazy(obter_modelo_embedding=lambda: modelo)
    pareador.selecionar("teste", cat1)
    assert len(pareador._cache) == 1
    pareador.selecionar("teste", cat2)
    assert len(pareador._cache) == 2


def test_deepsearch_reranker_usa_cache_compartilhado_openvino(monkeypatch) -> None:
    from epidemai.core.config import Settings
    from epidemai.rag.deepsearch import _Reranker

    monkeypatch.setattr(_Reranker, "_ce", None)
    chamado = {}

    class _OvFake:
        def pontuar(self, pares):
            chamado["n"] = len(pares)
            return [0.9 for _ in pares]

    monkeypatch.setattr(
        "epidemai.rag.recuperacao.reranker.obter_openvino_reranker_compartilhado",
        lambda cfg: _OvFake(),
    )
    rk = _Reranker(Settings(rerank_engine="openvino"))
    ids, scores = rk.rerank("pergunta", [1], {1: "texto"})
    assert ids == [1]
    assert scores == [0.9]
    assert chamado["n"] == 1
