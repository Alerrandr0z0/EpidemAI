"""Testes estruturais de contratos, shims de compatibilidade e isolamento (ADR-008 Fatia 2)."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import pickle
import subprocess
import sys

import pytest


def test_importacao_contratos_e_core_sem_dependencias_pesadas() -> None:
    """Importar ``epidemai.core`` e ``*/contratos.py`` não deve carregar torch, web ou RAG."""
    codigo = """
import sys
import epidemai.core.config
import epidemai.core.telemetria
import epidemai.core.contratos
import epidemai.nlu.contratos
import epidemai.rag.contratos
import epidemai.consultas.contratos
import epidemai.aplicacao.contratos

proibidos = {
    'torch', 'transformers', 'sentence_transformers', 'huggingface_hub',
    'fastapi', 'starlette', 'httpx', 'sqlite3',
    'epidemai.api', 'epidemai.http', 'epidemai.pipeline', 'epidemai.retrieval',
    'epidemai.rag.deepsearch', 'epidemai.rag.pipeline', 'epidemai.rag.recuperacao.retriever',
}
carregados = {
    nome for nome in sys.modules
    if nome in proibidos or any(nome.startswith(p + '.') for p in proibidos)
}
assert not carregados, sorted(carregados)
"""
    raiz = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(raiz / "src"))
    resultado = subprocess.run(
        [sys.executable, "-c", codigo],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert resultado.returncode == 0, resultado.stdout + resultado.stderr


def test_shims_preservam_identidade_raiz_e_pickle() -> None:
    import epidemai.config as config_shim
    import epidemai.core.config as config_core
    import epidemai.core.telemetria as tel_core
    import epidemai.telemetria as tel_shim

    assert config_shim is config_core
    assert tel_shim is tel_core
    assert config_core.RAIZ == Path(__file__).resolve().parents[1]
    assert pickle.loads(pickle.dumps(config_core.Settings)) is config_shim.Settings


def test_dtos_congelados_rejeitam_mutacao() -> None:
    from epidemai.aplicacao.contratos import PreparoAtendimento
    from epidemai.consultas.contratos import PropostaConsulta
    from epidemai.core.contratos import MensagemChat

    msg = MensagemChat(role="user", content="teste")
    preparo = PreparoAtendimento(modo="rag")
    proposta = PropostaConsulta(
        operacao="casos_srag",
        recorte_publico="Brasil 2024",
        argumentos={"ano": 2024},
        token="tok",
    )
    with pytest.raises(FrozenInstanceError):
        msg.content = "x"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        preparo.modo = "consulta"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        proposta.operacao = "outro"  # type: ignore[misc]


def test_conformidade_estrutural_protocolos_producao_e_dubles() -> None:
    from epidemai.aplicacao.contratos import (
        DecisorRota,
        OrquestradorChatProtocol,
        PreparoAtendimento,
        ProvedorConsultas,
    )
    from epidemai.aplicacao.orquestrador_chat import (
        OrquestradorChat,
        ProvedorConsultasConfig,
    )
    from epidemai.consultas.contratos import (
        ClienteChatConsulta,
        OrquestradorConsultas,
        PlanejadorConsultas,
    )
    from epidemai.consultas.orquestrador import ServicoConsultas
    from epidemai.rag.deepsearch import DeepsearchService
    from epidemai.rag.geracao.guard import CitationGuard
    from epidemai.rag.geracao.llm_client import LlmClient
    from epidemai.nlu.contratos import AnalisadorNLU
    from epidemai.rag.contratos import (
        ClienteLLMProtocol,
        PesquisadorWeb,
        PipelineDocumental,
        RecuperadorDocumental,
        RerankerProtocol,
        VerificadorFidelidade,
    )

    class _AnalisadorFake:
        def predizer(self, pergunta: str, historico: list[str]):
            return None

    class _RerankerFake:
        def rerank(self, pergunta: str, candidatos: list[int], k: int) -> list[int]:
            return candidatos[:k]

        def status(self) -> dict[str, object]:
            return {"ok": True}

    class _RecuperadorFake:
        def buscar(self, pergunta: str, top_k=None, topico=None, trace=None) -> list:
            return []

        def reranker_status(self) -> dict[str, object]:
            return {}

        def warmup_reranker(self) -> dict[str, object]:
            return {}

        def fechar(self) -> None:
            return None

    class _PipelineFake:
        indice_ok = True
        erro_indice = None

        def status(self) -> dict:
            return {}

        def warmup(self) -> dict:
            return {}

        def buscar(self, pergunta: str, historico=None) -> dict:
            return {}

        def responder(self, pergunta: str, historico=None, midia=None) -> dict:
            return {}

        def responder_stream(self, pergunta: str, historico=None, midia=None):
            yield {}

    class _PlanejadorFake:
        def planejar(self, pergunta: str, historico: list[dict]):
            return None

    class _ProvedorConsultasFake:
        def obter(self):
            return None

    class _DecisorRotaFake:
        def decidir(self, pergunta: str, historico: list[dict]):
            return "rag"

    class _OrquestradorChatFake:
        def preparar(self, pergunta: str, historico: list[dict], *, tem_imagem: bool, confirmacao_consulta=None):
            return PreparoAtendimento(modo="rag")

        def responder(self, preparo: PreparoAtendimento, pergunta: str, historico: list[dict], *, midia=None) -> dict:
            return {}

        def responder_stream(self, preparo: PreparoAtendimento, pergunta: str, historico: list[dict], *, midia=None):
            yield {}

    assert issubclass(CitationGuard, VerificadorFidelidade)
    assert issubclass(LlmClient, ClienteLLMProtocol)
    assert issubclass(DeepsearchService, PesquisadorWeb)
    assert issubclass(ServicoConsultas, OrquestradorConsultas)
    assert issubclass(ProvedorConsultasConfig, ProvedorConsultas)
    assert issubclass(OrquestradorChat, OrquestradorChatProtocol)
    assert issubclass(LlmClient, ClienteChatConsulta)
    assert isinstance(_AnalisadorFake(), AnalisadorNLU)
    assert isinstance(_RerankerFake(), RerankerProtocol)
    assert isinstance(_RecuperadorFake(), RecuperadorDocumental)
    assert isinstance(_PipelineFake(), PipelineDocumental)
    assert isinstance(_PlanejadorFake(), PlanejadorConsultas)
    assert isinstance(_ProvedorConsultasFake(), ProvedorConsultas)
    assert isinstance(_DecisorRotaFake(), DecisorRota)
    assert isinstance(_OrquestradorChatFake(), OrquestradorChatProtocol)


def test_shims_rag_preservam_identidade() -> None:
    import epidemai.api as api_shim
    import epidemai.context as context_shim
    import epidemai.guard as guard_shim
    import epidemai.http.api as api_real
    import epidemai.llm_client as llm_shim
    import epidemai.pipeline as pipeline_shim
    import epidemai.rag.geracao.contexto as context_real
    import epidemai.rag.geracao.guard as guard_real
    import epidemai.rag.geracao.llm_client as llm_real
    import epidemai.rag.pipeline as pipeline_real
    import epidemai.rag.recuperacao.retriever as retriever_real
    import epidemai.retrieval as retrieval_shim

    assert pipeline_shim is pipeline_real
    assert retrieval_shim is retriever_real
    assert guard_shim is guard_real
    assert context_shim is context_real
    assert llm_shim is llm_real
    assert api_shim is api_real

    raiz_pkg = Path(__file__).resolve().parents[1] / "src" / "epidemai"
    removidos = (
        "hierarquia.py",
        "lexical.py",
        "paginas.py",
        "wrapper_litert.py",
        "compat.py",
        "reranker.py",
        "hippo.py",
        "recusa.py",
        "openvino_reranker.py",
        "deepsearch.py",
        "index_contract.py",
    )
    for nome in removidos:
        assert not (raiz_pkg / nome).exists(), f"shim interno obsoleto ainda presente: {nome}"


def test_rag_pipeline_aceita_injecao_direta_sem_indice() -> None:
    from epidemai.core.config import Settings
    from epidemai.rag.contratos import PipelineDocumental
    from epidemai.rag.pipeline import RagPipeline
    from epidemai.rag.recuperacao.retriever import SearchHit

    class _LlmFake:
        def __init__(self) -> None:
            self.chamadas: list[list[dict]] = []

        def disponivel(self, timeout: float = 5.0) -> bool:
            return True

        def chat(self, mensagens: list[dict], max_tokens: int = 700, *, deadline=None) -> str:
            self.chamadas.append(mensagens)
            return "A dengue deve ser notificada no Sinan [1]."

        def chat_stream(self, mensagens: list[dict], max_tokens: int = 700, *, deadline=None):
            yield "A dengue [1]."

    class _RetrieverFake:
        def __init__(self) -> None:
            self.consultas: list[str] = []

        def buscar(self, pergunta: str, top_k=None, topico=None, trace=None):
            self.consultas.append(pergunta)
            return [
                SearchHit(
                    chunk_id=1,
                    score=0.95,
                    titulo="Notificação de Dengue",
                    contexto="[Contexto Clínico: Guia: Guia de vigilância em saúde | Agravo: Dengue | Seção: Notificação]",
                    corpo="Dengue exige notificação compulsória no Sinan.",
                    guia="Guia de vigilância em saúde - vol. 1",
                    capitulo="Dengue",
                    secao="Notificação",
                    origens=["denso", "bm25"],
                    pagina=10,
                ),
            ]

        def reranker_status(self) -> dict[str, object]:
            return {"ativo": False}

        def warmup_reranker(self) -> dict[str, object]:
            return {}

        def fechar(self) -> None:
            return None

    llm_fake = _LlmFake()
    ret_fake = _RetrieverFake()
    pipe = RagPipeline(Settings(), llm=llm_fake, retriever=ret_fake)

    assert pipe.indice_ok is True
    assert isinstance(pipe, PipelineDocumental)

    res_busca = pipe.buscar("Como notificar dengue?")
    assert res_busca["n_hits"] == 1
    assert ret_fake.consultas == ["Como notificar dengue?"]

    res_resp = pipe.responder("Como notificar dengue?")
    assert res_resp["selo"] == "DOCUMENTAL"
    assert res_resp["guard"]["aprovado"] is True
    assert len(llm_fake.chamadas) == 1


def test_shims_consultas_preservam_identidade() -> None:
    import epidemai.consultas.catalogo as catalogo_real
    import epidemai.consultas.orquestrador as orquestrador_real
    import epidemai.consultas_externas as catalogo_shim
    import epidemai.orquestracao_externa as orquestrador_shim

    assert catalogo_shim is catalogo_real
    assert orquestrador_shim is orquestrador_real


def test_orquestrador_chat_e_container_com_di_pura() -> None:
    import json
    from types import SimpleNamespace
    from fastapi.testclient import TestClient

    from epidemai.http import api
    from epidemai.aplicacao.container import ContainerApp
    from epidemai.aplicacao.contratos import PreparoAtendimento
    from epidemai.aplicacao.orquestrador_chat import (
        ConfiguracaoConsultasIndisponivel,
        ConsultasIndisponiveis,
        IndiceRagIndisponivel,
        OrquestradorChat,
    )

    class _PipelineDuble:
        def __init__(self, *, indice_ok: bool = True, erro_indice: str | None = None) -> None:
            self.indice_ok = indice_ok
            self.erro_indice = erro_indice
            self.cfg = SimpleNamespace(
                llm_url="http://127.0.0.1:8081",
                embedding_model="fake-emb",
                rerank_enabled=False,
                warmup_boot=False,
                deepsearch_timeout=5.0,
            )
            self.chamadas_responder: list[str] = []

        def status(self) -> dict:
            return {"status": "ok", "indice_ok": self.indice_ok, "modo": "di-puro"}

        def warmup(self) -> dict:
            return {"warmup": "ok"}

        def buscar(self, pergunta: str, historico=None) -> dict:
            return {"pergunta": pergunta, "n_hits": 1, "contexto": "ctx", "chunks": []}

        def responder(self, pergunta: str, historico=None, midia=None) -> dict:
            self.chamadas_responder.append(pergunta)
            return {
                "resposta": "Resposta documental [1].",
                "selo": "DOCUMENTAL",
                "fontes": [{"n": 1, "citacao": "MS 2024", "pagina": 12, "trecho": "abc"}],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                "recuperacao": {"n_hits": 1, "chunks": []},
            }

        def responder_stream(self, pergunta: str, historico=None, midia=None):
            yield {"tipo": "inicio", "fontes": [], "n_hits": 1, "contexto_chars": 10}
            yield {"tipo": "delta", "texto": "Resposta"}
            yield {
                "tipo": "fim",
                "resposta": "Resposta",
                "selo": "DOCUMENTAL",
                "fontes": [],
                "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
            }

    class _ServicoConsultasDuble:
        def __init__(self, resposta=None, erro: Exception | None = None) -> None:
            self._resposta = resposta
            self._erro = erro

        def responder(self, pergunta: str, historico, confirmacao=None):
            if self._erro is not None:
                raise self._erro
            return self._resposta

    class _ProvedorDuble:
        def __init__(self, servico=None, erro: Exception | None = None) -> None:
            self._servico = servico
            self._erro = erro

        def obter(self):
            if self._erro is not None:
                raise self._erro
            return self._servico

    pipe_ok = _PipelineDuble(indice_ok=True)
    envelope_consulta = {
        "resposta": "Total confirmado: 42 casos.",
        "selo": "DADO_PARCIAL",
        "fontes": [{"n": 1, "citacao": "Painel MS", "pagina": None, "trecho": "recorte"}],
        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": "ok"},
        "rota": "CONSULTAR",
        "motivo": "consulta_confirmada",
    }
    orq_consulta = OrquestradorChat(
        lambda: pipe_ok,
        _ProvedorDuble(servico=_ServicoConsultasDuble(resposta=envelope_consulta)),
    )
    preparo_c = orq_consulta.preparar("Quantos casos?", [], tem_imagem=False)
    assert isinstance(preparo_c, PreparoAtendimento)
    assert preparo_c.modo == "consulta"
    assert orq_consulta.responder(preparo_c, "Quantos casos?", [])["selo"] == "DADO_PARCIAL"
    eventos_c = list(orq_consulta.responder_stream(preparo_c, "Quantos casos?", [], latencia_consulta_s=0.1))
    assert [e["tipo"] for e in eventos_c] == ["inicio", "delta", "fim"]
    assert eventos_c[-1]["latencia_total_s"] == 0.1

    orq_rag = OrquestradorChat(lambda: pipe_ok, _ProvedorDuble(servico=_ServicoConsultasDuble(resposta=None)))
    preparo_r = orq_rag.preparar("O que é dengue?", [], tem_imagem=False)
    assert preparo_r.modo == "rag"
    assert orq_rag.responder(preparo_r, "O que é dengue?", [])["selo"] == "DOCUMENTAL"
    assert pipe_ok.chamadas_responder == ["O que é dengue?"]

    orq_sem_indice = OrquestradorChat(
        lambda: _PipelineDuble(indice_ok=False, erro_indice="ausente"),
        _ProvedorDuble(servico=_ServicoConsultasDuble(resposta=None)),
    )
    with pytest.raises(IndiceRagIndisponivel, match="ausente"):
        orq_sem_indice.preparar("O que é dengue?", [], tem_imagem=False)

    orq_cfg_erro = OrquestradorChat(
        lambda: pipe_ok,
        _ProvedorDuble(erro=ConfiguracaoConsultasIndisponivel("cfg inválida")),
    )
    with pytest.raises(ConfiguracaoConsultasIndisponivel):
        orq_cfg_erro.preparar("Quantos casos?", [], tem_imagem=False)

    orq_svc_erro = OrquestradorChat(
        lambda: pipe_ok,
        _ProvedorDuble(servico=_ServicoConsultasDuble(erro=RuntimeError("boom"))),
    )
    with pytest.raises(ConsultasIndisponiveis):
        orq_svc_erro.preparar("Quantos casos?", [], tem_imagem=False)

    class _DeepsearchDuble:
        cfg = SimpleNamespace(deepsearch_timeout=5.0)

        def disponivel(self, timeout: float = 2.0):
            return True, "ok"

        def pesquisar(self, pergunta: str, instructions: str = "", *, deadline=None):
            return {}

        def pesquisar_stream(self, pergunta: str, instructions: str = "", *, deadline=None):
            yield {}

    container = ContainerApp(
        obter_settings=lambda: SimpleNamespace(deepsearch_timeout=5.0),
        obter_pipeline=lambda: pipe_ok,
        obter_deepsearch=lambda: _DeepsearchDuble(),
        provedor_consultas=_ProvedorDuble(servico=_ServicoConsultasDuble(resposta=None)),
    )
    client = TestClient(api.criar_app(container=container))
    assert client.get("/health").status_code == 200
    assert client.get("/status").json() == {"status": "ok", "indice_ok": True, "modo": "di-puro"}
    assert client.post("/buscar", json={"mensagem": "Dengue"}).json()["n_hits"] == 1
    assert client.post("/perguntar", json={"mensagem": "Dengue?"}).json()["selo"] == "DOCUMENTAL"
    stream_resp = client.post("/perguntar-stream", json={"mensagem": "Dengue?"})
    assert stream_resp.status_code == 200
    tipos = [
        json.loads(bloco.removeprefix("data: "))["tipo"]
        for bloco in stream_resp.text.strip().split("\n\n")
    ]
    assert tipos == ["inicio", "delta", "fim", "latencia_total_s"]


