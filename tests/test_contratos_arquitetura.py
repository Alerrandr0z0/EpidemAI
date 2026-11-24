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
    'epidemai.api', 'epidemai.pipeline', 'epidemai.retrieval', 'epidemai.deepsearch',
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
    from epidemai.consultas.contratos import OrquestradorConsultas, PlanejadorConsultas
    from epidemai.deepsearch import DeepsearchService
    from epidemai.guard import CitationGuard
    from epidemai.llm_client import LlmClient
    from epidemai.nlu.contratos import AnalisadorNLU
    from epidemai.orquestracao_externa import ServicoConsultas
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
    assert isinstance(_AnalisadorFake(), AnalisadorNLU)
    assert isinstance(_RerankerFake(), RerankerProtocol)
    assert isinstance(_RecuperadorFake(), RecuperadorDocumental)
    assert isinstance(_PipelineFake(), PipelineDocumental)
    assert isinstance(_PlanejadorFake(), PlanejadorConsultas)
    assert isinstance(_ProvedorConsultasFake(), ProvedorConsultas)
    assert isinstance(_DecisorRotaFake(), DecisorRota)
    assert isinstance(_OrquestradorChatFake(), OrquestradorChatProtocol)


def test_shims_rag_preservam_identidade() -> None:
    import epidemai.context as context_shim
    import epidemai.deepsearch as deepsearch_shim
    import epidemai.guard as guard_shim
    import epidemai.index_contract as ic_shim
    import epidemai.pipeline as pipeline_shim
    import epidemai.rag.deepsearch as deepsearch_real
    import epidemai.rag.geracao.contexto as context_real
    import epidemai.rag.geracao.guard as guard_real
    import epidemai.rag.contrato_indice as ic_real
    import epidemai.rag.pipeline as pipeline_real
    import epidemai.rag.recuperacao.retriever as retriever_real
    import epidemai.retrieval as retrieval_shim

    assert pipeline_shim is pipeline_real
    assert retrieval_shim is retriever_real
    assert guard_shim is guard_real
    assert context_shim is context_real
    assert ic_shim is ic_real
    assert deepsearch_shim is deepsearch_real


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

