"""Testes unitários do sintetizador documental sem LLM (QFMDS + Colibri + MMR)."""
from __future__ import annotations

import numpy as np
import pytest

from epidemai.core.config import Settings
from epidemai.rag.contratos import ClienteLLMProtocol
from epidemai.rag.geracao.contexto import SEM_RESPOSTA
from epidemai.rag.geracao.guard import CitationGuard
from epidemai.rag.geracao.llm_client import montar_mensagens
from epidemai.rag.geracao.sintetizador_qfmds import SintetizadorQFMDS
from epidemai.rag.pipeline import RagPipeline


class _EmbFake:
    def encode(self, textos, normalize_embeddings=True, prompt_name=None):
        _ = (normalize_embeddings, prompt_name)
        vecs = []
        for t in textos:
            low = t.lower()
            if "24 horas" in low or "prazo" in low or "notific" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "dengue" in low or "febre" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


def test_qfmds_implementa_protocolo_e_warmup() -> None:
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())
    assert isinstance(s, ClienteLLMProtocol)
    assert s.disponivel() is True
    assert s.chat([{"role": "user", "content": "ok"}], max_tokens=1) == "ok"


def test_qfmds_seleciona_evidencia_remove_duplicata_e_passa_citation_guard() -> None:
    contexto = (
        "[Fonte 1] Guia de Vigilância › SRAG › Notificação\n"
        "A notificação de casos de SRAG hospitalizados e óbitos deve ser realizada em até 24 horas "
        "a partir da suspeita inicial. Informações administrativas gerais do sistema.\n\n---\n\n"
        "[Fonte 2] Guia Integrado › SRAG › Fluxo\n"
        "A notificação de casos de SRAG hospitalizados e óbitos deve ser realizada em até 24 horas "
        "a partir da suspeita inicial. A ficha do SIVEP-Gripe deve ser preenchida completamente."
    )
    pergunta = "Qual o prazo para notificar um caso de SRAG?"
    msgs = montar_mensagens(pergunta, contexto, [], "Instruções.")
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())

    resp = s.chat(msgs)
    assert "24 horas" in resp
    assert "[Fonte 1]" in resp
    # Deduplicação MMR: a frase repetida não deve aparecer duas vezes
    assert resp.lower().count("em até 24 horas") == 1
    veredito = CitationGuard(contexto).verificar(resp)
    assert veredito.aprovado is True

    # Stream entrega exatamente o mesmo conteúdo
    stream_txt = "".join(s.chat_stream(msgs))
    assert stream_txt == resp


def test_qfmds_sem_contexto_devolve_sem_resposta() -> None:
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())
    assert s.chat([{"role": "user", "content": "Pergunta sem contexto"}]) == SEM_RESPOSTA


def test_settings_e_pipeline_selecionam_modo_qfmds() -> None:
    assert Settings().geracao_modo == "llm"
    with pytest.raises(ValueError, match="geracao_modo inválido"):
        Settings(geracao_modo="invalido")

    from types import SimpleNamespace

    cfg = Settings(geracao_modo="qfmds")
    p = RagPipeline(cfg, retriever=SimpleNamespace(embeddings_carregados=True))
    assert isinstance(p.llm, SintetizadorQFMDS)
    assert p.status()["geracao_modo"] == "qfmds"
    assert p.llm_disponivel() is True


def test_cliente_geracao_auto_faz_fallback_para_qfmds_em_llm_indisponivel() -> None:
    from types import SimpleNamespace
    from epidemai.rag.geracao.llm_client import LlmIndisponivel
    from epidemai.rag.geracao.sintetizador_qfmds import ClienteGeracaoAuto

    class _LlmFora:
        def disponivel(self, timeout: float = 5.0) -> bool:
            _ = timeout
            return False

        def chat(self, mensagens, max_tokens: int = 2048, *, deadline=None) -> str:
            _ = (mensagens, max_tokens, deadline)
            raise LlmIndisponivel("offline")

        def chat_stream(self, mensagens, max_tokens: int = 2048, *, deadline=None):
            _ = (mensagens, max_tokens, deadline)
            raise LlmIndisponivel("offline")
            yield ""

    fallback = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())
    auto = ClienteGeracaoAuto(_LlmFora(), fallback)
    assert auto.disponivel() is True
    assert auto.llm_primario_disponivel() is False

    contexto = (
        "[Fonte 1] Guia › SRAG\n"
        "A notificação de casos de SRAG deve ser realizada em até 24 horas a partir da suspeita."
    )
    msgs = montar_mensagens("Qual o prazo para notificar SRAG?", contexto, [], "Instruções.")
    assert "24 horas" in auto.chat(msgs)
    assert "24 horas" in "".join(auto.chat_stream(msgs))

    cfg = Settings(geracao_modo="auto")
    p = RagPipeline(cfg, retriever=SimpleNamespace(embeddings_carregados=True))
    assert isinstance(p.llm, ClienteGeracaoAuto)
    assert p.status()["geracao_modo"] == "auto"


def test_qfmds_filtra_referencia_quadro_e_outro_agravo() -> None:
    contexto = (
        "[Fonte 1] Guia › Dengue\n"
        "A indicação para esse grupo está destacada no Quadro 15.\n"
        "Caso suspeito de dengue é o indivíduo com febre entre 2 e 7 dias.\n"
        "Óbito por chikungunya é todo paciente que morreu por chikungunya."
    )
    msgs = montar_mensagens("Qual a definição de caso de dengue?", contexto, [], "Instruções.")
    s = SintetizadorQFMDS(obter_modelo_embedding=lambda: _EmbFake())
    resp = s.chat(msgs)
    assert "Quadro 15" not in resp
    assert "chikungunya" not in resp.lower()
    assert "febre entre 2 e 7 dias" in resp
