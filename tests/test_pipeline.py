"""O pipeline troca recusa por SEM_RESPOSTA sem tocar no texto documental.

Sem LLM real: o duplo devolve exatamente o texto que o modelo devolveria. O
que está sob teste é a decisão de contrato (selo/fontes), não a geração.
"""
from __future__ import annotations

from conftest import hit

from epidemai.core.config import settings
from epidemai.rag.geracao.contexto import INSTRUCOES, INSTRUCOES_ANCORA, SEM_RESPOSTA
from epidemai.rag.pipeline import RagPipeline


class FakeLlm:
    def __init__(self, texto: str):
        self.texto = texto

    def chat(self, mensagens) -> str:
        return self.texto

    def chat_stream(self, mensagens):
        yield self.texto


def _pipeline(texto: str) -> RagPipeline:
    p = RagPipeline.__new__(RagPipeline)
    p.cfg = settings
    p.llm = FakeLlm(texto)
    p.recuperar = lambda pergunta: [
        hit(1, corpo="O guia recomenda iniciar oseltamivir após a suspeita.",
            titulo="MANEJO CLÍNICO", pagina=42)
    ]
    return p


def test_recusa_vira_sem_resposta_sem_fontes():
    d = _pipeline(
        "O contexto fornecido não detalha o mecanismo solicitado. [Fonte 1]"
    ).responder("pergunta")

    assert d["selo"] == "SEM_RESPOSTA"
    assert d["resposta"] == SEM_RESPOSTA
    assert d["fontes"] == []
    assert d["guard"]["aprovado"] is True


def test_resposta_documental_continua_documental():
    d = _pipeline(
        "O guia recomenda iniciar oseltamivir após a suspeita [Fonte 1]."
    ).responder("pergunta")

    assert d["selo"] == "DOCUMENTAL"
    assert len(d["fontes"]) == 1
    assert d["fontes"][0]["pagina"] == 42
    assert d["fontes"][0]["trecho"].startswith("O guia recomenda")
    assert "[Fonte 1]" in d["resposta"]


def test_afirmacao_com_nao_continua_documental():
    d = _pipeline(
        "Não há transmissão sustentada entre humanos nesse cenário [Fonte 1]."
    ).responder("pergunta")

    assert d["selo"] == "DOCUMENTAL"


def test_stream_troca_recusa_no_fim():
    eventos = list(_pipeline(
        "Não encontrou."
    ).responder_stream("pergunta"))

    fim = eventos[-1]
    assert fim["tipo"] == "fim"
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["resposta"] == SEM_RESPOSTA
    assert fim["fontes"] == []


def test_restricao_extra_so_em_pergunta_com_ancora():
    p = _pipeline("x")

    assert p._instrucoes("Qual o prazo para notificar SRAG?") == INSTRUCOES
    com_ancora = p._instrucoes(
        "Qual a janela de oportunidade do oseltamivir?")
    assert com_ancora == INSTRUCOES + INSTRUCOES_ANCORA


def test_stream_documental_nao_muda():
    eventos = list(_pipeline(
        "O guia recomenda iniciar oseltamivir após a suspeita [Fonte 1]."
    ).responder_stream("pergunta"))

    fim = eventos[-1]
    assert fim["tipo"] == "fim"
    assert fim["selo"] == "DOCUMENTAL"
    assert len(fim["fontes"]) == 1


# ---------- gated retrieval: dependência conversacional ----------

from epidemai.rag.pipeline import _ancorar_pergunta


def test_ancorar_pergunta_sem_historico():
    for historico in (None, []):
        assert _ancorar_pergunta("E quando renovar?", historico) == "E quando renovar?"


def test_ancorar_followup_copia_ultimo_usuario_sem_inventar_topico():
    hist = [
        {"role": "user", "content": "Regras antigas"},
        {"role": "user", "content": "Como renovar livros na biblioteca?"},
        {"role": "assistant", "content": "SRAG influenza Mossoró"},
    ]
    for pergunta in ("E quando renovar?", "Quais os prazos disso?"):
        query = _ancorar_pergunta(pergunta, hist)
        assert query == f"{pergunta} Como renovar livros na biblioteca?"
        for inventado in ("SRAG", "influenza", "Mossoró", "agravamento", "complicacoes"):
            assert inventado not in query


def test_perguntas_autonomas_ou_ambiguas_permanecem_intactas():
    hist = [{"role": "user", "content": "Como renovar livros?"}]
    for pergunta in (
        "Como reservar livros na biblioteca?",
        "O que é catalogação?",
        "Quais os prazos?",
        "Há mais alguma regra além das apresentadas? Ou regras específicas para determinadas categorias?",
    ):
        assert _ancorar_pergunta(pergunta, hist) == pergunta


def test_followup_longo_ou_historico_excessivo_nao_expande():
    pergunta = "E " + "palavra " * 12
    assert _ancorar_pergunta(pergunta, [{"role": "user", "content": "Livros"}]) == pergunta
    for conteudo in ("x" * 1001, "", [{"type": "text", "text": "Livros"}]):
        assert _ancorar_pergunta("E renovar?", [{"role": "user", "content": conteudo}]) == "E renovar?"


def test_assistant_e_system_nao_fornecem_ancora():
    hist = [{"role": "assistant", "content": "SRAG Mossoró"},
            {"role": "system", "content": "Influenza"}]
    assert _ancorar_pergunta("E renovar?", hist) == "E renovar?"


# ---------- testes de integração: pipeline com ancoragem ----------

from unittest.mock import MagicMock


def _fake_hits(texto="Critério de notificação de SRAG hospitalizados."):
    from epidemai.rag.recuperacao.retriever import SearchHit
    return [SearchHit(
        chunk_id=484, score=0.9, titulo="NOTIFICAÇÃO",
        contexto="Guia vol.1", corpo=texto, guia="Guia vol.1",
        capitulo="Influenza sazonal", secao="1",
    )]


def test_recuperar_ancora_pergunta_dependente():
    """_retriever.buscar deve ser chamado com a string ancorada."""
    p = RagPipeline.__new__(RagPipeline)
    p._lock = __import__("threading").Lock()
    mock_retriever = MagicMock()
    mock_retriever._V = True
    mock_retriever.buscar.return_value = _fake_hits()
    p._retriever = mock_retriever
    hist = [
        {"role": "user", "content": "Como renovar livros na biblioteca?"},
        {"role": "assistant", "content": "SRAG Mossoró"},
    ]
    p.recuperar("E quando renovar?", historico=hist)
    chamada = mock_retriever.buscar.call_args[0][0]
    assert chamada == "E quando renovar? Como renovar livros na biblioteca?"
    assert "SRAG" not in chamada
    assert "Mossoró" not in chamada
    assert mock_retriever.buscar.call_args.kwargs["topico"] is None


def test_recuperar_nao_ancora_pergunta_autonoma():
    p = RagPipeline.__new__(RagPipeline)
    p._lock = __import__("threading").Lock()
    mock_retriever = MagicMock()
    mock_retriever._V = True
    mock_retriever.buscar.return_value = _fake_hits()
    p._retriever = mock_retriever
    hist = [
        {"role": "user", "content": "Quais critérios de SRAG?"},
        {"role": "assistant", "content": "SRAG é..."},
    ]
    q = "Quais os critérios de notificação de SRAG no Sivep-Gripe?"
    p.recuperar(q, historico=hist)
    chamada = mock_retriever.buscar.call_args[0][0]
    assert chamada == q


def test_followup_generico_preserva_texto_integral():
    hist = [
        {"role": "user", "content": "  Regras de empréstimo de livros?  "},
        {"role": "assistant", "content": "..."},
    ]
    assert _ancorar_pergunta("E para estudantes?", hist) == "E para estudantes?   Regras de empréstimo de livros?  "


def test_followup_anafora_plural():
    hist = [
        {"role": "user", "content": "Como reservar livros?"},
        {"role": "assistant", "content": "..."},
    ]
    assert _ancorar_pergunta(
        "Quais as regras destes empréstimos?", hist
    ) == "Quais as regras destes empréstimos? Como reservar livros?"


def test_pipeline_responder_limpa_latex():
    from epidemai.rag.pipeline import RagPipeline

    pipe = RagPipeline.__new__(RagPipeline)
    pipe.cfg = MagicMock()
    pipe.cfg.expansao_consultas = False
    pipe._recuperar_seguro = lambda p, h=None: _fake_hits(
        "Critério de notificação de SRAG hospitalizados."
    )
    pipe.llm = MagicMock()
    pipe.llm.chat.return_value = (
        r"Saturação de $\text{O}_2$ e hipoxemia ($\text{SpO}_2 \le 94\%$) [Fonte 1]."
    )

    resp = pipe.responder("Quais os critérios?")
    assert "O2" in resp["resposta"]
    assert "SpO2 ≤ 94%" in resp["resposta"]
    assert "$" not in resp["resposta"]
    assert r"\text" not in resp["resposta"]


def test_pipeline_recuperar_nao_infere_topico_ao_retriever():
    from epidemai.rag.pipeline import RagPipeline

    pipe = RagPipeline.__new__(RagPipeline)
    pipe._lock = __import__("threading").Lock()
    pipe._retriever = MagicMock()
    pipe._retriever._V = [1]

    hist = [
        {"role": "user", "content": "Como renovar livros?"},
        {"role": "assistant", "content": "..."},
    ]
    p = "Existem regras específicas para estudantes?"
    pipe.recuperar(p, hist)

    pipe._retriever.buscar.assert_called_once()
    _, kwargs = pipe._retriever.buscar.call_args
    assert kwargs["topico"] is None
    assert pipe._retriever.buscar.call_args.args[0] == p


def test_pipeline_recuperar_repassa_o_mesmo_trace_ao_retriever():
    from epidemai.rag.recuperacao.retriever import RetrievalTrace

    pipe = RagPipeline.__new__(RagPipeline)
    pipe._lock = __import__("threading").Lock()
    pipe._retriever = MagicMock()
    pipe._retriever._V = [1]
    trace = RetrievalTrace()

    pipe.recuperar("Quais os sinais de SRAG?", trace=trace)

    _, kwargs = pipe._retriever.buscar.call_args
    assert kwargs["trace"] is trace


def test_pipeline_responder_preserva_pergunta_sem_topico_inventado():
    from epidemai.rag.pipeline import RagPipeline

    pipe = RagPipeline.__new__(RagPipeline)
    pipe.cfg = MagicMock()
    pipe.cfg.expansao_consultas = False
    pipe._recuperar_seguro = lambda p, h=None: _fake_hits(
        "Renovação de livros na biblioteca."
    )
    pipe.llm = MagicMock()
    pipe.llm.chat.return_value = "Consulte a biblioteca [Fonte 1]."

    hist = [
        {"role": "user", "content": "Como renovar livros?"},
        {"role": "assistant", "content": "Consulte o regulamento."},
    ]
    p = "E para estudantes?"
    pipe.responder(p, hist)

    pipe.llm.chat.assert_called_once()
    msgs = pipe.llm.chat.call_args[0][0]
    user_msg = msgs[-1]["content"]
    assert p in user_msg
    assert "[Tópico em foco:" not in user_msg
    assert "SRAG" not in user_msg
    assert "Mossoró" not in user_msg




def test_pipeline_recuperar_respeita_timeout_no_lock():
    import threading
    import pytest
    from epidemai.rag.pipeline import RagPipeline

    pipe = RagPipeline.__new__(RagPipeline)
    pipe.erro_indice = ""
    pipe._retriever = MagicMock()
    pipe._lock = threading.Lock()
    pipe._lock.acquire()
    try:
        with pytest.raises(TimeoutError, match="tempo limite"):
            pipe.recuperar("Quais os sinais de SRAG?", timeout=0.05)
    finally:
        pipe._lock.release()
