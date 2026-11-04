"""O pipeline troca recusa por SEM_RESPOSTA sem tocar no texto documental.

Sem LLM real: o duplo devolve exatamente o texto que o modelo devolveria. O
que está sob teste é a decisão de contrato (selo/fontes), não a geração.
"""
from __future__ import annotations

from conftest import hit

from epidemai import settings
from epidemai.context import INSTRUCOES, INSTRUCOES_ANCORA, SEM_RESPOSTA
from epidemai.pipeline import RagPipeline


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

from epidemai.pipeline import _ancorar_pergunta, _eh_pergunta_dependente


def test_dependente_historico_vazio():
    assert _eh_pergunta_dependente("E quando coletar?", None) is False
    assert _eh_pergunta_dependente("E quando coletar?", []) is False


def test_dependente_conectivo_continuidade():
    hist = [{"role": "user", "content": "Quais os critérios de SRAG?"},
            {"role": "assistant", "content": "SRAG é..."}]
    assert _eh_pergunta_dependente("E quando coletar?", hist) is True
    assert _eh_pergunta_dependente("E quais os sintomas?", hist) is True


def test_dependente_anafora():
    # Frase de 8 palavras para isolar a regra de anáfora da de <= 5 palavras
    hist = [{"role": "user", "content": "Quais os critérios de SRAG?"},
            {"role": "assistant", "content": "..."}]
    assert _eh_pergunta_dependente(
        "Quais são os critérios de coleta disso?", hist) is True


def test_nao_dependente_pergunta_com_agravo():
    hist = [{"role": "user", "content": "Casos de SRAG."},
            {"role": "assistant", "content": "..."}]
    assert _eh_pergunta_dependente(
        "Quando coletar amostras de dengue?", hist) is False


def test_nao_dependente_pergunta_conceitual():
    hist = [{"role": "user", "content": "Quantos casos?"},
            {"role": "assistant", "content": "..."}]
    assert _eh_pergunta_dependente("O que é letalidade?", hist) is False
    assert _eh_pergunta_dependente("O que é SRAG?", hist) is False


def test_dependente_consulta_clinica_sem_agravo():
    hist = [{"role": "user", "content": "Casos de SRAG."},
            {"role": "assistant", "content": "..."}]
    assert _eh_pergunta_dependente("Quais os sintomas?", hist) is True
    assert _eh_pergunta_dependente(
        "Quais os critérios de internação em UTI?", hist) is True
    assert _eh_pergunta_dependente(
        "Há mais algum sintoma além dos apresentados? Ou sintomas específicos para determinadas faixas etárias?", hist) is True


def test_ancorar_pergunta_sem_historico():
    assert _ancorar_pergunta("E quando coletar?", None) == "E quando coletar?"


def test_ancorar_pergunta_dependente_usa_topico():
    hist = [{"role": "user", "content": "Critérios de SRAG"},
            {"role": "assistant", "content": "..."}]
    assert _ancorar_pergunta("E quando coletar?", hist) == "E quando coletar? SRAG"


def test_ancorar_pergunta_clinica_srag_inclui_termos_gravidade():
    hist = [{"role": "user", "content": "Critérios de SRAG"},
            {"role": "assistant", "content": "..."}]
    pergunta_faixas = (
        "Há mais algum sintoma além dos apresentados? "
        "Ou sintomas específicos para determinadas faixas etárias?"
    )
    ancorado = _ancorar_pergunta(pergunta_faixas, hist)
    assert "SRAG" in ancorado
    assert "influenza" in ancorado
    assert "sinais de agravamento" in ancorado
    assert "alerta" in ancorado
    assert "complicacoes" in ancorado


def test_ancorar_pergunta_dependente_com_dengue():
    hist = [{"role": "user", "content": "Casos de dengue"},
            {"role": "assistant", "content": "..."}]
    assert _ancorar_pergunta("E quando coletar?", hist) == "E quando coletar? Dengue"
    assert (
        _ancorar_pergunta("Há mais algum sintoma além dos apresentados?", hist)
        == "Há mais algum sintoma além dos apresentados? Dengue"
    )


def test_nao_ancorar_quando_troca_explicitamente_para_outro_agravo():
    hist = [{"role": "user", "content": "Quais os critérios de SRAG?"},
            {"role": "assistant", "content": "..."}]
    # Tuberculose e sarampo são agravos conhecidos fora do núcleo de SRAG
    q_tb = "E na tuberculose, quais os sintomas?"
    assert _ancorar_pergunta(q_tb, hist) == q_tb
    q_sarampo = "E no sarampo, como coletar?"
    assert _ancorar_pergunta(q_sarampo, hist) == q_sarampo


def test_ancorar_pergunta_autonoma_nao_altera():
    hist = [{"role": "user", "content": "Critérios de SRAG"},
            {"role": "assistant", "content": "..."}]
    q = "Quais os critérios de notificação de SRAG no Sivep-Gripe?"
    assert _ancorar_pergunta(q, hist) == q


# ---------- testes de integração: pipeline com ancoragem ----------

from unittest.mock import MagicMock


def _fake_hits(texto="Critério de notificação de SRAG hospitalizados."):
    from epidemai.retrieval import SearchHit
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
        {"role": "user", "content": "Quais critérios de SRAG?"},
        {"role": "assistant", "content": "SRAG é..."},
    ]
    p.recuperar("E quando coletar?", historico=hist)
    chamada = mock_retriever.buscar.call_args[0][0]
    assert "SRAG" in chamada
    assert chamada != "E quando coletar?"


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


def test_dependente_grupos_clinicos_e_medicamentos_sao_ancorados():
    hist = [
        {"role": "user", "content": "Quais os critérios de SRAG?"},
        {"role": "assistant", "content": "..."},
    ]
    assert _eh_pergunta_dependente("E em gestantes?", hist) is True
    assert _ancorar_pergunta("E em gestantes?", hist) == "E em gestantes? SRAG"
    assert _eh_pergunta_dependente("E quanto ao oseltamivir?", hist) is True


def test_dependente_anafora_plural():
    hist = [
        {"role": "user", "content": "Quais os critérios de SRAG?"},
        {"role": "assistant", "content": "..."},
    ]
    assert _eh_pergunta_dependente(
        "Quais as manifestações clínicas destas infecções?", hist) is True


def test_pipeline_responder_limpa_latex():
    from epidemai.pipeline import RagPipeline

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


def test_pipeline_recuperar_passa_topico_efetivo_ao_retriever():
    from epidemai.pipeline import RagPipeline

    pipe = RagPipeline.__new__(RagPipeline)
    pipe._lock = __import__("threading").Lock()
    pipe._retriever = MagicMock()
    pipe._retriever._V = [1]

    hist = [
        {"role": "user", "content": "O que é srag?"},
        {"role": "assistant", "content": "..."},
    ]
    p = "Existe sintomas específico em alguma faixa etária?"
    pipe.recuperar(p, hist)

    pipe._retriever.buscar.assert_called_once()
    _, kwargs = pipe._retriever.buscar.call_args
    assert kwargs.get("topico") == "SRAG"


def test_pipeline_recuperar_repassa_o_mesmo_trace_ao_retriever():
    from epidemai.retrieval import RetrievalTrace

    pipe = RagPipeline.__new__(RagPipeline)
    pipe._lock = __import__("threading").Lock()
    pipe._retriever = MagicMock()
    pipe._retriever._V = [1]
    trace = RetrievalTrace()

    pipe.recuperar("Quais os sinais de SRAG?", trace=trace)

    _, kwargs = pipe._retriever.buscar.call_args
    assert kwargs["trace"] is trace


def test_pipeline_responder_injeta_topico_em_pergunta_dependente():
    from epidemai.pipeline import RagPipeline

    pipe = RagPipeline.__new__(RagPipeline)
    pipe.cfg = MagicMock()
    pipe.cfg.expansao_consultas = False
    pipe._recuperar_seguro = lambda p, h=None: _fake_hits(
        "Critério de notificação de SRAG hospitalizados."
    )
    pipe.llm = MagicMock()
    pipe.llm.chat.return_value = "Critérios de SRAG."

    hist = [
        {"role": "user", "content": "O que é srag?"},
        {"role": "assistant", "content": "..."},
    ]
    p = "Existe sintomas específico em alguma faixa etária?"
    pipe.responder(p, hist)

    pipe.llm.chat.assert_called_once()
    msgs = pipe.llm.chat.call_args[0][0]
    user_msg = msgs[-1]["content"]
    assert "[Tópico em foco: SRAG]" in user_msg




def test_pipeline_recuperar_respeita_timeout_no_lock():
    import threading
    import pytest
    from epidemai.pipeline import RagPipeline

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
