"""Testes do cache exato pós-retrieval com admissão por qualidade e 2-hit/Best-of-2."""
from __future__ import annotations

from dataclasses import replace
from fastapi import FastAPI
from fastapi.testclient import TestClient

from conftest import hit
from epidemai.core.config import Settings
from epidemai.http.api import router
from epidemai.rag.pipeline import RagPipeline
from epidemai.rag.geracao.cache_resposta import (
    MAX_CHARS_ADMISSAO_CACHE,
    CacheRespostaExacta,
    avaliar_admissao_cache,
    chave_cache_resposta,
)


def test_admissao_rejeita_recusa_guard_truncado_e_repeticao_e_prefere_fonte():
    ok_guard = {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""}
    bad_guard = {"aprovado": False, "numeros_sem_lastro": ["99"], "aviso": "x"}

    assert avaliar_admissao_cache("Texto válido [Fonte 1].", "SEM_RESPOSTA", ok_guard)[0] is False
    assert avaliar_admissao_cache("Texto válido [Fonte 1].", "DOCUMENTAL", bad_guard)[0] is False
    assert avaliar_admissao_cache("Texto cortado no meio,", "DOCUMENTAL", ok_guard)[0] is False
    assert avaliar_admissao_cache(
        ("A" * (MAX_CHARS_ADMISSAO_CACHE + 10)) + " [Fonte 1].", "DOCUMENTAL", ok_guard
    )[0] is False

    linha_rep = "Repetição longa idêntica de protocolo clínico [Fonte 1]."
    assert avaliar_admissao_cache(f"{linha_rep}\n{linha_rep}\n{linha_rep}", "DOCUMENTAL", ok_guard)[0] is False

    ok_sem_fonte, sc_sem = avaliar_admissao_cache("Segundo o Guia de Vigilância, notificar em 24 horas.", "DOCUMENTAL", ok_guard)
    ok_com_fonte, sc_com = avaliar_admissao_cache("Segundo o Guia de Vigilância, notificar em 24 horas [Fonte 1].", "DOCUMENTAL", ok_guard)
    assert ok_sem_fonte is True
    assert ok_com_fonte is True
    assert sc_com > sc_sem


def test_dois_hits_best_of_two_ttl_lru_e_copia_imutavel():
    t = [100.0]
    cache = CacheRespostaExacta(max_itens=2, ttl_s=60.0, dois_hits=True, relogio=lambda: t[0])

    verbosa = {
        "resposta": "Segundo o guia clínico detalhado em múltiplas frases redundantes, a conduta é notificar imediatamente em até 24 horas após a suspeita clínica [Fonte 1].",
        "selo": "DOCUMENTAL",
        "guard": {"aprovado": True},
    }
    concisa = {
        "resposta": "Notificar imediatamente em até 24 horas [Fonte 1].",
        "selo": "DOCUMENTAL",
        "guard": {"aprovado": True},
    }

    assert cache.registrar("k1", verbosa) == "sombra"
    assert cache.consultar("k1") is None
    assert cache.registrar("k1", concisa) == "promovido"

    retornado = cache.consultar("k1")
    assert retornado is not None
    assert retornado["resposta"] == concisa["resposta"]
    retornado["latencia_total_s"] = 9.99
    assert "latencia_total_s" not in cache.consultar("k1")

    # Expiração por TTL
    t[0] += 61.0
    assert cache.consultar("k1") is None

    # Evicção LRU (max_itens=2)
    for k in ("a", "b", "c"):
        cache.registrar(k, concisa, forcar_promocao=True)
    assert cache.consultar("a") is None
    assert cache.consultar("b") is not None
    assert cache.consultar("c") is not None


class _SeqLlm:
    def __init__(self, respostas: list[str]):
        self._respostas = list(respostas)
        self.chamadas = 0

    def chat(self, mensagens) -> str:
        txt = self._respostas[self.chamadas]
        self.chamadas += 1
        return txt

    def chat_stream(self, mensagens):
        yield self.chat(mensagens)


def _pipeline_com_cache(respostas: list[str], *, contexto_dinamico=None) -> RagPipeline:
    p = RagPipeline.__new__(RagPipeline)
    p.cfg = replace(Settings(), cache_resposta_ativo=True, cache_resposta_dois_hits=True)
    p.llm = _SeqLlm(respostas)
    p._cache_respostas = None
    p.recuperar = contexto_dinamico or (
        lambda pergunta, historico=None, **kw: [
            hit(1, corpo="Notificar imediatamente o caso suspeito em até 24 horas.", titulo="PRAZOS")
        ]
    )
    return p


def test_pipeline_dois_hits_invalida_com_contexto_e_suporta_stream_e_bypass():
    p = _pipeline_com_cache([
        "Explicação longa e prolixa sobre o prazo de notificação imediata em até 24 horas para casos suspeitos [Fonte 1].",
        "Notificar em até 24 horas [Fonte 1].",
        "Resposta regenerada após bypass explícito [Fonte 1].",
    ])

    r1 = p.responder("Qual o prazo?")
    r2 = p.responder("Qual o prazo?")
    r3 = p.responder("Qual o prazo?")
    eventos = list(p.responder_stream("Qual o prazo?"))

    assert p.llm.chamadas == 2
    assert r1["selo"] == "DOCUMENTAL"
    assert r2["resposta"] == "Notificar em até 24 horas [Fonte 1]."
    assert r3["resposta"] == "Notificar em até 24 horas [Fonte 1]."
    assert [e["tipo"] for e in eventos] == ["inicio", "delta", "fim"]
    assert eventos[-1]["resposta"] == "Notificar em até 24 horas [Fonte 1]."

    # Bypass explícito regenera e atualiza o cache (self-healing)
    r4 = p.responder("Qual o prazo?", ignorar_cache=True)
    r5 = p.responder("Qual o prazo?")
    assert p.llm.chamadas == 3
    assert r4["resposta"] == "Resposta regenerada após bypass explícito [Fonte 1]."
    assert r5["resposta"] == r4["resposta"]


def test_pipeline_nunca_reaproveita_quando_contexto_ou_historico_mudam():
    corpos = [
        "Notificar em até 24 horas.",
        "Notificar em até 48 horas.",
    ]
    idx = [0]

    def _rec(pergunta, historico=None, **kw):
        c = corpos[idx[0]]
        return [hit(1, corpo=c, titulo="PRAZOS")]

    p = _pipeline_com_cache(
        [
            "Notificar em 24 horas [Fonte 1].",
            "Notificar em 48 horas [Fonte 1].",
            "Com histórico [Fonte 1].",
        ],
        contexto_dinamico=_rec,
    )
    p.cfg = replace(p.cfg, cache_resposta_dois_hits=False)

    assert p.responder("Qual o prazo?")["resposta"] == "Notificar em 24 horas [Fonte 1]."
    idx[0] = 1
    assert p.responder("Qual o prazo?")["resposta"] == "Notificar em 48 horas [Fonte 1]."
    assert p.responder("Qual o prazo?", historico=[{"role": "user", "content": "Oi"}])["resposta"] == "Com histórico [Fonte 1]."
    assert p.llm.chamadas == 3


def test_chave_muda_com_parametros_llm():
    c1 = Settings(llm_temperature=0.1)
    c2 = Settings(llm_temperature=0.0)
    msgs = [{"role": "user", "content": "oi"}]
    assert chave_cache_resposta(msgs, c1) != chave_cache_resposta(msgs, c2)


def test_api_respeita_header_cache_control_no_cache(monkeypatch):
    from types import SimpleNamespace
    from epidemai.http import api

    app = FastAPI()
    app.include_router(router)
    p = _pipeline_com_cache([
        "Primeira resposta [Fonte 1].",
        "Segunda resposta [Fonte 1].",
    ])
    p.indice_ok = True
    p.cfg = replace(p.cfg, cache_resposta_dois_hits=False)
    monkeypatch.setattr(api, "pipeline", lambda: p)
    monkeypatch.setattr(api, "obter_servico_consultas", lambda: SimpleNamespace(responder=lambda *a, **kw: None))

    cli = TestClient(app)
    a = cli.post("/perguntar", json={"mensagem": "Qual o prazo?"}).json()
    b = cli.post("/perguntar", json={"mensagem": "Qual o prazo?"}).json()
    c = cli.post("/perguntar", json={"mensagem": "Qual o prazo?"}, headers={"Cache-Control": "no-cache"}).json()

    assert a["resposta"] == b["resposta"] == "Primeira resposta [Fonte 1]."
    assert c["resposta"] == "Segunda resposta [Fonte 1]."
    assert p.llm.chamadas == 2
