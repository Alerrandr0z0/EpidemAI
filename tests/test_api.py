"""
API HTTP — CARACTERIZAÇÃO DO SSE
================================

Estes testes existem por causa da migração de `/perguntar-stream` para a SSE
nativa do FastAPI (`EventSourceResponse` + `yield` no path operation). A
mudança derotulagem que importa: **o corpo de um endpoint com `yield` só
executa na primeira iteração**, ou seja depois que os headers já foram
enviados. O `HTTPException(503)` que antes vivia no corpo da função virou
`HTTPException` em stream quebrado.

`test_stream_503_antes_do_corpo` é o teste que trava isso. Sem ele, a
regressão é silenciosa: o status volta 200 e o cliente recebe um corpo
truncado sem explicação — exatamente o que o docstring do endpoint diz para
não fazer.

O pipeline é substituído por um dublê; nenhum modelo, nenhum sqlite, nenhum
LLM é tocado. O que se testa é o contrato HTTP e o formato do fio.
"""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from epidemai.core.config import settings
from epidemai.http import api
from epidemai.http.api import criar_app
from epidemai.rag.geracao.llm_client import LlmIndisponivel
from epidemai.rag.pipeline import RagPipeline

GUARDA_OK = {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""}
PERGUNTA = {"mensagem": "prazo de notificação de SRAG?", "historico": []}


class Duble:
    """Pipeline falso com o contrato de `RagPipeline` que a API usa."""

    def __init__(self, indice_ok=True, erro=None, eventos=None, erro_no_meio=None):
        self.indice_ok = indice_ok
        self.erro_indice = erro
        self._eventos = eventos
        self._erro_no_meio = erro_no_meio
        self.midia = None

    def status(self) -> dict:
        return {"llm_disponivel": True, "indice_carregado": self.indice_ok}

    def buscar(self, pergunta) -> dict:
        return {"pergunta": pergunta, "contexto": "CTX", "n_hits": 1,
                "blocos": [{"n": 1, "citacao": "G › C"}], "chunks": []}

    def responder(self, pergunta, historico=None, midia=None) -> dict:
        self.midia = midia
        return {"resposta": "R", "selo": "DOCUMENTAL", "fontes": [],
                "guard": GUARDA_OK, "recuperacao": {"n_hits": 1, "chunks": []}}

    def responder_stream(self, pergunta, historico=None, midia=None):
        self.midia = midia
        if self._eventos is not None:
            yield from self._eventos
            return
        yield {"tipo": "inicio", "n_hits": 1, "fontes": [{"n": 1, "citacao": "G › C"}],
               "contexto_chars": 3}
        yield {"tipo": "delta", "texto": "Notificar em "}
        yield {"tipo": "delta", "texto": "24 horas."}
        if self._erro_no_meio:
            raise self._erro_no_meio
        yield {"tipo": "fim", "resposta": "Notificar em 24 horas.",
               "selo": "DOCUMENTAL", "fontes": [], "guard": GUARDA_OK,
               "recuperacao": {"n_hits": 1, "chunks": []}}


@pytest.fixture
def cliente(monkeypatch):
    # Estes contratos exercitam o ramo documental; o planejador é outra fronteira.
    from types import SimpleNamespace
    monkeypatch.setattr(api, "obter_servico_consultas", lambda: SimpleNamespace(
        responder=lambda *args, **kwargs: None))
    def _monta(duble):
        monkeypatch.setattr(api, "pipeline", lambda: duble)
        return TestClient(criar_app())
    return _monta


def parse_sse(bruto: str) -> list[dict]:
    """Lê o corpo de uma resposta SSE de volta para eventos."""
    assert bruto.startswith("data: "), bruto[:80]
    return [json.loads(bloco[len("data: "):])
            for bloco in bruto.strip().split("\n\n")]


# --------------------------------------------------------------------------
# O 503 tem que ser status, não stream quebrado
# --------------------------------------------------------------------------
class Test503:
    DETALHE = "índice RAG indisponível; rode `python -m epidemai.rag.indexacao.indexar`: sem índice"

    def test_stream_503_antes_do_corpo(self, cliente):
        """O teste que trava a migração (§60.1)."""
        r = cliente(Duble(indice_ok=False, erro="sem índice")).post(
            "/perguntar-stream", json=PERGUNTA)
        assert r.status_code == 503
        assert r.json()["detail"] == self.DETALHE
        assert "data:" not in r.text

    def test_perguntar_503(self, cliente):
        r = cliente(Duble(indice_ok=False, erro="sem índice")).post(
            "/perguntar", json=PERGUNTA)
        assert r.status_code == 503
        assert r.json()["detail"] == self.DETALHE

    def test_buscar_503_com_a_mesma_mensagem(self, cliente):
        """Comportamento novo: `/buscar` passou a dar a mesma mensagem dos
        outros dois, com a dica de reindexar. Antes era um texto diferente,
        mais curto, sem a dica — a divergência de um bloco copiado três
        vezes."""
        r = cliente(Duble(indice_ok=False, erro="sem índice")).post(
            "/buscar", json=PERGUNTA)
        assert r.status_code == 503
        assert r.json()["detail"] == self.DETALHE


# --------------------------------------------------------------------------
# O fio
# --------------------------------------------------------------------------
class TestFioSSE:
    def test_content_type(self, cliente):
        r = cliente(Duble()).post("/perguntar-stream", json=PERGUNTA)
        assert r.headers["content-type"].startswith("text/event-stream")

    def test_ordem_dos_eventos(self, cliente):
        r = cliente(Duble()).post("/perguntar-stream", json=PERGUNTA)
        tipos = [e["tipo"] for e in parse_sse(r.text)]
        assert tipos == ["inicio", "delta", "delta", "fim", "latencia_total_s"]

    def test_deltas_concatenam_na_resposta(self, cliente):
        r = cliente(Duble()).post("/perguntar-stream", json=PERGUNTA)
        eventos = parse_sse(r.text)
        assert "".join(e["texto"] for e in eventos if e["tipo"] == "delta") == \
               eventos[-2]["resposta"]

    def test_blocos_terminam_com_duas_novas_linhas(self, cliente):
        """Framing SSE: cada evento é `data: <json>` seguido de linha em branco.
        Sem o branco final, o parser do navegador junta dois eventos."""
        assert cliente(Duble()).post(
            "/perguntar-stream", json=PERGUNTA).text.endswith("\n\n")

    def test_acento_sobrevive_ao_fio(self, cliente):
        """A serialização nativa usa `json.dumps` sem `ensure_ascii=False`:
        o acento vai como `\\u00e7` no fio. É o mesmo JSON depois do parse —
        este teste existe para que ninguém trate isso como bug de encoding."""
        com_acento = [{"n": 1, "citacao": "GUIA › LEPTOSPIROSE › AGENTE ETIOLÓGICO"}]
        duble = Duble(eventos=[{"tipo": "inicio", "n_hits": 1, "fontes": com_acento,
                               "contexto_chars": 3},
                              {"tipo": "fim", "resposta": "", "selo": "DOCUMENTAL"}])
        bruto = cliente(duble).post("/perguntar-stream", json=PERGUNTA).text
        # `json.dumps` sem ensure_ascii: o acento vai como escape \uXXXX no fio.
        assert json.dumps(com_acento[0]["citacao"]) in bruto
        citacao = parse_sse(bruto)[0]["fontes"][0]["citacao"]
        assert citacao.endswith("AGENTE ETIOLÓGICO")   # e volta íntegro


class TestErroNoMeioDoStream:
    """Depois que o corpo começa, erro tem que virar EVENTO — o cliente já
    tem 200 e precisa de uma explicação."""

    def test_llm_indisponivel_vira_evento(self, cliente):
        r = cliente(Duble(erro_no_meio=LlmIndisponivel("conectou e caiu"))).post(
            "/perguntar-stream", json=PERGUNTA)
        assert r.status_code == 200
        tipos = [e["tipo"] for e in parse_sse(r.text)]
        assert tipos == ["inicio", "delta", "delta", "erro", "latencia_total_s"]

    def test_erro_generico_vira_evento(self, cliente):
        r = cliente(Duble(erro_no_meio=RuntimeError("boom"))).post(
            "/perguntar-stream", json=PERGUNTA)
        assert parse_sse(r.text)[-2]["erro"].startswith("falha no RAG:")

    def test_latencia_vem_mesmo_com_erro(self, cliente):
        """Correção junto com a migração: `latencia_total_s` estava dentro do
        `try` e sumia justamente no caminho de falha, que é onde a latência é
        a informação que interessa."""
        eventos = parse_sse(cliente(Duble(erro_no_meio=RuntimeError("boom")))
                            .post("/perguntar-stream", json=PERGUNTA).text)
        assert eventos[-1]["tipo"] == "latencia_total_s"
        assert eventos[-1]["valor"] >= 0


# --------------------------------------------------------------------------
# O resto do contrato, que a migração não pode ter quebrado
# --------------------------------------------------------------------------
class TestContratoIntacto:
    def test_perguntar_devolve_o_dicionario(self, cliente):
        r = cliente(Duble()).post("/perguntar", json=PERGUNTA)
        assert r.status_code == 200
        corpo = r.json()
        assert set(corpo) == {"resposta", "selo", "fontes", "guard",
                              "recuperacao", "latencia_total_s"}

    def test_health_nao_toca_indice(self, cliente):
        """`/health` tem que responder mesmo com o índice ausente — é para o
        supervisor distinguir 'processo morreu' de 'dependência caiu'."""
        r = cliente(Duble(indice_ok=False, erro="sem índice")).get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"

    def test_llm_fora_do_ar_vira_502(self, cliente):
        class SemLlm(Duble):
            def responder(self, pergunta, historico=None, midia=None):
                raise LlmIndisponivel("connection refused")

        r = cliente(SemLlm()).post("/perguntar", json=PERGUNTA)
        assert r.status_code == 502
        assert r.json()["detail"].startswith("falha no LLM:")

    def test_validacao_de_entrada(self, cliente):
        assert cliente(Duble()).post("/perguntar", json={"mensagem": ""}).status_code == 422
        assert cliente(Duble()).post("/perguntar-stream", json={}).status_code == 422

    def test_historico_vem_como_dict(self, cliente):
        """O pipeline não pode depender de pydantic: ele recebe `role`/
        `content` como dict. Se este teste quebrar, é porque alguém passou o
        modelo inteiro para baixo."""
        recebido = {}

        class Espiao(Duble):
            def responder(self, pergunta, historico=None, midia=None):
                recebido["hist"] = historico
                return {"resposta": "", "selo": "X", "fontes": [],
                        "guard": GUARDA_OK, "recuperacao": {"n_hits": 0, "chunks": []}}

        cliente(Espiao()).post("/perguntar", json={
            "mensagem": "p", "historico": [{"role": "user", "content": "oi"}]})
        assert recebido["hist"] == [{"role": "user", "content": "oi"}]

# --------------------------------------------------------------------------
# O histórico cru: §61.8
# --------------------------------------------------------------------------
class TestHistoricoCru:
    """Todo experimento deste projeto mandava `"historico": []` — o caminho
    multi-turno nunca foi medido. Quando foi, apareceram dois defeitos:

    1. o serviço monta a mensagem do usuário com até 4600 chars de contexto,
       mas recusava qualquer mensagem de histórico acima de 4000 -> o cliente
       que devolvia o que recebeu tomava HTTP 422 (`string_too_long`);
    2. abaixo desse tamanho o contexto era aceito e **duplicado** no prompt:
       3.228 tokens no turno 3 contra 1.613, 14,9 s de prefill contra 7,4 s.
    """

    CRU = "Contexto:\n" + ("C" * 3979) + "\n\nPergunta: prazo?"

    def test_o_que_o_servico_produz_cabe_de_volta(self, cliente):
        """O teste do 422: o contexto do orçamento máximo (4600 chars) mais uma
        pergunta no limite tem que caber no teto de `Mensagem.content`."""
        do_servico = "Contexto:\n" + ("C" * 4600) + "\n\nPergunta: " + ("p" * 2000)
        assert len(do_servico) <= 8000
        r = cliente(Duble()).post("/perguntar", json={
            "mensagem": "q", "historico": [{"role": "user", "content": do_servico}]})
        assert r.status_code == 200

    def test_4002_chars_era_o_422_medido(self, cliente):
        assert cliente(Duble()).post("/perguntar", json={
            "mensagem": "q",
            "historico": [{"role": "user", "content": self.CRU}]}).status_code == 200

    def test_acima_do_teto_ainda_recusa(self, cliente):
        """Elevar não é remover: 20 mensagens de 8000 ainda são limitadas."""
        r = cliente(Duble()).post("/perguntar", json={
            "mensagem": "q", "historico": [
                {"role": "user", "content": "x" * 8001}]})
        assert r.status_code == 422

    def test_historico_longo_nao_chega_ao_pipeline(self, cliente):
        """A razão de elevar o teto ser inofensivo: o bloco de contexto é
        descartado ANTES do prompt. O pipeline recebe o histórico cru (ele não
        é quem normaliza), mas o prompt não."""
        recebido = {}

        class Espiao(Duble):
            def responder(self, pergunta, historico=None, midia=None):
                recebido["hist"] = historico
                return {"resposta": "", "selo": "X", "fontes": [],
                        "guard": GUARDA_OK, "recuperacao": {"n_hits": 0, "chunks": []}}

        cliente(Espiao()).post("/perguntar", json={
            "mensagem": "q", "historico": [{"role": "user", "content": self.CRU}]})
        assert recebido["hist"][0]["content"] == self.CRU      # chega cru

        # ...e sai limpo no prompt de verdade
        from epidemai.rag.geracao.llm_client import montar_mensagens
        msgs = montar_mensagens("q", "CTX", recebido["hist"], "INST")
        assert msgs[1]["content"] == "prazo?"


# --------------------------------------------------------------------------
# Imagem (fatia B): no máximo uma, só na pergunta atual
# --------------------------------------------------------------------------
PNG_B64 = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
           "+A8AAQUBAScY42YAAAAASUVORK5CYII=")


class TestMidia:
    def test_imagem_chega_ao_pipeline(self, cliente):
        d = Duble()
        r = cliente(d).post("/perguntar", json={
            **PERGUNTA,
            "imagens": [{"media_type": "image/png", "dados": PNG_B64}],
        })
        assert r.status_code == 200
        assert d.midia == {
            "imagens": [{"media_type": "image/png", "dados": PNG_B64}],
        }

    def test_texto_puro_nao_manda_midia(self, cliente):
        d = Duble()
        cliente(d).post("/perguntar", json=PERGUNTA)
        assert d.midia is None

    def test_audio_reprovado_explicitamente(self, cliente):
        """Áudio saiu do escopo: não pode virar texto em silêncio."""
        r = cliente(Duble()).post("/perguntar", json={
            **PERGUNTA,
            "audios": [{"media_type": "audio/wav", "dados": "YXVkaW8=" * 4}],
        })
        assert r.status_code == 422
        assert "áudio não é suportado" in r.text

    def test_duas_imagens_reprovam(self, cliente):
        parte = {"media_type": "image/png", "dados": PNG_B64}
        r = cliente(Duble()).post("/perguntar", json={
            **PERGUNTA, "imagens": [parte, parte]})
        assert r.status_code == 422

    def test_telemetria_conta_imagem(self, cliente, monkeypatch):
        vistas = []
        monkeypatch.setattr(api.telemetria, "registrar",
                            lambda **c: vistas.append(c))
        cliente(Duble()).post("/perguntar", json={
            **PERGUNTA,
            "imagens": [{"media_type": "image/png", "dados": PNG_B64}],
        })
        (reg,) = vistas
        assert reg["n_imagens"] == 1
        assert "n_audios" not in reg


# --------------------------------------------------------------------------
# Telemetria: o log de forma enxerga cada request (§62.25)
# --------------------------------------------------------------------------
class TestTelemetria:
    """O log é acessório da resposta — mas tem que registrar os dois caminhos.
    Aqui `registrar` vira espião; o arquivo é assunto de test_telemetria.py."""

    def test_stream_registra_forma(self, cliente, monkeypatch):
        vistas = []
        monkeypatch.setattr(api.telemetria, "registrar",
                            lambda **c: vistas.append(c))
        r = cliente(Duble()).post("/perguntar-stream", json={
            "mensagem": "prazo?", "historico": [{"role": "user", "content": "oi"}]})
        assert r.status_code == 200
        (reg,) = vistas
        assert reg["rota"] == "perguntar-stream" and reg["msg"] == "prazo?"
        assert reg["n_hist"] == 1 and reg["hist_chars"] == 2
        assert reg["n_hits"] == 1
        assert reg["chars"] == len("Notificar em 24 horas.")
        assert reg["selo"] == "DOCUMENTAL" and reg["concluiu"] is True
        assert reg["recuperacao_s"] >= 0 and reg["primeiro_delta_s"] >= 0
        assert reg["total_s"] >= 0

    def test_perguntar_registra_forma(self, cliente, monkeypatch):
        vistas = []
        monkeypatch.setattr(api.telemetria, "registrar",
                            lambda **c: vistas.append(c))
        r = cliente(Duble()).post("/perguntar", json=PERGUNTA)
        assert r.status_code == 200
        (reg,) = vistas
        assert reg["rota"] == "perguntar" and reg["chars"] == 1
        assert reg["n_hits"] == 1 and reg["guard_ok"] is True
        assert reg["concluiu"] is True

    def test_erro_no_stream_tambem_registra(self, cliente, monkeypatch):
        """Caminho de falha é onde a informação interessa: `concluiu=False` e
        o TIPO do erro (nunca a mensagem, que pode ecoar payload)."""
        vistas = []
        monkeypatch.setattr(api.telemetria, "registrar",
                            lambda **c: vistas.append(c))
        r = cliente(Duble(erro_no_meio=RuntimeError("boom"))).post(
            "/perguntar-stream", json=PERGUNTA)
        assert r.status_code == 200
        (reg,) = vistas
        assert reg["concluiu"] is False and reg["erro"] == "RuntimeError"


# --------------------------------------------------------------------------
# Warmup de boot (§62.28)
# --------------------------------------------------------------------------
class TestWarmupDeBoot:
    """O primeiro request pagava 23,2 s de carga (§62.25, log de metadados). O
    warmup move isso para o boot. O que estes testes travam: nunca derruba o
    boot, é idempotente, e não muda o texto — o guard é o mesmo request."""

    def _retriever(self, calls):
        ret = SimpleNamespace(_V=None, warmup_reranker=lambda: {})

        def carregar():
            calls.append("embeddings")
            ret._V = object()          # carregado de verdade

        ret.carregar_embeddings = carregar
        return ret

    def _pipeline(self, llm_erro=None, sem_indice=False):
        calls: list = []
        p = SimpleNamespace(
            cfg=SimpleNamespace(rerank_enabled=True, cross_encoder_model="ce",
                                rerank_trust_remote=False, rerank_max_length=512),
            _lock=threading.Lock(),
            _retriever=None if sem_indice else self._retriever(calls),
            indice_ok=not sem_indice,
            erro_indice="sem índice" if sem_indice else None,
            llm=SimpleNamespace(chat=lambda m, max_tokens=1: _falha(llm_erro)),
        )
        p._calls = calls
        return p

    def test_devolve_as_fases_e_nao_levanta(self):
        duble = self._pipeline()
        marcas = RagPipeline.warmup(duble)
        assert "embeddings_s" in marcas and marcas["total_s"] >= 0
        assert duble._calls == ["embeddings"]          # carregou de verdade

    def test_idempotente_nao_recarrega(self):
        """O warmup de um boot só pode carregar uma vez — senão o segundo
        pedido paga o que o primeiro já pagou."""
        duble = self._pipeline()
        RagPipeline.warmup(duble)
        RagPipeline.warmup(duble)
        assert duble._calls == ["embeddings"]

    def test_llm_fora_do_ar_nao_derruba(self):
        """O warmup que falha é o LLM fora do ar — e é o mais provável no boot
        (o servidor LLM pode subir depois do serviço)."""
        marcas = RagPipeline.warmup(self._pipeline(llm_erro=RuntimeError("503")))
        assert "llm_erro" in marcas and "llm_s" not in marcas

    def test_sem_indice_nao_levanta(self):
        assert RagPipeline.warmup(self._pipeline(sem_indice=True))["erro"]

    def test_default_ligado(self):
        assert settings.warmup_boot is True


def _falha(erro):
    if erro:
        raise erro
    return "ok"


def test_buscar_repassa_historico(cliente):
    class DubleBuscar(Duble):
        def buscar(self, pergunta, historico=None):
            return {"pergunta": pergunta, "hist_recebido": historico}

    r = cliente(DubleBuscar()).post("/buscar", json={
        "mensagem": "E quando coletar?",
        "historico": [{"role": "user", "content": "Critérios de SRAG"}]
    })
    assert r.status_code == 200
    assert r.json().get("hist_recebido") is not None
