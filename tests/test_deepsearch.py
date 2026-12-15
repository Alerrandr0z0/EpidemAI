"""
TESTES — deepsearch (§78)
=========================
Os mesmo bloques do contrato: numeração POSICIONAL das fontes (bug §77.1),
empacotamento por orçamento com "pula", extração bs4, autoridade por
domínio, recusa -> SEM_RESPOSTA com fontes vazias, guard no `fim`, e o
contrato HTTP do SSE (status de verdade antes do corpo).

Sem rede real e sem LLM real: `_buscar`/`coletar_fontes`/rerank/`chat_stream`
patcheados por dublês; o que se testa é o DETERMINÍSTICO do pipeline.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import epidemai.rag.deepsearch as ds
from epidemai.http import api
from epidemai.http.api import criar_app
from epidemai.rag.deepsearch import (INSTRUCOES_WEB, MENSAGEM_SEM_RESPOSTA,
                                 BlocoFonte, PaginaWeb,
                                 DeepsearchService, _recusa_com_dado,
                                 autoridade, empacotar)
from epidemai.rag.geracao.llm_client import LlmIndisponivel


def test_fetch_interrompe_download_ao_ultrapassar_limite(monkeypatch):
    from contextlib import contextmanager
    consumidos = []

    class Response:
        status_code = 200
        headers = {"content-type": "text/html"}
        encoding = "utf-8"

        def iter_bytes(self, chunk_size=None):
            for chunk in (b"abc", b"def", b"nao baixar"):
                consumidos.append(chunk)
                yield chunk

    @contextmanager
    def stream(*args, **kwargs):
        yield Response()

    monkeypatch.setattr(ds.httpx, "stream", stream)
    monkeypatch.setattr(ds, "MAX_HTML_BYTES", 5)
    ok, corpo, motivo = ds.fetch("https://example.org")
    assert not ok
    assert motivo == "conteúdo excede limite"
    assert consumidos == [b"abc", b"def"]


def test_fetch_interrompe_resposta_lenta_mesmo_com_dados_continuos(monkeypatch):
    from contextlib import contextmanager
    tempos = iter([0.0, 1.0, 8.0])
    monkeypatch.setattr(ds.time, "monotonic", lambda: next(tempos))

    class Response:
        status_code = 200
        headers = {"content-type": "text/html"}
        encoding = "utf-8"

        def iter_bytes(self, chunk_size=None):
            yield b"a"
            yield b"b"

    @contextmanager
    def stream(*args, **kwargs):
        yield Response()

    monkeypatch.setattr(ds.httpx, "stream", stream)
    ok, _, motivo = ds.fetch("https://example.org")
    assert not ok
    assert motivo == "prazo de download excedido"


def test_busca_limita_timeout_ao_prazo_restante(monkeypatch):
    capturado = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": []}

    def get(*args, **kwargs):
        capturado.update(kwargs)
        return Response()

    monkeypatch.setattr(ds.httpx, "get", get)
    monkeypatch.setattr(ds.time, "monotonic", lambda: 100.0)
    srv = DeepsearchService()
    srv._buscar("dengue", deadline=103.0)
    assert capturado["timeout"] == 3.0


def test_busca_nao_inicia_apos_prazo_expirado(monkeypatch):
    monkeypatch.setattr(ds.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(ds.httpx, "get", lambda *a, **kw: pytest.fail("chamada após prazo"))
    with pytest.raises(ds.PrazoDeepsearchExcedido):
        DeepsearchService()._buscar("dengue", deadline=99.0)


def test_relaxacoes_compartilham_prazo_e_param_quando_expira(monkeypatch):
    srv = DeepsearchService()
    clock = [100.0]
    chamadas = []
    monkeypatch.setattr(ds.time, "monotonic", lambda: clock[0])

    def buscar(consulta, *, deadline=None):
        chamadas.append(deadline)
        clock[0] += 2.0
        return [], 2.0

    monkeypatch.setattr(srv, "_buscar", buscar)
    with pytest.raises(ds.PrazoDeepsearchExcedido):
        srv._fase_busca("vigilancia oropouche gestantes Brasil doença", {},
                        deadline=101.0)
    assert chamadas == [101.0]


def test_pesquisar_propagacao_do_mesmo_prazo_entre_fases(monkeypatch):
    srv = DeepsearchService()
    vistos = []
    monkeypatch.setattr(ds.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(srv, "disponivel", lambda timeout=2.0: (True, ""))
    bloco = BlocoFonte(n=1, titulo="Fonte", url="https://gov.br", texto="texto")

    def busca(consulta, passos, *, deadline=None):
        vistos.append(("busca", deadline))
        return []

    def leitura(resultados, pergunta, consulta, passos, *, deadline=None):
        vistos.append(("leitura", deadline))
        return [], "texto", [bloco]

    class Llm:
        def chat(self, msgs, *, deadline=None):
            vistos.append(("llm", deadline))
            return "Resposta."

    monkeypatch.setattr(srv, "_fase_busca", busca)
    monkeypatch.setattr(srv, "_fase_leitura", leitura)
    srv.llm = Llm()
    assert srv.pesquisar("pergunta")["selo"] == "WEB"
    assert [etapa for etapa, _ in vistos] == ["busca", "leitura", "llm"]
    prazos = [prazo for _, prazo in vistos]
    assert prazos[0] is not None and len(set(prazos)) == 1 and prazos[0] > 100


# ---- §83: fatiamento web por frase (chunks ≤ limite) ----

def test_fatiar_web_corta_texto_corrido_no_limite():
    """Texto web é corrido (sem \\n): `_fatiar_web` parte por frase em
    pedaços ≤ limite — nada de chunk de 13 mil chars inutilizável."""
    from epidemai.rag.deepsearch import _fatiar_web, LIMITE_CHUNK_WEB
    texto = " ".join(
        f"Sentença número {i} sobre vigilância epidemiológica e SRAG."
        for i in range(300))
    chunks = _fatiar_web(texto)
    assert len(chunks) > 1
    assert all(len(c) <= LIMITE_CHUNK_WEB for c in chunks)
    # cortes em fronteira de frase: todo chunk termina em ponto final
    assert all(c.endswith(".") for c in chunks)


def test_fatiar_web_frase_gigante_partida_por_palavra():
    from epidemai.rag.deepsearch import _fatiar_web, LIMITE_CHUNK_WEB
    texto = ("indisponibilidadestransitoriadosservicosdebus " * 40) + "."
    chunks = _fatiar_web(texto)
    assert all(len(c) <= LIMITE_CHUNK_WEB for c in chunks)
    assert "".join(chunks).replace(" ", "").startswith(
        texto[:20].replace(" ", ""))


def test_fatiar_web_nao_quebra_frases_dentro_do_limite():
    """Frases curtas ficam AGRUPADAS até o limite (não 1 chunk por frase —
    desperdiçaria blocos no orçamento)."""
    from epidemai.rag.deepsearch import _fatiar_web
    assert _fatiar_web("A. B. C. D. E. F.") == ["A. B. C. D. E. F."]


def test_empacotar_nunca_devolve_bloco_zero_com_chunk_frase(monkeypatch):
    """Caso real §83.1: página da web com TEXTO CORRIDO (uma linha só de
    ~14 mil chars) — o `fatiar` do corpus partia por unidade `\n` e uma
    linha nunca se partia: chunk gigante, `empacotar` pulava tudo e a
    rodada (pool 13, blocos 0) nunca chamava o modelo. Com a fatia de
    frase, a MESMA página gera blocos."""
    srv = DeepsearchService()
    srv.llm = _LlmDublo(["Há transmissão em vacas. [Fonte 1]"])
    monkeypatch.setattr(srv, "disponivel", lambda timeout=2.0: (True, ""))
    monkeypatch.setattr(srv, "_buscar", lambda c, **kw: (
        [ds.ResultadoWeb(url="https://www.who.int/mpox",
                         titulo="Mpox — WHO")], 0.05))
    # TEXTO CORRIDO: uma linha só, como o `_texto_bs4` devolve.
    linha_unica = " ".join(
        f"O clade Ib do mpox circula em {i} províncias da África desde 2024."
        for i in range(400))
    assert "\n" not in linha_unica and len(linha_unica) > 15_000
    # o dublê percorre _fatiar_web (é a fatia sob teste):
    from epidemai.rag.deepsearch import _fatiar_web
    monkeypatch.setattr(ds, "coletar_fontes",
                        lambda r, **kw: _pagina(r.url, r.titulo, "", fatias=_fatiar_web(linha_unica)))

    # BM25 real determina a ordem do pool por fatia de frase.
    fim = list(srv.pesquisar_stream("o que diferencia o clade Ib do mpox?"))[-1]
    assert fim["selo"] == "WEB"
    assert fim["fontes"], "blocos=0 era o bug §83.1"
    assert fim["fontes"][0]["dominio"] == "www.who.int"


def _pagina(url: str, titulo: str, chunk: str,
            fatias: list[str] | None = None) -> PaginaWeb:
    p = PaginaWeb(url=url, titulo=titulo, autoridade=autoridade(url))
    p.escrito = len(chunk)
    p.chunks = fatias if fatias is not None else [chunk]
    return p


# ------------------------------------------------------------ empacotar ---

def test_empacotar_numeracao_posicional_sem_buracos():
    """Um bloco grande pulado não consome o número: 1..N contíguo (§77.1)."""
    pags = {
        0: _pagina("https://a.com/1", "A", "x" * 10),
        1: _pagina("https://b.com/2", "B", "y" * 9000),   # não cabe
        2: _pagina("https://c.gov.br/3", "C", "z" * 10),
    }
    contexto, blocos = empacotar([0, 1, 2], {0: "x" * 10, 1: "y" * 9000,
                                             2: "z" * 10}, pags,
                                 orcamento=300)
    assert [b.n for b in blocos] == [1, 2]
    assert "[Fonte 1] A — a.com" in contexto
    assert "b.com" not in contexto            # o pulado não entra de jeito
    assert "[Fonte 2] C — c.gov.br" in contexto


def test_empacotar_respeita_orcamento_e_conserva_ordem_ce():
    pags = {i: _pagina(f"https://p{i}.arq.lan/{i}", f"P{i}", "w" * 20)
            for i in range(4)}
    textos = {i: "w" * 20 for i in range(4)}
    contexto, blocos = empacotar([3, 2, 1, 0], textos, pags, orcamento=120)
    assert [b.n for b in blocos] == [1, 2]
    assert blocos[0].titulo == "P3"           # ordem do CE preservada


def test_fonte_web_pagina_sempre_null():
    b = BlocoFonte(n=1, titulo="T", url="https://www.who.int/x",
                   texto="corpo")
    d = b.como_dict()
    assert d["pagina"] is None                # o front oculta "p. N"
    assert d["citacao"] == "T — www.who.int"
    assert d["autoridade"] is True
    assert d["trecho"] == "corpo"


# ------------------------------------------------------------ autoridade --

def test_whitelist_cobre_agencias_e_repositorios():
    for url in ("https://www.who.int/news/x", "https://paho.org/a/b",
                "https://www.gov.br/saude", "https://portalsinan.saude.gov.br/e",
                "https://scielo.br/article", "https://pubmed.ncbi.nlm.nih.gov/1"):
        assert autoridade(url), url
    for url in ("https://blog.qualquer.com/who.int", "https://cnnbrasil.com.br/x"):
        assert not autoridade(url), url


def test_bonus_autoridade_é_aditivo_aos_scores_do_ce():
    """§77: whitelist pesa no rerank — aditivo ao logit, default 0.0."""
    from epidemai.rag.deepsearch import _ajusta_scores
    pags = {0: _pagina("https://blog.com/x", "B", "c"),
            1: _pagina("https://paho.org/y", "A", "c")}
    antes = [2.0, 1.5]
    assert _ajusta_scores([0, 1], antes, pags, 0.0) == antes   # default desligado
    ajustado = _ajusta_scores([0, 1], antes, pags, 0.5)
    assert ajustado == [2.0, 2.0]                              # PAHO sobe
    # empate: a ordem estável interna decide — índice menor (o blog) em 1º
    assert [i for i, _ in sorted(enumerate(ajustado), key=lambda t: -t[1])] \
        == [0, 1]
    # com bônus 1.0, a PAHO passa na frente
    ajustado2 = _ajusta_scores([0, 1], antes, pags, 1.0)
    assert [i for i, _ in sorted(enumerate(ajustado2), key=lambda t: -t[1])] \
        == [1, 0]


def test_marca_autoridade_fora_do_prompt():
    """A whitelist NÃO entra no prompt (variável não medida na sonda §77)."""
    assert "autoridade" not in INSTRUCOES_WEB
    assert "whitelist" not in INSTRUCOES_WEB.lower()


# ------------------------------------------------------------ extração ----

def test_bs4_prefere_article_e_descarta_script():
    from epidemai.rag.deepsearch import _texto_bs4
    html = ("<html><body><script>lixo();</script>"
            "<nav>menu</nav><article><p>texto útil do artigo "
            "com dengue e notificação.</p></article></body></html>")
    t = _texto_bs4(html)
    assert "lixo" not in t and "menu" not in t
    assert "dengue" in t


# --------------------------------------------------- serviço (dublês) ----

class _LlmDublo:
    def __init__(self, deltas, exc: Exception | None = None):
        self._deltas = deltas
        self._exc = exc

    def chat_stream(self, msgs, **kwargs):
        if self._exc:
            raise self._exc
        yield from self._deltas

    def chat(self, msgs, **kwargs):
        return "".join(self._deltas)


class _Bm25Vazio:
    def indexar(self, docs): ...
    def buscar(self, pergunta, k):
        return []


class _Bm25Um:
    """Devolvida a pool nº 0 do único doc — determinístico na sonda."""
    def indexar(self, docs): ...
    def buscar(self, pergunta, k):
        return [(0, 1.0)]


def _servico(monkeypatch, url="https://www.gov.br/x", titulo="Gov",
             chunk="trecho de vigilância", deltas=("Ok, sem números.",)):
    srv = DeepsearchService()
    srv.llm = _LlmDublo(list(deltas))
    monkeypatch.setattr(srv, "disponivel", lambda timeout=2.0: (True, ""))
    monkeypatch.setattr(ds, "BM25Lexical", _Bm25Um)
    monkeypatch.setattr(srv, "_buscar", lambda c, **kw: (
        [ds.ResultadoWeb(url=url, titulo=titulo)], 0.05))
    monkeypatch.setattr(ds, "coletar_fontes",
                        lambda r, **kw: _pagina(r.url, r.titulo, chunk))
    return srv


def test_stream_feliz_selo_web_guard_ok(monkeypatch):
    srv = _servico(monkeypatch)
    eventos = list(srv.pesquisar_stream("pergunta x"))
    tipos = [e["tipo"] for e in eventos]
    # §84: dois `passo` (cedo pós-busca, completo pós-fetch) antes do inicio
    assert tipos[0] == tipos[1] == "passo" and tipos[2] == "inicio" \
        and tipos[-1] == "fim"
    cedo = eventos[0]
    assert "busca" in cedo["passos"] and "resultados" in cedo["passos"]
    assert "fetch" not in cedo["passos"]      # fetch ainda não rodou
    assert "fetch" in eventos[1]["passos"] and "blocos" in eventos[1]["passos"]
    fim = eventos[-1]
    assert fim["selo"] == "WEB"
    assert fim["fontes"][0]["url"] == "https://www.gov.br/x"
    assert fim["guard"]["aprovado"] is True
    assert fim["resposta"] == "Ok, sem números."


def test_cancelar_stream_fecha_gerador_llm(monkeypatch):
    srv = _servico(monkeypatch)
    fechado = []

    class Llm:
        def chat_stream(self, msgs, *, deadline=None):
            try:
                yield "parcial"
                yield "restante"
            finally:
                fechado.append(True)

    srv.llm = Llm()
    stream = srv.pesquisar_stream("pergunta")
    for evento in stream:
        if evento["tipo"] == "delta":
            break
    stream.close()
    assert fechado == [True]


def test_admissao_limita_requisicoes_e_libera_apos_cancelamento(monkeypatch):
    srv = _servico(monkeypatch)
    primeiro = srv.pesquisar_stream("primeiro")
    assert next(primeiro)["tipo"] == "passo"
    segundo = srv.pesquisar_stream("segundo")
    with pytest.raises(ds.DeepsearchOcupado):
        next(segundo)
    primeiro.close()
    terceiro = srv.pesquisar_stream("terceiro")
    assert next(terceiro)["tipo"] == "passo"
    terceiro.close()


def test_sem_match_lexical_vira_sem_resposta(monkeypatch):
    srv = _servico(monkeypatch, chunk="trecho sem relação de vocabulário")
    # BM25 sem termo da consulta → pool vazio (dublê vazio por cima do um)
    monkeypatch.setattr(ds, "BM25Lexical", _Bm25Vazio)
    eventos = list(srv.pesquisar_stream("pergunta sem match zzzyyy"))
    fim = eventos[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["fontes"] == []
    assert fim["motivo"] == "sem match lexical na web"


class _Bm25Vazio:
    def indexar(self, docs): ...
    def buscar(self, pergunta, k):
        return []


def test_recusa_vira_sem_resposta_com_fontes_vazias(monkeypatch):
    srv = _servico(monkeypatch, deltas=("Não encontrei essa informação. "
                                        "[Fonte 1]",))
    fim = list(srv.pesquisar_stream("q"))[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["fontes"] == []
    assert fim["motivo"] == "o modelo recusou, sem dado citado no texto"


# ---- emenda §80: recusa COM dado + citação válida mantém o texto cru ----

def test_recusa_com_dado_e_citacao_vira_parcial(monkeypatch):
    """Recusa de formato ("não há de 2026") trazendo o dado vizinho com
    lastro: PARCIAL, com texto, fontes e guard — não texto canônico. O
    eco do ano do pedido ("2026") reprovado no guard VIAJA como aviso
    (§49), não apaga a resposta."""
    srv = _servico(
        monkeypatch,
        deltas=("Não encontrei o dado de 2026. O mais recente é de 2024: "
                "12,6 óbitos por mil nascidos vivos. [Fonte 1]",),
        chunk="A taxa ficou em 12,6 óbitos por mil nascidos vivos em 2024.")
    fim = list(srv.pesquisar_stream("q"))[-1]
    assert fim["selo"] == "PARCIAL"
    assert "12,6" in fim["resposta"]
    assert [f["n"] for f in fim["fontes"]] == [1]
    assert fim["guard"]["aprovado"] is False
    assert "2026" in fim["guard"]["numeros_sem_lastro"]


def test_recusa_com_numero_sem_citacao_continua_sem_resposta(monkeypatch):
    srv = _servico(monkeypatch, deltas=("Não encontrei nada; veja 12,6 "
                                        "em outro lugar.",))
    fim = list(srv.pesquisar_stream("q"))[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["fontes"] == []


def test_recusa_com_citacao_invalida_continua_sem_resposta(monkeypatch):
    """Número + citação que não existe nos blocos do contexto: sem lastro."""
    srv = _servico(monkeypatch, deltas=("Não encontrei; veja 12,6 em "
                                        "[Fonte 9].",))
    fim = list(srv.pesquisar_stream("q"))[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    assert _recusa_com_dado is not None  # a função existente na emenda §80

    fim_json = srv.pesquisar("q")
    assert fim_json["selo"] == "SEM_RESPOSTA"
    assert fim_json["motivo"] == "o modelo recusou, sem dado citado no texto"


# ---- §81: feedback determinístico no SEM_RESPOSTA ----

def test_motor_vazio_tem_mensagem_propria(monkeypatch):
    """0 resultados do SearXNG (engines suspensos por rate-limit, rodada de
    53,3 s do relato): o conselho é tentar de novo, não "refine a pergunta"."""
    srv = _servico(monkeypatch)
    monkeypatch.setattr(srv, "_buscar", lambda c, **kw: ([], 0.05))
    fim = list(srv.pesquisar_stream("quais os marcos legais de srag?"))[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["motivo"] == "o motor de busca não devolveu resultados"
    assert "motor" in fim["resposta"]
    assert "refine" not in fim["resposta"]
    assert fim["feedback"]["dominios"] == []


def test_sem_match_lexical_no_feedback_quem_foi_lido(monkeypatch):
    srv = _servico(monkeypatch, chunk="trecho sem relação de vocabulário")
    monkeypatch.setattr(ds, "BM25Lexical", _Bm25Vazio)
    fim = list(srv.pesquisar_stream("mortalidade infantil zzzyyy"))[-1]
    assert fim["motivo"] == "sem match lexical na web"
    assert fim["resposta"] == MENSAGEM_SEM_RESPOSTA
    assert fim["feedback"]["dominios"] == ["www.gov.br"]
    assert "nenhum trecho" in fim["feedback"]["mensagem"]
    assert "nenhuma página lida" in fim["feedback"]["mensagem"]


def test_recusa_limpa_no_feedback_o_trecho_que_o_modelo_viu(monkeypatch):
    """Recusa sem dado citado: o pipeline diz QUAL trecho o modelo viu —
    o insight determinístico da rodada (§81), sem LLM no meio."""
    srv = _servico(monkeypatch,
                   deltas=("Não encontrei essa informação. [Fonte 1]",))
    fim = list(srv.pesquisar_stream("q"))[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    msg = fim["feedback"]["mensagem"]
    assert "Gov" in msg and "www.gov.br" in msg
    assert fim["feedback"]["dominios"] == ["www.gov.br"]


def test_feedback_fontes_relacionadas_que_o_modelo_nao_viu(monkeypatch):
    """Dicas de reformulação: páginas com texto que ficaram fora do bloco
    entregue ao modelo, com título (lastro real — foram lidas) e URL."""
    srv = DeepsearchService()
    srv.llm = _LlmDublo(["Não encontrei nada relevante. [Fonte 1]"])
    monkeypatch.setattr(srv, "disponivel", lambda timeout=2.0: (True, ""))
    monkeypatch.setattr(ds, "BM25Lexical", _Bm25Vazio)
    monkeypatch.setattr(srv, "_buscar", lambda c, **kw: (
        [ds.ResultadoWeb(url="https://www.gov.br/1", titulo="Decreto 7616"),
         ds.ResultadoWeb(url="https://saude.pr.gov.br/2", titulo="Boletim")],
        0.05))
    monkeypatch.setattr(
        ds, "coletar_fontes",
        lambda r, **kw: _pagina(r.url, r.titulo, "trecho " + r.titulo))
    fim = list(srv.pesquisar_stream("quais os marcos legais?"))[-1]
    rel = fim["feedback"]["fontes_relacionadas"]
    assert [f["titulo"] for f in rel] == ["Decreto 7616", "Boletim"]
    assert rel[0]["url"] == "https://www.gov.br/1"
    assert all(f["dominio"] for f in rel)


def test_guard_reprova_mas_nao_reescreve(monkeypatch):
    srv = _servico(monkeypatch, deltas=("Houve 1234 casos em 2024. [Fonte 1]",),
                   chunk="trecho sem números")
    eventos = list(srv.pesquisar_stream("q"))
    avisos = [e for e in eventos if e["tipo"] == "aviso_guard"]
    fim = eventos[-1]
    assert avisos                       # aviso provisório durante o stream
    assert fim["guard"]["aprovado"] is False
    assert fim["selo"] == "WEB"         # o guard marca, não reescreve (§49)
    assert fim["guard"]["numeros_sem_lastro"] == ["1234", "2024"]


def test_llm_indisponivel_no_meio(monkeypatch):
    srv = _servico(monkeypatch, deltas=(),
                   chunk="trecho")
    srv.llm = _LlmDublo([], exc=LlmIndisponivel("cai"))
    fim = list(srv.pesquisar_stream("q"))[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    assert "LLM indisponível" in fim["motivo"]


def test_searxng_fora_lanca_busca_indisponivel(monkeypatch):
    srv = DeepsearchService()
    monkeypatch.setattr(srv, "disponivel",
                        lambda timeout=2.0: (False, "SearXNG inacessível: X"))
    with pytest.raises(ds.BuscaIndisponivel):
        list(srv.pesquisar_stream("q"))


# ------------------------------------------------------------ API HTTP ----

class _SvcDublo:
    def __init__(self, disponivel=True, eventos=None):
        self._ev = list(eventos or [])
        self._disp = disponivel

    def disponivel(self, timeout: float = 2.0):
        return self._disp, "" if self._disp else "SearXNG fora do ar"

    def pesquisar_stream(self, pergunta, *, deadline=None):
        yield from self._ev


def _eventos_ok():
    return [
        {"tipo": "passo", "passos": {"busca": 0.1, "resultados": 1}},
        {"tipo": "passo", "passos": {"busca": 0.1, "resultados": 1,
                                     "paginas": 1, "fetch": 0.2, "pool": 1,
                                     "blocos": 1}},
        {"tipo": "inicio", "fontes": [{"n": 1, "citacao": "T — a.com",
                                       "pagina": None, "url": "https://a.com",
                                       "dominio": "a.com", "autoridade": True,
                                       "trecho": "trecho"}],
         "contexto_chars": 40},
        {"tipo": "delta", "texto": "Res"},
        {"tipo": "fim", "resposta": "Res", "selo": "WEB",
         "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
         "fontes": [], "paginas": [], "passos": {}},
    ]


@pytest.fixture
def cliente(monkeypatch):
    def _monta(svc):
        monkeypatch.setattr(api, "deepsearch", lambda: svc)
        return TestClient(criar_app())
    return _monta


def test_api_deepsearch_stream_contrato(cliente):
    c = cliente(_SvcDublo(eventos=_eventos_ok()))
    r = c.post("/deepsearch-stream", json={"mensagem": "febre oropouche?"})
    assert r.status_code == 200
    datas = [l[6:] for l in r.text.splitlines()
             if l.startswith("data: ") and l[6:] != "[DONE]"]
    tipos = [json.loads(d)["tipo"] for d in datas]
    assert tipos == ["passo", "passo", "inicio", "delta", "fim",
                     "latencia_total_s"]
    fim = json.loads(datas[4])
    assert fim["selo"] == "WEB"


def test_api_deepsearch_timeout_retorna_504(cliente):
    class Svc(_SvcDublo):
        def pesquisar(self, pergunta, *, deadline=None):
            raise ds.PrazoDeepsearchExcedido("prazo esgotado")

    r = cliente(Svc()).post("/deepsearch", json={"mensagem": "dengue?"})
    assert r.status_code == 504
    assert "prazo" in r.json()["detail"]


def test_api_deepsearch_aplica_teto_rigido_de_tempo(cliente):
    import time
    from types import SimpleNamespace

    class Svc(_SvcDublo):
        cfg = SimpleNamespace(deepsearch_timeout=0.2)

        def pesquisar(self, pergunta, *, deadline=None):
            time.sleep(0.8)
            return {"selo": "WEB"}

    inicio = time.monotonic()
    r = cliente(Svc()).post("/deepsearch", json={"mensagem": "dengue?"})
    decorrido = time.monotonic() - inicio
    assert r.status_code == 504
    assert decorrido < 0.6, decorrido


def test_api_deepsearch_stream_aplica_teto_rigido_de_tempo(cliente):
    import time
    from types import SimpleNamespace

    class Svc(_SvcDublo):
        cfg = SimpleNamespace(deepsearch_timeout=0.2)

        def pesquisar_stream(self, pergunta, *, deadline=None):
            yield {"tipo": "passo", "passos": {}}
            time.sleep(0.8)
            yield {"tipo": "fim", "resposta": "tardia"}

    inicio = time.monotonic()
    r = cliente(Svc()).post("/deepsearch-stream", json={"mensagem": "dengue?"})
    decorrido = time.monotonic() - inicio
    eventos = [json.loads(l[6:]) for l in r.text.splitlines()
               if l.startswith("data: ") and l[6:] != "[DONE]"]
    assert any(e.get("codigo") == "prazo_excedido" for e in eventos)
    assert decorrido < 0.6, decorrido


def test_api_deepsearch_ocupado_retorna_503(cliente):
    class Svc(_SvcDublo):
        def pesquisar(self, pergunta, *, deadline=None):
            raise ds.DeepsearchOcupado("ocupado")

    r = cliente(Svc()).post("/deepsearch", json={"mensagem": "dengue?"})
    assert r.status_code == 503


def test_api_deepsearch_stream_timeout_emite_erro_explicito(cliente):
    class Svc(_SvcDublo):
        def pesquisar_stream(self, pergunta, *, deadline=None):
            yield {"tipo": "passo", "passos": {}}
            raise ds.PrazoDeepsearchExcedido("prazo esgotado")

    r = cliente(Svc()).post("/deepsearch-stream", json={"mensagem": "dengue?"})
    eventos = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]
    assert any(e.get("tipo") == "erro" and e.get("codigo") == "prazo_excedido" for e in eventos)


def test_api_inclui_probe_no_mesmo_prazo(monkeypatch, cliente):
    from types import SimpleNamespace
    clock = [100.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: clock[0])
    observados = []

    class Svc(_SvcDublo):
        cfg = SimpleNamespace(deepsearch_timeout=5)

        def disponivel(self, timeout=2.0):
            clock[0] += 2
            return True, ""

        def pesquisar(self, pergunta, *, deadline=None):
            observados.append(deadline)
            return {}

    r = cliente(Svc()).post("/deepsearch", json={"mensagem": "dengue?"})
    assert r.status_code == 200
    assert observados == [105.0]


def test_api_searxng_fora_503_antes_do_corpo(cliente):
    c = cliente(_SvcDublo(disponivel=False))
    r = c.post("/deepsearch-stream", json={"mensagem": "x"})
    assert r.status_code == 503
    assert "deepsearch indisponível" in r.json()["detail"]
    r2 = c.post("/deepsearch", json={"mensagem": "x"})
    assert r2.status_code == 503


def test_api_pergunta_muito_larga_422(cliente):
    c = cliente(_SvcDublo())
    assert c.post("/deepsearch",
                  json={"mensagem": "a" * 501}).status_code == 422


# ---- §85: motor vazio classificado sem LLM — relaxação + sonda ----

class _MotorFila:
    """`_buscar` dublê por fila: cada chamada consome uma resposta; o que
    sobrar (sonda) cai no `fallback`. Registra as consultas recebidas."""
    def __init__(self, respostas, fallback):
        self.fila = list(respostas)
        self.fallback = fallback
        self.consultas: list[str] = []

    def __call__(self, consulta, **kwargs):
        self.consultas.append(consulta)
        if self.fila:
            return self.fila.pop(0)
        return self.fallback


def test_tokens_conteudo_tira_perguntas_e_stops():
    tokens_cont = ds._tokens_conteudo(
        "Quantos casos de oropouche ocorreram em Formosa do Rio Preto?")
    assert "quantos" not in tokens_cont and "ocorreram" not in tokens_cont
    assert "oropouche" in tokens_cont and "formosa" in tokens_cont
    assert "de" not in tokens_cont and "do" not in tokens_cont


def test_relaxacoes_prefixo_dedupe_sem_consulta_cheia():
    cands = ds._relaxacoes("vigilancia oropouche gestantes Brasil!")
    assert len(cands) == len(set(cands)) and cands          # dedupe/não vazio
    pergunta_curta = ds._relaxacoes("prevalencia sindrome Xyz?")
    assert pergunta_curta == []            # ≤3 tokens de conteúdo: relaxar não cabe
    assert ds._relaxacoes(
        "vigilancia oropouche gestantes") == []            # mesma régua


def _svc_motor(monkeypatch, motor):
    srv = DeepsearchService()
    srv.llm = _LlmDublo(("Ok, sem números.",))
    monkeypatch.setattr(srv, "disponivel", lambda timeout=2.0: (True, ""))
    monkeypatch.setattr(srv, "_buscar", motor)
    return srv


def test_motor0_relaxada_recupera_resultados(monkeypatch):
    res = [ds.ResultadoWeb(url="https://www.gov.br/y", titulo="Y")]
    # 2 relaxações (k4, k3); a k4 recupera já na 1ª tentativa. O fallback
    # é da sonda — que não deve rodar quando a relaxação já recuperou.
    motor = _MotorFila([(res, 0.02)],
                       fallback=([ds.ResultadoWeb("https://z.br", "Z")], 0.02))
    passos: dict = {}
    out = _svc_motor(monkeypatch, motor)._relaxar_busca(
        "vigilancia oropouche gestantes Brasil doenca?", passos)
    assert [r.url for r in out] == ["https://www.gov.br/y"]
    assert passos["motor_relaxada"] == 1
    assert passos["consulta_relaxada"]                    # parado p/ telemetria
    assert "motor_sonda" not in passos                    # não sondou à toa


def test_motor0_sem_match_sonda_acha_conselho_reformular(monkeypatch):
    """Pergunta sem match, motores vivos: sem relaxação que dê (≤3 tokens de
    conteúdo), a sonda de controle ACHA e a classe do vazio é 'no match' —
    conselho de reformulação, não 'aguarde' (repetir nunca recupera)."""
    motor = _MotorFila([([], 0.02)], fallback=(
        [ds.ResultadoWeb(url="https://www.gov.br/z", titulo="Sonda")], 0.02))
    use = _svc_motor(monkeypatch, motor)
    fim = list(use.pesquisar_stream("prevalencia sindrome Zzzvoo?"))[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["motivo"] == ds.MOTIVO_NO_MATCH
    assert "reformular" in fim["resposta"]
    assert "aguarde" not in fim["resposta"].lower()
    assert fim["passos"]["motor_sonda"] == "sem_match"
    assert fim["passos"]["resultados"] == 0
    assert fim["feedback"]["mensagem"] == fim["resposta"]


def test_motor0_sondada_vazia_suspensao_aguarde(monkeypatch):
    """Consulta E sonda vazias: os motores públicos caíram — conselho
    'aguarde' é correto (a única recuperação real é esperar)."""
    motor = _MotorFila([([], 0.02)], fallback=([], 0.02))
    fim = list(_svc_motor(monkeypatch, motor).pesquisar_stream(
        "prevalencia sindrome Zzzvoo?"))[-1]
    assert fim["selo"] == "SEM_RESPOSTA"
    assert fim["motivo"] == ds.MOTIVO_MOTOR_VAZIO
    assert "Aguarde" in fim["resposta"]
    assert fim["passos"]["motor_sonda"] == "vazio"


def test_relato_termos_ausentes_sem_perguntas(monkeypatch):
    """Achado §84.4: 'quantos'/'ocorreram' saem do relato; só conteúdo."""
    srv = _servico(monkeypatch, chunk="trecho sem relação de vocabulário")
    monkeypatch.setattr(ds, "BM25Lexical", _Bm25Vazio)
    fim = list(srv.pesquisar_stream(
        "Quantos casos de oropouche ocorreram em Formosa?"))[-1]
    msg = fim["feedback"]["mensagem"]
    assert "oropouche" in msg or "formosa" in msg
    assert "'quantos'" not in msg and "'ocorreram'" not in msg


def test_deepsearch_ranking_hibrido_e_chave_rerank(monkeypatch):
    import numpy as np

    class _EmbFake:
        def encode(self, textos, **_kw):
            out = []
            for t in textos:
                out.append([1.0, 0.0] if "alvo" in t.lower() else [0.0, 1.0])
            return np.asarray(out, dtype=np.float32)

    srv = _servico(monkeypatch, chunk="trecho alvo sobre dengue")
    srv._obter_modelo_embedding = lambda: _EmbFake()
    fim = list(srv.pesquisar_stream("alvo"))[-1]
    assert fim["selo"] == "WEB"
    assert "pool_rank" in fim["passos"]
    assert fim["passos"]["rerank"] == fim["passos"]["pool_rank"]
