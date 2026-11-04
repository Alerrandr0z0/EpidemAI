"""
MONTAGEM DO PROMPT — CARACTERIZAÇÃO
===================================

O `montar_mensagens` é o funil único do prompt: `/perguntar` e
`/perguntar-stream` passam por ele, e os experimentos de fidelidade também.
Um erro aqui não aparece em nenhum teste de recuperação — aparece no texto
que o modelo escreve.

O grosso deste arquivo é a normalização do histórico (§61.8), que conserta
dois problemas medidos: 14,9 s de prefill no turno 3 (contra 7,4 s) e
ambiguidade do `[Fonte N]` entre turnos.
"""
from __future__ import annotations

import pytest

from epidemai import llm_client
from epidemai.llm_client import (
    LIMITE_PROMPT_TOKENS,
    MAIOR_RESPOSTA_LEGITIMA_TOK,
    MAX_TOKENS_NOMINAL,
    MARCA_PERGUNTA,
    REGRA_MIDIA,
    TOKENS_MIDIA_IMAGEM,
    _cortar_historico,
    _sem_contexto_recuperado,
    montar_mensagens,
    tokens_do_prompt,
    tokens_estimados,
)

INST = "INSTRUÇÕES"
CTX = "[Fonte 1] GUIA › CAP › TIT\ncorpo do chunk"


@pytest.mark.parametrize("falha", ["eof", "timeout"])
def test_chat_stream_sinaliza_interrupcao_apos_delta(monkeypatch, falha):
    import httpx
    from contextlib import contextmanager

    class Response:
        status_code = 200

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"parcial"}}]}'
            if falha == "timeout":
                raise httpx.ReadTimeout("interrompido")

    @contextmanager
    def stream(*args, **kwargs):
        yield Response()

    monkeypatch.setattr(httpx, "stream", stream)
    it = llm_client.LlmClient().chat_stream([])
    assert next(it) == "parcial"
    with pytest.raises(llm_client.LlmIndisponivel):
        next(it)


def test_chat_stream_prazo_absoluto_interrompe_antes_do_proximo_delta(monkeypatch):
    from contextlib import contextmanager
    import httpx
    import time

    tempos = iter([100.0, 101.0, 106.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(tempos))
    opcoes = {}

    class Response:
        status_code = 200

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"primeiro"}}]}'
            yield 'data: {"choices":[{"delta":{"content":"tardio"}}]}'

    @contextmanager
    def stream(*args, **kwargs):
        opcoes.update(kwargs)
        yield Response()

    monkeypatch.setattr(httpx, "stream", stream)
    it = llm_client.LlmClient().chat_stream([], deadline=105.0)
    assert next(it) == "primeiro"
    assert opcoes["timeout"] == 5.0
    with pytest.raises(llm_client.LlmIndisponivel, match="prazo"):
        next(it)


def pergunta_enviada(q: str, ctx: str = CTX) -> str:
    """Reproduz exatamente o que `montar_mensagens` manda no turno."""
    return f"Contexto:\n{ctx}\n\nPergunta: {q}"


class TestEstrutura:
    def test_ordem_das_mensagens(self):
        msgs = montar_mensagens("q2", CTX, [{"role": "user", "content": "q1"},
                                            {"role": "assistant", "content": "a1"}],
                                INST)
        assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]

    def test_system_e_primeiro_e_leva_as_instrucoes(self):
        msgs = montar_mensagens("q", CTX, [], INST)
        assert msgs[0] == {"role": "system", "content": INST}

    def test_ultima_mensagem_leva_contexto_e_pergunta(self):
        msgs = montar_mensagens("prazo?", CTX, [], INST)
        assert msgs[-1]["content"] == pergunta_enviada("prazo?")

    def test_sem_contexto_a_pergunta_vai_sozinha(self):
        """O caminho de `SEM_RESPOSTA` (§RN06) não tem contexto para montar."""
        msgs = montar_mensagens("prazo?", "", [], INST)
        assert msgs[-1]["content"] == "Pergunta: prazo?"

    def test_historico_cortado_em_n(self):
        hist = [{"role": "user", "content": f"q{i}"} for i in range(10)]
        msgs = montar_mensagens("q", CTX, hist, INST, n_historico=4)
        assert [m["content"] for m in msgs[1:-1]] == ["q6", "q7", "q8", "q9"]

    def test_historico_none_e_lista_vazia_dao_o_mesmo(self):
        assert montar_mensagens("q", CTX, None, INST) == \
               montar_mensagens("q", CTX, [], INST)


class TestMidia:
    """A imagem entra como partes OpenAI só na mensagem nova; o histórico
    continua textual e o orçamento de tokens sabe que ela ocupa janela."""

    IMG = {"media_type": "image/png", "dados": "QUJD"}

    def test_sem_midia_continua_string(self):
        msgs = montar_mensagens("q", CTX, [], INST)
        assert isinstance(msgs[-1]["content"], str)

    def test_imagem_vira_parte_openai(self):
        msgs = montar_mensagens("q", CTX, [], INST,
                                midia={"imagens": [self.IMG]})
        partes = msgs[-1]["content"]
        assert partes[0]["type"] == "text"
        assert "Imagem anexada pelo usuário" in partes[0]["text"]
        assert partes[1] == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,QUJD"},
        }

    def test_regra_de_midia_entra_so_com_midia(self):
        """O system prompt só ganha a permissão de usar imagem quando há imagem.

        Sem isto o modelo obedece "EXCLUSIVAMENTE no contexto" e responde
        "Não encontrou." para uma imagem que ele mesmo leria no teste direto.
        """
        sem = montar_mensagens("q", CTX, [], INST)
        com = montar_mensagens("q", CTX, [], INST,
                               midia={"imagens": [self.IMG]})
        assert REGRA_MIDIA not in sem[0]["content"]
        assert REGRA_MIDIA in com[0]["content"]

    def test_historico_continua_textual(self):
        hist = [{"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"}]
        msgs = montar_mensagens("q2", CTX, hist, INST,
                                midia={"imagens": [self.IMG]})
        assert msgs[1]["content"] == "q1"
        assert msgs[2]["content"] == "a1"
        assert isinstance(msgs[-1]["content"], list)

    def test_tokens_contam_a_imagem(self):
        sem = montar_mensagens("q", CTX, [], INST)
        com_img = montar_mensagens("q", CTX, [], INST,
                                   midia={"imagens": [self.IMG]})
        assert tokens_do_prompt(com_img) >= tokens_do_prompt(sem) + TOKENS_MIDIA_IMAGEM

    def test_pior_prompt_com_imagem_cabe_na_janela(self):
        """Contexto máximo + pergunta máxima + instruções + uma imagem."""
        msgs = montar_mensagens("q" * 2000, "c" * 4600, [], "i" * 900,
                                midia={"imagens": [self.IMG]})
        assert tokens_do_prompt(msgs) <= LIMITE_PROMPT_TOKENS


class TestSemContextoRecuperado:
    """§61.8 — o defeito e a correção, em testes."""

    def test_extrai_a_pergunta(self):
        assert _sem_contexto_recuperado(pergunta_enviada("prazo?")) == "prazo?"

    def test_mensagem_sem_marca_passa_intacta(self):
        """Pergunta que o cliente mandou sozinha (sem o serviço ter montado)
        não tem marca e não pode ser mexida."""
        assert _sem_contexto_recuperado("e para ele?") == "e para ele?"

    def test_usa_a_ULTIMA_marca(self):
        """O contexto pode conter a marca; a nossa está sempre no fim.

        Se fosse `split` (a primeira), a pergunta seria cortada ao meio.
        """
        ctx = "texto com\n\nPergunta: no meio do contexto"
        entrada = pergunta_enviada("qual o prazo?", ctx)
        assert _sem_contexto_recuperado(entrada) == "qual o prazo?"

    def test_pergunta_multilinha_sobrevive(self):
        q = "linha 1\nlinha 2\nlinha 3"
        assert _sem_contexto_recuperado(pergunta_enviada(q)) == q

    def test_contexto_vazio(self):
        """`Contexto:` vazio ainda tem a marca — devolve a pergunta."""
        assert _sem_contexto_recuperado("Contexto:\n\n\nPergunta: q") == "q"

    @pytest.mark.parametrize("lixo", ["", "   ", "\n\n", "Pergunta: sem marca"])
    def test_nunca_perde_conteudo(self, lixo):
        assert _sem_contexto_recuperado(lixo) == lixo


class TestHistoricoNormalizado:
    def test_contexto_do_turno_anterior_sai(self):
        """O caso medido: 1.613 tokens em vez de 3.228 no turno 3."""
        hist = [
            {"role": "user", "content": pergunta_enviada("q1")},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": pergunta_enviada("q2")},
            {"role": "assistant", "content": "a2"},
        ]
        msgs = montar_mensagens("q3", CTX, hist, INST)
        usuarios = [m["content"] for m in msgs if m["role"] == "user"]
        assert usuarios == ["q1", "q2", pergunta_enviada("q3")]
        assert "corpo do chunk" not in "".join(usuarios[:-1])

    def test_resposta_do_assistente_nao_e_tocada(self):
        """A resposta anterior pode conter a marca (o modelo pode ter
        repetido o formato). Ela é a linha da conversa e fica inteira."""
        a1 = "Respondi com\n\nPergunta: algo dentro da resposta"
        msgs = montar_mensagens("q2", CTX,
                                [{"role": "user", "content": pergunta_enviada("q1")},
                                 {"role": "assistant", "content": a1}], INST)
        assert msgs[2]["content"] == a1

    def test_so_UM_bloco_de_contexto_no_prompt(self):
        """O invariante que fecha a ambiguidade do `[Fonte N]` entre turnos:
        o prompt inteiro tem a marca exatamente uma vez — a do turno atual.

        Sem isso, um `[Fonte 3]` da resposta é ambíguo entre o contexto do
        turno 1 e o do turno 3, e a API só devolve as `fontes` do turno atual.
        """
        hist = [{"role": "user", "content": pergunta_enviada(f"q{i}")}
                for i in range(1, 5)]
        msgs = montar_mensagens("q5", CTX, hist, INST)
        inteiro = "\n".join(m["content"] for m in msgs)
        assert inteiro.count(MARCA_PERGUNTA) == 1

    def test_numeracao_de_fonte_e_unica_no_prompt(self):
        """Mesmo teste, olhando o sintoma em vez da causa: não pode haver dois
        blocos numerados `[Fonte 1]`."""
        hist = [{"role": "user", "content": pergunta_enviada("q1", "[Fonte 1] A\nx")}]
        msgs = montar_mensagens("q2", CTX, hist, INST)
        assert "\n".join(m["content"] for m in msgs).count("[Fonte 1]") == 1

    def test_gemelhos_do_formato_antigo_continuam_funcionando(self):
        """Compatibilidade: um histórico que JÁ vem limpo (só a pergunta) não
        pode ganhar nem perder nada. É o caso do cliente que já fazia certo."""
        hist = [{"role": "user", "content": "e para ele?"}]
        msgs = montar_mensagens("q", CTX, hist, INST)
        assert msgs[1]["content"] == "e para ele?"


class TestOrcamentoDoPrompt:
    """O prompt tem que caber na janela do servidor, senão é HTTP 500.

    Medido em 2026-10-17: um prompt de 46.458 chars contra a janela de 8192
    devolveu `RuntimeError: INVALID_ARGUMENT: Input token ids are too long.
    Exceeding the maximum number of tokens allowed: 8427 >= 8192`. Não é
    truncar a resposta — é a requisição inteira falhar.
    """

    def test_estimativa_e_por_excesso(self):
        """4.592 chars -> 1.178 tokens foi o medido no prompt de produção
        (3,90 chars/token). A estimativa tem que ficar ACIMA disso: subestimar
        é o lado que estoura a janela."""
        assert tokens_estimados("x" * 4592) > 1178

    def test_prompt_pequeno_nao_mexe_no_historico(self):
        hist = [{"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"}]
        msgs = montar_mensagens("q2", CTX, hist, INST)
        assert len(msgs) == 4
        assert msgs[1]["content"] == "q1"

    def test_historico_gigante_e_cortado_ate_caber(self):
        hist = [{"role": "user", "content": "q" * 4000},
                {"role": "assistant", "content": "a" * 4000}] * 3
        msgs = montar_mensagens("q", CTX, hist, INST)
        assert tokens_do_prompt(msgs) <= LIMITE_PROMPT_TOKENS
        assert len(msgs) < 8

    def test_system_e_pergunta_nunca_saem(self):
        hist = [{"role": "user", "content": "q" * 4000},
                {"role": "assistant", "content": "a" * 4000}] * 3
        msgs = montar_mensagens("prazo?", CTX, hist, INST)
        assert msgs[0] == {"role": "system", "content": INST}
        assert msgs[-1]["content"] == pergunta_enviada("prazo?")

    def test_corta_os_MAIS_ANTIGOS_primeiro(self):
        hist = [{"role": "user", "content": f"q{i}" + "x" * 3000}
                for i in range(4)]
        msgs = montar_mensagens("q", CTX, hist, INST)
        inteiro = "\n".join(m["content"] for m in msgs)
        assert "q0" not in inteiro          # o mais antigo saiu
        assert "q3" in inteiro              # o mais recente ficou

    def test_par_nao_deixa_assistente_orfao(self):
        """Cortar em pares: se o turno do usuário sai, a resposta dele sai
        junto — um `assistant` abrindo a conversa não existe no template."""
        hist = [{"role": "user", "content": "q" * 5000},
                {"role": "assistant", "content": "a" * 5000}] * 3
        msgs = montar_mensagens("q", CTX, hist, INST)
        assert msgs[1]["role"] == "user"

    def test_sem_historico_nao_ha_o_que_cortar(self):
        """O contexto grande NÃO é cortado aqui: ele é limitado a 4.600 chars
        por `build_context`, e cortar prompt no cliente mudaria a fidelidade
        que os 29 do holdout mediram. Este teste fixa essa fronteira."""
        msgs = montar_mensagens("q", "c" * 20000, [], INST)
        assert len(msgs) == 2
        assert "c" * 20000 in msgs[-1]["content"]

    def test_none_desliga_o_corte(self):
        hist = [{"role": "user", "content": "q" * 4000},
                {"role": "assistant", "content": "a" * 4000}] * 3
        msgs = montar_mensagens("q", CTX, hist, INST,
                                limite_prompt_tokens=None)
        assert len(msgs) == 8

    def test_cortar_historico_devolve_quantas_sairam(self):
        msgs = [{"role": "system", "content": INST},
                {"role": "user", "content": "x" * 4000},
                {"role": "assistant", "content": "y" * 4000},
                {"role": "user", "content": "pergunta"}]
        assert _cortar_historico(msgs, 100) == 2
        assert len(msgs) == 2

    def test_janela_fecha_pelo_historico(self):
        """A conta que justifica o corte existir: com o histórico zerado o
        prompt é limitado por construção (4.600 chars de contexto + instruções
        + pergunta de 2.000), e isso TEM que caber no limite — senão o corte
        não teria teto."""
        msgs = montar_mensagens("q" * 2000, "c" * 4600, [], "i" * 1500)
        assert tokens_do_prompt(msgs) <= LIMITE_PROMPT_TOKENS

class TestTetoDeGeracao:
    """O teto de geração é uma decisão de produto com número do lado.

    A caracterização abaixo é o que impede o erro que o §62.23 já cometeu:
    propor 600 tokens sem ter tokenizado as respostas, e o teto passaria a
    cortar uma resposta legítima de 607 tokens — no meio da frase, que é pior
    que a latência economizada.
    """

    def test_teto_acima_da_maior_resposta_legitima_medida(self):
        assert MAX_TOKENS_NOMINAL > MAIOR_RESPOSTA_LEGITIMA_TOK

    def test_teto_nao_e_tao_largo_que_perca_o_sentido(self):
        """Teto de 900+ deixa a cauda patológica passar por 400 s (§62.4, a #15
        gerou 7.060 tokens sem teto). O teto precisa continuar bem abaixo do
        que o laço de repetição consegue produzir."""
        degenerado = 7060          # tokens da #15 do holdout, sem teto (§62.4)
        assert MAX_TOKENS_NOMINAL < degenerado / 5

    def test_margem_sobre_a_maior_legitima(self):
        """1,15x é a margem adotada; abaixo de 1,1x uma resposta legítima
        levemente mais longa seria cortada."""
        razao = MAX_TOKENS_NOMINAL / MAIOR_RESPOSTA_LEGITIMA_TOK
        assert razao >= 1.1


class TestThreadsDoTorch:
    """O retrieval é 100% cross-encoder (§62.24), e `torch.set_num_threads`
    é lido no boot do retriever — então um valor errado custa 32% do reranker
    sem nenhum sinal visível.
    """

    def test_default_e_4_threads(self):
        assert llm_client.settings.torch_threads == 4

    def test_o_retriever_aplica_o_setting(self, cfg):
        """O número tem que estar em `torch.get_num_threads()` de verdade —
        não só na config. Um default só documentado não muda nada."""
        torch = pytest.importorskip("torch")
        from epidemai.retrieval import Retriever
        antes = torch.get_num_threads()
        try:
            retriever = Retriever(cfg, carregar_modelo=False)
            assert torch.get_num_threads() == cfg.torch_threads
            retriever.fechar()
        finally:
            torch.set_num_threads(antes)


# ---------- higienização de histórico e injeção seletiva ----------

from epidemai.llm_client import _higienizar_historico_documental, montar_mensagens
from epidemai.context import INSTRUCOES

CARTAO_ANALITICO = (
    "Vigilância Epidemiológica · Mossoró/RN\n"
    "29,15% Letalidade — 688 óbitos em 2.360 casos\n"
    "Fonte: SIVEP-Gripe Mossoró (snapshot até 2026-01-06)."
)
RESPOSTA_DOC = "SRAG é definido como indivíduo com SG que apresente dispneia..."


def test_higienizar_historico_vazio():
    assert _higienizar_historico_documental(None) == []
    assert _higienizar_historico_documental([]) == []


def test_higienizar_preserva_turnos_documentais():
    hist = [
        {"role": "user", "content": "Quais os critérios de SRAG?"},
        {"role": "assistant", "content": RESPOSTA_DOC},
    ]
    resultado = _higienizar_historico_documental(hist)
    assert len(resultado) == 2
    assert resultado[1]["content"] == RESPOSTA_DOC


def test_higienizar_substitui_cartao_analitico():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
    ]
    resultado = _higienizar_historico_documental(hist)
    assert len(resultado) == 2
    assert resultado[1]["content"] == "[Consulta analítica sobre dados locais]"


def test_higienizar_historico_misto():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
        {"role": "user", "content": "O que é SRAG?"},
        {"role": "assistant", "content": RESPOSTA_DOC},
    ]
    resultado = _higienizar_historico_documental(hist)
    assert resultado[1]["content"] == "[Consulta analítica sobre dados locais]"
    assert resultado[3]["content"] == RESPOSTA_DOC


def test_higienizar_preserva_turnos_usuario_intactos():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
    ]
    resultado = _higienizar_historico_documental(hist)
    assert resultado[0]["content"] == "Qual a letalidade?"


def test_montar_mensagens_modo_documental_expurga_cartao():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
    ]
    msgs = montar_mensagens(
        "Quais critérios definem a notificação?",
        "contexto de teste",
        hist,
        INSTRUCOES,
        modo="documental",
    )
    assistant_msgs = [m for m in msgs if m.get("role") == "assistant"]
    assert all("SIVEP-Gripe Mossoró (snapshot" not in m["content"]
               for m in assistant_msgs)


def test_montar_mensagens_modo_padrao_mantem_cartao():
    hist = [
        {"role": "user", "content": "Qual a letalidade?"},
        {"role": "assistant", "content": CARTAO_ANALITICO},
    ]
    msgs = montar_mensagens(
        "Quais critérios definem a notificação?",
        "contexto de teste",
        hist,
        INSTRUCOES,
        modo="padrao",
    )
    assistant_msgs = [m for m in msgs if m.get("role") == "assistant"]
    assert any("SIVEP-Gripe Mossoró (snapshot" in m["content"]
               for m in assistant_msgs)


class TestToolCalling:
    def test_completar_tool_parse_resposta_correta(self, monkeypatch):
        import httpx
        from epidemai.llm_client import LlmClient

        cliente = LlmClient()

        fake_resposta = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_123",
                                "type": "function",
                                "function": {
                                    "name": "consultar_dados_srag",
                                    "arguments": '{"metrica": "casos_notificados", "filtros": {"anos_epi": [2024]}}',
                                },
                            }
                        ],
                    }
                }
            ]
        }

        class MockResponse:
            status_code = 200

            def json(self):
                return fake_resposta

        monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: MockResponse())

        nome, args = cliente.completar_tool(
            mensagens=[{"role": "user", "content": "quantos casos em 2024?"}],
            tools=[{"type": "function", "function": {"name": "consultar_dados_srag"}}],
        )
        assert nome == "consultar_dados_srag"
        assert args == {"metrica": "casos_notificados", "filtros": {"anos_epi": [2024]}}
