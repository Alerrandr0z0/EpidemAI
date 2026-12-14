"""
EMPACOTAMENTO DE CONTEXTO — CARACTERIZAÇÃO
==========================================

Trava o comportamento de `build_context`. Este é o módulo onde a otimização
mais tem mordido: duas das variantes testadas aqui passaram em leitura e
reprovaram em medição (§53.4 o `break`, §54.7 o teto por chunk). Os testes
existem para que a próxima pessoa que "só vai aumentar o orçamento" descubra
o custo lendo uma falha, e não depois de 29 perguntas com gabarito.

A ordem segue a ordem em que a decisão foi tomada — `pula` (o que compra
cobertura), teto (o que a destrói), orçamento (o ponto Pareto), numeração
(que é auditabilidade).
"""
from __future__ import annotations

import inspect

from conftest import hit

from epidemai.context import (
    ORCAMENTO_CARACTERES,
    SCORE_MINIMO,
    TETO_CARACTERES,
    build_context,
    formatar_citacao,
)
from epidemai.retrieval import TRECHO_UI


def default_de(nome: str):
    return inspect.signature(build_context).parameters[nome].default


# --------------------------------------------------------------------------
# 1. `pula` vs `break` — §53.4 e §54.7
# --------------------------------------------------------------------------
class TestPulaNaoBreak:
    """O `break` legado encerrava no PRIMEIRO chunk que não cabia.

    Medido: com `break` e 3400 chars a cobertura era 82,8%; com `pula` e os
    mesmos 3400 chars, 93,1%. A diferença é um chunk grande no meio do pool.
    """

    @staticmethod
    def _pool():
        return [
            hit(1, corpo="A" * 100),
            hit(2, corpo="B" * 2900),   # o grandão que estoura o orçamento
            hit(3, corpo="C" * 100),    # este é o ouro: cabe, mas vem depois
            hit(4, corpo="D" * 100),
        ]

    @staticmethod
    def _marcas(blocos):
        return [b.texto.split("\n", 1)[1][:1] for b in blocos]

    def test_pula_mantem_o_gold_depois_do_grao(self):
        _, blocos = build_context(self._pool(), limite_caracteres=1000)
        assert self._marcas(blocos) == ["A", "C", "D"]

    def test_break_perde_o_gold_depois_do_grao(self):
        """O comportamento legado, que `break` continua sendo.

        Não é um teste de desejabilidade: `break` segue aceito e segue sendo o
        que perdia cobertura. Está aqui para que ninguém o reintroduza como
        default achando que equivale ao `pula`.
        """
        _, blocos = build_context(self._pool(), limite_caracteres=1000,
                                  modo="break")
        assert self._marcas(blocos) == ["A"]

    def test_default_e_pula(self):
        assert default_de("modo") == "pula"


# --------------------------------------------------------------------------
# 2. Teto por chunk — §54.7, o que destrói o gabarito
# --------------------------------------------------------------------------
class TestTetoPorChunk:
    """`teto_caracteres=1500` economizava 8 tokens e cortava 9 dos 27 chunks
    do gabarito: os números preservados caíram de 89,9% para 70,6%. Foi por
    isso que o e2e acusou "número sem lastro" — o número não estava no
    contexto. O default virou None e estes testes impedem a volta.
    """

    def test_default_e_None(self):
        assert TETO_CARACTERES is None
        assert default_de("teto_caracteres") is None

    def test_teto_corta_o_corpo_mas_preserva_a_citacao(self):
        """O corte é no corpo, nunca no cabeçalho: um bloco truncado ainda é
        auditável, que é o motivo de o corte ser justo. Se alguém passar a
        truncar o bloco inteiro, este teste quebra."""
        _, blocos = build_context(
            [hit(1, corpo="Z" * 5000, capitulo="CAP", titulo="TIT")],
            limite_caracteres=100_000, teto_caracteres=400)
        assert blocos[0].texto.startswith("[Fonte 1] G › CAP › TIT\n")
        assert len(blocos[0].texto) <= 400
        assert "Z" * 100 in blocos[0].texto

    def test_teto_nao_corta_bloco_que_ja_cabe(self):
        _, blocos = build_context([hit(1, corpo="Z" * 100)],
                                  limite_caracteres=100_000, teto_caracteres=400)
        assert blocos[0].texto.endswith("Z" * 100)


# --------------------------------------------------------------------------
# 3. Orçamento — §60, o ponto Pareto
# --------------------------------------------------------------------------
class TestOrcamento:
    """4800 chars sem teto: 4600 era o ponto Pareto antigo, mas a medição de
    2026-11-03 mostrou que ele descartava o chunk ouro 1398 (definição de caso
    de dengue, 802 chars) por ~101 caracteres de sobra. 4800 custa ~55 tokens
    de prefill e fecha 19/19 no contexto (ver docs/INVESTIGACAO_CONTEXTUAL_*).
    """

    def test_default_orcamento_4800(self):
        assert ORCAMENTO_CARACTERES == 4800
        assert default_de("limite_caracteres") == ORCAMENTO_CARACTERES

    def test_respeita_o_orcamento(self):
        contexto, _ = build_context(
            [hit(i, corpo="X" * 500) for i in range(1, 40)],
            limite_caracteres=4600)
        assert len(contexto) <= 4600

    def test_orcamento_e_somente_dos_blocos(self):
        """O separador tem 7 chars e entra no orçamento do contexto final."""
        contexto, blocos = build_context(
            [hit(i, corpo="X" * 100) for i in range(1, 6)],
            limite_caracteres=4600)
        soma = sum(len(b.texto) for b in blocos)
        assert len(contexto) == soma + 7 * (len(blocos) - 1)

    def test_chunk_que_estoura_sozinho_e_descartado(self):
        """Orçamento menor que o bloco: `pula` descarta e tenta o próximo.

        A sobra (200 - bloco Y) fica abaixo de `MIN_SOBRA_RESIDUAL`, então a
        segunda passagem não cria fragmento do chunk 1.
        """
        _, blocos = build_context(
            [hit(1, corpo="X" * 5000), hit(2, corpo="Y" * 50)],
            limite_caracteres=200)
        assert len(blocos) == 1
        assert blocos[0].texto.endswith("Y" * 50)


# --------------------------------------------------------------------------
# 3b. Fração residual — o que sobra do orçamento não pode ser jogado fora
# --------------------------------------------------------------------------
class TestFracaoResidual:
    """Um chunk pulado por não caber inteiro ainda pode ceder o começo.

    Foi assim que o chunk 126 (coleta de SRAG, 2.865 chars) chegava ao LLM:
    o texto útil está nos primeiros parágrafos, mas o empacotador binário o
    descartava porque blocos anteriores já consumiam quase todo o orçamento.
    A segunda passagem só age se (a) sobrou espaço útil e (b) o trecho pode
    terminar numa frase completa — nunca parte um número ou uma palavra.
    """

    def test_fracao_residual_preenche_sobra_util(self):
        corpo2 = "Frase do segundo chunk com fim. " * 20
        _, blocos = build_context(
            [hit(1, corpo="A" * 700), hit(2, corpo=corpo2)],
            limite_caracteres=1000)
        assert [b.chunk_id for b in blocos] == [1, 2]
        assert blocos[1].texto.startswith("[Fonte 2]")
        assert blocos[1].texto.endswith(".")
        # é um fragmento, não o chunk inteiro
        assert len(blocos[1].texto) < len("[Fonte 2] G › C › T\n") + len(corpo2)
        assert sum(len(b.texto) for b in blocos) <= 1000

    def test_sobra_insuficiente_nao_cria_fragmento(self):
        """82 chars de sobra não pagam um fragmento: o chunk 2 é ignorado."""
        _, blocos = build_context(
            [hit(1, corpo="A" * 900), hit(2, corpo="B. " * 100)],
            limite_caracteres=1000)
        assert [b.chunk_id for b in blocos] == [1]

    def test_pulado_sem_frase_completa_nao_vira_fragmento(self):
        """Sem `.`, `!`, `?` ou `\\n` no trecho, não há corte honesto: nada entra."""
        _, blocos = build_context(
            [hit(1, corpo="A" * 700), hit(2, corpo="B" * 2000)],
            limite_caracteres=1000)
        assert [b.chunk_id for b in blocos] == [1]

    def test_fragmento_nao_parte_numero(self):
        corpo2 = "Prazo de 24 horas para notificar. " * 20
        _, blocos = build_context(
            [hit(1, corpo="A" * 700), hit(2, corpo=corpo2)],
            limite_caracteres=1000)
        assert len(blocos) == 2
        assert "24 horas" in blocos[1].texto
        assert blocos[1].texto.endswith(".")

    def test_quebra_de_linha_e_abreviacao_nao_encerram_fragmento(self):
        from epidemai.context import _fechar_na_frase
        prefixo = "Registro clínico completo do atendimento. " * 6
        texto = prefixo + "Administrar 2\n5 mg. Consultar o Dr. Silva."
        trecho = _fechar_na_frase(texto, texto.index("\n") + 1)
        assert trecho == prefixo.rstrip()
        trecho = _fechar_na_frase(texto, texto.index("Dr.") + 3)
        assert trecho.endswith("5 mg.")

    def test_fragmento_nao_trunca_numero_decimal_na_fronteira(self):
        """Não pode casar ponto decimal como fim de frase se o corte cair nele.

        Exemplo: 'Incidência de 12.8% ao ano.' — se o limite cortar em '12.',
        o ponto NÃO pode ser confundido com fim de frase.
        """
        prefixo_fonte = "[Fonte 2] G › C › T\n"
        frase1 = ("Primeira frase clínica completa recomendando conduta imediata para o paciente grave. " * 3)
        frase2 = "A taxa de letalidade observada foi de 12.8% no período analisado."
        corpo = frase1 + frase2
        espaco_corpo = len(frase1) + len("A taxa de letalidade observada foi de 12.")
        bloco1_len = len("[Fonte 1] G › C › T\n") + 500
        limite = bloco1_len + len(prefixo_fonte) + espaco_corpo
        _, blocos = build_context(
            [hit(1, corpo="A" * 500), hit(2, corpo=corpo)],
            limite_caracteres=limite)
        assert len(blocos) == 2
        # Deve ter fechado em frase1, NUNCA em '12.'
        assert blocos[1].texto.endswith("paciente grave.")
        assert "12." not in blocos[1].texto

    def test_pulado_tabular_cede_vez_ao_proximo_com_frases(self):
        """Se o primeiro pulado não tiver pontuação válida, tenta o próximo."""
        tabular = "COLUNA1 COLUNA2 DADO1 DADO2 SEM PONTO FINAL " * 10
        clinico = ("Recomenda-se isolamento respiratório imediato do paciente. "
                   "Notificar o caso em até 24 horas à vigilância epidemiológica municipal. ") * 10
        # Tanto hit 2 (440 chars) quanto hit 3 (1380 chars) estouram a sobra inicial
        # e vão para pulados. Na 2ª passagem, hit 2 é tabular (sem fim de frase),
        # então o empacotador deve tentar o hit 3.
        _, blocos = build_context(
            [hit(1, corpo="A" * 700),
             hit(2, corpo=tabular),
             hit(3, corpo=clinico)],
            limite_caracteres=1000)
        assert len(blocos) == 2
        assert blocos[1].chunk_id == 3
        assert blocos[1].texto.endswith(".")

    def test_modo_break_nao_preenche_residual(self):
        """`break` é o comportamento legado: para no primeiro que não cabe."""
        _, blocos = build_context(
            [hit(1, corpo="A" * 100), hit(2, corpo="B" * 2900),
             hit(3, corpo="C. " * 100)],
            limite_caracteres=1000, modo="break")
        assert [b.chunk_id for b in blocos] == [1]


# --------------------------------------------------------------------------
# 4. Numeração e limiar — auditabilidade (RNF10)
# --------------------------------------------------------------------------
class TestNumeracao:
    """O `[Fonte N]` do contexto tem que bater com o `n` que a API reporta em
    `fontes`. Se não bater, o frontend mostra ao usuário o documento errado
    para a citação que o modelo escreveu.
    """

    def test_numeracao_e_por_posicao_nao_por_indice(self):
        """Um hit no meio abaixo de `SCORE_MINIMO` não pode abrir buraco.

        Numeração por índice em `hits` daria `[Fonte 1]`, `[Fonte 3]` no
        contexto, enquanto as `fontes` da API reportariam n=1,2,3. O modelo
        citaria `[Fonte 3]` e o usuário leria a fonte 2.
        """
        contexto, blocos = build_context(
            [hit(1, score=1.0), hit(2, score=0.0), hit(3, score=1.0)])
        assert [b.texto[:9] for b in blocos] == ["[Fonte 1]", "[Fonte 2]"]
        assert "[Fonte 3]" not in contexto

    def test_score_abaixo_do_limiar_e_descartado(self):
        _, blocos = build_context(
            [hit(1, score=SCORE_MINIMO / 2), hit(2, score=SCORE_MINIMO * 10)])
        assert len(blocos) == 1
        assert "[Fonte 1]" in blocos[0].texto

    def test_pool_vazio_devolve_vazio(self):
        assert build_context([]) == ("", [])
        assert build_context([hit(1, score=0.0)])[0] == ""


class TestProveniencia:
    def test_bloco_guarda_id_do_chunk_empacotado(self):
        _, blocos = build_context([hit(77)])
        assert blocos[0].chunk_id == 77

    def test_bloco_guarda_pagina_e_trecho_para_a_ui(self):
        _, blocos = build_context([hit(1, corpo="Z" * (TRECHO_UI + 500), pagina=42)])
        assert blocos[0].pagina == 42
        assert blocos[0].trecho == "Z" * TRECHO_UI

    def test_search_hit_usa_o_mesmo_limite_de_trecho(self):
        d = hit(1, corpo="Z" * (TRECHO_UI + 10), pagina=7).como_dict()
        assert d["pagina"] == 7
        assert d["trecho"] == "Z" * TRECHO_UI

    def test_pagina_ausente_fica_none(self):
        _, blocos = build_context([hit(1)])
        assert blocos[0].pagina is None
        assert blocos[0].trecho == "texto"


class TestFormatarCitacao:
    def test_ordem_e_guia_capitulo_titulo(self):
        h = hit(guia="GUIA", capitulo="LEPTOSPIROSE", titulo="AGENTE")
        assert formatar_citacao(h) == "GUIA › LEPTOSPIROSE › AGENTE"

    def test_campo_vazio_e_omitido(self):
        h = hit(guia="GUIA", capitulo="", titulo="AGENTE")
        assert formatar_citacao(h) == "GUIA › AGENTE"

    def test_sem_nenhum_campo_cai_para_o_id(self):
        h = hit(chunk_id=77, guia="", capitulo="", titulo="")
        assert formatar_citacao(h) == "chunk 77"


class TestInstrucoes:
    def test_instrucoes_enxuta_sem_paragrafo_global_srag(self):
        from epidemai.context import INSTRUCOES, INSTRUCOES_CONCISA
        assert "SRAG" not in INSTRUCOES
        assert "Síndrome Respiratória Aguda Grave" not in INSTRUCOES
        assert "SRAG" not in INSTRUCOES_CONCISA
        assert "outro agravo" in INSTRUCOES.lower() or "outra doença" in INSTRUCOES.lower()
        assert "substituir" in INSTRUCOES.lower()
        assert "dispneia" not in INSTRUCOES.lower()
        assert "\\text{O}_2" not in INSTRUCOES

    def test_instrucoes_proibe_latex(self):
        from epidemai.context import INSTRUCOES
        assert "LaTeX" in INSTRUCOES
        assert "Markdown" in INSTRUCOES

    def test_sanitizar_saida_latex(self):
        from epidemai.context import sanitizar_saida_latex
        entrada = r"hipoxemia ($\text{SpO}_2 \le 94\%$) e saturação de $\text{O}_2$. Miosite com ($\ge 2$ a $3$ vezes)."
        esperado = "hipoxemia (SpO2 ≤ 94%) e saturação de O2. Miosite com (≥ 2 a 3 vezes)."
        assert sanitizar_saida_latex(entrada) == esperado
