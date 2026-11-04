"""
CITATION GUARD — CARACTERIZAÇÃO
================================

O guard é regex sobre string. Isso é uma escolha (§7.1: não usar LLM-judge
parajudgar alucinação num hardware modesto, porque o RAGAs mede 44% de falha
na própria métrica de faithfulness), e regex sobre string tem uma
consequência que precisa estar escrita em algum lugar.

O guard é a única barreira entre o modelo e o usuário believing um número. O
teste `test_separador_de_milhar_nao_casa` marca um **defeito conhecido e
deliberadamente não corrigido**, com a razão. Se um dia ele mudar, o teste
quebra e obriga a responder: você mudou o veredito publicado de `/perguntar`,
que tem histórico medido de 0 "sem lastro" em 29 perguntas × 3 configurações.
"""
from __future__ import annotations

import pytest

from epidemai.guard import NUMERO, CitationGuard


class TestVerificar:
    @pytest.mark.parametrize("resposta", ["Administrar 99 mg.",
        "Reavaliar em 99 dias.", "Letalidade de 99%."])
    def test_valor_clinico_curto_sem_lastro_reprova(self, resposta):
        v = CitationGuard("Administrar 5 mg.").verificar(resposta)
        assert not v.aprovado
        assert "99" in v.numeros_sem_lastro

    def test_referencia_nao_fornece_lastro_a_valor_clinico(self):
        v = CitationGuard("[Fonte 2] Nenhuma dose informada.").verificar(
            "Administrar 2 mg. [Fonte 2]")
        assert not v.aprovado
        assert v.numeros_sem_lastro == ["2"]

    def test_numero_que_existe_no_contexto_aprovado(self):
        g = CitationGuard("Foram notificados 1234 casos de SRAG.")
        assert g.verificar("O guia registra 1234 casos.").aprovado is True

    def test_numero_ausente_com_unidade_reprova(self):
        g = CitationGuard("O guia não traz nenhum número.")
        v = g.verificar("Foram 4321 casos no período.")
        assert v.aprovado is False
        assert v.numeros_sem_lastro == ["4321"]

    def test_inteiro_de_1_ou_2_digitos_e_exentado_sem_unidade(self):
        """`Fonte 2` e `SRAG-3` não são dados epidemiológicos.

        A exceção só vale quando a resposta inteira não tem nenhuma
        palavra-unidade: se há "casos" no texto, o `2` volta a ser
        checado. É o que evita que "Fonte 2, 45 casos" escape.
        """
        g = CitationGuard("12345 casos.")
        assert g.verificar("Ver [Fonte 2] e [Fonte 7].").aprovado is True

    def test_inteiro_curto_e_checado_quando_ha_unidade(self):
        g = CitationGuard("12345 casos.")
        v = g.verificar("[Fonte 2] com 45 casos.")
        assert v.aprovado is False
        assert "45" in v.numeros_sem_lastro

    def test_resposta_vazia_reprova_com_aviso_proprio(self):
        v = CitationGuard("qualquer contexto").verificar("   ")
        assert v.aprovado is False
        assert v.aviso == "resposta vazia"

    def test_deduplica_numeros_repetidos(self):
        g = CitationGuard("nada")
        v = g.verificar("9999 casos e 9999 óbitos e 9999 internações")
        assert v.numeros_sem_lastro == ["9999"]

    def test_ordem_de_aparicao_e_preservada(self):
        g = CitationGuard("nada")
        v = g.verificar("7777 casos, depois 6666 óbitos")
        assert v.numeros_sem_lastro == ["7777", "6666"]

    def test_aprovar_nao_monta_lista_de_lastro(self):
        assert CitationGuard("42 casos").verificar("42 casos").como_dict() == {
            "aprovado": True, "numeros_sem_lastro": [], "aviso": ""}


class TestRegex:
    @pytest.mark.parametrize("texto,esperado", [
        ("1234", ["1234"]),
        ("1.234", ["1.234"]),
        ("1.234,5", ["1.234,5"]),
        ("12,5", ["12,5"]),
        ("Fonte 2", ["2"]),
        ("SRAG-UTI 3", ["3"]),
    ])
    def test_extrai(self, texto, esperado):
        assert NUMERO.findall(texto) == esperado

    def test_acentos_e_letras_nao_sao_numero(self):
        assert NUMERO.findall("obitos em Signals — 2024") == ["2024"]


class TestVerificarParcial:
    """O veredito provisório do stream. Não reprova de propósito (§54.1): o
    número pode ser completado nos próximos tokens — um `9` vira `9,5%`.
    """

    def test_vazio_aprovado(self):
        v = CitationGuard("contexto").verificar_parcial("")
        assert v.aprovado is True
        assert v.aviso == "parcial vazio"

    def test_aprovado_marca_o_aviso_provisorio(self):
        v = CitationGuard("1234 casos").verificar_parcial("1234 casos")
        assert v.aprovado is True
        assert "provisório" in v.aviso

    def test_nao_herda_a_exencao_dos_inteiros_curtos(self):
        """`verificar` perdoa `2` de `[Fonte 2]`; o parcial não pode.

        A checagem parcial é necessariamente incompleta — o `2` pode virar
        `2.345` no token seguinte. Deixar a exceção valeria reprovar/aprovar
        conforme o quanto da resposta já chegou, que é o oposto de estável.
        """
        v = CitationGuard("contexto").verificar_parcial("[Fonte 2]")
        assert v.aprovado is False

    def test_numero_que_existe_no_contexto_aprovado(self):
        assert CitationGuard("1234 casos").verificar_parcial("1234").aprovado


class TestDefeitoConhecido:
    """Defeito REAL, NÃO CORRIGIDO de propósito. Ver docs/PENDENCIAS.md.

    `NUMERO` casa a string. O contexto do corpus traz o número como o PDF o
    imprimiu (`1.234`), e o modelo o repete sem separador de milhar (`1234`).
    As duas strings não casam, e o guard acusa alucinação onde não houve:
    `1.234` no contexto, `1234` na resposta -> "número sem lastro".

    Por que não foi corrigido: o `NUMERO` é regex sobre string e a correção
    seria canonicalizar os dois lados, o que muda o veredito de `/perguntar`
    — um endpoint com histórico publicado de 0 "sem lastro" em 29 perguntas ×
    3 configurações. Trocar a published verdict para fechar um falso positivo
    é decisão de produto, não bugfix.

    COMO USAR ESTE TESTE: se ele falhar, a canonicalização foi feita. Aí é
    preciso (a) rodar o holdout de 29 de novo e (b) publicar o delta.
    """

    def test_separador_de_milhar_nao_casa(self):
        g = CitationGuard("Total de 1.234 casos notificados.")
        v = g.verificar("Foram 1234 casos notificados.")
        assert v.aprovado is False
        assert v.numeros_sem_lastro == ["1234"]

    def test_o_contrario_tambem_e_defeito(self):
        """Simétrico: `1234` no contexto e `1.234` na resposta."""
        g = CitationGuard("Total de 1234 casos notificados.")
        v = g.verificar("Foram 1.234 casos notificados.")
        assert v.aprovado is False
