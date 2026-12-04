"""Classificação de recusa — o que vira SEM_RESPOSTA e o que não vira.

O detector existe para o selo não mentir: uma resposta "não encontrei" não
pode sair como DOCUMENTAL só porque o retrieval devolveu cinco chunks. Os
casos negativos abaixo protegem o outro lado — uma afirmação substantiva que
começa com "não" não pode ser engolida pela recusa.
"""
from __future__ import annotations

from epidemai.rag.geracao.recusa import eh_recusa


class TestEhRecusa:
    def test_nao_encontrou_curto(self):
        assert eh_recusa("Não encontrou.") is True

    def test_contexto_fornecido_nao_detalha(self):
        assert eh_recusa(
            "O contexto fornecido não detalha especificamente o mecanismo "
            "da tempestade de citocinas."
        ) is True

    def test_contexto_nao_contem(self):
        assert eh_recusa(
            "O contexto não contém informações sobre shift antigênico."
        ) is True

    def test_nao_ha_informacoes(self):
        assert eh_recusa("Não há informações sobre esse mecanismo.") is True

    def test_resposta_substantiva_com_nao_no_meio(self):
        """Resposta normal que contém "não" não é recusa."""
        assert eh_recusa(
            "O guia recomenda iniciar oseltamivir; não há indicação de "
            "tratamento para SARS-CoV-2 [Fonte 1]."
        ) is False

    def test_afirmacao_que_comeca_com_nao(self):
        """Uma afirmação epidemiológica pode começar com "não"."""
        assert eh_recusa(
            "Não há transmissão sustentada entre humanos nesse cenário, "
            "segundo o guia [Fonte 1]."
        ) is False

    def test_contexto_qualificado_que_nao_e_recusa(self):
        """Sem o qualificador de contexto recuperado, não é recusa."""
        assert eh_recusa(
            "O contexto brasileiro não deve ser comparado ao europeu."
        ) is False

    def test_texto_vazio(self):
        assert eh_recusa("") is False
