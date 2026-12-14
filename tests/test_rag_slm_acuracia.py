"""Testes das melhorias de acurácia para SLM 0.8B: compressão extrativa, Quote-Before-Answer e Guard clínico."""

from __future__ import annotations

from epidemai.rag.geracao.contexto import (
    GRAMATICA_QUOTE_BEFORE_ANSWER,
    INSTRUCOES_QUOTE_BEFORE_ANSWER,
    comprimir_trecho_extrativo,
)
from epidemai.rag.geracao.guard import CitationGuard


def test_compressao_extrativa_reduz_prosa_longa_e_preserva_tabela():
    sents = [
        "Introdução geral sobre vigilância epidemiológica da dengue no território nacional.",
        "O histórico de registros mostra variações sazonais em diferentes regiões do país ao longo da década.",
        "A organização dos serviços locais envolve capacitação contínua das equipes de atenção primária.",
        "Sinais de alarme da dengue incluem dor abdominal intensa, vômitos persistentes e sangramento de mucosa.",
        "A hidratação venosa imediata é indicada na presença de sinais de alarme para evitar choque.",
        "O fluxo administrativo de arquivos segue normas gerais da secretaria estadual de saúde.",
        "Outras considerações logísticas de transporte de insumos variam conforme o município.",
    ]
    texto_longo = " ".join(sents) + " " + ("Informação adicional administrativa de apoio local. " * 12)
    assert len(texto_longo) > 1200
    comp = comprimir_trecho_extrativo(
        texto_longo,
        "Quais os sinais de alarme da dengue e hidratação?",
        max_sentencas=3,
    )
    assert len(comp) < len(texto_longo)
    assert "Introdução geral" in comp
    assert "Sinais de alarme da dengue" in comp
    assert "hidratação venosa imediata" in comp

    tabela = "| Grupo | Conduta |\n| --- | --- |\n| C | Hidratação venosa |\n" + ("x " * 350)
    assert comprimir_trecho_extrativo(tabela, "conduta grupo C") == tabela.strip()


def test_guard_entidades_clinicas_criticas():
    guard = CitationGuard("Indicar oseltamivir via oral conforme protocolo.")
    assert guard.verificar("Administrar oseltamivir conforme protocolo.").aprovado is True
    reprovado = guard.verificar("Administrar ceftriaxona intravenosa imediatamente.")
    assert reprovado.aprovado is False
    assert "ceftriaxona" in reprovado.numeros_sem_lastro
    assert "intravenosa" in reprovado.numeros_sem_lastro


def test_quote_before_answer_constantes():
    assert "Evidência:" in INSTRUCOES_QUOTE_BEFORE_ANSWER
    assert "root ::=" in GRAMATICA_QUOTE_BEFORE_ANSWER
