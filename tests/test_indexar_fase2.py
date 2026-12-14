"""Testes unitários para as melhorias da Fase 2 na indexação (Índice v2)."""
from __future__ import annotations

from epidemai.rag.indexacao.indexar import _fundir_segmentos_curtos, fatiar, limpar
from epidemai.rag.indexacao.paginas import _itens_sumario


def test_fundir_segmentos_curtos_preserva_secoes_clinicas_sem_misturar_capitulos() -> None:
    segs = [
        (2, "TÉTANO ACIDENTAL", "CID-10: A35", ["Tétano acidental", "TÉTANO ACIDENTAL"]),
        (2, "}PERÍODO DE INCUBAÇÃO", "Varia de 1 a 30 dias.", ["Leptospirose", "}PERÍODO DE INCUBAÇÃO"]),
        (2, "1. Tratamento:", "Doxiciclina 100 mg via oral de 12 em 12 horas por 5 a 7 dias.", ["Leptospirose", "1. Tratamento:"]),
    ]
    fundidos = _fundir_segmentos_curtos(segs)
    assert len(fundidos) == 2
    assert fundidos[0][3][0] == "Tétano acidental"
    assert "A35" in fundidos[0][2]
    assert fundidos[1][3][0] == "Leptospirose"
    assert "1 a 30 dias" in fundidos[1][2]
    assert "Doxiciclina" in fundidos[1][2]


def test_hierarquia_multinivel_enriquece_subsecao_nao_numerada() -> None:
    segs = [
        (2, "2.10 CONDIÇÕES PÓS-COVID", "", ["COVID-19", "2.10 CONDIÇÕES PÓS-COVID"]),
        (2, "` DEFINIÇÃO DE CASO*", "Manifestações persistentes por 4 semanas ou mais após a infecção inicial. " * 6, ["COVID-19", "` DEFINIÇÃO DE CASO*"]),
    ]
    fundidos = _fundir_segmentos_curtos(segs)
    assert len(fundidos) == 1
    assert fundidos[0][1] == "2.10 CONDIÇÕES PÓS-COVID › DEFINIÇÃO DE CASO*"


def test_limpar_remove_glifos_soft_hyphen_e_espacos() -> None:
    bruto = "}PERÍODO\npronta\u00admente   com    espaços\n- } desassoreamento"
    limpo = limpar(bruto)
    assert "}" not in limpo
    assert "\u00ad" not in limpo
    assert "prontamente com espaços" in limpo
    assert "- desassoreamento" in limpo


def test_fatiar_repete_cabecalho_em_continuacao_de_tabela() -> None:
    cab = "| Agravo | Prazo de Notificação |"
    sep = "|---|---|"
    linhas = [cab, sep] + [f"| Doença {i} | Imediata em até 24 horas para vigilância epidemiológica |" for i in range(60)]
    partes = fatiar("\n".join(linhas))
    assert len(partes) >= 2
    assert partes[1].startswith(cab)


def test_itens_sumario_extrai_dot_leaders_covid() -> None:
    md = "\n".join([
        "| 2 COVID-19..................................................................... | 17 |",
        "| 2.5 VIGILÂNCIA EPIDEMIOLÓGICA................................................31 | |",
    ])
    itens = list(_itens_sumario(md))
    assert ("2 COVID-19", 17) in itens
    assert ("2.5 VIGILÂNCIA EPIDEMIOLÓGICA", 31) in itens
