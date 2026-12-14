"""Testes unitários para recuperação de texto vetorial em figuras e higiene de imagens."""
from __future__ import annotations

import sqlite3

from epidemai.rag.indexacao.figuras import recuperar_texto_figuras
from epidemai.rag.indexacao.indexar import gate, limpar, parse_markdown


def test_recuperar_texto_figuras_injeta_fluxograma_sem_duplicar_headings() -> None:
    md_linhas = [f"Linha introdutória {i} do documento." for i in range(40)]
    md_linhas.extend([
        "## FIGURA 1 - Algoritmo de conduta médica diante de paciente com febre",
        "<!-- image -->",
        "Parágrafo explicativo que já está no markdown e não deve ser repetido.",
    ])
    md = "\n".join(md_linhas)
    pagina_pdf = "\n".join([
        "Ministério da Saúde | Guia de Vigilância em Saúde",
        "48",
        "FIGURA 1 - Algoritmo de conduta médica diante de paciente com febre",
        "# Sinais de alerta para internação imediata:",
        "1. Dispneia, tosse e taquipneia persistente",
        "2. Alterações urinárias e deﬁnições operacionais",
        "3. Fenômenos hemorrágicos e hipotensão arterial",
        "Parágrafo explicativo que já está no markdown e não deve ser repetido.",
        "G R A T U I T A",
    ])

    novo_md, stats = recuperar_texto_figuras(md, paginas=[pagina_pdf])

    assert "<!-- image -->" not in novo_md
    assert "[Texto extraído da figura]" in novo_md
    assert "Sinais de alerta para internação imediata:" in novo_md
    assert "# Sinais de alerta" not in novo_md
    assert "definições operacionais" in novo_md
    assert "Ministério da Saúde | Guia de Vigilância em Saúde" not in novo_md
    assert "G R A T U I T A" not in novo_md
    assert novo_md.count("Parágrafo explicativo que já está no markdown") == 1
    assert stats["figuras_recuperadas"] == 1
    assert stats["palavras_recuperadas"] >= 12
    assert len(parse_markdown(novo_md)) == len(parse_markdown(md))


def test_recuperar_texto_figuras_nao_duplica_dois_marcadores_na_mesma_pagina() -> None:
    md_linhas = [f"Linha {i}" for i in range(40)]
    md_linhas.extend([
        "## FIGURA 2 - Fluxo de atendimento inicial",
        "<!-- image -->",
        "Texto intermediário suficientemente longo para ancoragem na página.",
        "<!-- image -->",
    ])
    pagina_pdf = "\n".join([
        "FIGURA 2 - Fluxo de atendimento inicial",
        "Iniciar hidratação venosa imediata e monitorar diurese nas primeiras 24 horas.",
        "Encaminhar para unidade hospitalar de referência com suporte de terapia intensiva.",
    ])

    novo_md, stats = recuperar_texto_figuras("\n".join(md_linhas), paginas=[pagina_pdf])

    assert "<!-- image -->" not in novo_md
    assert novo_md.count("[Texto extraído da figura]") == 1
    assert stats["figuras_recuperadas"] == 1
    assert stats["marcadores_removidos"] == 1


def test_recuperar_texto_figuras_remove_frontmatter_e_raster_sem_texto() -> None:
    md_linhas = ["Capa", "<!-- image -->"] + [f"Linha {i}" for i in range(42)] + [
        "## FIGURA 3 - Foto ilustrativa sem texto",
        "<!-- image -->",
    ]
    pagina_pdf = "FIGURA 3 - Foto ilustrativa sem texto\nFonte: acervo."

    novo_md, stats = recuperar_texto_figuras("\n".join(md_linhas), paginas=[pagina_pdf])

    assert "<!-- image -->" not in novo_md
    assert "[Texto extraído da figura]" not in novo_md
    assert stats["marcadores_total"] == 2
    assert stats["marcadores_removidos"] == 2
    assert stats["figuras_recuperadas"] == 0


def test_limpar_e_gate_rejeitam_marcador_de_imagem_residual() -> None:
    assert "<!-- image -->" not in limpar("Texto útil\n<!-- image -->\nMais texto")

    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY, guide TEXT, capitulo TEXT, "
        "secao TEXT, titulo TEXT, contexto TEXT, corpo TEXT, janela INTEGER, "
        "n_palavras INTEGER, texto TEXT, pagina INTEGER)"
    )
    db.execute(
        "INSERT INTO chunks VALUES (1, 'g', 'c', '1', 'Titulo', 'ctx', "
        "'corpo com <!-- image --> residual', 0, 70, 'ctx\n\ncorpo com <!-- image --> residual', 10)"
    )
    assert gate(db) is False
    db.close()


def test_recuperar_figura_vetorial_curta_com_ancora_figura():
    from epidemai.rag.indexacao.figuras import recuperar_texto_figuras

    pad = "\n".join(f"Paragrafo introdutorio numero {i} sobre vigilancia." for i in range(40))
    md = pad + "\n## FIGURA 1 - Ciclos de transmissao\n<!-- image -->\nFonte: MS.\n"
    paginas = [
        "Paragrafo introdutorio numero 39 sobre vigilancia.\n"
        "FIGURA 1 - Ciclos de transmissao\n"
        "Ciclo silvestre aereo\nCiclo urbano\nFonte: MS."
    ]
    saida, stats = recuperar_texto_figuras(md, paginas=paginas, usar_ocr=False)
    assert "<!-- image -->" not in saida
    assert "Ciclo silvestre aereo" in saida
    assert stats["figuras_recuperadas"] == 1


def test_recuperar_figura_raster_via_ocr_fallback(monkeypatch, tmp_path):
    from epidemai.rag.indexacao import figuras

    pdf_fake = tmp_path / "guia.pdf"
    pdf_fake.write_bytes(b"%PDF-1.4")
    pad = "\n".join(f"Linha previa {i} sobre toxoplasmose clinica." for i in range(40))
    md = pad + "\n## FIGURA 1 - Ciclo evolutivo do Toxoplasma gondii\n<!-- image -->\nFonte: CDC.\n"
    paginas = [
        "Linha previa 39 sobre toxoplasmose clinica.\n"
        "FIGURA 1 - Ciclo evolutivo do Toxoplasma gondii\n"
        "Fonte: CDC."
    ]
    monkeypatch.setattr(figuras, "_paginas_com_raster", lambda _p, min_dim=200: {0})
    monkeypatch.setattr(
        figuras,
        "_ocr_pagina_pdf",
        lambda _p, _idx, **kw: [
            "FIGURA 1 - Ciclo evolutivo do Toxoplasma gondii",
            "Os oocistos sao eliminados nas fezes do gato durante uma a tres semanas",
            "Esporozoitos infectam hospedeiros intermediarios no ambiente",
        ],
    )
    saida, stats = figuras.recuperar_texto_figuras(md, pdf=pdf_fake, paginas=paginas, usar_ocr=True)
    assert "[Texto extraído da figura (OCR)]" in saida
    assert "oocistos sao eliminados" in saida
    assert stats["figuras_ocr"] == 1
    assert stats["palavras_ocr"] >= 12
