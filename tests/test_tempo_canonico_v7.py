"""Testes do calendário CDC MMWR, envelopes temporais disjuntos e validador pós-LLM (ADR-007 v1.1.7)."""

from __future__ import annotations

from datetime import date
import random

import pytest

from dataset_analitico.tempo_canonico_v7 import (
    ENVELOPES_TEMPORAIS_POR_PAPEL,
    FORMATOS_PERIODO_CANONICO,
    Week,
    semanas_no_ano_epidemiologico,
    sortear_periodo_canonico,
    validar_datas_texto_envelope,
    validar_disjuncao_envelopes_temporais,
)


def test_calendario_se_cdc_mmwr_e_bordas_virada() -> None:
    assert Week(2026, 1).startdate() == date(2026, 1, 4)
    assert Week(2026, 1).enddate() == date(2026, 1, 10)
    assert Week(2025, 1).startdate() == date(2024, 12, 29)
    assert semanas_no_ano_epidemiologico(2020) == 53
    assert Week(2020, 53).enddate() == date(2021, 1, 2)
    assert Week(2021, 1).startdate() == date(2021, 1, 3)

    assert Week.fromdate(date(2024, 12, 29)) == Week(2025, 1)
    assert Week.fromdate(date(2021, 1, 2)) == Week(2020, 53)
    assert Week.fromdate(date(2021, 1, 3)) == Week(2021, 1)
    assert Week.fromdate(date(2026, 1, 4)) == Week(2026, 1)

    with pytest.raises(ValueError, match="semana epidemiológica inválida"):
        Week(2021, 53)
    with pytest.raises(ValueError, match="semana epidemiológica inválida"):
        Week(2020, 0)


def test_envelopes_temporais_disjuntos_com_folga_minima() -> None:
    validar_disjuncao_envelopes_temporais(folga_min_dias=7)
    papeis = list(ENVELOPES_TEMPORAIS_POR_PAPEL)
    assert len(papeis) == 6
    for i, pa in enumerate(papeis):
        ea = ENVELOPES_TEMPORAIS_POR_PAPEL[pa]
        assert ea.inicio <= ea.data_referencia <= ea.fim
        for pb in papeis[i + 1 :]:
            eb = ENVELOPES_TEMPORAIS_POR_PAPEL[pb]
            assert ea.fim < eb.inicio or eb.fim < ea.inicio


def test_renderizador_multiformato_e_validador_pos_llm() -> None:
    for papel, env in ENVELOPES_TEMPORAIS_POR_PAPEL.items():
        rng = random.Random(f"tmp|{papel}")
        formatos_obs: set[str] = set()
        for fmt in FORMATOS_PERIODO_CANONICO:
            per = sortear_periodo_canonico(papel, rng, formato=fmt)
            assert env.inicio <= per.inicio <= per.fim <= env.fim
            assert per.data_referencia == env.data_referencia
            assert per.texto.strip()
            formatos_obs.add(per.formato)
            if fmt != "relativo":
                assert validar_datas_texto_envelope(f"Notificações de dengue em {per.texto}", papel) is None
        assert formatos_obs == set(FORMATOS_PERIODO_CANONICO)

    assert validar_datas_texto_envelope("Casos de SRAG em SE 27 a 39 de 2022", "dev_interno") is not None
    assert validar_datas_texto_envelope("Óbitos de dengue em 2024", "dev_interno") is not None
    assert validar_datas_texto_envelope("Casos em 15/06/2025", "treino") is not None
    assert validar_datas_texto_envelope("Dados no boletim de 2025-11-10", "holdout_externo") is None
    assert (
        validar_datas_texto_envelope(
            "Critério segundo o guia do MS de 2024 para dengue",
            "treino",
            permitir_ano_manual_2024=True,
        )
        is None
    )
    assert (
        validar_datas_texto_envelope(
            "Projeção determinística para 2026",
            "dev_interno",
            anos_extras_permitidos={2026},
        )
        is None
    )

    # Ano solto exclusivo do envelope passa, mas mês/SE/data fora da janela no mesmo ano continua bloqueado
    assert validar_datas_texto_envelope("Óbitos assintomáticos de SRAG em 2020", "dev_cal_limiares") is None
    assert validar_datas_texto_envelope("Notificações de dengue em 2021", "treino") is None
    assert validar_datas_texto_envelope("Boletim de dengue em 2026", "holdout_externo") is None
    assert validar_datas_texto_envelope("Casos de SRAG em janeiro de 2020", "dev_cal_limiares") is not None
    assert validar_datas_texto_envelope("Casos na SE 01 de 2020", "dev_cal_limiares") is not None
    assert validar_datas_texto_envelope("Notificações em 25/12/2020", "dev_cal_limiares") is not None
    assert validar_datas_texto_envelope("Notificações em 2023", "treino") is not None
    assert validar_datas_texto_envelope("Série de 2025", "reserva_confirmatoria") is not None


def test_regexes_barra_e_falsos_positivos_temporais() -> None:
    from dataset_analitico.tempo_canonico_v7 import (
        _RE_FAIXA_MESES,
        _RE_MES_ISOLADO,
        _RE_TRIM_SEM,
    )

    # Suporte a "/" antes do ano em mês isolado, faixa de meses e trimestres/semestres
    assert bool(_RE_MES_ISOLADO.search("notificações em maio/2024"))
    assert bool(_RE_MES_ISOLADO.search("maio / 2024"))
    assert bool(_RE_FAIXA_MESES.search("série de abril a junho/2023"))
    assert bool(_RE_FAIXA_MESES.search("abril a junho / 2023"))
    assert bool(_RE_TRIM_SEM.search("dados do 1º trimestre/2025"))
    assert bool(_RE_TRIM_SEM.search("1º trimestre / 2025"))
    assert bool(_RE_TRIM_SEM.search("2º semestre/2024"))

    # Validação sob envelopes disjuntos
    assert validar_datas_texto_envelope("Casos de dengue em maio/2024", "dev_calibracao") is None
    assert validar_datas_texto_envelope("Casos de dengue em maio/2024", "dev_interno") is not None
    assert validar_datas_texto_envelope("Casos de chikungunya de abril a junho/2022", "treino") is None
    assert validar_datas_texto_envelope("Casos de chikungunya de abril a junho/2022", "dev_calibracao") is not None
    assert validar_datas_texto_envelope("Notificações no 2º trimestre/2025", "reserva_confirmatoria") is None
    assert validar_datas_texto_envelope("Notificações no 2º trimestre/2025", "treino") is not None
