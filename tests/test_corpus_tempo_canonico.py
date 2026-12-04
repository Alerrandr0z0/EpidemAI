"""Testes do calendário CDC MMWR, envelopes temporais disjuntos e validador pós-LLM (ADR-007 v1.1.7)."""

from __future__ import annotations

from collections import Counter
from datetime import date
import random

import pytest

from dataset_analitico.corpus.tempo_canonico import (
    ENVELOPES_TEMPORAIS_POR_PAPEL,
    EnvelopeTemporalPapel,
    FORMATOS_PERIODO_CANONICO,
    Week,
    _render_dd_mm,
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
    from dataset_analitico.corpus.tempo_canonico import (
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


def test_calendario_mmwr_e_disjuncao_envelopes() -> None:
    assert semanas_no_ano_epidemiologico(2020) == 53
    assert semanas_no_ano_epidemiologico(2024) == 52
    assert semanas_no_ano_epidemiologico(2025) == 53
    assert Week(2020, 53).enddate() == date(2021, 1, 2)
    assert Week.fromdate(date(2021, 1, 2)) == Week(2020, 53)
    validar_disjuncao_envelopes_temporais(folga_min_dias=7)


def test_se_com_conectivo_e_e_formato_chat() -> None:
    assert validar_datas_texto_envelope("casos entre as SE 05 e 08 de 2024", "dev_interno") is None
    assert validar_datas_texto_envelope("SE 05 e a SE 08/2024 no Maranhão", "dev_interno") is None
    assert validar_datas_texto_envelope("dengue SE 05 a 08 2024", "dev_interno") is None
    assert validar_datas_texto_envelope("SE 10 2023", "treino") is None
    # SE fora do envelope continua bloqueada
    assert validar_datas_texto_envelope("SE 15 e 18 de 2024", "dev_interno") is not None
    assert validar_datas_texto_envelope("SE 08 e 05 de 2024", "dev_interno") is not None


def test_trimestres_semestres_grau_plural_faixas_e_abrev() -> None:
    assert validar_datas_texto_envelope("4° trimestre de 2023", "dev_interno") is None
    assert validar_datas_texto_envelope("4º tri/2023 e Q4/2023", "dev_interno") is None
    assert validar_datas_texto_envelope("1º e 2º trimestres de 2022", "treino") is None
    assert validar_datas_texto_envelope("Q1 a Q2 de 2022", "treino") is None
    assert validar_datas_texto_envelope("1º e 2º semestres de 2022", "treino") is None
    # Fora do envelope ou inválido
    assert validar_datas_texto_envelope("1º e 2º trimestres de 2023", "dev_interno") is not None
    assert validar_datas_texto_envelope("2º e 1º trimestres de 2022", "treino") is not None
    assert validar_datas_texto_envelope("1º e 3º semestres de 2022", "treino") is not None


def test_contexto_manual_2024_com_fronteira_de_oracao() -> None:
    # Títulos oficiais aceitos fora de 2024 quando permitir_ano_manual_2024=True
    assert validar_datas_texto_envelope(
        "Conforme o Guia de Vigilância em Saúde de 2024, qual o critério de confirmação?",
        "treino",
        permitir_ano_manual_2024=True,
    ) is None
    assert validar_datas_texto_envelope(
        "Segundo o manual do MS (2024), qual o fluxo de notificação?",
        "treino",
        permitir_ano_manual_2024=True,
    ) is None
    # Fronteira de oração impede que c0 documental anistie vazamento de 2024 em c1
    assert validar_datas_texto_envelope(
        "Segundo o Guia de Vigilância. Quantos casos ocorreram em 2024?",
        "treino",
        permitir_ano_manual_2024=True,
    ) is not None
    assert validar_datas_texto_envelope(
        "Conforme o Guia de Vigilância; levante os óbitos em 2024.",
        "treino",
        permitir_ano_manual_2024=True,
    ) is not None


def test_datas_por_extenso_nas_bordas_do_envelope() -> None:
    # dev_interno termina em 2024-03-23: março inteiro falharia, mas dias <= 23 passam
    assert validar_datas_texto_envelope("casos em 15 de março de 2024", "dev_interno") is None
    assert validar_datas_texto_envelope("de 1º a 15 de março de 2024", "dev_interno") is None
    assert validar_datas_texto_envelope("de 15 de fevereiro a 20 de março de 2024", "dev_interno") is None
    assert validar_datas_texto_envelope("em 10 de jul. de 2023", "dev_interno") is None
    # Dia 25/03/2024 ultrapassa 23/03/2024 -> bloqueado
    assert validar_datas_texto_envelope("casos em 25 de março de 2024", "dev_interno") is not None
    assert validar_datas_texto_envelope("de 1º a 28 de março de 2024", "dev_interno") is not None


def test_hifen_faixa_meses_e_formatos_chat() -> None:
    # Vazamento real junho-agosto em dev_interno (junho pertence a treino) agora é bloqueado
    assert validar_datas_texto_envelope("dengue junho-agosto de 2023", "dev_interno") is not None
    assert validar_datas_texto_envelope("dengue agosto-outubro de 2023", "dev_interno") is None
    # Abreviações e MM/AAAA / AAAA-MM
    assert validar_datas_texto_envelope("casos ago/2023 e out a dez/2023", "dev_interno") is None
    assert validar_datas_texto_envelope("óbitos em 08/2023 e 2023-09", "dev_interno") is None
    assert validar_datas_texto_envelope("óbitos em 05/2023", "dev_interno") is not None
    # Número de portaria não é confundido com abril/2024
    assert validar_datas_texto_envelope(
        "Conforme a Portaria nº 04/2024 do MS, qual o protocolo?",
        "treino",
        permitir_ano_manual_2024=True,
    ) is None


def test_anos_extras_permitidos_em_todos_os_formatos() -> None:
    exemplos_2028 = (
        "projeção de casos para 2028",
        "previsão para janeiro de 2028",
        "estimativa no 1º trimestre de 2028",
        "casos na SE 10 de 2028",
        "total até 31/12/2028",
        "previsão de 1º a 15 de março de 2028",
        "estimativa para 03/2028",
    )
    for txt in exemplos_2028:
        assert validar_datas_texto_envelope(txt, "treino", anos_extras_permitidos={2028}) is None, txt
    # Datas inválidas/invertidas continuam rejeitadas mesmo em ano extra
    assert validar_datas_texto_envelope("previsão até 31/02/2028", "treino", anos_extras_permitidos={2028}) is not None
    assert validar_datas_texto_envelope("SE 20 a 10 de 2028", "treino", anos_extras_permitidos={2028}) is not None


def test_fail_loud_papel_desconhecido_e_contagem_numerica() -> None:
    with pytest.raises(ValueError, match="papel desconhecido"):
        validar_datas_texto_envelope("dengue em 2023", "holdout_inexistente")
    with pytest.raises(ValueError, match="papel desconhecido"):
        validar_datas_texto_envelope("", "papel_invalido")

    # Contagem numérica não-temporal ignorada; ano temporal seguido de casos ainda é validado
    assert validar_datas_texto_envelope("A unidade registrou 2024 notificações no período.", "treino") is None
    assert validar_datas_texto_envelope("em 2024 casos de dengue aumentaram", "treino") is not None
    assert validar_datas_texto_envelope("2024 casos dengue", "treino") is not None


def test_ponderacao_trimestre_semestre_e_envelope_curto() -> None:
    rng = random.Random(42)
    amostras_dev = Counter(sortear_periodo_canonico("dev_interno", rng).formato for _ in range(1200))
    # Em dev_interno há só 1 trimestre válido -> peso reduzido (~6,25% vs ~18,75% dos demais)
    assert amostras_dev["trimestre_semestre"] < amostras_dev["se_faixa"] * 0.6

    # Envelope curto (< 7 dias) não dispara ValueError em _render_dd_mm
    env_curto = EnvelopeTemporalPapel("teste", date(2023, 8, 1), date(2023, 8, 4), date(2023, 8, 4))
    per = _render_dd_mm(env_curto, random.Random(7))
    assert env_curto.inicio <= per.inicio <= per.fim <= env_curto.fim
    # Todos os 6 papéis oficiais permanecem sorteáveis em todos os formatos
    for papel in ENVELOPES_TEMPORAIS_POR_PAPEL:
        p = sortear_periodo_canonico(papel, random.Random(1), formato="trimestre_semestre")
        assert validar_datas_texto_envelope(p.texto, papel) is None


def test_se_crase_e_inferir_inicio_periodo_texto() -> None:
    from datetime import date
    from dataset_analitico.corpus.tempo_canonico import inferir_inicio_periodo_texto

    assert validar_datas_texto_envelope("Notificações das SE 05 às 08 de 2024 em RO", "dev_interno") is None
    assert validar_datas_texto_envelope("Dados da SE 05 à SE 08 de 2024 em MA", "dev_interno") is None
    assert validar_datas_texto_envelope("Notificações das SE 05 às 08 de 2022", "dev_interno") is not None

    assert inferir_inicio_periodo_texto("entre as SE 05 e 08 de 2024") == date(2024, 1, 28)
    assert inferir_inicio_periodo_texto("SE 02 a 05 de 2021") == date(2021, 1, 10)
    assert inferir_inicio_periodo_texto("de 17/01/2024 a 15/02/2024") == date(2024, 1, 17)
    assert inferir_inicio_periodo_texto("2º trimestre de 2023") == date(2023, 4, 1)
    assert inferir_inicio_periodo_texto("2º semestre de 2022") == date(2022, 7, 1)
    assert inferir_inicio_periodo_texto("março de 2022") == date(2022, 3, 1)
    assert inferir_inicio_periodo_texto("agosto a novembro de 2023") == date(2023, 8, 1)
    assert inferir_inicio_periodo_texto("ao longo de 2021") == date(2021, 1, 1)
    assert inferir_inicio_periodo_texto("nos últimos 30 dias") is None
    assert inferir_inicio_periodo_texto("") is None


def test_2019_ncov_nao_dispara_vazamento_temporal() -> None:
    assert validar_datas_texto_envelope("Plano de Contingência Nacional para 2019-nCoV", "treino") is None
    assert validar_datas_texto_envelope("Casos de dengue em 2019", "treino") is not None
