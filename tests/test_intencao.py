"""Testes da camada de campos ativos e ponte de intenção."""
from __future__ import annotations

import datetime as dt
import pytest

from epidemai.campos_ativos import Filtros, Periodo
from epidemai.intencao import medida_de, spec_de_campos_ativos
from epidemai.vocabulario import DimensaoID, MetricaID, Ordenacao
from epidemai.query_spec import QuerySpec


def test_medida_de_casos_confirmados_filtra_classi_fin():
    m = medida_de(MetricaID.CASOS_CONFIRMADOS)
    assert m.tipo == "contagem_condicional"
    assert m.condicao.campo == "CLASSI_FIN" and m.condicao.valor == [1, 5]


def test_espec_materializa_filtros_e_tempo():
    f = Filtros(
        bairros=["CENTRO"],
        sexo="F",
        idade_min=18,
        idade_max=59,
        periodo=Periodo(
            de=dt.date(2023, 1, 1),
            ate=dt.date(2023, 12, 31),
        ),
    )
    spec = spec_de_campos_ativos(f, MetricaID.CASOS_NOTIFICADOS, [DimensaoID.BAIRRO], None, None)
    assert isinstance(spec, QuerySpec)
    assert spec.idade.operador == "entre" and spec.idade.valor == 18
    assert spec.tempo.de.isoformat() == "2023-01-01"
    assert [d.campo for d in spec.dimensoes] == ["bairro"]
    assert any(c.campo == "sexo" and c.valor == "F" for c in spec.filtros)
    assert spec.proveniencia_intencao.via == "gramatica"


def test_medida_de_todas_as_metricas():
    for metrica in MetricaID:
        medida = medida_de(metrica)
        assert medida.tipo in {"contagem", "contagem_condicional", "razao"}


def test_spec_de_campos_ativos_completo():
    f = Filtros(
        anos_epi=[2023],
        classi_fin=[1, 5],
        gravidade=["uti", "internacao", "ventilacao"],
        sexo="M",
        idade_anos=30,
    )
    ordenacao = Ordenacao(campo="bairro", direcao="asc")
    spec = spec_de_campos_ativos(
        f,
        MetricaID.OBITOS_TOTAIS,
        [DimensaoID.BAIRRO, DimensaoID.ANO_EPI],
        ordenacao,
        10,
    )
    assert spec.medida.condicao.campo == "EVOLUCAO"
    assert spec.medida.condicao.valor == 2
    assert spec.ordenacao == ordenacao
    assert spec.limite == 10
    campos_filtros = {c.campo for c in spec.filtros}
    assert {"ano_epi", "classi_fin", "UTI", "HOSPITAL", "SUPORT_VEN", "sexo"}.issubset(campos_filtros)
    assert spec.idade.operador == "exato"
    assert spec.idade.valor == 30


def test_spec_de_campos_ativos_faixa_etaria_e_periodo_notificacao():
    f_menor = Filtros(faixa_etaria="menor_2")
    spec_menor = spec_de_campos_ativos(f_menor, MetricaID.CASOS_NOTIFICADOS, [])
    assert spec_menor.idade.operador == "menor"
    assert spec_menor.idade.valor == 2

    f_idoso = Filtros(faixa_etaria="idoso_60_mais")
    spec_idoso = spec_de_campos_ativos(f_idoso, MetricaID.CASOS_NOTIFICADOS, [])
    assert spec_idoso.idade.operador == "maior_igual"
    assert spec_idoso.idade.valor == 60

    f_periodo_notif = Filtros(
        periodo=Periodo(
            de=dt.date(2023, 1, 1),
            ate=dt.date(2023, 1, 31),
            base="notificacao",
        )
    )
    spec_notif = spec_de_campos_ativos(f_periodo_notif, MetricaID.CASOS_NOTIFICADOS, [])
    assert spec_notif.tempo.campo == "DT_NOTIFIC"
