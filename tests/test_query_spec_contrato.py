import datetime as dt
import pytest
from pydantic import ValidationError

from epidemai.consulta import Escopo, Ordenacao
from epidemai.query_spec import (
    Cobertura,
    Condicao,
    Dimensao,
    IdadeExpressao,
    Medida,
    ProvenienciaIntencao,
    QuerySpec,
    Tempo,
)


def test_query_spec_valido_minimo():
    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        proveniencia_intencao=ProvenienciaIntencao(via="gramatica", termos_consumidos=["casos"]),
    )
    assert spec.contrato_versao == "1.0.0"
    assert spec.medida.tipo == "contagem"
    assert spec.dimensoes == []
    assert spec.filtros == []
    assert spec.escopo.agravo == "SRAG"
    assert spec.escopo.territorio == "Mossoró"
    assert spec.cobertura.denominador == "todos"
    assert spec.cobertura.tratar_ignorados == "excluir"


def test_query_spec_rejeita_campos_extras():
    with pytest.raises(ValidationError):
        QuerySpec(
            medida=Medida(tipo="contagem"),
            campo_invalido="qualquer",
            proveniencia_intencao=ProvenienciaIntencao(via="gramatica", termos_consumidos=[]),
        )


def test_idade_expressao_validacoes():
    idade = IdadeExpressao(operador="menor", valor=2, unidade="anos")
    assert idade.valor == 2
    assert idade.unidade == "anos"

    with pytest.raises(ValidationError):
        IdadeExpressao(operador="entre", valor=50, unidade="anos")  # requer valor_ate

    with pytest.raises(ValidationError):
        IdadeExpressao(operador="menor", valor=-1, unidade="anos")

    with pytest.raises(ValidationError):
        IdadeExpressao(operador="entre", valor=60, valor_ate=50, unidade="anos")

    valida = IdadeExpressao(operador="entre", valor=50, valor_ate=60, unidade="anos")
    assert valida.valor == 50
    assert valida.valor_ate == 60


def test_idade_expressao_valores_invalidos():
    with pytest.raises(ValidationError):
        IdadeExpressao(operador="invalido", valor=10, unidade="anos")

    with pytest.raises(ValidationError):
        IdadeExpressao(operador="exato", valor=10, unidade="seculos")

    with pytest.raises(ValidationError):
        IdadeExpressao(operador="entre", valor=10, valor_ate=-5, unidade="anos")


def test_medida_tipos_e_validacoes():
    for tipo_valido in [
        "contagem",
        "contagem_condicional",
        "razao",
        "media",
        "minimo",
        "maximo",
        "duracao_media",
    ]:
        m = Medida(tipo=tipo_valido)
        assert m.tipo == tipo_valido

    with pytest.raises(ValidationError):
        Medida(tipo="desconhecido")


def test_tempo_defaults_e_campos():
    t_padrao = Tempo()
    assert t_padrao.campo == "DT_SIN_PRI"
    assert t_padrao.granularidade is None
    assert t_padrao.de is None
    assert t_padrao.ate is None
    assert t_padrao.ultimos is None
    assert t_padrao.unidade_relativa is None

    t_custom = Tempo(
        campo="DT_NOTIFIC",
        granularidade="semana_epi",
        ultimos=4,
        unidade_relativa="semanas",
    )
    assert t_custom.campo == "DT_NOTIFIC"
    assert t_custom.ultimos == 4

    with pytest.raises(ValidationError):
        Tempo(campo="DATA_INVENTADA")


def test_cobertura_defaults():
    c = Cobertura()
    assert c.denominador == "todos"
    assert c.tratar_ignorados == "excluir"
    assert c.n_denominador is None

    with pytest.raises(ValidationError):
        Cobertura(denominador="invalido")

    with pytest.raises(ValidationError):
        Cobertura(tratar_ignorados="invalido")


def test_proveniencia_intencao_vias():
    for via in ["gramatica", "planner", "adaptador_legado"]:
        p = ProvenienciaIntencao(via=via)
        assert p.via == via
        assert p.termos_consumidos == []
        assert p.termos_nao_resolvidos == []
        assert p.confianca == 1.0

    with pytest.raises(ValidationError):
        ProvenienciaIntencao(via="magica")


def test_todos_modelos_rejeitam_campos_extras():
    with pytest.raises(ValidationError):
        Medida(tipo="contagem", campo_fantasma=123)

    with pytest.raises(ValidationError):
        Condicao(campo="CS_SEXO", operador="=", valor="M", extra_field=True)

    with pytest.raises(ValidationError):
        Dimensao(campo="ano_epi", granularidade="ano", extra="invalido")

    with pytest.raises(ValidationError):
        Tempo(campo="DT_SIN_PRI", granularidade="mes", bizarro="sim")

    with pytest.raises(ValidationError):
        Cobertura(denominador="todos", coluna_estranha="nao")

    with pytest.raises(ValidationError):
        ProvenienciaIntencao(via="gramatica", inventado="valor")

    with pytest.raises(ValidationError):
        IdadeExpressao(operador="exato", valor=10, unidade="anos", desconhecido="teste")


def test_query_spec_completo():
    spec = QuerySpec(
        contrato_versao="1.0.0",
        escopo=Escopo(agravo="SRAG", territorio="Mossoró", fonte="2A"),
        medida=Medida(
            tipo="razao",
            numerador=Condicao(campo="EVOLUCAO", operador="=", valor=2),
            denominador=Condicao(campo="EVOLUCAO", operador="em", valor=[1, 2]),
            unidade="percentual",
        ),
        dimensoes=[
            Dimensao(campo="bairro"),
            Dimensao(campo="ano_epi", granularidade="ano"),
        ],
        filtros=[
            Condicao(campo="CS_SEXO", operador="=", valor="F"),
            Condicao(campo="CLASSI_FIN", operador="=", valor=5),
        ],
        idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos"),
        tempo=Tempo(
            campo="DT_SIN_PRI",
            granularidade="mes",
            de=dt.date(2023, 1, 1),
            ate=dt.date(2023, 12, 31),
        ),
        ordenacao=Ordenacao(campo="valor", direcao="desc"),
        limite=10,
        cobertura=Cobertura(
            denominador="registros_com_campo_valido",
            tratar_ignorados="excluir",
            n_denominador=100,
        ),
        proveniencia_intencao=ProvenienciaIntencao(
            via="planner",
            termos_consumidos=["letalidade", "idosos", "bairro", "2023"],
            termos_nao_resolvidos=[],
            confianca=0.95,
        ),
    )

    dump = spec.model_dump()
    assert dump["contrato_versao"] == "1.0.0"
    assert dump["medida"]["tipo"] == "razao"
    assert dump["limite"] == 10
    assert len(dump["dimensoes"]) == 2

    restaurado = QuerySpec.model_validate(dump)
    assert restaurado == spec


def _spec(**kw):
    base = dict(medida=Medida(tipo="contagem"))
    base.update(kw)
    return QuerySpec(**base)


def test_bairro_com_typo_falha_fechado():
    with pytest.raises(ValidationError):
        _spec(filtros=[Condicao(campo="bairro", operador="em", valor=["CENTROO"])])


def test_bairro_rural_e_canonicalizado_no_modelo():
    s = _spec(filtros=[Condicao(campo="bairro", operador="=", valor="ZONA RURAL")])
    assert s.filtros[0].valor == "AREA RURAL DE MOSSORO"


def test_sexo_invalido_rejeitado():
    with pytest.raises(ValidationError):
        _spec(filtros=[Condicao(campo="sexo", operador="=", valor="X")])


def test_classi_fin_fora_do_dominio_rejeitado():
    with pytest.raises(ValidationError):
        _spec(filtros=[Condicao(campo="classi_fin", operador="em", valor=[9])])


def test_anos_e_periodo_sao_exclusivos():
    with pytest.raises(ValidationError):
        _spec(
            filtros=[Condicao(campo="ano_epi", operador="em", valor=[2023])],
            tempo=Tempo(
                de=__import__("datetime").date(2023, 1, 1),
                ate=__import__("datetime").date(2023, 12, 31),
            ),
        )


def test_limite_fora_da_faixa_rejeitado():
    with pytest.raises(ValidationError):
        _spec(limite=1001)


def test_dimensoes_duplicadas_rejeitadas():
    with pytest.raises(ValidationError):
        _spec(dimensoes=[Dimensao(campo="bairro"), Dimensao(campo="bairro")])


def test_ordenacao_fora_do_select_rejeitada():
    from epidemai.vocabulario import Ordenacao

    with pytest.raises(ValidationError):
        _spec(dimensoes=[Dimensao(campo="bairro")], ordenacao=Ordenacao(campo="sexo"))

