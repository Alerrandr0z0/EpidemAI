"""Testes de caracterização das funções-núcleo puras do EpidemAI.

Congela o comportamento exato de entrada e saída de:
1. epidemai.cartao._extrair_filtros_aplicados
2. epidemai.estado_conversacional._contexto_de_spec
3. epidemai.analitico._montar_consulta_dict

Estas funções são puras (sem I/O, sem banco de dados) e estes testes servem
como rede de segurança estrita para refatorações estruturais subsequentes.
"""
from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

from epidemai.analitico import _montar_consulta_dict
from epidemai.campos_ativos import Filtros, Periodo
from epidemai.cartao import _extrair_filtros_aplicados
from epidemai.estado_conversacional import _contexto_de_spec
from epidemai.intencao import medida_de
from epidemai.query_spec import (
    Condicao,
    Dimensao,
    IdadeExpressao,
    Medida,
    QuerySpec,
    Tempo,
)
from epidemai.resolvedor import QuerySpecCompat, _DimensaoCompat, _FiltrosCompat
from epidemai.vocabulario import DimensaoID, MetricaID, Ordenacao


# ============================================================================
# 1. Caracterização de _extrair_filtros_aplicados
# ============================================================================
class TestExtrairFiltrosAplicados:
    """Congelamento de comportamento para _extrair_filtros_aplicados."""

    def test_consulta_falsy_ou_vazia_retorna_lista_vazia(self) -> None:
        assert _extrair_filtros_aplicados(None) == []
        assert _extrair_filtros_aplicados({}) == []
        assert _extrair_filtros_aplicados("") == []
        assert _extrair_filtros_aplicados(0) == []
        assert _extrair_filtros_aplicados([]) == []
        assert _extrair_filtros_aplicados({"filtros": None, "idade": None}) == []
        assert _extrair_filtros_aplicados({"filtros": {}, "idade": None}) == []

    def test_consulta_tipo_desconhecido_retorna_lista_vazia(self) -> None:
        assert _extrair_filtros_aplicados(123) == []
        assert _extrair_filtros_aplicados("consulta_invalida") == []
        assert _extrair_filtros_aplicados(object()) == []

    # 1.1 Bairros
    def test_bairros_dict_multiplos_e_unico(self) -> None:
        c1 = {"filtros": {"bairros": ["CENTRO", "AEROPORTO"]}}
        assert _extrair_filtros_aplicados(c1) == ["Bairro: CENTRO, AEROPORTO"]

        c2 = {"filtros": {"bairros": ["BOA VISTA"]}}
        assert _extrair_filtros_aplicados(c2) == ["Bairro: BOA VISTA"]

        c3 = {"filtros": {"bairros": []}}
        assert _extrair_filtros_aplicados(c3) == []

        c4 = {"filtros": {"bairros": None}}
        assert _extrair_filtros_aplicados(c4) == []

    def test_bairros_objeto_condicoes_e_deduplicacao(self) -> None:
        # Condicao com campo='bairro'
        spec1 = SimpleNamespace(
            filtros=[
                Condicao(campo="bairro", operador="=", valor="CENTRO"),
            ]
        )
        assert _extrair_filtros_aplicados(spec1) == ["Bairro: CENTRO"]

        # BAIRRO_REF case-insensitive e valor em lista
        spec2 = SimpleNamespace(
            filtros=[
                Condicao(campo="BAIRRO_REF", operador="em", valor=["CENTRO", "BOA VISTA"]),
            ]
        )
        assert _extrair_filtros_aplicados(spec2) == ["Bairro: CENTRO, BOA VISTA"]

        # Deduplicação preservando a ordem da primeira aparição
        spec3 = SimpleNamespace(
            filtros=[
                Condicao(campo="bairro", operador="=", valor="CENTRO"),
                Condicao(campo="bairro_ref", operador="=", valor="AEROPORTO"),
                Condicao(campo="BAIRRO", operador="=", valor="CENTRO"),
            ]
        )
        assert _extrair_filtros_aplicados(spec3) == ["Bairro: CENTRO, AEROPORTO"]

    def test_bairros_dict_com_lista_de_dicts(self) -> None:
        c = {
            "filtros": [
                {"campo": "bairro", "valor": "CENTRO"},
                {"campo": "bairro_ref", "valor": ["DOZE ANOS", "CENTRO"]},
            ]
        }
        assert _extrair_filtros_aplicados(c) == ["Bairro: CENTRO, DOZE ANOS"]

    def test_bairros_objeto_com_atributo_filtros_dict(self) -> None:
        obj = SimpleNamespace(filtros={"bairros": ["NOVA BETANIA"]})
        assert _extrair_filtros_aplicados(obj) == ["Bairro: NOVA BETANIA"]

    # 1.2 Sexo
    def test_sexo_dict_masculino_feminino_e_outros(self) -> None:
        assert _extrair_filtros_aplicados({"filtros": {"sexo": "M"}}) == ["Sexo: Masculino"]
        assert _extrair_filtros_aplicados({"filtros": {"sexo": "F"}}) == ["Sexo: Feminino"]
        # Qualquer valor diferente de "M" mapeia para Feminino conforme regra existente
        assert _extrair_filtros_aplicados({"filtros": {"sexo": "I"}}) == ["Sexo: Feminino"]

    def test_sexo_objeto_e_lista_condicoes(self) -> None:
        spec_m = SimpleNamespace(
            filtros=[Condicao(campo="SEXO", operador="=", valor="M")]
        )
        assert _extrair_filtros_aplicados(spec_m) == ["Sexo: Masculino"]

        spec_f = SimpleNamespace(
            filtros=[Condicao(campo="CS_SEXO", operador="=", valor="F")]
        )
        assert _extrair_filtros_aplicados(spec_f) == ["Sexo: Feminino"]

        dict_list = {"filtros": [{"campo": "cs_sexo", "valor": "M"}]}
        assert _extrair_filtros_aplicados(dict_list) == ["Sexo: Masculino"]

    # 1.3 Idade / Faixa etária
    def test_idade_objeto_expressao_todos_operadores(self) -> None:
        # exato com anos
        obj_exato = SimpleNamespace(
            filtros=[],
            idade=IdadeExpressao(operador="exato", valor=25, unidade="anos"),
        )
        assert _extrair_filtros_aplicados(obj_exato) == ["Idade: 25 anos"]

        # exato com meses
        obj_meses = SimpleNamespace(
            filtros=[],
            idade=IdadeExpressao(operador="exato", valor=6, unidade="meses"),
        )
        assert _extrair_filtros_aplicados(obj_meses) == ["Idade: 6 meses"]

        # entre
        obj_entre = SimpleNamespace(
            filtros=[],
            idade=IdadeExpressao(operador="entre", valor=10, valor_ate=19, unidade="anos"),
        )
        assert _extrair_filtros_aplicados(obj_entre) == ["Idade: 10 a 19 anos"]

        # menor de 2 anos -> faixa etária especial
        obj_menor_2 = SimpleNamespace(
            filtros=[],
            idade=IdadeExpressao(operador="menor", valor=2, unidade="anos"),
        )
        assert _extrair_filtros_aplicados(obj_menor_2) == ["Faixa etária: Menores de 2 anos"]

        # maior_igual 60 anos -> faixa etária especial idosos
        obj_idoso = SimpleNamespace(
            filtros=[],
            idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos"),
        )
        assert _extrair_filtros_aplicados(obj_idoso) == ["Faixa etária: Idosos (60+ anos)"]

        # maior_igual genérico
        obj_maior_igual = SimpleNamespace(
            filtros=[],
            idade=IdadeExpressao(operador="maior_igual", valor=18, unidade="anos"),
        )
        assert _extrair_filtros_aplicados(obj_maior_igual) == ["Idade: a partir de 18 anos"]

        # menor genérico
        obj_menor = SimpleNamespace(
            filtros=[],
            idade=IdadeExpressao(operador="menor", valor=15, unidade="anos"),
        )
        assert _extrair_filtros_aplicados(obj_menor) == ["Idade: menores de 15 anos"]

    def test_idade_dict_expressao_e_default_unidade(self) -> None:
        # dict com idade explícita e unidade ausente (assume "anos")
        c1 = {"idade": {"operador": "exato", "valor": 30}}
        assert _extrair_filtros_aplicados(c1) == ["Idade: 30 anos"]

        c2 = {"idade": {"operador": "entre", "valor": 20, "valor_ate": 30, "unidade": "anos"}}
        assert _extrair_filtros_aplicados(c2) == ["Idade: 20 a 30 anos"]

        c3 = {"idade": {"operador": "menor", "valor": 2}}
        assert _extrair_filtros_aplicados(c3) == ["Faixa etária: Menores de 2 anos"]

        c4 = {"idade": {"operador": "maior_igual", "valor": 60}}
        assert _extrair_filtros_aplicados(c4) == ["Faixa etária: Idosos (60+ anos)"]

    def test_idade_fallback_dict_filtros(self) -> None:
        # idade_anos no filtros dict
        c1 = {"filtros": {"idade_anos": 45}}
        assert _extrair_filtros_aplicados(c1) == ["Idade: 45 anos"]

        # idade_min e idade_max no filtros dict
        c2 = {"filtros": {"idade_min": 20, "idade_max": 40}}
        assert _extrair_filtros_aplicados(c2) == ["Idade: 20 a 40 anos"]

        # faixa_etaria menor_2 no filtros dict
        c3 = {"filtros": {"faixa_etaria": "menor_2"}}
        assert _extrair_filtros_aplicados(c3) == ["Faixa etária: Menores de 2 anos"]

        # faixa_etaria idoso_60_mais no filtros dict
        c4 = {"filtros": {"faixa_etaria": "idoso_60_mais"}}
        assert _extrair_filtros_aplicados(c4) == ["Faixa etária: Idosos (60+ anos)"]

    def test_idade_expressao_tem_prioridade_sobre_fallback_dict(self) -> None:
        c = {
            "idade": {"operador": "exato", "valor": 12, "unidade": "anos"},
            "filtros": {"idade_anos": 50},
        }
        assert _extrair_filtros_aplicados(c) == ["Idade: 12 anos"]

    # 1.4 Anos epidemiológicos
    def test_anos_epi_dict_e_ordenacao(self) -> None:
        c = {"filtros": {"anos_epi": [2024, 2021, 2023]}}
        assert _extrair_filtros_aplicados(c) == ["Ano: 2021, 2023, 2024"]

    def test_anos_epi_objeto_variantes_de_campo_e_deduplicacao(self) -> None:
        spec = SimpleNamespace(
            filtros=[
                {"campo": "ANO_EPI", "valor": 2022},
                {"campo": "_ANO_EPI", "valor": [2024, 2021]},
                {"campo": "ANOS_EPI", "valor": 2022},  # duplicata
                {"campo": "ANO_NOTIFICACAO", "valor": "2020"},
            ]
        )
        assert _extrair_filtros_aplicados(spec) == ["Ano: 2020, 2021, 2022, 2024"]

    # 1.5 Classificação final (Etiologia)
    def test_classi_fin_dict_mapeamento_nomes_e_ordenacao(self) -> None:
        # 1 -> Influenza, 5 -> COVID-19 (ordenados)
        c1 = {"filtros": {"classi_fin": [5, 1]}}
        assert _extrair_filtros_aplicados(c1) == ["Etiologia: Influenza, COVID-19"]

        # 2 -> Outros Vírus, 3 -> Outro Agente, 4 -> Não Especificada
        c2 = {"filtros": {"classi_fin": [4, 2, 3]}}
        assert _extrair_filtros_aplicados(c2) == [
            "Etiologia: Outros Vírus, Outro Agente, Não Especificada"
        ]

        # Código desconhecido / não mapeado cai no str(c)
        c3 = {"filtros": {"classi_fin": [99]}}
        assert _extrair_filtros_aplicados(c3) == ["Etiologia: 99"]

    def test_classi_fin_objeto_variantes_campo(self) -> None:
        spec = SimpleNamespace(
            filtros=[
                {"campo": "CLASSI_FIN", "valor": 1},
                {"campo": "CLASSIFICACAO", "valor": [5, 1]},
            ]
        )
        assert _extrair_filtros_aplicados(spec) == ["Etiologia: Influenza, COVID-19"]

    # 1.6 Gravidade
    def test_gravidade_dict_formata_maiusculo(self) -> None:
        c = {"filtros": {"gravidade": ["uti", "internacao", "ventilacao"]}}
        assert _extrair_filtros_aplicados(c) == ["Gravidade: UTI, INTERNACAO, VENTILACAO"]

    def test_gravidade_objeto_condicoes_e_ignora_valores_invalidos(self) -> None:
        spec = SimpleNamespace(
            filtros=[
                {"campo": "UTI", "valor": 1},
                {"campo": "HOSPITAL", "valor": 1},
                {"campo": "SUPORT_VEN", "valor": 1},
                {"campo": "UTI", "valor": 0},  # ignorado
                {"campo": "HOSPITAL", "valor": 2},  # ignorado
                {"campo": "UTI", "valor": 1},  # duplicata
            ]
        )
        assert _extrair_filtros_aplicados(spec) == ["Gravidade: UTI, INTERNACAO, VENTILACAO"]

    # 1.7 Combinação e ordem determinística de saída
    def test_combinacao_completa_mantem_ordem_canonico(self) -> None:
        consulta = {
            "filtros": {
                "bairros": ["CENTRO"],
                "sexo": "M",
                "idade_anos": 30,
                "anos_epi": [2023, 2024],
                "classi_fin": [1, 5],
                "gravidade": ["uti"],
            }
        }
        res = _extrair_filtros_aplicados(consulta)
        assert res == [
            "Bairro: CENTRO",
            "Sexo: Masculino",
            "Idade: 30 anos",
            "Ano: 2023, 2024",
            "Etiologia: Influenza, COVID-19",
            "Gravidade: UTI",
        ]


# ============================================================================
# 2. Caracterização de _contexto_de_spec
# ============================================================================
class TestContextoDeSpec:
    """Congelamento de comportamento para _contexto_de_spec."""

    # 2.1 Fast path com _FiltrosCompat
    def test_fast_path_filtros_compat_preserva_f_com_deep_copy(self) -> None:
        f_original = Filtros(
            bairros=["CENTRO"],
            sexo="M",
            anos_epi=[2023],
            classi_fin=[5],
            gravidade=["uti"],
            idade_anos=30,
            periodo=Periodo(
                de=dt.date(2023, 1, 1), ate=dt.date(2023, 12, 31), base="sintomas"
            ),
        )
        fc = _FiltrosCompat([], f_original)
        spec = QuerySpecCompat.model_construct(
            medida=Medida(tipo="contagem"),
            dimensoes=[],
            filtros=fc,
            idade=None,
            tempo=None,
        )
        spec._metrica = MetricaID.CASOS_NOTIFICADOS

        ctx = _contexto_de_spec(spec)

        assert ctx.filtros == f_original
        assert ctx.filtros is not f_original  # deep copy
        # Mutação no contexto não altera o original
        ctx.filtros.bairros.append("AEROPORTO")
        assert "AEROPORTO" not in f_original.bairros

    # 2.2 Extração de condições na ausência de _f (caminho manual)
    def test_extracao_condicoes_bairros(self) -> None:
        # Operador "="
        spec1 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="bairro", operador="=", valor="CENTRO")],
        )
        assert _contexto_de_spec(spec1).filtros.bairros == ["CENTRO"]

        # Operador "==" e campo "bairro_ref" (usando model_construct para validar ramo "==")
        spec2 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao.model_construct(
                    campo="bairro_ref", operador="==", valor="AEROPORTO"
                )
            ],
        )
        assert _contexto_de_spec(spec2).filtros.bairros == ["AEROPORTO"]

        # Operador "em" com lista
        spec3 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(
                    campo="bairro", operador="em", valor=["CENTRO", "BOA VISTA"]
                )
            ],
        )
        assert _contexto_de_spec(spec3).filtros.bairros == ["CENTRO", "BOA VISTA"]

    def test_extracao_condicoes_sexo(self) -> None:
        spec_m = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="sexo", operador="=", valor="m")],
        )
        assert _contexto_de_spec(spec_m).filtros.sexo == "M"

        spec_f = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao.model_construct(
                    campo="sexo", operador="==", valor="F"
                )
            ],
        )
        assert _contexto_de_spec(spec_f).filtros.sexo == "F"

    def test_extracao_condicoes_anos_epi(self) -> None:
        spec1 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="ano_epi", operador="=", valor=2024)],
        )
        assert _contexto_de_spec(spec1).filtros.anos_epi == [2024]

        spec2 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao.model_construct(
                    campo="ano_epi", operador="==", valor="2023"
                )
            ],
        )
        assert _contexto_de_spec(spec2).filtros.anos_epi == [2023]

        spec3 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="ano_epi", operador="em", valor=[2021, 2022])],
        )
        assert _contexto_de_spec(spec3).filtros.anos_epi == [2021, 2022]

    def test_extracao_condicoes_classi_fin(self) -> None:
        spec1 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="classi_fin", operador="=", valor=1)],
        )
        assert _contexto_de_spec(spec1).filtros.classi_fin == [1]

        spec2 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao.model_construct(
                    campo="classificacao", operador="==", valor=5
                )
            ],
        )
        assert _contexto_de_spec(spec2).filtros.classi_fin == [5]

        spec3 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="classi_fin", operador="em", valor=[1, 5])],
        )
        assert _contexto_de_spec(spec3).filtros.classi_fin == [1, 5]

    def test_extracao_condicoes_gravidade_e_deduplicacao(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(campo="UTI", operador="=", valor=1),
                Condicao(campo="HOSPITAL", operador="=", valor=1),
                Condicao(campo="SUPORT_VEN", operador="=", valor=1),
                Condicao(campo="UTI", operador="=", valor=1),  # duplicata
                Condicao(campo="UTI", operador="=", valor=0),  # ignorado
                Condicao(campo="HOSPITAL", operador="=", valor=0),  # ignorado
            ],
        )
        assert _contexto_de_spec(spec).filtros.gravidade == [
            "uti",
            "internacao",
            "ventilacao",
        ]

    # 2.3 Mapeamento de idade
    def test_mapeamento_idade_todos_ramos(self) -> None:
        # menor 2 anos -> faixa_etaria="menor_2"
        s1 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="menor", valor=2, unidade="anos"),
        )
        ctx1 = _contexto_de_spec(s1)
        assert ctx1.filtros.faixa_etaria == "menor_2"
        assert ctx1.filtros.idade_anos is None

        # maior_igual 60 anos -> faixa_etaria="idoso_60_mais"
        s2 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos"),
        )
        ctx2 = _contexto_de_spec(s2)
        assert ctx2.filtros.faixa_etaria == "idoso_60_mais"

        # exato
        s3 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="exato", valor=25, unidade="anos"),
        )
        ctx3 = _contexto_de_spec(s3)
        assert ctx3.filtros.idade_anos == 25
        assert ctx3.filtros.faixa_etaria is None

        # entre
        s4 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="entre", valor=18, valor_ate=59, unidade="anos"),
        )
        ctx4 = _contexto_de_spec(s4)
        assert ctx4.filtros.idade_min == 18
        assert ctx4.filtros.idade_max == 59

        # maior_igual generico
        s5 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="maior_igual", valor=18, unidade="anos"),
        )
        assert _contexto_de_spec(s5).filtros.idade_min == 18

        # menor_igual
        s6 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="menor_igual", valor=17, unidade="anos"),
        )
        assert _contexto_de_spec(s6).filtros.idade_max == 17

        # maior (converte para valor + 1)
        s7 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="maior", valor=20, unidade="anos"),
        )
        assert _contexto_de_spec(s7).filtros.idade_min == 21

        # menor (converte para valor - 1 quando val != 2)
        s8 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="menor", valor=15, unidade="anos"),
        )
        assert _contexto_de_spec(s8).filtros.idade_max == 14

        # idade None
        s9 = QuerySpec(medida=Medida(tipo="contagem"), idade=None)
        ctx9 = _contexto_de_spec(s9)
        assert ctx9.filtros.idade_anos is None
        assert ctx9.filtros.idade_min is None
        assert ctx9.filtros.idade_max is None
        assert ctx9.filtros.faixa_etaria is None

    # 2.4 Mapeamento de tempo para Periodo
    def test_mapeamento_tempo_base_sintomas_e_notificacao(self) -> None:
        # DT_SIN_PRI -> base='sintomas'
        s1 = QuerySpec(
            medida=Medida(tipo="contagem"),
            tempo=Tempo(campo="DT_SIN_PRI", de=dt.date(2024, 1, 1), ate=dt.date(2024, 6, 30)),
        )
        p1 = _contexto_de_spec(s1).filtros.periodo
        assert p1 is not None
        assert p1.base == "sintomas"
        assert p1.de == dt.date(2024, 1, 1)
        assert p1.ate == dt.date(2024, 6, 30)

        # DT_NOTIFIC -> base='notificacao'
        s2 = QuerySpec(
            medida=Medida(tipo="contagem"),
            tempo=Tempo(campo="DT_NOTIFIC", de=dt.date(2024, 1, 1), ate=dt.date(2024, 6, 30)),
        )
        p2 = _contexto_de_spec(s2).filtros.periodo
        assert p2 is not None
        assert p2.base == "notificacao"

        # Tempo parcial (somente de ou somente ate) resulta em periodo None
        s3 = QuerySpec(
            medida=Medida(tipo="contagem"),
            tempo=Tempo(campo="DT_SIN_PRI", de=dt.date(2024, 1, 1), ate=None),
        )
        assert _contexto_de_spec(s3).filtros.periodo is None

        # Sem tempo
        s4 = QuerySpec(medida=Medida(tipo="contagem"), tempo=None)
        assert _contexto_de_spec(s4).filtros.periodo is None

    # 2.5 Resolução de métrica
    def test_resolucao_metrica_privada_e_medida_fallback(self) -> None:
        # 1. spec._metrica presente
        s1 = QuerySpecCompat.model_construct(
            medida=Medida(tipo="contagem"),
            dimensoes=[],
            filtros=[],
        )
        s1._metrica = MetricaID.TAXA_UTI_HOSPITALIZADOS
        assert _contexto_de_spec(s1).metrica == MetricaID.TAXA_UTI_HOSPITALIZADOS

        # 2. spec.metrica presente em objeto customizado
        s2 = SimpleNamespace(
            medida=Medida(tipo="contagem"),
            filtros=[],
            dimensoes=[],
            idade=None,
            tempo=None,
            ordenacao=None,
            limite=None,
            metrica=MetricaID.OBITOS_TOTAIS,
        )
        assert _contexto_de_spec(s2).metrica == MetricaID.OBITOS_TOTAIS  # type: ignore[arg-type]

        # 3. Fallback via _metrica_de_medida(spec.medida)
        s3 = QuerySpec(medida=medida_de(MetricaID.LETALIDADE_ENCERRADOS))
        assert _contexto_de_spec(s3).metrica == MetricaID.LETALIDADE_ENCERRADOS

        # 4. Medida desconhecida cai no default MetricaID.CASOS_NOTIFICADOS
        s4 = QuerySpec(medida=Medida(tipo="contagem"))
        assert _contexto_de_spec(s4).metrica == MetricaID.CASOS_NOTIFICADOS

    # 2.6 Normalização de dimensões
    def test_normalizacao_dimensoes_e_descarte_de_invalidas(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            dimensoes=[
                Dimensao(campo="ano_epi"),
                Dimensao(campo="bairro"),
            ],
        )
        ctx = _contexto_de_spec(spec)
        assert ctx.dimensoes == [DimensaoID.ANO_EPI, DimensaoID.BAIRRO]

        # DimensaoID passado diretamente
        spec_direto = SimpleNamespace(
            medida=Medida(tipo="contagem"),
            filtros=[],
            dimensoes=[DimensaoID.SEXO, DimensaoID.CLASSI_FIN],
            idade=None,
            tempo=None,
            ordenacao=None,
            limite=None,
        )
        ctx_direto = _contexto_de_spec(spec_direto)  # type: ignore[arg-type]
        assert ctx_direto.dimensoes == [DimensaoID.SEXO, DimensaoID.CLASSI_FIN]

        # Dimensão inválida ignorada silenciosamente
        spec_invalido = SimpleNamespace(
            medida=Medida(tipo="contagem"),
            filtros=[],
            dimensoes=[Dimensao(campo="ano_epi"), Dimensao(campo="campo_inexistente")],
            idade=None,
            tempo=None,
            ordenacao=None,
            limite=None,
        )
        ctx_invalido = _contexto_de_spec(spec_invalido)  # type: ignore[arg-type]
        assert ctx_invalido.dimensoes == [DimensaoID.ANO_EPI]

    # 2.7 Ordenação e limite
    def test_ordenacao_e_limite_preservados(self) -> None:
        ord_obj = Ordenacao(campo="valor", direcao="asc")
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            ordenacao=ord_obj,
            limite=20,
        )
        ctx = _contexto_de_spec(spec)
        assert ctx.ordenacao == ord_obj
        assert ctx.limite == 20


# ============================================================================
# 3. Caracterização de _montar_consulta_dict
# ============================================================================
class TestMontarConsultaDict:
    """Congelamento de comportamento para _montar_consulta_dict."""

    def test_dict_canonico_estrutura_e_chaves_padrao(self) -> None:
        spec = QuerySpec(medida=Medida(tipo="contagem"))
        d = _montar_consulta_dict(spec)

        assert isinstance(d, dict)
        assert "filtros" in d
        assert "dimensoes" in d
        assert "idade" in d
        assert "tempo" in d
        assert "medida" in d
        assert "escopo" in d
        assert "cobertura" in d

        # Chaves canônicas de filtros inicializadas
        f = d["filtros"]
        assert f["bairros"] == []
        assert f["sexo"] is None
        assert f["idade_anos"] is None
        assert f["idade_min"] is None
        assert f["idade_max"] is None
        assert f["faixa_etaria"] is None
        assert f["anos_epi"] == []
        assert f["classi_fin"] == []
        assert f["gravidade"] == []
        assert f["periodo"] is None

        assert d["dimensoes"] == []
        assert d["idade"] is None
        assert d["tempo"] is None

    # 3.1 Extração de filtros de condições
    def test_filtros_bairros_deduplicacao(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(campo="bairro", operador="=", valor="CENTRO"),
                Condicao(campo="bairro_ref", operador="em", valor=["AEROPORTO", "CENTRO"]),
            ],
        )
        d = _montar_consulta_dict(spec)
        assert d["filtros"]["bairros"] == ["CENTRO", "AEROPORTO"]

    def test_filtros_sexo(self) -> None:
        spec_m = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="sexo", operador="=", valor="M")],
        )
        assert _montar_consulta_dict(spec_m)["filtros"]["sexo"] == "M"

        spec_f = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="CS_SEXO", operador="=", valor="F")],
        )
        assert _montar_consulta_dict(spec_f)["filtros"]["sexo"] == "F"

    def test_filtros_anos_epi_ordenados_e_deduplicados(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(campo="ano_epi", operador="=", valor=2024),
                Condicao(campo="ano_epi", operador="em", valor=[2022, 2024, 2020]),
            ],
        )
        d = _montar_consulta_dict(spec)
        assert d["filtros"]["anos_epi"] == [2020, 2022, 2024]

    def test_filtros_classi_fin_ordenados_e_deduplicados(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(campo="classi_fin", operador="=", valor=5),
                Condicao(campo="classi_fin", operador="em", valor=[1, 5]),
            ],
        )
        d = _montar_consulta_dict(spec)
        assert d["filtros"]["classi_fin"] == [1, 5]

    def test_filtros_gravidade_todos_e_deduplicacao(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(campo="UTI", operador="=", valor=1),
                Condicao(campo="HOSPITAL", operador="=", valor=1),
                Condicao(campo="SUPORT_VEN", operador="=", valor=1),
                Condicao(campo="UTI", operador="=", valor=1),  # duplicata
                Condicao(campo="UTI", operador="=", valor=0),  # ignorado
                Condicao(campo="HOSPITAL", operador="=", valor=0),  # ignorado
            ],
        )
        d = _montar_consulta_dict(spec)
        assert d["filtros"]["gravidade"] == ["uti", "internacao", "ventilacao"]

    # 3.2 Idade nos filtros e no dict
    def test_idade_todos_operadores_e_serializacao(self) -> None:
        # exato
        s1 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="exato", valor=30, unidade="anos"),
        )
        d1 = _montar_consulta_dict(s1)
        assert d1["filtros"]["idade_anos"] == 30
        assert d1["idade"]["operador"] == "exato"
        assert d1["idade"]["valor"] == 30

        # entre
        s2 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="entre", valor=10, valor_ate=20, unidade="anos"),
        )
        d2 = _montar_consulta_dict(s2)
        assert d2["filtros"]["idade_min"] == 10
        assert d2["filtros"]["idade_max"] == 20

        # menor 2 -> menor_2
        s3 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="menor", valor=2, unidade="anos"),
        )
        assert _montar_consulta_dict(s3)["filtros"]["faixa_etaria"] == "menor_2"

        # maior_igual 60 -> idoso_60_mais
        s4 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="maior_igual", valor=60, unidade="anos"),
        )
        assert _montar_consulta_dict(s4)["filtros"]["faixa_etaria"] == "idoso_60_mais"

        # maior_igual generico
        s5 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="maior_igual", valor=18, unidade="anos"),
        )
        assert _montar_consulta_dict(s5)["filtros"]["idade_min"] == 18

        # maior (valor + 1)
        s6 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="maior", valor=20, unidade="anos"),
        )
        assert _montar_consulta_dict(s6)["filtros"]["idade_min"] == 21

        # menor_igual
        s7 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="menor_igual", valor=17, unidade="anos"),
        )
        assert _montar_consulta_dict(s7)["filtros"]["idade_max"] == 17

        # menor generico (valor - 1)
        s8 = QuerySpec(
            medida=Medida(tipo="contagem"),
            idade=IdadeExpressao(operador="menor", valor=15, unidade="anos"),
        )
        assert _montar_consulta_dict(s8)["filtros"]["idade_max"] == 14

    # 3.3 Tempo nos filtros e no dict
    def test_tempo_periodo_e_serializacao(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            tempo=Tempo(campo="DT_SIN_PRI", de=dt.date(2024, 1, 1), ate=dt.date(2024, 6, 30)),
        )
        d = _montar_consulta_dict(spec)
        assert d["filtros"]["periodo"] == {
            "de": dt.date(2024, 1, 1),
            "ate": dt.date(2024, 6, 30),
            "base": "sintomas",
        }
        assert d["tempo"]["campo"] == "DT_SIN_PRI"
        assert d["tempo"]["de"] == "2024-01-01"
        assert d["tempo"]["ate"] == "2024-06-30"

        # Notificacao
        spec_notif = QuerySpec(
            medida=Medida(tipo="contagem"),
            tempo=Tempo(campo="DT_NOTIFIC", de=dt.date(2024, 1, 1), ate=dt.date(2024, 6, 30)),
        )
        assert _montar_consulta_dict(spec_notif)["filtros"]["periodo"]["base"] == "notificacao"

    # 3.4 Dimensões em lista simples de campos
    def test_dimensoes_serializadas_como_lista_de_strings(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            dimensoes=[
                Dimensao(campo="ano_epi", granularidade="ano"),
                Dimensao(campo="bairro"),
            ],
        )
        d = _montar_consulta_dict(spec)
        assert d["dimensoes"] == ["ano_epi", "bairro"]

    # 3.5 Compatibilidade com _FiltrosCompat
    def test_compatibilidade_filtros_compat(self) -> None:
        condicoes = [
            Condicao(campo="bairro", operador="=", valor="CENTRO"),
            Condicao(campo="ano_epi", operador="=", valor=2023),
            Condicao(campo="classi_fin", operador="=", valor=1),
            Condicao(campo="UTI", operador="=", valor=1),
        ]
        f = Filtros(bairros=["CENTRO"], anos_epi=[2023], classi_fin=[1], gravidade=["uti"])
        fc = _FiltrosCompat(condicoes, f)

        spec = QuerySpecCompat.model_construct(
            medida=Medida(tipo="contagem"),
            dimensoes=[_DimensaoCompat(campo="bairro")],
            filtros=fc,
            idade=None,
            tempo=None,
        )
        d = _montar_consulta_dict(spec)

        assert d["filtros"]["bairros"] == ["CENTRO"]
        assert d["filtros"]["anos_epi"] == [2023]
        assert d["filtros"]["classi_fin"] == [1]
        assert d["filtros"]["gravidade"] == ["uti"]
        assert d["dimensoes"] == ["bairro"]
