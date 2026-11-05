"""Testes de caracterização das funções-núcleo com I/O do EpidemAI.

Congela o comportamento exato de entrada e saída de:
1. epidemai.executor_generico.executar_query_spec_local
2. epidemai.claims_guard.construir_fact_pack
3. epidemai.roteador.avaliar_requisicao

Estas funções possuem I/O (SQLite local, proveniência ou orquestração complexa de regras).
Estes testes servem como rede de segurança estrita para as refatorações estruturais da Fase 2A.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from epidemai.claims_guard import ClaimTipada, FactPack, construir_fact_pack
from epidemai.config import settings
from epidemai.executor_generico import executar_query_spec_local
from epidemai.query_spec import (
    Condicao,
    Dimensao,
    IdadeExpressao,
    Medida,
    QuerySpec,
    Tempo,
)
from epidemai.roteador import RotaIntencao, avaliar_requisicao

DB_PATH = settings.srag_db
SRAG_DB_EXISTS = Path(DB_PATH).exists()


# ============================================================================
# 1. Caracterização de executar_query_spec_local
# ============================================================================
class TestExecutarQuerySpecLocal:
    """Congelamento de comportamento para executar_query_spec_local."""

    @pytest.mark.skipif(not SRAG_DB_EXISTS, reason="Banco SRAG local não encontrado")
    def test_consulta_escalar_simples_total_casos(self) -> None:
        spec = QuerySpec(medida=Medida(tipo="contagem"))
        res = executar_query_spec_local(spec, DB_PATH)

        assert res["valor"] == 2445
        assert res["selo"] in ("DADO", "DADO_PARCIAL")
        assert res["motivo"] is None
        assert res["metadados"]["snapshot_registros"] == 2445
        assert res["metrica"]["id"] == "casos_notificados"
        assert res["metrica"]["tipo"] == "contagem"

        assert res["numerador"] == {"rotulo": "casos notificados", "valor": 2445}
        assert res["denominador"] is None
        assert res["serie"] is None

        assert res["cobertura"]["denominador"] == "todos"
        assert res["cobertura"]["n_denominador"] == 2445
        assert res["cobertura"]["percentual_completude"] == 100.0

    @pytest.mark.skipif(not SRAG_DB_EXISTS, reason="Banco SRAG local não encontrado")
    def test_consulta_com_agrupamento_serie_temporal_por_ano(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            dimensoes=[Dimensao(campo="ano_epi")],
        )
        res = executar_query_spec_local(spec, DB_PATH)

        assert res["serie"] is not None
        serie = res["serie"]
        assert len(serie) == 6

        anos_esperados = [2020, 2021, 2022, 2023, 2024, 2025]
        assert [item["ano_epi"] for item in serie] == anos_esperados

        for item in serie:
            assert "ano_epi" in item
            assert "valor" in item
            assert "numerador" in item
            assert "denominador" in item
            assert item["numerador"] == item["valor"]
            assert item["denominador"] is None

        total_serie = sum(item["valor"] for item in serie)
        assert total_serie == 2445
        assert res["cobertura"]["n_denominador"] == 2445
        assert res["cobertura"]["percentual_completude"] == 100.0
        assert res["selo"] in ("DADO", "DADO_PARCIAL")

    @pytest.mark.skipif(not SRAG_DB_EXISTS, reason="Banco SRAG local não encontrado")
    def test_consulta_territorial_k_anonimato_serie_supressao(self) -> None:
        # Consulta bairros em 2024 (onde há bairros com < 5 casos)
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            dimensoes=[Dimensao(campo="bairro")],
            filtros=[Condicao(campo="ano_epi", operador="=", valor=2024)],
        )

        # 1. Com suprimir_territorial=True: todas as células mantidas têm valor >= 5
        res_com = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=True)
        assert res_com["serie"] is not None
        assert len(res_com["serie"]) > 0
        for item in res_com["serie"]:
            assert item["valor"] >= 5
        assert any(a["codigo"] == "supressao_territorial" for a in res_com["avisos"])

        # 2. Com suprimir_territorial=False: células com < 5 são preservadas com aviso celula_pequena
        res_sem = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=False)
        assert res_sem["serie"] is not None
        valores_menores_5 = [i["valor"] for i in res_sem["serie"] if 0 < i["valor"] < 5]
        assert len(valores_menores_5) > 0
        assert any(a["codigo"] == "celula_pequena" for a in res_sem["avisos"])

    @pytest.mark.skipif(not SRAG_DB_EXISTS, reason="Banco SRAG local não encontrado")
    def test_consulta_territorial_k_anonimato_escalar_supressao(self) -> None:
        # Homem 18 anos em ALTO DO SUMARE (exatamente 1 caso no snapshot)
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(campo="BAIRRO_REF", operador="=", valor="ALTO DO SUMARE"),
                Condicao(campo="CS_SEXO", operador="=", valor="M"),
                Condicao(campo="NU_IDADE_N", operador="=", valor=18),
            ],
        )

        # Com supressão territorial: resultado mascarado com SEM_RESPOSTA
        res_com = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=True)
        assert res_com["valor"] is None
        assert res_com["numerador"]["valor"] is None
        assert res_com["selo"] == "SEM_RESPOSTA"
        assert res_com["motivo"] == "supressao_territorial"
        assert any(a["codigo"] == "supressao_territorial" for a in res_com["avisos"])

        # Sem supressão territorial: valor retornado mas com aviso celula_pequena
        res_sem = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=False)
        assert res_sem["valor"] == 1
        assert res_sem["numerador"]["valor"] == 1
        assert any(a["codigo"] == "celula_pequena" for a in res_sem["avisos"])

    @pytest.mark.skipif(not SRAG_DB_EXISTS, reason="Banco SRAG local não encontrado")
    def test_consulta_territorial_k_anonimato_supressao_total_serie(self) -> None:
        # Apenas bairros com < 5 casos em 2025 -> todas as células são suprimidas
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            dimensoes=[Dimensao(campo="bairro")],
            filtros=[
                Condicao(campo="ano_epi", operador="=", valor=2025),
                Condicao(campo="bairro", operador="em", valor=["ABOLICOES", "ALTO DA BELA VISTA"]),
            ],
        )
        res = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=True)
        assert res["selo"] == "SEM_RESPOSTA"
        assert res["motivo"] == "supressao_territorial"
        assert res["serie"] == []
        assert any(a["codigo"] == "supressao_territorial" for a in res["avisos"])

    @pytest.mark.skipif(not SRAG_DB_EXISTS, reason="Banco SRAG local não encontrado")
    def test_consulta_ano_fora_do_snapshot_early_exit_seguro(self) -> None:
        # Ano 2019 (< 2020)
        spec_2019 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="ano_epi", operador="=", valor=2019)],
        )
        res_2019 = executar_query_spec_local(spec_2019, DB_PATH)
        assert res_2019["valor"] is None
        assert res_2019["selo"] == "SEM_RESPOSTA"
        assert res_2019["motivo"] == "ano_fora_do_snapshot"
        assert any(a["codigo"] == "ano_fora_do_snapshot" for a in res_2019["avisos"])

        # Ano 2027 (> 2026)
        spec_2027 = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[Condicao(campo="ano_epi", operador="=", valor=2027)],
        )
        res_2027 = executar_query_spec_local(spec_2027, DB_PATH)
        assert res_2027["valor"] is None
        assert res_2027["selo"] == "SEM_RESPOSTA"
        assert res_2027["motivo"] == "ano_fora_do_snapshot"
        assert any(a["codigo"] == "ano_fora_do_snapshot" for a in res_2027["avisos"])

        # Ano fora do snapshot com dimensão agregada (garante série vazia)
        spec_dim = QuerySpec(
            medida=Medida(tipo="contagem"),
            dimensoes=[Dimensao(campo="ano_epi")],
            filtros=[Condicao(campo="ano_epi", operador="=", valor=2019)],
        )
        res_dim = executar_query_spec_local(spec_dim, DB_PATH)
        assert res_dim["valor"] is None
        assert res_dim["selo"] == "SEM_RESPOSTA"
        assert res_dim["motivo"] == "ano_fora_do_snapshot"
        assert res_dim["serie"] == []
        assert any(a["codigo"] == "ano_fora_do_snapshot" for a in res_dim["avisos"])

        # Intervalo de datas fora do snapshot via Tempo
        spec_tempo = QuerySpec(
            medida=Medida(tipo="contagem"),
            tempo=Tempo(de=dt.date(2018, 1, 1), ate=dt.date(2018, 12, 31)),
        )
        res_tempo = executar_query_spec_local(spec_tempo, DB_PATH)
        assert res_tempo["valor"] is None
        assert res_tempo["selo"] == "SEM_RESPOSTA"
        assert res_tempo["motivo"] == "ano_fora_do_snapshot"


# ============================================================================
# 2. Caracterização de construir_fact_pack
# ============================================================================
class TestConstruirFactPack:
    """Congelamento de comportamento para construir_fact_pack."""

    def test_claims_serie_temporal_com_periodos_individuais_e_rotulos(self) -> None:
        resultado: dict[str, Any] = {
            "consulta": {
                "escopo": {"agravo": "SRAG", "territorio": "Mossoró", "fonte": "2A"},
                "metrica": "casos_notificados",
                "dimensoes": ["ano_epi"],
                "filtros": {"sexo": "M", "idade_anos": 22},
                "ordenacao": None,
                "limite": None,
            },
            "metrica": {
                "id": "casos_notificados",
                "rotulo": "Casos Notificados",
                "tipo": "contagem",
                "unidade": "casos",
            },
            "serie": [
                {"ano_epi": 2021, "valor": 123},
                {"ano_epi": 2024, "valor": 456},
            ],
            "valor": None,
            "metadados": {},
            "avisos": [],
        }
        pack = construir_fact_pack(resultado)

        assert isinstance(pack, FactPack)
        assert len(pack.claims) == 2

        por_valor = {c.valor: c for c in pack.claims}
        assert 123 in por_valor and 456 in por_valor

        c21 = por_valor[123]
        c24 = por_valor[456]

        assert c21.metrica == "casos_notificados"
        assert c24.metrica == "casos_notificados"
        assert c21.periodo == "2021"
        assert c24.periodo == "2024"
        assert "2021" in c21.entidade
        assert "2024" in c24.entidade
        assert not c21.entidade.startswith(" ")
        assert c21.entidade != c24.entidade

    def test_claims_escalares_valor_numerador_denominador(self) -> None:
        resultado_escalar: dict[str, Any] = {
            "consulta": {
                "filtros": {"sexo": "F"},
            },
            "metrica": {"id": "letalidade", "rotulo": "Taxa de Letalidade"},
            "valor": 15.5,
            "numerador": {"rotulo": "Óbitos", "valor": 31},
            "denominador": {"rotulo": "Casos encerrados", "valor": 200},
        }
        pack = construir_fact_pack(resultado_escalar)

        assert len(pack.claims) == 3

        # Claim 0: Principal
        c_principal = pack.claims[0]
        assert c_principal.entidade == "mulheres em Mossoró"
        assert c_principal.metrica == "letalidade"
        assert c_principal.valor == 15.5
        assert c_principal.periodo == "2021 a 2025"

        # Claim 1: Numerador
        c_num = pack.claims[1]
        assert c_num.entidade == "numerador (mulheres em Mossoró)"
        assert c_num.metrica == "numerador"
        assert c_num.valor == 31
        assert c_num.periodo == "2021 a 2025"

        # Claim 2: Denominador
        c_den = pack.claims[2]
        assert c_den.entidade == "denominador (mulheres em Mossoró)"
        assert c_den.metrica == "denominador"
        assert c_den.valor == 200
        assert c_den.periodo == "2021 a 2025"

    @pytest.mark.skipif(not SRAG_DB_EXISTS, reason="Banco SRAG local não encontrado")
    def test_enriquecimento_demografico_vizinhanca_com_bairros_e_sexo(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(campo="bairro", operador="em", valor=["ALTO DO SUMARE"]),
                Condicao(campo="sexo", operador="=", valor="M"),
            ],
            idade=IdadeExpressao(operador="exato", valor=22, unidade="anos"),
        )
        res = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=False)
        pack = construir_fact_pack(res, DB_PATH)

        assert pack.periodo_extenso == "2021 a 2025"
        assert pack.coorte == "homens de 22 anos no Alto do Sumaré"
        assert len(pack.claims) >= 4

        # Claim principal: 0 casos para homens de 22 anos no Alto do Sumaré
        c_princ = next((c for c in pack.claims if "22 anos" in c.entidade and c.metrica == "casos_notificados"), None)
        assert c_princ is not None
        assert c_princ.valor == 0

        # Total da coorte demográfica no bairro (75 homens)
        c_coorte = next((c for c in pack.claims if c.metrica == "total_casos"), None)
        assert c_coorte is not None
        assert c_coorte.valor == 75
        assert "homens no Alto do Sumaré" in c_coorte.entidade

        # Vizinhos mais próximos na coorte por idade
        c_viz_inf = next((c for c in pack.claims if "18 anos" in c.entidade), None)
        assert c_viz_inf is not None
        assert c_viz_inf.valor == 1
        assert c_viz_inf.metrica == "casos_notificados"

        c_viz_sup = next((c for c in pack.claims if "25 anos" in c.entidade), None)
        assert c_viz_sup is not None
        assert c_viz_sup.valor == 1
        assert c_viz_sup.metrica == "casos_notificados"

        # Total municipal de Mossoró
        c_total = next((c for c in pack.claims if c.entidade == "total de Mossoró"), None)
        assert c_total is not None
        assert c_total.valor == 2445

    @pytest.mark.skipif(not SRAG_DB_EXISTS, reason="Banco SRAG local não encontrado")
    def test_enriquecimento_demografico_respeita_filtro_temporal_especifico(self) -> None:
        spec = QuerySpec(
            medida=Medida(tipo="contagem"),
            filtros=[
                Condicao(campo="bairro", operador="em", valor=["ALTO DO SUMARE"]),
                Condicao(campo="sexo", operador="=", valor="M"),
                Condicao(campo="ano_epi", operador="=", valor=2024),
            ],
            idade=IdadeExpressao(operador="exato", valor=22, unidade="anos"),
        )
        res = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=False)
        pack = construir_fact_pack(res, DB_PATH)

        assert pack.periodo_extenso == "2024"

        # Nenhuma claim atribuída ao ano de 2024 pode conter o total histórico de 5 anos (2445)
        claims_2024 = [c for c in pack.claims if c.periodo == "2024"]
        assert len(claims_2024) > 0
        for c in claims_2024:
            assert c.valor != 2445

        # Verifica total do período de 2024 e total histórico discriminado
        c_mossoro_2024 = next((c for c in pack.claims if c.entidade == "total de Mossoró em 2024"), None)
        assert c_mossoro_2024 is not None
        assert c_mossoro_2024.valor == 162
        assert c_mossoro_2024.periodo == "2024"

        c_historico = next((c for c in pack.claims if "total histórico" in c.entidade), None)
        assert c_historico is not None
        assert c_historico.valor == 2445
        assert c_historico.periodo == "2021 a 2025"

    def test_preservacao_da_ordem_e_tipos_de_claim_tipada_no_fact_pack(self) -> None:
        resultado: dict[str, Any] = {
            "consulta": {
                "filtros": {"sexo": "M"},
            },
            "metrica": {"id": "letalidade", "rotulo": "Letalidade"},
            "valor": 20.0,
            "numerador": {"rotulo": "Óbitos", "valor": 10},
            "denominador": {"rotulo": "Casos", "valor": 50},
        }
        pack = construir_fact_pack(resultado)

        assert isinstance(pack, FactPack)
        assert isinstance(pack.claims, list)
        assert len(pack.claims) == 3

        # Tipos estritos em todas as claims
        for claim in pack.claims:
            assert isinstance(claim, ClaimTipada)
            assert isinstance(claim.entidade, str) and len(claim.entidade) > 0
            assert isinstance(claim.metrica, str) and len(claim.metrica) > 0
            assert isinstance(claim.valor, (int, float))
            assert isinstance(claim.periodo, str) and len(claim.periodo) > 0

        # Ordem determinística rigorosa: Principal -> Numerador -> Denominador
        assert pack.claims[0].metrica == "letalidade"
        assert pack.claims[0].valor == 20.0
        assert pack.claims[1].metrica == "numerador"
        assert pack.claims[1].valor == 10
        assert pack.claims[2].metrica == "denominador"
        assert pack.claims[2].valor == 50


# ============================================================================
# 3. Caracterização de avaliar_requisicao
# ============================================================================
class TestAvaliarRequisicao:
    """Congelamento de comportamento para avaliar_requisicao."""

    def test_quantitativa_srag_mossoro_roteia_para_dados(self) -> None:
        perguntas_dados = [
            "Quantos casos de SRAG foram notificados em Mossoró em 2024?",
            "Óbitos por SRAG em 2021",
            "Qual a taxa de ocupação de UTI em Mossoró?",
            "Taxa de letalidade de SRAG em Mossoró",
        ]
        for pergunta in perguntas_dados:
            dec = avaliar_requisicao(pergunta)
            assert dec.rota == RotaIntencao.DADOS, f"Pergunta '{pergunta}' roteou para {dec.rota}"
            assert dec.escopo.eh_srag is True
            assert dec.escopo.eh_mossoro is True
            assert dec.escopo.elegivel_2a is True
            assert dec.motivo in (
                "consulta_quantitativa_elegivel_2a",
                "consulta_nominal_quantitativa_com_ano",
            )

    def test_conceitual_ou_metodologica_letalidade_roteia_para_documental(self) -> None:
        perguntas_conceituais = [
            "O que é letalidade?",
            "Como é calculada a taxa de letalidade?",
            "Qual a diferença entre letalidade e mortalidade?",
            "O que significa SRAG?",
            "Qual a definição de Síndrome Respiratória Aguda Grave?",
        ]
        for pergunta in perguntas_conceituais:
            dec = avaliar_requisicao(pergunta)
            assert dec.rota == RotaIntencao.DOCUMENTAL, f"Pergunta '{pergunta}' roteou para {dec.rota}"
            assert dec.motivo in (
                "pergunta_conceitual_ou_metodologica",
                "pergunta_clinica_normativa_ou_protocolar",
            )

    def test_agravo_fora_do_escopo_2a_roteia_para_fora_de_escopo(self) -> None:
        perguntas_outros_agravos = [
            "Quantos casos de dengue foram notificados em Mossoró em 2024?",
            "Qual o total de óbitos por chikungunya em Mossoró?",
            "Quantas internações por zika ocorreram em Mossoró?",
        ]
        for pergunta in perguntas_outros_agravos:
            dec = avaliar_requisicao(pergunta)
            assert dec.rota == RotaIntencao.FORA_DE_ESCOPO, f"Pergunta '{pergunta}' roteou para {dec.rota}"
            assert dec.escopo.eh_srag is False
            assert dec.escopo.elegivel_2a is False
            assert "agravo_nao_atendido_na_2a" in dec.motivo

    def test_territorio_fora_de_mossoro_roteia_para_fora_de_escopo(self) -> None:
        perguntas_outros_territorios = [
            "Quantos casos de SRAG foram confirmados no Brasil em 2024?",
            "Qual o número de internações por SRAG em Natal?",
            "Quantos óbitos por SRAG ocorreram em Fortaleza?",
        ]
        for pergunta in perguntas_outros_territorios:
            dec = avaliar_requisicao(pergunta)
            assert dec.rota == RotaIntencao.FORA_DE_ESCOPO, f"Pergunta '{pergunta}' roteou para {dec.rota}"
            assert dec.escopo.eh_mossoro is False
            assert dec.escopo.elegivel_2a is False
            assert "territorio_nao_atendido_na_2a" in dec.motivo

    def test_pergunta_fora_de_saude_geral_roteia_para_fora_de_escopo(self) -> None:
        # Pergunta com termo fora explícito
        dec_clima = avaliar_requisicao("Qual a previsao do tempo para amanha?")
        assert dec_clima.rota == RotaIntencao.FORA_DE_ESCOPO
        assert dec_clima.motivo == "tema_fora_da_saude_publica"

        # Pergunta sem termos de saúde ou vigilância
        dec_pia = avaliar_requisicao("Como consertar um vazamento na pia?")
        assert dec_pia.rota == RotaIntencao.FORA_DE_ESCOPO
        assert dec_pia.motivo == "sem_termos_de_saude_ou_vigilancia"

    def test_pergunta_documental_protocolar_roteia_para_documental(self) -> None:
        dec = avaliar_requisicao("Qual o protocolo de isolamento para SRAG?")
        assert dec.rota == RotaIntencao.DOCUMENTAL
        assert dec.motivo == "pergunta_clinica_normativa_ou_protocolar"

    def test_pergunta_hibrida_dados_e_documental_roteia_para_hibrido(self) -> None:
        dec = avaliar_requisicao("Quantos casos de SRAG tivemos em 2024 e qual o protocolo de manejo?")
        assert dec.rota == RotaIntencao.HIBRIDO
        assert dec.motivo == "combina_dados_locais_e_condutas_documentais"
