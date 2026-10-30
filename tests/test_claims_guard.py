"""
TESTES DE CARACTERIZAÇÃO DO FACT PACK E CLAIMS GUARD (TASK 3)
==============================================================
Garante que:
1. FactPack compila claims tipadas com proveniência e canonicalização.
2. ClaimsGuard verifica correspondência exata de números no texto contra o
   conjunto de valores autorizados nas claims ou anos do período.
3. Sem isenção para números de 1 ou 2 dígitos (rejeita alucinações como '3 casos').
4. Canonicalização de separadores de milhar e decimais (ex: 2.445, 2,445 e 2445).
5. construir_fact_pack enriquece consultas escalares com vizinhos na mesma coorte
   e totais territoriais.
"""
from __future__ import annotations

from pathlib import Path
import pytest

from epidemai.claims_guard import (
    ClaimTipada,
    FactPack,
    ClaimsGuard,
    canonicalizar_numero,
    construir_fact_pack,
)

from epidemai.config import settings

DB_PATH = settings.srag_db


def test_claims_guard_aprovacao_e_canonicalizacao():
    pack = FactPack(
        claims=[
            ClaimTipada(entidade="homens de 22 anos no Alto do Sumaré", metrica="casos_notificados", valor=0, periodo="2021 a 2025"),
            ClaimTipada(entidade="homens de 18 anos no Alto do Sumaré", metrica="casos_notificados", valor=1, periodo="2021 a 2025"),
            ClaimTipada(entidade="homens no Alto do Sumaré", metrica="total_casos", valor=75, periodo="2021 a 2025"),
            ClaimTipada(entidade="total de Mossoró", metrica="casos_notificados", valor=2445, periodo="2021 a 2025"),
        ],
        periodo_extenso="2021 a 2025",
    )
    guard = ClaimsGuard(pack)

    # 1. Prosa correta com números formatados em pt-BR (2.445 e 75) deve passar
    texto_bom = "No Alto do Sumaré não há registros para homens de 22 anos. Foram 75 homens no bairro e 2.445 em Mossoró."
    assert guard.verificar(texto_bom).aprovado is True

    # 2. Número inventado (ex.: 12 casos ou 99 mortes) deve reprovar imediatamente
    texto_inventado = "Houve 12 casos registrados nessa faixa no bairro."
    v_inv = guard.verificar(texto_inventado)
    assert v_inv.aprovado is False
    assert "12" in v_inv.numeros_sem_lastro

    # 3. Pequena contagem fabricada sem lastro (ex: 3 casos) deve reprovar (sem isenção de 1-2 dígitos)
    texto_peq_inventado = "Foram registrados 3 casos."
    v_peq = guard.verificar(texto_peq_inventado)
    assert v_peq.aprovado is False


def test_claims_guard_rejeita_permutacao_entre_entidades():
    """Review Focus #4: permutação de valores entre entidades deve ser reprovada.

    Os dois números existem no FactPack, mas atribuídos às entidades erradas —
    o guard precisa reprovar (falha-fechada), não apenas checar pertencimento.
    """
    pack = FactPack(
        claims=[
            ClaimTipada(entidade="homens de 22 anos no Alto do Sumaré", metrica="casos_notificados", valor=0, periodo="2021 a 2025"),
            ClaimTipada(entidade="homens no Alto do Sumaré", metrica="total_casos", valor=75, periodo="2021 a 2025"),
            ClaimTipada(entidade="total de Mossoró", metrica="casos_notificados", valor=2445, periodo="2021 a 2025"),
        ],
        periodo_extenso="2021 a 2025",
    )
    guard = ClaimsGuard(pack)

    # Valores trocados entre entidades (o erro mais comum do LLM)
    texto_trocado = "Foram 2.445 homens no Alto do Sumaré e 75 casos em Mossoró."
    v_trocado = guard.verificar(texto_trocado)
    assert v_trocado.aprovado is False, "Permutação de valores entre entidades deve reprovar"

    # Atribuição correta passa
    texto_correto = "Foram 75 homens no Alto do Sumaré e 2.445 casos em Mossoró."
    assert guard.verificar(texto_correto).aprovado is True


def test_claims_guard_rejeita_permutacao_mesmo_com_mencao_ao_periodo():
    """Quando claims compartilham o período (ex: 2021 a 2025), citar o período
    não pode autorizar a troca de valores entre entidades diferentes."""
    pack = FactPack(
        claims=[
            ClaimTipada(entidade="homens no Alto do Sumaré", metrica="total_casos", valor=75, periodo="2021 a 2025"),
            ClaimTipada(entidade="total de Mossoró", metrica="casos_notificados", valor=2445, periodo="2021 a 2025"),
        ],
        periodo_extenso="2021 a 2025",
    )
    guard = ClaimsGuard(pack)
    texto_trocado_com_periodo = "No Alto do Sumaré foram registrados 2.445 casos no período de 2021 a 2025."
    v = guard.verificar(texto_trocado_com_periodo)
    assert v.aprovado is False, "Mencionar período compartilhado não pode anular checagem da entidade"



def test_claims_guard_rejeita_ano_trocado_na_serie():
    """Número real do FactPack atribuído ao ano errado deve reprovar."""
    pack = FactPack(
        claims=[
            ClaimTipada(entidade="2021 (homens de 22 anos no Alto do Sumaré)", metrica="casos_notificados", valor=123, periodo="2021"),
            ClaimTipada(entidade="2024 (homens de 22 anos no Alto do Sumaré)", metrica="casos_notificados", valor=456, periodo="2024"),
        ],
        periodo_extenso="2021 a 2025",
    )
    guard = ClaimsGuard(pack)

    # 456 é o valor de 2024, atribuído indevidamente a 2021
    assert guard.verificar("Em 2021 houve 456 casos.").aprovado is False

    # Atribuição correta por ano passa
    assert guard.verificar("Em 2021 houve 123 casos e em 2024 houve 456.").aprovado is True


def test_construir_fact_pack_serie_ano_epi_rotula_e_atribui_periodo():
    """I1: claims de série devem carregar o rótulo da dimensão (ano) na entidade
    e o período próprio do item — nunca entidade vazia com espaço inicial."""
    resultado = {
        "consulta": {
            "escopo": {"agravo": "SRAG", "territorio": "Mossoró", "fonte": "2A"},
            "metrica": "casos_notificados",
            "dimensoes": ["ano_epi"],
            "filtros": {"sexo": "M", "idade_anos": 22},
            "ordenacao": None,
            "limite": None,
        },
        "metrica": {"id": "casos_notificados", "rotulo": "Casos Notificados", "tipo": "contagem", "unidade": "casos"},
        "serie": [{"ano_epi": 2021, "valor": 123}, {"ano_epi": 2024, "valor": 456}],
        "valor": None,
        "metadados": {},
        "avisos": [],
    }
    pack = construir_fact_pack(resultado)

    por_valor = {c.valor: c for c in pack.claims}
    assert 123 in por_valor and 456 in por_valor

    c21, c24 = por_valor[123], por_valor[456]
    assert "2021" in c21.entidade, f"Rótulo do ano sumiu da entidade: {c21.entidade!r}"
    assert "2024" in c24.entidade
    assert not c21.entidade.startswith(" "), "Entidade não deve começar com espaço (rótulo vazio)"
    assert c21.entidade != c24.entidade, "Claims de anos distintos não podem ter entidade idêntica"
    assert c21.periodo == "2021", f"Período próprio do item perdido: {c21.periodo!r}"
    assert c24.periodo == "2024"


def test_canonicalizacao_formatos_numericos():
    assert canonicalizar_numero("2.445") == 2445
    assert canonicalizar_numero("2,445") == 2445
    assert canonicalizar_numero("2445") == 2445
    assert canonicalizar_numero("75") == 75
    assert canonicalizar_numero("0") == 0
    assert canonicalizar_numero("12,5") == 12.5
    assert canonicalizar_numero("12.5") == 12.5
    assert canonicalizar_numero("0,5") == 0.5


def test_claims_guard_anos_do_periodo_e_covid():
    pack = FactPack(
        claims=[
            ClaimTipada(entidade="homens de 22 anos no Alto do Sumaré", metrica="casos_notificados", valor=0, periodo="2021 a 2025"),
        ],
        periodo_extenso="2021 a 2025",
    )
    guard = ClaimsGuard(pack)

    # Anos no intervalo 2021-2025 são autorizados
    texto_com_ano = "Entre 2021 e 2025 não houve registros para homens de 22 anos."
    assert guard.verificar(texto_com_ano).aprovado is True

    # Ano intermediário (ex: 2023) também é autorizado pelo período extenso
    texto_ano_inter = "Em 2023 não houve nenhum caso registrado."
    assert guard.verificar(texto_ano_inter).aprovado is True

    # Ano fora do período (ex: 2019) deve falhar
    texto_ano_fora = "Em 2019 foram registrados casos."
    v_fora = guard.verificar(texto_ano_fora)
    assert v_fora.aprovado is False
    assert "2019" in v_fora.numeros_sem_lastro

    # Menção à doença COVID-19 não deve ser interpretada como número sem lastro 19
    texto_covid = "Não há notificações confirmadas para COVID-19 nessa faixa em 2022."
    assert guard.verificar(texto_covid).aprovado is True


def test_claims_guard_texto_vazio_e_sem_numeros():
    pack = FactPack(
        claims=[
            ClaimTipada(entidade="total", metrica="casos_notificados", valor=10, periodo="2024"),
        ],
        periodo_extenso="2024",
    )
    guard = ClaimsGuard(pack)

    assert guard.verificar("").aprovado is False
    assert guard.verificar("   ").aprovado is False
    assert guard.verificar("Não há registros confirmados para este grupo.").aprovado is True


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco SRAG local não encontrado")
def test_construir_fact_pack_com_vizinhanca_demografica():
    from epidemai.query_spec import Condicao, IdadeExpressao, Medida, QuerySpec
    from epidemai.executor_generico import executar_query_spec_local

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
    assert len(pack.claims) >= 3

    # Claim principal: 0 casos para homens de 22 anos no Alto do Sumaré
    claim_principal = next((c for c in pack.claims if "22 anos" in c.entidade), None)
    assert claim_principal is not None
    assert claim_principal.valor == 0

    # Claim de vizinho mais próximo com contagem > 0 (18 anos, 1 caso)
    claim_vizinho = next((c for c in pack.claims if "18 anos" in c.entidade), None)
    assert claim_vizinho is not None
    assert claim_vizinho.valor == 1

    # Claim do total no bairro para o sexo masculino (75 homens)
    claim_total_bairro = next((c for c in pack.claims if "Alto do Sumaré" in c.entidade and "75" in str(c.valor)), None)
    assert claim_total_bairro is not None
    assert claim_total_bairro.valor == 75

    # Validar texto com o ClaimsGuard construído a partir do pack
    guard = ClaimsGuard(pack)
    texto = "No Alto do Sumaré não há registros para homens de 22 anos. O registro mais próximo é de 1 caso aos 18 anos. No total são 75 homens no bairro."
    assert guard.verificar(texto).aprovado is True


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco SRAG local não encontrado")
def test_construir_fact_pack_enriquecimento_respeita_filtro_temporal():
    """Para consultas com ano específico (ex: 2024), o enriquecimento demográfico
    não pode estampar números de 5 anos (como 2445) como se fossem de 2024."""
    from epidemai.query_spec import Condicao, IdadeExpressao, Medida, QuerySpec
    from epidemai.executor_generico import executar_query_spec_local

    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        filtros=[
            Condicao(campo="bairro", operador="em", valor=["ALTO DO SUMARE"]),
            Condicao(campo="sexo", operador="=", valor="M"),
            Condicao(campo="ano_epi", operador="em", valor=[2024]),
        ],
        idade=IdadeExpressao(operador="exato", valor=22, unidade="anos"),
    )
    res = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=False)
    pack = construir_fact_pack(res, DB_PATH)

    assert pack.periodo_extenso == "2024"
    claims_2024 = [c for c in pack.claims if c.periodo == "2024"]
    for c in claims_2024:
        assert c.valor != 2445, f"Claim {c} atribuiu indevidamente o total histórico de 5 anos (2445) ao ano de 2024"


@pytest.mark.skipif(not DB_PATH.exists(), reason="Banco SRAG local não encontrado")
def test_fact_pack_serie_etiologia_rotula_agentes_e_coorte():
    from epidemai.query_spec import Condicao, Dimensao, Medida, Ordenacao, QuerySpec
    from epidemai.executor_generico import executar_query_spec_local

    spec = QuerySpec(
        medida=Medida(tipo="contagem"),
        dimensoes=[Dimensao(campo="classi_fin")],
        filtros=[
            Condicao(campo="bairro", operador="em", valor=["NOVA BETANIA"]),
            Condicao(campo="sexo", operador="=", valor="F"),
        ],
        ordenacao=Ordenacao(campo="valor", direcao="desc"),
    )
    res = executar_query_spec_local(spec, DB_PATH, suprimir_territorial=False)
    pack = construir_fact_pack(res, DB_PATH)

    assert pack.coorte == "mulheres na Nova Betânia"
    assert any("COVID-19" in c.entidade and c.valor == 34 for c in pack.claims)


def test_claims_guard_rejeita_permutacao_entre_agentes_com_mesma_coorte():
    pack = FactPack(
        claims=[
            ClaimTipada("COVID-19 (mulheres na Nova Betânia)", "casos_notificados", 34, "2021 a 2025"),
            ClaimTipada("Não Especificada (mulheres na Nova Betânia)", "casos_notificados", 14, "2021 a 2025"),
        ],
        periodo_extenso="2021 a 2025",
        coorte="mulheres na Nova Betânia",
    )
    guard = ClaimsGuard(pack)

    assert (
        guard.verificar(
            "COVID-19 (mulheres na Nova Betânia) teve 34 casos e Não Especificada (mulheres na Nova Betânia) teve 14 casos."
        ).aprovado
        is True
    )

    assert (
        guard.verificar(
            "COVID-19 (mulheres na Nova Betânia) teve 14 casos e Não Especificada (mulheres na Nova Betânia) teve 34 casos."
        ).aprovado
        is False
    )


