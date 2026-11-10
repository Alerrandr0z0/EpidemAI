import pytest

from experiments.dataset_analitico.avaliacao_piloto import avaliar


def alvo(decisao="executar", direcao="desc"):
    if decisao == "executar":
        return {"decisao":"executar","interpretacao":{"escopo":"registros_srag","metrica":"contagem",
                "ordenacao":[{"campo":"valor_metrica","direcao":direcao}]}}
    return {"decisao":"clarificar","lacunas":["eixo_temporal"],"esclarecimento":"Qual data?"}


def test_erro_semantico_entre_executadas_e_detectado():
    r = avaliar([("a", alvo())], {"a": alvo(direcao="asc")})
    assert r["total"] == 1
    assert r["executadas"] == 1
    assert r["erros_entre_executadas"] == 1
    assert r["risco_entre_executadas"] == 1.0


def test_executar_caso_ambiguo_e_erro():
    r = avaliar([("a", alvo("clarificar"))], {"a": alvo()})
    assert r["erros_entre_executadas"] == 1
    assert r["decisao_correta"] == 0


def test_falhas_contam_e_cobertura_zero_nao_inventa_risco():
    r = avaliar([("a", alvo()), ("b", alvo())], {"a": "json inválido"})
    assert r["total"] == 2
    assert r["falhas"] == 2
    assert r["cobertura"] == 0.0
    assert r["risco_entre_executadas"] is None


def test_clarificacao_mesmas_lacunas_nao_exige_texto_literal():
    esperado = alvo("clarificar")
    saida = {**esperado,"esclarecimento":"Qual data deseja usar?"}
    r = avaliar([("a", esperado)], {"a": saida})
    assert r["decisao_correta"] == 1
    assert r["alvo_estrutural_correto"] == 1
    assert r["clareza_texto_avaliada"] is False


def test_rejeita_ids_desconhecidos_ou_duplicados():
    with pytest.raises(ValueError):
        avaliar([("a", alvo()), ("a", alvo())], {})
    with pytest.raises(ValueError):
        avaliar([("a", alvo())], {"outro": alvo()})


def test_intervalos_wilson_zeros_e_sem_denominador():
    r = avaliar([("a", alvo()), ("b", alvo())], {"a": alvo(), "b": alvo()})
    assert r["intervalo_risco_95"][0] == pytest.approx(0.0, abs=1e-15)
    assert r["intervalo_risco_95"][1] == pytest.approx(0.65761977)
    sem_execucao = avaliar([("a", alvo())], {})
    assert sem_execucao["intervalo_risco_95"] is None
    assert sem_execucao["intervalo_cobertura_95"][1] == pytest.approx(0.79345069)
