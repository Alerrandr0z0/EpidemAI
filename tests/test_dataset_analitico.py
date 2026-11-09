"""Falhas de contrato e integridade que tornariam alvos NLU inseguros."""
from copy import deepcopy

import pytest
from pydantic import ValidationError

from experiments.dataset_analitico.contratos import (
    Evidencia, Exemplo, Familia, Fonte, Interpretacao,
)
from experiments.dataset_analitico.validacao import validar_corpus


@pytest.mark.parametrize("payload", [
    {"campo": "evolucao", "operador": "eq", "valor": "srag_malaria"},
    {"campo": "evolucao", "operador": "gt", "valor": {"invalido": True}},
    {"campo": "idade", "operador": "ge", "valor": True, "unidade": "ano"},
    {"campo": "idade", "operador": "between", "valor": [90, -5], "unidade": "ano"},
    {"campo": "idade", "operador": "eq", "valor": "60", "unidade": "ano"},
    {"campo": "municipio_residencia", "operador": "gt", "valor": "Mossoró"},
    {"campo": "municipio_residencia", "operador": "eq", "valor": " "},
    {"campo": "sexo", "operador": "in", "valor": ["feminino", "inventado"]},
    {"campo": "valor_metrica", "operador": "eq", "valor": 42},
    {"campo": "classificacao_final", "operador": "eq", "valor": "srag_covid19", "unidade": "ano"},
])
def test_rejeita_dominio_operador_unidade_invalidos(payload):
    from experiments.dataset_analitico.contratos import Atomo
    with pytest.raises(ValidationError):
        Atomo.model_validate(payload)


@pytest.mark.parametrize("inicio,fim", [
    ("banana", "2023-02-30"), ("2023-12-31", "2023-01-01"), ("2023-1-1", "2023-12-31"),
])
def test_rejeita_datas_invalidas_e_invertidas(inicio, fim):
    from experiments.dataset_analitico.contratos import Tempo
    with pytest.raises(ValidationError):
        Tempo(eixo="data_notificacao", inicio=inicio, fim=fim)


def test_tempo_preserva_inclusividade():
    from experiments.dataset_analitico.contratos import Tempo
    a = Tempo(eixo="data_notificacao", inicio="2024-01-01", fim="2024-01-31",
              inicio_inclusivo=True, fim_inclusivo=True)
    b = Tempo(eixo="data_notificacao", inicio="2024-01-01", fim="2024-01-31",
              inicio_inclusivo=True, fim_inclusivo=False)
    assert a.model_dump() != b.model_dump()


def test_valor_metrica_so_pode_ordenar():
    with pytest.raises(ValidationError):
        Interpretacao(escopo="registros_srag", metrica="contagem", agrupamentos=["valor_metrica"])
    assert Interpretacao(escopo="registros_srag", metrica="contagem",
                         ordenacao=[{"campo": "valor_metrica", "direcao": "asc"}]).ordenacao


@pytest.fixture
def corpus():
    fonte = Fonte(id="f", arquivo="f.pdf", sha256="a" * 64, titulo="Fonte fictícia",
                  edicao="teste", paginas_pdf=2, secoes_relevantes=[], condicoes_uso="teste")
    evidencia = Evidencia(id="ev", fonte_id="f", pagina_inicio=1, pagina_fim=1,
                         secao="Datas", trecho="Data da notificação", conceito="data",
                         conferencia="conferida", metodo="texto", observacao="sintético")
    familia = Familia(id="fam", cenario="Contagem sem período", particao="treino")
    exemplo = Exemplo(
        id="e", familia_id="fam", pergunta="Quantas notificações?", categoria="contagem_filtros",
        evidencia_ids=["ev"], decisao="executar",
        interpretacao={"escopo": "registros_srag", "metrica": "contagem"},
        motivo="Contar registros, sem inferir cobertura populacional.",
    )
    return [exemplo], [familia], [evidencia], [fonte]


def test_rejeita_fonte_inexistente(corpus):
    corpus[2][0].fonte_id = "ausente"
    with pytest.raises(ValueError, match="fonte"):
        validar_corpus(*corpus)


@pytest.mark.parametrize("inicio,fim", [(0, 1), (1, 3), (2, 1)])
def test_rejeita_pagina_fora_do_pdf(corpus, inicio, fim):
    corpus[2][0].pagina_inicio = inicio
    corpus[2][0].pagina_fim = fim
    with pytest.raises(ValueError, match="página"):
        validar_corpus(*corpus)


def test_rejeita_span_incorreto(corpus):
    ex = corpus[0][0]
    payload = ex.model_dump()
    payload["spans"] = [{"inicio": 0, "fim": 7, "texto": "outro", "campo": "metrica"}]
    corpus[0][0] = Exemplo.model_validate(payload)
    with pytest.raises(ValueError, match="span"):
        validar_corpus(*corpus)


def test_preserva_negacao_ordenacao_denominador():
    value = Interpretacao(
        escopo="registros_srag", metrica="proporcao",
        filtros={"logica": "not", "itens": [{"campo": "evolucao", "operador": "eq", "valor": "ignorado"}]},
        agrupamentos=["bairro_residencia"],
        ordenacao=[{"campo": "valor_metrica", "direcao": "desc"}],
        numerador={"filtros": {"campo": "evolucao", "operador": "eq", "valor": "obito"}},
        denominador={"filtros": {"campo": "evolucao", "operador": "in", "valor": ["cura", "obito"]}},
        unidade="percentual",
    )
    result = Interpretacao.model_validate_json(value.model_dump_json())
    assert result.filtros.logica == "not"
    assert result.filtros.itens[0].operador == "eq"
    assert result.ordenacao[0].direcao == "desc"
    assert result.denominador.filtros.valor == ["cura", "obito"]
    assert result.numerador.filtros.valor == "obito"
    assert result.unidade == "percentual"


def test_coorte_comum_nao_aplica_residencia_ao_denominador():
    value = Interpretacao(
        escopo="registros_srag", metrica="proporcao", unidade="fracao",
        filtros={"campo": "municipio_notificacao", "operador": "eq", "valor": "Mossoró"},
        numerador={"filtros": {"campo": "municipio_residencia", "operador": "eq", "valor": "Mossoró"}},
        denominador={"filtros": None},
    )
    assert value.filtros.campo == "municipio_notificacao"
    assert value.numerador.filtros.campo == "municipio_residencia"
    assert value.denominador.filtros is None


def test_rejeita_denominador_livre_e_coortes_em_contagem():
    with pytest.raises(ValidationError):
        Interpretacao(escopo="registros_srag", metrica="proporcao", denominador=" ")
    with pytest.raises(ValidationError):
        Interpretacao(escopo="registros_srag", metrica="contagem", numerador={}, denominador={})


def test_informado_e_ignorado_tem_representacoes_distintas():
    from experiments.dataset_analitico.contratos import Atomo
    informado = Atomo(campo="bairro_residencia", operador="informado")
    nao_nulo = Atomo(campo="bairro_residencia", operador="not_null")
    assert informado.model_dump() != nao_nulo.model_dump()
    a = Interpretacao(escopo="registros_srag", metrica="contagem", agrupamentos=["evolucao"],
                      politica_ignorados="manter_separados")
    b = Interpretacao(escopo="registros_srag", metrica="contagem", agrupamentos=["evolucao"],
                      politica_ignorados="excluir")
    assert a.model_dump() != b.model_dump()


def test_clarificacao_exige_lacuna_ou_alternativas(corpus):
    payload = corpus[0][0].model_dump()
    payload.update(decisao="clarificar", interpretacao=None, esclarecimento="Qual data?")
    with pytest.raises(ValidationError, match="lacuna"):
        Exemplo.model_validate(payload)
    payload["lacunas"] = ["eixo_temporal"]
    assert Exemplo.model_validate(payload).interpretacao is None


def test_disponibilidade_nao_deriva_do_dicionario(corpus):
    validar_corpus(*corpus)
    assert corpus[0][0].disponibilidade.estado == "nao_verificada"


def test_rejeita_campos_desconhecidos(corpus):
    payload = corpus[0][0].model_dump()
    payload["interpretacao"]["filtros"] = {"campo": "campo_inventado", "operador": "eq", "valor": 1}
    with pytest.raises(ValidationError):
        Exemplo.model_validate(payload)


def test_rejeita_duplicatas_e_evidencia_ausente(corpus):
    duplicado = deepcopy(corpus)
    duplicado[0].append(deepcopy(duplicado[0][0]))
    with pytest.raises(ValueError, match="duplicado"):
        validar_corpus(*duplicado)
    corpus[0][0].evidencia_ids = ["inexistente"]
    with pytest.raises(ValueError, match="evidência"):
        validar_corpus(*corpus)


def test_conversa_nao_cruza_particoes(corpus):
    outro = corpus[0][0].model_copy(deep=True)
    corpus[0][0].conversa_id = "c"
    corpus[0][0].turno = 1
    outro.id, outro.familia_id, outro.conversa_id, outro.turno = "e2", "fam2", "c", 2
    corpus[0].append(outro)
    corpus[1].append(Familia(id="fam2", cenario="relacionado", particao="teste"))
    with pytest.raises(ValueError, match="conversa"):
        validar_corpus(*corpus)


def test_rascunho_e_evidencia_pendente_em_quarentena(corpus):
    from experiments.dataset_analitico.particoes import particionar
    resultado = particionar(corpus[0], corpus[1], corpus[2])
    assert [e.id for e in resultado["quarentena"]] == ["e"]
    assert resultado["treino"] == []


def test_aprovacao_nlu_nao_exige_snapshot_local(corpus):
    from experiments.dataset_analitico.contratos import Revisao
    from experiments.dataset_analitico.particoes import particionar
    corpus[0][0].revisao = Revisao(estado="conferido_documentalmente", responsavel="teste", metodo="teste")
    resultado = particionar(corpus[0], corpus[1], corpus[2])
    assert [e.id for e in resultado["treino"]] == ["e"]
    assert corpus[0][0].disponibilidade.estado == "nao_verificada"


def test_particionar_diretamente_rejeita_conversa_cruzada(corpus):
    from experiments.dataset_analitico.particoes import particionar
    a = corpus[0][0]
    a.conversa_id, a.turno = "c", 1
    b = a.model_copy(deep=True)
    b.id, b.familia_id, b.turno = "e2", "fam2", 2
    corpus[0].append(b)
    corpus[1].append(Familia(id="fam2", cenario="derivado", particao="teste"))
    with pytest.raises(ValueError, match="conversa"):
        particionar(corpus[0], corpus[1], corpus[2])


def test_mesmo_molde_etiologico_nao_cruza_particoes(corpus):
    from experiments.dataset_analitico.particoes import particionar
    a = corpus[0][0].model_dump()
    a["interpretacao"]["filtros"] = {"campo": "classificacao_final", "operador": "eq", "valor": "srag_covid19"}
    b = deepcopy(a)
    b.update(id="e2", familia_id="fam2", pergunta="E influenza?")
    b["interpretacao"]["filtros"]["valor"] = "srag_influenza"
    corpus[0][:] = [Exemplo.model_validate(a), Exemplo.model_validate(b)]
    corpus[1].append(Familia(id="fam2", cenario="variante etiológica", particao="teste"))
    with pytest.raises(ValueError, match="molde"):
        particionar(corpus[0], corpus[1], corpus[2])


def test_bloqueios_por_id_e_razao_local_exigem_evidencia(corpus):
    from experiments.dataset_analitico.particoes import motivos_bloqueio
    assert motivos_bloqueio(corpus[0][0], corpus[2]) == ["revisao_rascunho"]
    payload = corpus[0][0].model_dump()
    payload.update(decisao="nao_respondível", interpretacao=None, razao_limitacao="ausencia_local",
                   revisao={"estado": "conferido_documentalmente", "responsavel": "teste", "metodo": "teste"})
    ex = Exemplo.model_validate(payload)
    assert "ausencia_local_nao_comprovada" in motivos_bloqueio(ex, corpus[2])
    payload["razao_limitacao"] = "denominador_externo"
    assert motivos_bloqueio(Exemplo.model_validate(payload), corpus[2]) == []


def test_contexto_bruto_e_origem_herdada_validavel(corpus):
    payload = corpus[0][0].model_dump()
    payload.update(contexto=["Conte os registros de residentes em Mossoró."],
                   interpretacao={"escopo": "registros_srag", "metrica": "contagem", "filtros": {
                       "campo": "municipio_residencia", "operador": "eq", "valor": "Mossoró"}},
                   origens_contextuais=[{"campo": "municipio_residencia", "turno_contexto": 1,
                                         "texto": "Natal", "valor": "Mossoró"}])
    corpus[0][0] = Exemplo.model_validate(payload)
    with pytest.raises(ValueError, match="contexto"):
        validar_corpus(*corpus)


def test_particao_deterministica_e_clarificacao_preservada(corpus):
    from experiments.dataset_analitico.particoes import particionar
    payload = corpus[0][0].model_dump()
    payload.update(decisao="clarificar", interpretacao=None, lacunas=["eixo_temporal"],
                   esclarecimento="Pela notificação ou início dos sintomas?",
                   revisao={"estado": "conferido_documentalmente", "responsavel": "teste", "metodo": "teste"})
    corpus[0][0] = Exemplo.model_validate(payload)
    a = particionar(corpus[0], corpus[1], corpus[2])
    b = particionar(corpus[0], corpus[1], corpus[2])
    assert a == b
    assert a["treino"][0].esclarecimento == "Pela notificação ou início dos sintomas?"
    assert a["treino"][0].interpretacao is None
    corpus[2][0].conferencia = "pendente"
    assert particionar(corpus[0], corpus[1], corpus[2])["treino"] == []


def test_cli_valida_e_recusa_sobrescrita(tmp_path):
    import subprocess
    import sys
    comando = [sys.executable, "-m", "experiments.dataset_analitico.cli"]
    base = "data/dataset_analitico/v0"
    resultado = subprocess.run([*comando, "validar", base], capture_output=True, text=True)
    assert resultado.returncode == 0, resultado.stderr
    destino = tmp_path / "release"
    resultado = subprocess.run([*comando, "materializar", base, "--saida", str(destino)], capture_output=True, text=True)
    assert resultado.returncode == 0, resultado.stderr
    assert (destino / "quarentena.jsonl").read_text() == ""
    liberados = sum(len((destino / f"{nome}.jsonl").read_text().splitlines())
                    for nome in ("treino", "desenvolvimento", "teste"))
    assert liberados == 60
    resultado = subprocess.run([*comando, "materializar", base, "--saida", str(destino)], capture_output=True, text=True)
    assert resultado.returncode != 0


def test_lote_corrigido_preserva_alvos_e_familias():
    import json
    from pathlib import Path
    rows = [json.loads(x) for x in Path("data/dataset_analitico/v0/candidatos.jsonl").read_text().splitlines()]
    assert len(rows) == 60
    by_id = {r["id"]: r for r in rows}
    assert by_id["nlu-016"]["familia_id"] == by_id["nlu-019"]["familia_id"]
    assert by_id["nlu-008"]["familia_id"] == by_id["nlu-009"]["familia_id"]
    assert by_id["nlu-024"]["decisao"] == "executar"
    assert by_id["nlu-024"]["interpretacao"]["filtros"]["valor"] == 60
    assert by_id["nlu-018"]["interpretacao"]["unidade"] == "percentual"
    assert by_id["nlu-020"]["interpretacao"]["denominador"] == {"filtros": None}
    assert by_id["nlu-008"]["interpretacao"]["filtros"]["operador"] == "informado"
    assert by_id["nlu-022"]["spans"][0]["campo"] == "territorio_nao_resolvido"
    for row in rows:
        assert row["spans"], row["id"]
        assert not any("Interpretação" in s for s in row.get("contexto", []))
        Exemplo.model_validate(row)


def test_instancia_mutada_nao_contorna_validacao(corpus):
    from experiments.dataset_analitico.contratos import Tempo
    from experiments.dataset_analitico.particoes import particionar
    corpus[0][0].interpretacao.tempo = Tempo(eixo="data_notificacao", inicio="2023-01-01")
    corpus[0][0].interpretacao.tempo.inicio = "banana"
    with pytest.raises(ValidationError):
        particionar(corpus[0], corpus[1], corpus[2])


def test_origem_temporal_herdada_preserva_data_e_limite(corpus):
    payload = corpus[0][0].model_dump()
    payload.update(contexto=["Conte sintomas em fevereiro de 2024."],
                   interpretacao={"escopo": "registros_srag", "metrica": "contagem", "tempo": {
                       "eixo": "data_inicio_sintomas", "inicio": "2024-02-15", "fim": "2024-02-29",
                       "inicio_inclusivo": False}},
                   origens_contextuais=[{"campo": "data_inicio_sintomas", "turno_contexto": 1,
                                         "texto": "fevereiro de 2024", "valor": "2024-02-29"}])
    corpus[0][0] = Exemplo.model_validate(payload)
    validar_corpus(*corpus)
    assert corpus[0][0].interpretacao.tempo.inicio_inclusivo is False
    corpus[0][0].origens_contextuais[0].valor = "2024-02-28"
    with pytest.raises(ValueError, match="herdado"):
        validar_corpus(*corpus)


def test_piloto_cobre_cinco_conversas_e_operacoes_logicas():
    import json
    from collections import Counter
    from pathlib import Path
    from experiments.dataset_analitico.particoes import particionar
    base = Path("data/dataset_analitico/v0")
    def ler(nome, cls):
        return [cls.model_validate_json(x) for x in (base / nome).read_text().splitlines()]
    exemplos = ler("candidatos.jsonl", Exemplo)
    familias = ler("familias.jsonl", Familia)
    evidencias = ler("evidencias.jsonl", Evidencia)
    fontes = [Fonte.model_validate(f) for f in json.loads((base / "fontes.json").read_text())]
    validar_corpus(exemplos, familias, evidencias, fontes)
    conversas = Counter(e.conversa_id for e in exemplos if e.conversa_id)
    assert len(conversas) >= 5
    assert all(n >= 2 for n in conversas.values())
    by_id = {e.id: e for e in exemplos}
    assert by_id["nlu-031"].interpretacao.filtros.operador == "gt"
    assert by_id["nlu-032"].interpretacao.filtros.operador == "ge"
    assert by_id["nlu-043"].interpretacao.filtros.logica == "or"
    assert by_id["nlu-044"].interpretacao.filtros.logica == "and"
    assert by_id["nlu-045"].interpretacao.filtros.itens[-1].logica == "not"
    partes = particionar(exemplos, familias, evidencias)
    assert partes["quarentena"] == []
    for nome in ("treino", "desenvolvimento", "teste"):
        assert partes[nome]
        for ex in partes[nome]:
            assert ex.revisao.estado == "conferido_documentalmente"
            assert "agente" in ex.revisao.responsavel
            assert ex.disponibilidade.estado == "nao_verificada"


def test_seis_casos_resolvidos_sem_apagar_a_natureza_do_pedido():
    import json
    from pathlib import Path
    rows = {r["id"]: Exemplo.model_validate(r) for r in (
        json.loads(linha) for linha in Path("data/dataset_analitico/v0/candidatos.jsonl").read_text().splitlines()
    )}
    assert rows["nlu-015"].interpretacao.tempo.fim == "2023-12-30"
    assert "ev-calendario-2023" in rows["nlu-015"].evidencia_ids
    assert rows["nlu-026"].razao_limitacao == "denominador_externo"
    assert rows["nlu-027"].decisao == "fora_escopo"
    assert rows["nlu-027"].razao_limitacao == "causalidade"
    assert rows["nlu-028"].decisao == "fora_escopo"
    assert rows["nlu-029"].razao_limitacao == "populacao_nao_observada"
    assert rows["nlu-030"].razao_limitacao == "denominador_externo"
    for i in (15, 26, 27, 28, 29, 30):
        ex = rows[f"nlu-{i:03}"]
        assert not ex.pendencias
        assert ex.revisao.estado == "conferido_documentalmente"
        assert "agente" in ex.revisao.responsavel


def test_origem_contextual_pode_ser_membro_de_lista(corpus):
    payload = corpus[0][0].model_dump()
    payload.update(contexto=["Exclua influenza."],
                   interpretacao={"escopo": "registros_srag", "metrica": "contagem", "filtros": {
                       "campo": "classificacao_final", "operador": "not_in",
                       "valor": ["srag_influenza", "srag_covid19"]}},
                   origens_contextuais=[{"campo": "classificacao_final", "turno_contexto": 1,
                                         "texto": "influenza", "valor": "srag_influenza"}])
    corpus[0][0] = Exemplo.model_validate(payload)
    validar_corpus(*corpus)
    corpus[0][0].origens_contextuais[0].valor = "srag_outro_virus"
    with pytest.raises(ValueError, match="herdado"):
        validar_corpus(*corpus)


@pytest.mark.parametrize("troca", ["limite", "datas"])
def test_molde_nao_cruza_particoes_por_troca_de_limite_ou_datas(corpus, troca):
    from experiments.dataset_analitico.particoes import particionar
    a = corpus[0][0].model_dump()
    if troca == "limite":
        a["interpretacao"].update(agrupamentos=["bairro_residencia"],
                                    ordenacao=[{"campo": "valor_metrica", "direcao": "desc"}], limite=5)
    else:
        a["interpretacao"]["tempo"] = {"eixo": "data_notificacao", "inicio": "2024-01-01", "fim": "2024-01-31"}
    b = deepcopy(a)
    b.update(id="e2", familia_id="fam2", pergunta="Pergunta derivada com outro literal.")
    if troca == "limite":
        b["interpretacao"]["limite"] = 7
    else:
        b["interpretacao"]["tempo"].update(inicio="2025-01-01", fim="2025-01-31")
    corpus[0][:] = [Exemplo.model_validate(a), Exemplo.model_validate(b)]
    corpus[1].append(Familia(id="fam2", cenario="mesmo cenário com outros literais", particao="teste"))
    with pytest.raises(ValueError, match="molde"):
        validar_corpus(*corpus)
    with pytest.raises(ValueError, match="molde"):
        particionar(corpus[0], corpus[1], corpus[2])
