"""
SUÍTE DE AVALIAÇÃO LINGUÍSTICA EXTENSIVA (ANTI-OVERFITTING)
===========================================================
Avalia a parametrização determinística com segmentação NLU controlada sob variações reais
de linguagem natural mapeadas em pesquisas com usuários brasileiros:
1. Paráfrases de óbito, ventilação e UTI sem palavras-chave canônicas
2. Coloquialismos autênticos (perderam a vida, usaram respirador, foram pra UTI)
3. Abreviações da internet (qtos, qnts, entubados)
4. Perguntas mistas (parte válida + parte com domínio não suportado)
5. Recusas semânticas corretas (vacina, comorbidade, raça/etnia, UBS, CEP)
"""
from __future__ import annotations

import pytest
from epidemai.analitico import resolver_consulta_analitica
from epidemai.vocabulario import MetricaID
from epidemai.intencao import medida_de


pytestmark = pytest.mark.usefixtures("nlu_componentes_independentes")


@pytest.mark.parametrize("pergunta", [
    "qual a chance de morrer de srag em mossoro?",
    "qual a taxa de morte entre os infectados?",
    "qtos foram entubados esse ano?",
    "quantos idosos acima de 60 anos morreram?",
])
def test_sem_equivalencia_ou_parametro_explicito_nao_executa(pergunta, monkeypatch):
    """Não substituir risco/denominador, ano relativo ou limite etário estrito."""
    import epidemai.analitico as analitico

    execucoes = []
    monkeypatch.setattr(analitico, "_executar_spec", lambda *a, **kw: execucoes.append(a))
    consulta, sobras, motivo = resolver_consulta_analitica(pergunta)
    assert consulta is None
    assert motivo == "termos_nao_resolvidos"
    assert sobras
    resultado = analitico.processar_requisicao_analitica(pergunta)
    assert resultado["selo"] == "SEM_RESPOSTA"
    assert resultado["rota"] == "CLARIFICAR"
    assert not execucoes


class TestParafrasesSemanticas:
    """Verifica se paráfrases convergem para a métrica pretendida."""

    @pytest.mark.parametrize("pergunta,metrica_esperada", [
        ("quantas pessoas morreram de gripe em 2024?", MetricaID.OBITOS_TOTAIS),
        ("qual o total de falecimentos por srag?", MetricaID.OBITOS_TOTAIS),
        ("quantos pacientes perderam a vida em 2021?", MetricaID.OBITOS_TOTAIS),
        ("quantas vitimas fatais tivemos em mossoro?", MetricaID.OBITOS_TOTAIS),
        ("quantas pessoas foram intubadas?", MetricaID.SUPORTE_VENTILATORIO),
        ("quantos precisaram usar respirador em 2022?", MetricaID.SUPORTE_VENTILATORIO),
        ("quantos pacientes ficaram no ventilador?", MetricaID.SUPORTE_VENTILATORIO),
        ("quantos foram parar na uti?", MetricaID.INTERNACOES_UTI),
        ("quantos pacientes graves precisaram de terapia intensiva?", MetricaID.INTERNACOES_UTI),
        ("quantas pessoas ficaram internadas na uti?", MetricaID.INTERNACOES_UTI),
        ("qual o percentual de mortes entre os casos encerrados?", MetricaID.LETALIDADE_ENCERRADOS),
        ("qual a porcentagem de internados que precisaram de uti?", MetricaID.TAXA_UTI_HOSPITALIZADOS),
        ("quantas pessoas foram hospitalizadas no total?", MetricaID.HOSPITALIZACOES_TOTAIS),
    ])
    def test_parafrases_convergem_para_metrica_correta(self, pergunta, metrica_esperada):
        consulta, dominios_proibidos, motivo = resolver_consulta_analitica(pergunta)
        assert consulta is not None, f"Falha ao estruturar consulta para '{pergunta}': {motivo}"
        assert not dominios_proibidos, f"Domínio proibido indevidamente detectado em '{pergunta}': {dominios_proibidos}"
        assert consulta.medida == medida_de(metrica_esperada), f"Métrica incorreta para '{pergunta}': {consulta.medida} != {medida_de(metrica_esperada)}"


class TestColoquialismosEAbreviacoes:
    """Testa expressões informais, gírias e abreviações da internet."""

    @pytest.mark.parametrize("pergunta,metrica_esperada", [
        ("qtos casos de srag tivemos em 2023?", MetricaID.CASOS_NOTIFICADOS),
        ("qnts obitos em 2024?", MetricaID.OBITOS_TOTAIS),
        ("me mostra quantos morreram no centro", MetricaID.OBITOS_TOTAIS),
        ("quero saber quantos casos tivemos em 2022", MetricaID.CASOS_NOTIFICADOS),
    ])
    def test_coloquialismos_e_abreviacoes(self, pergunta, metrica_esperada):
        consulta, dominios_proibidos, motivo = resolver_consulta_analitica(pergunta)
        assert consulta is not None, f"Falha em '{pergunta}': {motivo}"
        assert not dominios_proibidos
        assert consulta.medida == medida_de(metrica_esperada)


class TestRecusasSemanticasCorretas:
    """Garante que domínios não cobertos pelo catálogo analítico são rejeitados com motivo claro."""

    @pytest.mark.parametrize("pergunta,dominio_esperado", [
        ("quantos vacinados contra covid tivemos?", "vacina"),
        ("qual a cobertura vacinal contra gripe em mossoro?", "vacina"),
        ("quantas doses de vacina foram aplicadas?", "vacina"),
        ("quantos pacientes tinham diabetes?", "comorbidade"),
        ("qual a letalidade entre cardiopatas e hipertensos?", "comorbidade"),
        ("quantos obesos foram internados?", "comorbidade"),
        ("quantas gestantes tiveram srag?", "comorbidade"),
        ("distribuicao de casos por raca ou cor", "raca_etnia"),
        ("quantos medicos e enfermeiros foram internados?", "ocupacao"),
        ("quantos casos na ubs do centro?", "unidade_micro"),
        ("quantos casos no cep 59600-000?", "unidade_micro"),
        ("quantos casos de dengue em 2024?", "outro_agravo"),
    ])
    def test_dominios_nao_suportados_sao_recusados(self, pergunta, dominio_esperado):
        consulta, dominios_proibidos, motivo = resolver_consulta_analitica(pergunta)
        assert consulta is None, f"Consulta deveria ter sido recusada: '{pergunta}'"
        assert motivo == "criterios_nao_atendidos"
        assert dominio_esperado in dominios_proibidos, f"Esperava '{dominio_esperado}' em {dominios_proibidos} para '{pergunta}'"


class TestPerguntasMistas:
    """Verifica perguntas compostas contendo uma parte válida e outra não suportada."""

    def test_pergunta_mista_letalidade_e_vacina(cliente=None):
        from epidemai.analitico import processar_requisicao_analitica

        pergunta = "Taxa de letalidade dos homens com 22 anos em alto do sumare? E qual percentagem de vacina deste grupo?"
        res = processar_requisicao_analitica(pergunta)
        assert res["selo"] in ("DADO", "DADO_PARCIAL", "SEM_RESPOSTA")
        # Deve ter respondido a parte da letalidade
        assert "Letalidade" in res["resposta"]
        assert "ALTO DO SUMARE" in res["resposta"]
        # Deve ter sinalizado a vacina no aviso
        assert "vacina" in res["resposta"].lower()


class TestGroundingConversacionalMultiturno:
    """Valida a continuidade conversacional, ancoragem factual e resolução de elipses em múltiplos turnos."""

    def test_dialogo_multiturno_grounding_e_elipses(self):
        from epidemai.analitico import processar_requisicao_analitica
        from epidemai.estado_conversacional import mesclar_filtros_com_historico

        historico: list[dict[str, str]] = []

        # Turno 1: Recorte específico (Bairro + Sexo + Idade)
        p1 = "Taxa de letalidade dos homens com 22 anos em alto do sumare?"
        c1, sobras1, motivo1 = resolver_consulta_analitica(p1)
        assert c1 is not None
        assert not sobras1
        assert any(c.campo == "bairro" and c.valor == ["ALTO DO SUMARE"] for c in c1.filtros)
        assert any(c.campo == "sexo" and c.valor == "M" for c in c1.filtros)
        assert c1.idade is not None and c1.idade.valor == 22
        assert c1.medida == medida_de(MetricaID.LETALIDADE_ENCERRADOS)

        res1 = processar_requisicao_analitica(p1, historico=historico)
        assert res1["guard"]["aprovado"] is True
        assert "ALTO DO SUMARE" in res1["resposta"]
        assert "Masculino" in res1["resposta"]
        assert "22 anos" in res1["resposta"] or "22" in res1["resposta"]
        assert "21,37%" not in res1["resposta"]  # Não confunde com letalidade municipal acumulada
        assert "0" in res1["resposta"]

        historico.append({"role": "user", "content": p1})
        historico.append({"role": "assistant", "content": res1["resposta"]})

        # Turno 2: Continuação inequívoca, sem introduzir negação ambígua.
        p2 = "E quantos casos?"
        c2, sobras2, elipse2 = mesclar_filtros_com_historico(p2, historico)
        assert elipse2 is True
        assert c2 is not None
        assert not sobras2
        assert any(c.campo == "bairro" and c.valor == ["ALTO DO SUMARE"] for c in c2.filtros)
        assert any(c.campo == "sexo" and c.valor == "M" for c in c2.filtros)
        assert c2.idade is not None and c2.idade.valor == 22
        assert not any(c.campo == "ano_epi" for c in c2.filtros)

        res2 = processar_requisicao_analitica(p2, historico=historico)
        assert res2["selo"] in ("DADO", "DADO_PARCIAL")
        assert res2["guard"]["aprovado"] is True
        assert "ALTO DO SUMARE" in res2["resposta"]
        assert "Masculino" in res2["resposta"]
        assert "22 anos" in res2["resposta"] or "22" in res2["resposta"]
        # Explicação e cartão retornam com precisão 0 casos
        assert "0 casos" in res2["resposta"] or "não há casos" in res2["resposta"]
        sintese2 = res2["resposta"].rsplit("\n\n", 1)[-1]
        assert "2.445" not in sintese2  # Síntese não confunde coorte do bairro com total municipal

        historico.append({"role": "user", "content": p2})
        historico.append({"role": "assistant", "content": res2["resposta"]})

        # Turno 3: Variação de dimensão/atributo ("E mulheres?")
        p3 = "E mulheres?"
        c3, sobras3, elipse3 = mesclar_filtros_com_historico(p3, historico)
        assert elipse3 is True
        assert c3 is not None
        assert not sobras3
        assert any(c.campo == "bairro" and c.valor == ["ALTO DO SUMARE"] for c in c3.filtros)
        assert any(c.campo == "sexo" and c.valor == "F" for c in c3.filtros)
        assert c3.idade is not None and c3.idade.valor == 22

        res3 = processar_requisicao_analitica(p3, historico=historico)
        assert res3["selo"] in ("DADO", "DADO_PARCIAL")
        assert res3["guard"]["aprovado"] is True
        assert "ALTO DO SUMARE" in res3["resposta"]
        assert "Feminino" in res3["resposta"]
        assert "22 anos" in res3["resposta"] or "22" in res3["resposta"]
        assert "0 casos" in res3["resposta"] or "não há casos" in res3["resposta"]

        historico.append({"role": "user", "content": p3})
        historico.append({"role": "assistant", "content": res3["resposta"]})

        # Turno 4: Troca de território ("E no Centro?")
        p4 = "E no Centro?"
        c4, sobras4, elipse4 = mesclar_filtros_com_historico(p4, historico)
        assert elipse4 is True
        assert c4 is not None
        assert not sobras4
        assert any(c.campo == "bairro" and c.valor == ["CENTRO"] for c in c4.filtros)
        assert any(c.campo == "sexo" and c.valor == "F" for c in c4.filtros)
        assert c4.idade is not None and c4.idade.valor == 22

        res4 = processar_requisicao_analitica(p4, historico=historico)
        assert res4["selo"] in ("DADO", "DADO_PARCIAL")
        assert res4["guard"]["aprovado"] is True
        assert "CENTRO" in res4["resposta"]
        assert "Feminino" in res4["resposta"]
        assert "22 anos" in res4["resposta"] or "22" in res4["resposta"]
        assert "0 casos" in res4["resposta"] or "não há casos" in res4["resposta"]
