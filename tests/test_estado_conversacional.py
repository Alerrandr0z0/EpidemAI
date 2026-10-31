from epidemai.estado_conversacional import (
    ContextoAtivo,
    detectar_elipse,
    extrair_contexto_ativo,
    mesclar_filtros_com_historico,
    resolver_turno_com_historico,
)
from epidemai.intencao import medida_de
from epidemai.query_spec import QuerySpec
from epidemai.vocabulario import DimensaoID, MetricaID


def test_elipse_herda_filtros_e_materializa_spec():
    historico = [{"role": "user", "content": "quantos casos no Centro em 2023?"}]
    res = resolver_turno_com_historico("e em mulheres?", historico)
    assert isinstance(res.spec, QuerySpec)
    assert any(c.campo == "bairro" for c in res.spec.filtros)
    assert any(c.campo == "sexo" and c.valor == "F" for c in res.spec.filtros)



def test_heranca_elipse_em_todos_os_anos():
    historico = [
        {"role": "user", "content": "Taxa de letalidade dos homens com 22 anos em alto do sumare?"},
        {"role": "assistant", "content": "### 📊 Vigilância Epidemiológica de SRAG\n*Bairro: ALTO DO SUMARE · Sexo: Masculino · Idade: 22 anos*..."},
    ]
    pergunta_atual = "Em todos os anos não há nenhum caso??"
    consulta, sobras, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)

    assert eh_elipse is True
    assert consulta is not None
    assert any(c.campo == "bairro" and c.valor == ["ALTO DO SUMARE"] for c in consulta.filtros)
    assert any(c.campo == "sexo" and c.valor == "M" for c in consulta.filtros)
    assert consulta.idade is not None and consulta.idade.valor == 22
    assert not any(c.campo == "ano_epi" for c in consulta.filtros)


def test_substituicao_atributo_e_mulheres():
    historico = [
        {"role": "user", "content": "Quantos casos de homens de 22 anos no Alto do Sumaré?"},
        {"role": "assistant", "content": "..."},
    ]
    pergunta_atual = "E mulheres?"
    consulta, sobras, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)

    assert eh_elipse is True
    assert consulta is not None
    assert any(c.campo == "bairro" and c.valor == ["ALTO DO SUMARE"] for c in consulta.filtros)
    assert any(c.campo == "sexo" and c.valor == "F" for c in consulta.filtros)
    assert consulta.idade is not None and consulta.idade.valor == 22


def test_pergunta_completa_substitui_contexto():
    historico = [
        {"role": "user", "content": "Quantos casos de homens de 22 anos no Alto do Sumaré?"},
        {"role": "assistant", "content": "..."},
    ]
    pergunta_atual = "Quantos casos no Centro em 2024?"
    consulta, sobras, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)

    assert eh_elipse is False
    assert consulta is not None
    assert any(c.campo == "bairro" and c.valor == ["CENTRO"] for c in consulta.filtros)
    assert any(c.campo == "ano_epi" and c.valor == [2024] for c in consulta.filtros)
    assert not any(c.campo == "sexo" for c in consulta.filtros)
    assert consulta.idade is None


def test_detectar_elipse_padroes():
    assert detectar_elipse("E no Centro?") is True
    assert detectar_elipse("E mulheres?") is True
    assert detectar_elipse("Em todos os anos não há nenhum caso??") is True
    assert detectar_elipse("Qualquer ano?") is True
    assert detectar_elipse("Tem algum?") is True
    assert detectar_elipse("E em 2023?") is True
    assert detectar_elipse("Quantos casos de SRAG foram notificados no município de Mossoró no ano de 2023?") is False
    # Perguntas clínicas/profiláticas ou interrogativas abertas não são elipses analíticas
    assert detectar_elipse("E como prevenir?") is False
    assert detectar_elipse("E qual o tratamento?") is False
    assert detectar_elipse("E quais os principais sintomas?") is False
    assert detectar_elipse("E o que diz o protocolo?") is False


def test_pergunta_completa_com_ano_e_metrica_nao_eh_elipse():
    """I2: pergunta completa com ano e métrica próprios não pode herdar
    silenciosamente filtros antigos (risco de coorte errada)."""
    historico = [
        {"role": "user", "content": "Quantos casos de homens de 22 anos no Alto do Sumaré em 2022?"},
        {"role": "assistant", "content": "..."},
    ]
    consulta, _, eh_elipse = mesclar_filtros_com_historico(
        "Em 2023 quantos casos de SRAG houve?", historico
    )
    assert eh_elipse is False
    assert consulta is not None
    assert not any(c.campo == "bairro" for c in consulta.filtros)
    assert not any(c.campo == "sexo" for c in consulta.filtros)
    assert consulta.idade is None
    assert any(c.campo == "ano_epi" and c.valor == [2023] for c in consulta.filtros)


def test_metrica_solta_com_ano_nao_eh_elipse():
    """I2: 'obitos em 2023?' tem conteúdo analítico próprio (métrica + ano)
    e não deve ser tratado como elipse com herança de coorte."""
    historico = [
        {"role": "user", "content": "Quantos casos de homens de 22 anos no Alto do Sumaré em 2022?"},
        {"role": "assistant", "content": "..."},
    ]
    _, _, eh_elipse = mesclar_filtros_com_historico("obitos em 2023?", historico)
    assert eh_elipse is False


def test_fragments_sem_conteudo_analitico_continuam_elipse():
    """Continuidades genuínas (fragmento curto, sem métrica própria) seguem elipse."""
    assert detectar_elipse("no Centro?") is True
    assert detectar_elipse("em 2023?") is True
    assert detectar_elipse("com gravidade leve?") is True
    assert detectar_elipse("E mulheres?") is True
    assert detectar_elipse("E no Centro?") is True
    assert detectar_elipse("Em todos os anos não há nenhum caso??") is True


def test_extrair_contexto_ativo_vazio():
    assert extrair_contexto_ativo(None) is None
    assert extrair_contexto_ativo([]) is None
    assert extrair_contexto_ativo([{"role": "user", "content": "Olá, tudo bem?"}]) is None


def test_replay_multi_turnos_acumulativo():
    historico = [
        {"role": "user", "content": "Quantos casos de homens no Alto do Sumaré em 2024?"},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": "E com 22 anos?"},
        {"role": "assistant", "content": "..."},
    ]
    pergunta_atual = "E mulheres?"
    consulta, sobras, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)

    assert eh_elipse is True
    assert consulta is not None
    assert any(c.campo == "bairro" and c.valor == ["ALTO DO SUMARE"] for c in consulta.filtros)
    assert any(c.campo == "ano_epi" and c.valor == [2024] for c in consulta.filtros)
    assert consulta.idade is not None and consulta.idade.valor == 22
    assert any(c.campo == "sexo" and c.valor == "F" for c in consulta.filtros)


def test_limpeza_explicita_anos_quando_havia_ano_anterior():
    historico = [
        {"role": "user", "content": "Quantos casos de homens de 22 anos no Alto do Sumaré em 2024?"},
        {"role": "assistant", "content": "..."},
    ]
    pergunta_atual = "Em todos os anos?"
    consulta, sobras, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)

    assert eh_elipse is True
    assert consulta is not None
    assert any(c.campo == "bairro" and c.valor == ["ALTO DO SUMARE"] for c in consulta.filtros)
    assert any(c.campo == "sexo" and c.valor == "M" for c in consulta.filtros)
    assert consulta.idade is not None and consulta.idade.valor == 22
    assert not any(c.campo == "ano_epi" for c in consulta.filtros)


def test_dominio_proibido_na_elipse():
    historico = [
        {"role": "user", "content": "Quantos casos no Alto do Sumaré?"},
        {"role": "assistant", "content": "..."},
    ]
    pergunta_atual = "E a taxa de vacinação?"
    consulta, dominios_proibidos, eh_elipse = mesclar_filtros_com_historico(pergunta_atual, historico)

    assert eh_elipse is True
    assert consulta is None
    assert "vacina" in dominios_proibidos


def test_contexto_ativo_propriedades():
    historico = [
        {"role": "user", "content": "Quantos casos de mulheres de 30 anos no Centro em 2023?"},
        {"role": "assistant", "content": "..."},
    ]
    contexto = extrair_contexto_ativo(historico)
    assert contexto is not None
    assert isinstance(contexto, ContextoAtivo)
    assert contexto.bairros == ["CENTRO"]
    assert contexto.sexo == "F"
    assert contexto.idade_anos == 30
    assert contexto.anos_epi == [2023]


def test_extrair_contexto_ativo_preserva_parte_analitica_de_turno_misto():
    from epidemai.vocabulario import MetricaID

    historico = [
        {
            "role": "user",
            "content": "Qual a letalidade de SRAG em mulheres na Nova Betânia? E a vacinação?",
        },
        {"role": "assistant", "content": "### ..."},
    ]
    ctx = extrair_contexto_ativo(historico)

    assert ctx is not None
    assert ctx.bairros == ["NOVA BETANIA"]
    assert ctx.sexo == "F"
    assert ctx.metrica == MetricaID.LETALIDADE_ENCERRADOS


def test_extrair_contexto_ativo_nao_apaga_contexto_com_clausula_nao_suportada():
    historico = [
        {"role": "user", "content": "Quantos casos de mulheres na Nova Betânia?"},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": "E a vacinação?"},
    ]
    ctx = extrair_contexto_ativo(historico)

    assert ctx is not None
    assert ctx.bairros == ["NOVA BETANIA"]
    assert ctx.sexo == "F"


def test_continuacao_por_dimensao_herda_escopo_e_limpa_filtro():
    from epidemai.vocabulario import DimensaoID
    from epidemai.estado_conversacional import resolver_turno_com_historico

    historico = [
        {"role": "user", "content": "Quantos casos de mulheres na Nova Betânia?"},
        {"role": "assistant", "content": "..."},
    ]
    res = resolver_turno_com_historico("Qual a distribuição por sexo?", historico)

    assert res.eh_continuacao is True
    assert res.eh_elipse is False
    assert res.spec is not None
    assert res.spec.dimensoes == [DimensaoID.SEXO]
    assert not any(c.campo == "sexo" for c in res.spec.filtros)
    assert any(c.campo == "bairro" and c.valor == ["NOVA BETANIA"] for c in res.spec.filtros)


def test_continuacao_escalar_herda_escopo():
    from epidemai.vocabulario import MetricaID
    from epidemai.estado_conversacional import resolver_turno_com_historico

    historico = [
        {"role": "user", "content": "Quantos casos de mulheres na Nova Betânia?"},
        {"role": "assistant", "content": "..."},
    ]
    res = resolver_turno_com_historico("Qual o total de casos?", historico)

    assert res.eh_continuacao is True
    assert res.spec is not None
    assert res.spec.medida == medida_de(MetricaID.CASOS_NOTIFICADOS)
    assert res.spec.dimensoes == []
    assert any(c.campo == "bairro" and c.valor == ["NOVA BETANIA"] for c in res.spec.filtros)
    assert any(c.campo == "sexo" and c.valor == "F" for c in res.spec.filtros)


def test_escopo_explicito_reseta_contexto():
    from epidemai.estado_conversacional import resolver_turno_com_historico

    historico = [
        {"role": "user", "content": "Quantos casos de mulheres na Nova Betânia?"},
        {"role": "assistant", "content": "..."},
    ]
    res = resolver_turno_com_historico("Qual a distribuição por sexo em 2023?", historico)

    assert res.eh_continuacao is False
    assert res.spec is not None
    assert not any(c.campo == "bairro" for c in res.spec.filtros)
    assert not any(c.campo == "sexo" for c in res.spec.filtros)
    assert any(c.campo == "ano_epi" and c.valor == [2023] for c in res.spec.filtros)


def test_pergunta_conceitual_ou_documental_nao_e_continuacao():
    from epidemai.estado_conversacional import resolver_turno_com_historico

    historico = [
        {"role": "user", "content": "Quantos casos de mulheres na Nova Betânia?"},
        {"role": "assistant", "content": "..."},
    ]
    for pergunta in ("O que é letalidade?", "Qual o tratamento da SRAG?"):
        res = resolver_turno_com_historico(pergunta, historico)
        assert res.eh_continuacao is False





# ---------- rastreamento de tópico epidemiológico ativo ----------

from epidemai.estado_conversacional import extrair_topico_ativo


def test_topico_padrao_sem_historico():
    assert extrair_topico_ativo(None) == "SRAG"
    assert extrair_topico_ativo([]) == "SRAG"


def test_topico_padrao_historico_so_assistente():
    hist = [{"role": "assistant", "content": "Resposta sobre notificações."}]
    assert extrair_topico_ativo(hist) == "SRAG"


def test_topico_dengue_detectado():
    hist = [{"role": "user", "content": "Quantos casos de dengue em 2024?"}]
    assert extrair_topico_ativo(hist) == "Dengue"


def test_topico_covid_detectado():
    hist = [{"role": "user", "content": "Quais os sintomas da covid-19?"}]
    assert extrair_topico_ativo(hist) == "COVID-19"


def test_topico_influenza_detectado_como_entidade_propria():
    hist = [{"role": "user", "content": "Como tratar a influenza sazonal?"}]
    assert extrair_topico_ativo(hist) == "Influenza"


def test_topico_gripe_colapsa_em_influenza():
    hist = [{"role": "user", "content": "Casos de gripe em Mossoró?"}]
    assert extrair_topico_ativo(hist) == "Influenza"


def test_topico_atualiza_para_mais_recente():
    hist = [
        {"role": "user", "content": "Quais casos de SRAG em Mossoró?"},
        {"role": "assistant", "content": "215 casos."},
        {"role": "user", "content": "E na dengue, quais os sintomas?"},
    ]
    assert extrair_topico_ativo(hist) == "Dengue"


def test_topico_srag_permanece_sem_troca():
    hist = [
        {"role": "user", "content": "Quais os critérios de SRAG?"},
        {"role": "assistant", "content": "SRAG é definido como..."},
        {"role": "user", "content": "E quando coletar amostras?"},
    ]
    assert extrair_topico_ativo(hist) == "SRAG"


def test_topico_leptospirose():
    hist = [{"role": "user", "content": "O que causa leptospirose?"}]
    assert extrair_topico_ativo(hist) == "Leptospirose"


def test_topico_consegue_voltar_para_srag_apos_dengue():
    hist = [
        {"role": "user", "content": "Quantos casos de dengue?"},
        {"role": "assistant", "content": "Dengue não está nos dados locais."},
        {"role": "user", "content": "Voltando a SRAG, quais os critérios?"},
    ]
    assert extrair_topico_ativo(hist) == "SRAG"


def test_topico_multiplos_agravos_na_mesma_frase_escolhe_ultimo():
    hist = [
        {"role": "user", "content": "Estávamos falando de dengue, mas e a leptospirose?"}
    ]
    assert extrair_topico_ativo(hist) == "Leptospirose"
