from experiments.nlu_caminho_b.preflight_dados import verificar_dados


def item(identificador, texto, familia="outra"):
    return {
        "id": identificador,
        "familia_id": familia,
        "entrada": {"pergunta": texto},
    }


def test_rejeita_repeticoes_novas_e_dev_insuficiente():
    treino = [item("base", "Original"), item("cb_trn_1", "Pergunta"),
              item("cb_trn_2", "  PERGUNTA ")]
    dev = [item("dev", "Outra", "dev_b_exec_inedito")]
    erros = verificar_dados(treino, dev)
    assert "adicoes_texto_duplicado" in erros
    assert "dev_quantitativo_insuficiente" in erros


def test_rejeita_colisao_com_treino_e_ids_repetidos():
    treino = [item("base", "Pergunta")]
    dev = [item("mesmo", "pergunta"), item("mesmo", "Outra")]
    erros = verificar_dados(treino, dev)
    assert "treino_dev_texto_compartilhado" in erros
    assert "ids_duplicados" in erros


def test_contagens_validas_nao_provam_aprovacao():
    treino = [item("cb_trn_1", "Treino único")]
    dev = [item(f"dev{i}", f"Pergunta {i}", "dev_b_exec_inedito")
           for i in range(40)]
    assert verificar_dados(treino, dev) == []
