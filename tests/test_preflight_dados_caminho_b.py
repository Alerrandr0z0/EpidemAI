from collections import Counter
import unicodedata

from experiments.nlu_caminho_b.gerar_dados_etapa5 import _gerar_adicionais_treino
from experiments.nlu_caminho_b.preflight_dados import verificar_dados


def item(identificador, texto, familia="outra", decisao="executar"):
    return {
        "id": identificador,
        "familia_id": familia,
        "entrada": {"pergunta": texto},
        "componentes": [{"decisao": decisao}],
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
    dev = [
        item(
            f"dev{i}",
            f"Pergunta {i}",
            "dev_b_exec_inedito" if i < 40 else "outra",
        )
        for i in range(150)
    ]
    assert verificar_dados(treino, dev) == []


def test_preflight_exige_150_itens_e_40_execucoes_unitarias():
    treino = []
    dev = [
        item(
            f"dev{i}",
            f"Pergunta {i}",
            "dev_b_exec_inedito" if i < 40 else "outra",
            decisao="documental" if i == 39 else "executar",
        )
        for i in range(149)
    ]
    erros = verificar_dados(treino, dev)
    assert "dev_tamanho_incorreto" in erros
    assert "dev_quantitativo_insuficiente" in erros


def test_adicionais_treino_tem_200_pares_contrastivos_sem_textos_duplicados():
    itens = _gerar_adicionais_treino()
    assert len(itens) == 1000
    normalizar = lambda texto: " ".join(  # noqa: E731
        unicodedata.normalize("NFKC", texto).casefold().split()
    )
    textos = [normalizar(item.entrada.pergunta) for item in itens]
    assert len(textos) == len(set(textos))

    por_familia_decisao = Counter(
        (item.familia_id, item.componentes[0].decisao)
        for item in itens
        if item.familia_id.startswith("trn_contr_")
    )
    assert sum(por_familia_decisao.values()) == 400
    assert len(por_familia_decisao) == 20
    assert set(por_familia_decisao.values()) == {20}
