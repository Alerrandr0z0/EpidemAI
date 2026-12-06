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


def test_clarificacoes_geradas_nao_preenchem_periodo_ausente():
    itens = _gerar_adicionais_treino()
    clarificacoes = [item for item in itens if item.familia_id == "trn_clar"]
    assert len(clarificacoes) == 100
    assert all("ano de" not in item.entrada.pergunta for item in clarificacoes)


def test_comparacoes_geradas_nao_adicionam_terceiro_ano():
    import re

    itens = _gerar_adicionais_treino()
    comparacoes = [
        item for item in itens
        if item.familia_id == "trn_contr_comparacao"
        and item.componentes[0].decisao == "executar"
    ]
    assert len(comparacoes) == 20
    assert all(re.findall(r"\b20\d{2}\b", item.entrada.pergunta) == ["2021", "2023"]
               for item in comparacoes)


def test_manifesto_gerado_e_aceito_pelo_validador_oficial(tmp_path):
    import json

    from experiments.dataset_analitico.reserva_nlu import verificar_manifesto
    from experiments.nlu_caminho_b.gerar_dados_etapa5 import _salvar_jsonl_e_manifesto

    itens = _gerar_adicionais_treino()[:4]
    dados = tmp_path / "treino.jsonl"
    manifesto = tmp_path / "manifesto.json"
    _salvar_jsonl_e_manifesto(itens, dados, manifesto, "treino")
    assert verificar_manifesto(tmp_path, json.loads(manifesto.read_text()), papel="treino") == [dados]


def test_gerador_nao_sobrescreve_dados_existentes(tmp_path, monkeypatch):
    import pytest

    from experiments.nlu_caminho_b import gerar_dados_etapa5 as gerador

    existente = tmp_path / "treino_caminho_b.jsonl"
    existente.write_text("dados preservados", encoding="utf-8")
    monkeypatch.setattr(gerador, "SAIDA_DIR", tmp_path)
    with pytest.raises(FileExistsError):
        gerador.main()
    assert existente.read_text(encoding="utf-8") == "dados preservados"


def test_adicionais_nao_corrompem_documental_ou_fora_escopo_com_ano():
    import re

    itens = _gerar_adicionais_treino()
    for item in itens:
        q = item.entrada.pergunta
        if item.familia_id == "trn_clar":
            assert not re.search(r"\b20\d{2}\b", q)
        if item.familia_id.startswith("trn_contr_") and item.componentes[0].decisao == "documental":
            assert "no ano de" not in q
        if item.familia_id == "trn_fe_clin_db":
            assert "no ano de" not in q


def test_dev_transferencia_b_passa_preflight_e_nao_sobrepoe_variaveis_contrastivas():
    from experiments.nlu_caminho_b.gerar_dados_etapa5 import _gerar_dev_transferencia_b

    dev = _gerar_dev_transferencia_b()
    dev_dicts = [item.model_dump() for item in dev]
    assert verificar_dados([], dev_dicts) == []
    ineditos = [item for item in dev if item.familia_id == "dev_b_exec_inedito"]
    assert len(ineditos) == 40
    termos_contrastivos = (
        "custo hospitalar", "diária hospitalar", "tempo mediano de espera", "triagem",
        "leitos uti", "leitos clinicos", "rt-pcr", "exceto obitos", "sem obitos",
        "letalidade", "sequela neurologica", "reinternac", "escolaridade",
    )
    for item in ineditos:
        q = item.entrada.pergunta.lower()
        assert not any(t in q for t in termos_contrastivos), f"Sobreposição em {item.id}: {q}"


def test_dose_v2_especificacao_completa_e_disjuncao():
    from difflib import SequenceMatcher
    import re
    from experiments.nlu_caminho_b.gerar_dados_etapa5 import (
        _gerar_dev_transferencia_b,
        _gerar_dose_v2,
        _norm,
    )

    dose_v2 = _gerar_dose_v2()
    assert len(dose_v2) == 250
    assert all(item.id.startswith("cb_trn2_") and item.familia_id.startswith("trn2_") for item in dose_v2)
    textos_norm = [_norm(item.entrada.pergunta) for item in dose_v2]
    assert len(textos_norm) == len(set(textos_norm))

    multis = [item for item in dose_v2 if item.familia_id.startswith("trn2_multi_")]
    assert len(multis) == 110
    fams_multi = Counter(item.familia_id for item in multis)
    assert len(fams_multi) == 6 and set(fams_multi.values()) == {10, 20}
    assert fams_multi["trn2_multi_exec_doc"] == 10
    for item in multis:
        for comp in item.componentes[:-1]:
            assert not comp.trecho.texto.rstrip().endswith(("?", "."))
        for comp in item.componentes:
            if comp.decisao == "clarificar":
                assert not re.search(r"\b20\d{2}\b", comp.trecho.texto)

    contr = [item for item in dose_v2 if item.familia_id.startswith("trn2_contr_")]
    assert len(contr) == 50
    pii_temp = [item for item in dose_v2 if item.familia_id == "trn2_nr_pii_temporal"]
    assert len(pii_temp) == 40
    assert all(item.componentes[0].decisao == "nao_respondível" for item in pii_temp)
    assert all(
        re.search(r"\b20\d{2}\b", item.entrada.pergunta) or "neste ano" in item.entrada.pergunta
        for item in pii_temp
    )
    clar_sem_agravo = [item for item in dose_v2 if item.familia_id == "trn2_clar_sem_agravo"]
    assert len(clar_sem_agravo) == 20
    assert all(not re.search(r"\b20\d{2}\b", item.entrada.pergunta) for item in clar_sem_agravo)
    termos_dev_inedito = ("homens e mulheres", "hemólise", "apgar", "cesáreo", "mortalidade infantil", "mortalidade materna", "baixo peso")
    for item in contr:
        if item.componentes[0].decisao == "executar":
            q = item.entrada.pergunta.lower()
            assert not any(t in q for t in termos_dev_inedito)

    dev_norm = [_norm(d.entrada.pergunta) for d in _gerar_dev_transferencia_b()]
    for q_v2 in textos_norm:
        for q_dev in dev_norm:
            assert SequenceMatcher(None, q_v2, q_dev).ratio() < 0.85


def test_dose_v2_remove_composicoes_com_equivalencia_semantica_confirmada():
    from experiments.nlu_caminho_b.gerar_dados_etapa5 import _gerar_dose_v2

    ids = {item.id for item in _gerar_dose_v2()}

    assert all(f"cb_trn2_{i:04d}" not in ids for i in range(40, 50))
    assert all(f"cb_trn2_{i:04d}" in ids for i in range(50, 60))


def test_dose_v2_novos_moldes_evitem_ambiguidades_e_pistas_artificiais():
    from experiments.nlu_caminho_b.gerar_dados_etapa5 import _gerar_dose_v2

    itens = _gerar_dose_v2()
    por_id = {item.id: item for item in itens}
    assert "média" in por_id["cb_trn2_0194"].entrada.pergunta
    executaveis = [x.entrada.pergunta.lower() for x in itens if x.familia_id == "trn2_exec_sem_agravo"]
    assert all("total de fichas registradas" not in q and "total atendimentos notificados" not in q for q in executaveis)
    assert all("doses foram aplicadas" not in q for q in executaveis)
    booleanos = [x.entrada.pergunta.lower() for x in itens if x.familia_id == "trn2_exec_booleano"]
    assert any("somente ativos" in q for q in booleanos)
    assert any("incluindo inativos" in q for q in booleanos)
    assert any("apenas_ativos true" in q for q in booleanos)
    assert any("apenas_ativos false" in q for q in booleanos)
    clarificar = [x.entrada.pergunta.lower() for x in itens if x.familia_id == "trn2_clar_sem_agravo"]
    assert all("(" not in q and "sem informar o ano" not in q and "sem definir o período" not in q for q in clarificar)


def test_gerador_dose_v2_tem_uma_unica_definicao():
    import ast
    from pathlib import Path

    from experiments.nlu_caminho_b import gerar_dados_etapa5

    arvore = ast.parse(Path(gerar_dados_etapa5.__file__).read_text(encoding="utf-8"))
    assert sum(
        isinstance(no, ast.FunctionDef) and no.name == "_gerar_dose_v2"
        for no in arvore.body
    ) == 1


def test_dose_v2_reproduz_snapshot_semantico_congelado():
    import hashlib
    import json
    from pathlib import Path

    from experiments.nlu_caminho_b.gerar_dados_etapa5 import _gerar_dose_v2

    diretorio = (
        Path(__file__).resolve().parents[1]
        / "experiments/nlu_caminho_b/dados_etapa5"
        / "dose_v2_corrigida_semantica_20261205"
    )
    manifesto = json.loads(
        (diretorio / "manifesto_dose_v2_corrigida.json").read_text(encoding="utf-8")
    )["arquivos"][0]
    caminho = diretorio / manifesto["caminho"]
    dados = caminho.read_bytes()
    esperado = [json.loads(linha) for linha in dados.splitlines() if linha.strip()]

    assert hashlib.sha256(dados).hexdigest() == manifesto["sha256"]
    assert [item.model_dump() for item in _gerar_dose_v2()] == esperado


def test_qualidade_estrutural_rejeita_bugs_reais_dose_v2_e_dev_legado():
    import json
    from pathlib import Path

    from experiments.nlu_caminho_b.gerar_dados_etapa5 import _gerar_dev_transferencia_b
    from experiments.nlu_caminho_b.preflight_dados import verificar_qualidade_estrutural

    dose_path = (
        Path(__file__).resolve().parents[1]
        / "experiments/nlu_caminho_b/dados_etapa5"
        / "dose_v2_corrigida_semantica_20261205/treino_dose_v2_corrigida.jsonl"
    )
    treino_dose_v2 = [json.loads(ln) for ln in dose_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_legado = [item.model_dump() for item in _gerar_dev_transferencia_b()]

    erros = verificar_qualidade_estrutural(treino_dose_v2, dev_legado)
    assert "conector_duplicado" in erros
    assert "span_inicia_com_conector" in erros
    assert "pontuacao_seguida_de_conector_minusculo" in erros
    assert "span_borda_pontuacao_interna" in erros
    assert "dev_arestas_insuficientes" in erros


def test_qualidade_estrutural_aceita_conjunto_limpo():
    from experiments.nlu_caminho_b.gerar_dados_etapa5 import _item_multi
    from experiments.nlu_caminho_b.preflight_dados import verificar_qualidade_estrutural

    treino = [
        _item_multi(
            "trn_limpo_1",
            "fam_a",
            [("Quantos casos de dengue houve em SP em 2023", "executar", []), ("qual o protocolo", "documental", ["c0"])],
            ligador=" e ",
        ).model_dump(),
        _item_multi(
            "trn_limpo_2",
            "fam_b",
            [("O que é zika", "documental", []), ("quais os sinais de alarme", "documental", ["c0"])],
            ligador=", e ",
        ).model_dump(),
    ]
    dev = [
        _item_multi(
            f"dev_limpo_{i}",
            "fam_dev",
            [
                ("Quantos casos de sarampo houve em RJ em 2022", "executar", []),
                ("Quais as medidas de bloqueio", "documental", ["c0"]),
            ],
            ligador="? " if i % 2 == 0 else "; ",
        ).model_dump()
        for i in range(25)
    ]

    assert verificar_qualidade_estrutural(treino, dev, min_arestas_dev=25) == []


def test_qualidade_estrutural_rejeita_trecho_desalinhado():
    from experiments.nlu_caminho_b.preflight_dados import verificar_qualidade_estrutural

    item_errado = {
        "id": "x1",
        "familia_id": "f1",
        "entrada": {"pergunta": "Quantos casos de dengue houve em SP?"},
        "componentes": [
            {
                "id": "c0",
                "trecho": {"fonte": "pergunta", "inicio": 0, "fim": 10, "texto": "texto diferente"},
                "decisao": "clarificar",
                "depende_de": [],
            }
        ],
    }
    assert "trecho_nao_alinhado_pergunta" in verificar_qualidade_estrutural([item_errado], [], min_arestas_dev=0)
