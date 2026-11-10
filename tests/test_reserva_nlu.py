import hashlib
from pathlib import Path

import pytest

from experiments.dataset_analitico.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from experiments.dataset_analitico.reserva_nlu import validar_revisoes, verificar_manifesto

PERGUNTA = "Óbito em SP e casos por mês"


def componente(id_: str, texto: str, inicio: int, fim: int) -> ComponenteNLU:
    return ComponenteNLU(
        id=id_, trecho=Trecho(fonte="pergunta", inicio=inicio, fim=fim, texto=texto),
        decisao="executar", depende_de=[],
    )


def anotacao(id_: str = "exemplo-1", familia_id: str = "fam-1",
             componentes: list[ComponenteNLU] | None = None) -> AnotacaoNLU:
    return AnotacaoNLU(
        versao="1.0.0", id=id_, familia_id=familia_id,
        entrada=EntradaNLU(pergunta=PERGUNTA, historico=[]),
        componentes=componentes or [componente("c1", "Óbito", 0, 5)],
        esclarecimento=None,
    )


def revisao(**mudancas) -> dict:
    dados = dict(
        id="exemplo-1", autor="autor-a", revisor="revisor-b", revisao_cega=True,
        desacordo=False, adjudicador=None, decisao_humana="executar",
        componente_indice="c1",
    )
    dados.update(mudancas)
    return dados


def test_revisao_nao_e_autoaprovada():
    assert validar_revisoes([anotacao()], [revisao()])["aprovados"] == ["exemplo-1"]

    pendentes = [
        revisao(revisor=""),
        revisao(revisor="autor-a"),
        revisao(revisao_cega=False),
        revisao(desacordo=True, adjudicador=None, decisao_humana="clarificar"),
    ]
    for registro in pendentes:
        resultado = validar_revisoes([anotacao()], [registro])
        assert resultado["aprovados"] == []
        assert resultado["pendentes"][0]["id"] == "exemplo-1"

    assert validar_revisoes([anotacao()], [])["pendentes"][0]["id"] == "exemplo-1"
    adjudicada = validar_revisoes(
        [anotacao()],
        [revisao(desacordo=True, adjudicador="adjudicador-c", decisao_humana="executar")],
    )
    assert adjudicada["aprovados"] == ["exemplo-1"]


def test_revisao_inconsistente_e_erro():
    casos = [
        revisao(componente_indice="inexistente"),
        revisao(decisao_humana="inventada"),
        revisao(decisao_humana="clarificar", desacordo=False),
        revisao(adjudicador="autor-a", desacordo=True, decisao_humana="clarificar"),
        revisao(adjudicador="revisor-b", desacordo=True, decisao_humana="clarificar"),
    ]
    for registro in casos:
        resultado = validar_revisoes([anotacao()], [registro])
        assert resultado["aprovados"] == []
        assert resultado["erros"], registro

    duplicada = validar_revisoes([anotacao()], [revisao(), revisao(revisor="outro")])
    assert duplicada["erros"]


def test_familia_nao_infla_contagem():
    a = anotacao("exemplo-1", "fam-1")
    b = anotacao("exemplo-2", "fam-1")
    resultado = validar_revisoes(
        [a, b],
        [revisao(id="exemplo-1"), revisao(id="exemplo-2")],
    )

    assert resultado["erros"]
    assert sum(resultado["familias_por_decisao"].values()) == 0

    dois_componentes = anotacao(componentes=[componente("c1", "Óbito", 0, 5), componente("c2", "SP", 9, 11)])
    resultado = validar_revisoes(
        [dois_componentes],
        [revisao(componente_indice="c2")],
    )
    assert resultado["erros"]


def escrever(base: Path, caminho: str, conteudo: bytes) -> str:
    destino = base / caminho
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(conteudo)
    return hashlib.sha256(conteudo).hexdigest()


def manifesto(*entradas: dict) -> dict:
    return {"versao": "1.0.0", "arquivos": list(entradas)}


def entrada(caminho: str, sha: str, *, papel: str = "treino", ids: list[str] | None = None,
            familias: list[str] | None = None) -> dict:
    return {
        "papel": papel, "caminho": caminho, "sha256": sha,
        "ids": ids or ["e1"], "familias": familias or ["f1"],
    }


def test_manifesto_antes_de_abrir_modelo(tmp_path):
    base = tmp_path / "dados"
    base.mkdir()
    sha = escrever(base, "treino/a.jsonl", b'{"id":"e1"}\n')
    valido = manifesto(entrada("treino/a.jsonl", sha))

    caminhos = verificar_manifesto(base, valido, papel="treino")
    assert [p.name for p in caminhos] == ["a.jsonl"]

    with pytest.raises(ValueError):
        verificar_manifesto(base, manifesto(entrada("treino/a.jsonl", "0" * 64)), papel="treino")
    with pytest.raises(ValueError):
        verificar_manifesto(base, manifesto(entrada("/etc/passwd", sha)), papel="treino")
    with pytest.raises(ValueError):
        verificar_manifesto(base, manifesto(entrada("../fora.jsonl", sha)), papel="treino")
    with pytest.raises(ValueError):
        verificar_manifesto(base, manifesto(entrada("treino/a.jsonl", sha, papel="confirmatorio")), papel="desenvolvimento")
    with pytest.raises(ValueError):
        verificar_manifesto(
            base,
            manifesto(
                entrada("treino/a.jsonl", sha),
                entrada("treino/a.jsonl", sha, papel="confirmatorio", ids=["e2"]),
            ),
            papel="treino",
        )

    externo = tmp_path / "externo.jsonl"
    externo.write_bytes(b"externo")
    link = base / "treino" / "link.jsonl"
    link.symlink_to(externo)
    with pytest.raises(ValueError):
        verificar_manifesto(base, manifesto(entrada("treino/link.jsonl", hashlib.sha256(b"externo").hexdigest())), papel="treino")


def test_manifesto_nao_abre_outro_papel(tmp_path, monkeypatch):
    sha = escrever(tmp_path, "treino.jsonl", b"treino")
    original = Path.read_bytes

    def protegido(path):
        assert path.name != "selado.jsonl", "tentou abrir reserva"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", protegido)
    m = manifesto(entrada("treino.jsonl", sha),
                  entrada("selado.jsonl", "a" * 64, papel="confirmatorio", ids=["e2"], familias=["f2"]))
    assert verificar_manifesto(tmp_path, m, papel="treino") == [tmp_path / "treino.jsonl"]


def test_revisao_ia_libera_so_exploratorio_com_proveniencia():
    import hashlib
    a = anotacao()
    sha = hashlib.sha256(a.model_dump_json().encode()).hexdigest()
    registro = revisao()
    registro.pop("decisao_humana")
    registro.update(tipo_revisor="ia", decisao_ia="executar", modelo_revisor="modelo-teste",
                    anotacao_sha256=sha)
    resultado = validar_revisoes([a], [registro], modo="ia_exploratoria")
    assert resultado["aprovados"] == []
    assert resultado["exploratorios"] == ["exemplo-1"]
    assert sum(resultado["familias_por_decisao"].values()) == 0
    assert validar_revisoes([a], [registro])["exploratorios"] == []
    alterado = {**registro, "anotacao_sha256": "0" * 64}
    assert validar_revisoes([a], [alterado], modo="ia_exploratoria")["erros"]


def test_id_duplicado_nao_aprova_duas_vezes():
    resultado = validar_revisoes([anotacao(), anotacao()], [revisao()])
    assert resultado["aprovados"] == []
    assert resultado["erros"]
    resultado = validar_revisoes([anotacao(familia_id="f1"), anotacao(familia_id="f2")], [revisao()])
    assert resultado["aprovados"] == []
    assert resultado["erros"]


def test_adjudicacao_divergente_exige_atualizar_anotacao():
    resultado = validar_revisoes([anotacao()], [revisao(desacordo=True, adjudicador="terceiro",
                                                      decisao_humana="clarificar")])
    assert resultado["aprovados"] == []
    assert resultado["erros"]


def revisao_ia(a, **mudancas):
    registro = revisao(id=a.id)
    registro.pop("decisao_humana")
    registro.update(tipo_revisor="ia", decisao_ia="executar", modelo_revisor="modelo-teste",
                    anotacao_sha256=hashlib.sha256(a.model_dump_json().encode()).hexdigest())
    registro.update(mudancas)
    return registro


def test_familias_ia_duplicadas_nao_sao_liberadas():
    a, b = anotacao("e1", "f"), anotacao("e2", "f")
    resultado = validar_revisoes([a, b], [revisao_ia(a), revisao_ia(b)], modo="ia_exploratoria")
    assert resultado["exploratorios"] == []
    assert len(resultado["erros"]) == 2
    resultado = validar_revisoes([a, a], [revisao_ia(a)], modo="ia_exploratoria")
    assert resultado["exploratorios"] == []
    assert resultado["erros"]


def test_desacordo_ia_exige_resolucao_e_terceiro_contexto():
    a = anotacao()
    registro = revisao_ia(a, desacordo=True, adjudicador="terceiro")
    resultado = validar_revisoes([a], [registro], modo="ia_exploratoria")
    assert resultado["exploratorios"] == []
    assert resultado["pendentes"]
    registro.update(resolucao="Conferidos trecho e fonte; decisão executar mantida.",
                    contexto_autor="sessao-a", contexto_revisor="sessao-b",
                    contexto_adjudicador="sessao-c", modelo_adjudicador="modelo-teste")
    assert validar_revisoes([a], [registro], modo="ia_exploratoria")["exploratorios"] == [a.id]
    registro["contexto_adjudicador"] = "sessao-b"
    assert validar_revisoes([a], [registro], modo="ia_exploratoria")["exploratorios"] == []


def test_revisao_global_sem_indice_ficticio():
    a = AnotacaoNLU(
        versao="1.0.0", id="global", familia_id="fam-global",
        entrada=EntradaNLU(pergunta="E destes quais?", historico=[]),
        componentes=[], esclarecimento="A qual grupo você se refere?",
    )
    r = revisao_ia(a, componente_indice=None, decisao_ia=None,
                   esclarecimento_ia=a.esclarecimento,
                   contexto_autor="autor-sessao", contexto_revisor="revisor-sessao")
    resultado = validar_revisoes([a], [r], modo="ia_exploratoria", finalidade="corpus",
                                particoes={a.id: "treino"})
    assert resultado["exploratorios"] == [a.id]
    assert resultado["revisoes_cadeia"] == [a.id]
    assert resultado["elegiveis_primarios"] == []
    assert not resultado["erros"]
    falso = {**r, "componente_indice": "inventado"}
    assert validar_revisoes([a], [falso], modo="ia_exploratoria", finalidade="corpus",
                             particoes={a.id: "treino"})["erros"]
    divergente = {**r, "esclarecimento_ia": "Outro esclarecimento"}
    assert validar_revisoes([a], [divergente], modo="ia_exploratoria", finalidade="corpus",
                             particoes={a.id: "treino"})["erros"]


def test_variantes_de_treino_nao_inflam_amostra():
    a, b = anotacao("e1", "f"), anotacao("e2", "f")
    revisoes = [revisao_ia(item, contexto_autor="autor-sessao", contexto_revisor="revisor-sessao")
                for item in (a, b)]
    corpus = validar_revisoes([a, b], revisoes, modo="ia_exploratoria", finalidade="corpus",
                              particoes={"e1": "treino", "e2": "treino"})
    assert corpus["exploratorios"] == ["e1", "e2"]
    assert corpus["elegiveis_primarios"] == []
    assert sum(corpus["familias_por_decisao"].values()) == 0
    assert not corpus["erros"]
    amostra = validar_revisoes([a, b], revisoes, modo="ia_exploratoria",
                               finalidade="amostra_primaria")
    assert len(amostra["erros"]) == 2
    cruzadas = validar_revisoes([a, b], revisoes, modo="ia_exploratoria", finalidade="corpus",
                                particoes={"e1": "treino", "e2": "confirmatorio"})
    assert cruzadas["exploratorios"] == []
    assert len(cruzadas["erros"]) == 2
    with pytest.raises(ValueError, match="partições"):
        validar_revisoes([a, b], revisoes, modo="ia_exploratoria", finalidade="corpus")


def test_revisao_corpus_exige_contextos_ia_distintos():
    a = anotacao()
    for contextos in ({}, {"contexto_autor": "igual", "contexto_revisor": "igual"}):
        resultado = validar_revisoes([a], [revisao_ia(a, **contextos)], modo="ia_exploratoria",
                                    finalidade="corpus", particoes={a.id: "treino"})
        assert not resultado["exploratorios"]
        assert resultado["pendentes"]


def test_corpus_admite_piloto_sem_trata_lo_como_amostra_primaria():
    a = anotacao()
    r = revisao_ia(a, contexto_autor="sessao-a", contexto_revisor="sessao-b")
    resultado = validar_revisoes([a], [r], modo="ia_exploratoria", finalidade="corpus",
                                particoes={a.id: "piloto"})
    assert resultado["exploratorios"] == [a.id]
    assert resultado["elegiveis_primarios"] == []


def test_identidades_e_contextos_nao_se_distinguem_so_por_espacos():
    a = anotacao()
    mesma_pessoa = revisao_ia(a, revisor=" autor-a ")
    assert validar_revisoes([a], [mesma_pessoa], modo="ia_exploratoria")["pendentes"]
    mesmo_terceiro = revisao_ia(a, desacordo=True, adjudicador=" terceiro ",
                                resolucao="resolução fixture", modelo_adjudicador="fixture",
                                contexto_autor="sessao-a", contexto_revisor="sessao-b",
                                contexto_adjudicador=" sessao-b ")
    assert validar_revisoes([a], [mesmo_terceiro], modo="ia_exploratoria")["pendentes"]
