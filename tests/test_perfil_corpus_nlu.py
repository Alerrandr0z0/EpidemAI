"""Testes de perfil estrutural, quase-duplicatas e estratificação por topologia."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.dataset_analitico.avaliacao_nlu_unificado import avaliar_pedidos
from experiments.dataset_analitico.contrato_nlu_unificado import AnotacaoNLU
from experiments.dataset_analitico.perfil_corpus_nlu import (
    avaliar_por_estrato,
    classificar_topologia,
    main,
    perfil_corpus,
    quase_duplicatas,
)


def _anotacao(
    id_: str,
    pergunta: str,
    specs: list[tuple[str, str, str, list[str]]],
    *,
    historico: list[str] | None = None,
    esclarecimento: str | None = None,
) -> AnotacaoNLU:
    componentes = []
    for cid, sub, dec, deps in specs:
        ini = pergunta.index(sub)
        componentes.append({
            "id": cid,
            "trecho": {"fonte": "pergunta", "inicio": ini, "fim": ini + len(sub), "texto": sub},
            "decisao": dec,
            "depende_de": deps,
        })
    return AnotacaoNLU.model_validate({
        "versao": "1.0.0",
        "id": id_,
        "familia_id": f"fam-{id_}",
        "entrada": {"pergunta": pergunta, "historico": historico or []},
        "componentes": componentes,
        "esclarecimento": esclarecimento,
    })


def test_classificar_todas_topologias():
    escl = _anotacao("e", "Qual a taxa?", [], esclarecimento="Qual agravo e qual ano?")
    unico = _anotacao("u", "Quantos casos de dengue em 2023?", [("c0", "Quantos casos de dengue em 2023", "executar", [])])
    indep = _anotacao(
        "i",
        "Casos de dengue em 2023 e obitos de zika em 2024.",
        [("c0", "Casos de dengue em 2023", "executar", []), ("c1", "obitos de zika em 2024", "executar", [])],
    )
    linear = _anotacao(
        "l",
        "Liste os estados e calcule a media e ordene o resultado.",
        [
            ("c0", "Liste os estados", "executar", []),
            ("c1", "calcule a media", "executar", ["c0"]),
            ("c2", "ordene o resultado", "executar", ["c1"]),
        ],
    )
    conv = _anotacao(
        "c",
        "Pegue dengue em SP, pegue chikungunya em SP e compare os dois.",
        [
            ("c0", "Pegue dengue em SP", "executar", []),
            ("c1", "pegue chikungunya em SP", "executar", []),
            ("c2", "compare os dois", "executar", ["c0", "c1"]),
        ],
    )
    div = _anotacao(
        "d",
        "Filtre casos de 2023 e mostre por sexo e mostre por faixa etaria.",
        [
            ("c0", "Filtre casos de 2023", "executar", []),
            ("c1", "mostre por sexo", "executar", ["c0"]),
            ("c2", "mostre por faixa etaria", "executar", ["c0"]),
        ],
    )
    misto = _anotacao(
        "m",
        "Carregue base, filtre jovens, filtre idosos e cruze ambos.",
        [
            ("c0", "Carregue base", "executar", []),
            ("c1", "filtre jovens", "executar", ["c0"]),
            ("c2", "filtre idosos", "executar", ["c0"]),
            ("c3", "cruze ambos", "executar", ["c1", "c2"]),
        ],
    )

    assert classificar_topologia(escl) == "esclarecimento"
    assert classificar_topologia(unico) == "unico"
    assert classificar_topologia(indep) == "independente"
    assert classificar_topologia(linear) == "linear"
    assert classificar_topologia(conv) == "convergente"
    assert classificar_topologia(div) == "divergente"
    assert classificar_topologia(misto) == "misto"


def test_perfil_corpus_contagens():
    a1 = _anotacao("a1", "Casos de dengue em 2023?", [("c0", "Casos de dengue em 2023", "executar", [])], historico=["Dengue em MG"])
    a2 = _anotacao(
        "a2",
        "Liste dengue e preveja 2028.",
        [("c0", "Liste dengue", "executar", []), ("c1", "preveja 2028", "fora_escopo", ["c0"])],
    )
    perf = perfil_corpus([a1, a2])
    assert perf["total"] == 2
    assert perf["por_n_componentes"] == {1: 1, 2: 1}
    assert perf["por_topologia"] == {"unico": 1, "linear": 1}
    assert perf["decisoes_componentes"]["executar"] == 2
    assert perf["decisoes_componentes"]["fora_escopo"] == 1
    assert perf["arestas_total"] == 1
    assert perf["exemplos_com_aresta"] == 1
    assert perf["exemplos_com_historico"] == 1
    assert perf["exemplos_decisoes_mistas"] == 1


def test_quase_duplicatas_detecta_troca_ano_e_respeita_limiar():
    p1 = _anotacao("p1", "Quantos casos confirmados de dengue ocorreram em Minas Gerais em 2022?", [("c0", "Quantos casos confirmados de dengue ocorreram em Minas Gerais em 2022", "executar", [])])
    p2 = _anotacao("p2", "Quantos casos confirmados de dengue ocorreram em Minas Gerais em 2024?", [("c0", "Quantos casos confirmados de dengue ocorreram em Minas Gerais em 2024", "executar", [])])
    p3 = _anotacao("p3", "Qual foi o custo hospitalar medio de internacoes por AVC no Rio Grande do Sul?", [("c0", "Qual foi o custo hospitalar medio de internacoes por AVC no Rio Grande do Sul", "fora_escopo", [])])

    pares = quase_duplicatas([p1, p2, p3], limiar=0.8)
    assert len(pares) == 1
    assert {pares[0]["id_a"], pares[0]["id_b"]} == {"p1", "p2"}
    assert pares[0]["similaridade"] == 1.0

    pares_ref = quase_duplicatas([p2, p3], referencia=[p1], limiar=0.8)
    assert len(pares_ref) == 1
    assert pares_ref[0]["id_a"] == "p2"
    assert pares_ref[0]["id_b"] == "p1"
    assert quase_duplicatas([p1, p3], limiar=0.8) == []


def test_avaliar_por_estrato_soma_bate_com_global():
    o1 = _anotacao("o1", "Casos de dengue em 2023?", [("c0", "Casos de dengue em 2023", "executar", [])])
    o2 = _anotacao(
        "o2",
        "Pegue A e compare com B.",
        [("c0", "Pegue A", "executar", []), ("c1", "compare com B", "executar", ["c0"])],
    )
    p1 = _anotacao("p1", "Casos de dengue em 2023?", [("c0", "Casos de dengue em 2023", "executar", [])])
    p2 = _anotacao(
        "p2",
        "Pegue A e compare com B.",
        [("c0", "Pegue A", "executar", []), ("c1", "compare com B", "clarificar", [])],
    )

    glob = avaliar_pedidos([o1, o2], [p1, p2])
    estratos = avaliar_por_estrato([o1, o2], [p1, p2])
    assert set(estratos) == {"unico", "linear"}
    assert sum(e["spans"]["tp"] for e in estratos.values()) == glob["spans"]["tp"]
    assert sum(e["arestas"]["fn"] for e in estratos.values()) == glob["arestas"]["fn"]


def test_cli_perfil_e_quase_duplicatas(tmp_path: Path, capsys):
    arq = tmp_path / "amostra.jsonl"
    a1 = _anotacao("a1", "Quantos casos de dengue em 2022 em Goias?", [("c0", "Quantos casos de dengue em 2022 em Goias", "executar", [])])
    a2 = _anotacao("a2", "Quantos casos de dengue em 2023 em Goias?", [("c0", "Quantos casos de dengue em 2023 em Goias", "executar", [])])
    arq.write_text("\n".join([a1.model_dump_json(), a2.model_dump_json()]) + "\n", encoding="utf-8")

    assert main(["perfil", str(arq)]) == 0
    saida_perf = json.loads(capsys.readouterr().out)
    assert saida_perf["total"] == 2

    assert main(["quase-duplicatas", str(arq), "--limiar", "0.8"]) == 0
    saida_dup = json.loads(capsys.readouterr().out)
    assert saida_dup["total_pares"] == 1


def test_distancia_lexical_copia_e_disjuntos():
    from experiments.dataset_analitico.perfil_corpus_nlu import distancia_lexical

    refs = ["Quantos casos de dengue em SP em 2024?"]
    sims = distancia_lexical(["Quantos casos de dengue em SP em 2024?", "xyz qwert zxcv bnm"], refs)
    assert sims[0] == 1.0
    assert sims[1] < 0.1
