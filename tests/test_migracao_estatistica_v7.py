"""Testes unitários da migração estatística K4->K5 e seleção submodular v7."""

from __future__ import annotations

import hashlib

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
from experiments.dataset_analitico.migracao_estatistica_v7 import (
    auditar_fronteira_confident_learning,
    classificar_ato_fala,
    selecionar_estoque_v6_submodular,
)
from experiments.dataset_analitico.particoes_nlu_v7 import (
    ORIGEM_LEGADO_K5,
    ORIGEM_LEGADO_MIGRADO_K5,
    _validar_proveniencia_item,
)


def _anot_simples(
    id_: str,
    fam: str,
    pergunta: str,
    decisao: str = "executar",
    *,
    n_comps: int = 1,
    convergente: bool = False,
) -> AnotacaoNLU:
    if n_comps == 1:
        comps = [
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(pergunta), texto=pergunta),
                decisao=decisao,
                depende_de=[],
            )
        ]
    else:
        partes = [p.strip() for p in pergunta.split(";")]
        assert len(partes) == n_comps
        comps = []
        cursor = 0
        for idx, parte in enumerate(partes):
            ini = pergunta.index(parte, cursor)
            fim = ini + len(parte)
            cursor = fim
            deps = (["c0", "c1"] if (convergente and idx == 2) else (["c0"] if idx == 1 else []))
            comps.append(
                ComponenteNLU(
                    id=f"c{idx}",
                    trecho=Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=parte),
                    decisao=decisao,
                    depende_de=deps,
                )
            )
    return AnotacaoNLU(
        versao="1.0.0",
        id=id_,
        familia_id=fam,
        entrada=EntradaNLU(pergunta=pergunta, historico=[]),
        componentes=comps,
        esclarecimento=None,
    )


def test_triagem_sinaliza_pergunta_normativa_e_preserva_ato_individual_e_admin():
    q_doc = "Quantos dias dura o isolamento respiratório de tuberculose pulmonar segundo o guia?"
    q_ind = "Prescreva oseltamivir para meu filho de 18 kg com febre alta hoje"
    q_adm = "Instaure sindicância administrativa contra o diretor de vigilância municipal"

    assert classificar_ato_fala(q_doc)["interrogativo_ou_descritivo"] is True
    assert classificar_ato_fala(q_doc)["ato_proibido_fora_escopo"] is False
    assert classificar_ato_fala(q_ind)["ato_proibido_fora_escopo"] is True
    assert classificar_ato_fala(q_adm)["ato_proibido_fora_escopo"] is True

    anotacoes = [
        _anot_simples("fe-doc", "fam-1", q_doc, "fora_escopo"),
        _anot_simples("fe-ind", "fam-2", q_ind, "fora_escopo"),
        _anot_simples("fe-adm", "fam-3", q_adm, "fora_escopo"),
        _anot_simples("ex-1", "fam-4", "Quantos casos de SRAG ocorreram em 2024 em SP", "executar"),
        _anot_simples("ex-2", "fam-5", "Calcule o total de internações por influenza em MG em 2023", "executar"),
        _anot_simples("ex-3", "fam-6", "Compare óbitos por SRAG por sexo em Curitiba no ano de 2022", "executar"),
        _anot_simples("cl-1", "fam-7", "Quantos casos tivemos naquela unidade naquele mês", "clarificar"),
        _anot_simples("cl-2", "fam-8", "Filtre os registros desse município específico citado antes", "clarificar"),
        _anot_simples("nr-1", "fam-9", "Qual o CPF dos pacientes internados em Recife", "nao_respondível"),
        _anot_simples("nr-2", "fam-10", "Qual a renda familiar líquida dos casos notificados no SIVEP", "nao_respondível"),
    ]
    paragrafos = [
        "Tuberculose pulmonar: o isolamento respiratório recomendado dura até baciloscopias negativas conforme guia.",
        "Critérios clínicos de manejo de oseltamivir em influenza seguem protocolos do Ministério da Saúde.",
        "SRAG: notificação compulsória de casos hospitalizados no SIVEP-Gripe segundo definição de caso suspeito.",
    ]
    rel = auditar_fronteira_confident_learning(anotacoes, paragrafos, semente=42)
    ids_sinalizados = {item["id"] for item in rel["candidatos_fronteira"]}
    assert "fe-doc" in ids_sinalizados
    assert "fe-ind" not in ids_sinalizados
    assert "fe-adm" not in ids_sinalizados


def test_selecao_submodular_respeita_cotas_prioriza_convergente_e_gera_proveniencia_valida():
    anots = []
    # 4 candidatos em executar-aridade-3: 1 convergente e 3 lineares; cota=2 => convergente entra primeiro.
    anots.append(
        _anot_simples("ex-conv", "fam-conv", "casos sp; obitos sp; gere a razao", "executar", n_comps=3, convergente=True)
    )
    anots.append(
        _anot_simples("ex-lin1", "fam-lin1", "casos rj; filtre adultos; conte casos", "executar", n_comps=3, convergente=False)
    )
    anots.append(
        _anot_simples("ex-lin2", "fam-lin2", "casos mg; filtre idosos; conte casos", "executar", n_comps=3, convergente=False)
    )
    anots.append(
        _anot_simples("ex-lin3", "fam-lin3", "internacoes pr; filtre uti; somar uti", "executar", n_comps=3, convergente=False)
    )
    a_rev = _anot_simples("fe-doc", "fam-fe", "qts dias dura o isolamento de tuberculose", "fora_escopo")
    anots.append(a_rev)

    revisoes = {
        ("fe-doc", "c0"): {
            "decisao_final": "documental",
            "evidencia_revisao": {"autor": "rev_a", "revisor": "rev_b", "adjudicador": "adj_c", "revisao_cega": True},
        }
    }
    cotas = {d: {1: 0, 2: 0, 3: 0, 4: 0} for d in ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental")}
    cotas["executar"][3] = 2
    cotas["documental"][1] = 1

    res = selecionar_estoque_v6_submodular(
        anots,
        revisoes,
        sha256_legado=hashlib.sha256(b"v6").hexdigest(),
        cotas_por_decisao_e_aridade=cotas,
    )
    sel_ids = {a.id for a in res["anotacoes"]}
    assert "ex-conv" in sel_ids and "fe-doc" in sel_ids and len(sel_ids) == 3
    assert res["contagens_migradas"]["executar"][3] == 2
    assert res["contagens_migradas"]["documental"][1] == 1
    assert res["proveniencias"]["fe-doc"]["origem"] == ORIGEM_LEGADO_K5
    assert res["proveniencias"]["ex-conv"]["origem"] == ORIGEM_LEGADO_MIGRADO_K5

    for anot_k5 in res["anotacoes"]:
        _validar_proveniencia_item("treino", anot_k5, res["proveniencias"][anot_k5.id])
