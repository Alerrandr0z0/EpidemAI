"""Construtor determinístico, coerente e com registros disjuntos por partição (E2b)."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from .saneamento_bordas import trecho_saneado_v6
from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
    decisoes_para_versao,
)
from epidemai.nlu.grafos_nlu import classificar_topologia_componentes
from epidemai.nlu.tokens_nlu import preparar_entrada
from .cobertura import validar_cobertura_v7
from ..migracao.estatistica import selecionar_estoque_v6_submodular
from .particoes import PAPEIS_V7, validar_particoes_v7
from .registros import RECURSOS_DOMINIO_V7, REGISTROS_LINGUISTICOS_V7

DECISOES_K5 = decisoes_para_versao("2.0.0")

_PREAMBULOS_CORTESIA = (
    "",
    "Olá, ",
    "Bom dia, ",
    "Boa tarde, ",
    "Por favor, ",
    "Por gentileza, ",
)


def _validar_grafo_e_bordas(anotacao: AnotacaoNLU) -> None:
    ords = sorted(
        anotacao.componentes,
        key=lambda c: (0 if c.trecho.fonte == "pergunta" else 1, c.trecho.inicio, c.trecho.fim),
    )
    prev = 0
    for c in ords:
        if not trecho_saneado_v6(anotacao.entrada, c.trecho, prev):
            raise ValueError(f"trecho não saneado em {anotacao.id}/{c.id}: {c.trecho.texto!r}")
        prev = c.trecho.fim
    classificar_topologia_componentes(anotacao.componentes, esclarecimento=anotacao.esclarecimento)


def montar_anotacao_composta_v7(
    *,
    id_: str,
    familia_id: str,
    clausulas: list[tuple[str, str, list[int]]],
    preambulo: str = "",
    historico: list[str] | None = None,
    conectivos: list[str] | None = None,
) -> AnotacaoNLU:
    """Constrói anotação `2.0.0` com preâmbulos e conectivos de ponte fora dos spans."""
    partes: list[str] = []
    if preambulo:
        partes.append(preambulo)
    cursor = len(preambulo)
    componentes: list[ComponenteNLU] = []
    padrao_con = conectivos or [
        " e " if i == 0 else "; além disso, "
        for i in range(max(0, len(clausulas) - 1))
    ]

    for idx, (texto_bruto, decisao, deps_idx) in enumerate(clausulas):
        texto_limpo = texto_bruto.strip().rstrip(".,;:?!")
        if idx > 0:
            ponte = padrao_con[idx - 1]
            partes.append(ponte)
            cursor += len(ponte)
        ini = cursor
        partes.append(texto_limpo)
        fim = ini + len(texto_limpo)
        cursor = fim
        componentes.append(
            ComponenteNLU(
                id=f"c{idx}",
                trecho=Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=texto_limpo),
                decisao=decisao,
                depende_de=[f"c{d}" for d in deps_idx],
            )
        )
    partes.append("?")
    textos_vistos: set[str] = set()
    for comp in componentes:
        chave = " ".join(comp.trecho.texto.split()).casefold()
        if chave in textos_vistos:
            raise ValueError(f"cláusula duplicada em {id_}: {comp.trecho.texto!r}")
        textos_vistos.add(chave)

    anot = AnotacaoNLU(
        versao="2.0.0",
        id=id_,
        familia_id=familia_id,
        entrada=EntradaNLU(pergunta="".join(partes), historico=historico or []),
        componentes=componentes,
        esclarecimento=None,
    )
    _validar_grafo_e_bordas(anot)
    return anot


def _clausula_raiz(
    decisao: str,
    *,
    reg: dict[str, Any],
    ctx: dict[str, Any],
    frames_idx: int,
    coerente_dependencia: bool = False,
) -> tuple[str, str]:
    raiz = reg["raiz"]
    if decisao == "documental":
        pool = raiz["documental"]
        return pool[frames_idx % len(pool)].format(tema=ctx["tema_doc"]), ctx["fonte_id"]
    if decisao == "executar":
        pool = raiz["executar"]
        return pool[frames_idx % len(pool)].format(**ctx), f"dados_{ctx['papel']}"
    if decisao == "clarificar":
        pool = raiz["clarificar_coerente"] if coerente_dependencia else (raiz["clarificar_coerente"] + raiz["clarificar_geral"])
        return pool[frames_idx % len(pool)].format(**ctx), f"clarif_{ctx['papel']}"
    if decisao == "fora_escopo":
        pool = raiz["fora_escopo_agravo"] if coerente_dependencia else (raiz["fora_escopo_agravo"] + raiz["fora_escopo_geral"])
        return pool[frames_idx % len(pool)].format(**ctx), f"fora_{ctx['papel']}"
    pool = raiz["nao_respondível_agravo"] if coerente_dependencia else (raiz["nao_respondível_agravo"] + raiz["nao_respondível_geral"])
    return pool[frames_idx % len(pool)].format(**ctx), f"naoresp_{ctx['papel']}"


def _clausula_dependente(
    decisao_filho: str,
    *,
    reg: dict[str, Any],
    pais: list[int],
    ctx: dict[str, Any],
    variante: int,
    dec_pai: str = "executar",
    decs_pais: tuple[str, ...] = (),
    ordem_filho: int = 1,
) -> str:
    dep = reg["dep"]
    fmt = {
        "ag": ctx["agravo"],
        "cid": ctx["cidade"],
        "uf": ctx["uf"],
        "ano": ctx["ano"],
        "tema_doc": ctx["tema_doc"],
    }
    if len(pais) == 1:
        idx = variante + ordem_filho * 5
        if decisao_filho == "executar":
            mapa_exec = {
                "fora_escopo": dep["exec_fora"],
                "nao_respondível": dep["exec_nr"],
                "documental": dep["exec_doc"],
                "clarificar": dep["exec_clarif"],
            }
            pool = mapa_exec.get(dec_pai, dep["exec_exec"])
            return pool[idx % len(pool)].format(**fmt)
        if decisao_filho == "documental":
            pool = dep["doc_fn"] if dec_pai in {"fora_escopo", "nao_respondível"} else dep["doc_pad"]
            return pool[idx % len(pool)].format(**fmt)
        if decisao_filho == "clarificar":
            return dep["clarif"].format(**fmt)
        if decisao_filho == "nao_respondível":
            chave = "nr_nr" if dec_pai == "nao_respondível" else "nr_pad"
            return dep[chave].format(**fmt)
        chave = "for_for" if dec_pai == "fora_escopo" else "for_pad"
        return dep[chave].format(**fmt)

    if decisao_filho == "executar":
        if "documental" in decs_pais:
            return dep["multi_doc_exec"].format(**fmt)
        if any(d in {"fora_escopo", "nao_respondível"} for d in decs_pais):
            return dep["multi_fn_exec"].format(**fmt)
        if "clarificar" in decs_pais:
            return dep["multi_cla_exec"].format(**fmt)
        return dep["multi_exec"].format(**fmt)
    return dep["multi_other"][decisao_filho].format(**fmt)


def _montar_independente(
    papel: str,
    dec_indice: str,
    aridade: int,
    *,
    ctx: dict[str, Any],
    seed_local: int,
    id_: str,
    familia_id: str,
    preambulo: str,
    historico: list[str],
) -> tuple[AnotacaoNLU, list[str]]:
    rec = RECURSOS_DOMINIO_V7[papel]
    reg = REGISTROS_LINGUISTICOS_V7[papel]
    txt0, f0 = _clausula_raiz(dec_indice, reg=reg, ctx=ctx, frames_idx=seed_local)
    clausulas = [(txt0, dec_indice, [])]
    fontes = [f0]
    temas_usados = {ctx["tema_doc"]} if dec_indice == "documental" else set()
    decs_sec = ("executar", "documental", "clarificar", "fora_escopo", "nao_respondível")

    for s in range(1, aridade):
        d_s = decs_sec[(seed_local + s) % len(decs_sec)] if dec_indice != "clarificar" else "clarificar"
        cid2, uf2 = rec["locais"][(seed_local + s * 3) % len(rec["locais"])]
        agr2 = rec["agravos_exec"][(seed_local + s * 5) % len(rec["agravos_exec"])]
        idx_doc = (seed_local + s * 2) % len(rec["temas_doc"])
        ag_d2, tm_d2, fid2 = rec["temas_doc"][idx_doc]
        for passo in range(len(rec["temas_doc"])):
            cand = rec["temas_doc"][(idx_doc + passo) % len(rec["temas_doc"])]
            if d_s != "documental" or cand[1] not in temas_usados:
                ag_d2, tm_d2, fid2 = cand
                break
        if d_s == "documental":
            temas_usados.add(tm_d2)
        ctx_s = {
            **ctx,
            "cidade": cid2,
            "uf": uf2,
            "agravo": agr2,
            "metrica": rec["metricas"][(seed_local + s) % len(rec["metricas"])],
            "ano": rec["anos"][(seed_local + s) % len(rec["anos"])],
            "periodo": rec["periodos"][(seed_local + s) % len(rec["periodos"])],
            "grupo": rec["grupos"][(seed_local + s) % len(rec["grupos"])],
            "agravo_doc": ag_d2,
            "tema_doc": tm_d2,
            "fonte_id": fid2,
        }
        txt_s, f_s = _clausula_raiz(d_s, reg=reg, ctx=ctx_s, frames_idx=seed_local + s * 7)
        clausulas.append((txt_s, d_s, []))
        fontes.append(f_s)

    indep_pool = reg["conectivos"]["indep"]
    cons = [indep_pool[(seed_local + i) % len(indep_pool)] for i in range(aridade - 1)]
    return (
        montar_anotacao_composta_v7(
            id_=id_, familia_id=familia_id, clausulas=clausulas,
            preambulo=preambulo, historico=historico, conectivos=cons,
        ),
        fontes,
    )


def _montar_reversa(
    papel: str,
    dec_indice: str,
    aridade: int,
    *,
    ctx: dict[str, Any],
    seed_local: int,
    id_: str,
    familia_id: str,
    preambulo: str,
    historico: list[str],
) -> tuple[AnotacaoNLU, list[str]]:
    rec = RECURSOS_DOMINIO_V7[papel]
    reg = REGISTROS_LINGUISTICOS_V7[papel]
    d1 = "documental" if dec_indice == "executar" else "executar"
    if dec_indice == "executar":
        defs = [
            t for t in rec["temas_doc"]
            if any(p in t[1] for p in ("critério", "definição", "fluxograma", "confirmação", "gravidade", "método", "exames", "parâmetros", "distinção", "diagnóstic"))
        ] or rec["temas_doc"]
        ag_d, tm_d, fid_d = defs[seed_local % len(defs)]
        ctx_rev = {**ctx, "agravo": ag_d, "agravo_doc": ag_d, "tema_doc": tm_d, "fonte_id": fid_d}
    elif dec_indice == "documental":
        ctx_rev = {**ctx, "agravo": ctx["agravo_doc"]}
    else:
        ctx_rev = ctx

    c0_txt = reg["reversa_c0"][dec_indice].format(**ctx_rev)
    txt1, f1 = _clausula_raiz(d1, reg=reg, ctx=ctx_rev, frames_idx=seed_local + 3, coerente_dependencia=True)
    fontes = [ctx_rev["fonte_id"], f1]
    clausulas: list[tuple[str, str, list[int]]] = [(c0_txt, dec_indice, [1]), (txt1, d1, [])]
    rev_a = reg["conectivos"]["rev_a"]
    rev_b = reg["conectivos"]["rev_b"]
    cons = [rev_a[seed_local % len(rev_a)]]
    for s in range(2, aridade):
        txt_s = _clausula_dependente(
            "executar", reg=reg, pais=[1], ctx=ctx_rev,
            variante=seed_local, dec_pai=d1, ordem_filho=s,
        )
        clausulas.append((txt_s, "executar", [1]))
        fontes.append(f"filho_executar_{papel}")
        cons.append(rev_b[(seed_local + s) % len(rev_b)])

    return (
        montar_anotacao_composta_v7(
            id_=id_, familia_id=familia_id, clausulas=clausulas,
            preambulo=preambulo, historico=historico, conectivos=cons,
        ),
        fontes,
    )


def _plano_convergente(
    dec_indice: str, aridade: int, con: dict[str, Any], seed_local: int,
) -> tuple[list[list[int]], list[str], list[str]]:
    deps_mat = [[], [], [0, 1]] if aridade == 3 else [[], [], [], [0, 1, 2]]
    if dec_indice in {"clarificar", "fora_escopo", "nao_respondível", "documental"}:
        decs = [dec_indice] + (["executar"] * (aridade - 1))
        fim_con = con["conv_fin_doc"] if dec_indice == "documental" else con["conv_fin_exec"]
    else:
        decs = [dec_indice] + (["executar"] * (aridade - 2)) + ["documental"]
        fim_con = con["conv_fin_doc"]
    cons = [con["conv"][(seed_local + i) % len(con["conv"])] for i in range(aridade - 2)] + [
        fim_con[seed_local % len(fim_con)]
    ]
    return deps_mat, decs, cons


def _plano_divergente(
    dec_indice: str, aridade: int, con: dict[str, Any], seed_local: int,
) -> tuple[list[list[int]], list[str], list[str]]:
    deps_mat = [[], [0], [0]] if aridade == 3 else [[], [0], [0], [0]]
    if dec_indice == "documental":
        decs = ["documental"] + (["executar"] * (aridade - 1))
    elif dec_indice == "executar":
        decs = ["executar"] + ["executar" if i % 2 == 1 else "documental" for i in range(1, aridade)]
    else:
        decs = [dec_indice] + [dec_indice if i == aridade - 1 else "executar" for i in range(1, aridade)]
    pool_d = con["div_for" if dec_indice in {"fora_escopo", "nao_respondível"} else "div_pad"]
    cons = [pool_d[(seed_local + i) % len(pool_d)] for i in range(aridade - 1)]
    return deps_mat, decs, cons


def _plano_topologia_dirigida(
    dec_indice: str,
    aridade: int,
    topo: str,
    reg: dict[str, Any],
    seed_local: int,
) -> tuple[list[list[int]], list[str], list[str]]:
    con = reg["conectivos"]
    if aridade == 2:
        dec1 = "executar" if dec_indice == "documental" else ("documental" if dec_indice == "executar" else dec_indice)
        return [[], [0]], [dec_indice, dec1], [con["seq2"][seed_local % len(con["seq2"])]]
    if topo == "convergente":
        return _plano_convergente(dec_indice, aridade, con, seed_local)
    if topo == "divergente":
        return _plano_divergente(dec_indice, aridade, con, seed_local)
    if topo == "misto" and aridade == 4:
        c3_dec = "documental" if dec_indice == "executar" else ("clarificar" if dec_indice == "clarificar" else "executar")
        return [[], [0], [0], [1, 2]], [dec_indice, "executar", "executar", c3_dec], list(con["misto"])
    deps_mat = [[], [0], [1]] if aridade == 3 else [[], [0], [1], [2]]
    decs = [dec_indice] + [("documental" if (dec_indice == "executar" and i == 1) else "executar") for i in range(1, aridade)]
    pool_l = con["lin"]
    return deps_mat, decs, [pool_l[(seed_local + i) % len(pool_l)] for i in range(aridade - 1)]


def _construir_cenario_coerente(
    papel: str,
    dec_indice: str,
    aridade: int,
    topo: str,
    *,
    ctx: dict[str, Any],
    seed_local: int,
    id_: str,
    familia_id: str,
    preambulo: str,
    historico: list[str],
) -> tuple[AnotacaoNLU, list[str]]:
    reg = REGISTROS_LINGUISTICOS_V7[papel]
    rec = RECURSOS_DOMINIO_V7[papel]

    if aridade == 1:
        txt0, f0 = _clausula_raiz(dec_indice, reg=reg, ctx=ctx, frames_idx=seed_local)
        return (
            montar_anotacao_composta_v7(
                id_=id_, familia_id=familia_id,
                clausulas=[(txt0, dec_indice, [])], preambulo=preambulo, historico=historico,
            ),
            [f0],
        )

    if topo == "independente":
        return _montar_independente(
            papel, dec_indice, aridade, ctx=ctx, seed_local=seed_local,
            id_=id_, familia_id=familia_id, preambulo=preambulo, historico=historico,
        )

    if topo == "reversa":
        return _montar_reversa(
            papel, dec_indice, aridade, ctx=ctx, seed_local=seed_local,
            id_=id_, familia_id=familia_id, preambulo=preambulo, historico=historico,
        )

    deps_mat, decs, cons = _plano_topologia_dirigida(dec_indice, aridade, topo, reg, seed_local)
    ctx_grafo = {**ctx, "agravo": ctx["agravo_doc"]} if "documental" in decs else ctx
    txt0, f0 = _clausula_raiz(decs[0], reg=reg, ctx=ctx_grafo, frames_idx=seed_local, coerente_dependencia=True)
    clausulas = [(txt0, decs[0], [])]
    fontes = [f0]
    for s in range(1, aridade):
        if deps_mat[s]:
            txt_s = _clausula_dependente(
                decs[s], reg=reg, pais=deps_mat[s], ctx=ctx_grafo,
                variante=seed_local, dec_pai=decs[deps_mat[s][0]],
                decs_pais=tuple(decs[p] for p in deps_mat[s]), ordem_filho=s,
            )
            fontes.append(ctx_grafo["fonte_id"] if decs[s] == "documental" else f"filho_{decs[s]}_{papel}")
        else:
            idx_m0 = rec["metricas"].index(ctx_grafo["metrica"]) if ctx_grafo["metrica"] in rec["metricas"] else 0
            ctx_par = {
                **ctx_grafo,
                "metrica": rec["metricas"][(idx_m0 + s) % len(rec["metricas"])],
                "periodo": rec["periodos"][(seed_local + s) % len(rec["periodos"])],
            }
            txt_s, f_s = _clausula_raiz(decs[s], reg=reg, ctx=ctx_par, frames_idx=seed_local + s * 3, coerente_dependencia=True)
            fontes.append(f_s)
        clausulas.append((txt_s, decs[s], deps_mat[s]))

    return (
        montar_anotacao_composta_v7(
            id_=id_, familia_id=familia_id, clausulas=clausulas,
            preambulo=preambulo, historico=historico, conectivos=cons,
        ),
        fontes,
    )


def _decidir_topologia(aridade: int, conv_rest: int, div_rest: int, seq: int, local_i: int, alvo_rev: float) -> str:
    if aridade == 1:
        return "unico"
    if aridade in (3, 4) and conv_rest > 0:
        return "convergente"
    if aridade in (3, 4) and div_rest > 0:
        return "divergente"
    if seq % 11 == 0 and alvo_rev > 0:
        return "reversa"
    if aridade == 4 and local_i % 3 == 0:
        return "misto"
    return "linear" if local_i % 2 == 0 else "independente"


def _construir_lote_sintetico_papel(
    papel: str,
    cotas_restantes: dict[str, dict[int, int]],
    *,
    min_conv: int,
    min_div: int,
    alvo_reversas_frac: float,
    uma_pergunta_por_raiz: bool,
    semente: int,
    perguntas_proibidas: set[str],
) -> tuple[list[AnotacaoNLU], dict[str, dict[str, Any]]]:
    rng = random.Random(semente)
    rec = RECURSOS_DOMINIO_V7[papel]
    reg = REGISTROS_LINGUISTICOS_V7[papel]
    anotacoes: list[AnotacaoNLU] = []
    proveniencias: dict[str, dict[str, Any]] = {}
    slug_papel = {"treino": "trn", "dev_interno": "devi", "dev_calibracao": "devc", "holdout_externo": "hold"}[papel]

    conv_rest, div_rest, seq, raiz_idx = min_conv, min_div, 0, 0
    for aridade in (3, 4, 2, 1):
        for dec in DECISOES_K5:
            qtd = cotas_restantes[dec][aridade]
            for local_i in range(qtd):
                seq += 1
                if uma_pergunta_por_raiz or (local_i % 3 != 2):
                    raiz_idx += 1
                raiz_id = f"rz-v7-{papel}-{raiz_idx:04d}"
                fam_id = f"fam-v7-{papel}-{raiz_id}"
                id_ = f"v7-{slug_papel}-{dec[:3]}-{aridade}c-{local_i + 1:04d}"

                topo = _decidir_topologia(aridade, conv_rest, div_rest, seq, local_i, alvo_reversas_frac)
                if topo == "convergente":
                    conv_rest -= 1
                elif topo == "divergente":
                    div_rest -= 1

                preambulo = (
                    _PREAMBULOS_CORTESIA[1 + (local_i % (len(_PREAMBULOS_CORTESIA) - 1))]
                    if (local_i % 4 == 0)
                    else ""
                )
                historico: list[str] = []
                if local_i % 5 == 1:
                    ag_d = rec["temas_doc"][seq % len(rec["temas_doc"])][0]
                    hist_pool = reg["historico_doc"]
                    historico = [hist_pool[local_i % len(hist_pool)].format(agravo=ag_d)]

                tentativas_item = 0
                while True:
                    tentativas_item += 1
                    if tentativas_item > 5000:
                        raise RuntimeError(f"espaço combinatório esgotado em {papel}/{dec}/{aridade}c")
                    cid, uf = rec["locais"][rng.randrange(len(rec["locais"]))]
                    ag_d, tm_d, f_id = rec["temas_doc"][rng.randrange(len(rec["temas_doc"]))]
                    ag_ex = rec["agravos_exec"][rng.randrange(len(rec["agravos_exec"]))]
                    ctx = {
                        "papel": papel, "cidade": cid, "uf": uf,
                        "ano": rec["anos"][rng.randrange(len(rec["anos"]))],
                        "periodo": rec["periodos"][rng.randrange(len(rec["periodos"]))],
                        "grupo": rec["grupos"][rng.randrange(len(rec["grupos"]))],
                        "enfermaria": rec["enfermarias"][rng.randrange(len(rec["enfermarias"]))],
                        "metrica": rec["metricas"][rng.randrange(len(rec["metricas"]))],
                        "agravo": ag_d if (dec == "documental" and aridade > 1 and topo != "independente") else ag_ex,
                        "agravo_doc": ag_d, "tema_doc": tm_d, "fonte_id": f_id,
                    }
                    try:
                        anot, fontes_usadas = _construir_cenario_coerente(
                            papel, dec, aridade, topo, ctx=ctx,
                            seed_local=rng.randrange(100_000), id_=id_, familia_id=fam_id,
                            preambulo=preambulo, historico=historico,
                        )
                    except ValueError:
                        continue
                    norm_p = " ".join(anot.entrada.pergunta.split()).casefold()
                    if norm_p not in perguntas_proibidas:
                        perguntas_proibidas.add(norm_p)
                        break

                anotacoes.append(anot)
                proveniencias[anot.id] = {
                    "id": anot.id, "familia_id": anot.familia_id, "origem": "v7_sintese",
                    "raiz_id": raiz_id, "template_id": f"tpl-v7-{papel}-{dec}-{aridade}c-{topo}",
                    "fontes_documentais": sorted({f for f in fontes_usadas if f.startswith(("gvs_", "guia_"))}),
                    "evidencia_revisao": {
                        "autor": f"autor_sintese_{papel}",
                        "revisor": "revisor_auditoria_e2b",
                        "revisao_cega": False,
                        "desacordo": False,
                    },
                }

    return anotacoes, proveniencias


def _validar_limites_tokens(anot_por_papel: dict[str, list[AnotacaoNLU]], desenho: dict[str, Any]) -> None:
    tok = AutoTokenizer.from_pretrained(
        desenho["encoder"]["id"],
        revision=desenho["encoder"]["revision"],
        local_files_only=True,
        use_fast=True,
    )
    for papel, lote in anot_por_papel.items():
        for anot in lote:
            prep = preparar_entrada(
                anot.entrada, tok,
                limite=desenho["encoder"]["bloco_tokens"],
                orcamento_tokens=desenho["encoder"]["orcamento_tokens"],
            )
            if prep["excesso"]:
                raise ValueError(f"truncamento de tokenizador em {papel}/{anot.id}")


def construir_corpus_v7_e2b(
    destino_v7: Path,
    *,
    v6_treino_path: Path,
    auditoria_migracao_path: Path,
    desenho_path: Path,
    semente: int = 42,
    validar_tokenizador: bool = True,
) -> dict[str, Any]:
    """Constrói partições, proveniências e manifestos de ``treino``, ``dev_*`` e ``holdout_externo``."""
    destino_v7 = Path(destino_v7)
    destino_v7.mkdir(parents=True, exist_ok=True)
    desenho = json.loads(Path(desenho_path).read_text(encoding="utf-8"))
    auditoria = json.loads(Path(auditoria_migracao_path).read_text(encoding="utf-8"))

    revisoes_fronteira = {
        (item["id"], item["componente_id"]): {
            "decisao_final": item["decisao_final"],
            "evidencia_revisao": {
                "autor": "triagem_oof_v7",
                "revisor": item.get("revisor_a", "revisor_cego_e2a_a"),
                **({"adjudicador": "adjudicador_cego_e2a"} if item.get("desacordo") else {}),
                "revisao_cega": True,
                "desacordo": bool(item.get("desacordo", False)),
            },
        }
        for item in auditoria["revisoes_fronteira"]
    }
    conflitos_abertos = {
        (c["id"], c["componente_id"])
        for c in auditoria.get("candidatos_nao_revisados", [])
    }

    raw_v6 = Path(v6_treino_path).read_bytes()
    sha_v6 = hashlib.sha256(raw_v6).hexdigest()
    anots_v6 = []
    for l in raw_v6.decode("utf-8").replace("\r\n", "\n").split("\n"):
        if not l.strip():
            continue
        obj = json.loads(l)
        if obj.get("versao") == "1.0.0":
            obj["versao"] = "2.0.0"
        anots_v6.append(AnotacaoNLU.model_validate(obj))
    res_mig = selecionar_estoque_v6_submodular(
        anots_v6, revisoes_fronteira, sha256_legado=sha_v6, conflitos_nao_revisados=conflitos_abertos,
    )

    anot_por_papel: dict[str, list[AnotacaoNLU]] = {"treino": list(res_mig["anotacoes"])}
    prov_por_id: dict[str, dict[str, Any]] = dict(res_mig["proveniencias"])
    perguntas_usadas = {" ".join(a.entrada.pergunta.split()).casefold() for a in anot_por_papel["treino"]}

    anots_tr_novas, prov_tr_novas = _construir_lote_sintetico_papel(
        "treino", res_mig["deficit_para_sintese"], min_conv=60, min_div=60,
        alvo_reversas_frac=0.05, uma_pergunta_por_raiz=False,
        semente=semente + 1, perguntas_proibidas=perguntas_usadas,
    )
    anot_por_papel["treino"].extend(anots_tr_novas)
    prov_por_id.update(prov_tr_novas)

    cota_150 = {d: {1: 6, 2: 9, 3: 9, 4: 6} for d in DECISOES_K5}
    for offset, papel in enumerate(("dev_interno", "dev_calibracao", "holdout_externo"), start=2):
        lote, prov_lote = _construir_lote_sintetico_papel(
            papel, cota_150, min_conv=18, min_div=18,
            alvo_reversas_frac=0.08, uma_pergunta_por_raiz=True,
            semente=semente + offset, perguntas_proibidas=perguntas_usadas,
        )
        anot_por_papel[papel] = lote
        prov_por_id.update(prov_lote)

    if validar_tokenizador:
        _validar_limites_tokens(anot_por_papel, desenho)

    manifestos: dict[str, tuple[Path, str]] = {}
    for papel in PAPEIS_V7:
        arq = destino_v7 / f"{papel}.jsonl"
        arq.write_text("\n".join(a.model_dump_json() for a in anot_por_papel[papel]) + "\n", encoding="utf-8")
        sha_dados = hashlib.sha256(arq.read_bytes()).hexdigest()
        man_obj = {
            "versao": "2.0.0",
            "arquivos": [{
                "papel": "desenvolvimento" if papel in {"dev_interno", "dev_calibracao"} else papel,
                "caminho": f"{papel}.jsonl",
                "sha256": sha_dados,
                "ids": [a.id for a in anot_por_papel[papel]],
                "familias": sorted({a.familia_id for a in anot_por_papel[papel]}),
            }],
        }
        man_path = destino_v7 / f"manifesto_{papel}.json"
        man_path.write_text(json.dumps(man_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifestos[papel] = (man_path, hashlib.sha256(man_path.read_bytes()).hexdigest())

    prov_path = destino_v7 / "proveniencia.json"
    prov_path.write_text(
        json.dumps([prov_por_id[a.id] for p in PAPEIS_V7 for a in anot_por_papel[p]], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rel_part = validar_particoes_v7(destino_v7, manifestos=manifestos, proveniencias=prov_path)
    rel_cob = validar_cobertura_v7(rel_part, desenho)
    return {
        "distribuicoes": rel_part["distribuicoes"],
        "cobertura": rel_cob,
        "manifestos": {p: {"arquivo": str(m[0]), "sha256": m[1]} for p, m in manifestos.items()},
    }


construir_corpus_v7 = construir_corpus_v7_e2b


def _montar_manifestos_adr007(
    destino_v7: Path,
    anot_finais: dict[str, list[AnotacaoNLU]],
    desenho_dict: dict[str, Any],
) -> dict[str, tuple[Path, str]]:
    manifestos: dict[str, tuple[Path, str]] = {}
    for papel in PAPEIS_V7:
        arq = destino_v7 / f"{papel}.jsonl"
        arq.write_text("\n".join(a.model_dump_json() for a in anot_finais[papel]) + "\n", encoding="utf-8")
        sha_dados = hashlib.sha256(arq.read_bytes()).hexdigest()
        man_obj = {
            "versao": "2.0.0",
            "versao_desenho": desenho_dict.get("versao_desenho", "1.1.6"),
            "natureza_holdout": desenho_dict.get("natureza_holdout", "sintetico_mono_familia_llm_verificado_local_v7"),
            "revisao_humana_pct": float(desenho_dict.get("revisao_humana_pct", 0.0)),
            "arquivos": [
                {
                    "papel": "desenvolvimento" if papel in {"dev_interno", "dev_calibracao"} else papel,
                    "caminho": f"{papel}.jsonl",
                    "sha256": sha_dados,
                    "ids": [a.id for a in anot_finais[papel]],
                    "familias": sorted({a.familia_id for a in anot_finais[papel]}),
                },
            ],
        }
        raw_man = (json.dumps(man_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        man_path = destino_v7 / f"manifesto_{papel}.json"
        man_path.write_bytes(raw_man)
        (destino_v7 / f"manifesto_{papel}_v7.json").write_bytes(raw_man)
        manifestos[papel] = (man_path, hashlib.sha256(raw_man).hexdigest())
    return manifestos


def construir_corpus_adr007_v7(
    destino_v7: Path,
    *,
    anotacoes_por_papel: dict[str, list[AnotacaoNLU]],
    proveniencias_por_id: dict[str, dict[str, Any]],
    desenho_path: Path,
    reserva_por_papel: dict[str, list[AnotacaoNLU]] | None = None,
    itens_ambiguos: list[dict[str, Any]] | None = None,
    limiar_cosseno_descontam: float | None = None,
    teto_esqueleto_k: int | None = None,
    validar_tokenizador: bool = True,
    embed_fn: Any = None,
) -> dict[str, Any]:
    """Materializa partições ADR-007 com descontaminação densa cega, Shortcut Probe, diversidade e manifestos."""
    from .auditoria_vazamento import (
        calcular_metricas_diversidade_v7,
        descontaminar_particoes_v7,
        executar_shortcut_probe,
    )
    from .desenho import carregar_e_validar_desenho

    destino_v7 = Path(destino_v7)
    destino_v7.mkdir(parents=True, exist_ok=True)
    desenho_obj = carregar_e_validar_desenho(desenho_path)
    desenho_dict = json.loads(Path(desenho_path).read_text(encoding="utf-8"))

    res_desc = descontaminar_particoes_v7(
        anotacoes_por_papel,
        reserva_por_papel=reserva_por_papel,
        limiar_cosseno=float(limiar_cosseno_descontam or desenho_obj.descontaminacao.limiar_cosseno_padrao),
        teto_esqueleto_k=int(teto_esqueleto_k or desenho_obj.descontaminacao.teto_esqueleto_mascarado_k),
        max_passagens=desenho_obj.descontaminacao.max_passagens_descontaminacao,
        embed_fn=embed_fn,
    )
    anot_finais = res_desc["anotacoes_por_papel"]
    if validar_tokenizador:
        _validar_limites_tokens(anot_finais, desenho_dict)

    probes = {
        papel: executar_shortcut_probe(
            anot_finais[papel],
            proveniencias=proveniencias_por_id,
            incluir_origem=(papel != "treino"),
        )
        for papel in PAPEIS_V7
    }
    diversidade = {
        papel: calcular_metricas_diversidade_v7([a.entrada.pergunta for a in anot_finais[papel]], embed_fn=embed_fn)
        for papel in PAPEIS_V7
    }

    manifestos = _montar_manifestos_adr007(destino_v7, anot_finais, desenho_dict)
    provs_ativas = [proveniencias_por_id[a.id] for p in PAPEIS_V7 for a in anot_finais[p]]
    prov_path = destino_v7 / "proveniencia.json"
    prov_path.write_text(json.dumps(provs_ativas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (destino_v7 / "proveniencia_v7.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in provs_ativas) + "\n", encoding="utf-8",
    )
    (destino_v7 / "conjunto_ambiguo_v7.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in (itens_ambiguos or [])) + ("\n" if itens_ambiguos else ""),
        encoding="utf-8",
    )

    rel_part = validar_particoes_v7(destino_v7, manifestos=manifestos, proveniencias=prov_path)
    rel_cob = validar_cobertura_v7(rel_part, desenho_dict)

    auditoria = {
        "versao_desenho": desenho_obj.versao_desenho,
        "natureza_holdout": desenho_obj.natureza_holdout,
        "revisao_humana_pct": desenho_obj.revisao_humana_pct,
        "descontaminacao": {k: v for k, v in res_desc.items() if k != "anotacoes_por_papel"},
        "shortcut_probes": probes,
        "metricas_diversidade": diversidade,
        "cobertura_atende_criterios": rel_cob["atende_criterios"],
        "avisos_amostra_pequena": rel_cob.get("avisos_amostra_pequena", []),
        "manifestos": {p: {"arquivo": str(m[0]), "sha256": m[1]} for p, m in manifestos.items()},
    }
    (destino_v7 / "auditoria_vazamento_v7.json").write_text(
        json.dumps(auditoria, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return {
        "distribuicoes": rel_part["distribuicoes"],
        "cobertura": rel_cob,
        "auditoria": auditoria,
        "manifestos": auditoria["manifestos"],
    }
