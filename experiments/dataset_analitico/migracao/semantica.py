"""Varredura universal limpa (9.517 componentes), consolidação cega e migração em 4 estratos K4->K5 (ADR-007)."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from epidemai.nlu.canon_trecho_nlu import trecho_saneado_v6
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
from epidemai.nlu.grafos_nlu import classificar_topologia_componentes

from ..corpus.desenho import DesenhoExperimentalV7, gerar_e_persistir_plano_testemunha
from ..corpus.verificador_documental import (
    IndiceManuais2024,
    PontuadorCrossEncoderLocal,
    PontuadorNLIOnnxLocal,
    portao_ato_fala_documental,
)


def _norm_nfc(texto: str) -> str:
    return unicodedata.normalize("NFC", texto)


def _chave_comp(anotacao_id: str, componente_id: str) -> str:
    return f"{anotacao_id}|{componente_id}"


def extrair_componentes_v6(caminho_v6: Path) -> tuple[list[AnotacaoNLU], list[dict[str, Any]]]:
    """Lê anotações v6 K4 e explode seus componentes mantendo metadados de família."""
    anotacoes: list[AnotacaoNLU] = []
    componentes: list[dict[str, Any]] = []
    for linha in Path(caminho_v6).read_text(encoding="utf-8").replace("\r\n", "\n").split("\n"):
        if not linha.strip():
            continue
        anot = AnotacaoNLU.model_validate_json(linha)
        anotacoes.append(anot)
        for comp in anot.componentes:
            componentes.append(
                {
                    "chave": _chave_comp(anot.id, comp.id),
                    "anotacao_id": anot.id,
                    "familia_id": anot.familia_id,
                    "componente_id": comp.id,
                    "decisao_k4": comp.decisao,
                    "texto": _norm_nfc(comp.trecho.texto),
                    "pergunta": _norm_nfc(anot.entrada.pergunta),
                    "tem_historico": bool(anot.entrada.historico),
                },
            )
    return anotacoes, componentes


def executar_oof_limpo_agrupado(
    componentes: list[dict[str, Any]],
    embeddings_unicos: dict[str, np.ndarray],
    *,
    n_splits: int = 5,
) -> list[dict[str, Any]]:
    """OOF LogisticRegression agrupado por ``familia_id`` estritamente sem token ``__sem_hist__``."""
    textos = [str(c["texto"]) for c in componentes]
    y = np.asarray([str(c["decisao_k4"]) for c in componentes])
    grupos = np.asarray([str(c["familia_id"]) for c in componentes])
    classes = sorted(set(y.tolist()))
    mapa_cls = {c: i for i, c in enumerate(classes)}

    vec_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    x_tfidf = sparse.hstack([vec_word.fit_transform(textos), vec_char.fit_transform(textos)], format="csr")
    x_dens = np.vstack([embeddings_unicos[t] for t in textos]).astype(np.float32) * 0.5
    x_all = sparse.hstack([x_tfidf, sparse.csr_matrix(x_dens)], format="csr")

    cv = StratifiedGroupKFold(n_splits=min(n_splits, len(set(grupos))))
    probs_oof = np.zeros((len(componentes), len(classes)), dtype=float)
    for tr_idx, te_idx in cv.split(x_all, y, grupos):
        clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=42)
        clf.fit(x_all[tr_idx], y[tr_idx])
        probs_te = clf.predict_proba(x_all[te_idx])
        for col_local, cls_nome in enumerate(clf.classes_):
            probs_oof[te_idx, mapa_cls[str(cls_nome)]] = probs_te[:, col_local]

    resultados: list[dict[str, Any]] = []
    for idx, comp in enumerate(componentes):
        row = probs_oof[idx]
        idx_k4 = mapa_cls[comp["decisao_k4"]]
        idx_pred = int(np.argmax(row))
        resultados.append(
            {
                **comp,
                "oof_pred": classes[idx_pred],
                "p_oof_k4": float(row[idx_k4]),
                "p_oof_pred": float(row[idx_pred]),
                "margem_oof": float(row[idx_pred] - row[idx_k4]),
                "divergente_oof": classes[idx_pred] != comp["decisao_k4"],
            },
        )
    return resultados


def codificar_textos_com_cache(
    textos: list[str],
    *,
    indice: IndiceManuais2024,
    cache_npz: Path | None = None,
) -> dict[str, np.ndarray]:
    """Codifica textos únicos via ``hotchpotch/bekko-embedding-v1-a25m`` reutilizando cache em disco."""
    unicos = sorted(set(_norm_nfc(t) for t in textos))
    chave = hashlib.sha256(f"{indice.embedder_id}|{len(unicos)}|" .encode() + "\n".join(unicos).encode()).hexdigest()

    if cache_npz is not None and cache_npz.is_file():
        dados = np.load(cache_npz, allow_pickle=False)
        if str(dados["chave"].item()) == chave and dados["embeddings"].shape[0] == len(unicos):
            mats = dados["embeddings"]
            return {txt: mats[i] for i, txt in enumerate(unicos)}

    vecs = indice.codificar(unicos, batch_size=16)
    indice.descarregar()
    if cache_npz is not None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, chave=np.array(chave), embeddings=vecs.astype(np.float32))
    return {txt: vecs[i] for i, txt in enumerate(unicos)}


def verificar_citacoes_literais(
    citadas: list[int],
    recuperadas: list[dict[str, Any]],
) -> bool:
    """Invariante estrito de ADR-007: E_citadas não vazia e contida em E_recuperadas."""
    if not citadas or not recuperadas:
        return False
    ids_rec = {int(r["idx"]) for r in recuperadas}
    return all(int(c) in ids_rec for c in citadas)


def executar_varredura_universal_v6(
    *,
    caminho_v6: Path = Path("data/dataset_analitico/nlu_unificado/v6/treino.jsonl"),
    indice: IndiceManuais2024,
    cache_emb_comps: Path | None = None,
    limiar_cos_doc: float = 0.48,
    limiar_p_oof_suspeita: float = 0.65,
) -> dict[str, Any]:
    """Varre 100% dos 9.517 componentes (inclusive executar) sem ``__sem_hist__`` e marca candidatos."""
    anotacoes, comps = extrair_componentes_v6(caminho_v6)
    textos = [c["texto"] for c in comps]
    emb_map = codificar_textos_com_cache(textos, indice=indice, cache_npz=cache_emb_comps)

    oof_rows = executar_oof_limpo_agrupado(comps, emb_map)
    unicos_lista = sorted(emb_map)
    vecs_mat = np.vstack([emb_map[t] for t in unicos_lista]).astype(np.float32, copy=False)
    manuais_t = indice.embeddings.T
    top_por_texto: dict[str, list[dict[str, Any]]] = {}
    for ini in range(0, len(unicos_lista), 512):
        bloco_vecs = vecs_mat[ini : ini + 512]
        sims_bloco = bloco_vecs @ manuais_t
        top3_idx = np.argpartition(sims_bloco, -3, axis=1)[:, -3:]
        for local_i, txt in enumerate(unicos_lista[ini : ini + 512]):
            cands = top3_idx[local_i]
            ord_i = cands[np.argsort(-sims_bloco[local_i, cands])]
            top_por_texto[txt] = [
                {
                    "idx": indice.paragrafos[p].idx,
                    "fonte_id": indice.paragrafos[p].fonte_id,
                    "linha_inicio": indice.paragrafos[p].linha_inicio,
                    "cosseno": float(sims_bloco[local_i, p]),
                    "texto": indice.paragrafos[p].texto,
                }
                for p in ord_i.tolist()
            ]

    candidatos_doc: list[dict[str, Any]] = []
    candidatos_k4: list[dict[str, Any]] = []
    for row in oof_rows:
        hits = top_por_texto[row["texto"]]
        cos1 = hits[0]["cosseno"]
        passa_ato, motivo_ato = portao_ato_fala_documental(row["texto"])
        row["cos_top1_manual"] = cos1
        row["passa_ato_fala_doc"] = passa_ato
        row["motivo_veto_ato"] = motivo_ato
        row["hits_manuais"] = hits

        eh_cand_doc = passa_ato and cos1 >= limiar_cos_doc
        eh_anomalia_k4 = row["divergente_oof"] or (row["p_oof_k4"] < limiar_p_oof_suspeita)
        if eh_cand_doc:
            candidatos_doc.append(row)
        if eh_anomalia_k4:
            candidatos_k4.append(row)

    return {
        "total_anotacoes": len(anotacoes),
        "total_componentes": len(oof_rows),
        "anotacoes": anotacoes,
        "componentes": oof_rows,
        "candidatos_documental": candidatos_doc,
        "candidatos_anomalia_k4": candidatos_k4,
        "resumo": {
            "candidatos_doc_total": len(candidatos_doc),
            "candidatos_doc_de_executar": sum(1 for r in candidatos_doc if r["decisao_k4"] == "executar"),
            "candidatos_anomalia_k4": len(candidatos_k4),
            "divergentes_oof": sum(1 for r in oof_rows if r["divergente_oof"]),
        },
    }


def _ingerir_logs_subagentes_e2a(
    brain_root: Path,
    add_voto_fn: Any,
) -> None:
    sub_map = {
        "26efc2d7-8fff-4424-83f3-97e952e45f47": "juiz_1",
        "d446308b-4210-4e6b-851a-6351c7229f7a": "juiz_1",
        "2a46513a-291f-46fe-b1c6-d9735ff03114": "juiz_1",
        "2dd2ad9a-b724-4a2e-b564-26706ea4a41b": "juiz_2",
        "6e442d6e-571f-4542-8b80-4fc3260ab5ed": "juiz_2",
    }
    for sub_id, juiz in sub_map.items():
        log_p = brain_root / sub_id / ".system_generated/logs/transcript_full.jsonl"
        if not log_p.is_file():
            log_p = log_p.with_name("transcript.jsonl")
        if not log_p.is_file():
            continue
        for linha in log_p.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n"):
            if not linha.strip():
                continue
            step = json.loads(linha)
            txt = step.get("content", "")
            if step.get("type") != "PLANNER_RESPONSE" or '"itens"' not in txt:
                continue
            ini, fim = txt.find("{"), txt.rfind("}")
            if ini == -1 or fim <= ini:
                continue
            try:
                payload = json.loads(txt[ini : fim + 1])
            except json.JSONDecodeError:
                continue
            for k_raw, dec in payload.get("itens", {}).items():
                aid, cid = k_raw.split("|", 1)
                add_voto_fn(_chave_comp(aid, cid), juiz, dec, f"log_{sub_id[:8]}")


def consolidar_cache_revisoes_cegas(
    *,
    scratch_dir: Path,
    brain_root: Path,
    cache_saida: Path,
) -> dict[str, dict[str, Any]]:
    """Extrai revisões E2a já concluídas (scratch + logs de subagentes) e salva cache imutável JSONL."""
    registros: dict[str, dict[str, Any]] = {}

    def _add_voto(chave: str, papel: str, decisao: str, fonte: str) -> None:
        reg = registros.setdefault(chave, {"chave": chave, "votos": {}, "fontes": []})
        reg["votos"][papel] = decisao
        if fonte not in reg["fontes"]:
            reg["fontes"].append(fonte)

    if cache_saida.is_file():
        for linha in cache_saida.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n"):
            if linha.strip():
                item = json.loads(linha)
                registros[item["chave"]] = item

    r1_path = scratch_dir / "e2a_revisoes_fronteira_consolidadas.json"
    if r1_path.is_file():
        for r in json.loads(r1_path.read_text(encoding="utf-8")):
            ch = _chave_comp(r["id"], r["componente_id"])
            for campo, juiz in (("revisor_a", "juiz_1"), ("revisor_b", "juiz_2")):
                if campo in r:
                    _add_voto(ch, juiz, r[campo], "e2a_r1")
            registros[ch]["adjudicado"] = r.get("decisao_final")

    for arq_json, juiz in (
        ("revisao_e2a_r2_a_s3.json", "juiz_1"),
        ("revisao_e2a_r2_b_s3.json", "juiz_2"),
        ("revisao_e2a_r2_a_s4.json", "juiz_1"),
    ):
        p = scratch_dir / arq_json
        if p.is_file():
            for k_raw, dec in json.loads(p.read_text(encoding="utf-8")).get("itens", {}).items():
                aid, cid = k_raw.split("|", 1)
                _add_voto(_chave_comp(aid, cid), juiz, dec, arq_json)

    _ingerir_logs_subagentes_e2a(brain_root, _add_voto)
    cache_saida.parent.mkdir(parents=True, exist_ok=True)
    with cache_saida.open("w", encoding="utf-8") as fh:
        for ch in sorted(registros):
            fh.write(json.dumps(registros[ch], ensure_ascii=False) + "\n")
    return registros


def verificar_documentais_sequencial(
    candidatos: list[dict[str, Any]],
    *,
    modelo_b: PontuadorCrossEncoderLocal,
    modelo_nli: PontuadorNLIOnnxLocal,
    limiar_b: float,
    limiar_nli: float,
) -> dict[str, dict[str, Any]]:
    """Verifica candidatos documentais sequencialmente em memória baixa (Pico RSS <= 1,5 GB)."""
    if not candidatos:
        return {}
    resultados: dict[str, dict[str, Any]] = {}
    pares_ce: list[tuple[str, str]] = []
    hipoteses_possiveis: list[tuple[str, str]] = []
    mapa: list[tuple[int, int]] = []
    passam_portao: dict[int, bool] = {}

    for idx_c, cand in enumerate(candidatos):
        passa_ato, _ = portao_ato_fala_documental(cand["texto"])
        passam_portao[idx_c] = passa_ato
        if not passa_ato:
            resultados[cand["chave"]] = {
                "chave": cand["chave"],
                "suportado": False,
                "evidencias_citadas": [],
                "evidencias_recuperadas": [int(h["idx"]) for h in cand["hits_manuais"]],
                "max_mod_b": 0.0,
                "max_nli": 0.0,
            }
            continue
        limpa = cand["texto"].strip().rstrip("?.!;:")
        hip = f"O texto apresentado define ou responde diretamente, sem exigir consulta numérica a banco de dados, ao ponto: {limpa}."
        for idx_h, hit in enumerate(cand["hits_manuais"]):
            pares_ce.append((cand["texto"], hit["texto"]))
            hipoteses_possiveis.append((hit["texto"], hip))
            mapa.append((idx_c, idx_h))

    sb = modelo_b.pontuar_pares(pares_ce)
    modelo_b.descarregar()

    idxs_nli = [k for k, sc in enumerate(sb) if sc >= limiar_b]
    pares_nli = [hipoteses_possiveis[k] for k in idxs_nli]
    snli_filtrado = modelo_nli.pontuar_pares(pares_nli)
    modelo_nli.descarregar()
    nli_por_k: dict[int, float] = {k: float(res["entailment"]) for k, res in zip(idxs_nli, snli_filtrado, strict=True)}

    agrup: list[list[dict[str, Any]]] = [[] for _ in candidatos]
    for k, (idx_c, idx_h) in enumerate(mapa):
        hit = candidatos[idx_c]["hits_manuais"][idx_h]
        nli_ent = nli_por_k.get(k, 0.0)
        agrup[idx_c].append(
            {
                "idx_paragrafo": int(hit["idx"]),
                "fonte_id": hit["fonte_id"],
                "cosseno": float(hit["cosseno"]),
                "mod_b": float(sb[k]),
                "nli_entail": nli_ent,
                "passa": bool(sb[k] >= limiar_b and nli_ent >= limiar_nli),
            },
        )
    for idx_c, cand in enumerate(candidatos):
        if not passam_portao[idx_c]:
            continue
        hits_sc = agrup[idx_c]
        citadas = [h["idx_paragrafo"] for h in hits_sc if h["passa"]]
        rec_ok = verificar_citacoes_literais(citadas, cand["hits_manuais"])
        resultados[cand["chave"]] = {
            "chave": cand["chave"],
            "suportado": bool(rec_ok),
            "evidencias_citadas": citadas,
            "evidencias_recuperadas": [int(h["idx"]) for h in cand["hits_manuais"]],
            "max_mod_b": max((h["mod_b"] for h in hits_sc), default=0.0),
            "max_nli": max((h["nli_entail"] for h in hits_sc), default=0.0),
        }
    return resultados


def _decisao_efetiva_componente(
    comp_row: dict[str, Any],
    cache_revisao: dict[str, dict[str, Any]],
    verif_doc: dict[str, dict[str, Any]],
) -> tuple[str, str, str]:
    """Retorna ``(estrato, decisao_k5, motivo)`` para um componente do v6."""
    ch = comp_row["chave"]
    k4 = comp_row["decisao_k4"]
    rev = cache_revisao.get(ch, {})
    votos = rev.get("votos", {})
    adj = rev.get("adjudicado")
    v_doc = verif_doc.get(ch)

    dec_cega: str | None = adj
    if dec_cega is None and votos:
        vals = list(votos.values())
        if len(vals) >= 2 and len(set(vals)) == 1:
            dec_cega = vals[0]
        elif len(vals) >= 2 and len(set(vals)) > 1:
            return "estrato_4_ambiguo", k4, "desacordo_cegos_sem_adjudicacao"
        elif comp_row["divergente_oof"] or vals[0] == "documental" or vals[0] != k4:
            return "estrato_4_ambiguo", k4, "voto_unico_sem_consenso"

    if dec_cega == "documental":
        if v_doc is not None and v_doc.get("suportado"):
            return "estrato_2_descoberta_documental", "documental", "suporte_literal_e_local_verificado"
        return "estrato_4_ambiguo", k4, "documental_sem_evidencia_literal_verificada"

    if dec_cega is not None and dec_cega != k4:
        return "estrato_3_reclassificacao_k4", dec_cega, f"reclassificado_de_{k4}_para_{dec_cega}"

    if comp_row["divergente_oof"] and dec_cega is None:
        return "estrato_4_ambiguo", k4, "divergencia_oof_nao_revisada"

    return "estrato_1_consenso_k4", k4, "consenso_k4"


def materializar_estratos_v7(
    *,
    anotacoes_v6: list[AnotacaoNLU],
    componentes_oof: list[dict[str, Any]],
    cache_revisao: dict[str, dict[str, Any]],
    verif_doc: dict[str, dict[str, Any]],
    desenho: DesenhoExperimentalV7,
    pasta_saida: Path,
) -> dict[str, Any]:
    """Classifica os 4 estratos, separa ``conjunto_ambiguo_v6.jsonl`` e persiste planos MILP."""
    por_comp = {c["chave"]: c for c in componentes_oof}
    estratos_cont: Counter[str] = Counter()
    estoque_base: Counter[tuple[str, int, str]] = Counter()
    estoque_e3: Counter[tuple[str, int, str]] = Counter()
    ambiguidade: list[dict[str, Any]] = []
    itens_elegiveis_base: list[dict[str, Any]] = []
    itens_elegiveis_e3: list[dict[str, Any]] = []

    for anot in anotacoes_v6:
        estratos_item: list[str] = []
        decs_novas: dict[str, str] = {}
        motivos: list[str] = []
        ok_san = True
        prev_fim = 0
        ordenados = sorted(anot.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
        for c in ordenados:
            if not trecho_saneado_v6(anot.entrada, c.trecho, prev_fim):
                ok_san = False
            prev_fim = c.trecho.fim
            est, d_nova, mot = _decisao_efetiva_componente(por_comp[_chave_comp(anot.id, c.id)], cache_revisao, verif_doc)
            estratos_item.append(est)
            decs_novas[c.id] = d_nova
            motivos.append(mot)

        if not ok_san or "estrato_4_ambiguo" in estratos_item:
            est_final = "estrato_4_ambiguo"
            ambiguidade.append({"id": anot.id, "familia_id": anot.familia_id, "motivos": motivos or ["trecho_nao_saneado"]})
        elif "estrato_3_reclassificacao_k4" in estratos_item:
            est_final = "estrato_3_reclassificacao_k4"
        elif "estrato_2_descoberta_documental" in estratos_item:
            est_final = "estrato_2_descoberta_documental"
        else:
            est_final = "estrato_1_consenso_k4"
        estratos_cont[est_final] += 1

        if est_final == "estrato_4_ambiguo" or not ordenados:
            continue

        anot_mut = AnotacaoNLU(
            versao="2.0.0",
            id=anot.id,
            familia_id=anot.familia_id,
            entrada=anot.entrada,
            componentes=[c.model_copy(update={"decisao": decs_novas[c.id]}) for c in anot.componentes],
            esclarecimento=None,
        )
        topo = classificar_topologia_componentes(anot_mut.componentes, esclarecimento=None)
        cel = (decs_novas[ordenados[0].id], len(anot_mut.componentes), topo)
        reg = {"estrato": est_final, "celula": list(cel), "anotacao": anot_mut.model_dump(mode="json")}
        if est_final in {"estrato_1_consenso_k4", "estrato_2_descoberta_documental"}:
            estoque_base[cel] += 1
            estoque_e3[cel] += 1
            itens_elegiveis_base.append(reg)
            itens_elegiveis_e3.append(reg)
        elif est_final == "estrato_3_reclassificacao_k4":
            estoque_e3[cel] += 1
            itens_elegiveis_e3.append(reg)

    pasta_saida.mkdir(parents=True, exist_ok=True)
    with (pasta_saida / "conjunto_ambiguo_v6.jsonl").open("w", encoding="utf-8") as fh:
        for amb in ambiguidade:
            fh.write(json.dumps(amb, ensure_ascii=False) + "\n")
    with (pasta_saida / "elegiveis_v6_para_v7.jsonl").open("w", encoding="utf-8") as fh:
        for item in itens_elegiveis_e3:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    plano_base = gerar_e_persistir_plano_testemunha(
        pasta_saida / "plano_testemunha_base.json",
        desenho,
        estoque_v6_por_celula=dict(estoque_base),
    )
    plano_e3 = gerar_e_persistir_plano_testemunha(
        pasta_saida / "plano_testemunha_estrato3.json",
        desenho,
        estoque_v6_por_celula=dict(estoque_e3),
    )

    auditoria = {
        "versao_migracao": "adr007_v1.1.6",
        "estratos_por_item": dict(estratos_cont),
        "total_v6_itens": len(anotacoes_v6),
        "elegiveis_base": len(itens_elegiveis_base),
        "elegiveis_com_estrato3": len(itens_elegiveis_e3),
        "quarentena_ambigua": len(ambiguidade),
        "sha256_plano_base": plano_base["sha256"],
        "sha256_plano_estrato3": plano_e3["sha256"],
    }
    (pasta_saida / "auditoria_migracao_v6.json").write_text(
        json.dumps(auditoria, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return auditoria
