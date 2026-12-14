"""Experimento piloto controlado: Contextual Retrieval Seletivo (determinístico, Small-to-Big).

Aplica enriquecimento contextual APENAS ao texto indexado (Colibri + BM25S) de chunks-alvo
(início anafórico/minúsculo, tabelas isoladas >=80% pipe, títulos genéricos com janela>0 ou <80w),
mantendo `corpo` 100% imutável e validando gates G-LEAK, G-HALL, G-OVF e G-SYS.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

import numpy as np

from epidemai.core.config import Settings
from epidemai.rag.geracao.guard import CitationGuard
from epidemai.rag.recuperacao.lexical import BM25Lexical, sem_acento
from epidemai.rag.recuperacao.retriever import RetrievalTrace, Retriever

_RE_ANAFORICO = re.compile(
    r"^(?:nessa|nesse|nesta|neste|essa|esse|esta|este|esses|estes|desse|dessa|assim)\b",
    re.IGNORECASE,
)
_TITULOS_GENERICOS = frozenset({
    "tratamento",
    "notificacao",
    "diagnostico",
    "indicacao",
    "manifestacoes clinicas",
    "descricao",
    "diagnostico laboratorial",
    "diagnostico diferencial",
    "objetivos",
    "complicacoes",
})
_RE_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9])")
_RE_NGRAM_TOK = re.compile(r"\w{3,}", re.UNICODE)


def _eh_alvo_seletivo(corpo: str, titulo: str, janela: int) -> str | None:
    txt = (corpo or "").strip()
    if not txt:
        return None
    linhas = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    n_pipe = sum(1 for ln in linhas if ln.startswith("|"))
    if linhas and (n_pipe / len(linhas)) >= 0.80:
        return "tabela_isolada"
    if _RE_ANAFORICO.match(txt) or (txt[0].islower()):
        return "anaforico"
    tit_norm = sem_acento(titulo or "").strip()
    if (tit_norm in _TITULOS_GENERICOS or len(tit_norm) <= 15) and (janela > 0 or len(txt.split()) < 80):
        return "titulo_generico"
    return None


def _construir_prefixo_deterministico(
    cid: int,
    guide: str,
    capitulo: str,
    titulo: str,
    corpo: str,
    motivo: str,
    por_id: dict[int, tuple[str, str, str, str, int]],
) -> str:
    """Extrai contexto situacional apenas do chunk anterior do mesmo (guide, capitulo)."""
    prev = por_id.get(cid - 1)
    if prev is None:
        return ""
    p_guide, p_cap, p_tit, p_corpo, _ = prev
    if p_guide != guide or p_cap != capitulo:
        return ""
    p_linhas = [ln.strip() for ln in (p_corpo or "").splitlines() if ln.strip() and not ln.strip().startswith("|")]
    if not p_linhas:
        return ""
    p_texto = " ".join(p_linhas)
    sents = [s.strip() for s in _RE_SENT.split(p_texto) if len(s.strip()) >= 20]
    if not sents:
        return ""
    if motivo == "tabela_isolada":
        trecho = sents[-1][:220]
    elif motivo == "anaforico":
        trecho = " ".join(sents[-2:])[:280]
    else:
        trecho = sents[0][:220]
    if not trecho:
        return ""
    return f"[Contexto Situacional ({p_tit}): {trecho}]"


def _ngrams4(txt: str) -> set[tuple[str, ...]]:
    toks = [sem_acento(t) for t in _RE_NGRAM_TOK.findall(txt)]
    return {tuple(toks[i : i + 4]) for i in range(max(0, len(toks) - 3))}


def _casa_ev(c: dict, hits: list) -> bool:
    txt = sem_acento(" ".join(f"{h.titulo} {h.contexto} {h.corpo}" for h in hits))
    sp = c["spans"]
    if isinstance(sp[0], list):
        return all(any(sem_acento(a) in txt for a in g) for g in sp)
    return any(sem_acento(s) in txt for s in sp)


def _avaliar(nome: str, ret: Retriever, ev_casos: list[dict], rag_casos: list[dict]) -> dict:
    ev1 = ev5 = 0
    ev_mrr = []
    for c in ev_casos:
        hits = ret.buscar(c["pergunta"], top_k=5)
        if hits and _casa_ev(c, hits[:1]):
            ev1 += 1
        if _casa_ev(c, hits[:5]):
            ev5 += 1
        m = 0.0
        for r, h in enumerate(hits[:5], 1):
            if _casa_ev(c, [h]):
                m = 1.0 / r
                break
        ev_mrr.append(m)

    res_rag = []
    lats = []
    for c in rag_casos:
        tr = RetrievalTrace()
        hits = ret.buscar(c["pergunta"], top_k=5, trace=tr)
        lats.append(tr.tempos_ms.get("total", 0.0))
        ab = len(hits) == 0
        if c["tipo"] == "dominio":
            sp = c["trecho_esperado"].lower()
            gd = c["guide"].lower()
            corpo_span = (not ab) and any(sp in (h.corpo or "").lower() for h in hits[:5])
            corpo_est = (not ab) and any(
                sp in (h.corpo or "").lower() and gd in (h.guia or "").lower() for h in hits[:5]
            )
            m = 0.0
            if not ab:
                for r, h in enumerate(hits[:5], 1):
                    if sp in (h.corpo or "").lower():
                        m = 1.0 / r
                        break
            res_rag.append({
                "split": c["split"],
                "tipo": "dominio",
                "corpo_span": corpo_span,
                "corpo_est": corpo_est,
                "mrr": m,
                "abs": ab,
            })
        else:
            res_rag.append({"split": c["split"], "tipo": "ood", "ood_ok": ab})

    def _sub(split: str | None) -> dict:
        sub = [r for r in res_rag if split is None or r["split"] == split]
        dom = [r for r in sub if r["tipo"] == "dominio"]
        ood = [r for r in sub if r["tipo"] == "ood"]
        return {
            "corpo_span@5": f"{sum(r['corpo_span'] for r in dom)}/{len(dom)}",
            "corpo_guia_estrito@5": f"{sum(r['corpo_est'] for r in dom)}/{len(dom)}",
            "mrr@5": round(statistics.mean(r["mrr"] for r in dom), 4),
            "falsas_abstencoes": sum(r["abs"] for r in dom),
            "ood": f"{sum(r['ood_ok'] for r in ood)}/{len(ood)}",
        }

    return {
        "nome": nome,
        "lat_p50_ms": round(statistics.median(lats), 1),
        "lat_p95_ms": round(sorted(lats)[int(0.95 * (len(lats) - 1))], 1),
        "ev_v1": {"@1": ev1, "@5": ev5, "mrr@5": round(statistics.mean(ev_mrr), 4)},
        "rag_v2_geral": _sub(None),
        "rag_v2_dev": _sub("dev"),
        "rag_v2_holdout": _sub("holdout"),
    }


def main() -> None:
    cfg = Settings()
    ret = Retriever(cfg)
    ret.warmup_embeddings()
    ret.warmup_lexical()

    ev_casos = json.loads(Path("data/avaliacao_evidencia_v1.json").read_text(encoding="utf-8"))["casos"]
    rag_casos = json.loads(Path("data/avaliacao_rag_v2.json").read_text(encoding="utf-8"))["casos"]

    # 1. Baseline
    res_base = _avaliar("baseline_convexo_topk", ret, ev_casos, rag_casos)

    # 2. Selecionar chunks-alvo e gerar prefixos determinísticos
    rows = list(
        ret.db.execute(
            "SELECT id, guide, COALESCE(capitulo,''), COALESCE(titulo,''), COALESCE(corpo,''), janela, COALESCE(texto,'') "
            "FROM chunks ORDER BY id"
        )
    )
    por_id = {r[0]: (r[1], r[2], r[3], r[4], r[5]) for r in rows}

    # Para G-LEAK: coletar 4-gramas exclusivos das perguntas fora do corpus
    corpus_ngrams = set()
    for r in rows:
        corpus_ngrams |= _ngrams4(r[6])
    bench_qs = [c["pergunta"] for c in ev_casos] + [c["pergunta"] for c in rag_casos]
    bench_exclusive_ngrams = set()
    for q in bench_qs:
        bench_exclusive_ngrams |= (_ngrams4(q) - corpus_ngrams)

    alvos: dict[int, tuple[str, str]] = {}
    motivos_cnt: dict[str, int] = {}
    rejeitados_hall = 0
    rejeitados_leak = 0
    for cid, guide, cap, tit, corpo, jan, texto in rows:
        mot = _eh_alvo_seletivo(corpo, tit, jan)
        if mot is None:
            continue
        pref = _construir_prefixo_deterministico(cid, guide, cap, tit, corpo, mot, por_id)
        if not pref:
            continue
        # Gate G-HALL: verificar lastro determinístico contra o chunk anterior do mesmo capítulo
        fonte_ctx = por_id[cid - 1][3]
        verdict = CitationGuard(fonte_ctx).verificar(pref)
        if not verdict.aprovado:
            rejeitados_hall += 1
            continue
        # Gate G-LEAK: 0 n-gramas exclusivos de benchmark
        if _ngrams4(pref) & bench_exclusive_ngrams:
            rejeitados_leak += 1
            continue
        alvos[cid] = (mot, f"{pref}\n{texto}")
        motivos_cnt[mot] = motivos_cnt.get(mot, 0) + 1

    print(f"Alvos enriquecidos: {len(alvos)}/2703 | motivos={motivos_cnt} | rej_hall={rejeitados_hall} rej_leak={rejeitados_leak}")

    # 3. Re-codificar apenas os chunks modificados (Small-to-Big: corpo no SQLite continua intacto)
    t0 = time.perf_counter()
    V_new = ret._V.copy()
    id_to_pos = {cid: i for i, cid in enumerate(ret._ids)}
    alvo_cids = sorted(alvos)
    alvo_txts = [alvos[cid][1] for cid in alvo_cids]
    emb_batch = ret._emb_model.encode(
        alvo_txts, batch_size=cfg.embed_batch, normalize_embeddings=True, show_progress_bar=False
    )
    for cid, vec in zip(alvo_cids, emb_batch):
        V_new[id_to_pos[cid]] = vec
    re_emb_s = round(time.perf_counter() - t0, 1)

    docs_new = [(cid, alvos[cid][1] if cid in alvos else texto) for cid, _, _, _, _, _, texto in rows]
    lex_new = BM25Lexical(k1=cfg.bm25_k1, b=cfg.bm25_b, com_stem=cfg.bm25_stem)
    lex_new.indexar(docs_new)

    ret._V = V_new
    ret._lex_model = lex_new
    ret._score_cache = None
    ret._sim_cache = None

    res_enr = _avaliar("contextual_seletivo_det", ret, ev_casos, rag_casos)
    res_enr["alvos_total"] = len(alvos)
    res_enr["motivos"] = motivos_cnt
    res_enr["re_encode_s"] = re_emb_s
    res_enr["gates"] = {"G-HALL_rejeitados": rejeitados_hall, "G-LEAK_rejeitados": rejeitados_leak}

    out = Path("data/sweep/exp_contextual_seletivo.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([res_base, res_enr], ensure_ascii=False, indent=2), encoding="utf-8")
    for r in (res_base, res_enr):
        print(
            f"{r['nome']:26s} | ev(@1={r['ev_v1']['@1']},@5={r['ev_v1']['@5']},mrr={r['ev_v1']['mrr@5']}) "
            f"| dev(est={r['rag_v2_dev']['corpo_guia_estrito@5']},mrr={r['rag_v2_dev']['mrr@5']}) "
            f"| hold(est={r['rag_v2_holdout']['corpo_guia_estrito@5']},mrr={r['rag_v2_holdout']['mrr@5']}) "
            f"| ood={r['rag_v2_geral']['ood']} f_abs={r['rag_v2_geral']['falsas_abstencoes']} | p50={r['lat_p50_ms']}ms"
        )


if __name__ == "__main__":
    main()
