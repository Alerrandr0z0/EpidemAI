"""Benchmark controlado: Convexo puro vs mMiniLM-L6 INT8 vs Late Interaction (MaxSim)."""

from __future__ import annotations

import dataclasses
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from epidemai.core.config import Settings
from epidemai.rag.recuperacao.lexical import sem_acento
from epidemai.rag.recuperacao.retriever import RetrievalTrace, Retriever


def _casa_ev(c: dict, hits: list) -> bool:
    txt = sem_acento(" ".join(f"{h.titulo} {h.contexto} {h.corpo}" for h in hits))
    sp = c["spans"]
    if isinstance(sp[0], list):
        return all(any(sem_acento(a) in txt for a in g) for g in sp)
    return any(sem_acento(s) in txt for s in sp)


def _avaliar_listas(
    ev_casos: list[dict],
    rag_casos: list[dict],
    ev_hits_list: list[list],
    rag_hits_list: list[list],
) -> dict:
    ev1 = ev5 = 0
    ev_mrr = []
    for c, hits in zip(ev_casos, ev_hits_list):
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

    dom_span = dom_est = ood_ok = false_abs = 0
    rag_mrr = []
    for c, hits in zip(rag_casos, rag_hits_list):
        ab = len(hits) == 0
        if c["tipo"] == "dominio":
            if ab:
                false_abs += 1
            sp = c["trecho_esperado"].lower()
            gd = c["guide"].lower()
            if (not ab) and any(sp in f"{h.titulo} {h.contexto} {h.corpo}".lower() for h in hits[:5]):
                dom_span += 1
            if (not ab) and any(
                sp in f"{h.titulo} {h.contexto} {h.corpo}".lower() and gd in (h.guia or "").lower()
                for h in hits[:5]
            ):
                dom_est += 1
            m = 0.0
            if not ab:
                for r, h in enumerate(hits[:5], 1):
                    if sp in f"{h.titulo} {h.contexto} {h.corpo}".lower():
                        m = 1.0 / r
                        break
            rag_mrr.append(m)
        else:
            if ab:
                ood_ok += 1

    return {
        "ev_v1": {"@1": ev1, "@5": ev5, "mrr@5": round(statistics.mean(ev_mrr), 4)},
        "rag_v2": {
            "span@5": f"{dom_span}/40",
            "guia_estrito@5": f"{dom_est}/40",
            "mrr@5": round(statistics.mean(rag_mrr), 4),
            "ood": f"{ood_ok}/20",
            "falsas_abstencoes": false_abs,
        },
    }


def _carregar_projecao_linear(repo_id: str) -> torch.nn.Linear | None:
    for fname in ("1_Dense/model.safetensors", "1_Dense/pytorch_model.bin"):
        try:
            p = hf_hub_download(repo_id, fname)
            sd = load_file(p) if fname.endswith(".safetensors") else torch.load(p, map_location="cpu", weights_only=True)
            w = sd.get("linear.weight", sd.get("weight"))
            if w is not None:
                lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
                lin.weight.data.copy_(w.float())
                lin.eval()
                return lin
        except Exception:
            continue
    return None


class _LateInteractionScorer:
    def __init__(self, repo_id: str, *, trust_remote_code: bool = False, max_doc_len: int = 256, dim: int | None = None) -> None:
        self.repo_id = repo_id
        self.max_doc_len = max_doc_len
        self.dim = dim
        torch.set_num_threads(4)
        self.tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=trust_remote_code)
        self.model = AutoModel.from_pretrained(repo_id, trust_remote_code=trust_remote_code, dtype=torch.float32)
        self.model.eval()
        self.proj = _carregar_projecao_linear(repo_id)

    @torch.inference_mode()
    def encode_tokens(self, text: str, max_len: int) -> np.ndarray:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=max_len)
        out = self.model(**enc)
        h = out.last_hidden_state[0].float()  # (L, D)
        if self.proj is not None:
            h = self.proj(h)
        if self.dim is not None and h.shape[-1] > self.dim:
            h = h[:, : self.dim]
        h = torch.nn.functional.normalize(h.float(), p=2, dim=-1)
        return h.cpu().numpy().astype(np.float32)

    @staticmethod
    def quantize_int8(mat: np.ndarray) -> tuple[np.ndarray, float]:
        scale = float(np.max(np.abs(mat))) / 127.0 + 1e-12
        q = np.clip(np.round(mat / scale), -127, 127).astype(np.int8)
        return q, scale

    @staticmethod
    def maxsim_fp32(q: np.ndarray, d: np.ndarray) -> float:
        return float((q @ d.T).max(axis=1).sum())

    @staticmethod
    def maxsim_int8(q: np.ndarray, dq: np.ndarray, scale: float) -> float:
        return float(((q @ dq.T) * scale).max(axis=1).sum())


def main() -> None:
    cfg = Settings()
    ret = Retriever(cfg)
    ret.warmup_embeddings()
    ret.warmup_lexical()
    ret.warmup_reranker()

    ev_casos = json.loads(Path("data/avaliacao_evidencia_v1.json").read_text(encoding="utf-8"))["casos"]
    rag_casos = json.loads(Path("data/avaliacao_rag_v2.json").read_text(encoding="utf-8"))["casos"]

    resultados: list[dict] = []

    # 1. Baseline: COM Reranker (mMiniLM-L6 INT8)
    ret.cfg = dataclasses.replace(cfg, rerank_enabled=True)
    ev_h, rag_h, lats = [], [], []
    for c in ev_casos:
        ev_h.append(ret.buscar(c["pergunta"], top_k=5))
    for c in rag_casos:
        tr = RetrievalTrace()
        rag_h.append(ret.buscar(c["pergunta"], top_k=5, trace=tr))
        lats.append(tr.tempos_ms.get("total", 0.0))
    r_ce = {"nome": "mMiniLM-L6-v2-pt-v2 (OV INT8)", "licenca": "Apache-2.0", "lat_p50_ms": round(statistics.median(lats), 1)}
    r_ce.update(_avaliar_listas(ev_casos, rag_casos, ev_h, rag_h))
    resultados.append(r_ce)

    # 2. Baseline: SEM Reranker (Convexo puro) + coletar pools top-16
    ret.cfg = dataclasses.replace(cfg, rerank_enabled=False)
    ev_pools: list[list[int]] = []
    rag_pools: list[list[int]] = []
    ev_h0, rag_h0, lats0, first_stage_lats = [], [], [], []
    for c in ev_casos:
        tr = RetrievalTrace()
        ev_h0.append(ret.buscar(c["pergunta"], top_k=5, trace=tr))
        ev_pools.append(tr.pool_rerank[:16])
    for c in rag_casos:
        tr = RetrievalTrace()
        rag_h0.append(ret.buscar(c["pergunta"], top_k=5, trace=tr))
        rag_pools.append(tr.pool_rerank[:16])
        lats0.append(tr.tempos_ms.get("total", 0.0))
        if c["tipo"] == "dominio":
            first_stage_lats.append(tr.tempos_ms.get("total", 0.0))
    r_no = {"nome": "Convexo puro (sem reranker)", "licenca": "Apache-2.0", "lat_p50_ms": round(statistics.median(lats0), 1)}
    r_no.update(_avaliar_listas(ev_casos, rag_casos, ev_h0, rag_h0))
    resultados.append(r_no)

    # Unique candidate chunks across all pools
    all_cids = sorted({cid for pool in (ev_pools + rag_pools) for cid in pool})
    cid_text = dict(
        ret.db.execute(
            "SELECT id, texto FROM chunks WHERE id IN (%s)" % ",".join("?" * len(all_cids)),
            all_cids,
        )
    )
    print(f"Unique candidate chunks to pre-encode offline: {len(all_cids)}")

    # 3 & 4. Late Interaction models
    modelos = [
        ("VAGOsolutions/SauerkrautLM-Multi-ModernColBERT", "Apache-2.0", False, None),
        ("jinaai/jina-colbert-v2", "CC-BY-NC-4.0", True, 64),
    ]
    for repo_id, licenca, trc, dim in modelos:
        try:
            print(f"\nLoading {repo_id} ({licenca})...")
            scorer = _LateInteractionScorer(repo_id, trust_remote_code=trc, max_doc_len=256, dim=dim)
            t_enc = time.perf_counter()
            doc_fp32: dict[int, np.ndarray] = {}
            doc_i8: dict[int, tuple[np.ndarray, float]] = {}
            total_toks = 0
            for cid in all_cids:
                m = scorer.encode_tokens(cid_text.get(cid, ""), max_len=256)
                doc_fp32[cid] = m
                doc_i8[cid] = scorer.quantize_int8(m)
                total_toks += m.shape[0]
            enc_s = round(time.perf_counter() - t_enc, 1)
            avg_toks = total_toks / max(1, len(all_cids))
            vec_dim = next(iter(doc_fp32.values())).shape[1]
            est_mb_2703 = round((2703 * avg_toks * vec_dim) / (1024 * 1024), 1)
            print(f"  Pre-encoded {len(all_cids)} chunks in {enc_s}s | avg_toks={avg_toks:.1f} dim={vec_dim} | est_int8_2703={est_mb_2703} MB")

            for mode in ("fp32", "int8"):
                ev_hi, rag_hi = [], []
                q_ms, mx_ms = [], []
                for c, pool in zip(ev_casos, ev_pools):
                    if not pool:
                        ev_hi.append([])
                        continue
                    q = scorer.encode_tokens(c["pergunta"], max_len=64)
                    if mode == "fp32":
                        sc = {cid: scorer.maxsim_fp32(q, doc_fp32[cid]) for cid in pool}
                    else:
                        sc = {cid: scorer.maxsim_int8(q, *doc_i8[cid]) for cid in pool}
                    ord_ids = sorted(pool, key=sc.get, reverse=True)[:5]
                    ev_hi.append(ret._montar_hits_ordenados(ord_ids, sc, {x: ["maxsim"] for x in ord_ids}, sc))

                for c, pool in zip(rag_casos, rag_pools):
                    if not pool:
                        rag_hi.append([])
                        continue
                    t0 = time.perf_counter()
                    q = scorer.encode_tokens(c["pergunta"], max_len=64)
                    t1 = time.perf_counter()
                    if mode == "fp32":
                        sc = {cid: scorer.maxsim_fp32(q, doc_fp32[cid]) for cid in pool}
                    else:
                        sc = {cid: scorer.maxsim_int8(q, *doc_i8[cid]) for cid in pool}
                    t2 = time.perf_counter()
                    q_ms.append((t1 - t0) * 1000)
                    mx_ms.append((t2 - t1) * 1000)
                    ord_ids = sorted(pool, key=sc.get, reverse=True)[:5]
                    rag_hi.append(ret._montar_hits_ordenados(ord_ids, sc, {x: ["maxsim"] for x in ord_ids}, sc))

                est_tot = round(statistics.median(first_stage_lats) + statistics.median(q_ms) + statistics.median(mx_ms), 1)
                entry = {
                    "nome": f"{repo_id.split('/')[-1]} + MaxSim ({mode})",
                    "licenca": licenca,
                    "dim": vec_dim,
                    "est_index_int8_mb": est_mb_2703,
                    "query_encode_p50_ms": round(statistics.median(q_ms), 1),
                    "maxsim_p50_ms": round(statistics.median(mx_ms), 2),
                    "lat_p50_ms": est_tot,
                }
                entry.update(_avaliar_listas(ev_casos, rag_casos, ev_hi, rag_hi))
                resultados.append(entry)
        except Exception as exc:
            print(f"  ERROR loading/running {repo_id}: {exc}")
            resultados.append({"nome": repo_id, "licenca": licenca, "erro": str(exc)})

    out = Path("data/sweep/exp_late_interaction.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== RESUMO FINAL ===")
    for r in resultados:
        if "erro" in r:
            print(f"  {r['nome']:45s} | ERRO: {r['erro'][:120]}")
        else:
            print(
                f"  {r['nome']:45s} ({r['licenca']:12s}) | ev(@1={r['ev_v1']['@1']},@5={r['ev_v1']['@5']},mrr={r['ev_v1']['mrr@5']}) "
                f"| rag(est={r['rag_v2']['guia_estrito@5']},mrr={r['rag_v2']['mrr@5']}) | lat_p50={r['lat_p50_ms']}ms"
            )


if __name__ == "__main__":
    main()
