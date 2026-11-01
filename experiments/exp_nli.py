"""
EXPERIMENTO — FILTRO NLI: RAM, LATÊNCIA E BENEFÍCIO NO GABARITO (v2)
====================================================================
Compara três famílias para o gate pré-LLM:
  A. NLI multilíngue ONNX int8 (MiniLMv2-L6-mnli-xnli ~107 MB; mDeBERTa-v3-base-xnli ~338 MB)
     em 4 formulações de hipótese (a pergunta nunca é uma hipótese NLI natural):
       verbatim .... hipótese = pergunta
       topico ...... hipótese = "Informações sobre: <pergunta sem ?>"
       responde .... hipótese = "Este texto responde à pergunta: <pergunta>"
       qa_premissa . premissa = "Pergunta: <q>\nTrecho: <chunk>"; hipótese = "O trecho responde à pergunta."
  B. Cross-encoder de reranking (score como relevância):
       ce-pt ....... unicamp-dl/mMiniLM-L6-v2-pt-v2 (JÁ carregado em produção no rerank → 0 MB extra)
       ce-small .... Horizon-Labs/multilingual-reranker-small (ModernBERT, cacheado, 562 MB fp32)

Métricas (gabarito de 24 perguntas): mantém% de positivos, descarta% de negativos
(de outro agravo), falsos-descartes, AUC de separação, RAM delta (RSS) e latência p50/p95
por par em 4 threads (taskset -c 0,2,4,6).

Uso:
    taskset -c 0,2,4,6 ~/rvenv/bin/python experiments/exp_nli.py
"""
from __future__ import annotations

import json
import resource
import sqlite3
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil

RAIZ = Path(__file__).resolve().parent.parent
DB = RAIZ / "data" / "epidemai.db"
GABARITO = RAIZ / "data" / "perguntas_dominio_v2.json"
MAX_LEN = 512
MAX_NEG_POR_PERGUNTA = 8

ONNX = {
    "minilm-l6-int8": ("onnx-community/multilingual-MiniLMv2-L6-mnli-xnli-ONNX", "onnx/model_int8.onnx"),
    "mdeberta-int8": ("onnx-community/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX", "onnx/model_int8.onnx"),
}
CE = {
    "ce-pt": ("unicamp-dl/mMiniLM-L6-v2-pt-v2", 0.0),      # logit cru: > 0 = relevante
    "ce-small": ("Horizon-Labs/multilingual-reranker-small", 0.5),  # sigmoide
}

FORMULACOES = {
    "verbatim": lambda q, ch: (ch, q),
    "topico": lambda q, ch: (ch, f"Informações sobre: {q.rstrip('?')}"),
    "responde": lambda q, ch: (ch, f"Este texto responde à pergunta: {q}"),
    "qa_premissa": lambda q, ch: (f"Pergunta: {q}\nTrecho: {ch}", "O trecho responde à pergunta."),
}


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def pico_mb(rss_base: float) -> float:
    """Pico de RSS do processo (ru_maxrss, KB no Linux) desde o baseline."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - rss_base


def carregar_casos() -> tuple[list[dict], dict[int, str]]:
    casos = json.loads(GABARITO.read_text(encoding="utf-8"))
    ids = {i for c in casos for i in c["gabarito"]}
    db = sqlite3.connect(DB)
    corpos = {i: (c or "") for i, c in db.execute(
        f"SELECT id, corpo FROM chunks WHERE id IN ({','.join('?' * len(ids))})", tuple(ids))}
    db.close()
    return casos, corpos


def montar_pares(casos: list[dict], corpos: dict[int, str]) -> list[tuple[str, str, int]]:
    pares = []
    for c in casos:
        for cid in c["gabarito"]:
            if corpos.get(cid):
                pares.append((corpos[cid], c["pergunta"], 1))
    for c in casos:
        outros = [i for o in casos for i in o["gabarito"] if i not in c["gabarito"]]
        for cid in outros[:MAX_NEG_POR_PERGUNTA]:
            if corpos.get(cid):
                pares.append((corpos[cid], c["pergunta"], 0))
    return pares


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    v = np.array([(p, 1) for p in pos] + [(n, 0) for n in neg], dtype=float)
    ordem = v[:, 0].argsort()
    ranks = np.empty(len(v))
    ranks[ordem] = np.arange(1, len(v) + 1)
    r_pos = ranks[v[:, 1] == 1].sum()
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def resumo(nome: str, ram: float, disco: float, tempos: list[float],
           scores_pos: list[float], scores_neg: list[float], corte: float) -> dict:
    return {
        "modelo": nome,
        "disco_mb": round(disco, 1),
        "ram_mb": round(ram, 1),
        "lat_p50_ms": round(statistics.median(tempos), 1),
        "lat_p95_ms": round(sorted(tempos)[int(len(tempos) * 0.95)], 1),
        "mantem_pos_pct": round(100 * sum(s > corte for s in scores_pos) / len(scores_pos), 1),
        "descarta_neg_pct": round(100 * sum(s <= corte for s in scores_neg) / len(scores_neg), 1),
        "falsos_descartes": sum(s <= corte for s in scores_pos),
        "positivos": len(scores_pos),
        "auc": round(auc(scores_pos, scores_neg), 3),
        "pos_mediana": round(statistics.median(scores_pos), 3),
        "neg_mediana": round(statistics.median(scores_neg), 3),
    }


def avaliar_onnx(nome: str, repo: str, arquivo: str, pares) -> list[dict]:
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    local = Path(snapshot_download(repo, allow_patterns=["config.json", "tokenizer.json",
                                                         arquivo, "tokenizer_config.json"]))
    cfg = json.loads((local / "config.json").read_text(encoding="utf-8"))
    id2label = {int(k): v.lower() for k, v in cfg.get(
        "id2label", {"0": "entailment", "1": "neutral", "2": "contradiction"}).items()}
    ent = next(i for i, v in id2label.items() if v.startswith("entail"))

    tok = Tokenizer.from_file(str(local / "tokenizer.json"))
    tok.enable_truncation(max_length=MAX_LEN)
    onnx_path = local / arquivo

    rss0 = rss_mb()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    ram, disco = pico_mb(rss0), onnx_path.stat().st_size / 1e6
    nomes_in = {i.name for i in sess.get_inputs()}
    saida = [o.name for o in sess.get_outputs()]

    def prob_entail(a: str, b: str) -> float:
        enc = tok.encode(a, b)
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
        if "token_type_ids" in nomes_in:
            feed["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
        logits = sess.run(saida, feed)[0][0]
        e = np.exp(logits - logits.max())
        return float((e / e.sum())[ent])

    for ch, q, _ in pares[:5]:
        prob_entail(*FORMULACOES["verbatim"](q, ch))

    out = []
    for f_nome, f in FORMULACOES.items():
        tempos, sp, sn = [], [], []
        for ch, q, rotulo in pares:
            a, b = f(q, ch)
            t = time.perf_counter()
            s = prob_entail(a, b)
            tempos.append((time.perf_counter() - t) * 1000)
            (sp if rotulo == 1 else sn).append(s)
        out.append(resumo(f"{nome}[{f_nome}]", ram, disco, tempos, sp, sn, 0.5))
    return out


def avaliar_ce(nome: str, repo: str, corte: float, pares) -> dict:
    from sentence_transformers import CrossEncoder   # import antes do baseline de RAM

    rss0 = rss_mb()
    ce = CrossEncoder(repo, max_length=MAX_LEN)
    ram = pico_mb(rss0)
    disco = 0.0
    for ext in ("safetensors", "bin"):
        achados = sorted(Path("~/.cache/huggingface/hub").expanduser().glob(
            f"models--{repo.replace('/', '--')}/snapshots/*/*.{ext}"))
        if achados:
            disco = achados[0].stat().st_size / 1e6
            break

    for ch, q, _ in pares[:5]:
        ce.predict([(q, ch)])

    tempos, sp, sn = [], [], []
    for ch, q, rotulo in pares:
        t = time.perf_counter()
        s = float(ce.predict([(q, ch)])[0])
        tempos.append((time.perf_counter() - t) * 1000)
        (sp if rotulo == 1 else sn).append(s)
    return resumo(nome, ram, disco, tempos, sp, sn, corte)


def main() -> None:
    casos, corpos = carregar_casos()
    pares = montar_pares(casos, corpos)
    alvo = sys.argv[1] if len(sys.argv) > 1 else None
    if not alvo:
        print(f"gabarito: {len(casos)} perguntas | pares: {len(pares)} "
              f"({sum(r for _, _, r in pares)} positivos) | RSS inicial {rss_mb():.0f} MB")
    for nome, (repo, arq) in ONNX.items():
        if alvo and alvo != nome:
            continue
        try:
            for r in avaliar_onnx(nome, repo, arq, pares):
                print(json.dumps(r, ensure_ascii=False))
        except Exception as e:
            print(json.dumps({"modelo": nome, "erro": f"{type(e).__name__}: {e}"}))
    for nome, (repo, corte) in CE.items():
        if alvo and alvo != nome:
            continue
        try:
            print(json.dumps(avaliar_ce(nome, repo, corte, pares), ensure_ascii=False))
        except Exception as e:
            print(json.dumps({"modelo": nome, "erro": f"{type(e).__name__}: {e}"}))


if __name__ == "__main__":
    main()
