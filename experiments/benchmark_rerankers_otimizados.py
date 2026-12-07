"""Exporta (64k Tardelli-trim + INT8 pós-Gather) e compara dois rerankers otimizados no caminho real de RAG."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any

from epidemai.config import Settings
from epidemai.core.openvino_runtime import comprimir_pesos_openvino_int8
from epidemai.core.vocab_trim import (
    podar_tokenizer_bpe_json,
    podar_tokenizer_unigram_json,
)
from epidemai.retrieval import Retriever

RAIZ = Path(__file__).resolve().parents[1]
DB_PADRAO = RAIZ / "data/epidemai.db"
GABARITO_PADRAO = RAIZ / "data/perguntas_dominio_v2.json"
BEKKO_INT8_DIR = RAIZ / "data/models/bekko-ov-int8"
SAIDA_JSON = RAIZ / "data/sweep/comparacao_rerankers_otimizados.json"


def coletar_textos_corpus_pt(db_path: Path = DB_PADRAO) -> list[str]:
    """Coleta corpus PT-BR sem vazar ``data/perguntas_dominio_v2.json``."""
    textos: list[str] = []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        for (corpo,) in con.execute("SELECT corpo FROM chunks WHERE corpo IS NOT NULL"):
            if corpo.strip():
                textos.append(corpo)
    finally:
        con.close()

    for md in sorted((RAIZ / "docs").rglob("*.md")):
        if "archive" in md.parts:
            continue
        txt = md.read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            textos.append(txt[:4000])

    nlu_treino = RAIZ / "data/dataset_analitico/nlu_unificado/v6/treino.jsonl"
    if nlu_treino.is_file():
        for linha in nlu_treino.read_text(encoding="utf-8").splitlines():
            if not linha.strip():
                continue
            obj = json.loads(linha)
            p = obj.get("entrada", {}).get("pergunta", "")
            if p:
                textos.append(p)
    return textos


def exportar_reranker_otimizado(
    modelo_id: str,
    destino: Path,
    *,
    textos_corpus: list[str],
    vocab_alvo: int = 64000,
    max_length: int = 512,
) -> dict[str, Any]:
    import openvino as ov
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    destino.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(modelo_id, use_fast=True)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        modelo_id, attn_implementation="eager"
    )
    modelo.eval()

    freq: Counter[int] = Counter()
    for i in range(0, len(textos_corpus), 128):
        lote = textos_corpus[i : i + 128]
        encs = tok(lote, add_special_tokens=False, truncation=True, max_length=max_length)
        for ids in encs["input_ids"]:
            freq.update(ids)

    tj = json.loads(tok._tokenizer.to_str())
    ids_obrig = [
        int(x)
        for x in (
            tok.pad_token_id,
            tok.cls_token_id,
            tok.sep_token_id,
            tok.bos_token_id,
            tok.eos_token_id,
            tok.unk_token_id,
            tok.mask_token_id,
        )
        if x is not None
    ]
    tipo = tj.get("model", {}).get("type")
    if tipo == "Unigram":
        res = podar_tokenizer_unigram_json(
            tj, ids_obrigatorios=ids_obrig, vocab_alvo=vocab_alvo, frequencias=dict(freq)
        )
    elif tipo == "BPE":
        res = podar_tokenizer_bpe_json(
            tj, ids_obrigatorios=ids_obrig, vocab_alvo=vocab_alvo, frequencias=dict(freq)
        )
    else:
        raise ValueError(f"Tipo de tokenizer não suportado: {tipo}")

    (destino / "tokenizer.json").write_text(
        json.dumps(res.tokenizer_json, ensure_ascii=False), encoding="utf-8"
    )

    emb_orig = modelo.get_input_embeddings()
    w_orig = emb_orig.weight.detach()
    pad_novo = (
        res.old_to_new.get(emb_orig.padding_idx)
        if getattr(emb_orig, "padding_idx", None) is not None
        else None
    )
    emb_novo = torch.nn.Embedding(res.vocab_podado, w_orig.shape[1], padding_idx=pad_novo)
    with torch.no_grad():
        emb_novo.weight.copy_(w_orig[list(res.kept_old_ids)])
    modelo.set_input_embeddings(emb_novo)
    modelo.config.vocab_size = res.vocab_podado
    modelo.config.save_pretrained(str(destino))

    class _Wrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    dummy_ids = torch.ones((2, 64), dtype=torch.long)
    dummy_mask = torch.ones((2, 64), dtype=torch.long)
    xml_fp16 = destino / "openvino_model_fp16.xml"
    xml_int8 = destino / "openvino_model_int8.xml"
    ov_model = ov.convert_model(
        _Wrap(modelo),
        example_input=(dummy_ids, dummy_mask),
        input=[
            ("input_ids", ov.PartialShape([-1, -1]), ov.Type.i64),
            ("attention_mask", ov.PartialShape([-1, -1]), ov.Type.i64),
        ],
    )
    ov.save_model(ov_model, str(xml_fp16), compress_to_fp16=True)
    stats = comprimir_pesos_openvino_int8(xml_fp16, xml_int8)
    xml_fp16.unlink(missing_ok=True)
    xml_fp16.with_suffix(".bin").unlink(missing_ok=True)

    bin_mb = round(xml_int8.with_suffix(".bin").stat().st_size / (1024 * 1024), 2)
    info = {
        "modelo_id": modelo_id,
        "tokenizer_type": tipo,
        "vocab_original": res.vocab_original,
        "vocab_podado": res.vocab_podado,
        "reducao_vocab_pct": round(100.0 * (1.0 - res.vocab_podado / res.vocab_original), 2),
        "bin_mb": bin_mb,
        "stats_int8": stats,
    }
    (destino / "manifesto_otimizacao.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info


def _extrair_pool_candidatos(db_path: Path, gabarito_path: Path) -> list[dict[str, Any]]:
    bruto = json.loads(gabarito_path.read_text(encoding="utf-8"))
    casos = [c for c in bruto if not c.get("excluir")]
    cfg = Settings(
        index_db=db_path,
        embedding_openvino_dir=BEKKO_INT8_DIR,
        rerank_enabled=False,
    )
    ret = Retriever(cfg)
    pool: list[dict[str, Any]] = []
    for c in casos:
        candidatos = ret.buscar(c["pergunta"], top_k=20)
        pool.append({
            "pergunta": c["pergunta"],
            "gabarito": list(c["gabarito"]),
            "candidatos": [{"id": int(getattr(r, "chunk_id", getattr(r, "id", 0))), "corpo": str(getattr(r, "corpo", getattr(r, "texto", "")))} for r in candidatos],
        })
    return pool


_SUBPROCESS_EVAL_OV = r"""
import json, statistics, sys, time
from pathlib import Path
import numpy as np
from epidemai.core.openvino_runtime import liberar_memoria_arena
from epidemai.rag.recuperacao.openvino_reranker import OpenVinoReranker

modelo_dir = Path(sys.argv[1])
pool = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))

def mem():
    s = {}
    for l in open("/proc/self/status"):
        if l.startswith(("VmRSS:", "VmHWM:", "VmSwap:")):
            k, v = l.split(":", 1)
            s[k] = round(int(v.strip().split()[0]) / 1024, 1)
    return s

rr = OpenVinoReranker(modelo_dir, threads=4, max_length=512, batch_size=20)
_ = rr.predict([("aquecimento srag", "SRAG é síndrome respiratória aguda grave")])

lats_ms = []
n_pares = 0
ranks = []
for item in pool:
    pares = [(item["pergunta"], c["corpo"]) for c in item["candidatos"]]
    n_pares += len(pares)
    t0 = time.perf_counter()
    scores = rr.predict(pares, batch_size=20, ordenar_por_comprimento=True)
    lats_ms.append((time.perf_counter() - t0) * 1000.0)
    ord_idx = np.argsort(-scores)
    ranks.append(([item["candidatos"][i]["id"] for i in ord_idx], set(item["gabarito"])))

liberar_memoria_arena()
m = mem()
out = {
    "torch_loaded": "torch" in sys.modules,
    "transformers_loaded": "transformers" in sys.modules,
    "mem_mb": m,
    "p50_ms": round(statistics.median(lats_ms), 1),
    "p95_ms": round(sorted(lats_ms)[int(0.95 * len(lats_ms))], 1),
    "ms_por_par": round(sum(lats_ms) / max(n_pares, 1), 2),
}
for k in (1, 3, 5):
    succ = sum(1 for r, g in ranks if set(r[:k]) & g)
    rec = sum(len(set(r[:k]) & g) / len(g) for r, g in ranks if g)
    out[f"success@{k}"] = round(100.0 * succ / len(ranks), 2)
    out[f"recall@{k}"] = round(100.0 * rec / len(ranks), 2)
mrr = 0.0
for r, g in ranks:
    for pos, cid in enumerate(r[:10], start=1):
        if cid in g:
            mrr += 1.0 / pos
            break
out["mrr@10"] = round(100.0 * mrr / len(ranks), 2)
print(json.dumps(out))
"""

_SUBPROCESS_EVAL_PT = r"""
import json, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

modelo_id = sys.argv[1]
pool = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))

tok = AutoTokenizer.from_pretrained(modelo_id)
mod = AutoModelForSequenceClassification.from_pretrained(modelo_id, attn_implementation="eager").eval()
lats_ms = []
n_pares = 0
ranks = []
with torch.inference_mode():
    for item in pool:
        pares = [(item["pergunta"], c["corpo"]) for c in item["candidatos"]]
        n_pares += len(pares)
        t0 = time.perf_counter()
        inp = tok([p[0] for p in pares], [p[1] for p in pares], padding=True, truncation=True, max_length=512, return_tensors="pt")
        scores = mod(**inp).logits.squeeze(-1).cpu().numpy()
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        ord_idx = np.argsort(-scores)
        ranks.append(([item["candidatos"][i]["id"] for i in ord_idx], set(item["gabarito"])))

out = {
    "p50_ms": round(statistics.median(lats_ms), 1),
    "ms_por_par": round(sum(lats_ms) / max(n_pares, 1), 2),
}
for k in (1, 3, 5):
    succ = sum(1 for r, g in ranks if set(r[:k]) & g)
    rec = sum(len(set(r[:k]) & g) / len(g) for r, g in ranks if g)
    out[f"success@{k}"] = round(100.0 * succ / len(ranks), 2)
    out[f"recall@{k}"] = round(100.0 * rec / len(ranks), 2)
mrr = 0.0
for r, g in ranks:
    for pos, cid in enumerate(r[:10], start=1):
        if cid in g:
            mrr += 1.0 / pos
            break
out["mrr@10"] = round(100.0 * mrr / len(ranks), 2)
print(json.dumps(out))
"""

_SUBPROCESS_STACK_4M = r"""
import hashlib, json, sys
from pathlib import Path
from epidemai.core.openvino_runtime import liberar_memoria_arena
from epidemai.nlu.servico import ServicoNLU
from epidemai.rag.recuperacao.openvino_embedder import OpenVinoEmbedder
from epidemai.consultas.planejador_encoder import _ExtratorGLiNER2Lazy
from epidemai.rag.recuperacao.openvino_reranker import OpenVinoReranker

reranker_dir = Path(sys.argv[1])
ckpt = Path("data/models/nlu-caminho-b-v3_2/melhor_fp16.pt")
cfg = json.loads(Path("data/models/nlu-caminho-b-v3_2/config_treino.json").read_text())
sha = hashlib.file_digest(ckpt.open("rb"), "sha256").hexdigest()

srv = ServicoNLU(
    checkpoint=ckpt, base="Itau-Unibanco/NorBERTo-base",
    revisao=cfg["revisao"], config=cfg, sha256_checkpoint=sha,
    openvino_xml=Path("data/models/nlu-caminho-b-v3_2/openvino_int8/norberto_encoder_int8.xml"),
)
srv.predizer("Quantos casos de SRAG em 2024?", [])
emb = OpenVinoEmbedder("data/models/bekko-ov-int8")
emb.encode(["Quantos casos de SRAG em 2024?"])
ext = _ExtratorGLiNER2Lazy("fastino/gliner2-multi-v1", openvino_xml=Path("data/models/gliner2-ov-int8/gliner2_encoder_int8.xml"), torch_threads=4)
ext.extrair("Quantos casos de SRAG em 2024?", ["ano", "agravo"])
rr = OpenVinoReranker(reranker_dir, threads=4, max_length=512, batch_size=20)
rr.predict([("o que é srag", "SRAG é síndrome respiratória aguda grave")])
liberar_memoria_arena()

s = {}
for l in open("/proc/self/status"):
    if l.startswith(("VmRSS:", "VmHWM:", "VmSwap:")):
        k, v = l.split(":", 1)
        s[k] = round(int(v.strip().split()[0]) / 1024, 1)
s["Total"] = round(s["VmRSS"] + s["VmSwap"], 1)
s["zero_torch"] = ("torch" not in sys.modules and "transformers" not in sys.modules and "gliner2" not in sys.modules)
print(json.dumps(s))
"""


def _rodar_sub(codigo: str, *args: str) -> dict[str, Any]:
    res = subprocess.run([sys.executable, "-c", codigo, *args], capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    textos = coletar_textos_corpus_pt()
    print(f"Corpus PT-BR coletado: {len(textos)} documentos (sem vazamento do gabarito)")

    dir_mm = RAIZ / "data/models/mMiniLM-L6-v2-pt-v2-ov-trim64k-int8"
    dir_hl = RAIZ / "data/models/multilingual-reranker-small-ov-trim64k-int8"
    if (dir_mm / "manifesto_otimizacao.json").is_file():
        info_mm = json.loads((dir_mm / "manifesto_otimizacao.json").read_text(encoding="utf-8"))
    else:
        info_mm = exportar_reranker_otimizado("unicamp-dl/mMiniLM-L6-v2-pt-v2", dir_mm, textos_corpus=textos)
    if (dir_hl / "manifesto_otimizacao.json").is_file():
        info_hl = json.loads((dir_hl / "manifesto_otimizacao.json").read_text(encoding="utf-8"))
    else:
        info_hl = exportar_reranker_otimizado("Horizon-Labs/multilingual-reranker-small", dir_hl, textos_corpus=textos)

    pool = _extrair_pool_candidatos(DB_PADRAO, GABARITO_PADRAO)
    pool_path = RAIZ / "data/sweep/.pool_rerankers_tmp.json"
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    pool_path.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")

    try:
        res_a = _rodar_sub(_SUBPROCESS_EVAL_OV, str(RAIZ / "data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8"), str(pool_path))
        res_b = _rodar_sub(_SUBPROCESS_EVAL_OV, str(dir_mm), str(pool_path))
        res_c = _rodar_sub(_SUBPROCESS_EVAL_PT, "Horizon-Labs/multilingual-reranker-small", str(pool_path))
        res_d = _rodar_sub(_SUBPROCESS_EVAL_OV, str(dir_hl), str(pool_path))

        stack_b = _rodar_sub(_SUBPROCESS_STACK_4M, str(dir_mm))
        stack_d = _rodar_sub(_SUBPROCESS_STACK_4M, str(dir_hl))
    finally:
        pool_path.unlink(missing_ok=True)

    relatorio = {
        "exports": {"mMiniLM_trim64k_int8": info_mm, "multilingual_reranker_small_trim64k_int8": info_hl},
        "eval_rag": {
            "A_mMiniLM_atual_250k": res_a,
            "B_mMiniLM_trim64k_int8": res_b,
            "C_HorizonLabs_ref_fp32": res_c,
            "D_HorizonLabs_trim64k_int8": res_d,
        },
        "stack_4modelos_zero_torch": {
            "com_mMiniLM_trim64k_int8": stack_b,
            "com_HorizonLabs_trim64k_int8": stack_d,
        },
    }
    SAIDA_JSON.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
