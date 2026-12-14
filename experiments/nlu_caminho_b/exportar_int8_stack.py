"""Exporta e comprime para INT8 (MatMul + pós-Gather) os 3 encoders OpenVINO do stack."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from safetensors.torch import save_file
import torch

from epidemai.core.openvino_runtime import comprimir_pesos_openvino_int8

RAIZ = Path(__file__).resolve().parents[2]
NORBERTO_SCRATCH_XML = Path(
    "/home/alerrandro/.gemini/antigravity/brain/45857790-5911-48e2-ad7e-25de1a4a96ea"
    "/scratch/norberto_v3_2_ov/norberto_encoder.xml"
)


def _sha256_arquivo(caminho: Path) -> str:
    with caminho.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _copiar_suporte(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.suffix in (".xml", ".bin"):
            continue
        dst = dst_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)


def _converter_encoder_norberto_fp16(
    raw: dict[str, Any],
    modelo_base: str,
    revisao: str,
    destino_xml: Path,
) -> None:
    import openvino as ov
    from torch import nn
    from transformers import AutoConfig, AutoModel

    class _WrapperEncoder(nn.Module):
        def __init__(self, enc: nn.Module) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.enc(input_ids=input_ids, attention_mask=attention_mask)[0]

    enc_cfg = AutoConfig.from_pretrained(modelo_base, revision=revisao or None, local_files_only=True)
    enc = AutoModel.from_config(enc_cfg, trust_remote_code=False)
    enc_sd = {
        k.removeprefix("encoder."): (v.float() if torch.is_floating_point(v) else v)
        for k, v in raw["modelo"].items()
        if k.startswith("encoder.")
    }
    enc.load_state_dict(enc_sd, strict=True)
    enc.eval()

    wrapper = _WrapperEncoder(enc)
    ids_ex = torch.ones((1, 16), dtype=torch.long)
    mask_ex = torch.ones((1, 16), dtype=torch.long)
    with torch.no_grad():
        ov_mod = ov.convert_model(
            wrapper,
            example_input={"input_ids": ids_ex, "attention_mask": mask_ex},
            input=[
                ("input_ids", ov.PartialShape([-1, -1]), ov.Type.i64),
                ("attention_mask", ov.PartialShape([-1, -1]), ov.Type.i64),
            ],
        )
    ov.save_model(ov_mod, str(destino_xml), compress_to_fp16=True)


def exportar_norberto_int8(
    ckpt_path: Path = RAIZ / "data/models/nlu-caminho-b-v3_2/melhor_fp16.pt",
    src_xml: Path | None = None,
    destino: Path = RAIZ / "data/models/nlu-caminho-b-v3_2/openvino_int8",
) -> dict[str, Any]:
    import tempfile

    destino.mkdir(parents=True, exist_ok=True)
    ckpt_sha = _sha256_arquivo(ckpt_path)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    heads_only = {
        k: v.contiguous()
        for k, v in raw["modelo"].items()
        if not k.startswith(("encoder.", "relacao_temporal."))
    }
    heads_path = destino / "norberto_heads.safetensors"
    save_file(heads_only, str(heads_path))
    heads_sha = _sha256_arquivo(heads_path)

    knn_bank_raw = raw.get("knn_bank")
    knn_bank_meta: dict[str, Any] = {}
    if knn_bank_raw is not None:
        bank_t = torch.as_tensor(knn_bank_raw).contiguous()
        knn_path = destino / "knn_bank.safetensors"
        save_file({"knn_bank": bank_t}, str(knn_path))
        knn_bank_meta = {
            "knn_bank_arquivo": "knn_bank.safetensors",
            "knn_bank_sha256": _sha256_arquivo(knn_path),
        }

    mah_raw = raw.get("mahalanobis_ood")
    mah_meta: dict[str, Any] = {}
    if isinstance(mah_raw, dict) and "medias" in mah_raw and "precisao" in mah_raw:
        mah_tensors = {
            "medias": torch.as_tensor(mah_raw["medias"], dtype=torch.float32).contiguous(),
            "precisao": torch.as_tensor(mah_raw["precisao"], dtype=torch.float32).contiguous(),
        }
        mah_path = destino / "mahalanobis_ood.safetensors"
        save_file(mah_tensors, str(mah_path))
        mah_meta = {
            "mahalanobis_ood_arquivo": "mahalanobis_ood.safetensors",
            "mahalanobis_ood_sha256": _sha256_arquivo(mah_path),
        }
        if bool(mah_raw.get("normalizar_l2", False)):
            mah_meta["mahalanobis_ood_normalizar_l2"] = True

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    cfg = raw.get("config", {})
    modelo_base = str(cfg.get("modelo") or "Itau-Unibanco/NorBERTo-base")
    revisao = str(cfg.get("revisao") or "")
    snap = Path(snapshot_download(modelo_base, revision=revisao or None, local_files_only=True))
    if (snap / "tokenizer.json").is_file():
        shutil.copy2(snap / "tokenizer.json", destino / "tokenizer.json")
    tok = AutoTokenizer.from_pretrained(
        modelo_base, revision=revisao or None, use_fast=True, local_files_only=True
    )
    id_inicio = int(tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id)
    id_fim = int(tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id)
    id_pad = int(tok.pad_token_id if tok.pad_token_id is not None else 0)

    meta = {
        "checkpoint_sha256": ckpt_sha,
        "heads_sha256": heads_sha,
        "hidden_size": int(heads_only["bio.weight"].shape[1]),
        "token_especiais": {"inicio": id_inicio, "fim": id_fim, "pad": id_pad},
        "config": cfg,
        "logit_norm_tau": cfg.get("logit_norm_tau"),
        "logit_norm_apenas_treino": bool(cfg.get("logit_norm_apenas_treino", False)),
        "quebrar_digitos_datas": bool(cfg.get("quebrar_digitos_datas", False)),
        "limiares": raw.get("limiares"),
        "politica_seletiva": raw.get("politica_seletiva"),
        "energia_p95_cal": raw.get("energia_p95_cal"),
        **knn_bank_meta,
        **mah_meta,
    }
    (destino / "norberto_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    dst_xml = destino / "norberto_encoder_int8.xml"
    if src_xml is not None and src_xml.is_file():
        stats = comprimir_pesos_openvino_int8(src_xml, dst_xml)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            fp16_xml = Path(tmp) / "norberto_encoder_fp16.xml"
            _converter_encoder_norberto_fp16(raw, modelo_base, revisao, fp16_xml)
            stats = comprimir_pesos_openvino_int8(fp16_xml, dst_xml)
    return {
        "destino": str(destino),
        "checkpoint_sha256": ckpt_sha,
        "stats": stats,
        "bin_mb": round(dst_xml.with_suffix(".bin").stat().st_size / (1024 * 1024), 2),
        "heads_mb": round(heads_path.stat().st_size / (1024 * 1024), 2),
    }


def exportar_bekko_int8(
    src_dir: Path = RAIZ / "data/models/bekko-ov-trimmed",
    destino: Path = RAIZ / "data/models/bekko-ov-int8",
) -> dict[str, Any]:
    _copiar_suporte(src_dir, destino)
    dst_xml = destino / "bekko_int8.xml"
    stats = comprimir_pesos_openvino_int8(src_dir / "bekko_fp16.xml", dst_xml)
    return {
        "destino": str(destino),
        "stats": stats,
        "bin_mb": round(dst_xml.with_suffix(".bin").stat().st_size / (1024 * 1024), 2),
    }


def exportar_gliner2_int8(
    src_dir: Path = RAIZ / "data/models/gliner2-ov-trimmed",
    destino: Path = RAIZ / "data/models/gliner2-ov-int8",
) -> dict[str, Any]:
    _copiar_suporte(src_dir, destino)
    dst_xml = destino / "gliner2_encoder_int8.xml"
    stats = comprimir_pesos_openvino_int8(src_dir / "gliner2_encoder.xml", dst_xml)
    return {
        "destino": str(destino),
        "stats": stats,
        "bin_mb": round(dst_xml.with_suffix(".bin").stat().st_size / (1024 * 1024), 2),
    }


def exportar_bekko_trim64k_int8(
    destino: Path = RAIZ / "data/models/bekko-ov-trim64k-int8",
    vocab_alvo: int = 64000,
) -> dict[str, Any]:
    from collections import Counter
    import sqlite3
    from transformers import AutoTokenizer
    from epidemai.rag.recuperacao.openvino_embedder import exportar_embedder_openvino

    textos: list[str] = []
    db_path = RAIZ / "data/epidemai.db"
    if db_path.is_file():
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
            if linha.strip():
                p = json.loads(linha).get("entrada", {}).get("pergunta", "")
                if p:
                    textos.append(p)

    modelo_id = "hotchpotch/bekko-embedding-v1-a25m"
    tok = AutoTokenizer.from_pretrained(modelo_id, use_fast=True, local_files_only=True)
    freq: Counter[int] = Counter()
    for i in range(0, len(textos), 128):
        for ids in tok(textos[i : i + 128], add_special_tokens=False, truncation=True, max_length=768)["input_ids"]:
            freq.update(ids)

    xml_path = exportar_embedder_openvino(
        modelo_id,
        destino,
        trim_vocab=True,
        quantizar_int8=True,
        vocab_alvo=vocab_alvo,
        frequencias=dict(freq),
    )
    return {
        "destino": str(destino),
        "xml": str(xml_path),
        "bin_mb": round(xml_path.with_suffix(".bin").stat().st_size / (1024 * 1024), 2),
        "manifesto": json.loads((destino / "manifesto_trim.json").read_text(encoding="utf-8")),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bekko-64k", action="store_true")
    parser.add_argument("--norberto-ckpt", type=Path, default=None)
    parser.add_argument("--norberto-destino", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.bekko_64k:
        print(json.dumps(exportar_bekko_trim64k_int8(), ensure_ascii=False, indent=2))
        return 0
    if args.norberto_ckpt is not None:
        destino = args.norberto_destino or (args.norberto_ckpt.parent / "openvino_int8")
        res = exportar_norberto_int8(ckpt_path=args.norberto_ckpt, src_xml=None, destino=destino)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    res = {
        "norberto": exportar_norberto_int8(),
        "bekko": exportar_bekko_int8(),
        "gliner2": exportar_gliner2_int8(),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
