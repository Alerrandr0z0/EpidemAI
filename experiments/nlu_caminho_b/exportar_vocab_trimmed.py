"""Exporta GLiNER2 e Bekko com Vocabulary Trimming Tier 1 para OpenVINO CPU FP16 e valida paridade."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
from safetensors import safe_open
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer
import torch

from epidemai.consultas.catalogo import Catalogo
from epidemai.consultas.planejador_encoder import (
    PlanejadorEncoder,
    _carregar_gliner2_openvino_leve,
)
from epidemai.core.vocab_trim import podar_tokenizer_unigram_json
from epidemai.rag.recuperacao.openvino_embedder import (
    OpenVinoEmbedder,
    exportar_embedder_openvino,
)

RAIZ = Path(__file__).resolve().parents[2]
DEV_PATH = RAIZ / "experiments/nlu_caminho_b/dados_etapa5_v3_2/dev_transferencia_b.jsonl"


def _catalogo_validacao() -> Catalogo:
    return Catalogo.model_validate(
        {
            "operacoes": [
                {
                    "id": "total_casos",
                    "descricao": "Total de casos notificados por ano, UF e sexo.",
                    "recorte_publico": "Brasil; sem dados nominais.",
                    "url": "http://127.0.0.1:9999/summary",
                    "parametros": {
                        "ano": {
                            "tipo": "inteiro",
                            "nome_http": "years",
                            "minimo": 2019,
                            "maximo": 2030,
                            "obrigatorio": False,
                        },
                        "uf": {
                            "tipo": "texto",
                            "nome_http": "uf",
                            "enum": ["RN", "SP", "RJ"],
                            "obrigatorio": False,
                        },
                        "sexo": {
                            "tipo": "texto",
                            "nome_http": "sexo",
                            "enum": ["F", "M"],
                            "aliases": {"F": ["mulheres"], "M": ["homens"]},
                            "obrigatorio": False,
                        },
                    },
                    "campo_resultado": "total",
                    "rotulo": "Total de casos",
                    "unidade": "casos",
                    "fonte": "provedor-teste",
                    "granularidade_temporal": "ano",
                }
            ]
        }
    )


def exportar_gliner2_trimmed(
    modelo_id: str = "fastino/gliner2-multi-v1",
    destino: Path = RAIZ / "data/models/gliner2-ov-trimmed",
) -> dict[str, Any]:
    from gliner2 import GLiNER2
    from huggingface_hub import snapshot_download

    destino.mkdir(parents=True, exist_ok=True)
    snap = Path(snapshot_download(modelo_id, local_files_only=True))
    shutil.copy2(snap / "config.json", destino / "config.json")
    enc_dst = destino / "encoder_config"
    if enc_dst.exists():
        shutil.rmtree(enc_dst)
    shutil.copytree(snap / "encoder_config", enc_dst)

    heads_sd: dict[str, torch.Tensor] = {}
    with safe_open(str(snap / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith("encoder."):
                heads_sd[k] = f.get_tensor(k)
    save_file(heads_sd, str(destino / "gliner2_heads.safetensors"))

    modelo = GLiNER2.from_pretrained(modelo_id, local_files_only=True)
    modelo.eval()
    tj_orig = json.loads(modelo.processor.tokenizer._tokenizer.to_str())
    res = podar_tokenizer_unigram_json(tj_orig)
    (destino / "tokenizer.json").write_text(
        json.dumps(res.tokenizer_json, ensure_ascii=False), encoding="utf-8"
    )

    orig_w = modelo.encoder.embeddings.word_embeddings.weight.detach()
    novo_emb = torch.nn.Embedding(res.vocab_podado, orig_w.shape[1], padding_idx=0)
    with torch.no_grad():
        novo_emb.weight.copy_(orig_w[list(res.kept_old_ids)])
    modelo.encoder.embeddings.word_embeddings = novo_emb

    class _Wrap(torch.nn.Module):
        def __init__(self, enc: Any) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    xml_path = destino / "gliner2_encoder.xml"
    dummy_ids = torch.ones((1, 64), dtype=torch.long)
    dummy_mask = torch.ones((1, 64), dtype=torch.long)
    ov_model = ov.convert_model(_Wrap(modelo.encoder), example_input=(dummy_ids, dummy_mask))
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=True)

    bin_path = destino / "gliner2_encoder.bin"
    info = {
        "modelo_id": modelo_id,
        "vocab_original": res.vocab_original,
        "vocab_podado": res.vocab_podado,
        "taxa_poda_pct": round(100.0 * (1.0 - res.vocab_podado / res.vocab_original), 2),
        "bin_mb": round(bin_path.stat().st_size / 1024 / 1024, 2),
        "bin_sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
    }
    (destino / "manifesto_trim.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info


def validar_paridade_gliner2(
    destino: Path = RAIZ / "data/models/gliner2-ov-trimmed",
) -> tuple[int, int]:
    from gliner2 import GLiNER2

    perguntas = [json.loads(ln)["entrada"]["pergunta"] for ln in DEV_PATH.open(encoding="utf-8")]
    cat = _catalogo_validacao()

    m_orig = GLiNER2.from_pretrained("fastino/gliner2-multi-v1", local_files_only=True)
    m_orig.eval()
    pl_orig = PlanejadorEncoder(cat)
    pl_orig._extrator._modelo = m_orig  # type: ignore[attr-defined]
    ref = [(p.acao, p.operacao, p.argumentos) for p in (pl_orig.planejar(q, []) for q in perguntas)]

    m_trim = _carregar_gliner2_openvino_leve(destino / "gliner2_encoder.xml", num_threads=4)
    assert m_trim is not None, "falha ao carregar modelo leve"
    pl_trim = PlanejadorEncoder(cat)
    pl_trim._extrator._modelo = m_trim  # type: ignore[attr-defined]
    obt = [(p.acao, p.operacao, p.argumentos) for p in (pl_trim.planejar(q, []) for q in perguntas)]

    iguais = sum(a == b for a, b in zip(ref, obt, strict=True))
    return iguais, len(perguntas)


def validar_paridade_bekko(
    destino: Path = RAIZ / "data/models/bekko-ov-trimmed",
) -> tuple[float, float]:
    perguntas = [json.loads(ln)["entrada"]["pergunta"] for ln in DEV_PATH.open(encoding="utf-8")]
    st = SentenceTransformer("hotchpotch/bekko-embedding-v1-a25m", local_files_only=True)
    ref = np.asarray(st.encode(perguntas, normalize_embeddings=True), dtype=np.float32)

    ov_emb = OpenVinoEmbedder(destino, max_length=768, threads=4)
    obt = ov_emb.encode(perguntas, normalize_embeddings=True)
    cos = (ref * obt).sum(axis=1)
    return float(cos.min()), float(cos.mean())


def main() -> None:
    print("1. Exportando GLiNER2 Tier 1 (heads-only + OpenVINO FP16)...")
    info_g = exportar_gliner2_trimmed()
    print("  ", info_g)
    iguais, total = validar_paridade_gliner2()
    print(f"   Paridade GLiNER2 em dev_transferencia_b: {iguais}/{total}")
    if iguais != total:
        raise SystemExit(f"ERRO: paridade GLiNER2 {iguais}/{total} != {total}/{total}")

    print("2. Exportando Bekko Tier 1 (OpenVINO FP16 zero-torch)...")
    bekko_dst = RAIZ / "data/models/bekko-ov-trimmed"
    exportar_embedder_openvino("hotchpotch/bekko-embedding-v1-a25m", bekko_dst, trim_vocab=True)
    info_b = json.loads((bekko_dst / "manifesto_trim.json").read_text(encoding="utf-8"))
    print("  ", info_b)
    min_cos, mean_cos = validar_paridade_bekko(bekko_dst)
    print(f"   Paridade cosseno Bekko em dev_transferencia_b: min={min_cos:.6f}, mean={mean_cos:.6f}")
    if min_cos < 0.9999:
        raise SystemExit(f"ERRO: min_cosine {min_cos:.6f} < 0.9999")


if __name__ == "__main__":
    main()
