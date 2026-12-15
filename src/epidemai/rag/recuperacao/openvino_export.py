"""Utilitários de integridade e exportação OpenVINO INT8 para o embedder."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
import sys
import tempfile
from importlib import metadata
from pathlib import Path

log = logging.getLogger(__name__)


def sha256_arquivos(*caminhos: Path) -> str:
    """Calcula SHA-256 concatenado em streaming de um ou mais arquivos."""
    digest = hashlib.sha256()
    for caminho in caminhos:
        with caminho.open("rb") as arquivo:
            for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
                digest.update(bloco)
    return digest.hexdigest()


def sha256_arquivo(caminho: Path) -> str:
    """Calcula SHA-256 em streaming de um arquivo."""
    return sha256_arquivos(caminho)


_sha256 = sha256_arquivo


def _snapshot_sha256(db_path: Path) -> str:
    """Hash de um snapshot consistente do SQLite, incluindo o WAL."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as arquivo:
        destino = Path(arquivo.name)
    try:
        origem = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
        copia = sqlite3.connect(destino)
        try:
            origem.backup(copia)
        finally:
            copia.close()
            origem.close()
        return sha256_arquivo(destino)
    finally:
        destino.unlink(missing_ok=True)


def metadados_exportacao(
    db_path: Path,
    gabarito_path: Path,
    output_dir: Path,
    modelo_id: str,
    revisao: str | None,
    amostras: int = 0,
    pares: list[tuple[str, str]] | None = None,
) -> dict:
    """Identifica entradas e artefatos da exportação OpenVINO INT8."""
    versoes = {}
    for pacote in ("nncf", "openvino", "optimum-intel", "transformers", "torch"):
        try:
            versoes[pacote] = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            versoes[pacote] = None
    arquivos = (
        "openvino_model_int8.xml",
        "openvino_model_int8.bin",
        "bekko_int8.xml",
        "bekko_int8.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "config.json",
    )
    exclusoes: set[int] = set()
    try:
        casos = json.loads(gabarito_path.read_text(encoding="utf-8"))
        for c in casos:
            exclusoes.update(c.get("gabarito", []))
    except (OSError, ValueError):
        pass

    stats = None
    if pares:
        tamanhos = sorted(len(texto) for _, texto in pares)
        n = len(tamanhos)
        mediana = (
            tamanhos[n // 2]
            if n % 2 != 0
            else (tamanhos[n // 2 - 1] + tamanhos[n // 2]) / 2.0
        )
        stats = {
            "min_chars": tamanhos[0],
            "max_chars": tamanhos[-1],
            "median_chars": float(mediana),
        }

    return {
        "schema_version": 1,
        "variant": "openvino-int8",
        "model": modelo_id,
        "model_revision": revisao,
        "corpus_sha256": _snapshot_sha256(db_path),
        "corpus_snapshot": "sqlite-backup",
        "gabarito_sha256": sha256_arquivo(gabarito_path),
        "gold_exclusions": sorted(exclusoes),
        "calibration_samples": amostras,
        "calibration_stats": stats,
        "dependencies": versoes,
        "python": sys.version.split()[0],
        "artefatos_sha256": {
            nome: sha256_arquivo(output_dir / nome)
            for nome in arquivos
            if (output_dir / nome).is_file()
        },
    }


def exportar_embedder_openvino(
    modelo_id: str,
    destino: Path | str,
    *,
    max_length: int = 768,
    trim_vocab: bool = False,
    quantizar_int8: bool = False,
    vocab_alvo: int | None = None,
    frequencias: dict[int, int] | None = None,
) -> Path:
    """Exporta um encoder HuggingFace com mean pooling + L2 para OpenVINO FP16/INT8."""
    import openvino as ov
    import torch
    from transformers import AutoModel, AutoTokenizer

    out_dir = Path(destino)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / "openvino_model.xml"

    tok = AutoTokenizer.from_pretrained(modelo_id, local_files_only=True)
    tok.save_pretrained(str(out_dir))
    modelo = AutoModel.from_pretrained(modelo_id, local_files_only=True)
    modelo.eval()

    info_trim: dict | None = None
    if trim_vocab:
        from epidemai.core.vocab_trim import podar_tokenizer_bpe_json

        tj_orig = json.loads(tok._tokenizer.to_str())
        res = podar_tokenizer_bpe_json(
            tj_orig, vocab_alvo=vocab_alvo, frequencias=frequencias
        )
        (out_dir / "tokenizer.json").write_text(
            json.dumps(res.tokenizer_json, ensure_ascii=False), encoding="utf-8"
        )
        orig_emb = (
            modelo.get_input_embeddings()
            if hasattr(modelo, "get_input_embeddings")
            else modelo.embeddings.tok_embeddings
        )
        orig_w = orig_emb.weight.detach()
        novo_emb = torch.nn.Embedding(
            res.vocab_podado,
            orig_w.shape[1],
            padding_idx=getattr(orig_emb, "padding_idx", None),
        )
        with torch.no_grad():
            novo_emb.weight.copy_(orig_w[list(res.kept_old_ids)])
        if hasattr(modelo, "set_input_embeddings"):
            modelo.set_input_embeddings(novo_emb)
        else:
            modelo.embeddings.tok_embeddings = novo_emb
        info_trim = {
            "modelo_id": modelo_id,
            "vocab_original": res.vocab_original,
            "vocab_podado": res.vocab_podado,
            "taxa_poda_pct": round(100.0 * (1.0 - res.vocab_podado / res.vocab_original), 2),
        }

    class _Pooler(torch.nn.Module):
        def __init__(self, enc) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            return torch.nn.functional.normalize(pooled, p=2, dim=-1)

    _ = max_length
    dummy_ids = torch.ones((1, 32), dtype=torch.long)
    dummy_mask = torch.ones((1, 32), dtype=torch.long)
    ov_model = ov.convert_model(_Pooler(modelo), example_input=(dummy_ids, dummy_mask))
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=True)

    if quantizar_int8:
        from epidemai.core.openvino_runtime import comprimir_pesos_openvino_int8

        xml_int8 = out_dir / "openvino_model_int8.xml"
        comprimir_pesos_openvino_int8(xml_path, xml_int8)
        xml_path = xml_int8

    if info_trim is not None:
        bin_path = xml_path.with_suffix(".bin")
        info_trim["quantizado_int8"] = bool(quantizar_int8)
        info_trim["bin_bytes"] = bin_path.stat().st_size
        info_trim["bin_sha256"] = sha256_arquivo(bin_path)
        (out_dir / "manifesto_trim.json").write_text(
            json.dumps(info_trim, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return xml_path


def exportar_embedder_int8(
    db_path: Path,
    gabarito_path: Path,
    output_dir: Path,
    modelo_id: str = "hotchpotch/bekko-embedding-v1-a25m",
    max_length: int = 1024,
    trim_vocab: bool = False,
) -> Path:
    """Exporta o encoder de embeddings (Colibri/Bekko) para OpenVINO INT8."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"diretório de exportação não está vazio: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    log.info("exportando embedder OpenVINO INT8 %s para %s", modelo_id, output_dir)
    exportar_embedder_openvino(
        modelo_id,
        output_dir,
        max_length=max_length,
        trim_vocab=trim_vocab,
        quantizar_int8=True,
    )
    meta = metadados_exportacao(db_path, gabarito_path, output_dir, modelo_id, None, 0)
    (output_dir / "benchmark-metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log.info("embedder OpenVINO INT8 salvo com sucesso em %s", output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exporta o modelo de embeddings para OpenVINO INT8."
    )
    parser.add_argument("--db", type=Path, default=Path("data/epidemai.db"))
    parser.add_argument("--gabarito", type=Path, default=Path("data/perguntas_dominio_v2.json"))
    parser.add_argument("--output", type=Path, default=Path("data/models/colibri-32k-ov-int8"))
    parser.add_argument("--model", type=str, default="hotchpotch/bekko-embedding-v1-a25m")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--trim-vocab", action="store_true")
    args = parser.parse_args()

    exportar_embedder_int8(
        args.db,
        args.gabarito,
        args.output,
        modelo_id=args.model,
        max_length=args.max_length,
        trim_vocab=args.trim_vocab,
    )


if __name__ == "__main__":
    main()
