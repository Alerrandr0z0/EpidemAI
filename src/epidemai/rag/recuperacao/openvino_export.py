"""Utilitário reproduzível de quantização e calibração PT-BR para OpenVINO INT8."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import logging
from pathlib import Path
import sqlite3
import shutil
import sys
import tempfile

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
    """Hash de um snapshot consistente do SQLite, incluindo o WAL.

    O arquivo `.db` sozinho não contém transações ainda no WAL; hashear só
    ele descreveria um corpus diferente do que a calibração leu. A API
    `backup` copia o estado visível ao leitor, WAL incluso, sem alterar o
    banco de origem.
    """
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


def metadados_exportacao(db_path: Path, gabarito_path: Path, output_dir: Path,
                         modelo_id: str, revisao: str | None,
                         amostras: int,
                         pares: list[tuple[str, str]] | None = None) -> dict:
    """Identifica entradas e artefatos, sem atribuir uma revisão desconhecida."""
    versoes = {}
    for pacote in ("nncf", "openvino", "optimum-intel", "transformers", "torch"):
        try:
            versoes[pacote] = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            versoes[pacote] = None
    arquivos = ("openvino_model_int8.xml", "openvino_model_int8.bin",
                "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                "sentencepiece.bpe.model", "config.json")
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
        mediana = (tamanhos[n // 2] if n % 2 != 0
                   else (tamanhos[n // 2 - 1] + tamanhos[n // 2]) / 2.0)
        stats = {
            "min_chars": tamanhos[0],
            "max_chars": tamanhos[-1],
            "median_chars": float(mediana),
        }

    return {
        "schema_version": 1, "variant": "openvino-int8", "model": modelo_id,
        "model_revision": revisao,
        "corpus_sha256": _snapshot_sha256(db_path),
        "corpus_snapshot": "sqlite-backup",
        "gabarito_sha256": sha256_arquivo(gabarito_path),
        "gold_exclusions": sorted(exclusoes),
        "calibration_samples": amostras,
        "calibration_stats": stats,
        "dependencies": versoes, "python": sys.version.split()[0],
        "artefatos_sha256": {nome: sha256_arquivo(output_dir / nome) for nome in arquivos
                              if (output_dir / nome).is_file()},
    }


def gerar_pares_calibracao(
    db_path: Path, gabarito_path: Path, num_amostras: int = 128
) -> list[tuple[str, str]]:
    """Gera pares representativos (pergunta, trecho) em português do domínio,
    excluindo estritamente os chunks ouro de avaliação para evitar vazamento."""
    gold_chunks: set[int] = set()
    casos = json.loads(gabarito_path.read_text(encoding="utf-8"))
    for c in casos:
        gold_chunks.update(c.get("gabarito", []))

    con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    cur = con.cursor()
    placeholders = ",".join("?" * len(gold_chunks)) if gold_chunks else "0"
    query = (
        f"SELECT id, capitulo, secao, texto FROM chunks WHERE id NOT IN ({placeholders}) "
        "AND length(texto) > 100 ORDER BY id"
    )
    rows = cur.execute(query, list(gold_chunks)).fetchall()
    con.close()

    if not rows:
        raise ValueError("nenhum chunk disponível para calibração")

    n = min(num_amostras, len(rows))
    step = len(rows) // n
    sampled = [rows[i * step] for i in range(n)]

    templates = [
        "Quais são as diretrizes para {tema}?",
        "Como se define caso e conduta em {tema}?",
        "Quais os critérios de vigilância para {tema}?",
        "Qual o tratamento e manejo de {tema}?",
    ]

    pairs: list[tuple[str, str]] = []
    for i, (_, cap, sec, texto) in enumerate(sampled):
        tema = sec if sec and len(sec) < 50 else (cap if cap and len(cap) < 50 else "vigilância em saúde")
        pergunta = templates[i % len(templates)].format(tema=str(tema).lower())
        pairs.append((pergunta, texto))

    return pairs


def exportar_openvino_int8(
    db_path: Path,
    gabarito_path: Path,
    output_dir: Path,
    modelo_id: str = "unicamp-dl/mMiniLM-L6-v2-pt-v2",
    num_amostras: int = 128,
) -> Path:
    """Executa a exportação do modelo com calibração estática NNCF em PT-BR."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"diretório de exportação não está vazio: {output_dir}")
    import nncf
    from optimum.intel.openvino import OVModelForSequenceClassification, OVQuantizer
    from transformers import AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    pares = gerar_pares_calibracao(db_path, gabarito_path, num_amostras=num_amostras)
    tokenizer = AutoTokenizer.from_pretrained(modelo_id)

    def transform_fn(item: tuple[str, str]):
        tokens = tokenizer(
            item[0],
            item[1],
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="np",
        )
        return {k: v for k, v in tokens.items()}

    nncf_dataset = nncf.Dataset(pares, transform_fn)
    log.info("exportando modelo OpenVINO %s para %s", modelo_id, output_dir)
    ov_model = OVModelForSequenceClassification.from_pretrained(modelo_id, export=True)
    quantizer = OVQuantizer.from_pretrained(ov_model)

    quantizer.quantize(calibration_dataset=nncf_dataset, save_directory=str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Garante padrão openvino_model_int8.xml / .bin
    xml_default = output_dir / "openvino_model.xml"
    bin_default = output_dir / "openvino_model.bin"
    xml_int8 = output_dir / "openvino_model_int8.xml"
    bin_int8 = output_dir / "openvino_model_int8.bin"

    if xml_default.is_file() and not xml_int8.is_file():
        shutil.copy(xml_default, xml_int8)
    if bin_default.is_file() and not bin_int8.is_file():
        shutil.copy(bin_default, bin_int8)

    revisao = getattr(getattr(ov_model, "config", None), "_commit_hash", None)
    if revisao is None:
        revisao = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
    meta = metadados_exportacao(db_path, gabarito_path, output_dir, modelo_id,
                                revisao, len(pares), pares=pares)
    (output_dir / "benchmark-metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log.info("modelo quantizado OpenVINO INT8 salvo com sucesso em %s", output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta modelo Cross-Encoder para OpenVINO INT8 com calibração PT-BR.")
    parser.add_argument("--db", type=Path, default=Path("data/epidemai.db"))
    parser.add_argument("--gabarito", type=Path, default=Path("data/perguntas_dominio_v2.json"))
    parser.add_argument("--output", type=Path, default=Path("data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8"))
    parser.add_argument("--model", type=str, default="unicamp-dl/mMiniLM-L6-v2-pt-v2")
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()

    exportar_openvino_int8(args.db, args.gabarito, args.output, args.model, args.samples)


if __name__ == "__main__":
    main()
