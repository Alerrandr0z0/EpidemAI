"""Empacota os zips autossuficientes dos braços controle e candidata da Etapa 5."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

RAIZ = Path(__file__).resolve().parents[2]
DADOS_PADRAO = Path(__file__).resolve().parent / "dados_etapa5"
CONFIG_PADRAO = Path(__file__).resolve().parent / "config_cb.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _adicionar_arvore(zf: zipfile.ZipFile, origem: Path, prefixo_zip: str) -> None:
    for arquivo in sorted(origem.rglob("*")):
        if not arquivo.is_file():
            continue
        if "__pycache__" in arquivo.parts or arquivo.suffix in (".pyc", ".pyo"):
            continue
        rel = arquivo.relative_to(origem).as_posix()
        zf.write(arquivo, f"{prefixo_zip}/{rel}")


def empacotar_braco(
    braco: str,
    destino_zip: Path,
    *,
    dados_dir: Path = DADOS_PADRAO,
    config_path: Path = CONFIG_PADRAO,
    raiz: Path = RAIZ,
) -> dict[str, object]:
    """Gera e valida offline o zip de um braço (`controle` ou `candidata`)."""
    if braco not in ("controle", "candidata"):
        raise ValueError(f"Braço inválido: {braco!r}")

    treino_nome = "treino_controle.jsonl" if braco == "controle" else "treino_caminho_b.jsonl"
    manifesto_treino_src = (
        "manifesto_treino_controle.json" if braco == "controle" else "manifesto_treino_cb.json"
    )
    arquivos_dados = (
        treino_nome,
        "dev_epoca.jsonl",
        "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl",
        "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl",
        "manifesto_dev_transferencia_b.json",
    )
    for nome in (*arquivos_dados, manifesto_treino_src):
        if not (dados_dir / nome).is_file():
            raise FileNotFoundError(f"Arquivo de dados ausente: {dados_dir / nome}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuração ausente: {config_path}")

    destino_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destino_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _adicionar_arvore(zf, raiz / "src" / "epidemai", "src/epidemai")
        _adicionar_arvore(zf, raiz / "experiments" / "dataset_analitico", "experiments/dataset_analitico")
        for py in ("__init__.py", "avaliar_nlu_split.py", "preflight_dados.py", "run_etapa5_colab.py", "supervisor_etapa5.py"):
            zf.write(
                raiz / "experiments" / "nlu_caminho_b" / py,
                f"experiments/nlu_caminho_b/{py}",
            )
        zf.write(config_path, "config_cb.json")
        for nome in arquivos_dados:
            zf.write(dados_dir / nome, f"experiments/nlu_caminho_b/dados_etapa5/{nome}")
        datas_ref = dados_dir / "datas_referencia_por_id.json"
        if datas_ref.is_file():
            zf.write(datas_ref, "experiments/nlu_caminho_b/dados_etapa5/datas_referencia_por_id.json")
        zf.write(
            dados_dir / manifesto_treino_src,
            "experiments/nlu_caminho_b/dados_etapa5/manifesto_treino_cb.json",
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(destino_zip) as zf:
            zf.extractall(tmp_dir)
        from experiments.nlu_caminho_b.run_etapa5_colab import (
            _resolver_manifestos_etapa5,
            _validar_transferencia,
        )

        dados_extraidos = tmp_dir / "experiments" / "nlu_caminho_b" / "dados_etapa5"
        manifestos = _resolver_manifestos_etapa5(dados_extraidos)
        _validar_transferencia(manifestos)
        cfg_zip = json.loads((tmp_dir / "config_cb.json").read_text(encoding="utf-8"))
        if bool(cfg_zip.get("usar_data_referencia", False)):
            dt_path = dados_extraidos / "datas_referencia_por_id.json"
            if not dt_path.is_file():
                raise ValueError("usar_data_referencia=True exige datas_referencia_por_id.json no pacote")
            dt_map = json.loads(dt_path.read_text(encoding="utf-8"))
            if not isinstance(dt_map, dict):
                raise ValueError("datas_referencia_por_id.json deve ser objeto")
            faltantes: list[str] = []
            for m_path in manifestos.values():
                m_obj = json.loads(m_path.read_text(encoding="utf-8"))
                for arq in m_obj.get("arquivos", []):
                    for item_id in arq.get("ids", []):
                        if not dt_map.get(item_id):
                            faltantes.append(str(item_id))
            if faltantes:
                raise ValueError(
                    f"usar_data_referencia=True: {len(faltantes)} IDs do pacote sem data_referencia "
                    f"(ex.: {faltantes[:5]})"
                )

    return {
        "braco": braco,
        "zip": str(destino_zip),
        "bytes": destino_zip.stat().st_size,
        "sha256": _sha256(destino_zip),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--dados-dir", type=Path, default=DADOS_PADRAO)
    parser.add_argument("--config", type=Path, default=CONFIG_PADRAO)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    resultados = [
        empacotar_braco(
            braco,
            args.saida_dir / f"pacote_cb_etapa5_{braco}.zip",
            dados_dir=args.dados_dir,
            config_path=args.config,
        )
        for braco in ("controle", "candidata")
    ]
    print(json.dumps(resultados, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
