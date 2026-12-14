"""Empacota os zips autossuficientes dos braços e presets (v4/v5, a1/a2/a3) da Etapa 5."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

RAIZ = Path(__file__).resolve().parents[2]
DIR_CAMINHO_B = Path(__file__).resolve().parent
DADOS_PADRAO = DIR_CAMINHO_B / "dados_etapa5"
CONFIG_PADRAO = DIR_CAMINHO_B / "config_cb.json"

DADOS_POR_VERSAO = {
    "v4": DIR_CAMINHO_B / "dados_etapa5_v4",
    "v5": DIR_CAMINHO_B / "dados_etapa5_v5",
    "v5_1": DIR_CAMINHO_B / "dados_etapa5_v5_1",
    "v6": DIR_CAMINHO_B / "dados_etapa5_v6",
    "v7": DIR_CAMINHO_B / "dados_etapa5_v7",
    "v8": DIR_CAMINHO_B / "dados_etapa5_v8",
}
CONFIG_POR_VERSAO = {
    "v4": DIR_CAMINHO_B / "config_cb_v4.json",
    "v5": DIR_CAMINHO_B / "config_cb_v5.json",
    "v5_1": DIR_CAMINHO_B / "config_cb_v5_1.json",
    "v6": DIR_CAMINHO_B / "config_cb_v6.json",
    "v7": DIR_CAMINHO_B / "config_cb_v7.json",
    "v8": DIR_CAMINHO_B / "config_cb_v8.json",
}
PRESETS_V5 = ("a1", "a2", "a3")
ARQUIVOS_CEGOS_PROIBIDOS = (
    "reconciled.jsonl",
    "reserva_confirmatoria.jsonl",
    "cache_reserva_confirmatoria.jsonl",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _adicionar_arvore(zf: zipfile.ZipFile, origem: Path, prefixo_zip: str) -> None:
    for arquivo in sorted(origem.rglob("*")):
        if not arquivo.is_file():
            continue
        if "__pycache__" in arquivo.parts or arquivo.suffix in (".pyc", ".pyo"):
            continue
        if arquivo.name in ARQUIVOS_CEGOS_PROIBIDOS:
            raise ValueError(f"Arquivo cego proibido no pacote: {arquivo}")
        rel = arquivo.relative_to(origem).as_posix()
        zf.write(arquivo, f"{prefixo_zip}/{rel}")


def resolver_config_preset(versao: str | None, preset: str | None) -> Path:
    """Resolve o arquivo de configuração para a combinação (versao, preset)."""
    if preset is not None:
        if preset not in PRESETS_V5:
            raise ValueError(f"Preset inválido: {preset!r} (esperado: {PRESETS_V5})")
        if versao is not None and versao != "v5":
            raise ValueError("Presets a1/a2/a3 são suportados apenas com --versao v5")
        return DIR_CAMINHO_B / f"config_cb_v5_{preset}.json"
    if versao is not None:
        if versao not in CONFIG_POR_VERSAO:
            raise ValueError(f"Versão inválida: {versao!r}")
        return CONFIG_POR_VERSAO[versao]
    return CONFIG_PADRAO


def empacotar_braco(
    braco: str,
    destino_zip: Path,
    *,
    dados_dir: Path = DADOS_PADRAO,
    config_path: Path = CONFIG_PADRAO,
    raiz: Path = RAIZ,
    versao: str | None = None,
    preset: str | None = None,
) -> dict[str, object]:
    """Gera e valida offline o zip de um braço (`controle` ou `candidata`), suportando v4/v5 e presets a1/a2/a3."""
    if braco not in ("controle", "candidata"):
        raise ValueError(f"Braço inválido: {braco!r}")
    if versao is not None and versao not in DADOS_POR_VERSAO:
        raise ValueError(f"Versão inválida: {versao!r}")
    if preset is not None and preset not in PRESETS_V5:
        raise ValueError(f"Preset inválido: {preset!r}")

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

    if versao == "v8":
        subpasta_dados = "dados_etapa5_v8"
    elif versao == "v7":
        subpasta_dados = "dados_etapa5_v7"
    elif versao == "v6":
        subpasta_dados = "dados_etapa5_v6"
    elif versao == "v5_1":
        subpasta_dados = "dados_etapa5_v5_1"
    elif versao == "v5":
        subpasta_dados = "dados_etapa5_v5"
    else:
        subpasta_dados = "dados_etapa5"
    prefixo_dados = f"experiments/nlu_caminho_b/{subpasta_dados}"

    destino_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destino_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _adicionar_arvore(zf, raiz / "src" / "epidemai", "src/epidemai")
        _adicionar_arvore(zf, raiz / "experiments" / "dataset_analitico", "experiments/dataset_analitico")
        for py in (
            "__init__.py",
            "avaliar_nlu_split.py",
            "avaliar_bench180_nlu.py",
            "avaliar_ood_v5.py",
            "preflight_dados.py",
            "run_etapa5_colab.py",
            "supervisor_etapa5.py",
        ):
            arq_py = raiz / "experiments" / "nlu_caminho_b" / py
            if arq_py.is_file():
                zf.write(arq_py, f"experiments/nlu_caminho_b/{py}")
        zf.write(config_path, "config_cb.json")
        if preset is not None:
            zf.write(config_path, f"experiments/nlu_caminho_b/config_cb_v5_{preset}.json")
        for nome in arquivos_dados:
            zf.write(dados_dir / nome, f"{prefixo_dados}/{nome}")
        datas_ref = dados_dir / "datas_referencia_por_id.json"
        if datas_ref.is_file():
            zf.write(datas_ref, f"{prefixo_dados}/datas_referencia_por_id.json")
        zf.write(
            dados_dir / manifesto_treino_src,
            f"{prefixo_dados}/manifesto_treino_cb.json",
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(destino_zip) as zf:
            nomes_zip = set(zf.namelist())
            for proibido in ARQUIVOS_CEGOS_PROIBIDOS:
                if any(n.endswith(proibido) for n in nomes_zip):
                    raise ValueError(f"Conjunto cego vazou no zip: {proibido}")
            zf.extractall(tmp_dir)
        from experiments.nlu_caminho_b.run_etapa5_colab import (
            _resolver_manifestos_etapa5,
            _validar_transferencia,
        )

        dados_extraidos = tmp_dir / "experiments" / "nlu_caminho_b" / subpasta_dados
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
        "versao": versao,
        "preset": preset,
        "dados_subpasta": subpasta_dados,
        "zip": str(destino_zip),
        "bytes": destino_zip.stat().st_size,
        "sha256": _sha256(destino_zip),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--versao", choices=("v4", "v5", "v5_1", "v6", "v7", "v8"), default=None)
    parser.add_argument("--preset", choices=("a1", "a2", "a3", "todos"), default=None)
    parser.add_argument("--braco", choices=("controle", "candidata", "ambos"), default=None)
    parser.add_argument("--dados-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    dados_dir = args.dados_dir or (DADOS_POR_VERSAO[args.versao] if args.versao else DADOS_PADRAO)
    resultados: list[dict[str, object]] = []

    if args.preset is not None:
        versao_ef = args.versao or "v5"
        presets = PRESETS_V5 if args.preset == "todos" else (args.preset,)
        braco_ef = args.braco if args.braco in ("controle", "candidata") else "candidata"
        for preset in presets:
            cfg_path = args.config or resolver_config_preset(versao_ef, preset)
            resultados.append(
                empacotar_braco(
                    braco_ef,
                    args.saida_dir / f"pacote_{versao_ef}_{preset}.zip",
                    dados_dir=dados_dir,
                    config_path=cfg_path,
                    versao=versao_ef,
                    preset=preset,
                )
            )
    else:
        cfg_path = args.config or resolver_config_preset(args.versao, None)
        bracos = ("controle", "candidata") if args.braco in (None, "ambos") else (args.braco,)
        sufixo_v = f"_{args.versao}" if args.versao else ""
        for braco in bracos:
            resultados.append(
                empacotar_braco(
                    braco,
                    args.saida_dir / f"pacote_cb_etapa5{sufixo_v}_{braco}.zip",
                    dados_dir=dados_dir,
                    config_path=cfg_path,
                    versao=args.versao,
                )
            )

    print(json.dumps(resultados, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
