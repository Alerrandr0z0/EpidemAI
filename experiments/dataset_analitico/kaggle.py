"""Preflight portátil Kaggle/local; sem instalação, upload ou treinamento."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

from .exportar_cli import FORMATOS, PARTES, SAIDAS


def verificar_exports(base: Path) -> dict:
    manifest = json.loads((base / "manifesto.json").read_bytes())
    esperados = SAIDAS - {"manifesto.json"}
    if set(manifest["arquivos"]) != esperados:
        raise ValueError("lista de arquivos do manifesto inválida")
    if manifest["export_versao"] != "1.0.0" or manifest["contrato_versao"] != "0.2.0":
        raise ValueError("versão de pacote incompatível")
    contagens = {f:{} for f in FORMATOS}
    ids_por_parte = {p:None for p in PARTES}
    for nome in sorted(esperados):
        path = base / nome
        if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
            raise ValueError("arquivo fora do pacote")
        raw = path.read_bytes()
        meta = manifest["arquivos"][nome]
        if meta != {"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}:
            raise ValueError(f"integridade inválida: {nome}")
        if "/" in nome:
            formato, arquivo = nome.split("/")
            parte = arquivo.removesuffix(".jsonl")
            # Inspeção de IDs/integridade, nunca seleção ou ajuste com os alvos.
            rows = [json.loads(linha) for linha in raw.splitlines()]
            ids = [r["id"] for r in rows]
            if len(ids) != len(set(ids)):
                raise ValueError("IDs duplicados")
            if ids_por_parte[parte] is None:
                ids_por_parte[parte] = set(ids)
            elif ids_por_parte[parte] != set(ids):
                raise ValueError("IDs diferentes entre formatos")
            contagens[formato][parte] = len(ids)
    for i, parte in enumerate(PARTES):
        for outra in PARTES[i+1:]:
            if ids_por_parte[parte] & ids_por_parte[outra]:
                raise ValueError("ID atravessa partições")
    if contagens != manifest["contagens"]:
        raise ValueError("contagens divergem do manifesto")
    return {"arquivos_verificados":len(esperados),"contagens":contagens,
            "manifesto_sha256":hashlib.sha256((base / "manifesto.json").read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("--permitir-cpu", action="store_true", help="Somente diagnóstico local sem GPU")
    args = parser.parse_args()
    try:
        report = verificar_exports(args.exports)
        import torch
        report.update(python=platform.python_version(),torch=torch.__version__,
                      cuda_disponivel=torch.cuda.is_available())
        report["versoes"] = {}
        for pacote in ("transformers","accelerate","peft"):
            try:
                report["versoes"][pacote] = importlib.metadata.version(pacote)
            except importlib.metadata.PackageNotFoundError:
                report["versoes"][pacote] = None
        report["gpus"] = [{"nome":torch.cuda.get_device_name(i),
                           "memoria_bytes":torch.cuda.get_device_properties(i).total_memory}
                          for i in range(torch.cuda.device_count())]
        if not report["cuda_disponivel"] and not args.permitir_cpu:
            raise ValueError("CUDA indisponível: ative GPU no Kaggle; não instale o torch CPU da aplicação")
        print(json.dumps(report,ensure_ascii=False,indent=2))
    except (ValueError,OSError,KeyError,ImportError) as exc:
        parser.exit(1,f"Preflight falhou: {exc}\n")


if __name__ == "__main__":
    main()
