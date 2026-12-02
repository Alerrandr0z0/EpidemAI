"""Sequência remota de um par da etapa 5; execute este processo na VM Colab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


def _publicar(path: Path, estado: dict) -> None:
    temporario = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            temporario = Path(f.name)
            json.dump(estado, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporario, path)
    finally:
        if temporario is not None:
            temporario.unlink(missing_ok=True)


def _verificar(raiz: Path, braco: str, seed: int) -> dict:
    pasta = raiz / f"cb_{braco}_s{seed}"
    resumo = pasta / f"resumo_etapa5_norberto_s{seed}.json"
    modelo = pasta / "melhor_fp16.pt"
    status = pasta / "status.json"
    try:
        if any(p.is_symlink() or not p.is_file() for p in (resumo, modelo, status)):
            raise ValueError("artefato ausente")
        dados = json.loads(resumo.read_text(encoding="utf-8"))
        estado = json.loads(status.read_text(encoding="utf-8"))
        if (
            dados["braco"] != braco or dados["seed"] != seed
            or estado["etapa"] != "concluido"
            or not isinstance(dados["dev_transferencia_b"], dict)
            or dados["sha256_fp16"] != _sha256(modelo)
        ):
            raise ValueError("resultado inválido")
        return {"sha256_resumo": _sha256(resumo), "sha256_fp16": dados["sha256_fp16"]}
    except (OSError, ValueError, KeyError, TypeError) as erro:
        raise RuntimeError(f"resultado persistido inválido para {braco}") from erro


def supervisionar(raiz: Path, seed: int, executar, *, retomar: bool = False) -> None:
    raiz.mkdir(parents=True, exist_ok=True)
    status = raiz / f"supervisor_s{seed}.json"
    trava = raiz / f"supervisor_s{seed}.lock"
    with trava.open("x", encoding="utf-8") as arquivo:
        arquivo.write(str(os.getpid()))
        arquivo.flush()
        os.fsync(arquivo.fileno())
    try:
        _supervisionar_com_trava(raiz, seed, executar, status, retomar)
    finally:
        trava.unlink()


def _supervisionar_com_trava(raiz: Path, seed: int, executar, status: Path, retomar: bool) -> None:
    resultados = {}
    if retomar:
        try:
            anterior = json.loads(status.read_text(encoding="utf-8"))
            if anterior["seed"] != seed or anterior["estado"] != "falhou":
                raise RuntimeError("estado incerto; retomada bloqueada")
            resultados = anterior["resultados"]
            if set(resultados) != {"controle"}:
                raise RuntimeError("estado incerto; controle não verificado")
            if _verificar(raiz, "controle", seed) != resultados["controle"]:
                raise RuntimeError("resultado do controle diverge do registro")
            if (raiz / f"cb_candidata_s{seed}").exists():
                raise RuntimeError("estado incerto; candidata já possui artefatos")
        except (OSError, KeyError, TypeError, ValueError) as erro:
            raise RuntimeError("estado incerto; retomada bloqueada") from erro
    else:
        with status.open("x", encoding="utf-8") as arquivo:
            json.dump({"estado": "iniciado", "seed": seed}, arquivo)
            arquivo.flush()
            os.fsync(arquivo.fileno())
    try:
        for braco in ("controle", "candidata"):
            if braco in resultados:
                continue
            _publicar(status, {"estado": "executando", "braco": braco, "seed": seed,
                               "resultados": resultados})
            if executar(braco) != 0:
                raise RuntimeError(f"execução falhou: {braco}")
            resultados[braco] = _verificar(raiz, braco, seed)
        _publicar(status, {"estado": "concluido", "seed": seed, "resultados": resultados})
    except Exception as erro:
        _publicar(status, {"estado": "falhou", "seed": seed, "resultados": resultados,
                           "erro": str(erro)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--retomar", action="store_true")
    args = parser.parse_args()
    raiz = Path(os.environ.get("EPIDEMAI_ETAPA5_DRIVE", "/content/drive/MyDrive/epidemai/caminho-b/etapa5"))
    if not os.path.ismount("/content/drive"):
        raise RuntimeError("Drive não montado")
    runner = Path(__file__).with_name("run_etapa5_colab.py")
    supervisionar(
        raiz, args.seed,
        lambda braco: subprocess.run(
            [sys.executable, "-u", str(runner), "--seed", str(args.seed), "--braco", braco],
            check=False,
        ).returncode,
        retomar=args.retomar,
    )


if __name__ == "__main__":
    main()
