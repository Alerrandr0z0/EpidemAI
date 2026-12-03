"""Sequência remota de um par da etapa 5; execute este processo na VM Colab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


def _executar_processo(comando: list[str]) -> int:
    """Não confirma saída enquanto o grupo de processos ainda existir."""
    processo = subprocess.Popen(comando, start_new_session=True)
    retorno = processo.wait()
    try:
        os.killpg(processo.pid, 0)
    except ProcessLookupError:
        return retorno
    raise RuntimeError("estado incerto; grupo ainda possui descendentes")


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


def _pasta_braco(raiz: Path, braco: str, seed: int, modelo: str = "norberto") -> Path:
    prefixo = "cb" if modelo == "norberto" else f"cb_{modelo}"
    return raiz / f"{prefixo}_{braco}_s{seed}"


def _verificar(raiz: Path, braco: str, seed: int, *, modelo: str = "norberto") -> dict:
    pasta = _pasta_braco(raiz, braco, seed, modelo)
    resumo = pasta / f"resumo_etapa5_{modelo}_s{seed}.json"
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


def _verificar_parcial(pasta: Path) -> None:
    try:
        arquivos = [pasta / nome for nome in ("ultimo.pt", "melhor.pt", "status.json", "config_treino.json")]
        if any(p.is_symlink() or not p.is_file() for p in arquivos):
            raise ValueError("arquivos ausentes")
        status = json.loads(arquivos[2].read_text(encoding="utf-8"))
        epoca = status["epoca"]
        if isinstance(epoca, bool) or not isinstance(epoca, int) or epoca < 1:
            raise ValueError("época inválida")
        json.loads(arquivos[3].read_text(encoding="utf-8"))
        for arquivo in arquivos[:2]:
            with zipfile.ZipFile(arquivo) as ckpt:
                if ckpt.testzip() is not None:
                    raise ValueError("checkpoint corrompido")
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as erro:
        raise RuntimeError("estado incerto; checkpoints inválidos") from erro


def supervisionar(raiz: Path, seed: int, executar, *, retomar: bool = False,
                  executar_retomada=None, modelo: str = "norberto") -> None:
    raiz.mkdir(parents=True, exist_ok=True)
    sufixo = f"s{seed}" if modelo == "norberto" else f"{modelo}_s{seed}"
    status = raiz / f"supervisor_{sufixo}.json"
    trava = raiz / f"supervisor_{sufixo}.lock"
    with trava.open("x", encoding="utf-8") as arquivo:
        arquivo.write(str(os.getpid()))
        arquivo.flush()
        os.fsync(arquivo.fileno())
    try:
        _supervisionar_com_trava(raiz, seed, executar, status, retomar, executar_retomada, modelo)
    finally:
        trava.unlink()


def _supervisionar_com_trava(raiz: Path, seed: int, executar, status: Path, retomar: bool,
                            executar_retomada, modelo: str = "norberto") -> None:
    resultados = {}
    braco_retomado = None
    if retomar:
        try:
            anterior = json.loads(status.read_text(encoding="utf-8"))
            if anterior["seed"] != seed or anterior["estado"] != "falhou":
                raise RuntimeError("estado incerto; retomada bloqueada")
            resultados = anterior["resultados"]
            if set(resultados) not in (set(), {"controle"}):
                raise RuntimeError("estado incerto; resultados inválidos")
            if "controle" in resultados and _verificar(raiz, "controle", seed, modelo=modelo) != resultados["controle"]:
                raise RuntimeError("resultado do controle diverge do registro")
            braco_retomado = "candidata" if "controle" in resultados else "controle"
            pasta = _pasta_braco(raiz, braco_retomado, seed, modelo)
            if (anterior.get("braco") != braco_retomado
                    or isinstance(anterior.get("retorno"), bool)
                    or not isinstance(anterior.get("retorno"), int)
                    or anterior["retorno"] <= 0):
                raise RuntimeError("estado incerto; saída do processo não comprovada")
            if pasta.exists():
                if executar_retomada is None:
                    raise RuntimeError("estado incerto; saída do processo não comprovada")
                _verificar_parcial(pasta)
            else:
                if braco_retomado == "controle":
                    raise RuntimeError("estado incerto; checkpoints ausentes")
                braco_retomado = None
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
            retorno = (executar_retomada(braco) if braco == braco_retomado else executar(braco))
            if retorno != 0:
                _publicar(status, {"estado": "falhou", "seed": seed, "resultados": resultados,
                                   "braco": braco, "retorno": retorno})
                raise RuntimeError(f"execução falhou: {braco}")
            resultados[braco] = _verificar(raiz, braco, seed, modelo=modelo)
        _publicar(status, {"estado": "concluido", "seed": seed, "resultados": resultados})
    except Exception as erro:
        if not (isinstance(erro, RuntimeError) and str(erro) == f"execução falhou: {braco}"):
            _publicar(status, {"estado": "falhou", "seed": seed, "resultados": resultados,
                               "erro": str(erro)})
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", choices=("norberto", "debertinha"), default="norberto")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--retomar", action="store_true")
    args = parser.parse_args(argv)
    raiz = Path(os.environ.get("EPIDEMAI_ETAPA5_DRIVE", "/content/drive/MyDrive/epidemai/caminho-b/etapa5"))
    if not os.path.ismount("/content/drive"):
        raise RuntimeError("Drive não montado")
    runner = Path(__file__).with_name("run_etapa5_colab.py")

    def _cmd(braco: str, *, retomar_braco: bool = False) -> list[str]:
        cmd = [
            sys.executable, "-u", str(runner),
            "--modelo", args.modelo,
            "--seed", str(args.seed),
            "--braco", braco,
        ]
        if retomar_braco:
            cmd.append("--retomar")
        return cmd

    supervisionar(
        raiz,
        args.seed,
        lambda braco: _executar_processo(_cmd(braco)),
        retomar=args.retomar,
        executar_retomada=lambda braco: _executar_processo(_cmd(braco, retomar_braco=True)),
        modelo=args.modelo,
    )


if __name__ == "__main__":
    main()
