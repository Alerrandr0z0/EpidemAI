"""Executor remoto Colab T4 para a etapa 5 do NorBERTo no Caminho B."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import time
import zipfile

import torch
from huggingface_hub import snapshot_download

PACOTE_ZIP = Path("/content/pacote_cb_etapa5.zip")
TRAB_DIR = Path("/content/trab_cb_etapa5")

MODELOS = {
    "norberto": {
        "repo": "Itau-Unibanco/NorBERTo-base",
        "revisao": "db73446f89c96044863ea05a39f680524b84bccb",
        "local_dir": Path("/content/modelo_norberto"),
    },
    "debertinha": {
        "repo": "sagui-nlp/debertinha-ptbr-xsmall",
        "revisao": "f15ef7e1998ba249d1ec5e52a70a59903f984baa",
        "local_dir": Path("/content/modelo_debertinha"),
    },
}


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _validar_drive(montagem: Path, destino: Path) -> None:
    """Falha antes do treino se o Drive não estiver montado e gravável."""
    if not os.path.ismount(montagem):
        raise RuntimeError(f"Drive não montado em {montagem}; treino bloqueado")
    destino.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destino, prefix=".etapa5-drive-check-") as teste:
        teste.write(b"epidemai-etapa5-drive-check")
        teste.flush()
        os.fsync(teste.fileno())
        teste.seek(0)
        if teste.read() != b"epidemai-etapa5-drive-check":
            raise OSError("Falha ao validar escrita/leitura no Drive")


def _copiar_atomico(origem: Path, destino: Path) -> str:
    """Publica uma cópia verificada sem expor arquivo parcial no destino."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destino.parent, prefix=f".{destino.name}.", delete=False
        ) as arquivo:
            temporario = Path(arquivo.name)
        digest = hashlib.sha256()
        with origem.open("rb") as fonte, temporario.open("wb") as saida:
            antes = os.fstat(fonte.fileno())
            for bloco in iter(lambda: fonte.read(1024 * 1024), b""):
                digest.update(bloco)
                saida.write(bloco)
            saida.flush()
            os.fsync(saida.fileno())
            depois = os.fstat(fonte.fileno())
            if (antes.st_ino, antes.st_size, antes.st_mtime_ns) != (
                depois.st_ino, depois.st_size, depois.st_mtime_ns
            ):
                raise OSError("Arquivo de origem alterado durante a cópia")
        sha_origem = digest.hexdigest()
        if sha_origem != _sha256(temporario):
            raise OSError("Cópia publicada diverge da origem")
        os.replace(temporario, destino)
        temporario = None
        return sha_origem
    finally:
        if temporario is not None:
            temporario.unlink(missing_ok=True)


def _copiar_log_snapshot(origem: Path, destino: Path) -> str:
    """Publica um prefixo consistente do log, mesmo enquanto recebe novas linhas."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destino.parent, prefix=f".{destino.name}.", delete=False
        ) as arquivo:
            temporario = Path(arquivo.name)
        digest = hashlib.sha256()
        with origem.open("rb") as fonte, temporario.open("wb") as saida:
            inicio = os.fstat(fonte.fileno())
            restante = inicio.st_size
            while restante:
                bloco = fonte.read(min(1024 * 1024, restante))
                if not bloco:
                    raise OSError("Log truncado durante a publicação")
                digest.update(bloco)
                saida.write(bloco)
                restante -= len(bloco)
            saida.flush()
            os.fsync(saida.fileno())
            fim = os.fstat(fonte.fileno())
            if inicio.st_ino != fim.st_ino or fim.st_size < inicio.st_size:
                raise OSError("Log substituído ou truncado durante a publicação")
        sha_log = digest.hexdigest()
        if sha_log != _sha256(temporario):
            raise OSError("Snapshot do log diverge da origem")
        os.replace(temporario, destino)
        temporario = None
        return sha_log
    finally:
        if temporario is not None:
            temporario.unlink(missing_ok=True)


def _espelhar_resultados(
    saida: Path,
    destino: Path,
    *,
    copiar=None,
    identidades: dict[str, tuple[int, int, int]] | None = None,
) -> bool:
    """Espelha checkpoints antes do status que anuncia a época persistida."""
    status = saida / "status.json"
    if not status.is_file() or status.is_symlink():
        return False

    try:
        stat_status = status.stat()
        identidade_status = (stat_status.st_ino, stat_status.st_size, stat_status.st_mtime_ns)
        status_bytes = status.read_bytes()
        stat_depois = status.stat()
        if identidade_status != (stat_depois.st_ino, stat_depois.st_size, stat_depois.st_mtime_ns):
            return False
        dados = json.loads(status_bytes)
        epoca = dados.get("epoca", 0)
    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        raise RuntimeError("status local inválido; publicação bloqueada") from exc
    if isinstance(epoca, bool) or not isinstance(epoca, int) or epoca < 0:
        raise RuntimeError("época inválida no status local; publicação bloqueada")

    arquivos = ("ultimo.pt", "melhor.pt", "metricas.json", "config_treino.json", "treino.log")
    if epoca > 0 and any(
        not (saida / nome).is_file() or (saida / nome).is_symlink()
        for nome in arquivos[:2]
    ):
        raise RuntimeError("status anuncia época sem checkpoints completos")

    publicar = copiar or _copiar_atomico
    publicados = identidades if identidades is not None else {}
    for nome in arquivos:
        origem = saida / nome
        if not origem.is_file() or origem.is_symlink():
            continue
        stat = origem.stat()
        identidade = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if publicados.get(nome) == identidade:
            continue
        if nome == "treino.log" and copiar is None:
            _copiar_log_snapshot(origem, destino / nome)
        else:
            publicar(origem, destino / nome)
        publicados[nome] = identidade

    if publicados.get("status.json") != identidade_status:
        atual = status.stat()
        if identidade_status != (atual.st_ino, atual.st_size, atual.st_mtime_ns):
            return False
        with tempfile.NamedTemporaryFile(
            dir=saida, prefix=".status-snapshot.", delete=False
        ) as arquivo:
            snapshot = Path(arquivo.name)
            arquivo.write(status_bytes)
            arquivo.flush()
            os.fsync(arquivo.fileno())
        try:
            publicar(snapshot, destino / "status.json")
        finally:
            snapshot.unlink(missing_ok=True)
        publicados["status.json"] = identidade_status
    return True


def _restaurar_checkpoints(drive: Path, saida: Path) -> int:
    """Restaura somente uma execução persistida e completa do Drive."""
    status = drive / "status.json"
    if status.is_symlink():
        raise RuntimeError("estado do Drive incompleto: status inválido")
    try:
        dados = json.loads(status.read_text(encoding="utf-8"))
        epoca = dados.get("epoca")
    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        raise RuntimeError("estado do Drive incompleto ou inválido") from exc
    if isinstance(epoca, bool) or not isinstance(epoca, int) or epoca < 1:
        raise RuntimeError("estado do Drive incompleto: nenhuma época persistida")

    nomes = ("ultimo.pt", "melhor.pt")
    if any(not (drive / nome).is_file() or (drive / nome).is_symlink() for nome in nomes):
        raise RuntimeError("estado do Drive incompleto: checkpoints ausentes")

    for nome in (*nomes, "metricas.json", "treino.log", "status.json"):
        origem = drive / nome
        if origem.is_file() and not origem.is_symlink():
            _copiar_atomico(origem, saida / nome)
    return epoca


def _resolver_manifestos_etapa5(dados_dir: Path) -> dict[str, Path]:
    """Exige seleção interna e calibração distintas do painel de transferência."""
    manifestos = {
        "treino": dados_dir / "manifesto_treino_cb.json",
        "dev_epoca": dados_dir / "manifesto_dev_epoca.json",
        "dev_calibracao": dados_dir / "manifesto_dev_calibracao.json",
        "transferencia": dados_dir / "manifesto_dev_transferencia_b.json",
    }
    faltantes = [
        caminho.name
        for caminho in manifestos.values()
        if not caminho.is_file() or caminho.is_symlink()
    ]
    if faltantes:
        raise RuntimeError(
            "pacote da etapa 5 incompleto; faltam manifestos separados: "
            + ", ".join(faltantes)
        )
    return manifestos


def _base_dados(manifestos: dict[str, Path]) -> Path:
    """Resolve os caminhos relativos dos manifestos na pasta dos dados."""
    diretorios = {caminho.parent.resolve() for caminho in manifestos.values()}
    if len(diretorios) != 1:
        raise ValueError("manifestos devem estar no mesmo diretório de dados")
    return diretorios.pop()


def _validar_transferencia(manifestos: dict[str, Path]) -> Path:
    """Valida os quatro conjuntos e não confia só nos nomes dos manifestos."""
    from experiments.dataset_analitico.reserva_nlu import verificar_manifesto
    from experiments.dataset_analitico.treinar_nlu_cli import (
        _carregar_anotacoes_manifestos,
        _papeis,
        _validar_separacao_manifestos,
    )

    base = _base_dados(manifestos)
    dados = {nome: json.loads(caminho.read_bytes()) for nome, caminho in manifestos.items()}
    caminhos = {}
    for nome, manifesto in dados.items():
        papel = "treino" if nome == "treino" else "desenvolvimento"
        if _papeis(manifesto) != {papel}:
            raise ValueError(f"papel incompatível em {nome}")
        caminhos[nome] = verificar_manifesto(base, manifesto, papel=papel)
    _validar_separacao_manifestos(dados)
    _carregar_anotacoes_manifestos(caminhos, dados)
    esperado = base / "dev_transferencia_b.jsonl"
    if caminhos["transferencia"] != [esperado]:
        raise ValueError("manifesto de transferência não corresponde ao arquivo avaliado")
    return esperado


def _caminhos_braco(
    local: Path,
    drive: Path,
    braco: str,
    seed: int,
    *,
    modelo: str = "norberto",
    versao: str | None = None,
    preset: str | None = None,
) -> tuple[Path, Path]:
    if braco not in ("controle", "candidata"):
        raise ValueError("braço inválido")
    if modelo not in MODELOS:
        raise ValueError("modelo inválido")
    if versao is not None and versao not in ("v4", "v5", "v5_1", "v6", "v7", "v8"):
        raise ValueError("versão inválida")
    if preset is not None and preset not in ("a1", "a2", "a3"):
        raise ValueError("preset inválido")
    prefixo = "cb" if modelo == "norberto" else f"cb_{modelo}"
    partes = [prefixo]
    if versao is not None:
        partes.append(versao)
    partes.append(preset if preset is not None else braco)
    partes.append(f"s{seed}")
    nome = "_".join(partes)
    return local / nome, drive / nome


def _resolver_dados_dir(trab_dir: Path, versao: str | None = None) -> Path:
    base_cb = trab_dir / "experiments" / "nlu_caminho_b"
    if versao == "v8":
        cand_v8 = base_cb / "dados_etapa5_v8"
        if cand_v8.is_dir():
            return cand_v8
    if versao == "v7":
        cand_v7 = base_cb / "dados_etapa5_v7"
        if cand_v7.is_dir():
            return cand_v7
    if versao == "v6":
        cand_v6 = base_cb / "dados_etapa5_v6"
        if cand_v6.is_dir():
            return cand_v6
    if versao == "v5_1":
        cand_v5_1 = base_cb / "dados_etapa5_v5_1"
        if cand_v5_1.is_dir():
            return cand_v5_1
    if versao == "v5":
        cand_v5 = base_cb / "dados_etapa5_v5"
        if cand_v5.is_dir():
            return cand_v5
    cand_v8_auto = base_cb / "dados_etapa5_v8"
    cand_v7_auto = base_cb / "dados_etapa5_v7"
    cand_v6_auto = base_cb / "dados_etapa5_v6"
    cand_v5_1_auto = base_cb / "dados_etapa5_v5_1"
    cand_v5_auto = base_cb / "dados_etapa5_v5"
    cand_padrao = base_cb / "dados_etapa5"
    if versao is None and not cand_padrao.is_dir():
        if cand_v8_auto.is_dir():
            return cand_v8_auto
        if cand_v7_auto.is_dir():
            return cand_v7_auto
        if cand_v6_auto.is_dir():
            return cand_v6_auto
        if cand_v5_1_auto.is_dir():
            return cand_v5_1_auto
        if cand_v5_auto.is_dir():
            return cand_v5_auto
    return cand_padrao


def _executar_com_espelhamento(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    saida: Path,
    destino: Path,
    intervalo: float = 30.0,
    identidades: dict[str, tuple[int, int, int]] | None = None,
) -> int:
    """Supervisiona treino e persiste cada atualização de status/checkpoint."""
    saida.mkdir(parents=True, exist_ok=True)
    log_path = saida.parent / f"{saida.name}.treino.log"
    cache = identidades if identidades is not None else {}
    with log_path.open("ab") as log:
        processo = subprocess.Popen(
            cmd,
            env=env,
            cwd=str(cwd),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            while True:
                _espelhar_resultados(saida, destino, identidades=cache)
                _copiar_log_snapshot(log_path, destino / "treino.log")
                retorno = processo.poll()
                if retorno is not None:
                    break
                time.sleep(intervalo)
            _espelhar_resultados(saida, destino, identidades=cache)
        except BaseException:
            processo.terminate()
            processo.wait()
            raise

    if log_path.is_file():
        _copiar_atomico(log_path, destino / "treino.log")
    return retorno


def _exportar_fp16(melhor_pt: Path, destino_fp16: Path) -> str:
    ckpt = torch.load(melhor_pt, map_location="cpu", weights_only=False)
    for chave in ("otimizador", "scheduler", "rng_cpu", "rng_python", "rng_cuda"):
        ckpt.pop(chave, None)
    ckpt["modelo"] = {
        k: v.half() if torch.is_floating_point(v) else v
        for k, v in ckpt["modelo"].items()
    }
    torch.save(ckpt, destino_fp16)
    return _sha256(destino_fp16)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=tuple(MODELOS), default="norberto")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--braco", choices=("controle", "candidata"), default="candidata")
    parser.add_argument("--versao", choices=("v4", "v5", "v5_1", "v6", "v7", "v8"), default=None)
    parser.add_argument("--preset", choices=("a1", "a2", "a3"), default=None)
    parser.add_argument("--pacote-zip", type=Path, default=None)
    parser.add_argument("--retomar", action="store_true")
    parser.add_argument("--sem-drive", action="store_true")
    args = parser.parse_args()

    spec = MODELOS[args.modelo]
    modelo_local: Path = spec["local_dir"]  # type: ignore[assignment]
    if args.sem_drive:
        drive_raiz = Path(os.environ.get("EPIDEMAI_ETAPA5_DRIVE", "/content/persist_cb"))
    else:
        drive_raiz = Path(os.environ.get(
            "EPIDEMAI_ETAPA5_DRIVE",
            "/content/drive/MyDrive/epidemai/caminho-b/etapa5",
        ))
    saida_dir, drive_dir = _caminhos_braco(
        Path("/content/resultados_cb"),
        drive_raiz,
        args.braco,
        args.seed,
        modelo=args.modelo,
        versao=args.versao,
        preset=args.preset,
    )
    if args.sem_drive:
        drive_dir.mkdir(parents=True, exist_ok=True)
    else:
        _validar_drive(Path("/content/drive"), drive_dir)
    if not args.retomar and any(drive_dir.iterdir()):
        raise RuntimeError(f"saída no Drive já existe; use --retomar: {drive_dir}")
    if not args.retomar and saida_dir.exists() and any(saida_dir.iterdir()):
        raise RuntimeError(f"saída local já existe; use --retomar: {saida_dir}")

    sufixo_trab = f"{args.versao}_{args.preset}" if args.preset else (
        f"{args.versao}_{args.braco}" if args.versao else args.braco
    )
    trab_dir = TRAB_DIR.with_name(f"{TRAB_DIR.name}_{sufixo_trab}")
    if args.pacote_zip is not None:
        pacote_zip = args.pacote_zip
    elif args.preset is not None:
        versao_ef = args.versao or "v5"
        pacote_zip = PACOTE_ZIP.with_name(f"pacote_{versao_ef}_{args.preset}.zip")
    elif args.versao is not None:
        pacote_zip = PACOTE_ZIP.with_name(f"{PACOTE_ZIP.stem}_{args.versao}_{args.braco}.zip")
    else:
        pacote_zip = PACOTE_ZIP.with_name(f"{PACOTE_ZIP.stem}_{args.braco}.zip")
    if not trab_dir.exists():
        trab_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(pacote_zip) as zf:
            zf.extractall(trab_dir)

    dados_dir = _resolver_dados_dir(trab_dir, args.versao)
    manifestos = _resolver_manifestos_etapa5(dados_dir)
    m_trn = manifestos["treino"]
    m_dev_epoca = manifestos["dev_epoca"]
    m_dev_calibracao = manifestos["dev_calibracao"]
    sys.path.insert(0, str(trab_dir / "src"))
    sys.path.insert(0, str(trab_dir))
    dev_transferencia = _validar_transferencia(manifestos)

    if not modelo_local.exists():
        snapshot_download(
            repo_id=str(spec["repo"]),
            revision=str(spec["revisao"]),
            local_dir=str(modelo_local),
        )

    cfg = json.loads((trab_dir / "config_cb.json").read_text(encoding="utf-8"))
    cfg["modelo"] = str(spec["repo"])
    cfg["revisao"] = str(spec["revisao"])
    cfg["revisao_tokenizer"] = str(spec["revisao"])
    cfg["semente"] = args.seed
    cfg_path = trab_dir / f"config_cb_{args.modelo}_s{args.seed}.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    saida_dir.mkdir(parents=True, exist_ok=True)
    identidades: dict[str, tuple[int, int, int]] = {}
    if args.retomar:
        config_drive = drive_dir / "config_treino.json"
        if not config_drive.is_file() or _sha256(config_drive) != _sha256(cfg_path):
            raise RuntimeError("configuração local diverge da execução persistida no Drive")
        _restaurar_checkpoints(drive_dir, saida_dir)
        if (drive_dir / "treino.log").is_file() and not (drive_dir / "treino.log").is_symlink():
            _copiar_atomico(drive_dir / "treino.log", saida_dir.parent / f"{saida_dir.name}.treino.log")
        for nome in ("ultimo.pt", "melhor.pt", "metricas.json", "status.json", "treino.log"):
            caminho = saida_dir / nome
            if caminho.is_file():
                stat = caminho.stat()
                identidades[nome] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    else:
        _copiar_atomico(cfg_path, drive_dir / "config_treino.json")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{trab_dir / 'src'}:{trab_dir}"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "experiments.dataset_analitico.treinar_nlu_cli",
        "--base",
        str(_base_dados(manifestos)),
        "--manifesto-treino",
        str(m_trn),
        "--manifesto-dev",
        str(m_dev_epoca),
        "--manifesto-dev-calibracao",
        str(m_dev_calibracao),
        "--sha256-manifesto-treino",
        _sha256(m_trn),
        "--sha256-manifesto-dev",
        _sha256(m_dev_epoca),
        "--sha256-manifesto-dev-calibracao",
        _sha256(m_dev_calibracao),
        "--config",
        str(cfg_path),
        "--saida",
        str(saida_dir),
        "--autorizacao-treino",
        "SIM",
        "--autoriza-gpu",
    ]
    if args.retomar:
        cmd.append("--retomar")
    rc = _executar_com_espelhamento(
        cmd,
        env=env,
        cwd=trab_dir,
        saida=saida_dir,
        destino=drive_dir,
        identidades=identidades,
    )
    if rc != 0:
        return rc

    fp16_path = saida_dir / "melhor_fp16.pt"
    sha_fp16 = _exportar_fp16(saida_dir / "melhor.pt", fp16_path)
    _copiar_atomico(fp16_path, drive_dir / fp16_path.name)

    sys.path.insert(0, str(trab_dir / "src"))
    sys.path.insert(0, str(trab_dir))
    from experiments.nlu_caminho_b.avaliar_nlu_split import avaliar_split

    res_dev_b = avaliar_split(
        fp16_path,
        modelo_local,
        cfg_path,
        dev_transferencia,
    )
    resumo = {
        "modelo": args.modelo,
        "repo": spec["repo"],
        "revisao": spec["revisao"],
        "seed": args.seed,
        "braco": args.braco,
        "versao": args.versao,
        "preset": args.preset,
        "sha256_fp16": sha_fp16,
        "sha256_manifesto_dev_transferencia_b": _sha256(manifestos["transferencia"]),
        "dev_transferencia_b": res_dev_b,
    }
    resumo_path = saida_dir / f"resumo_etapa5_{args.modelo}_s{args.seed}.json"
    resumo_path.write_text(json.dumps(resumo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _copiar_atomico(resumo_path, drive_dir / resumo_path.name)
    print(json.dumps(resumo, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
