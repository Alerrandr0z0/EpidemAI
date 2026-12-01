"""Executor Colab GPU do par D3 (controle/candidata); derivado de run_v7_d2.py."""

import hashlib
import importlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

VARIANTE = os.environ.get("D3_VARIANTE", "controle")
ZIP_REMOTO = Path(f"/content/pacote_v7_d3_{VARIANTE}.zip")
PACOTES_DIR = Path(f"/content/pacotes_v7_d3_{VARIANTE}")
TRAB_ROOT = Path(f"/content/exec_v7_d3_{VARIANTE}")
SAIDA_DST = Path(f"/content/resultados_v7/v7_d3_{VARIANTE}")
DRIVE_DST = Path(os.environ.get("D3_DRIVE_ROOT", "/content/drive/MyDrive/epidemai/e41-d3")) / VARIANTE
LOG_TREINO = Path(f"/content/v7_d3_{VARIANTE}_treino.log")

INVENTARIO_SHA256 = os.environ["D3_INVENTARIO_SHA256"]
MODELO_HF = "Itau-Unibanco/NorBERTo-base"
REVISAO_HF = "db73446f89c96044863ea05a39f680524b84bccb"

RUN_TIMEOUT_S = 21600
HEARTBEAT_SILENCE_S = 600


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _forcar_python_u(cmd: list[str]) -> list[str]:
    if len(cmd) >= 2 and Path(cmd[0]).name.startswith("python") and "-u" not in cmd[1:3]:
        return [cmd[0], "-u", *cmd[1:]]
    return list(cmd)


def _sha_arquivo(arquivo: Path) -> str:
    h = hashlib.sha256()
    with arquivo.open("rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


def _copiar_atomico(origem: Path, destino: Path) -> None:
    import stat
    import tempfile
    with tempfile.NamedTemporaryFile(dir=destino.parent, prefix=".d3-", delete=False) as f:
        temporario = Path(f.name)
    try:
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
                raise OSError("Checkpoint alterado durante cópia")
        if digest.hexdigest() != _sha_arquivo(temporario):
            raise OSError("Cópia do checkpoint diverge da origem")
        os.chmod(temporario, stat.S_IMODE(antes.st_mode))
        os.utime(temporario, ns=(antes.st_atime_ns, antes.st_mtime_ns))
        os.replace(temporario, destino)
    finally:
        temporario.unlink(missing_ok=True)


def _validar_drive() -> None:
    if not os.path.ismount("/content/drive"):
        raise RuntimeError("Drive não montado; treino não pode prosseguir")
    DRIVE_DST.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(dir=DRIVE_DST) as teste:
        teste.write(b"epidemai-drive-check")
        teste.flush()
        os.fsync(teste.fileno())
        teste.seek(0)
        if teste.read() != b"epidemai-drive-check":
            raise OSError("Falha ao verificar escrita no Drive")


def _comando_preflight(comando: list[str], retomando: bool) -> list[str]:
    return [*comando, *(["--retomar"] if retomando else [])]


def _publicar_resultados(origem: Path) -> None:
    """O resumo final e o marcador de conclusao, nunca publicado antes dos dados."""
    for arquivo in sorted(origem.iterdir(), key=lambda p: (p.name == "resumo_v7.json", p.name)):
        if not arquivo.is_file():
            continue
        destino = DRIVE_DST / arquivo.name
        if destino.is_file() and _sha_arquivo(arquivo) == _sha_arquivo(destino):
            continue
        _copiar_atomico(arquivo, destino)


def _espelhar_parcial(saida_trab: Path, destino: Path, log_src: Path, ultimo_mt: float | None,
                      cache: dict | None = None) -> float | None:
    """Snapshot imutavel; publica status somente apos os checkpoints verificados."""
    import tempfile
    status_src = saida_trab / "status.json"
    if not status_src.is_file():
        return ultimo_mt
    status_stat = status_src.stat()
    mt = status_stat.st_mtime_ns
    if mt == ultimo_mt:
        return ultimo_mt
    destino.mkdir(parents=True, exist_ok=True)
    _validar_drive()
    alvos = [destino, DRIVE_DST]
    with tempfile.TemporaryDirectory(dir=saida_trab.parent, prefix=".d3-snapshot-") as tmp:
        snapshot = Path(tmp)
        arquivos = ("ultimo.pt", "melhor.pt", "metricas.json", "calibracao_reprovada.json", "status.json")
        # O treino publica cada arquivo por os.replace. Hardlinks preservam
        # os inodes desta geracao enquanto a proxima epoca escreve outros.
        for arq in arquivos:
            src = saida_trab / arq
            if src.is_file():
                os.link(src, snapshot / arq)
                if (snapshot / arq).stat().st_mtime_ns > mt:
                    return ultimo_mt  # checkpoint novo, status ainda nao publicado
        atual = status_src.stat()
        if (atual.st_ino, atual.st_mtime_ns) != (status_stat.st_ino, mt):
            return ultimo_mt
        for arq in arquivos:
            src = snapshot / arq
            if not src.is_file():
                continue
            st = src.stat()
            identidade = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            for pasta in alvos:
                dst = pasta / arq
                if dst.is_file():
                    st = dst.stat()
                    identidade_dst = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                    if cache is not None and cache.get(dst) == (identidade, identidade_dst):
                        continue
                _copiar_atomico(src, dst)
                st = dst.stat()
                if cache is not None:
                    cache[dst] = (identidade, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    if log_src.is_file():
        identidade = (log_src.stat().st_size, log_src.stat().st_mtime_ns)
        for pasta in alvos:
            dst = pasta / log_src.name
            if dst.is_file() and (dst.stat().st_size, dst.stat().st_mtime_ns) == identidade:
                continue
            shutil.copy2(log_src, dst)
    return mt


def _executar_com_watchdog(cmd: list[str], env: dict, log_path: Path, status_path: Path, destino: Path) -> int:
    t0 = time.monotonic()
    ultimo_evento = t0
    ultimo_status_mt = None
    ultimo_sync_mt = None
    cache_espelho = {}
    fila: queue.Queue[str | None] = queue.Queue()
    erros_sync: queue.Queue[Exception] = queue.Queue()
    parar_sync = threading.Event()

    proc = subprocess.Popen(
        _forcar_python_u(cmd), env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        bufsize=1, start_new_session=True,
    )

    def _leitor() -> None:
        assert proc.stdout is not None
        for linha in proc.stdout:
            fila.put(linha)
        fila.put(None)

    threading.Thread(target=_leitor, daemon=True).start()

    def _sincronizar() -> None:
        nonlocal ultimo_sync_mt
        while not parar_sync.is_set():
            try:
                ultimo_sync_mt = _espelhar_parcial(
                    status_path.parent, destino, log_path, ultimo_sync_mt, cache_espelho,
                )
            except Exception as erro:
                erros_sync.put(erro)
                return
            parar_sync.wait(5.0)

    sincronizador = threading.Thread(target=_sincronizar, daemon=True)
    sincronizador.start()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log_path.open("w", encoding="utf-8") as flog:
            while True:
                try:
                    item = fila.get(timeout=5.0)
                except queue.Empty:
                    item = "__TICK__"
                agora = time.monotonic()
                if not erros_sync.empty():
                    raise erros_sync.get_nowait()
                if status_path.exists():
                    mt = status_path.stat().st_mtime
                    if ultimo_status_mt is None or mt > ultimo_status_mt:
                        ultimo_status_mt = mt
                        ultimo_evento = agora
                if item is None:
                    break
                if item != "__TICK__":
                    flog.write(item)
                    flog.flush()
                    ultimo_evento = agora
                    txt = item.rstrip()
                    if "[nlu]" in txt or "Traceback" in txt or "Error" in txt:
                        print(txt, flush=True)
                if agora - t0 > RUN_TIMEOUT_S:
                    os.killpg(proc.pid, signal.SIGKILL)
                    raise TimeoutError(f"timeout total ({RUN_TIMEOUT_S}s)")
                if agora - ultimo_evento > HEARTBEAT_SILENCE_S:
                    os.killpg(proc.pid, signal.SIGKILL)
                    raise TimeoutError(f"watchdog silencio ({HEARTBEAT_SILENCE_S}s)")
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise
    finally:
        parar_sync.set()
        sincronizador.join(timeout=1800)
    if sincronizador.is_alive():
        raise TimeoutError("Espelhamento nao terminou em 1800s; nao relancar treino")
    if not erros_sync.empty():
        raise erros_sync.get_nowait()
    rc = proc.wait()
    _espelhar_parcial(status_path.parent, destino, log_path, ultimo_sync_mt, cache_espelho)
    return rc


def _carregar_modelo(pacote: Path, ckpt_path: Path):
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from epidemai.nlu.modelo_nlu import ModeloNLU

    cfg = json.loads((pacote / "config_treino.json").read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    modelo_dir = pacote / "modelo"
    enc_cfg = AutoConfig.from_pretrained(modelo_dir, local_files_only=True)
    encoder = AutoModel.from_config(enc_cfg)
    tokenizer = AutoTokenizer.from_pretrained(modelo_dir, local_files_only=True, use_fast=True)
    modelo = ModeloNLU(
        encoder,
        versao_contrato=cfg.get("versao_contrato", "2.0.0"),
        dimensao=encoder.config.hidden_size,
        cabecas_v5=bool(cfg.get("cabecas_v5", False)),
        cabecas_v6=bool(cfg.get("cabecas_v6", False)),
        usar_crf=cfg.get("usar_crf"),
    )
    modelo.load_state_dict(ckpt["modelo"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo.to(device).eval()
    return modelo, tokenizer, cfg, ckpt


@torch.no_grad()
def inferir_split_em_gpu(modelo, tokenizer, cfg: dict, split_path: Path, limiares_dict: dict):
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
    from epidemai.nlu.decodificacao_nlu import LimiaresNLU, calcular_confianca_saidas
    from epidemai.nlu.inferencia_nlu import inferir_lote_preparado
    from epidemai.nlu.tokens_nlu import preparar_entrada

    refs = [AnotacaoNLU.model_validate(json.loads(l)) for l in split_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    lim = LimiaresNLU.model_validate(limiares_dict)
    dag = bool(cfg.get("decodificacao_dag", False))
    dag_global = bool(cfg.get("decodificacao_global_dag", False))
    absorver = bool(cfg.get("absorver_spans_ponte", False))
    fallback = bool(cfg.get("fallback_por_componente", False))
    modo_conf = cfg.get("modo_confianca_seletiva", "minimo")

    entradas = [r.entrada for r in refs]
    prep_tokens = [
        preparar_entrada(e, tokenizer, limite=cfg["limite"], orcamento_tokens=cfg["orcamento_tokens"])
        for e in entradas
    ]
    resultados = inferir_lote_preparado(
        modelo,
        entradas,
        prep_tokens,
        lim,
        decodificacao_dag=dag,
        decodificacao_global_dag=dag_global,
        absorver_spans_ponte=absorver,
        fallback_por_componente=fallback,
        tamanho_lote=32,
    )
    preds = [res[0] for res in resultados]
    confs = [
        float(calcular_confianca_saidas(sa, sp, limiares=lim, modo_confianca=modo_conf))
        if (pr.esclarecimento is None and sa and sp)
        else 0.0
        for pr, sa, sp in resultados
    ]
    return refs, preds, confs


def resumir_split(refs, preds, confs, ckpt, limiares_dict: dict, politica_sel, *, nome_split: str, destino_json: Path, destino_preds: Path) -> dict:
    from experiments.dataset_analitico.avaliacao_nlu_unificado import (
        avaliar_pedidos,
        avaliar_seletivo_e_estratos,
        classificar_topologia,
    )

    av = avaliar_pedidos(refs, preds)
    estratos = avaliar_seletivo_e_estratos(
        refs, preds,
        **({"confiancas": confs, "politica": politica_sel} if politica_sel is not None else {}),
    )
    pred_rows = []
    for r, pr, conf in zip(refs, preds, confs, strict=True):
        sr = avaliar_pedidos([r], [pr])
        pred_rows.append(json.dumps({
            "id": r.id,
            "n_comp_ref": len(r.componentes),
            "topo_ref": classificar_topologia(r),
            "tem_historico": bool(r.entrada.historico),
            "decisao_indice_ref": min(r.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim)).decisao,
            "confianca_cadeia": round(conf, 6),
            "absteve": pr.esclarecimento is not None,
            "cadeia_exata": sr["canonico"]["cadeia_exata"]["acertos"] == 1,
            "cadeia_tolerante": sr["cadeia_tolerante"]["acertos"] == 1,
            "cadeia_operacional": sr["cadeia_operacional"]["acertos"] == 1,
            "execucoes_indevidas_op": sr["execucoes_indevidas_operacionais"],
            "n_comp_pred": len(pr.componentes),
            "componentes_pred": [
                {"id": c.id, "decisao": c.decisao, "depende_de": c.depende_de, "inicio": c.trecho.inicio, "fim": c.trecho.fim}
                for c in pr.componentes
            ],
        }, ensure_ascii=False))
    destino_preds.write_text("\n".join(pred_rows) + "\n", encoding="utf-8")

    relatorio = {
        "split": nome_split,
        "melhor_epoca": ckpt.get("epoca"),
        "limiares": limiares_dict,
        "canonico": av["canonico"],
        "spans_tolerante": av["spans_tolerante"],
        "cadeia_tolerante": av["cadeia_tolerante"],
        "cadeia_operacional": av["cadeia_operacional"],
        "cadeia_operacional_flex": av["cadeia_operacional_flex"],
        "execucoes_indevidas_operacionais": av["execucoes_indevidas_operacionais"],
        "por_decisao_indice": estratos["por_decisao_indice"],
        "por_n_componentes": estratos["por_n_componentes"],
        "por_topologia": estratos["por_topologia"],
        "decisoes_componentes": estratos["decisoes_componentes"],
        "seletivo": estratos.get("seletivo"),
    }
    destino_json.write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return relatorio


def main() -> None:
    _validar_drive()
    if os.environ.get("D3_EXIGIR_RETOMADA") == "1" and not all(
        (DRIVE_DST / nome).is_file() for nome in ("ultimo.pt", "melhor.pt")
    ):
        raise RuntimeError("Retomada obrigatoria sem checkpoints; nao iniciar do zero")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    print(f"[v7] GPU alocada: {gpu} | torch={torch.__version__} | cuda_ok={torch.cuda.is_available()}", flush=True)

    if PACOTES_DIR.exists():
        shutil.rmtree(PACOTES_DIR)
    PACOTES_DIR.mkdir(parents=True, exist_ok=True)
    SAIDA_DST.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_REMOTO, "r") as zf:
        zf.extractall(PACOTES_DIR)

    pacote = PACOTES_DIR / "pacote_v7_d3"
    pesos_hf = Path(hf_hub_download(repo_id=MODELO_HF, filename="model.safetensors", revision=REVISAO_HF))
    shutil.copy2(pesos_hf, pacote / "modelo/model.safetensors")
    if _sha(pacote / "inventario.json") != INVENTARIO_SHA256:
        raise ValueError("inventario.json divergente")

    codigo_root = str((pacote / "codigo").resolve())
    for mod in list(sys.modules):
        if mod in ("experiments", "epidemai") or mod.startswith(("experiments.", "epidemai.")):
            del sys.modules[mod]
    sys.path.insert(0, codigo_root)
    importlib.invalidate_caches()

    from epidemai.nlu.decodificacao_nlu import PoliticaSeletivaNLU
    from experiments.dataset_analitico.avaliacao_nlu_unificado import calibrar_politica_seletiva
    from experiments.dataset_analitico.ponte_kaggle_nlu import preparar_execucao_offline

    if TRAB_ROOT.exists():
        shutil.rmtree(TRAB_ROOT)

    t0 = time.monotonic()
    ponte = preparar_execucao_offline(
        pacote, TRAB_ROOT, sha256_inventario=INVENTARIO_SHA256, autorizacao_treino="SIM", autoriza_gpu=True
    )
    env = {
        **os.environ,
        **ponte["ambiente"],
        "NLU_TIMEOUT_SEGUNDOS": str(RUN_TIMEOUT_S - 120),
    }

    # Retomada opcional: o espelho local guarda ultimo.pt + melhor.pt a cada época.
    origem = DRIVE_DST if (DRIVE_DST / "ultimo.pt").is_file() and (DRIVE_DST / "melhor.pt").is_file() else SAIDA_DST
    cp = origem / "ultimo.pt"
    retomando = cp.is_file() and (origem / "melhor.pt").is_file()
    if retomando:
        ret = TRAB_ROOT / "saida"
        ret.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cp, ret / "ultimo.pt")
        shutil.copy2(origem / "melhor.pt", ret / "melhor.pt")
        SAIDA_DST.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cp, SAIDA_DST / "ultimo.pt")
        shutil.copy2(origem / "melhor.pt", SAIDA_DST / "melhor.pt")
        if ponte["comando_treino"] is not None:
            ponte["comando_treino"].append("--retomar")
        print(f"[v7] Retomando de checkpoint espelhado: {cp.stat().st_size} bytes", flush=True)

    pre = subprocess.run(
        _forcar_python_u(_comando_preflight(ponte["comando_preflight"], retomando)),
        env=env, text=True, check=True, capture_output=True, timeout=180,
    )
    print(f"[v7] Preflight OK ({len(pre.stdout)} bytes). Iniciando treino K5...", flush=True)

    rc = _executar_com_watchdog(
        ponte["comando_treino"], env, LOG_TREINO, TRAB_ROOT / "saida/status.json", SAIDA_DST
    )
    dt = round(time.monotonic() - t0, 2)

    saida_trab = TRAB_ROOT / "saida"
    cal_rep_path = saida_trab / "calibracao_reprovada.json"
    calibracao_aprovada = rc == 0
    if rc != 0 and not (cal_rep_path.is_file() and (saida_trab / "melhor.pt").is_file()):
        raise subprocess.CalledProcessError(rc, ponte["comando_treino"])

    for arq in ("metricas.json", "calibracao_reprovada.json", "status.json", "melhor.pt"):
        orig = saida_trab / arq
        if orig.is_file():
            shutil.copy2(orig, SAIDA_DST / arq)

    ckpt_path = SAIDA_DST / "melhor.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reduzido = {
        "epoca": ckpt["epoca"],
        "modelo": {k: (v.half() if torch.is_floating_point(v) else v) for k, v in ckpt["modelo"].items()},
        "limiares": ckpt.get("limiares"),
        "config": ckpt.get("config"),
        "hashes": ckpt.get("hashes"),
        "versoes": ckpt.get("versoes"),
        "politica_seletiva": ckpt.get("politica_seletiva"),
    }
    torch.save(reduzido, SAIDA_DST / "melhor_fp16.pt")

    modelo, tokenizer, cfg, ckpt = _carregar_modelo(pacote, ckpt_path)
    if calibracao_aprovada:
        lim_dict = ckpt["limiares"]
        politica_sel = PoliticaSeletivaNLU.model_validate(ckpt["politica_seletiva"])
    else:
        cal_rep = json.loads(cal_rep_path.read_text(encoding="utf-8"))
        lim_dict = cal_rep["limiares_calibrados"]
        politica_sel = None

    rel_int = resumir_split(
        *inferir_split_em_gpu(modelo, tokenizer, cfg, PACOTES_DIR / "eval/dev_interno.jsonl", lim_dict),
        ckpt, lim_dict, politica_sel,
        nome_split="dev_interno",
        destino_json=SAIDA_DST / "diagnostico_dev_interno.json",
        destino_preds=SAIDA_DST / "predicoes_dev_interno.jsonl",
    )
    rel_cal = resumir_split(
        *inferir_split_em_gpu(modelo, tokenizer, cfg, PACOTES_DIR / "eval/dev_calibracao.jsonl", lim_dict),
        ckpt, lim_dict, politica_sel,
        nome_split="dev_calibracao",
        destino_json=SAIDA_DST / "diagnostico_dev_calibracao.json",
        destino_preds=SAIDA_DST / "predicoes_dev_calibracao.jsonl",
    )
    rel_aprender = resumir_split(
        *inferir_split_em_gpu(modelo, tokenizer, cfg, PACOTES_DIR / "eval/dev_aprendizagem.jsonl", lim_dict),
        ckpt, lim_dict, politica_sel,
        nome_split="dev_aprendizagem",
        destino_json=SAIDA_DST / "diagnostico_dev_aprendizagem.json",
        destino_preds=SAIDA_DST / "predicoes_dev_aprendizagem.jsonl",
    )

    resumo = {
        "nome": f"v7_d3_{VARIANTE}",
        "gpu": gpu,
        "tempo_treino_segundos": dt,
        "melhor_epoca": ckpt.get("epoca"),
        "calibracao_seletiva_aprovada": calibracao_aprovada,
        "limiares": lim_dict,
        "politica_seletiva": ckpt.get("politica_seletiva"),
        "dev_interno": rel_int,
        "dev_calibracao": rel_cal,
        "dev_aprendizagem": rel_aprender,
    }
    (SAIDA_DST / "resumo_v7.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    zip_dl = Path(f"/content/resultados_v7/resumo_v7_d3_{VARIANTE}_para_download.zip")
    with zipfile.ZipFile(zip_dl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(SAIDA_DST.rglob("*")):
            if p.is_file() and p.suffix in {".json", ".jsonl", ".log"}:
                zf.write(p, str(p.relative_to(SAIDA_DST)))

    _publicar_resultados(SAIDA_DST)
    print(
        f"[v7 DONE] ep={ckpt.get('epoca')} dt={dt}s cal_ok={calibracao_aprovada} | "
        f"dev_cal spans={rel_cal['canonico']['spans']['f1']:.4f} "
        f"arestas={rel_cal['canonico']['arestas']['f1']:.4f} "
        f"exata={rel_cal['canonico']['cadeia_exata']['taxa']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
