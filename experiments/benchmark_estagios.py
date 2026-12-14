"""Benchmark por estágio, com carga concorrente em processos separados.

Mede o caminho de produção (`RagPipeline.recuperar` + `_empacotar`) e separa
os tempos que o `RetrievalTrace` já registra: denso, BM25, fusão/filtros,
rerank, empacotamento e total. Concorrência é medida em **processos**, porque
o pipeline serializa a recuperação por lock dentro de um processo; threads
mediriam fila, não capacidade.

Geração/TTFT só entram com `--llm`, quando o servidor responde. Sem ele, o
relatório marca `disponivel: false` em vez de inventar número. Nenhum modelo
é gravado ou alterado.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def _metadados_ambiente(db: Path, gabarito: Path) -> dict:
    from importlib.metadata import PackageNotFoundError, version
    from epidemai.rag.recuperacao.openvino_export import _snapshot_sha256, sha256_arquivo

    versoes = {}
    for pacote in ("numpy", "openvino", "torch", "transformers", "sentence-transformers"):
        try:
            versoes[pacote] = version(pacote)
        except PackageNotFoundError:
            versoes[pacote] = None
    return {
        "corpus_sha256": _snapshot_sha256(db),
        "gabarito_sha256": sha256_arquivo(gabarito),
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "processador": platform.processor(),
        "cpu_count": os.cpu_count(),
        "variaveis_threads": {chave: os.environ.get(chave) for chave in
                              ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "versoes": versoes,
    }


def _percentis(valores: list[float]) -> dict[str, float]:
    if not valores:
        return {"p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    ordenados = sorted(valores)

    def posicao(p: float) -> float:
        indice = max(0, min(len(ordenados) - 1,
                            round((len(ordenados) - 1) * p)))
        return ordenados[indice]

    return {
        "p50": round(posicao(0.50), 3),
        "p95": round(posicao(0.95), 3),
        "min": round(ordenados[0], 3),
        "max": round(ordenados[-1], 3),
        "n": len(ordenados),
    }


def _rss_kib() -> int:
    try:
        for linha in Path("/proc/self/status").read_text().splitlines():
            if linha.startswith("VmRSS:"):
                return int(linha.split()[1])
    except OSError:
        pass
    return 0


def _estado_git() -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], check=True,
                                capture_output=True, text=True).stdout
        return commit, bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def _gravar(caminho: Path, dados: dict) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(f".{caminho.name}.tmp")
    temporario.write_text(json.dumps(dados, ensure_ascii=False, indent=2,
                                     sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporario, caminho)


def _carregar_perguntas(gabarito: Path, limite: int | None) -> list[str]:
    casos = json.loads(gabarito.read_text(encoding="utf-8"))
    perguntas = [c["pergunta"] for c in casos if not c.get("excluir")]
    return perguntas[:limite] if limite else perguntas


def _nova_pipeline(db: Path, cache_dir: Path | None):
    from dataclasses import replace

    from epidemai.core.config import Settings
    from epidemai.rag.pipeline import RagPipeline

    cfg = replace(Settings(), index_db=db)
    if cache_dir is not None:
        cfg = replace(cfg, cache_dir=cache_dir)
    return RagPipeline(cfg, carregar_modelo=True)


def medir_worker(db: Path, gabarito: Path, cache_dir: Path | None,
                 repeticoes: int, limite: int | None) -> dict:
    """Roda o caminho real e devolve medições cruas de um processo."""
    from epidemai.rag.recuperacao.retriever import RetrievalTrace

    perguntas = _carregar_perguntas(gabarito, limite)
    inicio_processo = time.perf_counter()
    pipeline = _nova_pipeline(db, cache_dir)
    init_s = time.perf_counter() - inicio_processo
    if not pipeline.indice_ok:
        raise RuntimeError(pipeline.erro_indice or "índice indisponível")

    estagios: dict[str, list[float]] = {}
    totais: list[float] = []
    empacotamento: list[float] = []
    caracteres: list[int] = []
    cold_ms = None
    rss_pico = _rss_kib()
    inicio_carga = time.perf_counter()

    for volta in range(repeticoes):
        for pergunta in perguntas:
            trace = RetrievalTrace()
            t0 = time.perf_counter()
            hits = pipeline.recuperar(pergunta, trace=trace)
            t1 = time.perf_counter()
            contexto, _ = pipeline._empacotar(pergunta, hits, trace=trace)
            t2 = time.perf_counter()
            total = (t2 - t0) * 1000
            if volta == 0 and cold_ms is None:
                cold_ms = total
            totais.append(total)
            empacotamento.append((t2 - t1) * 1000)
            caracteres.append(len(contexto))
            for nome, valor in trace.tempos_ms.items():
                estagios.setdefault(nome, []).append(valor)
            rss_pico = max(rss_pico, _rss_kib())

    elapsed_s = time.perf_counter() - inicio_carga
    retriever = getattr(pipeline, "_retriever", None)
    if retriever is not None and hasattr(retriever, "fechar"):
        retriever.fechar()
    return {
        "complete": True,
        "perguntas": len(perguntas) * repeticoes,
        "init_s": round(init_s, 3),
        "elapsed_s": round(elapsed_s, 3),
        "cold_ms": round(cold_ms, 3) if cold_ms is not None else None,
        "total_ms": totais,
        "empacotamento_ms": empacotamento,
        "estagios_ms": estagios,
        "contexto_chars": caracteres,
        "rss_kib_inicio": _rss_kib(),
        "rss_kib_pico": rss_pico,
    }


def _somar_estagios(workers: list[dict]) -> dict[str, dict]:
    nomes = sorted({nome for w in workers for nome in w["estagios_ms"]})
    return {nome: _percentis([v for w in workers
                              for v in w["estagios_ms"].get(nome, [])])
            for nome in nomes}


def resumir(workers: list[dict]) -> dict:
    totais = [v for w in workers for v in w["total_ms"]]
    quentes = [v for w in workers for v in w["total_ms"][1:]]
    empacotamento = [v for w in workers for v in w["empacotamento_ms"]]
    chars = [v for w in workers for v in w["contexto_chars"]]
    queries = sum(w["perguntas"] for w in workers)
    parede = max((w["elapsed_s"] for w in workers), default=0.0)
    cold_percentis = _percentis([w["cold_ms"] for w in workers
                                 if w["cold_ms"] is not None])
    quentes_percentis = _percentis(quentes)
    soma_rss = sum(w["rss_kib_pico"] for w in workers)
    return {
        "workers": len(workers),
        "amostras_por_worker": workers,
        "queries": queries,
        "parede_s": round(parede, 3),
        "throughput_qps": round(queries / parede, 3) if parede else 0.0,
        "janela_throughput": "máximo do tempo de execução dos workers; inclui primeira consulta",
        "init_s": round(sum(w["init_s"] for w in workers), 3),
        "cold_ms": cold_percentis,
        "warmup_ms": cold_percentis,
        "total_ms": _percentis(totais),
        "total_quente_ms": quentes_percentis,
        "steady_state": quentes_percentis,
        "empacotamento_ms": _percentis(empacotamento),
        "estagios_ms": _somar_estagios(workers),
        "contexto_chars": _percentis([float(c) for c in chars]),
        "rss_kib_soma_pico": soma_rss,
        "memory_profile": {
            "rss_kib_soma_pico": soma_rss,
            "rss_kib_medio_pico": round(soma_rss / len(workers), 1) if workers else 0.0,
        },
    }


def _executar_worker(db: Path, gabarito: Path, cache_dir: Path | None,
                     repeticoes: int, limite: int | None, saida: Path) -> None:
    dados = medir_worker(db, gabarito, cache_dir, repeticoes, limite)
    _gravar(saida, dados)


def _benchmark_concorrencia(db: Path, gabarito: Path, cache_dir: Path | None,
                            repeticoes: int, limite: int | None,
                            niveis: list[int], diretorio: Path) -> dict:
    resultado = {}
    for nivel in niveis:
        caminhos = [diretorio / f"worker-{nivel}-{i}.json" for i in range(nivel)]
        processos = [
            subprocess.Popen([
                sys.executable, str(Path(__file__).resolve()),
                "--worker", "--db", str(db), "--gabarito", str(gabarito),
                "--repeticoes", str(repeticoes), "--saida", str(caminho),
                *(["--limite", str(limite)] if limite else []),
                *(["--cache", str(cache_dir)] if cache_dir else []),
            ], env=os.environ.copy())
            for caminho in caminhos
        ]
        inicio = time.perf_counter()
        codigos = [p.wait() for p in processos]
        parede = time.perf_counter() - inicio
        if any(codigo != 0 for codigo in codigos):
            raise RuntimeError(f"worker falhou no nível {nivel}: {codigos}")
        workers = [json.loads(c.read_text(encoding="utf-8"))
                   for c in caminhos]
        resumo = resumir(workers)
        resumo["parede_s"] = round(parede, 3)
        resumo["janela_throughput"] = "tempo de subprocessos incluindo inicialização e todas as consultas"
        resumo["throughput_qps"] = round(
            sum(w["perguntas"] for w in workers) / parede, 3) if parede else 0.0
        resultado[str(nivel)] = resumo
    return resultado


def _medir_llm(pipeline, timeout: float = 3.0) -> dict:
    try:
        if not pipeline.llm.disponivel(timeout=timeout):
            return {"disponivel": False, "motivo": "LLM não respondeu"}
    except Exception as exc:  # noqa: BLE001 - benchmark não derruba o relatório
        return {"disponivel": False, "motivo": type(exc).__name__}
    mensagens = [{"role": "user", "content": "Responda apenas: ok"}]
    inicio = time.perf_counter()
    primeiro = None
    partes = []
    for pedaco in pipeline.llm.chat_stream(mensagens, max_tokens=32):
        if primeiro is None:
            primeiro = time.perf_counter() - inicio
        partes.append(pedaco)
    total = time.perf_counter() - inicio
    return {
        "disponivel": True,
        "ttft_ms": round((primeiro or total) * 1000, 3),
        "total_ms": round(total * 1000, 3),
        "chars": len("".join(partes)),
    }


def run(db: Path, gabarito: Path, cache_dir: Path | None, repeticoes: int,
        limite: int | None, niveis: list[int], saida: Path | None) -> dict:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="epidemai-bench-") as diretorio:
        concorrencia = _benchmark_concorrencia(
            db, gabarito, cache_dir, repeticoes, limite, niveis,
            Path(diretorio))

    pipeline = _nova_pipeline(db, cache_dir)
    llm = _medir_llm(pipeline)
    retriever = getattr(pipeline, "_retriever", None)
    if retriever is not None and hasattr(retriever, "fechar"):
        retriever.fechar()

    commit, sujo = _estado_git()
    resultado = {
        "complete": True,
        "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "commit": commit,
        "worktree_dirty": sujo,
        "ambiente": _metadados_ambiente(db, gabarito),
        "repeticoes": repeticoes,
        "perguntas_por_worker": len(_carregar_perguntas(gabarito, limite)),
        "cpu_affinity": (sorted(os.sched_getaffinity(0))
                         if hasattr(os, "sched_getaffinity") else []),
        "concorrencia": concorrencia,
        "llm": llm,
        "aviso": ("Tempos de geração/TTFT só existem com o LLM no ar; "
                  "os demais medem recuperação e empacotamento reais."),
    }

    print("=" * 72)
    print("BENCHMARK POR ESTÁGIO")
    print("=" * 72)
    for nivel, resumo in concorrencia.items():
        print(f"  concorrência {nivel}: {resumo['throughput_qps']:.2f} q/s | "
              f"total quente p50 {resumo['total_quente_ms']['p50']:.0f} ms | "
              f"p95 {resumo['total_quente_ms']['p95']:.0f} ms | "
              f"RSS pico {resumo['rss_kib_soma_pico'] / 1024:.0f} MiB")
        for estagio, valor in sorted(resumo["estagios_ms"].items()):
            print(f"    {estagio:<12} p50 {valor['p50']:8.1f} ms | "
                  f"p95 {valor['p95']:8.1f} ms")
    print(f"  LLM: {llm}")

    if saida is not None:
        _gravar(saida, resultado)
    return resultado


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=RAIZ / "data" / "epidemai.db")
    ap.add_argument("--gabarito", type=Path,
                    default=RAIZ / "data" / "perguntas_dominio_v2.json")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--repeticoes", type=int, default=1)
    ap.add_argument("--limite", type=int)
    ap.add_argument("--concorrencia", default="1,2,4")
    ap.add_argument("--saida", type=Path,
                    default=RAIZ / "data" / "sweep" / "benchmark_estagios.json")
    ap.add_argument("--worker", action="store_true")
    args = ap.parse_args()
    if args.worker:
        _executar_worker(args.db, args.gabarito, args.cache,
                         args.repeticoes, args.limite, args.saida)
        return
    niveis = sorted({int(n) for n in args.concorrencia.split(",") if n.strip()})
    if not niveis or min(niveis) < 1:
        raise SystemExit("--concorrencia deve conter inteiros >= 1")
    run(args.db, args.gabarito, args.cache, args.repeticoes, args.limite,
        niveis, args.saida)


if __name__ == "__main__":
    main()
