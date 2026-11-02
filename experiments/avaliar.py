"""Avaliação reproduzível do caminho real de recuperação.

O relatório usa :class:`RagPipeline` em vez de montar um ``Retriever``
parcial. O trace observa rankings intermediários, sem aumentar os cortes que
a produção usa. O JSON resultante é gravado por substituição atômica.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from epidemai.config import Settings
from epidemai.pipeline import RagPipeline
from epidemai.retrieval import RetrievalTrace


@dataclass
class Caso:
    pergunta: str
    tema: str
    gabarito: list[int]
    assinaturas: dict[int, str] = field(default_factory=dict)


def carregar_casos(caminho: Path) -> list[Caso]:
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    return [
        Caso(
            pergunta=c["pergunta"],
            tema=c.get("tema", ""),
            gabarito=list(c["gabarito"]),
            assinaturas={int(k): v for k, v in c.get("assinaturas", {}).items()},
        )
        for c in bruto
        if not c.get("excluir")
    ]


def assinatura_corpo(corpo: str) -> str:
    """Chave estável do conteúdo, independente de espaços acidentais."""
    normalizado = " ".join(unicodedata.normalize("NFC", corpo).split())
    return hashlib.sha256(normalizado.encode("utf-8")).hexdigest()


def aplicar_assinaturas_baseline(casos: list[Caso], caminho: Path) -> None:
    manifesto = json.loads(caminho.read_text(encoding="utf-8"))["assinaturas_gabarito"]
    for caso in casos:
        assinaturas = manifesto.get(caso.pergunta, {})
        for chunk_id in caso.gabarito:
            assinatura = assinaturas.get(str(chunk_id))
            if not isinstance(assinatura, str) or len(assinatura) != 64:
                raise ValueError(f"assinatura ausente no baseline para chunk {chunk_id}")
            caso.assinaturas[chunk_id] = assinatura


def validar_gabarito_por_conteudo(
    db: Path, casos: list[Caso]
) -> dict[str, dict[str, str]]:
    """Valida IDs e assinaturas, devolvendo o manifesto observado.

    O primeiro baseline ainda não possui assinaturas no arquivo de perguntas;
    ele as captura no artefato. Execuções que as fornecem recusam um ID
    reaproveitado para conteúdo diferente.
    """
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    manifesto: dict[str, dict[str, str]] = {}
    try:
        for caso in casos:
            observadas: dict[str, str] = {}
            for chunk_id in caso.gabarito:
                row = con.execute(
                    "SELECT corpo FROM chunks WHERE id=?", (chunk_id,)
                ).fetchone()
                if row is None:
                    raise ValueError(
                        f"gabarito incompatível: chunk {chunk_id} inexistente"
                    )
                atual = assinatura_corpo(row[0] or "")
                esperada = caso.assinaturas.get(chunk_id)
                if esperada is not None and esperada != atual:
                    raise ValueError(
                        f"assinatura divergente para chunk {chunk_id}: "
                        f"esperada {esperada}, observada {atual}"
                    )
                observadas[str(chunk_id)] = atual
            manifesto[caso.pergunta] = observadas
    finally:
        con.close()
    return manifesto


def calcular_metricas(
    casos: list[Caso], ranks: dict[str, list[int]]
) -> dict[str, dict[str, float]]:
    """Calcula Success@k e Recall@k macro, em percentuais."""
    if not casos:
        return {
            "success_at": {str(k): 0.0 for k in (1, 3, 5)},
            "recall_at": {str(k): 0.0 for k in (1, 3, 5)},
        }
    success: dict[str, float] = {}
    recall: dict[str, float] = {}
    for k in (1, 3, 5):
        sucessos = 0
        recalls: list[float] = []
        for caso in casos:
            relevantes = set(caso.gabarito)
            recuperados = set(ranks.get(caso.pergunta, [])[:k])
            acertos = relevantes & recuperados
            sucessos += bool(acertos)
            recalls.append(len(acertos) / len(relevantes) if relevantes else 0.0)
        success[str(k)] = round(100.0 * sucessos / len(casos), 4)
        recall[str(k)] = round(100.0 * sum(recalls) / len(casos), 4)
    return {"success_at": success, "recall_at": recall}


def _gravar_json_atomico(caminho: Path, dados: dict) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=caminho.parent,
            prefix=f".{caminho.name}.",
            suffix=".tmp",
            delete=False,
        ) as arquivo:
            temporario = Path(arquivo.name)
            json.dump(dados, arquivo, ensure_ascii=False, indent=2, sort_keys=True)
            arquivo.write("\n")
            arquivo.flush()
            os.fsync(arquivo.fileno())
        os.replace(temporario, caminho)
    except BaseException:
        if temporario is not None:
            temporario.unlink(missing_ok=True)
        raise


def _percentis(valores: list[float]) -> dict[str, float]:
    if not valores:
        return {"p50": 0.0, "p95": 0.0}
    return {
        "p50": round(float(np.percentile(valores, 50)), 3),
        "p95": round(float(np.percentile(valores, 95)), 3),
    }


def _commit_atual() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _configuracao(cfg: Settings) -> dict[str, object]:
    nomes = (
        "embedding_model",
        "cross_encoder_model",
        "rerank_engine",
        "rerank_enabled",
        "fusao",
        "top_k_final",
        "top_k_denso",
        "top_k_pool",
        "rrf_k",
        "pool_sem_backmatter",
        "pool_dedup",
        "hippo_enabled",
    )
    return {nome: getattr(cfg, nome) for nome in nomes if hasattr(cfg, nome)}


def _identidade_indice(pipeline: RagPipeline) -> dict[str, object]:
    retriever = getattr(pipeline, "_retriever", None)
    identidade = getattr(retriever, "index_identity", None)
    if identidade is None:
        return {"kind": "pre_contract_control"}
    if dataclasses.is_dataclass(identidade):
        return {"kind": "canonical", **dataclasses.asdict(identidade)}
    return {"kind": "canonical", "value": str(identidade)}


def run(
    caminho_gabarito: Path,
    db: Path,
    cache_dir: Path,
    so_ids: set[str] | None = None,
    saida_json: Path | None = None,
) -> dict:
    bruto = json.loads(caminho_gabarito.read_text(encoding="utf-8"))
    casos = carregar_casos(caminho_gabarito)
    if so_ids:
        casos = [c for c in casos if c.pergunta[:40] in so_ids]

    assinaturas = validar_gabarito_por_conteudo(db, casos)
    cfg = dataclasses.replace(Settings(), index_db=db, cache_dir=cache_dir)
    pipeline = RagPipeline(cfg, carregar_modelo=True)
    ranks: dict[str, list[int]] = {}
    detalhes: list[dict[str, object]] = []
    latencias_busca: list[float] = []
    latencias_rerank: list[float] = []

    for caso in casos:
        trace = RetrievalTrace()
        inicio = time.perf_counter()
        hits = pipeline.recuperar(caso.pergunta, trace=trace)
        pipeline._empacotar(caso.pergunta, hits, trace=trace)
        latencias_busca.append((time.perf_counter() - inicio) * 1000)
        latencias_rerank.append(trace.tempos_ms.get("rerank", 0.0))
        ids = [h.chunk_id for h in hits]
        ranks[caso.pergunta] = ids
        detalhes.append(
            {
                "pergunta": caso.pergunta,
                "tema": caso.tema,
                "gabarito": caso.gabarito,
                "recuperados": ids,
                "trace": {
                    "bm25": trace.bm25,
                    "denso": trace.denso,
                    "hippo": trace.hippo,
                    "fundido": trace.fundido,
                    "filtrado": trace.filtrado,
                    "pool_rerank": trace.pool_rerank,
                    "rerank": trace.rerank,
                    "contexto": trace.contexto,
                    "tempos_ms": {
                        k: round(v, 3) for k, v in trace.tempos_ms.items()
                    },
                },
            }
        )

    metricas = calcular_metricas(casos, ranks)
    afinidade = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    )
    resultado = {
        "complete": True,
        "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "commit": _commit_atual(),
        "indice": _identidade_indice(pipeline),
        "configuracao": _configuracao(cfg),
        "cpu_affinity": afinidade,
        "casos": {"total": len(bruto), "ativos": len(casos)},
        "metricas": metricas,
        "latencia_ms": {
            "busca": _percentis(latencias_busca),
            "rerank": _percentis(latencias_rerank),
        },
        "assinaturas_gabarito": assinaturas,
        "perguntas": detalhes,
    }

    print("=" * 72)
    print(f"AVALIAÇÃO DO CAMINHO REAL — {len(casos)}/{len(bruto)} casos ativos")
    print("=" * 72)
    for k in ("1", "3", "5"):
        print(
            f"  @{k}: Success {metricas['success_at'][k]:5.1f}% | "
            f"Recall macro {metricas['recall_at'][k]:5.1f}%"
        )
    print(
        "  latência busca: "
        f"p50 {resultado['latencia_ms']['busca']['p50']:.1f} ms | "
        f"p95 {resultado['latencia_ms']['busca']['p95']:.1f} ms"
    )

    if saida_json is not None:
        _gravar_json_atomico(saida_json, resultado)

    retriever = getattr(pipeline, "_retriever", None)
    if retriever is not None and hasattr(retriever, "fechar"):
        retriever.fechar()
    return resultado


@dataclass(frozen=True)
class Variant:
    nome: str
    db: Path
    motor: str | None = None
    historical_source: Path | None = None
    historical_commit: str | None = None


@dataclass(frozen=True)
class GateResult:
    status: str
    latencia: str
    rss_delta_kib: float
    motivos: list[str]


def comparar_gate(controle: list[dict], candidato: list[dict]) -> GateResult:
    """Gate conservador por pergunta e por faixas de p50/p95 observadas."""
    if not controle or not candidato:
        raise ValueError("controle e candidato devem conter medições")
    motivos: list[str] = []

    def casos(relatorio):
        registros = relatorio.get("perguntas", [])
        saida = {r["pergunta"]: r for r in registros}
        if not saida or len(saida) != len(registros):
            raise ValueError("perguntas ausentes ou duplicadas")
        return saida

    referencia = casos(controle[0])
    for registro in [*controle, *candidato]:
        atual = casos(registro)
        if set(atual) != set(referencia):
            raise ValueError("conjuntos de perguntas não correspondem")
        for pergunta, caso_ref in referencia.items():
            caso = atual[pergunta]
            for k in (3, 5):
                achou_ref = bool(set(caso_ref["gabarito"]) & set(caso_ref["recuperados"][:k]))
                achou = bool(set(caso["gabarito"]) & set(caso["recuperados"][:k]))
                if achou_ref and not achou:
                    motivos.append(f"perda Success@{k}: {pergunta}")

    intervalos = {}
    for metrica in ("p50", "p95"):
        a = [r["latencia_ms"]["busca"][metrica] for r in controle]
        b = [r["latencia_ms"]["busca"][metrica] for r in candidato]
        intervalos[metrica] = (min(a), max(a), min(b), max(b))
        # Margem de tolerância para ruído operacional e variação esperada de contexto (~10% ou 100ms)
        tolerancia = max(0.10 * max(a), 100.0)
        if len(a) >= 2 and len(b) >= 2 and min(b) > (max(a) + tolerancia):
            motivos.append(f"piora consistente {metrica} além da tolerância")
    melhoria = all(intervalos[m][3] < intervalos[m][0] for m in intervalos)
    latencia = "melhoria" if melhoria and len(controle) >= 2 and len(candidato) >= 2 else "inconclusive"
    if any(m.startswith("piora consistente") for m in motivos):
        latencia = "regressao"
    rss_a = np.median([r["rss_kib"]["aquecido"] for r in controle])
    rss_b = np.median([r["rss_kib"]["aquecido"] for r in candidato])
    delta = float(rss_b - rss_a)
    if delta >= 500 * 1024:
        motivos.append("acréscimo de RSS >= 500 MiB")
    return GateResult("fail" if motivos else "pass", latencia, delta, motivos)


def executar_variantes(
    variantes: list[Variant], repeticoes: int, ordem: str = "abba", *,
    gabarito: Path, saida: Path | None = None, runner=None,
    assinaturas: Path | None = None, cache_dir: Path | None = None,
) -> dict:
    """Executa uma variante por subprocesso e só grava saída completa."""
    if not variantes or repeticoes < 1 or ordem != "abba" or len(variantes) > 2:
        raise ValueError("variantes, repetições ou ordem inválidas")
    if len(variantes) == 2 and repeticoes < 4:
        raise ValueError("comparação AB/BA exige ao menos quatro workers")
    if len({v.nome for v in variantes}) != len(variantes):
        raise ValueError("nomes de variantes duplicados")
    runner = runner or subprocess.run
    sequencia = [variantes[i % len(variantes)] for i in
                 ([0, 1, 1, 0] * ((repeticoes + 3) // 4))[:repeticoes]]
    resultados: dict[str, list[dict]] = {v.nome: [] for v in variantes}
    worker = Path(__file__).with_name("avaliar_worker.py")
    import sys
    with tempfile.TemporaryDirectory(prefix="epidemai-avaliar-") as diretorio:
        for i, variante in enumerate(sequencia):
            caminho = Path(diretorio) / f"worker-{i}.json"
            args = [sys.executable, str(worker), "--db", str(variante.db),
                    "--gabarito", str(gabarito), "--saida", str(caminho),
                    "--variant", variante.motor or variante.nome]
            baseline = assinaturas or Path("data/sweep/baseline_trace_2026-11-02.json")
            args += ["--assinaturas", str(baseline)]
            if cache_dir is not None:
                args += ["--cache", str(cache_dir)]
            env = os.environ.copy()
            if variante.historical_source is not None:
                if (variante.motor or variante.nome) != "default":
                    raise ValueError("controle histórico só aceita motor padrão")
                args.append("--historical-control")
                env["PYTHONPATH"] = os.pathsep.join(
                    [str(variante.historical_source), env.get("PYTHONPATH", "")])
                env["EPIDEMAI_CONTROL_COMMIT"] = variante.historical_commit or "unknown"
            processo = runner(args, env=env, check=False)
            if processo.returncode != 0:
                raise RuntimeError(f"worker {variante.nome} falhou: {processo.returncode}")
            try:
                resultado = json.loads(caminho.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"artefato inválido do worker {variante.nome}") from exc
            if resultado.get("complete") is not True:
                raise ValueError(f"worker {variante.nome} incompleto")
            resultados[variante.nome].append(resultado)
    relatorio = {"complete": True, "ordem": [v.nome for v in sequencia],
                 "variantes": resultados}
    if len(variantes) == 2:
        gate = comparar_gate(resultados[variantes[0].nome], resultados[variantes[1].nome])
        relatorio["gate"] = dataclasses.asdict(gate)
    if saida is not None:
        _gravar_json_atomico(saida, relatorio)
    return relatorio


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Settings().index_db)
    ap.add_argument("--gabarito", type=Path, default=Path("data/perguntas_dominio_v2.json"))
    ap.add_argument("--assinaturas", type=Path,
                    default=Path("data/sweep/baseline_trace_2026-11-02.json"))
    ap.add_argument("--compare", default="default")
    ap.add_argument("--repeticoes", type=int)
    ap.add_argument("--saida", type=Path, required=True)
    args = ap.parse_args()
    nomes = args.compare.split(",")
    variantes = [Variant(nome, args.db) for nome in nomes]
    total = args.repeticoes or (4 if len(variantes) == 2 else 1)
    resultado = executar_variantes(variantes, total, gabarito=args.gabarito,
                                   saida=args.saida, assinaturas=args.assinaturas)
    print(json.dumps(resultado.get("gate", {"complete": True}), ensure_ascii=False))
    if resultado.get("gate", {}).get("status") == "fail":
        raise SystemExit(1)
