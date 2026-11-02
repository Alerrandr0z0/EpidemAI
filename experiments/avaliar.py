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
