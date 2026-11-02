"""Comparação AB/BA e gate original, sem publicar artefatos em produção."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from experiments.avaliar import _gravar_json_atomico


def comparar(controles: list[dict], candidatos: list[dict]) -> dict:
    resultado = {"status": "inconclusive", "motivos": [], "contexto_perdas": []}
    todos = controles + candidatos
    if len(controles) != 2 or len(candidatos) != 2 or any(not r.get("complete") for r in todos):
        resultado["motivos"].append("execuções ausentes ou incompletas")
        return resultado
    campos = ("indice", "configuracao", "cpu_affinity", "batch_size", "gabarito_sha256",
              "threads", "model_revision", "versoes", "commit", "dirty")
    if any(any(r.get(k) != todos[0].get(k) for r in todos[1:]) for k in campos):
        resultado["motivos"].append("configuração ou identidade divergente")
        return resultado
    try:
        casos = [{p["pergunta"]: p for p in r["perguntas"]} for r in todos]
        if any(len(c) != len(r["perguntas"]) for c, r in zip(casos, todos)):
            raise ValueError("perguntas duplicadas")
        if not casos[0] or any(set(c) != set(casos[0]) for c in casos[1:]):
            raise ValueError("casos divergentes")
        if any(any(c[q]["gabarito"] != casos[0][q]["gabarito"] for q in casos[0]) for c in casos[1:]):
            raise ValueError("gabaritos divergentes")
        motivos = []
        for k in (3, 5):
            for q, base in casos[0].items():
                gold = set(base["gabarito"])
                if any(gold & set(c[q]["recuperados"][:k]) for c in casos[:2]) and any(
                    not gold.intersection(c[q]["recuperados"][:k]) for c in casos[2:]
                ):
                    motivos.append(f"perda @{k}: {q}")
        for metric in ("p50", "p95"):
            if min(r["latencia_ms"][metric] for r in candidatos) > max(r["latencia_ms"][metric] for r in controles):
                motivos.append(f"piora consistente {metric}")
        delta = (statistics.median(r["rss_kib"]["aquecido"] for r in candidatos)
                 - statistics.median(r["rss_kib"]["aquecido"] for r in controles)) * 1024
        if delta >= 500_000_000:
            motivos.append("RSS adicional >= 500 MB")
        resultado["rss_delta_bytes"] = delta
        resultado["contexto_perdas"] = [q for q in casos[0] if
            any(set(c[q]["gabarito"]) & set(c[q]["contexto"]) for c in casos[:2]) and
            any(not set(c[q]["gabarito"]).intersection(c[q]["contexto"]) for c in casos[2:])]
        resultado["motivos"] = motivos
        resultado["status"] = "fail" if motivos else "pass"
    except (KeyError, TypeError, ValueError) as exc:
        resultado["motivos"].append(f"dados inválidos: {exc}")
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("db", "gabarito", "assinaturas", "artefato", "cache", "saida"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--variante", required=True)
    args = parser.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)
    runs = {"pytorch-fp32": [], args.variante: []}
    env = os.environ.copy()
    src_dir = str(Path("src").resolve())
    current_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}:{current_pp}" if current_pp else src_dir
    for i, variant in enumerate(("pytorch-fp32", args.variante, args.variante, "pytorch-fp32")):
        out = args.saida / f"{i}-{variant}.json"
        cmd = [sys.executable, "-m", "experiments.avaliar_backends_worker"]
        for key in ("db", "gabarito", "assinaturas", "artefato", "cache"):
            cmd.extend(["--" + key, str(getattr(args, key))])
        cmd.extend(["--variante", variant, "--saida", str(out)])
        subprocess.run(cmd, check=True, env=env)
        runs[variant].append(json.loads(out.read_text(encoding="utf-8")))
    _gravar_json_atomico(args.saida / "comparacao.json", {
        "control": "pytorch-fp32", "candidate": args.variante,
        "gate": comparar(runs["pytorch-fp32"], runs[args.variante]), "runs": runs})


if __name__ == "__main__":
    main()
