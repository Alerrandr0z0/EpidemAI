"""Comparacao pareada D3 no dev de aprendizagem (40 pedidos).

Executada somente apos os dois runs. Nao seleciona época, nao ajusta limiares
e nao consulta holdout/reserva. Os gates sao os do pre-registro D3.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
PASTA = BASE / "auditoria/retomada_objetiva"
SCRATCH = Path.home() / ".local/state/epidemai/e41-d3-par1"
CLASSES = ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental")


def carregar_pred(caminho: Path) -> dict[str, dict]:
    linhas = [json.loads(l) for l in caminho.read_text().splitlines() if l.strip()]
    por_id = {r["id"]: r for r in linhas}
    if len(por_id) != len(linhas) or len(linhas) != 40:
        raise ValueError("predicoes invalidas ou duplicadas")
    return por_id


def carregar_ouro() -> dict[str, list[str]]:
    manifesto = json.loads((PASTA / "dev_aprendizagem/manifesto.json").read_text())
    ids = set(manifesto["ids"])
    registros = [json.loads(l) for l in (BASE / "cache_dev_interno.jsonl").read_text().splitlines() if l.strip()]
    por_id: dict[str, list[str]] = {}
    for r in registros:
        uid = r["anotacao"]["id"]
        if uid in ids and uid not in por_id:
            por_id[uid] = [c["decisao"] for c in sorted(r["anotacao"]["componentes"], key=lambda c: c["id"])]
    if set(por_id) != ids:
        raise ValueError("ouro incompleto")
    return por_id


def metricas(pred: dict[str, dict], ouro: dict[str, list[str]]) -> dict:
    if set(pred) != set(ouro):
        raise ValueError("IDs de predicao e ouro divergentes")
    cadeias = sum(bool(r["cadeia_exata"]) for r in pred.values())
    recalls = {}
    for classe in CLASSES:
        tp = fn = 0
        for uid, ds in ouro.items():
            previstos = [c["decisao"] for c in sorted(pred[uid]["componentes_pred"], key=lambda c: c["id"])]
            for i, d in enumerate(ds):
                if d == classe:
                    if i < len(previstos) and previstos[i] == classe:
                        tp += 1
                    else:
                        fn += 1
        recalls[classe] = {"tp": tp, "fn": fn, "recall": tp / (tp + fn) if tp + fn else None}
    aceitos = [r for r in pred.values() if not r["absteve"]]
    estrito = sum(bool(r["cadeia_exata"]) is False or r["execucoes_indevidas_op"] > 0 for r in aceitos)
    return {
        "n": len(pred),
        "cadeia_exata": cadeias,
        "cadeia_taxa": cadeias / len(pred),
        "recalls": recalls,
        "cobertura": len(aceitos) / len(pred),
        "erro_estrito_aceitos": estrito,
        "risco_estrito": estrito / len(aceitos) if aceitos else None,
    }


def main() -> int:
    ouro = carregar_ouro()
    controle = carregar_pred(SCRATCH / "controle/predicoes_dev_aprendizagem.jsonl")
    candidata = carregar_pred(SCRATCH / "candidata/predicoes_dev_aprendizagem.jsonl")
    a, b = metricas(controle, ouro), metricas(candidata, ouro)
    ganho_cadeia = (b["cadeia_taxa"] - a["cadeia_taxa"]) * 100
    ganho_nr = (b["recalls"]["nao_respondível"]["recall"] - a["recalls"]["nao_respondível"]["recall"]) * 100
    resultados = {
        "controle": a,
        "candidata": b,
        "delta_cadeia_pp": round(ganho_cadeia, 3),
        "delta_nr_recall_pp": round(ganho_nr, 3),
        "gates": {
            "cadeia_ge_5pp": ganho_cadeia >= 5.0,
            "nr_recall_ge_10pp": ganho_nr >= 10.0,
        },
    }
    out = PASTA / "d3/comparacao_par1.json"
    out.write_text(json.dumps(resultados, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("cadeia controle/candidata:", a["cadeia_exata"], b["cadeia_exata"], "delta pp", round(ganho_cadeia, 3))
    print("NR recall controle/candidata:", round(a["recalls"]["nao_respondível"]["recall"], 4),
          round(b["recalls"]["nao_respondível"]["recall"], 4), "delta pp", round(ganho_nr, 3))
    print("gates:", resultados["gates"])

    # Controle negativo: uma alteração em uma predição deve mudar o ganho.
    copia = dict(candidata)
    uid = next(iter(copia))
    item = dict(copia[uid])
    item["cadeia_exata"] = not item["cadeia_exata"]
    copia[uid] = item
    ganho_alterado = (metricas(copia, ouro)["cadeia_taxa"] - a["cadeia_taxa"]) * 100
    assert abs(ganho_alterado - ganho_cadeia) > 1e-9, "comparacao insensivel a mudanca"
    print("controle negativo: comparacao sensivel a alteracao de um item")
    return 0


if __name__ == "__main__":
    sys.exit(main())
