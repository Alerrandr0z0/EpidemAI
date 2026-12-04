"""Etapa 1 — seleção selada de pedidos para auditoria dirigida de supervisão.

A seleção usa apenas metadados do próprio corpus de treino. Não consulta
holdout, reserva diagnóstica, erros do s42 nem qualquer resultado de modelo.
A regra e a semente são fixas; a execução é determinística e verificável.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
CAMINHO_TREINO = RAIZ / "cache_treino.jsonl"
CAMINHO_SAIDA = Path(__file__).resolve().parent / "selecao.json"

SEMENTE = "20261201"
ALVO = 60
POR_FRONTEIRA = 12
POR_CONTROLE = 12

FRONTEIRAS = {
    "nr_documental": {"nao_respondível", "documental"},
    "fora_documental": {"fora_escopo", "documental"},
    "executar_nr": {"executar", "nao_respondível"},
    "nr_clarificar": {"nao_respondível", "clarificar"},
}
CLASSES = ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental")


def ordem_estavel(ids: list[str]) -> list[str]:
    return sorted(ids, key=lambda i: (hashlib.sha256(f"{SEMENTE}|{i}".encode()).hexdigest(), i))


def carregar() -> tuple[list[dict], str]:
    bruto = CAMINHO_TREINO.read_bytes()
    registros = [json.loads(linha) for linha in bruto.decode("utf-8").splitlines() if linha.strip()]
    return registros, hashlib.sha256(bruto).hexdigest()


def decisoes(registro: dict) -> frozenset[str]:
    return frozenset(c["decisao"] for c in registro["anotacao"]["componentes"])


def selecionar(registros: list[dict]) -> tuple[list[dict], dict]:
    por_id = {r["blueprint_id"]: r for r in registros}
    pools_fronteira: dict[str, list[str]] = defaultdict(list)
    pools_controle: dict[str, list[str]] = defaultdict(list)
    for registro in registros:
        uid = registro["blueprint_id"]
        ds = decisoes(registro)
        for nome, par in FRONTEIRAS.items():
            if par <= ds:
                pools_fronteira[nome].append(uid)
        if len(ds) == 1:
            pools_controle[next(iter(ds))].append(uid)

    escolhidos: list[str] = []
    vistos: set[str] = set()
    cobertura: dict[str, list[str]] = {}

    def adicionar(uid: str) -> None:
        if uid not in vistos:
            vistos.add(uid)
            escolhidos.append(uid)

    for nome, candidatos in pools_fronteira.items():
        tomados = ordem_estavel(candidatos)[:POR_FRONTEIRA]
        cobertura[nome] = tomados
        for uid in tomados:
            adicionar(uid)

    cotas_controle = {c: POR_CONTROLE // len(CLASSES) for c in CLASSES}
    for i, classe in enumerate(CLASSES[: POR_CONTROLE % len(CLASSES)]):
        cotas_controle[classe] += 1
    controles: dict[str, list[str]] = {}
    for classe in CLASSES:
        tomados = [u for u in ordem_estavel(pools_controle[classe])[: cotas_controle[classe]] if u not in vistos]
        controles[classe] = tomados
        for uid in tomados:
            adicionar(uid)

    # Preenchimento determinístico até 60, sem observar conteúdo além da classe.
    elegiveis = set().union(*pools_fronteira.values(), *pools_controle.values())
    for uid in ordem_estavel(sorted(elegiveis)):
        if len(escolhidos) >= ALVO:
            break
        adicionar(uid)

    detalhes = []
    for uid in escolhidos:
        registro = por_id[uid]
        ds = decisoes(registro)
        detalhes.append({
            "blueprint_id": uid,
            "decisoes": sorted(ds),
            "fronteiras": sorted(n for n, par in FRONTEIRAS.items() if par <= ds),
            "controle_classe": next(iter(ds)) if len(ds) == 1 else None,
            "familia_id": registro["anotacao"]["familia_id"],
            "raiz_id": registro["raiz_id"],
            "estilo": registro["estilo"],
            "canal": registro["canal"],
            "origem_dado": registro["origem_dado"],
            "par_minimo_id": registro["par_minimo_id"],
            "n_componentes": len(registro["anotacao"]["componentes"]),
        })

    meta = {
        "semente": SEMENTE,
        "alvo": ALVO,
        "por_fronteira": POR_FRONTEIRA,
        "por_controle": POR_CONTROLE,
        "regra": "ordem por sha256(semente|blueprint_id); 12 por fronteira; 12 controles por classe; preenchimento determinístico até 60",
        "fronteiras": {k: sorted(v) for k, v in FRONTEIRAS.items()},
        "classes": list(CLASSES),
        "controles_por_classe": {k: len(v) for k, v in controles.items()},
        "fronteiras_por_id": cobertura,
        "controles_por_id": controles,
        "total": len(escolhidos),
        "sobreposicao": {
            "itens_em_mais_de_uma_fronteira": sum(
                1 for d in detalhes if len(d["fronteiras"]) > 1
            ),
            "itens_em_fronteira_e_controle": sum(
                1 for d in detalhes if d["fronteiras"] and d["controle_classe"]
            ),
        },
        "detalhes": detalhes,
    }
    return detalhes, meta


def main() -> int:
    registros, hash_treino = carregar()
    detalhes, meta = selecionar(registros)
    meta["hash_treino_sha256"] = hash_treino
    canonico = json.dumps(meta, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    meta["selecao_sha256"] = hashlib.sha256(canonico).hexdigest()

    if len(sys.argv) > 1 and sys.argv[1] == "verificar":
        atual = json.loads(CAMINHO_SAIDA.read_text())
        assert atual["hash_treino_sha256"] == meta["hash_treino_sha256"], "treino mudou"
        assert atual["selecao_sha256"] == meta["selecao_sha256"], "seleção mudou"
        assert [d["blueprint_id"] for d in atual["detalhes"]] == [d["blueprint_id"] for d in detalhes]
        print("seleção reproduzida integralmente:", meta["selecao_sha256"])
        return 0

    assert meta["total"] == ALVO, meta["total"]
    for nome in FRONTEIRAS:
        assert sum(nome in d["fronteiras"] for d in detalhes) >= POR_FRONTEIRA, nome
    for classe in CLASSES:
        assert any(d["controle_classe"] == classe for d in detalhes), classe
    CAMINHO_SAIDA.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("seleção selada:", meta["total"], "itens; sha256", meta["selecao_sha256"])
    print("por fronteira:", {n: sum(n in d["fronteiras"] for d in detalhes) for n in FRONTEIRAS})
    print("controles:", meta["controles_por_classe"])
    print("sobreposição:", meta["sobreposicao"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
