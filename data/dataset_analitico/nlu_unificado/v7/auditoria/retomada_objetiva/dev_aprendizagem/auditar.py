"""Auditoria do papel experimental isolado, com controles negativos."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
PASTA = Path(__file__).resolve().parent
CLASSES = {"executar", "clarificar", "fora_escopo", "nao_respondível", "documental"}


def carregar(nome: str) -> tuple[list[dict], str]:
    bruto = (BASE / nome).read_bytes()
    return [json.loads(l) for l in bruto.decode().splitlines() if l.strip()], hashlib.sha256(bruto).hexdigest()


def verificar(manifesto: dict, dev: list[dict], treino: list[dict], hash_dev: str, hash_treino: str) -> list[str]:
    erros: list[str] = []
    if manifesto["hash_dev_sha256"] != hash_dev:
        erros.append("hash_dev_divergente")
    if manifesto["hash_treino_sha256"] != hash_treino:
        erros.append("hash_treino_divergente")
    ids = manifesto["ids"]
    if len(ids) != 40 or len(set(ids)) != 40:
        erros.append("ids_invalidos")
    por_id: dict[str, dict] = {}
    for r in dev:
        por_id.setdefault(r["anotacao"]["id"], r)
    if not set(ids) <= set(por_id):
        erros.append("id_fora_do_dev")
        return sorted(set(erros))
    ordem = sorted(
        por_id,
        key=lambda i: (hashlib.sha256(f"{manifesto['semente']}|{i}".encode()).hexdigest(), i),
    )
    if ids != ordem[:40]:
        erros.append("selecao_nao_reproduzida")
    selecionados = [por_id[i] for i in ids]
    dec = Counter(d for r in selecionados for d in {c["decisao"] for c in r["anotacao"]["componentes"]})
    if not CLASSES <= set(dec) or any(dec[c] < 5 for c in CLASSES):
        erros.append("cobertura_de_decisoes_insuficiente")
    if sum(1 for r in selecionados if len({c["decisao"] for c in r["anotacao"]["componentes"]}) > 1) < 10:
        erros.append("pedidos_compostos_insuficientes")
    fam_dev = {r["anotacao"]["familia_id"] for r in selecionados}
    fam_treino = {r["anotacao"]["familia_id"] for r in treino}
    if fam_dev & fam_treino:
        erros.append("familia_comum_com_treino")
    if len(por_id) - len(ids) != 110:
        erros.append("restante_para_epoca_diferente_de_110")
    desenho = json.loads((BASE / "desenho_experimental.json").read_bytes())
    if desenho["selecao"]["epoca"] != "dev_interno_menos_dev_aprendizagem":
        erros.append("regra_de_epoca_nao_aplicada")
    if desenho["selecao"]["limiares"] != "dev_calibracao_somente":
        erros.append("regra_de_limiares_alterada")
    if "dev_aprendizagem" in desenho["particoes_planejadas"]:
        erros.append("papel_vazou_para_desenho_canonico")
    if manifesto["status"] != "experimental_isolado_nao_canonico":
        erros.append("status_invalido")
    return sorted(set(erros))


def main() -> None:
    manifesto = json.loads((PASTA / "manifesto.json").read_bytes())
    dev, hash_dev = carregar("cache_dev_interno.jsonl")
    treino, hash_treino = carregar("cache_treino.jsonl")
    erros = verificar(manifesto, dev, treino, hash_dev, hash_treino)
    print("verificação:", "PASSOU" if not erros else "FALHOU", erros)
    assert not erros, erros

    # Controles negativos: o auditor precisa detectar cada violação injetada.
    controles = []
    copia = dict(manifesto)
    copia["ids"] = list(manifesto["ids"][:-1]) + [manifesto["ids"][0]]
    controles.append(("id_duplicado", verificar(copia, dev, treino, hash_dev, hash_treino), "ids_invalidos"))
    copia = dict(manifesto)
    copia["semente"] = "semente-errada"
    controles.append(("semente_errada", verificar(copia, dev, treino, hash_dev, hash_treino), "selecao_nao_reproduzida"))
    copia = dict(manifesto)
    copia["ids"] = [r["blueprint_id"] for r in treino[:40]]
    controles.append(("ids_de_treino", verificar(copia, dev, treino, hash_dev, hash_treino), "id_fora_do_dev"))
    copia = dict(manifesto)
    copia["hash_dev_sha256"] = "0" * 64
    controles.append(("hash_divergente", verificar(copia, dev, treino, hash_dev, hash_treino), "hash_dev_divergente"))
    for nome, obtidos, esperado in controles:
        assert esperado in obtidos, (nome, obtidos)
    print("controles negativos:", len(controles), "/", len(controles), "detectados")


if __name__ == "__main__":
    main()
