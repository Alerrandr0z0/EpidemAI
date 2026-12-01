"""Etapa 1 — auditoria dirigida da amostra selada.

Executa verificações determinísticas sobre as 60 anotações selecionadas.
Não consulta modelos, juízes, holdout ou reserva diagnóstica. Itens sinalizados
são candidatos a revisão manual: uma falha de checagem não prova erro de rótulo.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
SELECAO = Path(__file__).resolve().parent / "selecao.json"
SAIDA = Path(__file__).resolve().parent / "resultado.json"
DECISOES_VALIDAS = {"executar", "clarificar", "fora_escopo", "nao_respondível", "documental"}
CONECTIVOS = (
    " e ", " e,", ";", " ademais", " também", " além", " mas", " enquanto",
    " juntamente", " ainda", " outrossim", " por fim", " depois", " além disso",
    " em seguida", " cruzando", " considerando", " agora", " por outro lado",
)


def nfc(texto: str) -> str:
    return unicodedata.normalize("NFC", texto)


def carregar() -> tuple[dict, dict[str, dict]]:
    selecao = json.loads(SELECAO.read_text())
    registros = {
        r["blueprint_id"]: r
        for l in (BASE / "cache_treino.jsonl").read_text().splitlines()
        if l.strip() for r in [json.loads(l)]
    }
    return selecao, registros


def checar(registro: dict) -> dict:
    anot = registro["anotacao"]
    pergunta = nfc(anot["entrada"]["pergunta"])
    comps = anot["componentes"]
    cenario = [p.strip() for p in registro["cenario_canonico_id"].split("+")]
    falhas: list[str] = []
    avisos: list[str] = []

    for i, c in enumerate(comps):
        trecho = c["trecho"]
        inicio, fim = trecho["inicio"], trecho["fim"]
        if not (0 <= inicio < fim <= len(pergunta)):
            falhas.append(f"{c['id']}:offsets_fora_limite")
        elif nfc(pergunta[inicio:fim]) != nfc(trecho["texto"]):
            falhas.append(f"{c['id']}:trecho_divergente")
        if c["decisao"] not in DECISOES_VALIDAS:
            falhas.append(f"{c['id']}:decisao_invalida")

    # A ordem da lista de componentes é a ordem de discurso, que pode ser
    # reversa em relação à ordem textual. Exigir crescente aqui geraria falso
    # positivo; verificar apenas sobreposição dos intervalos ordenados.
    intervalos = sorted((c["trecho"]["inicio"], c["trecho"]["fim"]) for c in comps)
    if any(a[1] > b[0] for a, b in zip(intervalos, intervalos[1:])):
        falhas.append("spans_sobrepostos")

    ids = {c["id"] for c in comps}
    if len(ids) != len(comps):
        falhas.append("ids_duplicados")
    for c in comps:
        for dep in c["depende_de"]:
            if dep not in ids or dep == c["id"]:
                falhas.append(f"{c['id']}:dependencia_invalida")
    # detecção de ciclo
    grafo = {c["id"]: list(c["depende_de"]) for c in comps}
    visitado: set[str] = set()
    em_pilha: set[str] = set()

    def visitar(no: str) -> None:
        if no in em_pilha:
            falhas.append("ciclo_de_dependencias")
            return
        if no in visitado:
            return
        em_pilha.add(no)
        for dep in grafo.get(no, []):
            visitar(dep)
        em_pilha.discard(no)
        visitado.add(no)

    for no in grafo:
        visitar(no)

    if len(cenario) != len(comps):
        falhas.append("cenario_partes_diferem_componentes")

    decisoes = {c["decisao"] for c in comps}
    tem_doc = "documental" in decisoes
    if bool(registro["evidencias_citadas"]) != tem_doc:
        falhas.append("evidencia_inconsistente")

    marcas = re.findall(r"\[\[c(\d+)\|", registro["pergunta_marcada"])
    if sorted(int(m) for m in marcas) != sorted(int(c["id"][1:]) for c in comps):
        avisos.append("marcacao_nao_casada")

    # As fatias do cenario_canonico_id seguem a ordem textual, não a ordem
    # de discurso da lista de componentes.
    por_texto = sorted(comps, key=lambda c: c["trecho"]["inicio"])
    for i, c in enumerate(por_texto):
        parte = cenario[i] if i < len(cenario) else ""
        if c["decisao"] == "nao_respondível" and "ood|" not in parte:
            falhas.append(f"{c['id']}:sem_mecanismo_ood_no_cenario")
        if c["decisao"] == "clarificar" and "clar|" not in parte:
            falhas.append(f"{c['id']}:sem_motivo_clarificar_no_cenario")

    if registro["modo_relacao"] == "explicita" and len(comps) > 1:
        for a, b in zip(por_texto, por_texto[1:]):
            entre = pergunta[a["trecho"]["fim"]:b["trecho"]["inicio"]]
            minusculo = nfc(entre).lower()
            tem_pontuacao = any(s in entre for s in (",", ";")) or bool(re.search(r"[.!?]\s+\S", entre))
            if not tem_pontuacao and not any(k in minusculo for k in CONECTIVOS):
                avisos.append(f"conectivo_ausente:{a['id']}->{b['id']}")

    return {
        "blueprint_id": registro["blueprint_id"],
        "falhas": sorted(set(falhas)),
        "avisos": sorted(set(avisos)),
        "tem_documental": tem_doc,
        "n_componentes": len(comps),
        "decisoes": sorted(decisoes),
    }


def main() -> None:
    selecao, registros = carregar()
    selecionados = [d["blueprint_id"] for d in selecao["detalhes"]]
    assert len(set(selecionados)) == len(selecionados) == selecao["total"] == 60
    resultados = [checar(registros[uid]) for uid in selecionados]
    assert [r["blueprint_id"] for r in resultados] == selecionados
    bruto = json.dumps({
        "selecao_sha256": selecao["selecao_sha256"],
        "resultados": resultados,
    }, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    saida = {
        "selecao_sha256": selecao["selecao_sha256"],
        "hash_treino_sha256": selecao["hash_treino_sha256"],
        "resultado_sha256": hashlib.sha256(bruto).hexdigest(),
        "total": len(resultados),
        "com_falha": sum(bool(r["falhas"]) for r in resultados),
        "com_aviso": sum(bool(r["avisos"]) for r in resultados),
        "falhas_por_tipo": dict(Counter(f for r in resultados for f in r["falhas"])),
        "avisos_por_tipo": dict(Counter(a for r in resultados for a in r["avisos"])),
        "resultados": resultados,
    }
    SAIDA.write_text(json.dumps(saida, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("auditados:", saida["total"], "| com falha:", saida["com_falha"], "| com aviso:", saida["com_aviso"])
    print("falhas:", saida["falhas_por_tipo"])
    print("avisos:", saida["avisos_por_tipo"])
    print("sha256:", saida["resultado_sha256"])


if __name__ == "__main__":
    main()
