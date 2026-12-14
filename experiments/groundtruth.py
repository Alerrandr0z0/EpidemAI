"""
CONSTRUÇÃO DE GROUND TRUTH POR INSPEÇÃO
=========================================
O gabarito anterior foi gerado por coocorrência de termos:

    if all(termos in chunk for termos in termos):  # achados

Isso seleciona o chunk com MAIOR densidade de palavras-chave, e num
corpus onde "influenza", "srag" e "gripe" são vocabulário onipresente,
os campeões são o SUMÁRIO e a LISTA DE SIGLAS do PDF — que citam todos
os termos e não respondem nada. 12/24 perguntas têm gabarito sinalizado
e outros "limpos" apontam para Elaboração/SUMÁRIO.

Aqui o gabarito é montado por LEITURA: junta-se o gabarito antigo com o
que cada sistema recuperou e o humano decide. O script só prepara o
material e grava a decisão; ele não decide o que é resposta.

Ferramenta experimental/manual, fora do pacote de produção. Na raiz do repo:

    PYTHONPATH=src:experiments uv run --locked --all-extras python -m groundtruth --preparar data/perguntas_dominio.json
    PYTHONPATH=src:experiments uv run --locked --all-extras python -m groundtruth --decisoes f.json

``--preparar`` imprime a tabela e grava o pool; ``--decisoes`` grava o
gabarito revisado. Consulte ``--help`` para caminhos de entrada e saída.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from epidemai.rag.recuperacao.retriever import Retriever

# Termos que devem aparecer na resposta para ela ser aceita como gabarito.
# Não é o bastante sozinha (foi o defeito anterior) — é um FILTRO de
# exclusão para descartar o SUMÁRIO e a LISTA DE SIGLAS automaticamente.
DESCARTA_TITULO = (
    "LISTA DE SIGLAS", "SUMÁRIO", "ELABORAÇÃO", "APRESENTAÇÃO",
    "APRESENTACAO", "REFERÊNCIAS", "BIBLIOGRAFIA",
)


def montar_pool(ret: Retriever, pergunta: str, gabarito_antigo: list[int],
                profundidade: int = 10) -> list[dict]:
    """União do gabarito antigo com o que cada sistema traz no topo."""
    pool: dict[int, dict] = {}

    def add(cid: int, via: str, score: float):
        if cid in pool:
            pool[cid]["via"].append(via)
            return
        tit, corpo = ret.db.execute(
            "SELECT titulo, corpo FROM chunks WHERE id=?", (cid,)).fetchone()
        pool[cid] = {"id": cid, "titulo": tit or "", "score": score,
                     "trecho": " ".join((corpo or "").split())[:200],
                     "via": [via]}

    for g in gabarito_antigo:
        add(g, "GABARITO_ANTIGO", 0.0)
    for cid in ret.buscar_bm25(pergunta, profundidade):
        add(cid, "bm25", 0.0)
    for pos, cid in enumerate(ret.buscar_denso(pergunta, profundidade), 1):
        add(cid, f"denso#{pos}", 1.0 - pos / 100)

    for cid, d in sorted(pool.items(), key=lambda kv: -kv[1]["score"]):
        d["titulo_descartavel"] = any(
            t in d["titulo"].upper() for t in DESCARTA_TITULO)
    return list(pool.values())


def preparar(caminho: str, saida: Path, profundidade: int = 10) -> None:
    casos = json.loads(Path(caminho).read_text(encoding="utf-8"))
    ret = Retriever(carregar_modelo=False)
    ret.carregar_embeddings()

    novo = []
    for c in casos:
        pool = montar_pool(ret, c["pergunta"], c["gabarito"], profundidade)
        novo.append({"pergunta": c["pergunta"], "tema": c.get("tema", ""),
                     "pool": pool})
        print("=" * 100, flush=True)
        print(f"Q: {c['pergunta']}    [tema: {c.get('tema','')}]", flush=True)
        for d in pool:
            marca = "x" if d["titulo_descartavel"] else " "
            vias = ",".join(v.replace("denso#", "d") for v in d["via"])
            print(f"  {marca} #{d['id']:<5} [{vias:22}] {d['titulo'][:56]}", flush=True)
            print(f"      {d['trecho'][:185]}", flush=True)

    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps(novo, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    ret.fechar()
    print(f"\npool gravado em {saida}  ({len(novo)} perguntas)", flush=True)


def gravar(decisoes: Path, pool: Path, saida: Path) -> None:
    """decisoes: [{pergunta, gabarito:[ids]}] escrito após leitura do pool."""
    p = {c["pergunta"]: c for c in json.loads(pool.read_text(encoding="utf-8"))}
    out, vazias = [], []
    for d in json.loads(decisoes.read_text(encoding="utf-8")):
        per = d["pergunta"]
        if per not in p:
            raise KeyError(f"pergunta nao existe no pool: {per}")
        validos = {x["id"] for x in p[per]["pool"]}
        gab = [g for g in d["gabarito"] if g in validos]
        if len(gab) != len(d["gabarito"]):
            raise ValueError(f"{per}: ids fora do pool")
        if not gab:
            vazias.append(per)
        out.append({"pergunta": per, "tema": p[per]["tema"], "gabarito": gab})
    saida.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    print(f"  {len(out)} perguntas -> {saida}")
    if vazias:
        print(f"  {len(vazias)} sem gabarito (excluir do conjunto): {vazias}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preparar")
    ap.add_argument("--pool", default="data/pool.json")
    ap.add_argument("--decisoes")
    ap.add_argument("--saida", default="data/perguntas_dominio_v2.json")
    a = ap.parse_args()
    if a.preparar:
        preparar(a.preparar, Path(a.pool))
    elif a.decisoes:
        gravar(Path(a.decisoes), Path(a.pool), Path(a.saida))
    else:
        ap.error("use --preparar ou --decisoes")
