"""
REMAPEAMENTO DO GROUND TRUTH ENTRE VERSÕES DO ÍNDICE
====================================================
O gabarito aponta para chunk_id. Reindexar muda os ids: remover front-matter
apaga ids do começo, fatiar tabela empurra o resto. Medir v2 contra ids velhos
daria recall sem sentido — o chunk certo agora tem outro id, e o "acerto"
passaria a ser coincidência de número.

A âncora estável é (guia, título, prefixo do corpo). Este módulo refaz o
gabarito v2 para o índice atual e RECUSA a gerar se algum chunk não for
encontrado: um gabarito remapeado pela metade é pior que nenhum, porque
parece confiável.
"""
from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from pathlib import Path

# A assinatura ignora espaçamento de propósito. `fatiar` mudou de
# " ".join(palavras) para "".join(unidades) ao corrigir o bug das tabelas, o
# que alterou os espaços do corpo sem alterar uma letra do conteúdo. Um
# prefixo literal quebrava em 17 de 30 chunks e o remapeamento recusava
# gravar — corretamente, mas por um motivo errado.
PREFIXO = 120


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFD", s or "")
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _assinatura(c: sqlite3.Connection) -> dict[tuple[str, str, str], list[int]]:
    mapa: dict[tuple[str, str, str], list[int]] = {}
    for cid, guia, tit, corpo in c.execute(
            "SELECT id, guide, titulo, corpo FROM chunks"):
        mapa.setdefault((guia, tit, _norm(corpo)[:PREFIXO]), []).append(cid)
    return mapa


def _index_por_conteudo(c: sqlite3.Connection) -> list[tuple[str, str, str, int]]:
    return [(g, t, _norm(corpo), cid) for cid, g, t, corpo in c.execute(
        "SELECT id, guide, titulo, corpo FROM chunks")]


def remapear(antigo_db: Path, novo_db: Path, gabarito: Path, saida: Path) -> None:
    ca = sqlite3.connect(f"file:{antigo_db}?mode=ro", uri=True)
    cb = sqlite3.connect(f"file:{novo_db}?mode=ro", uri=True)
    mapa = _assinatura(cb)
    por_conteudo = _index_por_conteudo(cb)

    casos = json.loads(gabarito.read_text(encoding="utf-8"))
    perdidos: list[str] = []
    por_id: list[int] = []
    out = []

    for caso in casos:
        novo = []
        for gid in caso["gabarito"]:
            linha = ca.execute(
                "SELECT guide, titulo, corpo FROM chunks WHERE id=?", (gid,)).fetchone()
            if linha is None:
                perdidos.append(f"{caso['pergunta']}: id {gid} não existe no índice antigo")
                continue
            assinatura = (linha[0], linha[1], _norm(linha[2])[:PREFIXO])
            achados = mapa.get(assinatura)
            if achados:
                novo.append(achados[0])
                continue

            # Fallback por CONTINUIDADE. Re-fatiarndo move a fronteira da
            # janela e a assinatura literal deixa de bater, mesmo com o texto
            # intacto no corpus. Procura o trecho antigo dentro de um chunk
            # novo do mesmo guia; pega só umaFatia contígua de 120 chars,
            # para não casar com qualquer coisa que cite a mesma expressão.
            alvo = assinatura[2]
            achou = False
            for g, t, corpo_n, cid in por_conteudo:
                if g != linha[0]:
                    continue
                j = corpo_n.find(alvo)
                if j >= 0:
                    novo.append(cid)
                    por_id.append(gid)
                    achou = True
                    break
            if not achou:
                perdidos.append(
                    f"{caso['pergunta']}: '{str(linha[1])[:40]}' sumiu do índice novo")
        c = dict(caso)
        c["gabarito"] = sorted(set(novo))
        out.append(c)

    if perdidos:
        print(f"  {len(perdidos)} chunk(s) do gabarito NAO foram remapeados:")
        for p in perdidos:
            print(f"    - {p}")
        print("\n  NÃO gravando. Um gabarito parcial mede menos do que parece.")
        return

    saida.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    n_ch = sum(len(c["gabarito"]) for c in out)
    print(f"  {len(out)} perguntas, {n_ch} chunks, todos remapeados -> {saida}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--antigo", required=True)
    ap.add_argument("--novo", required=True)
    ap.add_argument("--gabarito", required=True)
    ap.add_argument("--saida", required=True)
    a = ap.parse_args()
    remapear(Path(a.antigo), Path(a.novo), Path(a.gabarito), Path(a.saida))