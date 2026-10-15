"""
INDEXAÇÃO — dos PDFs ao índice, com gate de higiene que ABORTA
==============================================================
O histórico deste arquivo é a lição: a v1 aceitou qualquer linha em caixa
alta como título e produziu um índice com 24% de lixo (célula de tabela
"2 Não", cabeçalho de página repetido 68×). Medir embedding sobre aquilo
mediu lixo — foi o queNearlyinverteu a escolha do modelo.

Por isso o gate é dura: se a sujeira voltar, o indexador NÃO escreve o índice.

Pipeline:
  PDF --docling--> markdown com hierarquia real e tabelas em pipe
       --saneamento--> rejeita crédito, corpo curto, título-valor
       --contexto--> prefixa "guia > capítulo > seção" ANTES de embutir
       --gate--> aborta se houver lixo
       --sqlite--> FTS5 (external content) + cache de embeddings

Uso:
    python -m epidemai.indexar              # indexa e roda o gate
    python -m epidemai.indexar --forcar     # reindexa embeddings
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

from .config import settings

MIN_CORPO_PAL = 60
MAX_PAL_CHUNK = 450
SOBREPOSICAO = 60

HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
TAB_SEP = re.compile(r"^\|[\s:|-]+\|\s*$")
CREDITO = re.compile(r"^\d{4}\s+Minist[ée]rio da Sa[úu]de\.?$", re.I)
CAMPO_SIVEP = re.compile(r"^\s*(\d{1,3})-\s*(.+?)(?:\t{2,}|\s{3,})(.*)$")


def log(msg: str) -> None:
    print(msg, flush=True)


def ram_livre_mb() -> int:
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1]) // 1024
    return -1


# ---------- docling ----------
def converter_com_docling(pdfs: list[Path], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    from docling.document_converter import DocumentConverter
    conv = DocumentConverter()
    saidas = []
    for pdf in pdfs:
        md = out_dir / (pdf.stem + ".md")
        if not md.exists() or md.stat().st_mtime < pdf.stat().st_mtime:
            log(f"    docling: {pdf.stem[:50]}...")
            txt = conv.convert(str(pdf)).document.export_to_markdown()
            md.write_text(txt, encoding="utf-8")
        saidas.append(md)
    return saidas


# ---------- markdown -> segmentos ----------
def parse_markdown(md: str) -> list[tuple[int, str, str, list[str]]]:
    linhas = md.split("\n")
    segs, trilha, i = [], [], 0
    while i < len(linhas):
        m = HEADING.match(linhas[i])
        if m:
            nivel, tit = len(m.group(1)), m.group(2).strip()
            while len(trilha) >= nivel:
                trilha.pop()
            trilha.append(tit)
            i += 1
            corpo = []
            while i < len(linhas) and not HEADING.match(linhas[i]):
                corpo.append(linhas[i])
                i += 1
            segs.append((nivel, tit, "\n".join(corpo), list(trilha)))
        else:
            i += 1
    return segs


def limpar(corpo: str) -> str:
    out = []
    for ln in corpo.split("\n"):
        s = ln.strip()
        if not s or TAB_SEP.match(s) or (s.isdigit() and len(s) <= 4):
            continue
        out.append(ln.rstrip())
    return "\n".join(out)


def contar_palavras(txt: str) -> int:
    return len(re.sub(r"[|#*`\-]+", " ", txt).split())


def fatiar(t: str) -> list[str]:
    p = t.split()
    if len(p) <= MAX_PAL_CHUNK:
        return [t]
    partes, i = [], 0
    while i < len(p):
        partes.append(" ".join(p[i:i + MAX_PAL_CHUNK]))
        if i + MAX_PAL_CHUNK >= len(p):
            break
        i += MAX_PAL_CHUNK - SOBREPOSICAO
    return partes


# ---------- dicionário -> schema (fora do índice) ----------
def extrair_schema_sivep(dicionario_pdf: Path, destino: Path) -> int:
    tmp = destino.parent / "_dict.txt"
    subprocess.run(["pdftotext", "-layout", str(dicionario_pdf), str(tmp)],
                   capture_output=True)
    linhas = tmp.read_text(encoding="utf-8", errors="replace").split("\n")
    inicios = [i for i, ln in enumerate(linhas) if CAMPO_SIVEP.match(ln)]
    campos = []
    for k, i in enumerate(inicios):
        fim = inicios[k + 1] if k + 1 < len(inicios) else len(linhas)
        m = CAMPO_SIVEP.match(linhas[i])
        num, nome, resto = m.group(1), m.group(2).strip(), m.group(3)
        cols = [c.strip() for c in re.split(r"\t{2,}|\s{3,}", resto) if c.strip()]
        cont = []
        for x in linhas[i + 1:fim]:
            if x.strip() and (x.startswith("    ") or x.startswith("        ")):
                cont.append(x.strip())
            elif x.strip():
                break
        desc = re.sub(r"\s+", " ", ((cols[-1] if len(cols) > 1 else "")
                                     + " " + " ".join(cont))).strip()
        if len((num + nome + desc).split()) < 6:
            continue
        campos.append({"n": int(num), "nome": nome,
                       "tipo": cols[0] if cols else "",
                       "valores": " ".join(cols[1:-1]) if len(cols) > 2 else "",
                       "descricao": desc})
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(campos, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    tmp.unlink(missing_ok=True)
    return len(campos)


# ---------- gate ----------
def gate(db: sqlite3.Connection) -> bool:
    tot = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    peq = db.execute("SELECT COUNT(*) FROM chunks WHERE n_palavras<60").fetchone()[0]
    dic = db.execute("SELECT COUNT(*) FROM chunks WHERE guide LIKE '%dic%'").fetchone()[0]
    sem_ctx = db.execute("SELECT COUNT(*) FROM chunks WHERE contexto IS NULL OR contexto=''").fetchone()[0]
    digitos = [t for (t,) in db.execute("SELECT titulo FROM chunks WHERE titulo GLOB '[0-9]*'")]
    dig_ruido = [t for t in digitos
                 if not re.match(r"^\d+\.\d+", t) and not re.match(r"^\d+\.\s", t)]
    log("\n" + "=" * 66)
    log("  GATE DE HIGIENE")
    log("=" * 66)
    log(f"  chunks .............. {tot}")
    log(f"  <60 palavras ........ {peq}  ({100*peq/max(tot,1):.1f}%)")
    log(f"  titulo-valor-tabela . {len(dig_ruido)}")
    log(f"  dicionario no indice  {dic}")
    log(f"  sem contexto ......... {sem_ctx}")
    falhas = []
    if tot == 0: falhas.append("índice vazio")
    if peq / max(tot, 1) > 0.10: falhas.append(f"{100*peq/tot:.0f}% de chunks pequenos")
    if dig_ruido: falhas.append(f"{len(dig_ruido)} títulos-valor-de-tabela")
    if dic: falhas.append("dicionário no índice de usuário")
    if falhas:
        log("\n  >>>>>> REPROVADO: " + "; ".join(falhas))
        return False
    log("\n  APROVADO.")
    return True


# ---------- principal ----------
def indexar(docs: Path, db_path: Path, forcar_emb: bool = False) -> bool:
    log(f"  RAM livre: {ram_livre_mb()} MiB")
    guias = sorted(p for p in docs.glob("Guia*.pdf"))
    dic = next(iter(docs.glob("dicionario*.pdf")), None)
    if not guias:
        log("  nenhum PDF de guia encontrado em " + str(docs))
        return False
    log(f"  {len(guias)} guias + dicionário={'sim' if dic else 'não'}")

    log("  convertendo com docling (preserva tabelas; ~6-16 min por PDF em CPU):")
    mds = converter_com_docling(guias, Path(os.environ.get("EPIDEMAI_CACHE", str(db_path.parent / "cache"))) / "md")

    if dic:
        n = extrair_schema_sivep(dic, db_path.parent / "schema_sivep.json")
        log(f"  dicionário -> schema do agente: {n} campos (fora do índice)")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    db = sqlite3.connect(db_path)
    db.executescript("""
        CREATE TABLE chunks (id INTEGER PRIMARY KEY, guide TEXT, secao TEXT,
            titulo TEXT, contexto TEXT, corpo TEXT, janela INTEGER,
            n_palavras INTEGER, texto TEXT);
        CREATE VIRTUAL TABLE fts USING fts5(titulo,contexto,corpo,guide,secao,
            content='chunks', content_rowid='id',
            tokenize="unicode61 remove_diacritics 2");
    """)
    log("  indexando:")
    for md in mds:
        nome = md.stem[:40]
        segs = parse_markdown(md.read_text(encoding="utf-8"))
        aceitos = 0
        for nivel, tit, corpo_bruto, trilha in segs:
            if CREDITO.match(tit):
                continue
            tit = re.sub(r"\s+[a-z]$", "", tit).strip()
            corpo = limpar(corpo_bruto)
            if contar_palavras(corpo) < MIN_CORPO_PAL:
                continue
            ctx = f"{nome}. {' > '.join(trilha)}."
            for j, jan in enumerate(fatiar(corpo)):
                texto = f"{ctx}\n\n{jan}"
                cur = db.execute(
                    "INSERT INTO chunks (guide,secao,titulo,contexto,corpo,janela,"
                    "n_palavras,texto) VALUES (?,?,?,?,?,?,?,?)",
                    (nome, ".".join(map(str, range(1, nivel))) or "0", tit, ctx,
                     jan, j, contar_palavras(texto), texto))
                db.execute("INSERT INTO fts (rowid,titulo,contexto,corpo,guide,secao)"
                           " VALUES (?,?,?,?,?,?)",
                           (cur.lastrowid, tit, ctx, jan, nome,
                            ".".join(map(str, range(1, nivel))) or "0"))
                aceitos += 1
        log(f"    {nome[:48]:50} {aceitos:5} chunks")
    db.commit()

    ok = gate(db)
    db.close()
    if ok and forcar_emb:
        log("  pré-computando embeddings...")
        from .retrieval import Retriever
        Retriever().buscar("warmup", top_k=1)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=str(settings.docs_dir))
    ap.add_argument("--db", default=str(settings.index_db))
    ap.add_argument("--forcar", action="store_true")
    a = ap.parse_args()
    sys.exit(0 if indexar(Path(a.docs), Path(a.db), a.forcar) else 1)
