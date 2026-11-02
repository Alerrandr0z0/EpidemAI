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
import fcntl
import glob
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from .config import settings
from .hierarquia import norm, rastrear
from .index_contract import (
    CONTEXT_FORMAT_VERSION, SCHEMA_VERSION, IndexIdentity, IndexIncompativel,
    calcular_corpus_hash, gravar_identidade, validar_indice,
)
from .paginas import FICHAS, paginar

MIN_CORPO_PAL = 60
MAX_PAL_CHUNK = 450
SOBREPOSICAO = 60
# Limite de CARACTERES, além do de palavras. Contar palavras não limita
# caracteres: uma célula de tabela é uma "palavra" só e pode ter 300 chars.
# Medido no índice com o tokenizer do reranker (mmarco, janela 512):
#
#   sem cap de chars ....... 25,9% dos chunks acima de 512 tokens  (p90 749)
#   cap 4000 (adotado) ..... só os 3% patológicos saem; max 11.684 -> ~4.000
#   cap 2500 ............... 9,1% acima de 512, mas parte 19% do corpus
#   cap 2000 ............... 1,8% acima de 512, mas parte 27% do corpus
#
# Caps agressivosfragmentam tabela ao meio: o chunk que continha a resposta
# vira dois, e metade fica sendo ruído disputando o top-5. Não foi medido
# qual dos dois efeitos domina — por isso o cap conservador, e a lacuna
# fica registrada em vez de fingida resolvida.
MAX_CHARS_CHUNK = 4000

HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
TAB_SEP = re.compile(r"^\|[\s:|-]+\|\s*$")
CREDITO = re.compile(r"^\d{4}\s+Minist[ée]rio da Sa[úu]de\.?$", re.I)
CAMPO_SIVEP = re.compile(r"^\s*(\d{1,3})-\s*(.+?)(?:\t{2,}|\s{3,})(.*)$")

# Front-matter: navegação do PDF, não conteúdo. SUMÁRIO e LISTA DE SIGLAS
# listam TODOS os termos do documento, então vencem qualquer consulta por
# densidade de palavra — foi assim que 12 das 24 perguntas do primeiro
# conjunto de avaliação apontaram para o índice remissivo em vez da seção
# certa. O dicionário SIVEP vai para `schema_sivep.json`, fora do índice.
FRONT_MATTER = {
    "SUMÁRIO", "LISTA DE SIGLAS", "ELABORAÇÃO", "APRESENTAÇÃO",
    "REFERÊNCIAS BIBLIOGRÁFICAS", "FICHA CATALOGRÁFICA", "FICHA TÉCNICA",
    "EDIÇÃO CIENTÍFICA", "PONTOS FOCAIS", "COLABORAÇÃO", "ERRATA",
    "EQUIPE DE COLABORADORES", "FICHA TECNICA", "ELABORACAO", "APRESENTACAO",
    "SUMARIO", "INTRODUÇÃO GERAL",
}

# Condição clínica por capítulo, para o cabeçalho de escopo (Fase 1).
# Só as capítulos respiratórios cobertos pelo guia integrado entram aqui;
# para os demais, o campo `Tipo` é omitido — não se inventa taxonomia.
_CONDICAO_POR_CAPITULO = {
    "INFLUENZA SAZONAL": "SRAG",
    "Influenza sazonal": "SRAG",
    "COVID-19": "SRAG",
}


def montar_contexto(nomemd: str, trilha: list[str],
                    fichas: dict[str, dict] | None = None) -> str:
    """Cabeçalho canônico de escopo do chunk (Contextual Chunking).

    Substitui o breadcrumb antigo (`"{stem}. {' > '.join(trilha)}."`), que
    levava o nome do arquivo truncado a 40 chars. O guia real vem de
    `ficha.json` (FICHAS); `fichas` é injetável para o teste não depender do
    conteúdo do ficha. Campos omitidos não deixam `|` pendente.
    """
    fichas = FICHAS if fichas is None else fichas
    guia = (fichas.get(nomemd) or {}).get("titulo") or nomemd
    partes = [f"Guia: {guia}"]
    if len(trilha) >= 2:
        partes.append(f"Agravo: {trilha[0]}")
        tipo = _CONDICAO_POR_CAPITULO.get(trilha[0])
        if tipo:
            partes.append(f"Tipo: {tipo}")
        partes.append(f"Seção: {trilha[1]}")
    else:
        partes.append(f"Seção: {trilha[0]}")
    return "[Contexto Clínico: " + " | ".join(partes) + "]"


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
    """Segmenta o markdown devolvendo (nivel, titulo, corpo, trilha).

    A trilha vem de `rastrear()`, que reconstrói capítulo e seção a partir
    do sumário do PDF. Antes vinha dos próprios `#` do markdown — e o Docling
    emite TUDO em `##`, então `trilha` tinha sempre 1 elemento e o Contextual
    Retrieval não acontecia (medido: 2164 de 2164 chunks com 1 nível).
    Ver hierarquia.py para o porquê.
    """
    hier = rastrear(md)
    linhas = md.split("\n")
    # Verificação de suposição central (antes era silenciosa): hier e segs são
    # a MESMA lista de headings. `rastrear` conta com {1,6}; o laço abaixo
    # casa com {1,4}. Se um `#####`/`######` entrar no markdown (docling novo,
    # guia novo), a contagem diverge e `k` sai de sincronia — o que hoje
    # deslocaria silenciosamente o capítulo de TODOS os chunks seguintes.
    # Abortar alto: a reindexação falha com a contagem dos dois lados, e o
    # índice vigente (atômico) continua servindo. Medido no corpus atual:
    # 304, 1186, 1385 e 701 headings por guia, iguais dos dois lados.
    n_hier4 = sum(1 for ln in linhas if HEADING.match(ln))
    if n_hier4 != len(hier):
        raise ValueError(
            f"headings desalinhados: parse conta {n_hier4} ({{1,4}}) e "
            f"rastrear {len(hier)} ({{1,6}}) — mesmo markdown. Recuse "
            "indexar com trilha de capítulo deslocada (ver indexar.HEADING).")
    segs = []
    i, k = 0, 0
    while i < len(linhas):
        m = HEADING.match(linhas[i])
        if m:
            titulo = m.group(2).strip()
            # hier e segs são a MESMA lista de headings na mesma ordem, então
            # o índice do heading é a posição. Antes eu procurava por título
            # com um ponteiro que nunca era consumido, e o ponteiro saía de
            # sincronia no primeiro título repetido — o resultado era 99% dos
            # chunks com "2 níveis", todos com o capítulo errado.
            cap = hier[k][0] if k < len(hier) else ""
            k += 1
            i += 1
            corpo = []
            while i < len(linhas) and not HEADING.match(linhas[i]):
                corpo.append(linhas[i])
                i += 1
            trilha = [t for t in (cap, titulo) if t]
            segs.append((len(trilha), titulo, "\n".join(corpo), trilha))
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


_UNIDADE = re.compile(r"[|#*`\-]+")


def _n_pal(pedaco: str) -> int:
    """Conta palavras do jeito que o gate conta — é essa contagem que tem de
    concordar com o fatiamento, senão o chunk passa no gate e não cabe."""
    return len(_UNIDADE.sub(" ", pedaco).split())


def fatiar(t: str) -> list[str]:
    """Divide um segmento em pedaços de no máximo MAX_PAL_CHUNK palavras.

    Contar por `t.split()` (espaço) estava errado: uma linha de tabela do
    Docling é `| A | B | C |`, não tem espaço, e contava como UMA palavra —
    nunca era partida. O gate, que usa `contar_palavras`, conta o `|` como
    separador. As duas medidas discordavam, e o chunk #6 (SUMÁRIO) entrava
    no índice com 8.421 caracteres se declarando "314 palavras". Tabela que
    vaza inteira num chunk só é exatamente o tipo de lixo que a v1 tinha.

    Aqui a unidade é a célula da tabela ou a palavra do texto, e o orçamento é
    contado da mesma forma que o gate.
    """
    unidades: list[str] = []
    for linha in t.split("\n"):
        unidades.extend(p for p in re.split(r"(?<=\|)\s*", linha) if p.strip())

    partes: list[str] = []
    atual: list[str] = []
    n, c = 0, 0
    for u in unidades:
        nu, cu = _n_pal(u), len(u)
        if atual and (n + nu > MAX_PAL_CHUNK or c + cu > MAX_CHARS_CHUNK):
            partes.append("".join(atual).strip())
            # sobreposição: leva as últimas palavras do pedaço anterior
            carry: list[str] = []
            nc = 0
            for x in reversed(atual):
                nx = _n_pal(x)
                if nc + nx > SOBREPOSICAO:
                    break
                carry.insert(0, x)
                nc += nx
            atual, n = carry, nc
            c = sum(len(x) for x in atual)
        atual.append(u)
        n += nu
        c += cu
    if atual:
        partes.append("".join(atual).strip())
    return [p for p in partes if p] or [t]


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

    com_cap = db.execute(
        "SELECT COUNT(*) FROM chunks "
        "WHERE capitulo IS NOT NULL AND TRIM(capitulo) != ''").fetchone()[0]
    frac = 100 * com_cap / max(tot, 1)

    log("\n" + "=" * 66)
    log("  GATE DE HIGIENE")
    log("=" * 66)
    log(f"  chunks .............. {tot}")
    log(f"  <60 palavras ........ {peq}  ({100*peq/max(tot,1):.1f}%)")
    log(f"  titulo-valor-tabela . {len(dig_ruido)}")
    log(f"  dicionario no indice  {dic}")
    log(f"  sem contexto ......... {sem_ctx}")
    log(f"  capitulo no contexto  {com_cap}/{tot}  ({frac:.1f}%)")
    fm = db.execute(
        "SELECT COUNT(*) FROM chunks WHERE UPPER(TRIM(titulo)) IN (%s)"
        % ",".join("?" * len(FRONT_MATTER)), list(FRONT_MATTER)).fetchone()[0]
    log(f"  front-matter no indice {fm}")
    falhas = []
    if fm: falhas.append(f"{fm} chunks de front-matter (SUMÁRIO/LISTA DE SIGLAS)")
    if tot == 0: falhas.append("índice vazio")
    if peq / max(tot, 1) > 0.10: falhas.append(f"{100*peq/tot:.0f}% de chunks pequenos")
    if dig_ruido: falhas.append(f"{len(dig_ruido)} títulos-valor-de-tabela")
    if dic: falhas.append("dicionário no índice de usuário")
    if sem_ctx: falhas.append(f"{sem_ctx} chunks sem contexto")
    try:
        validar_indice(db)
    except IndexIncompativel as exc:
        falhas.append(f"contrato do índice: {exc}")
    if falhas:
        log("\n  >>>>>> REPROVADO: " + "; ".join(falhas))
        return False
    log("\n  APROVADO.")
    return True


# ---------- principal ----------
def _construir_indice(docs: Path, db_path: Path) -> bool:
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
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=DELETE")
    db.executescript("""
        -- `capitulo` é coluna própria, não extraída do `contexto` na leitura:
        -- a citação mostrada ao usuário precisa do nome da doença, e antes
        -- aparecia no lugar dela o contador de profundidade ("1"), que não
        -- informa nada.
        CREATE TABLE chunks (id INTEGER PRIMARY KEY, guide TEXT, capitulo TEXT,
            secao TEXT, titulo TEXT, contexto TEXT, corpo TEXT, janela INTEGER,
            n_palavras INTEGER, texto TEXT, pagina INTEGER);
        -- LEGADO: o FTS5 não é mais lido em runtime desde o §25 (o BM25 real
        -- vive em lexical.py, em cima da tabela `chunks`). Mantido porque
        -- reindexar custa ~1 h de docling; sai quando o índice for refeito.
        CREATE VIRTUAL TABLE fts USING fts5(titulo,contexto,corpo,guide,capitulo,
            content='chunks', content_rowid='id',
            tokenize="unicode61 remove_diacritics 2");
    """)
    front_matter = 0
    log("  indexando:")
    for md in mds:
        nome = md.stem[:40]
        segs = parse_markdown(md.read_text(encoding="utf-8"))
        aceitos, front = 0, 0
        for nivel, tit, corpo_bruto, trilha in segs:
            if CREDITO.match(tit):
                continue
            tit = re.sub(r"\s+[a-z]$", "", tit).strip()
            trilha = [*trilha[:-1], tit]
            if tit.upper().strip() in FRONT_MATTER:
                front_matter += 1
                continue
            corpo = limpar(corpo_bruto)
            if contar_palavras(corpo) < MIN_CORPO_PAL:
                continue
            capitulo = trilha[0] if len(trilha) > 1 else ""
            ctx = montar_contexto(nome, trilha)
            for j, jan in enumerate(fatiar(corpo)):
                texto = f"{ctx}\n\n{jan}"
                cur = db.execute(
                    "INSERT INTO chunks (guide,capitulo,secao,titulo,contexto,corpo,"
                    "janela,n_palavras,texto) VALUES (?,?,?,?,?,?,?,?,?)",
                    (nome, capitulo, ".".join(map(str, range(1, nivel))) or "0",
                     tit, ctx, jan, j, contar_palavras(texto), texto))
                db.execute("INSERT INTO fts (rowid,titulo,contexto,corpo,guide,capitulo)"
                           " VALUES (?,?,?,?,?,?)",
                           (cur.lastrowid, tit, ctx, jan, nome, capitulo))
                aceitos += 1
        log(f"    {nome[:48]:50} {aceitos:5} chunks")
    db.commit()

    log("  paginando (pdftotext + offset medido contra o sumário):")
    paginas = paginar(db, {md.stem[:40]: (docs / (md.stem + ".pdf"), md) for md in mds})
    for g, n in paginas.items():
        log(f"    {g[:48]:50} {n:5} chunks com página")
    dest = db_path.parent / "ficha.json"
    dest.write_text(json.dumps(FICHAS, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  ficha catalográfica -> {dest.name}")

    db.commit()
    rows = list(db.execute("SELECT id, texto FROM chunks ORDER BY id"))
    if rows:
        gravar_identidade(db, IndexIdentity(
            schema_version=SCHEMA_VERSION,
            context_format_version=CONTEXT_FORMAT_VERSION,
            created_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            corpus_hash=calcular_corpus_hash(rows),
            chunk_count=len(rows),
            embedding_model=None,
            embedding_revision=None,
            embed_max_length=None,
        ))
        db.commit()
    ok = gate(db)
    db.close()
    return ok


class IndexBuildLock:
    """Lock não bloqueante, mantido pelo workflow até terminar a publicação."""

    def __init__(self, destino: Path):
        self.path = destino.with_name(destino.name + ".lock")
        self._arquivo = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._arquivo = self.path.open("a+")
        try:
            fcntl.flock(self._arquivo.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self._arquivo.close()
            self._arquivo = None
            raise
        return self

    def __exit__(self, *_):
        if self._arquivo is not None:
            fcntl.flock(self._arquivo.fileno(), fcntl.LOCK_UN)
            self._arquivo.close()
            self._arquivo = None


def _rejeitar_sidecars(candidato: Path) -> None:
    for sufixo in ("-wal", "-shm", "-journal"):
        if Path(str(candidato) + sufixo).exists():
            raise IndexIncompativel(f"sidecar pendente: {sufixo}")


def validar_candidato(candidato: Path) -> IndexIdentity:
    _rejeitar_sidecars(candidato)
    db = sqlite3.connect(f"file:{candidato}?mode=ro", uri=True)
    try:
        return validar_indice(db)
    finally:
        db.close()


def construir_candidato(docs: Path, candidato: Path, *,
                        precomputar_embeddings: bool = False) -> IndexIdentity:
    """Constrói somente no caminho novo; nunca substitui um arquivo existente."""
    candidato.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(candidato, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        if not _construir_indice(docs, candidato):
            raise IndexIncompativel("construção ou gate do candidato falhou")
        identity = validar_candidato(candidato)
        if precomputar_embeddings:
            from dataclasses import replace
            from .retrieval import Retriever

            r = Retriever(replace(settings, index_db=candidato), carregar_modelo=False)
            try:
                r.carregar_embeddings()
                model_config = getattr(r._emb_model, "_model_config", None)
                revisao = getattr(model_config, "_commit_hash", None) or "unknown"
            finally:
                r.fechar()
            with sqlite3.connect(candidato) as db:
                db.execute("UPDATE index_meta SET embedding_model=?, "
                           "embedding_revision=?, embed_max_length=? WHERE id=1",
                           (settings.embedding_model, revisao, settings.embed_max_length))
            identity = validar_candidato(candidato)
        return identity
    except BaseException:
        candidato.unlink(missing_ok=True)
        raise


def publicar_candidato(candidato: Path, destino: Path) -> IndexIdentity:
    """Primitiva de publicação; o chamador deve assegurar o gate de benchmark."""
    if candidato.resolve() == destino.resolve():
        raise ValueError("candidato e destino devem ser arquivos diferentes")
    if candidato.parent.resolve() != destino.parent.resolve():
        raise ValueError("candidato e destino devem estar no mesmo diretório")
    identity = validar_candidato(candidato)
    with candidato.open("rb") as arquivo:
        os.fsync(arquivo.fileno())
    os.replace(candidato, destino)
    fd = os.open(destino.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return identity


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="comando", required=True)
    build = sub.add_parser("build")
    build.add_argument("--docs", default=str(settings.docs_dir))
    build.add_argument("--output", required=True)
    build.add_argument("--precomputar-embeddings", action="store_true")
    validate = sub.add_parser("validate")
    validate.add_argument("--db", required=True)
    publish = sub.add_parser("publish")
    publish.add_argument("--candidate", required=True)
    publish.add_argument("--db", required=True)
    a = ap.parse_args()
    if a.comando == "build":
        print(construir_candidato(Path(a.docs), Path(a.output),
                                  precomputar_embeddings=a.precomputar_embeddings))
    elif a.comando == "validate":
        print(validar_candidato(Path(a.db)))
    else:
        with IndexBuildLock(Path(a.db)):
            print(publicar_candidato(Path(a.candidate), Path(a.db)))
