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
import fcntl
import json
import os
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from epidemai.core.config import settings
from epidemai.rag.contrato_indice import (
    CONTEXT_FORMAT_VERSION,
    FICHAS,
    SCHEMA_VERSION,
    IndexIdentity,
    IndexIncompativel,
    SECOES_SEM_CAPITULO,
    _CONDICAO_POR_CAPITULO as _CONDICAO_POR_CAPITULO,
    calcular_corpus_hash,
    gravar_identidade,
    montar_contexto as montar_contexto,
    validar_indice,
)
from .figuras import recuperar_texto_figuras
from .hierarquia import rastrear
from .paginas import paginar

MIN_CORPO_PAL = 60
MAX_PAL_CHUNK = 320
SOBREPOSICAO = 45
# Limite de CARACTERES, além do de palavras, calibrado para caber na janela de
# 512 tokens do reranker (mMiniLM) e permitir 3-4 blocos inteiros em 4800 chars.
MAX_CHARS_CHUNK = 2400

HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
TAB_SEP = re.compile(r"^\|[\s:|-]+\|\s*$")
CREDITO = re.compile(r"^\d{4}\s+Minist[ée]rio da Sa[úu]de\.?$", re.I)

# Front-matter: navegação do PDF, não conteúdo. SUMÁRIO e LISTA DE SIGLAS
# listam TODOS os termos do documento, então vencem qualquer consulta por
# densidade de palavra — foi assim que 12 das 24 perguntas do primeiro
# conjunto de avaliação apontaram para o índice remissivo em vez da seção
# certa.
FRONT_MATTER = {
    "SUMÁRIO", "LISTA DE SIGLAS", "ELABORAÇÃO", "APRESENTAÇÃO",
    "REFERÊNCIAS BIBLIOGRÁFICAS", "FICHA CATALOGRÁFICA", "FICHA TÉCNICA",
    "EDIÇÃO CIENTÍFICA", "PONTOS FOCAIS", "COLABORAÇÃO", "ERRATA",
    "EQUIPE DE COLABORADORES", "FICHA TECNICA", "ELABORACAO", "APRESENTACAO",
    "SUMARIO", "INTRODUÇÃO GERAL",
}

BACK_MATTER = {
    "REFERÊNCIAS", "REFERENCIAS", "REFERÊNCIAS BIBLIOGRÁFICAS",
    "BIBLIOGRAFIA", "GLOSSÁRIO", "GLOSSARIO", "SUMÁRIO GERAL",
    "LISTA DE SIGLAS E ABREVIATURAS",
}

_RE_GLIFO_BULLET = re.compile(r"(?:^|(?<=\s)|(?<=-\s)|(?<=·\s))[}`]+(?=\s*\w)")
_RE_SECAO_NUM = re.compile(r"^\d+\.\d+(?:\.\d+)*\s+\S")


def log(msg: str) -> None:
    print(msg, flush=True)


def ram_livre_mb() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as arq:
            for linha in arq:
                if linha.startswith("MemAvailable"):
                    return int(linha.split()[1]) // 1024
    except OSError:
        pass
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


def _limpar_glifo_pdf(texto: str) -> str:
    """Remove soft-hyphens, glifos de ícone (`}`, `` ` ``) e espaços horizontais excessivos."""
    t = (texto or "").replace("\u00ad", "")
    linhas = []
    for ln in t.split("\n"):
        ln = _RE_GLIFO_BULLET.sub("", ln)
        if "|" not in ln:
            ln = re.sub(r"[ \t]{2,}", " ", ln)
        linhas.append(ln.rstrip())
    return "\n".join(linhas)


def limpar(corpo: str) -> str:
    out = []
    for ln in _limpar_glifo_pdf(corpo).split("\n"):
        s = ln.replace("<!-- image -->", "").strip()
        if not s or TAB_SEP.match(s) or (s.isdigit() and len(s) <= 4):
            continue
        out.append(ln.replace("<!-- image -->", "").rstrip())
    return "\n".join(out)


def contar_palavras(txt: str) -> int:
    return len(re.sub(r"[|#*`\-]+", " ", txt).split())


_UNIDADE = re.compile(r"[|#*`\-]+")


def _n_pal(pedaco: str) -> int:
    """Conta palavras do jeito que o gate conta — é essa contagem que tem de
    concordar com o fatiamento, senão o chunk passa no gate e não cabe."""
    return len(_UNIDADE.sub(" ", pedaco).split())


def _enriquecer_titulo_multinivel(tit: str, secao_pai: str) -> tuple[str, str]:
    """Preserva seção numerada pai no título de subseções não numeradas."""
    if _RE_SECAO_NUM.match(tit):
        return tit, tit
    if secao_pai and secao_pai.casefold() not in tit.casefold():
        combinado = f"{secao_pai} › {tit}"
        return (combinado[:120].rstrip() if len(combinado) > 120 else combinado), secao_pai
    return tit, secao_pai


def _sanitizar_titulo_numerico(tit: str) -> str:
    if re.match(r"^\d", tit) and not re.match(r"^\d+\.\d+", tit) and not re.match(r"^\d+\.\s", tit):
        return f"Item {tit}"
    return tit


def _fundir_segmentos_curtos(
    segs: list[tuple[int, str, str, list[str]]],
) -> list[tuple[int, str, str, list[str]]]:
    """Funde seções clínicas curtas (< MIN_CORPO_PAL) com vizinhos do mesmo capítulo."""
    saida: list[tuple[int, str, str, list[str]]] = []
    cap_atual = ""
    secao_pai = ""
    pend_tit = ""
    pend_partes: list[str] = []
    pend_pal = 0

    def _flush() -> None:
        nonlocal pend_tit, pend_partes, pend_pal
        if not pend_partes:
            return
        bloco = "\n\n".join(pend_partes)
        if saida and saida[-1][3][0] == cap_atual and len(saida[-1][3]) > 1:
            n_prev = contar_palavras(saida[-1][2])
            if n_prev + pend_pal <= MAX_PAL_CHUNK + 60 and len(saida[-1][2]) + len(bloco) <= MAX_CHARS_CHUNK + 400:
                nv, t_prev, c_prev, tr_prev = saida[-1]
                saida[-1] = (nv, t_prev, f"{c_prev}\n\n{bloco}", tr_prev)
                pend_tit, pend_partes, pend_pal = "", [], 0
                return
        if pend_pal >= 3:
            tr = [cap_atual, pend_tit] if cap_atual else [pend_tit]
            saida.append((len(tr), pend_tit, bloco, tr))
        pend_tit, pend_partes, pend_pal = "", [], 0

    for _nivel, tit_raw, corpo_bruto, trilha_raw in segs:
        tit = _limpar_glifo_pdf(re.sub(r"\s+[a-z]$", "", tit_raw)).strip()
        if not tit or CREDITO.match(tit):
            continue
        tit_up = tit.upper().strip()
        if tit_up in FRONT_MATTER or tit_up in BACK_MATTER:
            continue
        cap = trilha_raw[0] if len(trilha_raw) > 1 else ""
        if not cap and tit_up not in SECOES_SEM_CAPITULO:
            continue
        if cap != cap_atual:
            _flush()
            cap_atual = cap
            secao_pai = ""

        tit_enr, secao_pai = _enriquecer_titulo_multinivel(tit, secao_pai)
        tit_final = _sanitizar_titulo_numerico(tit_enr)
        corpo = limpar(corpo_bruto)
        npal = contar_palavras(corpo)
        if npal == 0:
            continue

        if npal < MIN_CORPO_PAL:
            trecho_curto = f"{tit}: {corpo}"
            if pend_partes and (pend_pal + npal > MAX_PAL_CHUNK or sum(len(x) for x in pend_partes) + len(trecho_curto) > MAX_CHARS_CHUNK):
                _flush()
            if not pend_tit:
                pend_tit = tit_final
            pend_partes.append(trecho_curto)
            pend_pal += npal
            if pend_pal >= MIN_CORPO_PAL:
                _flush()
            continue

        if pend_partes:
            bloco_pend = "\n\n".join(pend_partes)
            if pend_pal + npal <= MAX_PAL_CHUNK and len(bloco_pend) + len(corpo) + 2 <= MAX_CHARS_CHUNK:
                corpo = f"{bloco_pend}\n\n{corpo}"
                pend_tit, pend_partes, pend_pal = "", [], 0
            else:
                _flush()
        tr = [cap, tit_final] if cap else [tit_final]
        saida.append((len(tr), tit_final, corpo, tr))

    _flush()
    return saida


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
    unidades: list[tuple[str, str | None]] = []
    linhas = t.split("\n")
    cab_atual: str | None = None
    for idx_linha, linha in enumerate(linhas):
        ls = linha.strip()
        if ls.startswith("|") and ls.count("|") >= 2:
            if cab_atual is None and not TAB_SEP.match(ls):
                cab_atual = ls
        elif ls:
            cab_atual = None
        partes_linha = [p for p in re.split(r"(?<=\|)\s*", linha) if p.strip()]
        if not partes_linha:
            continue
        if idx_linha < len(linhas) - 1:
            partes_linha[-1] = partes_linha[-1] + "\n"
        for p_txt in partes_linha:
            unidades.append((p_txt, cab_atual))

    partes: list[str] = []
    atual: list[str] = []
    n, c = 0, 0
    for u, cab_tabela in unidades:
        nu, cu = _n_pal(u), len(u)
        if atual and (n + nu > MAX_PAL_CHUNK or c + cu > MAX_CHARS_CHUNK):
            partes.append("".join(atual).strip())
            carry: list[str] = []
            nc = 0
            for x in reversed(atual):
                nx = _n_pal(x)
                if nc + nx > SOBREPOSICAO:
                    break
                carry.insert(0, x)
                nc += nx
            if cab_tabela and cab_tabela not in "".join(carry):
                cab_linha = cab_tabela + "\n"
                carry.insert(0, cab_linha)
                nc += _n_pal(cab_linha)
            atual, n = carry, nc
            c = sum(len(x) for x in atual)
        atual.append(u)
        n += nu
        c += cu
    if atual:
        partes.append("".join(atual).strip())
    return [p for p in partes if p] or [t]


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
    img_marc = db.execute(
        "SELECT COUNT(*) FROM chunks WHERE texto LIKE '%<!-- image -->%'"
    ).fetchone()[0]
    log(f"  marcadores <!-- image --> {img_marc}")
    falhas = []
    if fm: falhas.append(f"{fm} chunks de front-matter (SUMÁRIO/LISTA DE SIGLAS)")
    if img_marc: falhas.append(f"{img_marc} chunks com marcador <!-- image --> residual")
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
    if not guias:
        log("  nenhum PDF de guia encontrado em " + str(docs))
        return False
    log(f"  {len(guias)} guias")

    from epidemai.core.config import Settings

    log("  convertendo com docling (preserva tabelas; ~6-16 min por PDF em CPU):")
    mds = converter_com_docling(guias, Settings().cache_dir / "md")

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
    """)
    log("  indexando:")
    for md in mds:
        nome = md.stem[:40]
        md_texto = md.read_text(encoding="utf-8")
        if "<!-- image -->" in md_texto:
            pdf_origem = docs / (md.stem + ".pdf")
            md_texto, stats_fig = recuperar_texto_figuras(
                md_texto,
                pdf_origem if pdf_origem.exists() else None,
                ocr_cache=Path("data/cache/ocr_figuras.json"),
            )
            if stats_fig["marcadores_total"]:
                log(
                    f"    figuras ({nome[:36]}): "
                    f"{stats_fig['figuras_recuperadas']}/{stats_fig['marcadores_total']} "
                    f"recuperadas (ocr={stats_fig.get('figuras_ocr', 0)}, "
                    f"+{stats_fig['palavras_recuperadas']} palavras)"
                )
        segs = _fundir_segmentos_curtos(parse_markdown(md_texto))
        aceitos = 0
        for nivel, tit, corpo, trilha in segs:
            capitulo = trilha[0] if len(trilha) > 1 else ""
            ctx = montar_contexto(nome, trilha)
            for j, jan in enumerate(fatiar(corpo)):
                texto = f"{ctx}\n\n{jan}"
                db.execute(
                    "INSERT INTO chunks (guide,capitulo,secao,titulo,contexto,corpo,"
                    "janela,n_palavras,texto) VALUES (?,?,?,?,?,?,?,?,?)",
                    (nome, capitulo, ".".join(map(str, range(1, nivel))) or "0",
                     tit, ctx, jan, j, contar_palavras(texto), texto))
                aceitos += 1
        log(f"    {nome[:48]:50} {aceitos:5} chunks")
    db.commit()

    log("  paginando (pdftotext + offset medido contra o sumário):")
    paginas = paginar(db, {md.stem[:40]: (docs / (md.stem + ".pdf"), md) for md in mds})
    for g, n in paginas.items():
        log(f"    {g[:48]:50} {n:5} chunks com página")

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
        ficha_dest = candidato.parent / "ficha.json"
        ficha_dest.write_text(json.dumps(FICHAS, ensure_ascii=False, indent=1), encoding="utf-8")
        if precomputar_embeddings:
            from dataclasses import replace
            from epidemai.rag.recuperacao.retriever import Retriever

            r = Retriever(replace(settings, index_db=candidato), carregar_modelo=False)
            try:
                r.carregar_embeddings()
                if hasattr(r, "revisao_embedding"):
                    revisao = r.revisao_embedding()
                else:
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


def main() -> None:
    """Ponto de entrada CLI para construção, validação e publicação do índice."""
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


if __name__ == "__main__":
    main()
