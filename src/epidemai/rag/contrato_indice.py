"""Identidade, formato de contexto e integridade do índice documental canônico."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
import hashlib
import re
import sqlite3
import struct

SCHEMA_VERSION = 1
CONTEXT_FORMAT_VERSION = 1

# Seções prévias identificadas no corpus que não pertencem a um capítulo.
SECOES_SEM_CAPITULO = frozenset({
    "AGRADECIMENTOS", "ELABORAÇÃO:", "CONCEITO", "EDIÇÃO CIENTÍFICA:",
    "GUIA DE VIGILÂNCIA EM SAÚDE", "OBJETIVOS", "PONTOS FOCAIS:",
})

# Fichas catalográficas confirmadas lendo os PDFs (6ª edição revisada /
# Brasília DF 2024 / Editora MS nos volumes; 1ª edição eletrônica no guia da
# Covid). Ficam aqui porque são quatro valores fixos e reextraí-los a cada
# indexação seria ler 4 PDFs por nada.
FICHAS: dict[str, dict] = {
    "Guia de vigilância em saúde - vol. 1": {
        "titulo": "Guia de vigilância em saúde",
        "edicao": "6. ed. rev.",
        "ano": "2024",
        "local": "Brasília, DF",
        "editora": "Editora MS",
        "volumes": ["v. 1"],
    },
    "Guia de vigilância em saúde - vol. 2": {
        "titulo": "Guia de vigilância em saúde",
        "edicao": "6. ed. rev.",
        "ano": "2024",
        "local": "Brasília, DF",
        "editora": "Editora MS",
        "volumes": ["v. 2"],
    },
    "Guia de vigilância em saúde - vol. 3": {
        "titulo": "Guia de vigilância em saúde",
        "edicao": "6. ed. rev.",
        "ano": "2024",
        "local": "Brasília, DF",
        "editora": "Editora MS",
        "volumes": ["v. 3"],
    },
    "Guia - Vigilância integrada da Covid-19,": {
        "titulo": "Guia de vigilância integrada da COVID-19, influenza e outros "
                  "vírus respiratórios de importância em saúde pública",
        "edicao": "1. ed. eletr.",
        "ano": "2024",
        "local": "Brasília, DF",
        "editora": "Editora MS",
        "volumes": [],
    },
}

# Condição clínica por capítulo, para o cabeçalho de escopo (Fase 1).
# Só os capítulos respiratórios cobertos pelo guia integrado entram aqui;
# para os demais, o campo `Tipo` é omitido — não se inventa taxonomia.
_CONDICAO_POR_CAPITULO: dict[str, str] = {
    "INFLUENZA SAZONAL": "SRAG",
    "Influenza sazonal": "SRAG",
    "COVID-19": "SRAG",
}


def montar_contexto(
    nomemd: str,
    trilha: list[str],
    fichas: dict[str, dict] | None = None,
) -> str:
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


class IndexIncompativel(ValueError):
    """O banco não corresponde ao contrato de índice suportado."""


@dataclass(frozen=True)
class IndexIdentity:
    schema_version: int
    context_format_version: int
    created_at_utc: str
    corpus_hash: str
    chunk_count: int
    embedding_model: str | None
    embedding_revision: str | None
    embed_max_length: int | None


def calcular_corpus_hash(rows: Iterable[tuple[int, str]]) -> str:
    """SHA-256 de pares ordenados por ID, com comprimentos inequívocos."""
    h = hashlib.sha256()
    for chunk_id, texto in sorted(rows, key=lambda row: row[0]):
        dados = texto.encode("utf-8")
        h.update(struct.pack(">QQ", chunk_id, len(dados)))
        h.update(dados)
    return h.hexdigest()


def gravar_identidade(db: sqlite3.Connection, identity: IndexIdentity) -> None:
    db.execute("""CREATE TABLE index_meta (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        schema_version INTEGER NOT NULL,
        context_format_version INTEGER NOT NULL,
        created_at_utc TEXT NOT NULL,
        corpus_hash TEXT NOT NULL,
        chunk_count INTEGER NOT NULL CHECK (chunk_count > 0),
        embedding_model TEXT,
        embedding_revision TEXT,
        embed_max_length INTEGER
    )""")
    db.execute(
        "INSERT INTO index_meta VALUES (1,?,?,?,?,?,?,?,?)",
        (identity.schema_version, identity.context_format_version,
         identity.created_at_utc, identity.corpus_hash, identity.chunk_count,
         identity.embedding_model, identity.embedding_revision,
         identity.embed_max_length),
    )


def _validar_estrutura_identidade(identity: IndexIdentity) -> None:
    """Valida versões do schema/contexto, hash SHA-256 do corpus e contagem de chunks."""
    if (
        type(identity.schema_version) is not int
        or identity.schema_version != SCHEMA_VERSION
        or type(identity.context_format_version) is not int
        or identity.context_format_version != CONTEXT_FORMAT_VERSION
    ):
        raise IndexIncompativel("versão de índice ou contexto incompatível")
    if not isinstance(identity.corpus_hash, str) or not re.fullmatch(
        r"[0-9a-f]{64}", identity.corpus_hash
    ):
        raise IndexIncompativel("hash do corpus malformado")
    if type(identity.chunk_count) is not int or identity.chunk_count <= 0:
        raise IndexIncompativel("contagem de chunks inválida")


def _validar_proveniencia_identidade(identity: IndexIdentity) -> None:
    """Valida timestamp UTC e metadados do modelo de embedding em IndexIdentity."""
    try:
        if not isinstance(identity.created_at_utc, str) or not identity.created_at_utc.endswith("Z"):
            raise ValueError("não UTC")
        datetime.fromisoformat(identity.created_at_utc[:-1] + "+00:00")
    except ValueError as exc:
        raise IndexIncompativel("created_at_utc inválido") from exc
    for campo in (identity.embedding_model, identity.embedding_revision):
        if campo is not None and (not isinstance(campo, str) or not campo):
            raise IndexIncompativel("metadados de embedding inválidos")
    if identity.embed_max_length is not None and (
        type(identity.embed_max_length) is not int or identity.embed_max_length <= 0
    ):
        raise IndexIncompativel("embed_max_length inválido")


def ler_identidade(db: sqlite3.Connection) -> IndexIdentity:
    try:
        rows = db.execute(
            "SELECT id, schema_version, context_format_version, created_at_utc, "
            "corpus_hash, chunk_count, embedding_model, embedding_revision, "
            "embed_max_length FROM index_meta"
        ).fetchall()
    except sqlite3.Error as exc:
        raise IndexIncompativel("index_meta ausente ou malformada") from exc
    if len(rows) != 1 or rows[0][0] != 1:
        raise IndexIncompativel("index_meta deve conter exatamente o singleton id=1")
    identity = IndexIdentity(*rows[0][1:])
    _validar_estrutura_identidade(identity)
    _validar_proveniencia_identidade(identity)
    return identity


def validar_indice(db: sqlite3.Connection, *, validar_contexto: bool = True) -> IndexIdentity:
    try:
        verificacao = list(db.execute("PRAGMA quick_check"))
        if verificacao != [("ok",)]:
            raise IndexIncompativel(f"quick_check falhou: {verificacao}")
        identity = ler_identidade(db)
        rows = list(db.execute("SELECT id, texto FROM chunks ORDER BY id"))
        if len(rows) != identity.chunk_count:
            raise IndexIncompativel("contagem de chunks divergente")
        if calcular_corpus_hash(rows) != identity.corpus_hash:
            raise IndexIncompativel("hash do corpus divergente")
        if validar_contexto:
            contextos = list(db.execute(
                "SELECT id, guide, capitulo, titulo, contexto FROM chunks ORDER BY id"
            ))
            com_capitulo = 0
            for chunk_id, guide, capitulo, titulo, contexto in contextos:
                if not all(isinstance(v, str) for v in (guide, capitulo, titulo, contexto)):
                    raise IndexIncompativel(f"metadados de contexto inválidos no chunk {chunk_id}")
                if not guide.strip() or not titulo.strip() or not contexto.strip():
                    raise IndexIncompativel(f"contexto incompleto no chunk {chunk_id}")
                if capitulo.strip():
                    com_capitulo += 1
                    trilha = [capitulo, titulo]
                else:
                    if titulo.strip().upper() not in SECOES_SEM_CAPITULO:
                        raise IndexIncompativel(f"seção sem capítulo não autorizada no chunk {chunk_id}")
                    trilha = [titulo]
                if contexto != montar_contexto(guide, trilha):
                    raise IndexIncompativel(f"contexto divergente no chunk {chunk_id}")
            if com_capitulo * 100 < identity.chunk_count * 99:
                raise IndexIncompativel("cobertura de capítulo inferior a 99%")
        return identity
    except IndexIncompativel:
        raise
    except (sqlite3.Error, TypeError, ValueError, AttributeError, struct.error) as exc:
        raise IndexIncompativel("índice malformado") from exc
