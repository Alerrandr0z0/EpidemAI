"""Auditor de integridade e disjunção para o benchmark de 180 casos do Caminho B."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

from epidemai.consultas.orquestrador import _documental_direto
from .catalogos import listar_catalogos, obter_catalogo
from .schema import CasoBenchmark

RAIZ = Path(__file__).resolve().parents[2]
BENCHMARK_JSONL = Path(__file__).resolve().parent / "benchmark_180.jsonl"
CACHES_V7 = (
    "data/dataset_analitico/nlu_unificado/v7/cache_treino.jsonl",
    "data/dataset_analitico/nlu_unificado/v7/cache_dev_interno.jsonl",
    "data/dataset_analitico/nlu_unificado/v7/cache_dev_calibracao.jsonl",
    "data/dataset_analitico/nlu_unificado/v7/cache_reserva_confirmatoria.jsonl",
)
EVAL_CROSS_ZIP = Path("/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/eval_cross.zip")


def _normalizar_texto(texto: str) -> str:
    txt = unicodedata.normalize("NFKC", texto).strip().lower()
    return re.sub(r"\s+", " ", txt)


def _hash_texto(texto: str) -> str:
    return hashlib.sha256(_normalizar_texto(texto).encode("utf-8")).hexdigest()


def carregar_casos(caminho: Path = BENCHMARK_JSONL) -> list[CasoBenchmark]:
    linhas = [l for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [CasoBenchmark.model_validate(json.loads(l)) for l in linhas]


def auditar(caminho: Path = BENCHMARK_JSONL) -> dict:
    casos = carregar_casos(caminho)
    catalogos = listar_catalogos()
    erros: list[str] = []

    if len(casos) != 180:
        erros.append(f"esperado 180 casos, encontrado {len(casos)}")

    ids = [c.id for c in casos]
    fams = [c.familia_id for c in casos]
    hashes_bench = {_hash_texto(c.pergunta): c.id for c in casos}
    if len(set(ids)) != len(casos):
        erros.append("IDs duplicados no benchmark")
    if len(set(fams)) != len(casos):
        erros.append("familia_id duplicados no benchmark")
    if len(hashes_bench) != len(casos):
        erros.append("perguntas normalizadas duplicadas no benchmark")

    por_estrato = Counter(c.estrato for c in casos)
    por_cat = Counter(c.catalogo_id for c in casos)
    for estrato, n in por_estrato.items():
        if n != 30:
            erros.append(f"estrato {estrato} tem {n} casos (esperado 30)")
    for cat, n in por_cat.items():
        if n != 90:
            erros.append(f"catalogo {cat} tem {n} casos (esperado 90)")

    e1_direto = [c.id for c in casos if c.estrato == "E1_documental" and _documental_direto(c.pergunta)]
    if e1_direto:
        erros.append(f"E1 casou _documental_direto: {e1_direto}")

    e2_escopo_fixo = sum(1 for c in casos if c.estrato == "E2_executavel" and c.menciona_escopo_fixo)
    if e2_escopo_fixo < 8:
        erros.append(f"E2 com menciona_escopo_fixo={e2_escopo_fixo} (< 8)")

    for c in casos:
        if c.estrato == "E2_executavel":
            cat_obj = obter_catalogo(c.catalogo_id)
            ops = {op.id: op for op in cat_obj.operacoes}
            if c.operacao_esperada not in ops:
                erros.append(f"{c.id}: operacao {c.operacao_esperada} ausente em {c.catalogo_id}")
            else:
                ops[c.operacao_esperada].validar_argumentos(c.argumentos_esperados)

    subtipos_e4 = Counter(c.subtipo_e4 for c in casos if c.estrato == "E4_fora_catalogo")
    if subtipos_e4.get("variavel_inedita", 0) != 10:
        erros.append(f"E4 variavel_inedita={subtipos_e4.get('variavel_inedita', 0)} (esperado 10)")

    # Disjunção contra caches v7 e eval_cross.zip (somente hashes, sem imprimir textos externos)
    colisoes: dict[str, int] = {}
    bench_ids = set(ids)
    bench_fams = set(fams)
    bench_hashes = set(hashes_bench)

    for rel in CACHES_V7:
        p = RAIZ / rel
        if not p.is_file():
            continue
        col = 0
        for linha in p.read_text(encoding="utf-8").splitlines():
            if not linha.strip():
                continue
            r = json.loads(linha)
            anot = r.get("anotacao", r)
            uid = anot.get("id")
            fid = anot.get("familia_id")
            perg = anot.get("entrada", {}).get("pergunta", "")
            if uid in bench_ids or fid in bench_fams or (perg and _hash_texto(perg) in bench_hashes):
                col += 1
        colisoes[rel] = col
        if col > 0:
            erros.append(f"colisão detectada em {rel}: {col}")

    if EVAL_CROSS_ZIP.is_file():
        with zipfile.ZipFile(EVAL_CROSS_ZIP, "r") as zf:
            for nome in zf.namelist():
                if not nome.endswith(".jsonl"):
                    continue
                col = 0
                for linha in zf.read(nome).decode("utf-8").splitlines():
                    if not linha.strip():
                        continue
                    r = json.loads(linha)
                    uid = r.get("id")
                    fid = r.get("familia_id")
                    perg = r.get("entrada", {}).get("pergunta", "")
                    if uid in bench_ids or fid in bench_fams or (perg and _hash_texto(perg) in bench_hashes):
                        col += 1
                colisoes[f"eval_cross.zip/{nome}"] = col
                if col > 0:
                    erros.append(f"colisão detectada em eval_cross.zip/{nome}: {col}")

    relatorio = {
        "aprovado": len(erros) == 0,
        "total_casos": len(casos),
        "benchmark_sha256": hashlib.sha256(caminho.read_bytes()).hexdigest(),
        "catalogos_validados": sorted(catalogos),
        "por_estrato": dict(por_estrato),
        "por_catalogo": dict(por_cat),
        "subtipos_e4": dict(subtipos_e4),
        "e2_menciona_escopo_fixo": e2_escopo_fixo,
        "colisoes": colisoes,
        "erros": erros,
    }
    return relatorio


def main() -> int:
    rel = auditar()
    print(json.dumps(rel, ensure_ascii=False, indent=2))
    return 0 if rel["aprovado"] else 1


if __name__ == "__main__":
    sys.exit(main())
