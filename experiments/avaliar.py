"""
DIAGNÓSTICO DE RECUPERAÇÃO
==========================
Módulo de infraestrutura: separa três coisas que uma métrica de recall
embrulha numa só e que precisam de respostas diferentes.

  1. O GABARITO está certo?          -> erro de anotação
  2. O chunk certo está no índice?    -> erro de indexação
  3. O sistema o recupera?           -> erro de recuperação

Medir recall@k sem separar os três produz conclusões erradas. Foi
exatamente o que aconteceu duas vezes aqui: (a) o índice tinha 24% de
lixo e contaminou a escolha do modelo; (b) o FTS5 rejeitava o "?" da
interrogação, o except engolia e o BM25 media 0% bugado.

Eixos do relatório:
  RANK ....... posição do primeiro chunk do gabarito. Distingue
               "quase" (6..50, recuperável com rerank) de "nada"
               (>50, o modelo nem enxerga o trecho).
  COBERTURA . quantos chunks do corpus contêm a resposta. Se >1, o
               gabarito pode estar incompleto.
  RUÍDO ..... o que foi recuperado no lugar. Tabela-jogo/cabeçalho é
               falha de índice; texto relacionado mas errado é falha
               de relevância.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from epidemai.retrieval import Retriever, sem_acento

# Faixas de diagnóstico do rank. O corte em 50 existe porque nem o
# top-50 do BM25 alcança mais; acima disso é falha real do modelo.
FAIXAS = [(1, "ACERTO"), (5, "QUASE"), (20, "RERRANK"), (50, "LONGE"), (10**9, "FORA")]


def faixa(rank: int | None) -> str:
    if rank is None:
        return "AUSENTE"
    for lim, nome in FAIXAS:
        if rank <= lim:
            return nome
    return "FORA"


@dataclass
class Caso:
    pergunta: str
    tema: str
    gabarito: list[int]
    # posição 1-based do primeiro chunk de gabarito em cada sistema
    ranks: dict[str, int | None] = field(default_factory=dict)

    # id -> titulo do que foi recuperado no lugar
    substituto: list[tuple[int, str]] = field(default_factory=list)
    observacao: str = ""


def carregar_casos(caminho: Path) -> list[Caso]:
    bruto = json.loads(caminho.read_text(encoding="utf-8"))
    # Pergunta marcada com "excluir" tem gabarito vazio DE PROPÓSITO: não há
    # resposta no corpus. Incluí-la no denominador contaria miss garantido e
    # afundaria a métrica — o mesmo tipo de erro de anotação que originou o
    # gabarito v1, só que agora controlado.
    return [Caso(pergunta=c["pergunta"], tema=c.get("tema", ""),
                 gabarito=list(c["gabarito"]))
            for c in bruto if not c.get("excluir")]


# ---------- auditoria do gabarito ----------
def auditar_gabarito(r: Retriever, casos: list[Caso]) -> None:
    """Mostra o CONTEÚDO de cada chunk de gabarito, para decisão humana.

    Não tenta decidir sozinho se o gabarito está certo: um proxy automático
    (contar termos, medir sobreposição) erra na mesma direção do sistema que
    está sendo avaliado e daria confiança falsa. A auditoria tem que ser
    inspecionável — por isso imprime o trecho e quantos termos da
    pergunta que de fato aparecem no chunk.
    """
    validos = {i for (i,) in r.db.execute("SELECT id FROM chunks")}
    for c in casos:
        inexistentes = [g for g in c.gabarito if g not in validos]
        if inexistentes:
            c.observacao = f"IDs inexistentes no indice: {inexistentes}"
            continue
        # densidade: quais termos da pergunta aparecem no chunk, e em qual
        # proporção dos gabarito. Se a cobertura entre os gabarito for
        # desigual, a resposta está partida e nenhum deles sozinho basta.
        toks = [t for t in re.findall(r"[a-z]{4,}", sem_acento(c.pergunta))]
        dens: list[float] = []
        for g in c.gabarito:
            txt = sem_acento(r.db.execute(
                "SELECT texto FROM chunks WHERE id=?", (g,)).fetchone()[0])
            n = sum(1 for t in set(toks) if t in txt)
            dens.append(n / max(len(set(toks)), 1))
        if not dens:
            c.observacao = "gabarito vazio"
        elif max(dens) < 0.5:
            c.observacao = (f"nenhum gabarito contem 50%+ dos termos da pergunta "
                            f"(max {max(dens):.0%}) — provavel gabarito errado")
        elif min(dens) < max(dens) * 0.6:
            c.observacao = (f"gabarito desbalanceado (densidades "
                            f"{' '.join(f'{d:.0%}' for d in dens)}) — a definicao "
                            f"pode estar partida entre eles")




# ---------- rankings ----------
def ranquear(r: Retriever, c: Caso, k: int = 200) -> dict[str, int | None]:
    """Posição do primeiro gabarito em cada sistema, usando as listas
    completas (não só o top-k final), para ver o quanto longe está."""
    gab = set(c.gabarito)
    out: dict[str, int | None] = {}

    def primeiro(lista: list[int]) -> int | None:
        for i, cid in enumerate(lista, start=1):
            if cid in gab:
                return i
        return None

    out["bm25"] = primeiro(r.buscar_bm25(c.pergunta, k))
    out["denso"] = primeiro(r.buscar_denso(c.pergunta, k))

    fundido = _rrf(r, c.pergunta, k)
    out["rrf"] = primeiro(fundido)

    # Coluna `pipeline`: a ordem que a PRODUÇÃO usa — denso-20 → reranker.
    # Medir "rerank" sobre o pool do RRF dava um número de uma configuração
    # que não existe em runtime desde que o RRF foi desligado por medição, e
    # foi exatamente esse número que eu quase reportaria como resultado.
    hits = r.buscar(c.pergunta, top_k=k)
    out["pipeline"] = primeiro([h.chunk_id for h in hits])

    # Reranker isolado sobre o pool do denso, para separar o efeito do rerank
    # do efeito do pool.
    out["rerank"] = primeiro(r.rerank(c.pergunta, r.buscar_denso(c.pergunta, 20), k))
    return out


def _rrf(r: Retriever, pergunta: str, k: int) -> list[int]:
    b = r.buscar_bm25(pergunta, k)
    d = r.buscar_denso(pergunta, k)
    score: dict[int, float] = {}
    for lista in (b, d):
        for pos, cid in enumerate(lista, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (60 + pos)
    return sorted(score, key=score.get, reverse=True)


# ---------- relatório ----------
def run(caminho_gabarito: Path, db: Path, cache_dir: Path, so_ids: set[int] | None = None) -> dict:
    casos = carregar_casos(caminho_gabarito)
    if so_ids:
        casos = [c for c in casos if c.pergunta[:40] in so_ids]

    r = Retriever.__new__(Retriever)          # sem carregar modelo duas vezes
    from epidemai.config import Settings
    r.cfg = Settings(index_db=db, cache_dir=cache_dir)
    r.db = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    from sentence_transformers import SentenceTransformer
    r._emb_model = SentenceTransformer(r.cfg.embedding_model)
    r._ce_models = {}
    r._dedup_cache = {}
    r._lex_model = None
    r._V = None
    r._ids = []
    r.carregar_embeddings()

    print("=" * 78)
    print("  EIXO 1 — AUDITORIA DO GABARITO (inspeção, não métrica)")
    print("=" * 78)
    auditar_gabarito(r, casos)
    for c in casos:
        flag = "! " if c.observacao else "  "
        print(f"\n{flag}Q: {c.pergunta}")
        if c.observacao:
            print(f"     >>> {c.observacao}")
        for g in c.gabarito[:3]:
            tit, corpo = r.db.execute(
                "SELECT titulo, substr(corpo,1,200) FROM chunks WHERE id=?", (g,)).fetchone()
            print(f"     #{g:<5} {str(tit or '')[:58]}")
            print(f"           {str(corpo or '').replace(chr(10),' ')[:190]}")
        if len(c.gabarito) > 3:
            print(f"     ... +{len(c.gabarito)-3} outros")
    n_problema = sum(1 for c in casos if c.observacao)
    print(f"\n  {n_problema}/{len(casos)} perguntas com alerta no gabarito")

    print("\n" + "=" * 78)
    print("  EIXO 2 — RANK POR SISTEMA  (1 = primeiro)")
    print("=" * 78)
    print(f"  {'pergunta':46} {'bm25':>6} {'denso':>6} {'rrf':>6} {'rerank':>8} {'PIPELINE':>9}")
    for c in casos:
        c.ranks = ranquear(r, c)
        chaves = ("bm25", "denso", "rrf", "rerank", "pipeline")
        m = [str(c.ranks[k]) if c.ranks.get(k) else "  -" for k in chaves]
        print(f"  {c.pergunta[:44]:46} " + " ".join(f"{x:>6}" for x in m[:2])
              + f" {m[2]:>6} {m[3]:>8} {m[4]:>9}")

    print("\n" + "=" * 78)
    print("  EIXO 3 — RECALL@k POR SISTEMA")
    print("=" * 78)
    resumo = {}
    for sistema in ("bm25", "denso", "rrf", "rerank", "pipeline"):
        linha = []
        for k in (1, 3, 5, 10, 20, 50):
            hits = sum(1 for c in casos
                       if c.ranks.get(sistema) and c.ranks[sistema] <= k)
            linha.append(f"@{k}={100*hits/len(casos):5.1f}%")
        resumo[sistema] = linha
        print(f"  {sistema:8} " + "  ".join(linha))

    print("\n" + "=" * 78)
    print("  EIXO 4 — DISTRIBUIÇÃO DE FALHA (onde o gabarito cai por sistema)")
    print("=" * 78)
    for sistema in ("bm25", "denso", "rrf", "rerank", "pipeline"):
        dist: dict[str, int] = {}
        for c in casos:
            dist[faixa(c.ranks.get(sistema))] = dist.get(faixa(c.ranks.get(sistema)), 0) + 1
        print(f"  {sistema:8} " + "  ".join(f"{k}={v}" for k, v in sorted(dist.items())))

    print("\n" + "=" * 78)
    print("  EIXO 5 — O QUE FOI RECUPERADO NO LUGAR (falhas do denso)")
    print("=" * 78)
    for c in casos:
        if faixa(c.ranks.get("denso")) in ("ACERTO", "QUASE"):
            continue
        hits = r.buscar(c.pergunta, top_k=3)
        print(f"\n  Q: {c.pergunta[:70]}")
        print(f"     gabarito {c.gabarito[:6]}  -> rank denso = {c.ranks.get('denso') or 'AUSENTE'}")
        for h in hits[:3]:
            marca = ">>>" if h.chunk_id in c.gabarito else "   "
            print(f"     {marca} #{h.chunk_id:<5} {h.titulo[:60]}")
            print(f"         {h.corpo[:150].replace(chr(10),' ')}")

    # EIXO 6 — latência do caminho de produção. p50 (mediana) porque a média
    # é arrastada pelo primeiro request, que carrega o cross-encoder.
    t_busca: list[float] = []
    t_rerank: list[float] = []
    for c in casos:
        t0 = time.perf_counter()
        r.buscar(c.pergunta, top_k=10)
        t_busca.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        r.rerank(c.pergunta, r.buscar_denso(c.pergunta, 20), 10)
        t_rerank.append((time.perf_counter() - t0) * 1000)
    p50_busca = float(np.percentile(t_busca, 50))
    p50_rerank = float(np.percentile(t_rerank, 50))

    print("\n" + "=" * 78)
    print("  EIXO 6 — LATÊNCIA p50 DO CAMINHO DE PRODUÇÃO")
    print("=" * 78)
    print(f"  busca completa: {p50_busca:7.1f} ms | rerank isolado (pool denso-20): {p50_rerank:7.1f} ms")

    # Linha única de agregados: é o critério de aceite das fases do roadmap.
    pipeline = "pipeline"
    agg = {k: sum(1 for c in casos
                  if c.ranks.get(pipeline) and c.ranks[pipeline] <= k)
           for k in (1, 3, 5)}
    print(f"  AGREGADOS @1 {100*agg[1]/len(casos):5.1f}%  @3 {100*agg[3]/len(casos):5.1f}%  "
          f"@5 {100*agg[5]/len(casos):5.1f}%  |  p50 busca {p50_busca:.1f} ms  "
          f"|  p50 rerank {p50_rerank:.1f} ms")

    r.db.close()
    return {"resumo": resumo, "casos": [c.__dict__ for c in casos],
            "latencia_ms": {"busca_p50": round(p50_busca, 1),
                            "rerank_p50": round(p50_rerank, 1)}}