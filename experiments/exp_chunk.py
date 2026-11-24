"""
QUAL O TAMANHO IDEAL DE CHUNK?
==============================
Pergunta que não se responde por intuição. Há duas forças opostas:

  CHUNK PEQUENO  -> cabe na janela do reranker, mas fragmenta: uma definição
                    partida em dois pode não estar inteira em nenhum dos dois,
                    e os pedaços inúteis passam a disputar as vagas do top-5.
  CHUNK GRANDE   -> mais contexto para o LLM e menos fragmentação. Mas trunca
                    no reranker e enterra ruído no embedding.

Protocolo: para cada tamanho, reindexa (se preciso), REMAPEA o gabarito (o
chunk_id muda quando a segmentação muda) e mede o pipeline de produção
(denso-20 -> reranker -> top-5). Mesma pergunta, mesmo gabarito, só o tamanho
muda.

O reranker é ESCOLHIDO, não herdado. Medimos cada tamanho sob várias
configurações para não confundir "qual chunk" com "qual reranker":

  sem-rerank ............ piso: só o denso-20
  mmarco512 ............. reranker de produção hoje (janela 512)
  horizon-sm384 ......... família Horizon-Labs, treinada a 384
  jina1024 .............. candidato, janela 1024 + sliding nativo (§36)
  bge2048 ............... candidato, janela real 8192 (ver §24)

O remapeamento é obrigatório: medir contra ids velhos daria recall sem
sentido, porque "o chunk certo" passou a ter outro número.

Retomável: reusa idx_<tam>.db e gab_<tam>.json se já existirem, e grava
sweep.json a cada tamanho — o run anterior morreu já perto do fim e perdeu
tudo porque só escrevia no final.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from avaliar import carregar_casos
from remapear import remapear
from epidemai.config import Settings
from epidemai.retrieval import Retriever

TAMANHOS = [150, 250, 350, 450, 600]   # palavras por chunk
# parents[1] = a raiz do EpidemAI. Era parents[2] quando este arquivo morava em
# src/epidemai/; depois da mudança para experiments/ o parents[2] passou a ser
# /Projects e o indexador procurou os PDFs em /Projects/docs (vazio) — o gate
# reprovava todo tamanho. O caminho agora é derivado da posição real do arquivo.
RAIZ = Path(__file__).resolve().parents[1]

MMARCO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
BGE = "BAAI/bge-reranker-v2-m3"
HORIZON_S = "Horizon-Labs/multilingual-reranker-small"
HORIZON_B = "Horizon-Labs/multilingual-reranker-base"
JINA = "jinaai/jina-reranker-v2-base-multilingual"
GTE = "Alibaba-NLP/gte-multilingual-reranker-base"
JANELA = 2048          # > máximo do corpus (1998 tokens) -> sem truncagem

# A família Horizon é treinada a 384 tokens (muito abaixo do config de
# posição, que é 8192). Rodá-la a 384 é o teste honesto: é a janela que o
# modelo realmente viu no treino, e é onde ele deve ganhar dos demais.
# ---------------------------------------------------------------------------
# FOCO ATUAL. O default roda SÓ o que está em ATIVOS.
# Re-rodar o que já está medido em data/sweep/sweep.json é CPU por horas sem
# ganho — e medir sob concorrência infla os tempos (§34). Por isso:
#   ATIVOS ............ o default roda só isto
#   DISPONIVEIS ....... medidos ou pausados; só por EPIDEMAI_SWEEP_RERANKERS
# ---------------------------------------------------------------------------
ATIVOS = [
    # Foco: gte (§39/§40). 305M, janela 8192, trunca 0,0%, melhor MLDR da avaliação
    # neutra (98,81) com 54% dos parâmetros do bge.
    #
    # A pergunta que estes dois JUNTOS respondem: o @1 de 63,2% vem do MODELO ou da
    # JANELA? O mmarco trunca 27,2% dos pares e o gte trunca 0,0% — o gte lê texto
    # que o mmarco nunca vê. Se truncar o gte em 512 derrubar o @1 para perto de
    # 47%, o ganho era a JANELA (e o bge, também 8192, teria o mesmo). Se segurar,
    # é o MODELO.
    #
    # fp32, e não fp16 (§41): nesta CPU (AVX2+VNNI, sem FP16 de hardware) fp32 é
    # 4,6x mais rápido que fp16. O `gte8192` em DISPONIVEIS foi medido em fp16 —
    # mesma rede, outro custo.
    {"nome": "gte-fp32-8192", "modelo": GTE, "rerank": True, "maxlen": 0,
     "trust": True, "ce_kw": {"model_kwargs": {"dtype": "float32"}}},
    {"nome": "gte-fp32-t512", "modelo": GTE, "rerank": True, "maxlen": 512,
     "trust": True, "ce_kw": {"model_kwargs": {"dtype": "float32"}}},
]

DISPONIVEIS = [
    {"nome": "sem-rerank",    "modelo": None,   "rerank": False, "maxlen": 0,      "trust": False, "ce_kw": {}},
    {"nome": "mmarco512",     "modelo": MMARCO, "rerank": True,  "maxlen": 0,      "trust": False, "ce_kw": {}},
    {"nome": "gte8192",       "modelo": GTE,    "rerank": True,  "maxlen": 0,      "trust": True,  "ce_kw": {}},
    {"nome": "horizon-sm384", "modelo": HORIZON_S, "rerank": True, "maxlen": 384,  "trust": True,  "ce_kw": {}},
    {"nome": "jina1024",      "modelo": JINA,   "rerank": True,  "maxlen": 1024,    "trust": True,
     # `use_flash_attn` é lido do CONFIG pelo código do jina
     # (get_use_flash_attn(config)), não do __init__ — passar em model_kwargs dá
     # TypeError. CrossEncoder só repassa por config_kwargs/model_kwargs.
     "ce_kw": {"config_kwargs": {"use_flash_attn": False}}},
    {"nome": "bge2048",       "modelo": BGE,    "rerank": True,  "maxlen": JANELA, "trust": False, "ce_kw": {}},
]

TODOS = ATIVOS + DISPONIVEIS          # para o resumo, que lê o que está no JSON

# Descartados de vez (não entram nem por variável):
#   horizon-bs512 (§38) — truncava 30,0% a 450 palavras com 560M de peso, sem
#   nenhuma vantagem medida sobre jina/bge. As linhas dele ficam em sweep.json
#   como registro histórico.
DESCARTADOS = {"horizon-bs512"}

# Seleção explícita, para re-medir um modelo já pausado:
#   EPIDEMAI_SWEEP_RERANKERS=mmarco512,sem-rerank python experiments/exp_chunk.py
_SO = [s.strip() for s in os.environ.get("EPIDEMAI_SWEEP_RERANKERS", "").split(",") if s.strip()]
if _SO:
    SELECIONADOS = [rr for rr in TODOS if rr["nome"] in _SO]
    if not SELECIONADOS:
        raise SystemExit(f"EPIDEMAI_SWEEP_RERANKERS não casou com nada: {sorted(_SO)}")
else:
    SELECIONADOS = ATIVOS


def indexar_com(tamanho: int, workdir: Path) -> Path:
    """Reindexa num diretório isolado, sem tocar no índice de produção."""
    workdir.mkdir(parents=True, exist_ok=True)
    db = workdir / f"idx_{tamanho}.db"
    if db.exists():
        return db                      # retomada: não reindexa o que já existe
    cache = workdir / "cache"
    cache.mkdir(exist_ok=True)

    import epidemai.indexar as ix
    original = ix.MAX_PAL_CHUNK
    ix.MAX_PAL_CHUNK = tamanho
    ix.MAX_CHARS_CHUNK = max(2000, tamanho * 9)
    try:
        ok = ix.indexar(RAIZ / "docs", db, forcar_emb=False)
    finally:
        ix.MAX_PAL_CHUNK = original
    if not ok:
        raise RuntimeError(f"gate reprovou com MAX_PAL_CHUNK={tamanho}")
    return db


def _retriever(db: Path, cache: Path, rr: dict) -> Retriever:
    cfg = Settings(
        index_db=db, cache_dir=cache,
        rerank_enabled=rr["rerank"],
        cross_encoder_model=rr["modelo"] or MMARCO,
        rerank_max_length=rr["maxlen"],
        rerank_trust_remote=rr["trust"],
    )
    r = Retriever(cfg, carregar_modelo=False)
    r.carregar_embeddings()
    return r


def _trunc_real(r: Retriever, casos, ordens, textos) -> float | None:
    """% de pares (pergunta, chunk) que estouram a janela REAL do cross-encoder.

    §35: o antigo `trunc_pct` contava CARACTERES > 2000, o que media outra coisa
    (dava o mesmo numero para todo reranker no mesmo tamanho). Aqui tokeniza com
    o tokenizer do proprio reranker em uso e compara com a janela dele.

    Devolve None quando nao ha reranker — sem reranker nao existe janela.
    """
    ce = getattr(r, "_ce_model", None)
    if ce is None:
        return None
    tk = ce.tokenizer
    janela = getattr(ce, "max_length", None)
    if not janela or janela > 100_000:          # tokenizer sem model_max_length
        janela = tk.model_max_length
    if not janela or janela > 100_000:
        return None

    cache: dict[str, int] = {}

    def ntok(s: str) -> int:
        if s not in cache:
            cache[s] = len(tk(s, add_special_tokens=False)["input_ids"])
        return cache[s]

    over = total = 0
    for c, ordem in zip(casos, ordens):
        q = ntok(c.pergunta)
        for x in ordem:
            total += 1
            # +2 = [CLS] + [SEP], que o encoder real adiciona ao par
            if q + ntok(textos[x]) + 2 > janela:
                over += 1
    return round(100 * over / max(total, 1), 1)


def medir(r: Retriever, casos) -> dict:
    textos = dict(r.db.execute("SELECT id, texto FROM chunks"))
    ks = (1, 3, 5, 10, 20)
    acertos = {k: 0 for k in ks}
    ordens = []
    trunc_chars = 0
    mrr = 0.0
    t0 = time.perf_counter()
    for c in casos:
        hits = r.buscar(c.pergunta, top_k=20)
        ordem = [h.chunk_id for h in hits]
        ordens.append(ordem)
        gab = set(c.gabarito)
        trunc_chars += sum(1 for x in ordem if len(textos[x]) > 2000)  # proxy legado
        rank = next((i for i, x in enumerate(ordem, 1) if x in gab), None)
        if rank and rank <= 10:
            mrr += 1.0 / rank
        for k in acertos:
            if rank and rank <= k:
                acertos[k] += 1
    dt = time.perf_counter() - t0
    n = len(casos)
    n_ch = len(textos)
    return {
        "chunks": n_ch,
        "recall": {k: round(100 * v / n, 1) for k, v in acertos.items()},
        "mrr@10": round(mrr / n, 3),
        # medicao real, por tokenizer do reranker (§35)
        "trunc_tok_pct": _trunc_real(r, casos, ordens, textos),
        # artefato mantido so para comparacao com as linhas antigas do sweep.json
        "trunc_chars_pct": round(100 * trunc_chars / max(n * 20, 1), 1),
        "ms_por_query": round(1000 * dt / n),
        "total": n_ch,
    }


def _carregar_ce(rr: dict):
    """Constrói o cross-encoder UMA vez e reaproveita entre tamanhos."""
    if not rr["rerank"]:
        return None
    # o jina traz código remoto que importa símbolos movidos no transformers 5.x
    from epidemai.rag.recuperacao.compat import aplicar_shims, consertar_gte
    for s in aplicar_shims():
        print(f"        [shim] {s}")
    from sentence_transformers import CrossEncoder
    kw = dict(rr.get("ce_kw") or {})
    if rr["maxlen"]:
        kw["max_length"] = rr["maxlen"]
    ce = CrossEncoder(rr["modelo"], trust_remote_code=rr["trust"], **kw)
    # o gte precisa de reparo DEPOIS de carregado: buffers persistent=False com lixo
    # (meta device no 5.x) e get_extended_attention_mask removido. Ver §39.
    if "gte-multilingual-reranker-base" in rr["modelo"]:
        for s in consertar_gte(ce.model):
            print(f"        [gte] {s}")
    return ce


def main() -> None:
    work = RAIZ / "data" / "sweep"
    work.mkdir(parents=True, exist_ok=True)
    # GABARITO: usar o que está ALINHADO ao índice de produção. Existiam dois
    # arquivos com as mesmas 24 perguntas e ids diferentes — `perguntas_dominio_v2`
    # casava com o que o retriever devolve (denso@5=84,2%), `perguntas_v2_gabarito`
    # estava deslocado em +1..+4 e media 5,3%. O deslocado foi lido por engano
    # aqui e produziu um sweep inteiro sem sentido antes de ser pego.
    base = RAIZ / "data" / "perguntas_dominio_v2.json"
    producao = RAIZ / "data" / "epidemai.db"

    tamanhos = [int(a) for a in sys.argv[1:]] or TAMANHOS
    saida = work / "sweep.json"
    parcial = json.loads(saida.read_text()) if saida.exists() else []
    por_tam = {p["palavras"]: p for p in parcial}

    def gravar() -> None:
        saida.write_text(json.dumps(parcial, ensure_ascii=False, indent=1),
                         encoding="utf-8")

    print("=" * 96)
    print("  TAMANHO DE CHUNK × RERANKER — perguntas do gabarito, denso-20 -> rerank -> top-k")
    print("=" * 96)

    for tam in tamanhos:
        if tam in por_tam:
            linha = por_tam[tam]
        else:
            linha = {"palavras": tam, "resultados": {}}
            por_tam[tam] = linha
            parcial.append(linha)

        # retomada por (tamanho × reranker): erro conta como faltando, para
        # que um download incompleto seja reprocessado no próximo run.
        faltando = [rr for rr in SELECIONADOS
                    if "erro" in linha["resultados"].get(rr["nome"], {"erro": 1})]
        if not faltando:
            print(f"  {tam:6}  (completo, pulando)")
            continue
        t0 = time.perf_counter()
        db = indexar_com(tam, work)
        gab = work / f"gab_{tam}.json"
        if not gab.exists():
            remapear(producao, db, base, gab)
        casos = carregar_casos(gab)

        for rr in faltando:
            try:
                r = _retriever(db, work / "cache", rr)
                r._ce_model = _carregar_ce(rr)
                res = medir(r, casos)
                r.fechar()
                linha["resultados"][rr["nome"]] = res
                rc = res["recall"]
                print(f"  {tam:6} {rr['nome']:13} chunks={res['chunks']:5} "
                      f"@1={rc[1]:5.1f} @5={rc[5]:5.1f} @10={rc[10]:5.1f} "
                      f"@20={rc[20]:5.1f}  mrr={res['mrr@10']:.3f}  "
                      f"trunc_tok={str(res['trunc_tok_pct']):>5}%  "
                      f"{res['ms_por_query']:5}ms/q")
            except Exception as e:  # noqa: BLE001
                print(f"  {tam:6} {rr['nome']:13} FALHOU: {type(e).__name__}: {str(e)[:60]}")
                linha["resultados"][rr["nome"]] = {"erro": f"{type(e).__name__}: {str(e)[:120]}"}
            gravar()          # grava a cada reranker, não a cada tamanho

        print(f"  {tam:6}  [{time.perf_counter()-t0:.0f}s]")

    _resumo(parcial)


def _rec(recall: dict, k: int) -> float:
    """Lê `recall` aceitando int e str — o JSON grava as chaves como string ("1"),
    mas a medição recém-feita as tem como int. Sem isto o resumo estoura KeyError
    assim que há linhas antigas no arquivo e novas em memória na mesma rodada."""
    return recall.get(k, recall.get(str(k), 0.0))


def _resumo(parcial: list) -> None:
    if not parcial:
        return
    print("\n" + "=" * 96)
    print("  RESUMO — melhor tamanho por reranker (critério: @1, desempate @5)")
    print("=" * 96)
    for rr in TODOS:
        nome = rr["nome"]
        cand = [(p["palavras"], p["resultados"].get(nome)) for p in parcial]
        cand = [(t, r) for t, r in cand if r and "erro" not in r]
        if not cand:
            continue
        melhor = max(cand, key=lambda kv: (_rec(kv[1]["recall"], 1), _rec(kv[1]["recall"], 5)))
        print(f"  {nome:12} -> {melhor[0]} palavras  "
              f"(@1={_rec(melhor[1]['recall'], 1)}%, @5={_rec(melhor[1]['recall'], 5)}%)")


if __name__ == "__main__":
    main()
