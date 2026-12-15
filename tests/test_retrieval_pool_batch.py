from pathlib import Path
import pytest
from epidemai.core.config import Settings


def test_pool_convexo_filtra_backmatter_e_duplicatas(retriever):
    from dataclasses import replace
    from epidemai.rag.recuperacao.retriever import RetrievalTrace

    retriever.cfg = replace(retriever.cfg, top_k_pool=10, top_k_denso=5)
    trace = RetrievalTrace()
    retriever.buscar("dengue", trace=trace)
    assert 3 not in trace.filtrado
    assert 7 not in trace.filtrado
    assert 3 not in trace.pool
    assert 7 not in trace.pool


def test_pool_respeita_top_k_pool_e_sem_corte(retriever):
    from dataclasses import replace
    from epidemai.rag.recuperacao.retriever import RetrievalTrace

    retriever.cfg = replace(retriever.cfg, top_k_pool=2)
    trace = RetrievalTrace()
    retriever.buscar("dengue", trace=trace)
    assert len(trace.pool) <= 2

    retriever.cfg = replace(retriever.cfg, top_k_pool=0)
    trace_full = RetrievalTrace()
    retriever.buscar("dengue", trace=trace_full)
    assert trace_full.pool == trace_full.filtrado


@pytest.mark.integration
def test_regressao_acuracia_21_casos_com_pool_20():
    import json
    from epidemai.rag.pipeline import RagPipeline
    from epidemai.rag.recuperacao.retriever import RetrievalTrace

    cfg = Settings(index_db=Path("data/epidemai.db"))
    assert cfg.top_k_pool == 20

    pipeline = RagPipeline(cfg, carregar_modelo=False)
    retriever = pipeline._retriever
    retriever.carregar_embeddings()

    todos = json.loads(Path("data/perguntas_dominio_v2.json").read_text())
    casos = [c for c in todos if not c.get("excluir")]
    assert len(casos) == 21

    acc3, acc5, ctx_acc = 0, 0, 0
    ouro_no_contexto: dict[str, set[int]] = {}
    for c in casos:
        trace = RetrievalTrace()
        hits = pipeline.recuperar(c["pergunta"], trace=trace)
        pipeline._empacotar(c["pergunta"], hits, trace=trace)
        gold = set(c["gabarito"])
        assert len(trace.pool) <= cfg.top_k_pool
        if gold & set(h.chunk_id for h in hits[:3]):
            acc3 += 1
        if gold & set(h.chunk_id for h in hits[:5]):
            acc5 += 1
        ouro_no_contexto[c["pergunta"]] = gold & set(trace.contexto)
        if ouro_no_contexto[c["pergunta"]]:
            ctx_acc += 1

    assert acc3 >= 19
    assert acc5 >= 20
    assert ctx_acc == 21
    assert 126 in ouro_no_contexto[
        "Quando o paciente com SRAG deve ser coletado para teste?"]
    assert 1398 in ouro_no_contexto[
        "Qual a definição de caso de dengue no Brasil?"]
