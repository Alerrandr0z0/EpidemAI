from conftest import hit
from epidemai.rag.geracao.contexto import build_context


def test_separadores_entram_no_orcamento_do_contexto():
    hits = [hit(1, corpo="A" * 100), hit(2, corpo="B" * 100)]
    ilimitado, _ = build_context(hits, limite_caracteres=10000)
    contexto, _ = build_context(hits, limite_caracteres=len(ilimitado) - 1)
    assert len(contexto) <= len(ilimitado) - 1
