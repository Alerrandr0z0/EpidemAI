from epidemai.rag.geracao.guard import CitationGuard


def test_decimal_com_ponto_nao_e_lastreado_por_inteiros_separados():
    guard = CitationGuard("Administrar 12 mg e reavaliar em 5 dias. [Fonte 1]")
    veredito = guard.verificar("Administrar 12.5 mg. [Fonte 1]")
    assert not veredito.aprovado
    assert veredito.numeros_sem_lastro == ["12.5"]
