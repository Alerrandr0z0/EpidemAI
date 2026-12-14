"""Testes de propriedades com Hypothesis para CitationGuard e montagem de contexto."""
from __future__ import annotations

import re
from hypothesis import given, strategies as st

from epidemai.rag.geracao.contexto import _fechar_na_frase, build_context
from epidemai.rag.geracao.guard import CitationGuard
from epidemai.rag.recuperacao.retriever import SearchHit


# Estratégia para números clínicos com unidades comuns
@st.composite
def numeros_clinicos(draw):
    tipo = draw(st.sampled_from(["inteiro", "decimal_ponto", "decimal_virgula", "milhar"]))
    if tipo == "inteiro":
        val = str(draw(st.integers(min_value=1, max_value=99999)))
    elif tipo == "decimal_ponto":
        val = f"{draw(st.integers(min_value=1, max_value=999))}.{draw(st.integers(min_value=1, max_value=99))}"
    elif tipo == "decimal_virgula":
        val = f"{draw(st.integers(min_value=1, max_value=999))},{draw(st.integers(min_value=1, max_value=99))}"
    else:
        val = f"{draw(st.integers(min_value=1, max_value=999))}.{draw(st.integers(min_value=100, max_value=999))}"
    
    unidade = draw(st.sampled_from(["mg", "dias", "casos", "óbitos", "%", "semanas", "horas"]))
    return f"{val} {unidade}", val


@given(dados=numeros_clinicos(), texto_base=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=5, max_size=100))
def test_propriedade_numero_clinico_ausente_no_contexto_reprova(dados, texto_base):
    termo_clinico, valor_cru = dados
    # Contexto puramente textual sem dígitos
    contexto = f"[Fonte 1] Guia de Vigilância\n{texto_base}"
    resposta = f"A recomendação clínica é administrar {termo_clinico}. [Fonte 1]"
    
    guard = CitationGuard(contexto)
    veredicto = guard.verificar(resposta)
    
    assert veredicto.aprovado is False
    assert len(veredicto.numeros_sem_lastro) > 0
    # O valor numérico deve estar na lista de números sem lastro
    assert any(valor_cru.startswith(n) or n in valor_cru for n in veredicto.numeros_sem_lastro)


@given(
    limite=st.integers(min_value=500, max_value=4000),
    tamanhos=st.lists(st.integers(min_value=50, max_value=1500), min_size=1, max_size=10)
)
def test_invariante_empacotamento_nunca_estoura_orcamento(limite, tamanhos):
    hits = [
        SearchHit(
            chunk_id=i,
            score=1.0 / (i + 1),
            titulo="Tit",
            contexto="Ctx",
            corpo="Esta é uma frase clínica completa de teste. " * (tam // 40 + 1),
            guia="Guia",
            capitulo="Cap",
            secao="Sec",
            pagina=1
        )
        for i, tam in enumerate(tamanhos)
    ]
    
    contexto, blocos = build_context(hits, limite_caracteres=limite)
    
    # Soma dos blocos nunca excede o limite estipulado
    soma_blocos = sum(len(b.texto) for b in blocos)
    assert soma_blocos <= limite


@given(
    inteiro=st.integers(min_value=1, max_value=999),
    decimal=st.integers(min_value=1, max_value=99),
    posicao_corte=st.integers(min_value=100, max_value=300)
)
def test_fechar_na_frase_nao_trunca_numero_decimal_na_fronteira(inteiro, decimal, posicao_corte):
    texto = (
        "A incidência observada foi de 100 casos no primeiro período. "
        f"A taxa calculada atingiu {inteiro}.{decimal} por mil habitantes na segunda semana. "
        "Outras informações adicionais foram registradas ao término do estudo."
    )
    resultado = _fechar_na_frase(texto, posicao_corte)
    
    if resultado:
        # Não pode terminar com ponto de número decimal truncado
        assert not re.search(r"\b\d+\.$", resultado)
        # Deve terminar em pontuação válida de fim de frase
        assert resultado[-1] in ".!?"


@given(
    inteiro=st.integers(min_value=1, max_value=999),
    decimal=st.integers(min_value=1, max_value=99),
    posicao_corte=st.integers(min_value=100, max_value=300)
)
def test_fechar_na_frase_com_decimal_virgula_preserva_integridade(inteiro, decimal, posicao_corte):
    texto = (
        "A incidência observada foi de 100 casos no primeiro período. "
        f"A taxa calculada atingiu {inteiro},{decimal} por mil habitantes na segunda semana. "
        "Outras informações adicionais foram registradas ao término do estudo."
    )
    resultado = _fechar_na_frase(texto, posicao_corte)
    if resultado:
        assert not re.search(r"\b\d+,$", resultado)
        assert resultado[-1] in ".!?"

