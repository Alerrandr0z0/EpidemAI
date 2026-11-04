"""
RETRIEVAL HÍBRIDO — CARACTERIZAÇÃO
==================================

Cobre a parte da `Retriever` que é lógica pura e determinística: RRF,
dedup, backmatter, normalização e o snapshot do corpus. Nenhum modelo é
carregado (`carregar_modelo=False`), então o arquivo inteiro roda em ~0,1 s
mesmo com `torch` no ambiente.

O que **não** está aqui, e por quê: recall (@1/@3/@5) e cobertura de pool.
Esses são números de 29 perguntas com gabarito pré-escrito e vivem em
`data/sweep/*.json`, medidos por `exp_fronteira*.py`. Um teste que reconta
rank sobre 7 linhas sintéticas não mede recall — mede a minha imaginação.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import LINHAS

from epidemai.retrieval import RetrievalTrace, Retriever, consulta_ancora


# --------------------------------------------------------------------------
# Âncora de consulta — ponte para o vocabulário do corpus
# --------------------------------------------------------------------------
class TestAncora:
    """A âncora só dispara em gatilhos estreitos; o holdout não pode mudar."""

    def test_janela_de_oportunidade_traz_beneficio_precoce(self):
        q = "Qual a conduta e a janela de oportunidade do oseltamivir?"
        ancora = consulta_ancora(q)
        assert ancora is not None
        assert "benefício terapêutica precoce" in ancora
        assert "até cinco dias" in ancora

    def test_shift_traz_variacoes_antigenicas(self):
        ancora = consulta_ancora("Explique o shift antigênico do influenza.")
        assert ancora is not None
        assert "variações antigênicas" in ancora

    def test_rearranjo_genomico_tambem_dispara(self):
        ancora = consulta_ancora(
            "Como ocorre o rearranjo genômico do influenza?")
        assert ancora is not None and "variações antigênicas" in ancora

    def test_sem_gatilho_nao_tem_ancora(self):
        assert consulta_ancora(
            "Qual o prazo para notificar um caso de SRAG?") is None


# --------------------------------------------------------------------------
# RRF — Cormack et al. 2009, k=60
# --------------------------------------------------------------------------
class TestRRF:
    """A fusão é por RANQUE e não por score. Isso é deliberado: BM25 é
    ilimitado e cosseno é limitado a [-1,1], e calibrar uma escala comum
    entre os dois é um parâmetro mais a afinar. `rrf_k=60` é o default
    medido como near-optimal."""

    def test_k_60(self, retriever):
        assert retriever.cfg.rrf_k == 60

    def test_score_de_um_documento_e_soma_das_fracoes(self, retriever):
        """A fórmula, caracterizada: score = Σ 1/(k + posição), posição
        começando em 1, uma parcela por lista em que o doc apareceu.

        As posições NÃO são fixas no teste — são lidas das listas que a própria
        busca produz. Fixar "bm25=3, denso=1" seria testar o ranking, e o
        ranking é medido pelos experimentos; aqui o que se trava é a fórmula.
        """
        k = retriever.cfg.rrf_k
        bm25 = retriever.buscar_bm25("dengue", retriever.cfg.top_k_denso)
        denso = retriever.buscar_denso("dengue", retriever.cfg.top_k_denso)
        pos = {cid: {} for cid in set(bm25) | set(denso)}
        for nome, lista in (("bm25", bm25), ("denso", denso)):
            for i, cid in enumerate(lista, start=1):
                pos[cid][nome] = i

        for h in retriever.buscar("dengue", top_k=10):
            esperado = sum(1.0 / (k + p) for p in pos[h.chunk_id].values())
            assert h.score == pytest.approx(esperado)

    def test_nunca_dos_lados(self, retriever):
        """O pior caso do RRF é um doc no fim das DUAS listas: 2/(k+N).
        Não é teste de desempenho, é teste de sanidade da escala — o score é
        sempre positivo e sempre < 2/k, o que faz o limiar de
        `SCORE_MINIMO` no empacotamento ser comparável entre documentos."""
        for h in retriever.buscar("dengue", top_k=10):
            assert 0 < h.score < 2 / retriever.cfg.rrf_k

    def test_ordem_e_por_score_decrescente(self, retriever):
        hits = retriever.buscar("dengue", top_k=10)
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_um_chunk_so_aparece_uma_vez(self, retriever):
        hits = retriever.buscar("dengue", top_k=10)
        ids = [h.chunk_id for h in hits]
        assert len(ids) == len(set(ids))

    def test_origens_registram_as_duas_listas(self, retriever):
        hits = {h.chunk_id: h.origens for h in retriever.buscar("dengue", top_k=10)}
        um = next(v for v in hits.values() if len(v) == 2)
        assert set(um) == {"bm25", "denso"}


# --------------------------------------------------------------------------
# Filtros do pool — §51
# --------------------------------------------------------------------------
class TestBackmatter:
    """139 chunks (6,3% do corpus) são seção de referências/sumário do PDF, e
    ZERO deles é resposta de qualquer uma das 19 perguntas. Deixá-los no pool
    faz o reranker gastar score e o prompt gastar prefill com citação."""

    @pytest.mark.parametrize("cid,esperado", [(3, True), (7, True), (1, False)])
    def test_reconhece(self, retriever, cid, esperado):
        assert retriever._eh_backmatter(cid) is esperado

    def test_remove_do_ordem(self, retriever):
        for cid in retriever._sem_backmatter([1, 3, 4, 7]):
            assert cid not in (3, 7)

    def test_default_ligado(self, retriever):
        assert retriever.cfg.pool_sem_backmatter is True

    def test_normaliza_acentos(self, retriever):
        """`REFERÊNCIAS` precisa casar com `referencias` — o `_normalizar`
        tira o acento por NFKD."""
        assert retriever._normalizar("REFERÊNCIAS") == "referencias"
        assert retriever._normalizar("Lista de Siglas") == "lista de siglas"


class TestDedup:
    """§50.10: tirar 1,9 par por consulta e subir o @3 de 84,2 para 89,5.
    Gêmeos disputam vaga no prompt."""

    def test_gemeo_some_mantendo_o_primeiro(self, retriever):
        # 1 e 2 são o mesmo corpo; 5 e 7 também.
        assert retriever._sem_duplicatas([1, 2, 4]) == [1, 4]
        assert retriever._sem_duplicatas([5, 7]) == [5]

    def test_ordem_e_preservada(self, retriever):
        assert retriever._sem_duplicatas([4, 1, 2]) == [4, 1]

    def test_nada_e_removido_por_enquanto(self, retriever):
        assert retriever._sem_duplicatas([1, 2]) == [1]

    def test_default_ligado(self, retriever):
        assert retriever.cfg.pool_dedup is True


# --------------------------------------------------------------------------
# Normalização
# --------------------------------------------------------------------------
class TestNormalizar:
    def test_tira_acento_e_pontuacao(self, retriever):
        assert retriever._normalizar("Leptospirose,çal.") == "leptospirose cal "

    def test_tira_citacao_incorporada(self, retriever):
        """A citação do PDF vem grudada no texto do chunk. Sem removê-la, dois
        chunks do mesmo trecho com a mesma citação normalizam para o mesmo
        lugar."""
        assert retriever._normalizar("12 casos (BRASIL, 2024)") == "12 casos "

    def test_espaco_duplo_vira_um(self, retriever):
        assert retriever._normalizar("a   b\n\tc") == "a b c"

    def test_nao_faz_strip(self, retriever):
        """Caracterizado porque `_eh_backmatter` compara o resultado contra um
        `frozenset` de títulos SEM espaço nas pontas.

        Funciona hoje porque os títulos reais (`REFERÊNCIAS`, `Lista de
        Siglas`) não têm pontuação no fim — pontuação vira espaço, e
        `"referencias "` não casa com `"referencias"`. É uma dependência
        silenciosa: um chunk cujo título seja `REFERÊNCIAS.` deixaria de ser
        reconhecido como backmatter. Não corrigido aqui porque mudar
        `_normalizar` muda a chave do dedup e, portanto, o @3/@5.
        """
        assert retriever._normalizar("REFERÊNCIAS") == "referencias"
        assert retriever._normalizar("REFERÊNCIAS.") == "referencias "


# --------------------------------------------------------------------------
# O snapshot do corpus
# --------------------------------------------------------------------------
class TestSnapshotCorpus:
    """O `_corpus()` foi extraído em 2026-10-17. Antes o mesmo
    `SELECT texto FROM chunks ORDER BY id` rodava em quatro lugares, e nada
    mantinha `self._ids` alinhado com `self._V` — um `ORDER BY` divergente
    daria similaridade de outro chunk, sem aviso nenhum.
    """

    def test_ids_e_textos_vem_do_mesmo_scan(self, retriever):
        ids, textos = retriever._corpus()
        assert ids == [linha[0] for linha in LINHAS]
        assert len(ids) == len(textos)
        assert ids == sorted(ids)

    def test_e_memoizado(self, retriever):
        """Um segundo call tem que ser o MESMO objeto: se alguém voltar a ler
        do banco, a identidade falha e o teste acusa."""
        assert retriever._corpus()[0] is retriever._corpus()[0]

    def test_hash_depende_so_do_texto(self, retriever, db):
        """Trocar `titulo` não invalida o cache de embeddings; trocar `texto`
        invalida. O embed só vê `texto`, então invalidar por outro campo
        custaria um re-encode de 4 minutos sem ganho."""
        import sqlite3

        h1 = retriever._corpus_hash()
        # A conexão do Retriever é `mode=ro` (de propósito: o serviço nunca
        # escreve no índice). O UPDATE sai por uma segunda conexão.
        escrita = sqlite3.connect(db)

        escrita.execute("UPDATE chunks SET titulo='OUTRO' WHERE id=1")
        escrita.commit()
        retriever._corpus_cache = None          # força releitura
        assert retriever._corpus_hash() == h1

        escrita.execute("UPDATE chunks SET texto='MUDOU' WHERE id=1")
        escrita.commit()
        retriever._corpus_cache = None
        assert retriever._corpus_hash() != h1
        escrita.close()


# --------------------------------------------------------------------------
# O caminho de score compartilhado (correção de 2026-10-17)
# --------------------------------------------------------------------------
class TestScoreCompartilhado:
    """Antes, `buscar_denso` e `_similaridade` faziam cada um
    `self._V @ self._vetor_query(pergunta)`, e o `_vetor_query` inclui o encode
    da pergunta (~30 ms de inferência em CPU). O comentário dizia que a
    memoização existia para não pagar isso duas vezes — mas `buscar_denso`
    nunca consultava a memoização. Agora os dois passam por `_scores_brutos`.
    """

    @pytest.fixture
    def com_matriz(self, retriever):
        """O `retriever` do conftest já vem com matriz identidade; aqui só
        confirma que o caminho de score é o mesmo objeto memoizado."""
        assert retriever._V is not None
        return retriever

    def test_mesma_pergunta_da_o_mesmo_vetor(self, com_matriz):
        a = com_matriz._scores_brutos("dengue")
        b = com_matriz._scores_brutos("dengue")
        assert a is b

    def test_pergunta_diferente_recalcula(self, com_matriz):
        assert com_matriz._scores_brutos("outra") is not com_matriz._scores_brutos("dengue")

    def test_similaridade_e_derivada_do_mesmo_vetor(self, com_matriz):
        """Se `_similaridade` refizesse o produto, os dois divergiriam na
        terceira casa e o rank do caminho `fusao != rrf` viraria outro."""
        bruto = com_matriz._scores_brutos("dengue")
        sim = com_matriz._similaridade("dengue")
        for i, cid in enumerate(com_matriz._ids):
            assert sim[cid] == pytest.approx(float(bruto[i]))

    def test_o_encode_da_pergunta_roda_uma_vez(self, com_matriz):
        """O teste que faltava quando a memoização era decorativa."""
        chamadas = []
        com_matriz._vetor_query = lambda q: (chamadas.append(q), np.zeros(
            len(LINHAS), dtype=np.float32))[1]
        com_matriz.buscar_denso("dengue", 3)
        com_matriz._similaridade("dengue")
        assert chamadas == ["dengue"]


class TestFiltroTopico:
    def test_incompativel_srag_com_dengue_e_tuberculose(self, retriever):
        retriever._capitulo_cache = {
            1: "influenza sazonal",
            2: "dengue, chikungunya e zika",
            3: "tuberculose",
            4: "vigilância das síndromes gripais",
        }
        assert retriever._eh_incompativel_com_topico(1, "SRAG") is False
        assert retriever._eh_incompativel_com_topico(4, "SRAG") is False
        assert retriever._eh_incompativel_com_topico(2, "SRAG") is True
        assert retriever._eh_incompativel_com_topico(3, "SRAG") is True
        assert retriever._eh_incompativel_com_topico(2, None) is False

    def test_incompativel_dengue_com_influenza(self, retriever):
        retriever._capitulo_cache = {
            1: "influenza sazonal",
            2: "dengue, chikungunya e zika",
        }
        assert retriever._eh_incompativel_com_topico(2, "Dengue") is False
        assert retriever._eh_incompativel_com_topico(1, "Dengue") is True


def test_trace_observa_estagios_sem_mudar_resultado(retriever):
    sem_trace = retriever.buscar("tratamento da dengue")
    trace = RetrievalTrace()

    com_trace = retriever.buscar("tratamento da dengue", trace=trace)

    assert [h.chunk_id for h in com_trace] == [h.chunk_id for h in sem_trace]
    assert trace.pool_rerank
    assert trace.rerank == [h.chunk_id for h in com_trace]


class _ModeloEmbeddingFalso:
    def __init__(self):
        from types import SimpleNamespace
        self.tokenizer = SimpleNamespace(name_or_path="tokenizer-teste", init_kwargs={})
        self.calls = 0

    def encode(self, docs, **kwargs):
        self.calls += 1
        return np.ones((len(docs), 3), dtype=np.float32)


def test_cache_sem_manifesto_e_recalculado(retriever):
    import json

    modelo = _ModeloEmbeddingFalso()
    retriever._emb_model = modelo
    retriever._V = None
    cache = retriever._chave_cache(retriever.cfg.embedding_model.split("/")[-1])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, np.zeros((len(LINHAS), 3)))

    retriever.carregar_embeddings()

    assert modelo.calls == 1
    assert np.all(retriever._V == 1)
    manifesto = json.loads(cache.with_suffix(".json").read_text())
    assert manifesto["tokenizer_revision"] == "unknown"


@pytest.mark.parametrize("campo", [
    "corpus_hash", "embedding_model", "embedding_revision", "tokenizer_name",
    "tokenizer_class", "tokenizer_revision", "embed_max_length", "normalizacao",
])
def test_manifesto_divergente_invalida_cache(retriever, campo):
    import json

    modelo = _ModeloEmbeddingFalso()
    retriever._emb_model = modelo
    retriever._V = None
    retriever.carregar_embeddings()
    cache = retriever._chave_cache(retriever.cfg.embedding_model.split("/")[-1])
    manifesto_path = cache.with_suffix(".json")
    manifesto = json.loads(manifesto_path.read_text())
    manifesto[campo] = "incompatível"
    manifesto_path.write_text(json.dumps(manifesto))
    retriever._V = None

    retriever.carregar_embeddings()

    assert modelo.calls == 2


def test_cache_com_manifesto_correto_e_reutilizado(retriever):
    modelo = _ModeloEmbeddingFalso()
    retriever._emb_model = modelo
    retriever._V = None
    retriever.carregar_embeddings()
    retriever._V = None

    retriever.carregar_embeddings()

    assert modelo.calls == 1
    assert np.all(retriever._V == 1)


def test_ancora_mapeia_indicacao_vacinal_para_a_secao_do_corpus():
    from epidemai.retrieval import consulta_ancora

    esperado = "indicação vacina influenza"
    assert consulta_ancora("Quem tem direito à vacina contra influenza?") == esperado
    assert consulta_ancora(
        "Quais grupos de risco devem ser vacinados contra influenza?") == esperado
    assert consulta_ancora("Qual o prazo para notificar um caso de SRAG?") is None
