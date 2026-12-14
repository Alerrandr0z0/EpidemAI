"""Contextual Chunking: cabeçalho canônico de escopo do chunk (Fase 1)."""
import sqlite3


from epidemai.rag.indexacao.indexar import gate, montar_contexto
from epidemai.rag.contrato_indice import IndexIdentity, calcular_corpus_hash, gravar_identidade

FICHAS_TESTE = {"guia-covid": {"titulo": "Guia de vigilância integrada da Covid-19 e outros vírus respiratórios"}}


def test_cabecalho_completo():
    trilha = ["INFLUENZA SAZONAL", "Manifestações clínicas"]
    esperado = ("[Contexto Clínico: Guia: Guia de vigilância integrada da Covid-19 e outros vírus respiratórios"
                " | Agravo: INFLUENZA SAZONAL | Tipo: SRAG | Seção: Manifestações clínicas]")
    assert montar_contexto("guia-covid", trilha, FICHAS_TESTE) == esperado


def test_capitulo_sem_trilha_completa_e_sem_tipo():
    assert montar_contexto("stem-qualquer", ["Leptospirose"], {}) == \
        "[Contexto Clínico: Guia: stem-qualquer | Seção: Leptospirose]"


def _indice_contextual(*, sem_capitulo=0, alteracao=None):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, guide TEXT, capitulo TEXT, "
               "titulo TEXT, contexto TEXT, n_palavras INTEGER, texto TEXT)")
    rows = []
    for i in range(1, 101):
        capitulo = "" if i <= sem_capitulo else "Dengue"
        titulo = "CONCEITO" if not capitulo else "DIAGNÓSTICO"
        trilha = [capitulo, titulo] if capitulo else [titulo]
        contexto = montar_contexto("guia-teste", trilha, {})
        if i == 100 and alteracao:
            contexto = alteracao(contexto)
        rows.append((i, "guia-teste", capitulo, titulo, contexto, 100,
                     contexto + "\n\ncorpo documental"))
    db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?)", rows)
    gravar_identidade(db, IndexIdentity(
        1, 1, "2026-11-02T00:00:00Z",
        calcular_corpus_hash([(r[0], r[-1]) for r in rows]), 100,
        None, None, None))
    return db


def test_gate_aceita_cabecalho_canonico_reconstruivel():
    assert gate(_indice_contextual()) is True


def test_gate_aceita_secao_simples_explicitamente_permitida():
    assert gate(_indice_contextual(sem_capitulo=1)) is True


def test_gate_reprova_cabecalho_legado():
    assert gate(_indice_contextual(alteracao=lambda _: "guia > Dengue > DIAGNÓSTICO")) is False


def test_gate_reprova_capitulo_divergente_do_contexto():
    assert gate(_indice_contextual(
        alteracao=lambda ctx: ctx.replace("Agravo: Dengue", "Agravo: Influenza")
    )) is False


def test_gate_reprova_cobertura_de_capitulo_abaixo_de_99_por_cento():
    assert gate(_indice_contextual(sem_capitulo=2)) is False


def test_gate_reprova_secao_sem_capitulo_fora_das_excecoes():
    db = _indice_contextual(sem_capitulo=1)
    db.execute("UPDATE chunks SET titulo='SEÇÃO DESCONHECIDA' WHERE id=1")
    assert gate(db) is False
