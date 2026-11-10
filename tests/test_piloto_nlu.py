"""Conversão de rascunhos de piloto, nunca de dados reservados."""

from pathlib import Path
import hashlib

import pytest

from experiments.dataset_analitico.piloto_nlu import (
    anotar_rascunho,
    materializar_rascunho,
)
from experiments.dataset_analitico.revisao_cega_nlu import montar_revisao_cega


def test_piloto_tem_40_anotacoes_validas_e_revisao_pendente():
    caminho = Path("data/dataset_analitico/nlu_unificado/v1/piloto/rascunho-pedidos.md")
    anotacoes = anotar_rascunho(caminho.read_text(encoding="utf-8"))
    assert len(anotacoes) == 40
    assert len({a.id for a in anotacoes}) == 40
    global_ = anotacoes[19]
    assert global_.componentes == []
    assert global_.esclarecimento
    historico = anotacoes[7]
    assert historico.entrada.historico == ["Considere os registros notificados em Mossoró."]
    ramificado = anotacoes[9]
    assert len(ramificado.componentes) == 3
    assert ramificado.componentes[1].depende_de == ["c1"]
    assert ramificado.componentes[2].depende_de == ["c1"]
    misto = anotacoes[8]
    assert [c.decisao for c in misto.componentes] == ["executar", "fora_escopo"]
    assert all(a.id.startswith("piloto-") for a in anotacoes)


def test_materializacao_rejeita_hash_alterado_e_nao_sobrescreve(tmp_path):
    origem = Path("data/dataset_analitico/nlu_unificado/v1/piloto/rascunho-pedidos.md")
    sha = hashlib.sha256(origem.read_bytes()).hexdigest()
    destino = tmp_path / "autoria.jsonl"
    with pytest.raises(ValueError, match="hash"):
        materializar_rascunho(origem, destino, sha256_esperado="0" * 64)
    assert not destino.exists()
    assert materializar_rascunho(origem, destino, sha256_esperado=sha)["total"] == 40
    original = destino.read_bytes()
    with pytest.raises(FileExistsError):
        materializar_rascunho(origem, destino, sha256_esperado=sha)
    assert destino.read_bytes() == original


def test_pacote_cego_nao_expoe_alvos_ou_ordem_rotulada():
    caminho = Path("data/dataset_analitico/nlu_unificado/v1/piloto/rascunho-pedidos.md")
    anotacoes = anotar_rascunho(caminho.read_text(encoding="utf-8"))
    casos, mapa = montar_revisao_cega(anotacoes, chave=b"x" * 32)
    assert len(casos) == len(mapa) == 40
    assert set(mapa.values()) == {a.id for a in anotacoes}
    assert all(set(caso) == {"id_cego", "pergunta", "historico"} for caso in casos)
    assert all(caso["id_cego"].startswith("caso-") for caso in casos)
    assert [mapa[caso["id_cego"]] for caso in casos] != [a.id for a in anotacoes]
    with pytest.raises(ValueError, match="chave"):
        montar_revisao_cega(anotacoes, chave=b"curta")
