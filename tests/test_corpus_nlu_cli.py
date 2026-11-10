"""Fixtures sintéticas: não acessam reservas ou modelos reais."""

import hashlib
import json
import subprocess
import sys

import pytest

from experiments.dataset_analitico.contrato_nlu_unificado import AnotacaoNLU
from experiments.dataset_analitico.corpus_nlu_cli import materializar_nlu, validar_lote_nlu
from experiments.dataset_analitico.reserva_nlu import verificar_manifesto


def exemplo(id_, familia):
    return AnotacaoNLU.model_validate({
        "versao": "1.0.0", "id": id_, "familia_id": familia,
        "entrada": {"pergunta": "Conte", "historico": []},
        "componentes": [{"id": "c1", "trecho": {"fonte": "pergunta", "inicio": 0,
                          "fim": 5, "texto": "Conte"}, "decisao": "executar", "depende_de": []}],
        "esclarecimento": None,
    })


def revisao(a, papel):
    return {"id": a.id, "particao": papel, "autor": "a", "revisor": "b",
            "contexto_autor": "contexto-a", "contexto_revisor": "contexto-b",
            "tipo_revisor": "ia", "modelo_revisor": "fixture", "revisao_cega": True,
            "desacordo": False, "componente_indice": "c1", "decisao_ia": "executar",
            "fontes_conferidas": ["fonte-fixture"],
            "anotacao_sha256": hashlib.sha256(a.model_dump_json().encode()).hexdigest()}


def lote():
    a, b = exemplo("a", "f1"), exemplo("b", "f2")
    return [a, b], [revisao(a, "treino"), revisao(b, "desenvolvimento")], {
        "familias": [{"chave_semantica": "f1", "particao": "treino", "fonte": "fonte-fixture"},
                     {"chave_semantica": "f2", "particao": "desenvolvimento", "fonte": "fonte-fixture"}]
    }


def test_validar_lote_confere_fonte_revisao_e_isolamento():
    anotacoes, revisoes, catalogo = lote()
    resultado = validar_lote_nlu(anotacoes, revisoes, catalogo)
    assert not resultado["erros"] and not resultado["pendentes"]
    assert resultado["exploratorios"] == ["a", "b"]
    revisoes[0]["fontes_conferidas"] = []
    assert validar_lote_nlu(anotacoes, revisoes, catalogo)["pendentes"]
    revisoes[0]["fontes_conferidas"] = ["fonte-fixture"]
    catalogo["familias"][1]["chave_semantica"] = "f1"
    assert validar_lote_nlu(anotacoes, revisoes, catalogo)["erros"]


def preparar_base(base):
    base.mkdir()
    anotacoes, revisoes, catalogo = lote()
    for nome, a in zip(("treino.jsonl", "desenvolvimento.jsonl"), anotacoes, strict=True):
        (base / nome).write_text(a.model_dump_json() + "\n", encoding="utf-8")
    (base / "revisoes.json").write_text(json.dumps(revisoes), encoding="utf-8")
    (base / "catalogo.json").write_text(json.dumps(catalogo), encoding="utf-8")


def test_materializacao_segura_sem_abrir_reserva(tmp_path, monkeypatch):
    base, destino = tmp_path / "origem", tmp_path / "saida"
    preparar_base(base)
    (base / "confirmatorio.jsonl").write_text("não ler", encoding="utf-8")
    from pathlib import Path
    original = Path.read_bytes

    def protegido(path):
        assert path.name != "confirmatorio.jsonl"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", protegido)
    resultado = materializar_nlu(base, destino)
    assert resultado["total"] == 2
    for papel in ("treino", "desenvolvimento"):
        manifesto = json.loads((destino / f"manifesto_{papel}.json").read_text())
        assert verificar_manifesto(destino, manifesto, papel=papel) == [destino / f"{papel}.jsonl"]
    assert not (destino / "confirmatorio.jsonl").exists()
    with pytest.raises(ValueError, match="vazio"):
        materializar_nlu(base, destino)


def test_materializacao_recusa_pendencias_sem_gravar(tmp_path):
    base, destino = tmp_path / "origem", tmp_path / "saida"
    preparar_base(base)
    (base / "revisoes.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="pendências"):
        materializar_nlu(base, destino)
    assert not destino.exists()


def test_materializacao_recusa_metadados_excedentes_de_reserva(tmp_path):
    base, destino = tmp_path / "origem", tmp_path / "saida"
    preparar_base(base)
    catalogo = json.loads((base / "catalogo.json").read_text())
    catalogo["familias"].append({"chave_semantica": "reservada", "particao": "confirmatorio",
                                 "fonte": "fonte-fixture"})
    (base / "catalogo.json").write_text(json.dumps(catalogo), encoding="utf-8")
    with pytest.raises(ValueError, match="erros"):
        materializar_nlu(base, destino)
    assert not destino.exists()


def test_cli_validar_rejeita_arquivo_com_particao_trocada(tmp_path):
    base = tmp_path / "origem"
    preparar_base(base)
    primeiro = (base / "treino.jsonl").read_bytes()
    segundo = (base / "desenvolvimento.jsonl").read_bytes()
    (base / "treino.jsonl").write_bytes(segundo)
    (base / "desenvolvimento.jsonl").write_bytes(primeiro)
    processo = subprocess.run([sys.executable, "-m", "experiments.dataset_analitico.corpus_nlu_cli",
                              "validar", str(base)], capture_output=True, text=True, check=False)
    assert processo.returncode != 0


def test_revisao_sem_tipo_explicito_nao_vira_aprovacao_humana():
    anotacoes, revisoes, catalogo = lote()
    revisoes[0].pop("tipo_revisor")
    revisoes[0].pop("decisao_ia")
    revisoes[0]["decisao_humana"] = "executar"
    resultado = validar_lote_nlu(anotacoes, revisoes, catalogo)
    assert "a" not in resultado["aprovados"]
    assert "a" not in resultado["exploratorios"]
    assert any(p["id"] == "a" for p in resultado["pendentes"] + resultado["erros"])


def test_fonte_pendente_nao_aparece_como_revisao_liberada():
    anotacoes, revisoes, catalogo = lote()
    revisoes[0]["fontes_conferidas"] = []
    resultado = validar_lote_nlu(anotacoes, revisoes, catalogo)
    assert any(p["id"] == "a" for p in resultado["pendentes"])
    assert "a" not in resultado["exploratorios"]
    assert "a" not in resultado["revisoes_cadeia"]
    assert "b" in resultado["exploratorios"]


def test_contextos_iguais_com_espacos_nao_sao_independentes():
    anotacoes, revisoes, catalogo = lote()
    revisoes[0]["contexto_autor"] = "sessao-1"
    revisoes[0]["contexto_revisor"] = " sessao-1 "
    resultado = validar_lote_nlu(anotacoes, revisoes, catalogo)
    assert "a" not in resultado["exploratorios"]
    assert any(p["id"] == "a" for p in resultado["pendentes"])
