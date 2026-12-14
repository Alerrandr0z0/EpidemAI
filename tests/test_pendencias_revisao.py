import json
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from epidemai.core import telemetria
from epidemai.rag.geracao.guard import CitationGuard

spec = importlib.util.spec_from_file_location(
    "avaliacao_pendencias", Path(__file__).resolve().parents[1] / "experiments/avaliar_evidencia.py"
)
modulo = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = modulo
spec.loader.exec_module(modulo)
avaliar_contexto = modulo.avaliar_contexto


@pytest.mark.parametrize(
    "texto, numero", [("5mg", "5"), ("10ml/kg", "10"), ("7dias", "7"), ("12.5mg", "12.5")]
)
def test_guard_exige_lastro_para_numero_colado_a_unidade(texto, numero):
    resultado = CitationGuard("").verificar(texto)
    assert not resultado.aprovado
    assert resultado.numeros_sem_lastro == [numero]
    assert CitationGuard(texto).verificar(texto).aprovado


@pytest.mark.parametrize(
    "resposta",
    ["dose -5mg", "dose −5mg", "dose-5mg", "dose−5mg", "administrar ½mg", "administrar 1½mg"],
)
def test_guard_nao_confunde_sinais_ou_fracoes_com_outros_valores(resposta):
    assert not CitationGuard("dose 5mg e administrar 1mg").verificar(resposta).aprovado
    assert CitationGuard(resposta).verificar(resposta).aprovado


def test_guard_nao_confunde_fracao_com_inteiros_isolados():
    assert not CitationGuard("1 mg e 2 mg").verificar("administrar 1/2mg").aprovado
    assert CitationGuard("1/2mg").verificar("administrar 1/2mg").aprovado


def test_guard_nao_interpreta_hifen_de_intervalo_como_sinal_negativo():
    guard = CitationGuard("dose de 5 mg ou 10 mg")
    assert guard.verificar("dose de 5-10 mg").aprovado
    assert not guard.verificar("dose de 5-11 mg").aprovado


def test_rubrica_nao_confunde_prazo_com_sufixo_de_outro_numero():
    spans = (("4 semanas ou mais após a infecção inicial",),)
    assert not avaliar_contexto("14 semanas ou mais após a infecção inicial", spans)["completo"]
    assert not avaliar_contexto("1.4 semanas ou mais após a infecção inicial", spans)["completo"]
    assert not avaliar_contexto("-4 semanas ou mais após a infecção inicial", spans)["completo"]
    assert avaliar_contexto("4 semanas ou mais após a infecção inicial", spans)["completo"]


@pytest.mark.parametrize("contexto", ["aplicar 4,5 mg", "aplicar 4.5 mg", "aplicar 4/5 mg"])
def test_rubrica_nao_confunde_inteiro_com_prefixo_decimal(contexto):
    assert not avaliar_contexto(contexto, (("aplicar 4",),))["completo"]


def test_rubrica_de_resposta_nao_aceita_prazo_distinto():
    caso = modulo.CasoResposta("prazo", "14 semanas", "14 semanas", ("4 semanas",), True)
    assert not modulo.avaliar_resposta(caso)["fatos_completos"]


def test_metadados_de_avaliacao_identificam_as_entradas(tmp_path):
    import hashlib
    import sqlite3

    db = tmp_path / "indice.db"
    with sqlite3.connect(db) as conexao:
        conexao.execute("create table documento (texto text)")
    evidencia = tmp_path / "evidencia.json"
    respostas = tmp_path / "respostas.json"
    evidencia.write_text("anotacoes", encoding="utf-8")
    respostas.write_text("respostas", encoding="utf-8")
    metadados = modulo._metadados_entradas(db, evidencia, respostas)
    assert metadados["evidencia_sha256"] == hashlib.sha256(b"anotacoes").hexdigest()
    assert metadados["respostas_sha256"] == hashlib.sha256(b"respostas").hexdigest()
    assert len(metadados["indice_snapshot_sha256"]) == 64


def test_contexto_avaliado_so_e_registrado_quando_autorizado():
    texto = "informação potencialmente sensível"
    assert "contexto" not in modulo._rastrear_contexto(texto, False)
    assert modulo._rastrear_contexto(texto, True)["contexto"] == texto
    assert len(modulo._rastrear_contexto(texto, False)["contexto_sha256"]) == 64


def test_metadados_modelo_incluem_hashes_dos_artefatos(tmp_path):
    import hashlib
    from types import SimpleNamespace

    (tmp_path / "openvino_model_int8.xml").write_bytes(b"modelo")
    cfg = SimpleNamespace(
        embedding_model="emb",
        cross_encoder_model="rerank",
        rerank_engine="openvino",
        openvino_model_dir=tmp_path,
    )
    dados = modulo._metadados_modelos(cfg)
    assert (
        dados["artefatos_sha256"]["openvino_model_int8.xml"]
        == hashlib.sha256(b"modelo").hexdigest()
    )


def test_importar_exportador_nao_altera_caminhos_de_modulos(tmp_path):
    (tmp_path / ".cache/epidemai/export_deps").mkdir(parents=True)
    codigo = "import sys; antes = list(sys.path); import epidemai.rag.recuperacao.openvino_export; assert sys.path == antes"
    subprocess.run(
        [sys.executable, "-c", codigo], env={**os.environ, "HOME": str(tmp_path)}, check=True
    )


@pytest.mark.parametrize("erro", ["prazo_excedido", "ocupado"])
def test_telemetria_preserva_categorias_conhecidas_sem_texto_livre(tmp_path, erro):
    telemetria._registrar(
        tmp_path / "t.jsonl",
        "sal",
        {
            "rota": "deepsearch",
            "selo": "SEM_RESPOSTA",
            "erro": erro,
            "primeiro_delta_s": 0.2,
            "texto": "segredo",
        },
    )
    dados = json.loads(next(tmp_path.glob("t-*.jsonl")).read_text())
    assert dados["rota"] == "deepsearch"
    assert dados["selo"] == "SEM_RESPOSTA"
    assert dados["erro"] == erro
    assert dados["primeiro_delta_s"] == 0.2
    assert "texto" not in dados
