import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys

import pytest

from dataset_analitico.corpus import lotes_cli


AUDIT_DIR = (
    Path(__file__).resolve().parents[1]
    / "data/dataset_analitico/nlu_unificado/v7/auditoria/avaliacao_300"
)


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.chdir(AUDIT_DIR.parents[5])
    monkeypatch.setattr("sys.dont_write_bytecode", True)
    monkeypatch.setattr("sys.path", list(sys.path))
    return runpy.run_path(str(AUDIT_DIR / "runner.py"))


def row(bid, question, *, role="dev_calibracao", history=None):
    history = history or []
    return {
        "blueprint_id": bid, "papel": role, "model_id": "writer",
        "pergunta_marcada": question, "historico": history,
        "anotacao": {"entrada": {"pergunta": question, "historico": history}},
    }


def test_quarentena_de_par_nao_combina_tentativas(runner):
    a, b = row("a", "Pergunta A"), row("b", "Pergunta B")
    marked = row("b", "Pergunta B", history=[f'<{"PII"} type="DATE" id="1"/>'])
    clean, quarantine = runner["quarantine_masked"](
        {"a": a, "b": marked}, {"p": ["a", "b"]}, {"a": "p", "b": "p"}, 1, 2,
    )
    assert clean == {}
    assert [(r["blueprint_id"], r["reason"]) for r in quarantine] == [
        ("a", "PAR_COM_MARCA_MASCARAMENTO_PII"), ("b", "MARCA_MASCARAMENTO_PII"),
    ]
    assert runner["choose_unit"](["a", "b"], [(1, {"b": b}), (2, clean)]) is None
    assert runner["choose_unit"](["a", "b"], [(2, clean), (3, {"a": a, "b": b})]) == (3, [a, b])


@pytest.mark.parametrize("tamper", ["prompt", "response", "attempt"])
def test_tentativa_verifica_hash_e_numero(runner, tmp_path, tamper):
    role = "dev_calibracao"
    root = AUDIT_DIR / role
    plan = json.loads((root / "plan.json").read_text())
    ids = plan["eligible_batches"][0]
    pair_of = {bid: pair for pair, bids in plan["pairs"].items() for bid in bids}
    d = tmp_path / "t1"
    shutil.copytree(root / "batch-0001" / "t1", d)
    verify = runner["audited_records"]
    verify(d / "accepted.jsonl", plan, ids, 1, pair_of)
    stem = f"{role}_prompt_selecao_t1"
    if tamper == "attempt":
        path = d / f"{stem}.meta.json"
        meta = json.loads(path.read_text())
        path.write_text(json.dumps(meta | {"tentativa": 2}))
    else:
        path = d / (f"{stem}.txt" if tamper == "prompt" else "responses.json")
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Auditoria de processamento inconsistente"):
        verify(d / "accepted.jsonl", plan, ids, 1, pair_of)


def test_exportacao_passa_apenas_cache_do_proprio_split(runner, tmp_path, monkeypatch):
    coverage = tmp_path / "coverage"
    coverage.mkdir()
    cache = coverage / "accepted.jsonl"
    cache.write_text(json.dumps(row("a", "Pergunta")) + "\n")
    calls = []
    monkeypatch.setattr(lotes_cli, "exportar_prompt_lote", lambda **kw: calls.append(kw))
    args = ("export", tmp_path, "dev_calibracao", ["b"], 1, 4, 1, "writer", "judge")
    runner["phase"](*args)
    assert calls[0]["aberturas_de_cache"] == cache
    assert calls[0]["model_id_cache"] == "writer"
    cache.write_text(json.dumps(row("a", "Pergunta", role="holdout_externo")) + "\n")
    with pytest.raises(ValueError, match="Cache de aberturas inválido"):
        runner["phase"](*args)
    assert len(calls) == 1


def test_tentativa_selecionavel_exige_hash_exato_do_prompt(runner, tmp_path):
    role = "dev_calibracao"
    root = AUDIT_DIR / role
    plan = json.loads((root / "plan.json").read_text())
    pair_of = {bid: pair for pair, bids in plan["pairs"].items() for bid in bids}
    d = tmp_path / "t1"
    shutil.copytree(root / "batch-0001" / "t1", d)
    accepted = d / "accepted.jsonl"
    args = (accepted, plan, plan["eligible_batches"][0], 1, pair_of)
    assert runner["audited_records"](*args)
    prompt = (d / f"{role}_prompt_selecao_t1.txt").read_bytes()
    guidance = b"Orientacao adicional"
    (d / "writer-guidance.txt").write_bytes(guidance)
    exit_path = d / "itens.exit.json"
    exit_info = json.loads(exit_path.read_text())
    exit_info["prompt_sha256"] = hashlib.sha256(guidance + b"\n\n" + prompt).hexdigest()
    exit_path.write_text(json.dumps(exit_info))
    with pytest.raises(ValueError, match="Auditoria de processamento inconsistente"):
        runner["audited_records"](*args)
