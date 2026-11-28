import json
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def api(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    return runpy.run_path(str(root / "data/dataset_analitico/nlu_unificado/v7/auditoria/avaliacao_300/reprocessamento.py"))


def test_primeira_tentativa_independe_do_juiz_e_nao_combina_par(api):
    pending = [{"batch": 2, "ids": ["a", "b"]}]
    sources = {(2, 1): {"a"}, (2, 2): {"b"}, (2, 4): {"a", "b"}, (2, 3): {"a", "b"}}
    assert api["first_units"](pending, sources) == [{"batch": 2, "attempt": 3, "ids": ["a", "b"]}]
    with pytest.raises(ValueError, match="Tier 1"):
        api["first_units"](pending, {(2, 1): {"a"}, (2, 2): {"b"}})


def test_selo_detecta_alteracao_e_nao_sobrescreve(api, tmp_path):
    original = tmp_path / "source.json"
    original.write_text('{"ready":true}')
    output = tmp_path / "frozen.json"
    api["create"](output, {"hash": api["sha"](original)})
    token = api["sha"](output)
    assert api["read_frozen"](output, token) == {"hash": api["sha"](original)}
    with pytest.raises(FileExistsError):
        api["create"](output, {})
    output.write_text(json.dumps({"hash": "alterado"}))
    with pytest.raises(ValueError, match="SHA"):
        api["read_frozen"](output, token)


def test_hash_de_origem_alterada_falha(api, tmp_path):
    path = tmp_path / "responses.json"
    path.write_text("{}")
    hashes = api["files_hash"](tmp_path, [path])
    api["check_hashes"](tmp_path, hashes)
    path.write_text('{"wrong":true}')
    with pytest.raises(ValueError, match="SHA de artefato"):
        api["check_hashes"](tmp_path, hashes)


@pytest.mark.parametrize("change", ["ids", "judge", "writer", "blind", "pii", "receipt"])
def test_julgamento_vinculado_ao_par_modelos_e_prompt(api, tmp_path, change):
    from dataset_analitico.corpus import lotes_cli as cli

    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    d = out / "batch"
    d.mkdir(parents=True)
    ids = ["a", "b"]
    marker = "<" + "PII type='DATE'/>"
    rows = [
        {"blueprint_id": i, "model_id": "writer", "pergunta_marcada": "Pergunta", "historico": [],
         "anotacao": {"id": i, "entrada": {"pergunta": "Pergunta", "historico": []}, "componentes": []}}
        for i in ids
    ]
    blind = d / "blind-rt.txt"
    blind.write_text(cli.montar_prompt_round_trip(rows))
    tier = source / "tier.jsonl"
    save = lambda: tier.write_text("".join(json.dumps(r) + "\n" for r in rows))
    save()
    frozen = dict(origins=[dict(batch=1, attempt=1, tier=tier.name, writer="writer")],
                  units=[dict(batch=1, attempt=1, ids=ids)])
    auth = dict(key=d.name, origin=[1, 1], ids=ids, judge=api["JUDGE"],
                prompt_sha256=api["sha"](blind), authorization_id="id")
    assert api["verified_batch"](out, source, frozen, auth) == (d, rows)
    if change == "ids":
        auth["ids"] = ["a"]
    elif change == "judge":
        auth["judge"] = "unexpected"
    elif change == "writer":
        rows[0]["model_id"] = "unexpected"
        save()
    elif change == "pii":
        rows[0]["pergunta_marcada"] = marker
        save()
    elif change == "blind":
        blind.write_text("alterado")
    else:
        (d / "julgamentos.exit.json").write_text(json.dumps(dict(
            model=api["JUDGE"], exit_status=0, prompt_sha256=auth["prompt_sha256"],
            authorization_id="wrong",
        )))
        with pytest.raises(ValueError, match="Execução do juiz"):
            api["audited"](d, rows, auth)
        return
    with pytest.raises(ValueError):
        api["verified_batch"](out, source, frozen, auth)


@pytest.mark.parametrize("approved", [["a", "b"], ["a"], ["a", "b", "historic"]])
def test_reconciliacao_append_only(api, monkeypatch, tmp_path, approved):
    base, source, out = (tmp_path / name for name in ("baseline", "source", "out"))
    (base / "coverage").mkdir(parents=True)
    d = out / "judge"
    d.mkdir(parents=True)
    (d / "judgments.json").write_text("{}")
    path = base / "coverage/accepted.jsonl"
    before = b'{"blueprint_id": "historic",  "model_id": "old"}\n'
    path.write_bytes(before)
    ids = ["a", "b"] if "historic" not in approved else ["a", "b", "historic"]
    auth = dict(origin=[1, 1], ids=ids, judge=api["JUDGE"], prompt_sha256="sha", authorization_id="id")
    frozen = dict(baseline=api["files_hash"](base, [path]), judgments=[auth],
                  units=[dict(batch=1, attempt=1, ids=ids)])
    reconcile = api["reconcile"]
    monkeypatch.setitem(reconcile.__globals__, "verified_batch", lambda *a: (d, []))
    monkeypatch.setitem(reconcile.__globals__, "audited", lambda *a, **kw: [
        dict(blueprint_id=i, model_id="original") for i in approved
    ])
    if approved == ["a", "b"]:
        reconcile(base, source, out, frozen)
        data = (out / "derived/accepted.jsonl").read_bytes()
        assert data.startswith(before) and [json.loads(x)["blueprint_id"] for x in data.splitlines()] == [
            "historic", "a", "b",
        ]
        with pytest.raises(FileExistsError):
            reconcile(base, source, out, frozen)
    else:
        with pytest.raises(ValueError, match="Par incompleto|Sobreposição"):
            reconcile(base, source, out, frozen)
        assert not (out / "derived").exists()
    assert path.read_bytes() == before
