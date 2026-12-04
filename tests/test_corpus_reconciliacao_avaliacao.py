import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys
from types import SimpleNamespace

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


def test_autoriza_apenas_pendentes_e_tentativa_nova(runner, tmp_path, monkeypatch):
    role = "holdout_externo"
    plan = {"role": role, "judge": runner["JUDGE"], "eligible_batches": [["a", "b", "c"]],
            "pairs": {"p": ["a", "b"]}}
    d = tmp_path / "batch-0001/t2"
    (d.parent / "t1").mkdir(parents=True)
    register = runner["authorize_pending"]
    monkeypatch.setitem(register.__globals__, "collect", lambda *a, **kw: {
        "missing_units": [{"batch": 1, "pair": "p", "ids": ["a", "b"]}],
    })
    for ids in (["a"], ["a", "b", "c"]):
        with pytest.raises(ValueError):
            register(tmp_path, plan, 1, 2, ids)
        assert not d.exists()
    with pytest.raises(ValueError):
        register(tmp_path, plan | {"role": "dev_calibracao"}, 1, 2, ["a", "b"])
    register(tmp_path, plan, 1, 2, ["b", "a"])
    meta = runner["pending_authorization"](d, plan, 1, 2)
    assert meta["blueprint_ids"] == ["a", "b"]
    assert meta["judge"] == "openai/gpt-6.1-sol#low"
    with pytest.raises(ValueError):
        register(tmp_path, plan, 1, 2, ["a", "b"])


def test_autoriza_dupla_sol_explicita_sem_alterar_plano(runner, tmp_path, monkeypatch):
    plan = {"role": "holdout_externo", "writer": runner["WRITER"], "judge": runner["JUDGE"],
            "eligible_batches": [["a", "b"]], "pairs": {"p": ["a", "b"]}}
    register = runner["authorize_pending"]
    monkeypatch.setitem(register.__globals__, "collect", lambda *a, **kw: {
        "missing_units": [{"batch": 1, "pair": "p", "ids": ["a", "b"]}],
    })
    both = {"writer": "openai/gpt-6.1-sol#low", "judge": "openai/gpt-6.2-sol#low"}
    for wrong in (both | {"writer": runner["WRITER"]}, both | {"judge": runner["PENDING_JUDGE"]}):
        with pytest.raises(ValueError):
            register(tmp_path, plan, 1, 1, ["a", "b"], **wrong)
    with pytest.raises(ValueError):
        register(tmp_path, plan, 1, 1, ["a"], **both)
    register(tmp_path, plan, 1, 1, ["a", "b"], **both)
    d = tmp_path / "batch-0001/t1"
    auth = runner["pending_authorization"](d, plan, 1, 1)
    assert {key: auth[key] for key in both} == both
    assert plan["writer"] == runner["WRITER"]
    (d / runner["AUTHORIZATION"]).write_text(json.dumps(auth | {"writer": runner["WRITER"]}))
    with pytest.raises(ValueError):
        runner["pending_authorization"](d, plan, 1, 1)


@pytest.mark.parametrize("changed", ["model", "prompt_sha256", "authorization_id", "ids"])
def test_redator_pendente_vincula_execucao_e_resposta_ao_par(runner, tmp_path, changed):
    writer = runner["PENDING_WRITER"]
    auth = {"authorization_id": "auth"}
    receipt = dict(exit_status=0, model=writer, prompt_sha256="sha", authorization_id="auth")
    response = {"itens": [{"blueprint_id": "a"}, {"blueprint_id": "b"}]}
    (tmp_path / "responses.json").write_text(json.dumps(response))
    (tmp_path / "itens.events.jsonl").write_text(json.dumps(
        {"type": "text", "sessionID": "s", "part": {"text": json.dumps(response)}},
    ))
    verify = runner["verify_pending_writer_execution"]
    verify(tmp_path, receipt, writer, "sha", auth, ["a", "b"])
    ids = ["a", "b"]
    if changed == "ids":
        ids = ["a"]
    else:
        receipt[changed] = "wrong"
    with pytest.raises(ValueError):
        verify(tmp_path, receipt, writer, "sha", auth, ids)


@pytest.mark.parametrize("tamper", ["model", "authorization_id", "prompt_sha256", "judgments", "blind"])
def test_julgamento_pendente_verifica_execucao(runner, tmp_path, tamper):
    records = [{"anotacao": {"id": "a", "entrada": {"pergunta": "Pergunta?", "historico": []},
                             "componentes": []}}]
    blind = lotes_cli.montar_prompt_round_trip(records)
    auth = {"judge": runner["PENDING_JUDGE"], "authorization_id": "test-id"}
    receipt = dict(model=auth["judge"], authorization_id=auth["authorization_id"], exit_status=0,
                   prompt_sha256=hashlib.sha256(blind.encode()).hexdigest())
    judgments = {"julgamentos": [{"id": "a"}]}
    paths = {name: tmp_path / name for name in (
        "blind-rt.txt", "julgamentos.exit.json", "judgments.json", "julgamentos.events.jsonl",
    )}
    paths["blind-rt.txt"].write_text(blind)
    paths["julgamentos.exit.json"].write_text(json.dumps(receipt))
    paths["judgments.json"].write_text(json.dumps(judgments))
    paths["julgamentos.events.jsonl"].write_text(json.dumps(
        {"type": "text", "sessionID": "s", "part": {"text": json.dumps(judgments)}},
    ))
    verify = runner["verify_pending_judgment"]
    verify(tmp_path, records, auth)
    if tamper == "judgments":
        paths["judgments.json"].write_text('{"julgamentos":[]}')
    elif tamper == "blind":
        paths["blind-rt.txt"].write_text("pista\n" + blind)
    else:
        paths["julgamentos.exit.json"].write_text(json.dumps(receipt | {tamper: "wrong"}))
    with pytest.raises(ValueError):
        verify(tmp_path, records, auth)


def test_collect_preserva_historico_e_rejeita_sobreposicao(runner, tmp_path, monkeypatch):
    plan = {"role": "holdout_externo", "judge": runner["JUDGE"], "goal": 3,
            "eligible_batches": [["a", "b", "c"]], "pairs": {"p": ["a", "b"]}}
    collect = runner["collect"]
    def records(path, *_):
        ids = legacy_ids if path.parent.name == "t1" else ["a", "b"]
        return {bid: row(bid, "Pergunta", role=plan["role"]) for bid in ids}

    legacy_ids = ["c"]
    monkeypatch.setitem(collect.__globals__, "audited_records", records)
    d = tmp_path / "batch-0001/t1"
    d.mkdir(parents=True)
    (d / "accepted.jsonl").touch()
    runner["authorize_pending"](tmp_path, plan, 1, 2, ["a", "b"])
    (d.parent / "t2/accepted.jsonl").touch()
    status = collect(tmp_path, plan, dry_run=True)
    pair, legacy = status["selected_units"]
    assert status["accepted"] == 3 and pair["judge"] == runner["PENDING_JUDGE"]
    assert legacy["ids"] == ["c"] and legacy["attempt"] == 1 and "judge" not in legacy
    assert not (tmp_path / "coverage").exists()
    legacy_ids.extend(["a", "b"])
    with pytest.raises(ValueError, match="já aprovada"):
        collect(tmp_path, plan)


def test_orientacao_integrada_ao_prompt_e_verificada_no_processamento(runner, tmp_path, monkeypatch):
    role = "holdout_externo"
    bps = lotes_cli.carregar_blueprints_papel(role)
    pair = [b for b in bps if b.par_minimo_id == "pm_holdout_externo_0009"]
    assert len(pair) == 2
    kwargs = dict(papel=role, ids_csv=",".join(b.blueprint_id for b in pair), blueprints=bps)
    default, default_meta = lotes_cli.exportar_prompt_lote(**kwargs, saida_dir=tmp_path / "base")
    guidance = "Em cada membro, faça c1 e c2 retomarem c0 separadamente."
    attempt_dir = tmp_path / "batch-0001/t1"
    prompt, meta = lotes_cli.exportar_prompt_lote(**kwargs, saida_dir=attempt_dir, orientacao_redator=guidance)
    base_info, info = (json.loads(p.read_text()) for p in (default_meta, meta))
    assert "orientacao_redator_sha256" not in base_info
    assert default.read_bytes() == lotes_cli.montar_prompt_lote_realizacao(pair).encode()
    assert guidance not in default.read_text() and guidance in prompt.read_text()
    assert info["prompt_hash"] == base_info["prompt_hash"]
    assert info["prompt_sha256"] == hashlib.sha256(prompt.read_bytes()).hexdigest()
    assert info["orientacao_redator_sha256"] == hashlib.sha256(guidance.encode()).hexdigest()
    args = (tmp_path, role, info["blueprint_ids"], 1, 1, 1, "writer", "judge")
    runner["phase"]("export", *args, orientacao_redator=guidance)
    sent = []
    monkeypatch.setitem(runner["phase"].__globals__, "model_call",
                        lambda directory, message, model, *args, **kwargs: sent.append((message, model)))
    runner["phase"]("write", *args, profile=tmp_path)
    assert len(sent) == 1 and sent[0][1] == "writer"
    assert hashlib.sha256(sent[0][0].encode()).hexdigest() == info["prompt_sha256"]
    checks = dict(
        papel=role, idx_lote=None, tentativa=1, caminho_meta=meta,
        mapa_disponiveis={b.blueprint_id: b for b in bps},
        prompt_hash_atual=lotes_cli.calcular_prompt_hash_instrucoes(),
        caminho_auditoria=tmp_path / "audit.json",
    )
    assert lotes_cli._validar_sidecar_e_auditoria(**checks) == info
    prompt.write_bytes(prompt.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="PROMPT_TXT_ALTERADO"):
        lotes_cli._validar_sidecar_e_auditoria(**checks)
    with pytest.raises(ValueError, match="orientação incompatível"):
        runner["phase"]("export", *args, orientacao_redator=guidance)


def test_runner_orientacao_so_no_export_e_nao_reusa_incompativel(runner, tmp_path, monkeypatch):
    role = "holdout_externo"
    guidance = "Retome o pai direto."
    args = (tmp_path, role, ["a"], 1, 1, 1, "writer", "judge")
    calls = []
    monkeypatch.setattr(lotes_cli, "exportar_prompt_lote", lambda **kw: calls.append(kw))
    runner["phase"]("export", *args, orientacao_redator=guidance)
    assert calls[0]["orientacao_redator"] == guidance
    d = tmp_path / "batch-0001/t1"
    meta = d / f"{role}_prompt_selecao_t1.meta.json"
    meta.write_text("{}")
    with pytest.raises(ValueError, match="orientação incompatível"):
        runner["phase"]("export", *args, orientacao_redator=guidance)
    with pytest.raises(ValueError, match="somente em export"):
        runner["phase"]("judge", *args, profile=tmp_path, orientacao_redator=guidance)
    assert len(calls) == 1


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


@pytest.fixture
def standalone_profile(tmp_path):
    profile = tmp_path / "profile"
    profile.mkdir(mode=0o700)
    for part in ("config", "data", "state", "cache"):
        (profile / part).mkdir()
    return profile


def test_modelo_usa_apenas_servidor_privado_e_perfil_explicito(
    runner, tmp_path, standalone_profile, monkeypatch,
):
    for key in ("OPENCODE_CONFIG_CONTENT", "OPENCODE_CONFIG_DIR", "OPENCODE_SERVER_PASSWORD",
                "XDG_RUNTIME_DIR", "OPENAI_API_KEY"):
        monkeypatch.setenv(key, "não herdar")
    calls = []
    prompt = "Mensagem cega"

    def fake_run(argv, *, cwd, env, stdout, **kwargs):
        calls.append(argv)
        assert argv[:3] == ["opencode", "run", "--standalone"]
        assert argv[-2:] == ["--", prompt]
        cwd = Path(cwd)
        assert cwd.parent == tmp_path and cwd.name.startswith("private-")
        assert env["PWD"] == str(cwd)
        assert env["HOME"] == str(standalone_profile)
        for kind in ("CONFIG", "DATA", "STATE", "CACHE"):
            assert env[f"XDG_{kind}_HOME"] == str(standalone_profile / kind.lower())
        for key in ("OPENCODE_CONFIG_CONTENT", "OPENCODE_CONFIG_DIR", "OPENCODE_SERVER_PASSWORD",
                    "XDG_RUNTIME_DIR", "OPENAI_API_KEY"):
            assert key not in env
        assert env["OPENCODE_DISABLE_PROJECT_CONFIG"] == "true"
        assert Path(env["OPENCODE_CONFIG"]) == cwd / "opencode.json"
        config = json.loads(Path(env["OPENCODE_CONFIG"]).read_text())
        assert config["agents"]["isolated-nlu"]["permissions"] == [
            {"action": "*", "resource": "*", "effect": "deny"},
        ]
        return SimpleNamespace(returncode=17)

    monkeypatch.setattr(runner["subprocess"], "run", fake_run)
    with pytest.raises(ValueError, match="Execução falhou"):
        runner["model_call"](
            tmp_path, prompt, "writer", tmp_path / "out.json", "itens", "blueprint_id", ["a"], 1,
            profile=standalone_profile,
        )
    assert len(calls) == 1
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("phase_name", ["write", "judge", "run-batch"])
def test_fase_de_modelo_exige_perfil_explicito(runner, tmp_path, monkeypatch, capsys, phase_name):
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(sys, "argv", [
        "runner.py", phase_name, "--role", "dev_calibracao", "--allow-model",
        "--workspace", str(workspace), "--batch", "1",
    ])
    with pytest.raises(SystemExit) as error:
        runner["main"]()
    assert error.value.code == 2
    assert "--standalone-profile" in capsys.readouterr().err
    assert not workspace.exists()


def test_perfil_validado_sem_criar_ou_copiar_dados(runner, standalone_profile, tmp_path):
    validate = runner["validate_profile"]
    assert validate(standalone_profile, tmp_path / "workspace") == standalone_profile
    with pytest.raises(ValueError, match="separado"):
        validate(standalone_profile, standalone_profile / "workspace")
    cache = standalone_profile / "cache"
    cache.rmdir()
    cache.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="diretório local: cache"):
        validate(standalone_profile, tmp_path / "workspace")
