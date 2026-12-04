import fcntl
import json
from pathlib import Path
import runpy
import sys
from uuid import uuid4

w = Path(__file__).resolve().parent
M = runpy.run_path(sys.argv[1])
r, cli = M["R"], M["cli"]
load, put, lines, sha = r["load"], r["put"], r["lines"], M["sha"]
live = Path("/tmp/opencode/epidemai-reconciliacao.is9VOw/holdout_externo")
prior = Path("/tmp/opencode/holdout-tier2-real.75CDuH")
derived = prior / "round/derived"
residue = Path("/tmp/opencode/holdout-residue8.n78JNy")
last = Path("/tmp/opencode/holdout-final3.HOW6BA")
orientation = (w / "orientacao.txt").read_text()
role, writer, judge = "holdout_externo", "openai/gpt-6.1-sol#low", "openai/gpt-6.2-sol#low"
profile = r["validate_profile"](Path("/tmp/opencode/terra-date-diag.gGBLPr"), w)


def guard(limit):
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    ram, swap = (int(mem[k].split()[0]) for k in ("MemAvailable", "SwapFree"))
    print(f"MemAvailable={ram} SwapFree={swap} minimum={limit}", flush=True)
    if ram < limit or swap < 1048576:
        raise SystemExit(75)


with (live / ".lock").open("rb") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guard(1572864)
    frozen_sha = (prior / "frozen.sha256").read_text().strip()
    frozen = M["read_frozen"](prior / "round/frozen.json", frozen_sha)
    M["check_hashes"](live, frozen["baseline"])
    hashes = M["files_hash"](derived, [derived / "accepted.jsonl", derived / "status.json"])
    baseline_bytes = (derived / "accepted.jsonl").read_bytes()
    assert baseline_bytes.startswith((live / "coverage/accepted.jsonl").read_bytes())
    baseline_rows = list(lines(derived / "accepted.jsonl"))
    baseline_ids = {x["blueprint_id"] for x in baseline_rows}
    assert len(baseline_rows) == len(baseline_ids) == 142 and all(not r["masked"](x) for x in baseline_rows)
    status = load(derived / "status.json")
    extra = list(lines(residue / "new-accepted.jsonl"))
    extra_hashes = M["files_hash"](residue, [residue / n for n in ("protocol.json", "result.json", "new-accepted.jsonl")])
    extra_ids = {x["blueprint_id"] for x in extra}
    assert len(extra) == len(extra_ids) == 5 and not extra_ids & baseline_ids and all(not r["masked"](x) for x in extra)
    previous = load(residue / "result.json")
    assert previous["candidate_total"] == 147 and previous["approved"] == 5
    pending = set(previous["pending"])
    assert {i for u in status["round_trip"] for i in u["quarantine"]} == pending | extra_ids
    assert {i[-5:] for i in pending} == {"00066", "00070", "00144"} and len(pending) == 3
    final3 = load(last / "result.json")
    final3_hashes = M["files_hash"](last, [last / n for n in ("protocol.json", "result.json", "new-accepted.jsonl")])
    final3_rows = list(lines(last / "new-accepted.jsonl"))
    final3_ids = {x["blueprint_id"] for x in final3_rows}
    assert len(final3_rows) == len(final3_ids) == 1 and final3_ids <= pending
    assert final3["candidate_total"] == 148 and final3_ids.isdisjoint(baseline_ids | extra_ids)
    pending -= final3_ids
    assert pending == set(final3["pending"]) and {i[-5:] for i in pending} == {"00066", "00070"}
    baseline_ids |= extra_ids | final3_ids
    plan = load(live / "plan.json")
    assert len(baseline_ids) == 148 and not baseline_ids & pending
    assert all(set(pair) <= baseline_ids or not set(pair) & baseline_ids for pair in plan["pairs"].values())
    units = [u for u in load(live / "coverage/status.json")["missing_units"] if set(u["ids"]) & pending]
    assert len(units) == 2 and {i for u in units for i in u["ids"]} == pending and not any(u["pair"] for u in units)
    groups = []
    for b in sorted({u["batch"] for u in units}):
        ids = [i for u in units if u["batch"] == b for i in u["ids"]]
        groups.append(dict(batch=b, ids=ids, authorization_id=str(uuid4()), writer=writer, judge=judge))
    manifest_path = w / "protocol.json"
    M["create"](manifest_path, dict(role=role, historical=frozen["baseline"], baseline142=hashes, residue8=extra_hashes, final3=final3_hashes, orientation_sha256=sha(w / "orientacao.txt"),
                                   baseline_origins=status["provenance"], prior_frozen_sha256=frozen_sha,
                                   opening_source_model=plan["writer"], units=units, groups=groups))
    print(f"protocol sha256={sha(manifest_path)}; 2 items / 2 units / {len(groups)} batches", flush=True)
    collected = []
    outcomes = []
    for auth in groups:
        b, ids = auth["batch"], auth["ids"]
        d = w / f"batch-{b:04d}"
        d.mkdir()
        M["check_hashes"](derived, hashes)
        prompt, meta_path = cli.exportar_prompt_lote(
            papel=role, ids_csv=",".join(ids), tentativa=1, saida_dir=d,
            aberturas_de_cache=derived / "accepted.jsonl", model_id_cache=plan["writer"], orientacao_redator=orientation,
        )
        meta = load(meta_path)
        openings = cli._coletar_aberturas_cache(derived / "accepted.jsonl", prompt_hash=meta["prompt_hash"],
                                               model_id_cache=plan["writer"])
        bps = {bp.blueprint_id: bp for bp in cli.carregar_blueprints_papel(role)}
        assert sha(prompt) == meta["prompt_sha256"] and set(meta["blueprint_ids"]) == set(ids)
        assert meta["orientacao_redator_sha256"] == sha(w / "orientacao.txt") and openings == meta["aberturas_proibidas_herdadas"]
        assert prompt.read_text() == f"ORIENTAÇÃO ADICIONAL AO REDATOR:\n{orientation}\n\n" + cli.montar_prompt_lote_realizacao(
            [bps[i] for i in meta["blueprint_ids"]], aberturas_proibidas=openings,
        )
        guard(1179648)
        response = d / "responses.json"
        r["model_call"](d, prompt.read_text(), writer, response, "itens", "blueprint_id", ids, 600,
                        profile=profile, authorization_id=auth["authorization_id"])
        r["verify_pending_writer_execution"](d, load(d / "itens.exit.json"), writer, sha(prompt), auth, ids)
        cache = d / "isolated.jsonl"
        proc = cli.processar_retorno_lote(papel=role, caminho_respostas=response, caminho_meta=meta_path,
                                         tentativa=1, worker_id="clean2", caminho_cache=cache,
                                         model_id=writer, auditoria_dir=d)
        assert proc["response_sha256"] == sha(response) and proc["prompt_sha256"] == sha(prompt)
        rows = list(lines(cache))
        guard(1179648)
        approved, rejected = r["tier1"](rows, w)
        t1_ids = {x["blueprint_id"] for x in approved}
        t1 = [x for x in rows if x["blueprint_id"] in t1_ids]
        assert all(not r["masked"](x) for x in t1)
        put(d / "tier1.jsonl", t1, jsonl=True)
        put(d / "quarantine-tier1.jsonl", rejected, jsonl=True)
        accepted = []
        errors = []
        if t1:
            blind = cli.montar_prompt_round_trip(t1)
            (d / "blind-rt.txt").write_bytes(blind.encode())
            r["verify_blind"](blind, t1)
            M["create"](d / "frozen-judge.json", dict(auth, prompt_sha256=sha(d / "blind-rt.txt"),
                                                   tier1_sha256=sha(d / "tier1.jsonl")))
            guard(1179648)
            judgments = d / "judgments.json"
            r["model_call"](d, blind, judge, judgments, "julgamentos", "id",
                            [str(x["anotacao"]["id"]) for x in t1], 600, profile=profile,
                            authorization_id=auth["authorization_id"])
            accepted = M["audited"](d, t1, auth)
            pred = cli._carregar_julgamentos([judgments])
            errors = cli._contabilizar_acordos_rt(t1, pred)[-1]
        final = {x["blueprint_id"] for x in accepted}
        assert all(not final.intersection(u["ids"]) or set(u["ids"]) <= final for u in units)
        assert not baseline_ids & final and all(x["model_id"] == writer and not r["masked"](x) for x in accepted)
        collected.extend(accepted)
        item = dict(auth, process=proc["n_aprovados"], gate85=proc["passou_gate_1a_passada"],
                    rejected_process=proc["rejeitados_detalhe"], tier1=len(t1), rt=sorted(final), details=errors)
        M["create"](d / "result.json", item)
        outcomes.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    M["check_hashes"](derived, hashes)
    M["check_hashes"](live, frozen["baseline"])
    M["check_hashes"](residue, extra_hashes)
    M["check_hashes"](last, final3_hashes)
    ids = {x["blueprint_id"] for x in collected}
    assert len(ids) == len(collected)
    put(w / "new-accepted.jsonl", collected, jsonl=True)
    M["create"](w / "result.json", dict(historical=135, baseline=148, approved=len(ids),
                                      candidate_total=148+len(ids), pending=sorted(pending-ids),
                                      gate90=len(ids)/2 >= .9, outcomes=outcomes))
