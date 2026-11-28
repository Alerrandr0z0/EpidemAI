"""Reconciliação append-only de reprocessamento do holdout."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
from uuid import uuid4

R = runpy.run_path(str(Path(__file__).with_name("runner.py").resolve()))
from dataset_analitico.corpus import lotes_cli as cli

ROLE = "holdout_externo"
JUDGE = R["JUDGE"]
VALIDATOR = "5f9186ee5bf9cc2e53f55a9f8f261583d1af9bf0"
RT_OPTIONS = dict(rejeitar_divergencia_arestas=True, propagar_pares_minimos=True,
                  exigir_julgamento_completo=True, descartar_pares_orfaos=True)
HISTORICAL_RT = ("tier1.jsonl", "blind-rt.txt", "julgamentos.exit.json", "julgamentos.events.jsonl",
                 "judgments.json", "audit-rt.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def read_frozen(path, digest):
    require(sha(path) == digest, "SHA do manifesto congelado não confere")
    return R["load"](path)


def first_units(pending, sources):
    selected = []
    for unit in pending:
        batch, ids = unit["batch"], unit["ids"]
        attempt = next((t for b, t in sorted(sources) if b == batch and set(ids) <= sources[b, t]), None)
        require(attempt is not None, f"Sem origem Tier 1 completa: {ids}")
        selected.append(dict(batch=batch, attempt=attempt, ids=ids))
    return selected


def files_hash(root, paths):
    return {str(p.relative_to(root)): sha(p) for p in paths}


def check_hashes(root, hashes):
    for name, digest in hashes.items():
        path = root / name
        require(path.resolve().is_relative_to(root) and sha(path) == digest,
                f"SHA de artefato não confere: {name}")


def origin(source, plan, batch, attempt, blueprints, snapshot):
    rel = Path(f"batch-{batch:04d}") / f"t{attempt}"
    raw, result = source / "evidence" / rel, source / "runs" / rel
    stem = f"{ROLE}_prompt_selecao_t{attempt}"
    prompt, sidecar = raw / f"{stem}.txt", raw / f"{stem}.meta.json"
    responses, events, receipt = (raw / n for n in ("responses.json", "itens.events.jsonl", "itens.exit.json"))
    audit_name = f"auditoria_{ROLE}_selecao_t{attempt}.json"
    original, replay = raw / audit_name, result / audit_name
    meta, exit_info, prior, current = (R["load"](p) for p in (sidecar, receipt, original, replay))
    ids = meta["blueprint_ids"]
    require(bool(ids) and len(ids) == len(set(ids)) == meta["n_blueprints"]
            and set(ids) <= set(plan["eligible_batches"][batch - 1])
            and all(not set(pair) & set(ids) or set(pair) <= set(ids) for pair in plan["pairs"].values()),
            "IDs ou pares da origem incompatíveis")
    require("orientacao_redator_sha256" not in meta and not (raw / "writer-guidance.txt").exists()
            and prompt.read_bytes() == cli.montar_prompt_lote_realizacao(
                [blueprints[i] for i in ids], aberturas_proibidas=meta["aberturas_proibidas_herdadas"],
            ).encode(), "Prompt de origem não oficial ou com guidance")
    writer = exit_info["model"]
    auth_path = raw / R["AUTHORIZATION"]
    auth = R["pending_authorization"](raw, plan, batch, attempt)
    expected = dict(model=plan["writer"], exit_status=0, prompt_sha256=sha(prompt))
    if auth:
        require(ids and sorted(ids) == auth["blueprint_ids"], "IDs da autorização de origem divergentes")
    if auth and "writer" in auth:
        expected.update(model=auth["writer"], authorization_id=auth["authorization_id"])
    require(exit_info == expected, "Recibo/modelo do redator divergente")
    require(meta["prompt_hash"] == cli.calcular_prompt_hash_instrucoes()
            and meta["spec_hashes"] == {i: blueprints[i].spec_hash() for i in ids}
            and meta["prompt_sha256"] == expected["prompt_sha256"]
            and (meta["papel"], meta["idx_lote"], meta["tentativa"]) == (ROLE, None, attempt),
            "Sidecar/hash da origem divergente")
    for item in (prior, current):
        require((item["papel"], item["idx_lote"], item["tentativa"], item["model_id"]) ==
                (ROLE, None, attempt, writer)
                and item["prompt_hash"] == meta["prompt_hash"]
                and item["prompt_sha256"] == sha(prompt)
                and item["response_sha256"] == sha(responses), "Auditoria da origem divergente")
    response = R["load"](responses)
    require(response == R["payload"](R["event_text"](events.read_text()), "itens", "blueprint_id", ids),
            "Resposta de origem não corresponde aos eventos")
    deterministic = cli.processar_respostas_lote(
        response["itens"], mapa_blueprints={i: blueprints[i] for i in ids},
        config=cli.CONFIG_VALIDACAO_PILOTO, model_id=writer, prompt_hash=meta["prompt_hash"],
    )["aprovados"]
    cache = result / "isolated.jsonl"
    key = lambda row: row["blueprint_id"]
    require(sorted(deterministic, key=key) == sorted(R["lines"](cache), key=key)
            and sorted(map(key, deterministic)) == sorted(current["aprovados_ids"]),
            f"Reprocessamento determinístico não reproduz cache/auditoria: {rel}")
    tier = result / "tier1.jsonl"
    quarantine = result / "quarantine-tier1.jsonl"
    rows = list(R["lines"](tier))
    valid = {r["blueprint_id"]: r for r in deterministic}
    require(len({r["blueprint_id"] for r in rows}) == len(rows)
            and all(valid.get(r["blueprint_id"]) == r and not R["masked"](r) for r in rows),
            "Tier 1 não corresponde ao determinístico ou contém PII")
    paths = [prompt, sidecar, responses, events, receipt, original, replay, cache, tier, quarantine]
    if auth:
        paths.append(auth_path)
    for path in paths[:6]:
        relpath = path.relative_to(source / "evidence")
        if str(relpath) in snapshot:
            data = path.read_bytes()
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            require(blob == snapshot[str(relpath)], f"Origem diverge de 1fb4f87: {relpath}")
    return dict(batch=batch, attempt=attempt, writer=writer, tier=str(tier.relative_to(source)),
                eligible=sorted(r["blueprint_id"] for r in rows), gate=current["passou_gate_1a_passada"],
                hashes=files_hash(source, paths))


def baseline(root):
    hashes = files_hash(root, [root / p for p in ("plan.json", "coverage/status.json", "coverage/accepted.jsonl")])
    plan, status = (R["load"](root / p) for p in ("plan.json", "coverage/status.json"))
    actual = R["collect"](root, plan, dry_run=True)
    require(plan["role"] == ROLE and plan["writer"] == R["WRITER"] and plan["judge"] == JUDGE
            and status == actual and (status["accepted"], status["missing_count"]) == (135, 15),
            "Baseline histórico de holdout não confere")
    rows = list(R["lines"](root / "coverage/accepted.jsonl"))
    ids = {r["blueprint_id"] for r in rows}
    pending = {i for unit in status["missing_units"] for i in unit["ids"]}
    require(len(rows) == len(ids) == 135 and not ids & pending
            and ids == {i for u in status["selected_units"] for i in u["ids"]}
            and all(r["papel"] == ROLE and r["model_id"] == plan["writer"] and not R["masked"](r) for r in rows),
            "Registros históricos inválidos ou sobrepostos")
    for unit in status["selected_units"]:
        path = root / f"batch-{unit['batch']:04d}" / f"t{unit['attempt']}" / "accepted.jsonl"
        by_id = {r["blueprint_id"]: r for r in R["lines"](path)}
        require(all(by_id.get(i) == next(row for row in rows if row["blueprint_id"] == i) for i in unit["ids"]),
                "Baseline diverge da seleção histórica")
    return plan, status, hashes


def freeze(source, base, out):
    plan, status, base_hashes = baseline(base)
    require(subprocess.check_output(["git", "diff", "--name-only", VALIDATOR, "--",
                                    "experiments/dataset_analitico/corpus"]).strip() == b"",
            "Código do corpus diverge do commit reprocessado")
    require(R["load"](source / "evidence/coverage/status.json") == status, "Inventário não corresponde ao baseline")
    require(sha(source / "evidence/plan.json") == base_hashes["plan.json"], "Plano de origem divergente")
    prefix = Path(__file__).resolve().parent.relative_to(R["REPO"]) / ROLE
    snapshot = {}
    for line in subprocess.check_output(["git", "ls-tree", "-rz", "1fb4f87", "--", str(prefix)]).split(b"\0"):
        if line:
            head, name = line.decode().split("\t")
            snapshot[str(Path(name).relative_to(prefix))] = head.split()[-1]
    summary = R["load"](source / "summary.json")
    tier_summary = R["load"](source / "tier1-summary.json")
    blueprints = {b.blueprint_id: b for b in cli.carregar_blueprints_papel(ROLE)}
    inventory = {(a["batch"], int(a["attempt"][1:])): a for a in summary}
    available = {
        (batch, int(d.name[1:]))
        for batch in {u["batch"] for u in status["missing_units"]}
        for d in (base / f"batch-{batch:04d}").iterdir()
        if d.is_dir() and re.fullmatch(r"t[1-9][0-9]*", d.name)
    }
    tier_inventory = {(a["batch"], int(a["attempt"][1:])): a for a in tier_summary["attempts"]}
    require(available == inventory.keys() and len(inventory) == len(summary)
            and len(tier_inventory) == len(tier_summary["attempts"])
            and tier_inventory.keys() == {key for key, a in inventory.items() if a.get("complete_units")},
            "Inventário Tier 1 incompleto ou duplicado")
    inventory_paths = sorted(p for p in (source / "evidence").glob("batch-*/t*/*") if p.is_file())
    inventory_paths.extend(source / p for p in ("summary.json", "tier1-summary.json"))
    origins = {key: origin(source, plan, *key, blueprints, snapshot) for key in sorted(tier_inventory)}
    for key, item in origins.items():
        for name, digest in item["hashes"].items():
            if name.startswith("evidence/"):
                require(sha(base / Path(name).relative_to("evidence")) == digest,
                        f"Origem não corresponde ao baseline copiado: {name}")
        require(set(item["eligible"]) == {i for u in tier_inventory[key]["tier1_units"] for i in u},
                "Resultado Tier 1 diverge do inventário")
    selected = first_units(status["missing_units"], {k: set(v["eligible"]) for k, v in origins.items()})
    for (batch, attempt), entry in inventory.items():
        if not entry.get("excluded"):
            continue
        raw = base / f"batch-{batch:04d}" / f"t{attempt}"
        receipt = raw / "itens.exit.json"
        no_provenance = (not receipt.is_file() or R["load"](receipt)["exit_status"] != 0
                         or (raw / "writer-guidance.txt").exists())
        # A fonte complementar 2/t6 tem processamento, mas não Tier 1;
        # não pode preceder nenhuma origem congelada desse lote.
        later = all(u["attempt"] < attempt for u in selected if u["batch"] == batch)
        require(no_provenance or later, f"Exclusão sem comprovante anterior à seleção: {batch}/t{attempt}")
    require(len(selected) == 13 and sum(len(u["ids"]) for u in selected) == 15, "Seleção não cobre 13 unidades/15 itens")
    check_hashes(base, base_hashes)
    out.mkdir()
    batches = []
    for key, item in origins.items():
        ids = [i for u in selected if (u["batch"], u["attempt"]) == key for i in u["ids"]]
        if not ids:
            continue
        d = out / f"b{key[0]:04d}-t{key[1]}"
        d.mkdir()
        records = [r for r in R["lines"](source / item["tier"]) if r["blueprint_id"] in ids]
        blind = d / "blind-rt.txt"
        blind.write_bytes(cli.montar_prompt_round_trip(records).encode())
        batches.append(dict(key=d.name, ids=ids, origin=list(key), judge=JUDGE, authorization_id=str(uuid4()),
                            prompt_sha256=sha(blind)))
    manifest = out / "frozen.json"
    create(manifest, dict(validator=VALIDATOR, baseline=base_hashes, source=str(source),
                          inventory=files_hash(source, inventory_paths),
                          origins=list(origins.values()), units=selected, judgments=batches))
    print(f"{manifest} SHA256={sha(manifest)}")


def verified_batch(out, source, frozen, auth):
    item, = [a for a in frozen["origins"] if [a["batch"], a["attempt"]] == auth["origin"]]
    ids = [i for u in frozen["units"] if [u["batch"], u["attempt"]] == auth["origin"] for i in u["ids"]]
    require(ids == auth["ids"] and auth["judge"] == JUDGE and len(ids) == len(set(ids)),
            "Autorização de julgamento diverge da seleção")
    records = [r for r in R["lines"](source / item["tier"]) if r["blueprint_id"] in ids]
    d = out / auth["key"]
    require(d.resolve() == d, "Diretório de julgamento não pode ser symlink")
    prompt = d / "blind-rt.txt"
    require(set(ids) == {r["blueprint_id"] for r in records}
            and all(r["model_id"] == item["writer"] and not R["masked"](r) for r in records)
            and sha(prompt) == auth["prompt_sha256"]
            and prompt.read_text() == cli.montar_prompt_round_trip(records),
            "Tier 1/modelo/PII ou SHA do prompt cego divergente")
    return d, records


def audited(d, records, auth, *, historical=None):
    result = d
    if historical is None:
        R["verify_pending_judgment"](d, records, auth)
    else:
        result = historical
        expected_ids = [str(r["anotacao"]["id"]) for r in records]
        require(list(R["lines"](result / "tier1.jsonl")) == records
                and sha(result / "blind-rt.txt") == auth["prompt_sha256"],
                "Reuso requer Tier 1 e prompt cego idênticos")
        receipt = R["load"](result / "julgamentos.exit.json")
        require((receipt["model"], receipt["exit_status"], receipt["prompt_sha256"]) ==
                (JUDGE, 0, auth["prompt_sha256"])
                and R["load"](result / "judgments.json") == R["payload"](
                    R["event_text"]((result / "julgamentos.events.jsonl").read_text()),
                    "julgamentos", "id", expected_ids,
                ), "Recibo/eventos históricos do juiz não conferem")
    accepted, _, _ = cli.avaliar_round_trip_nivel2(
        records, cli._carregar_julgamentos([result / "judgments.json"]), **RT_OPTIONS,
    )
    selected = {r["blueprint_id"] for r in accepted}
    if historical is not None:
        audit = R["load"](result / "audit-rt.json")
        require(audit["papel"] == ROLE and audit["model_id"] == records[0]["model_id"]
                and audit["judge_model_id"] == JUDGE and audit["n_itens"] == len(records)
                and set(audit["quarentena_blueprint_ids"]) == {r["blueprint_id"] for r in records} - selected
                and bool(selected), "Auditoria histórica não é favorável ou não reproduz Round-Trip")
    return accepted


def reconcile(base, source, out, frozen):
    historic = (base / "coverage/accepted.jsonl").read_bytes()
    seen = {r["blueprint_id"] for r in R["lines"](base / "coverage/accepted.jsonl")}
    added, provenance, outcomes = [], [], []
    for auth in frozen["judgments"]:
        d, records = verified_batch(out, source, frozen, auth)
        if not (d / "judgments.json").exists() and not (d / "reuse.json").exists():
            require(not any((d / name).exists() for name in (
                "julgamentos.exit.json", "julgamentos.events.jsonl", "julgamentos.stderr",
            )), "Julgamento parcial: preserve os artefatos e revise antes de reconciliar")
            continue
        reuse = None
        if (d / "reuse.json").exists():
            require(not (d / "judgments.json").exists(), "Julgamento novo e reuso conflitantes")
            rel = Path(f"batch-{auth['origin'][0]:04d}") / f"t{auth['origin'][1]}" / "historical-rt"
            reuse = source / "runs" / rel
            reuse_hashes = R["load"](d / "reuse.json")
            require(set(reuse_hashes) == set(HISTORICAL_RT), "Manifesto de reuso incompleto")
            check_hashes(reuse, reuse_hashes)
            check_hashes(base / rel.parent, reuse_hashes)
        approved = {r["blueprint_id"]: r for r in audited(d, records, auth, historical=reuse)}
        outcomes.append(dict(origin=auth["origin"], judge=auth["judge"], approved=sorted(approved),
                             quarantine=sorted(set(auth["ids"]) - set(approved))))
        for unit in frozen["units"]:
            if [unit["batch"], unit["attempt"]] != auth["origin"]:
                continue
            ids = set(unit["ids"])
            require(not ids & seen, "Sobreposição com unidade aprovada")
            require(not ids & approved.keys() or ids <= approved.keys(), "Par incompleto no Round-Trip")
            if not ids <= approved.keys():
                continue
            seen.update(ids)
            added.extend(approved[i] for i in unit["ids"])
            provenance.append(unit | dict(writer=approved[unit["ids"][0]]["model_id"],
                                          judge=auth["judge"], prompt_sha256=auth["prompt_sha256"])
                              | ({"historical_judgment": str(reuse)} if reuse else
                                 {"authorization_id": auth["authorization_id"]}))
    check_hashes(base, frozen["baseline"])
    require(not historic or historic.endswith(b"\n"), "JSONL histórico sem terminador de linha")
    derived = out / "derived"
    derived.mkdir()
    with (derived / "accepted.jsonl").open("xb") as stream:
        stream.write(historic)
        for row in added:
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
    create(derived / "status.json", dict(historical=135, added=len(added), accepted=len(seen),
                                        pending=150-len(seen), provenance=provenance, round_trip=outcomes))
    print(f"historical=135 added={len(added)} accepted={len(seen)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "judge", "reuse", "reconcile"))
    for name in ("source", "baseline", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--sha")
    parser.add_argument("--key")
    parser.add_argument("--standalone-profile", type=Path)
    parser.add_argument("--allow-model", action="store_true")
    args = parser.parse_args()
    source, base, out = (getattr(args, key).resolve() for key in ("source", "baseline", "out"))
    paths = (source, base, out)
    require(all(not p.is_relative_to(R["REPO"]) for p in paths)
            and all(not a.is_relative_to(b) for i, a in enumerate(paths)
                    for j, b in enumerate(paths) if i != j), "Use diretórios externos e separados")
    with (base / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "freeze":
            return freeze(source, base, out)
        frozen = read_frozen(out / "frozen.json", args.sha)
        require(frozen["validator"] == VALIDATOR and frozen["source"] == str(source), "Origem/validador divergente")
        check_hashes(base, frozen["baseline"])
        check_hashes(source, frozen["inventory"])
        for item in frozen["origins"]:
            check_hashes(source, item["hashes"])
        if args.phase == "reconcile":
            return reconcile(base, source, out, frozen)
        auth, = [j for j in frozen["judgments"] if j["key"] == args.key]
        d, records = verified_batch(out, source, frozen, auth)
        require(not (d / "reuse.json").exists() and not (d / "judgments.json").exists(),
                "Julgamento já registrado")
        if args.phase == "reuse":
            batch, attempt = auth["origin"]
            old = source / "runs" / f"batch-{batch:04d}" / f"t{attempt}" / "historical-rt"
            hashes = files_hash(old, [old / name for name in HISTORICAL_RT])
            check_hashes(base / f"batch-{batch:04d}" / f"t{attempt}", hashes)
            audited(d, records, auth, historical=old)
            create(d / "reuse.json", hashes)
            return
        require(args.allow_model and args.standalone_profile is not None,
                "Julgamento exige --allow-model e --standalone-profile")
        profile = R["validate_profile"](args.standalone_profile, out)
        R["model_call"](d, (d / "blind-rt.txt").read_text(), JUDGE, d / "judgments.json",
                        "julgamentos", "id", [str(r["anotacao"]["id"]) for r in records], 600,
                        profile=profile, authorization_id=auth["authorization_id"])
        print(f"{auth['key']}: {len(audited(d, records, auth))}/{len(records)} Round-Trip")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"reprocessamento: {exc}") from None
