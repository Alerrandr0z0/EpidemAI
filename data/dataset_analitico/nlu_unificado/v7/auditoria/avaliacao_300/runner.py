#!/usr/bin/env python3
"""Disposable, explicit-phase NLU v7 runner. No implicit model calls."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[6]
WRITER = "openai/gpt-6.1-terra#medium"
JUDGE = "openai/gpt-6.2-sol#low"
GOAL = 150
ROLES = ("dev_calibracao", "holdout_externo")
CE = "unicamp-dl/mMiniLM-L6-v2-pt-v2"
PHASES = ("export", "write", "process", "tier1", "export-rt", "judge", "audit")
os.chdir(REPO)
sys.dont_write_bytecode = True
sys.path[:0] = [str(REPO / p) for p in ("src", "experiments")]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def put(path, data, *, jsonl=False):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        if jsonl:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
    tmp.replace(path)


def lines(path):
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            yield from (json.loads(line) for line in f if line.strip())


def official_plans():
    from dataset_analitico.corpus import lotes_cli as cli

    seen = set()
    plans = {}
    for role in (*ROLES, "treino", cli.PAPEL_AUXILIAR):
        blueprints = cli.carregar_blueprints_papel(role)
        members = {b.blueprint_id for b in blueprints}
        if len(members) != len(blueprints) or members & seen:
            raise ValueError(f"IDs oficiais duplicados ou sobrepostos: {role}")
        seen.update(members)
        if role not in ROLES:
            continue
        if len(members) != GOAL:
            raise ValueError(f"{role}: esperados {GOAL} blueprints, encontrados {len(members)}")
        batches, pairs, locations = [], {}, {}
        for i, lot in enumerate(cli.preparar_lotes_realizacao(blueprints, tamanho_lote=10), 1):
            ids = []
            for b in lot:
                if b.blueprint_id in locations:
                    raise ValueError(f"Blueprint repetido no lote {i}: {b.blueprint_id}")
                locations[b.blueprint_id] = i
                ids.append(b.blueprint_id)
                if b.par_minimo_id is not None:
                    pairs.setdefault(b.par_minimo_id, []).append(b.blueprint_id)
            batches.append(ids)
        if set(locations) != members or any(
            len(pair) != 2 or len({locations[bid] for bid in pair}) != 1
            for pair in pairs.values()
        ):
            raise ValueError(f"Loteamento incompleto ou par quebrado: {role}")
        plans[role] = dict(role=role, goal=GOAL, eligible_batches=batches, pairs=pairs)
    evaluation_ids = {bid for plan in plans.values() for lot in plan["eligible_batches"] for bid in lot}
    if overlap := evaluation_ids & {row["blueprint_id"] for row in lines(cli.caminho_cache_padrao("treino"))}:
        raise ValueError(f"IDs de avaliação presentes no cache de treino: {sorted(overlap)}")
    return plans


def payload(text, key, id_key, expected):
    """Accept JSON, fenced JSON, or text before JSON, but no partial or ambiguous batch."""
    text = re.sub(r"(?m)^\s*§\d+§[ \t]*", "", text)
    decoder = json.JSONDecoder()
    candidates = []
    cursor = 0
    while match := re.search(r"[\[{]", text[cursor:]):
        start = cursor + match.start()
        try:
            val, end = decoder.raw_decode(text, start)
        except ValueError:
            cursor = start + 1
            continue
        cursor = end
        rows = val.get(key) if isinstance(val, dict) else val
        if isinstance(rows, list) and all(
            isinstance(row, dict) and isinstance(row.get(id_key), str) for row in rows
        ):
            candidates.append(rows)
    if len(candidates) != 1 or Counter(row[id_key] for row in candidates[0]) != Counter(expected):
        raise ValueError(f"{key}: saída ambígua ou IDs incompletos, repetidos ou indevidos")
    return {key: candidates[0]}


def event_text(raw):
    chunks = []
    sessions = set()
    for event in (json.loads(line) for line in raw.splitlines() if line.strip()):
        kind = event.get("type")
        if kind in {"error", "tool_use", "tool-call", "tool_result"}:
            raise ValueError(f"OpenCode produziu evento proibido: {kind}")
        if event.get("sessionID"):
            sessions.add(event["sessionID"])
        if kind == "text":
            chunks.append(event["part"]["text"])
    if not chunks or len(sessions) > 1:
        raise ValueError("OpenCode não retornou texto de uma única sessão")
    return "\n".join(chunks)


def model_call(directory, prompt, model, output, key, id_key, expected, timeout):
    raw = directory / f"{key}.events.jsonl"
    err = directory / f"{key}.stderr"
    status = directory / f"{key}.exit.json"
    if not raw.exists():
        config = {
            "agents": {
                "isolated-nlu": {
                    "mode": "primary",
                    "description": "Respond to the supplied message with JSON only",
                    "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
                },
            },
        }
        env = dict(os.environ, OPENCODE_DISABLE_EXTERNAL_SKILLS="true")
        env.pop("OPENCODE_CONFIG", None)
        env.pop("OPENCODE_CONFIG_DIR", None)
        env.pop("OPENCODE_CONFIG_CONTENT", None)
        env.pop("OPENCODE_DISABLE_PROJECT_CONFIG", None)
        with tempfile.TemporaryDirectory(prefix="private-", dir=directory) as cwd:
            put(Path(cwd) / "opencode.json", config)
            env["PWD"] = cwd  # The CLI resolves its Location from PWD.
            # Message inline: no attachment, filename, history, --continue or --session.
            argv = ["opencode", "run", "--archived", "--format", "json", "-m", model,
                    "--agent", "isolated-nlu"]
            argv.extend(("--", prompt))
            with raw.open("xb") as out, err.open("xb") as stderr:
                try:
                    code = subprocess.run(argv, cwd=cwd, env=env, stdout=out, stderr=stderr,
                                          stdin=subprocess.DEVNULL, timeout=timeout).returncode
                except subprocess.TimeoutExpired:
                    code = 124
            put(status, {"exit_status": code, "model": model,
                         "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
    meta = load(status)
    if meta != {"exit_status": 0, "model": model,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}:
        raise ValueError(f"Execução falhou ou não corresponde ao prompt: {status}; use outra tentativa")
    put(output, payload(event_text(raw.read_text(encoding="utf-8")), key, id_key, expected))


def tier1(records, root):
    from dataset_analitico.corpus.filtro_qualidade import filtrar_nivel1_deterministico_e_local
    from dataset_analitico.corpus.verificador_documental import IndiceManuais2024, PontuadorCrossEncoderLocal
    if not records:
        return [], []
    source = REPO / "data/scratch/cache_acervo_2024_bekko.npz"
    local = root / source.name
    if not local.exists():
        tmp = local.with_suffix(".copying")
        shutil.copyfile(source, tmp)
        tmp.replace(local)
    index = IndiceManuais2024.carregar_ou_construir(cache_npz=local)
    return filtrar_nivel1_deterministico_e_local(records, indice=index,
        modelo_b=PontuadorCrossEncoderLocal(CE), limiar_b=0.50, limiar_nli=0.0,
        descartar_pares_orfaos=True)


def phase(which, root, role, ids, batch, t, timeout, writer, judge):
    from dataset_analitico.corpus import lotes_cli as cli
    d = root / f"batch-{batch:04d}" / f"t{t}"
    if d.resolve() != d:
        raise ValueError(f"Diretório de tentativa não pode passar por symlink: {d}")
    d.mkdir(parents=True, exist_ok=True)
    prompt = d / f"{role}_prompt_selecao_t{t}.txt"
    meta = prompt.with_suffix(".meta.json")
    responses, cache = d / "responses.json", d / "isolated.jsonl"
    proc = d / f"auditoria_{role}_selecao_t{t}.json"
    t1cache, t1done = d / "tier1.jsonl", d / "tier1-result.json"
    rt, judgments = d / "blind-rt.txt", d / "judgments.json"
    audit, final = d / "audit-rt.json", d / "accepted.jsonl"
    if which == "export" and not meta.exists():
        openings = root / "coverage" / "accepted.jsonl"
        if openings.resolve() != openings:
            raise ValueError(f"Cache de aberturas não pode passar por symlink: {openings}")
        if openings.exists() and any(
            row["papel"] != role or row["model_id"] != writer or masked(row)
            for row in lines(openings)
        ):
            raise ValueError(f"Cache de aberturas inválido: {openings}; rode collect")
        cli.exportar_prompt_lote(
            papel=role, ids_csv=",".join(ids), tentativa=t, saida_dir=d,
            aberturas_de_cache=openings, model_id_cache=writer,
        )
    elif which == "write" and not responses.exists():
        sidecar = load(meta)
        contents = prompt.read_bytes()
        if (sidecar["papel"] != role or Counter(sidecar["blueprint_ids"]) != Counter(ids)
                or hashlib.sha256(contents).hexdigest() != sidecar["prompt_sha256"]):
            raise ValueError("Prompt ou sidecar não confere com o plano")
        model_call(d, contents.decode(), writer, responses, "itens", "blueprint_id", ids, timeout)
    elif which == "process" and not proc.exists():
        # A crash may leave an isolated cache without its completion audit.
        if cache.exists():
            raise ValueError(f"Cache parcial sem auditoria: {cache}; use outra tentativa")
        cli.main(["processar", "--papel", role, "--tentativa", str(t), "--meta", str(meta),
                  "--respostas", str(responses), "--worker-id", f"av300-{batch:04d}",
                  "--cache", str(cache), "--model-id", writer, "--auditoria-dir", str(d)])
    elif which == "tier1" and not t1done.exists():
        info = load(proc)
        records = list(lines(cache))
        if Counter(r["blueprint_id"] for r in records) != Counter(info["aprovados_ids"]):
            raise ValueError("Cache isolado não corresponde à auditoria de processamento")
        approved, rejected = tier1(records, root)
        approved_ids = {r["blueprint_id"] for r in approved}
        # Retain original cache records, including the official cache metadata.
        put(t1cache, [r for r in records if r["blueprint_id"] in approved_ids], jsonl=True)
        put(d / "quarantine-tier1.jsonl", rejected, jsonl=True)
        put(d / "quarantine-process.json", info["rejeitados_detalhe"])
        put(t1done, {"approved": sorted(approved_ids), "n_quarantine": len(rejected)})
    elif which in {"export-rt", "judge", "audit"}:
        approved = load(t1done)["approved"]
        if not approved:
            if which == "audit" and not final.exists():
                put(audit, {"papel": role, "model_id": writer, "judge_model_id": judge,
                            "n_itens": 0, "quarentena_blueprint_ids": []})
                put(d / "quarantine-tier2.jsonl", [], jsonl=True)
                put(final, [], jsonl=True)
            print(f"{d}: sem aprovados Tier 1; juiz não acionado")
            return
        records = list(lines(t1cache))
        if Counter(r["blueprint_id"] for r in records) != Counter(approved):
            raise ValueError("Cache Tier 1 não confere com a lista aprovada")
        common = ["--papel", role, "--ids", ",".join(approved),
                  "--cache", str(t1cache), "--model-id", writer]
        if which == "export-rt" and not rt.exists():
            cli.main(["exportar-rt", *common, "--saida", str(rt)])
        elif which == "judge" and not judgments.exists():
            blind = rt.read_text(encoding="utf-8")
            if blind != cli.montar_prompt_round_trip(records):
                # Oficial ordena a base; o arquivo isolado pode estar em outra ordem.
                by_id = {str(r["anotacao"]["id"]): r for r in records}
                order = [str(r["id"]) for r in json.loads(blind.split("\nITENS:\n", 1)[1])]
                if Counter(order) != Counter(by_id.keys()) or blind != cli.montar_prompt_round_trip(
                    [by_id[i] for i in order]
                ):
                    raise ValueError("Prompt cego não corresponde ao cache Tier 1")
            model_call(d, blind, judge, judgments, "julgamentos", "id",
                       [str(r["anotacao"]["id"]) for r in records], timeout)
        elif which == "audit" and not final.exists():
            cli.main(["auditar-rt", *common, "--julgamentos", str(judgments),
                      "--judge-model-id", judge, "--proveniencia-tier2", "opencode-cli-blind",
                      "--saida", str(audit)])
            result = load(audit)
            rejected = set(result["quarentena_blueprint_ids"])
            if result["n_itens"] != len(records) or not rejected <= set(approved):
                raise ValueError("Auditoria RT não cobre todos os itens Tier 1")
            put(d / "quarantine-tier2.jsonl", [r for r in records if r["blueprint_id"] in rejected], jsonl=True)
            put(final, [r for r in records if r["blueprint_id"] not in rejected], jsonl=True)
    print(f"{which}: {d}")


def choose_unit(unit, attempts):
    return next(((t, [records[bid] for bid in unit])
                 for t, records in attempts if all(bid in records for bid in unit)), None)


def masked(row):
    from dataset_analitico.corpus.realizador.validacao import contem_marca_mascaramento_pii

    entrada = row["anotacao"]["entrada"]
    return (
        contem_marca_mascaramento_pii(row["pergunta_marcada"], row["historico"])
        or contem_marca_mascaramento_pii(entrada["pergunta"], entrada["historico"])
    )


def quarantine_masked(records, pairs, pair_of, batch, attempt):
    from dataset_analitico.corpus.realizador.validacao import MOTIVO_MARCA_MASCARAMENTO_PII

    marked = {bid for bid, row in records.items() if masked(row)}
    peers = {peer for bid in marked if bid in pair_of for peer in pairs[pair_of[bid]]}
    excluded = marked | peers
    quarantine = [
        dict(batch=batch, attempt=attempt, blueprint_id=bid, pair=pair_of.get(bid),
             reason=MOTIVO_MARCA_MASCARAMENTO_PII if bid in marked else "PAR_COM_MARCA_MASCARAMENTO_PII")
        for bid in sorted(excluded & records.keys())
    ]
    return {bid: row for bid, row in records.items() if bid not in excluded}, quarantine


def audited_records(path, plan, ids, t, pair_of):
    d = path.parent
    approved = load(d / "tier1-result.json")["approved"]
    rt = load(d / "audit-rt.json")
    rejected = rt["quarentena_blueprint_ids"]
    tier1_rows = list(lines(d / "tier1.jsonl"))
    tier1_records = {row["blueprint_id"]: row for row in tier1_rows}
    rows = list(lines(path))
    by_id = {row["blueprint_id"]: row for row in rows}
    if (rt["papel"] != plan["role"] or rt["model_id"] != plan["writer"]
            or rt["judge_model_id"] != plan["judge"] or rt["n_itens"] != len(approved)
            or len(set(approved)) != len(approved) or len(set(rejected)) != len(rejected)
            or not set(rejected) <= set(approved) or not set(approved) <= set(ids)
            or len(tier1_rows) != len(tier1_records) or set(tier1_records) != set(approved)
            or len(by_id) != len(rows) or set(by_id) != set(approved) - set(rejected)):
        raise ValueError(f"Auditoria/cobertura inconsistente: {path}")
    for bid, row in by_id.items():
        if (row != tier1_records[bid] or row["model_id"] != plan["writer"]
                or row.get("par_minimo_id") != pair_of.get(bid)):
            raise ValueError(f"Registro inconsistente: {path}: {bid}")
    role = plan["role"]
    proc = load(d / f"auditoria_{role}_selecao_t{t}.json")
    stem = f"{role}_prompt_selecao_t{t}"
    meta = load(d / f"{stem}.meta.json")
    prompt = (d / f"{stem}.txt").read_bytes()
    response = d / "responses.json"
    targeted = set(meta["blueprint_ids"])
    writer_exit = load(d / "itens.exit.json")
    writer_hash = hashlib.sha256(prompt).hexdigest()
    guidance = d / "writer-guidance.txt"
    writer_hashes = {writer_hash}
    # Compatibilidade com uma tentativa histórica sem aprovados no processamento/Tier 1.
    # A exceção nunca vale para uma tentativa que produziu candidatos selecionáveis.
    if not rows and not tier1_rows and not proc["aprovados_ids"] and guidance.is_file():
        writer_hashes.add(hashlib.sha256(guidance.read_bytes() + b"\n\n" + prompt).hexdigest())
    if (proc["papel"] != plan["role"] or proc["tentativa"] != t
            or proc["model_id"] != plan["writer"] or proc["n_esperados"] != len(targeted)
            or meta["papel"] != plan["role"] or meta["tentativa"] != t
            or proc["idx_lote"] is not None or meta["idx_lote"] is not None
            or not targeted or not targeted <= set(ids)
            or len(targeted) != len(meta["blueprint_ids"]) or meta["n_blueprints"] != len(targeted)
            or proc["prompt_sha256"] != meta["prompt_sha256"] or writer_hash != meta["prompt_sha256"]
            or proc["prompt_hash"] != meta["prompt_hash"]
            or proc["response_sha256"] != hashlib.sha256(response.read_bytes()).hexdigest()
            or writer_exit["model"] != plan["writer"] or writer_exit["exit_status"] != 0
            or writer_exit["prompt_sha256"] not in writer_hashes
            or Counter(row["blueprint_id"] for row in load(response)["itens"]) != Counter(targeted)
            or len(set(proc["aprovados_ids"])) != len(proc["aprovados_ids"])
            or proc["n_aprovados"] != len(proc["aprovados_ids"])
            or not set(proc["aprovados_ids"]) <= targeted
            or set(meta["spec_hashes"]) != targeted
            or not set(approved) <= set(proc["aprovados_ids"])):
        raise ValueError(f"Auditoria de processamento inconsistente: {path}")
    for bid, row in tier1_records.items():
        if (row["papel"] != role or row["model_id"] != plan["writer"]
                or row["spec_hash"] != meta["spec_hashes"][bid]
                or row["prompt_hash"] != meta["prompt_hash"]
                or row.get("par_minimo_id") != pair_of.get(bid)):
            raise ValueError(f"Proveniência inconsistente: {path}: {bid}")
    return by_id


def collect(root, plan):
    pair_of = {bid: pair for pair, bids in plan["pairs"].items() for bid in bids}
    rows, missing, selected, batches, quarantine = [], [], [], [], []
    for batch, ids in enumerate(plan["eligible_batches"], 1):
        directory = root / f"batch-{batch:04d}"
        attempts = []
        for path in directory.glob("t*/accepted.jsonl"):
            if not re.fullmatch(r"t[1-9][0-9]*", path.parent.name):
                raise ValueError(f"Tentativa inválida: {path}")
            t = int(path.parent.name[1:])
            records = audited_records(path, plan, ids, t, pair_of)
            records, rejected = quarantine_masked(records, plan["pairs"], pair_of, batch, t)
            attempts.append((t, records))
            quarantine.extend(rejected)
        attempts.sort(key=lambda attempt: attempt[0])
        pending = set(ids)
        for bid in ids:
            if bid not in pending:
                continue
            pair = pair_of.get(bid)
            unit = [bid] if pair is None else plan["pairs"][pair]
            pending.difference_update(unit)
            entry = dict(batch=batch, pair=pair, ids=unit)
            choice = choose_unit(unit, attempts)
            if choice is None:
                missing.append(entry)
            else:
                t, records = choice
                rows.extend(records)
                selected.append(entry | {"attempt": t})
        batches.append(dict(batch=batch, audited_attempts=[t for t, _ in attempts]))
    out = root / "coverage"
    if out.resolve() != out:
        raise ValueError(f"Diretório de cobertura não pode passar por symlink: {out}")
    out.mkdir(exist_ok=True)
    status = {"role": plan["role"], "goal": plan["goal"], "accepted": len(rows),
              "missing_count": plan["goal"] - len(rows), "missing_units": missing,
              "selected_units": selected, "batches": batches, "complete": not missing,
              "quarantined_candidates": len(quarantine)}
    put(out / "accepted.jsonl", rows, jsonl=True)
    put(out / "quarantine-pii.jsonl", sorted(quarantine, key=lambda row: (
        row["batch"], row["attempt"], row["blueprint_id"],
    )), jsonl=True)
    put(out / "status.json", status)
    print(json.dumps({k: status[k] for k in ("role", "goal", "accepted", "missing_count", "complete")}))
    print(out / "status.json")
    return 0 if not missing else 3


def selftest():
    events = [dict(type="text", sessionID="s", part=dict(text="§2§ ```json\n"
              '{"itens":[{"blueprint_id":"b"}]}\n```'))]
    text = event_text("\n".join(map(json.dumps, events)))
    assert payload(text, "itens", "blueprint_id", ["b"])["itens"][0]["blueprint_id"] == "b"
    checks = [
        lambda: payload(text, "itens", "blueprint_id", ["b", "c"]),
        lambda: payload(text + "\n" + text, "itens", "blueprint_id", ["b"]),
        lambda: event_text(json.dumps({"type": "tool_use"})),
        lambda: event_text(json.dumps({"type": "error"})),
    ]
    for check in checks:
        try:
            check()
        except ValueError:
            continue
        raise AssertionError("Saída inválida foi aceita")
    left, right = {"blueprint_id": "a"}, {"blueprint_id": "b"}
    attempts = [(1, {"a": left}), (2, {"b": right})]
    assert choose_unit(["a", "b"], attempts) is None
    assert choose_unit(["a"], attempts) == (1, [left])
    assert choose_unit(["a", "b"], attempts + [(3, {"a": left, "b": right})]) == (3, [left, right])
    print("selftest: OK")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", *PHASES, "run-batch", "collect", "selftest"))
    p.add_argument("--role", choices=ROLES)
    p.add_argument("--workspace", type=Path, help="Cópia de trabalho da auditoria, fora do snapshot")
    p.add_argument("--writer", default=WRITER)
    p.add_argument("--judge", default=JUDGE)
    p.add_argument("--batch", type=int, help="Lote 1-based no plan.json")
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--allow-model", action="store_true", help="Obrigatório em write/judge")
    a = p.parse_args()
    if a.phase == "selftest":
        selftest()
        return 0
    if not a.role:
        p.error("--role obrigatório")
    if a.workspace is None:
        p.error("--workspace obrigatório")
    if a.attempt < 1 or a.timeout < 1:
        p.error("--attempt e --timeout positivos")
    if a.phase in {"write", "judge", "run-batch"} and not a.allow_model:
        p.error("Chamada ao modelo requer --allow-model")
    workspace = a.workspace.resolve()
    if workspace.is_relative_to(REPO):
        p.error("--workspace deve ficar fora do repositório")
    root = workspace / a.role
    if root.resolve() != root:
        p.error("Diretório de execução não pode ser symlink")
    root.mkdir(mode=0o700, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.phase == "plan":
            plan = official_plans()[a.role] | dict(writer=a.writer, judge=a.judge)
            path = root / "plan.json"
            if path.exists() and load(path) != plan:
                raise ValueError(f"Plano existente difere do oficial/configurado: {path}")
            put(path, plan)
            print(f"{path}: {GOAL} IDs, lotes {[len(b) for b in plan['eligible_batches']]}, "
                  f"{len(plan['pairs'])} pares; sem sobreposição dev/holdout/treino")
        else:
            plan = load(root / "plan.json")
            if plan["role"] != a.role or (plan["writer"], plan["judge"]) != (a.writer, a.judge):
                p.error("Papel ou modelos não correspondem ao plano")
            if a.phase == "collect":
                official = official_plans()[a.role] | dict(writer=a.writer, judge=a.judge)
                if plan != official:
                    raise ValueError("Plano não corresponde ao oficial")
                return collect(root, plan)
            batches = plan["eligible_batches"]
            if a.batch is None or not 1 <= a.batch <= len(batches):
                p.error(f"--batch obrigatório, no intervalo 1..{len(batches)}")
            for step in PHASES if a.phase == "run-batch" else (a.phase,):
                phase(step, root, a.role, batches[a.batch - 1], a.batch, a.attempt,
                      a.timeout, a.writer, a.judge)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"runner: {exc}")
