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
from uuid import UUID, uuid4

REPO = Path(__file__).resolve().parents[6]
WRITER = "openai/gpt-6.1-terra#medium"
JUDGE = "openai/gpt-6.2-sol#low"
PENDING_JUDGE = "openai/gpt-6.1-sol#low"
PENDING_WRITER = "openai/gpt-6.1-sol#low"
AUTHORIZATION = "pending-judge.json"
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


PROFILE_DIRS = ("config", "data", "state", "cache")
MODEL_PHASES = {"write", "judge", "run-batch"}


def validate_profile(path, workspace):
    profile = path.resolve(strict=True)
    if (profile.is_relative_to(REPO) or REPO.is_relative_to(profile)
            or profile.is_relative_to(workspace) or workspace.is_relative_to(profile)):
        raise ValueError("Perfil standalone deve ficar separado do repositório e do workspace")
    if not profile.is_dir() or profile.stat().st_uid != os.getuid() or profile.stat().st_mode & 0o077:
        raise ValueError("Perfil standalone deve ser um diretório privado do usuário atual")
    for name in PROFILE_DIRS:
        directory = profile / name
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"Perfil standalone requer diretório local: {name}")
    return profile


def model_call(directory, prompt, model, output, key, id_key, expected, timeout, *, profile,
               authorization_id=None):
    raw = directory / f"{key}.events.jsonl"
    err = directory / f"{key}.stderr"
    status = directory / f"{key}.exit.json"
    provenance = {"model": model, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    if authorization_id is not None:
        provenance["authorization_id"] = authorization_id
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
        env = {key: value for key, value in os.environ.items()
               if key in {"PATH", "LANG", "TZ"} or key.startswith("LC_")}
        env.update({f"XDG_{name.upper()}_HOME": str(profile / name) for name in PROFILE_DIRS})
        env.update(HOME=str(profile), OPENCODE_DISABLE_EXTERNAL_SKILLS="true",
                   OPENCODE_DISABLE_PROJECT_CONFIG="true")
        with tempfile.TemporaryDirectory(prefix="private-", dir=directory) as cwd:
            config_path = Path(cwd) / "opencode.json"
            put(config_path, config)
            env["OPENCODE_CONFIG"] = str(config_path)
            env["PWD"] = cwd  # The CLI resolves its Location from PWD.
            # Message inline: no attachment, filename, history, --continue or --session.
            argv = ["opencode", "run", "--standalone", "--archived", "--format", "json", "-m", model,
                    "--agent", "isolated-nlu"]
            argv.extend(("--", prompt))
            with raw.open("xb") as out, err.open("xb") as stderr:
                try:
                    code = subprocess.run(argv, cwd=cwd, env=env, stdout=out, stderr=stderr,
                                          stdin=subprocess.DEVNULL, timeout=timeout).returncode
                except subprocess.TimeoutExpired:
                    code = 124
            put(status, provenance | {"exit_status": code})
    meta = load(status)
    if meta != provenance | {"exit_status": 0}:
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


def verify_blind(blind, records):
    from dataset_analitico.corpus import lotes_cli as cli

    if blind == cli.montar_prompt_round_trip(records):
        return
    by_id = {str(r["anotacao"]["id"]): r for r in records}
    order = [str(r["id"]) for r in json.loads(blind.split("\nITENS:\n", 1)[1])]
    if Counter(order) != Counter(by_id.keys()) or blind != cli.montar_prompt_round_trip(
        [by_id[i] for i in order]
    ):
        raise ValueError("Prompt cego não corresponde ao cache Tier 1")


def verify_pending_judgment(d, records, authorization):
    blind = (d / "blind-rt.txt").read_bytes()
    verify_blind(blind.decode(), records)
    expected = [str(r["anotacao"]["id"]) for r in records]
    evidence = {
        "exit_status": 0, "model": authorization["judge"],
        "prompt_sha256": hashlib.sha256(blind).hexdigest(),
        "authorization_id": authorization["authorization_id"],
    }
    if load(d / "julgamentos.exit.json") != evidence or load(d / "judgments.json") != payload(
        event_text((d / "julgamentos.events.jsonl").read_text()), "julgamentos", "id", expected,
    ):
        raise ValueError("Execução do juiz pendente não confere com autorização/prompt/eventos")


def verify_pending_writer_prompt(root, contents, sidecar, writer):
    from dataset_analitico.corpus import lotes_cli as cli

    blueprints = cli.carregar_blueprints_papel("holdout_externo")
    by_id = {bp.blueprint_id: bp for bp in blueprints}
    openings = cli._coletar_aberturas_cache(
        root / "coverage" / "accepted.jsonl", prompt_hash=sidecar["prompt_hash"], model_id_cache=writer,
    )
    expected = cli.montar_prompt_lote_realizacao(
        [by_id[bid] for bid in sidecar["blueprint_ids"]], aberturas_proibidas=openings,
    )
    if expected.encode() != contents or openings != sidecar["aberturas_proibidas_herdadas"]:
        raise ValueError("Prompt pendente não reproduz exportação oficial do próprio split")


def verify_pending_writer_execution(d, receipt, writer, prompt_hash, authorization, ids):
    expected = dict(exit_status=0, model=writer, prompt_sha256=prompt_hash,
                    authorization_id=authorization["authorization_id"])
    if receipt != expected or load(d / "responses.json") != payload(
        event_text((d / "itens.events.jsonl").read_text()), "itens", "blueprint_id", ids,
    ):
        raise ValueError("Execução do redator pendente não confere com autorização/prompt/eventos")


def phase(which, root, role, ids, batch, t, timeout, writer, judge, *, profile=None,
          orientacao_redator=None):
    from dataset_analitico.corpus import lotes_cli as cli
    if orientacao_redator is not None and which != "export":
        raise ValueError("Orientação ao redator permitida somente em export")
    if which in MODEL_PHASES and profile is None:
        raise ValueError("Fase de modelo requer perfil standalone explícito")
    d = root / f"batch-{batch:04d}" / f"t{t}"
    if d.resolve() != d:
        raise ValueError(f"Diretório de tentativa não pode passar por symlink: {d}")
    authorization = None
    if writer == PENDING_WRITER or judge == PENDING_JUDGE or (d / AUTHORIZATION).exists():
        plan = load(root / "plan.json")
        authorization = pending_authorization(d, plan, batch, t)
        if (authorization is None or role != plan["role"]
                or writer != authorization.get("writer", plan["writer"])
                or judge != authorization["judge"] or sorted(ids) != authorization["blueprint_ids"]
                or orientacao_redator is not None):
            raise ValueError("Fase incompatível com autorização do juiz pendente")
        if which in MODEL_PHASES:
            require_pending(collect(root, plan, dry_run=True), batch, ids)
    d.mkdir(parents=True, exist_ok=True)
    prompt = d / f"{role}_prompt_selecao_t{t}.txt"
    meta = prompt.with_suffix(".meta.json")
    responses, cache = d / "responses.json", d / "isolated.jsonl"
    proc = d / f"auditoria_{role}_selecao_t{t}.json"
    t1cache, t1done = d / "tier1.jsonl", d / "tier1-result.json"
    rt, judgments = d / "blind-rt.txt", d / "judgments.json"
    audit, final = d / "audit-rt.json", d / "accepted.jsonl"
    opening_writer = plan["writer"] if authorization else writer
    provenance = ("opencode-cli-blind:" + authorization["authorization_id"]
                  if authorization else "opencode-cli-blind")
    if authorization and meta.exists():
        sidecar = load(meta)
        if ("orientacao_redator_sha256" in sidecar or (d / "writer-guidance.txt").exists()
                or sorted(sidecar["blueprint_ids"]) != sorted(ids)):
            raise ValueError("Exportação incompatível com autorização do juiz pendente")
    if which == "export" and orientacao_redator is not None and (meta.exists() or prompt.exists()):
        sidecar = load(meta) if meta.is_file() else {}
        guidance = orientacao_redator.encode()
        prefix = "ORIENTAÇÃO ADICIONAL AO REDATOR:\n".encode() + guidance + b"\n\n"
        contents = prompt.read_bytes() if prompt.is_file() else b""
        if (not orientacao_redator.strip() or not contents.startswith(prefix)
                or sidecar.get("orientacao_redator_sha256") != hashlib.sha256(guidance).hexdigest()
                or sidecar.get("prompt_sha256") != hashlib.sha256(contents).hexdigest()
                or (sidecar.get("papel"), sidecar.get("tentativa")) != (role, t)
                or Counter(sidecar.get("blueprint_ids", [])) != Counter(ids)):
            raise ValueError("Exportação existente com orientação incompatível; use nova tentativa")
    elif which == "export" and not meta.exists():
        openings = root / "coverage" / "accepted.jsonl"
        if openings.resolve() != openings:
            raise ValueError(f"Cache de aberturas não pode passar por symlink: {openings}")
        allowed_models = {opening_writer, PENDING_WRITER} if role == "holdout_externo" else {opening_writer}
        if openings.exists() and any(
            row["papel"] != role or row["model_id"] not in allowed_models or masked(row)
            for row in lines(openings)
        ):
            raise ValueError(f"Cache de aberturas inválido: {openings}; rode collect")
        cli.exportar_prompt_lote(
            papel=role, ids_csv=",".join(ids), tentativa=t, saida_dir=d,
            aberturas_de_cache=openings, model_id_cache=opening_writer,
            orientacao_redator=orientacao_redator,
        )
    elif which == "write" and not responses.exists():
        sidecar = load(meta)
        contents = prompt.read_bytes()
        if (sidecar["papel"] != role or Counter(sidecar["blueprint_ids"]) != Counter(ids)
                or hashlib.sha256(contents).hexdigest() != sidecar["prompt_sha256"]):
            raise ValueError("Prompt ou sidecar não confere com o plano")
        if authorization:
            verify_pending_writer_prompt(root, contents, sidecar, opening_writer)
        model_call(d, contents.decode(), writer, responses, "itens", "blueprint_id", ids, timeout,
                   profile=profile, authorization_id=authorization["authorization_id"]
                   if authorization and "writer" in authorization else None)
    elif which == "process" and not proc.exists():
        # A crash may leave an isolated cache without its completion audit.
        if cache.exists():
            raise ValueError(f"Cache parcial sem auditoria: {cache}; use outra tentativa")
        if authorization and "writer" in authorization:
            verify_pending_writer_execution(d, load(d / "itens.exit.json"), writer,
                                            hashlib.sha256(prompt.read_bytes()).hexdigest(), authorization, ids)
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
        if authorization and not set(approved) <= set(authorization["blueprint_ids"]):
            raise ValueError("Tier 1 abrange ID não autorizado")
        if not approved:
            if which == "audit" and not final.exists():
                put(audit, {"papel": role, "model_id": writer, "judge_model_id": judge,
                            "n_itens": 0, "quarentena_blueprint_ids": [],
                            **({"proveniencia_tier2": provenance} if authorization else {})})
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
            verify_blind(blind, records)
            model_call(d, blind, judge, judgments, "julgamentos", "id",
                       [str(r["anotacao"]["id"]) for r in records], timeout, profile=profile,
                       authorization_id=authorization["authorization_id"] if authorization else None)
        elif which == "audit" and not final.exists():
            if authorization:
                verify_pending_judgment(d, records, authorization)
            cli.main(["auditar-rt", *common, "--julgamentos", str(judgments),
                      "--judge-model-id", judge, "--proveniencia-tier2", provenance,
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


def require_pending(status, batch, ids):
    expected = [bid for unit in status["missing_units"] if unit["batch"] == batch for bid in unit["ids"]]
    if not expected or Counter(expected) != Counter(ids):
        raise ValueError("Informe exatamente os IDs pendentes do lote, com pares completos")


def pending_authorization(directory, plan, batch, attempt):
    path = directory / AUTHORIZATION
    if path.is_symlink():
        raise ValueError("Autorização não pode ser symlink")
    if not path.exists():
        return None
    auth = load(path)
    ids = auth["blueprint_ids"]
    token = UUID(auth["authorization_id"])
    models = (auth["writer"], auth["judge"]) if "writer" in auth else (WRITER, auth["judge"])
    valid_models = (PENDING_WRITER, JUDGE) if "writer" in auth else (WRITER, PENDING_JUDGE)
    if (plan["role"] != "holdout_externo" or plan["judge"] != JUDGE or models != valid_models
            or ("writer" in auth and plan["writer"] != WRITER)
            or (auth["role"], auth["batch"], auth["attempt"]) != (plan["role"], batch, attempt)
            or token.version != 4 or str(token) != auth["authorization_id"]
            or not ids or ids != sorted(set(ids)) or not set(ids) <= set(plan["eligible_batches"][batch - 1])
            or any(set(pair) & set(ids) and not set(pair) <= set(ids) for pair in plan["pairs"].values())):
        raise ValueError("Autorização de juiz pendente inconsistente")
    return auth


def authorize_pending(root, plan, batch, attempt, ids, *, writer=None, judge=None):
    if plan["role"] != "holdout_externo" or plan["judge"] != JUDGE:
        raise ValueError("Autorização permitida apenas para holdout com plano histórico")
    dual = writer is not None or judge is not None
    if dual and (plan["writer"] != WRITER or (writer, judge) != (PENDING_WRITER, JUDGE)):
        raise ValueError("Dupla autorizada requer Sol 6.1 Low redator e Sol 6.2 Low juiz")
    require_pending(collect(root, plan, dry_run=True), batch, ids)
    parent = root / f"batch-{batch:04d}"
    directory = parent / f"t{attempt}"
    prior = [int(path.name[1:]) for path in parent.glob("t*") if re.fullmatch(r"t[1-9][0-9]*", path.name)]
    if directory.resolve() != directory or attempt <= max(prior, default=0):
        raise ValueError("Autorização requer nova tentativa posterior às existentes")
    directory.mkdir(parents=True, exist_ok=False)
    put(directory / AUTHORIZATION, dict(
        role=plan["role"], batch=batch, attempt=attempt, judge=judge if dual else PENDING_JUDGE,
        blueprint_ids=sorted(ids), authorization_id=str(uuid4()),
    ) | ({"writer": writer} if dual else {}))
    print(directory / AUTHORIZATION)


def audited_records(path, plan, ids, t, pair_of):
    d = path.parent
    authorization = pending_authorization(d, plan, int(d.parent.name[6:]), t) if (
        (d / AUTHORIZATION).exists() or (d / AUTHORIZATION).is_symlink()
    ) else None
    writer = authorization.get("writer", plan["writer"]) if authorization else plan["writer"]
    approved = load(d / "tier1-result.json")["approved"]
    rt = load(d / "audit-rt.json")
    rejected = rt["quarentena_blueprint_ids"]
    tier1_rows = list(lines(d / "tier1.jsonl"))
    tier1_records = {row["blueprint_id"]: row for row in tier1_rows}
    rows = list(lines(path))
    by_id = {row["blueprint_id"]: row for row in rows}
    if (rt["papel"] != plan["role"] or rt["model_id"] != writer
            or rt["judge_model_id"] != (authorization["judge"] if authorization else plan["judge"])
            or rt["n_itens"] != len(approved)
            or len(set(approved)) != len(approved) or len(set(rejected)) != len(rejected)
            or not set(rejected) <= set(approved) or not set(approved) <= set(ids)
            or len(tier1_rows) != len(tier1_records) or set(tier1_records) != set(approved)
            or len(by_id) != len(rows) or set(by_id) != set(approved) - set(rejected)):
        raise ValueError(f"Auditoria/cobertura inconsistente: {path}")
    for bid, row in by_id.items():
        if (row != tier1_records[bid] or row["model_id"] != writer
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
            or proc["model_id"] != writer or proc["n_esperados"] != len(targeted)
            or meta["papel"] != plan["role"] or meta["tentativa"] != t
            or proc["idx_lote"] is not None or meta["idx_lote"] is not None
            or not targeted or not targeted <= set(ids)
            or len(targeted) != len(meta["blueprint_ids"]) or meta["n_blueprints"] != len(targeted)
            or proc["prompt_sha256"] != meta["prompt_sha256"] or writer_hash != meta["prompt_sha256"]
            or proc["prompt_hash"] != meta["prompt_hash"]
            or proc["response_sha256"] != hashlib.sha256(response.read_bytes()).hexdigest()
            or writer_exit["model"] != writer or writer_exit["exit_status"] != 0
            or writer_exit["prompt_sha256"] not in writer_hashes
            or Counter(row["blueprint_id"] for row in load(response)["itens"]) != Counter(targeted)
            or len(set(proc["aprovados_ids"])) != len(proc["aprovados_ids"])
            or proc["n_aprovados"] != len(proc["aprovados_ids"])
            or not set(proc["aprovados_ids"]) <= targeted
            or set(meta["spec_hashes"]) != targeted
            or not set(approved) <= set(proc["aprovados_ids"])):
        raise ValueError(f"Auditoria de processamento inconsistente: {path}")
    if authorization:
        if "writer" in authorization:
            verify_pending_writer_execution(d, writer_exit, writer, writer_hash, authorization, targeted)
        if (targeted != set(authorization["blueprint_ids"]) or "orientacao_redator_sha256" in meta
                or guidance.exists() or writer_exit["prompt_sha256"] != writer_hash
                or rt.get("proveniencia_tier2") != "opencode-cli-blind:" + authorization["authorization_id"]):
            raise ValueError(f"Autorização não confere com prompt ou auditoria: {path}")
        from dataset_analitico.corpus import lotes_cli as cli

        by_bp = {bp.blueprint_id: bp for bp in cli.carregar_blueprints_papel(role)}
        if prompt != cli.montar_prompt_lote_realizacao(
            [by_bp[bid] for bid in meta["blueprint_ids"]],
            aberturas_proibidas=meta["aberturas_proibidas_herdadas"],
        ).encode():
            raise ValueError(f"Prompt pendente não reproduz exportação oficial: {path}")
        if tier1_rows:
            verify_pending_judgment(d, tier1_rows, authorization)
            judgments = cli._carregar_julgamentos([d / "judgments.json"])
            accepted, _, _ = cli.avaliar_round_trip_nivel2(
                tier1_rows, judgments, rejeitar_divergencia_arestas=True, propagar_pares_minimos=True,
                exigir_julgamento_completo=True, descartar_pares_orfaos=True,
            )
            if set(by_id) != {row["blueprint_id"] for row in accepted}:
                raise ValueError(f"Auditoria pendente não reproduz o Round-Trip: {path}")
    for bid, row in tier1_records.items():
        if (row["papel"] != role or row["model_id"] != writer
                or row["spec_hash"] != meta["spec_hashes"][bid]
                or row["prompt_hash"] != meta["prompt_hash"]
                or row.get("par_minimo_id") != pair_of.get(bid)):
            raise ValueError(f"Proveniência inconsistente: {path}: {bid}")
    return by_id


def collect(root, plan, *, dry_run=False):
    pair_of = {bid: pair for pair, bids in plan["pairs"].items() for bid in bids}
    rows, missing, selected, batches, quarantine = [], [], [], [], []
    tokens = set()
    for batch, ids in enumerate(plan["eligible_batches"], 1):
        directory = root / f"batch-{batch:04d}"
        attempts = []
        authorized = {}
        for auth in directory.glob(f"t*/{AUTHORIZATION}"):
            if not re.fullmatch(r"t[1-9][0-9]*", auth.parent.name):
                raise ValueError(f"Tentativa inválida: {auth}")
            t = int(auth.parent.name[1:])
            manifest = pending_authorization(auth.parent, plan, batch, t)
            token = manifest["authorization_id"]
            if token in tokens:
                raise ValueError("UUID de autorização duplicado")
            tokens.add(token)
            authorized[t] = manifest
        for path in directory.glob("t*/accepted.jsonl"):
            if not re.fullmatch(r"t[1-9][0-9]*", path.parent.name):
                raise ValueError(f"Tentativa inválida: {path}")
            t = int(path.parent.name[1:])
            records = audited_records(path, plan, ids, t, pair_of)
            records, rejected = quarantine_masked(records, plan["pairs"], pair_of, batch, t)
            attempts.append((t, records))
            quarantine.extend(rejected)
        attempts.sort(key=lambda attempt: attempt[0])
        legacy = [(t, records) for t, records in attempts if t not in authorized]
        if authorized:
            units = [[bid] for bid in ids if bid not in pair_of] + [
                pair for pair in plan["pairs"].values() if set(pair) <= set(ids)
            ]
            checked = list(legacy)
            for t, manifest in sorted(authorized.items()):
                already = {bid for unit in units if choose_unit(unit, checked) for bid in unit}
                if already.intersection(manifest["blueprint_ids"]):
                    raise ValueError("Autorização abrange unidade já aprovada")
                if match := next((item for item in attempts if item[0] == t), None):
                    checked.append(match)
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
                selected.append(entry | {"attempt": t} | (
                    {"judge": authorized[t]["judge"], "authorization_id": authorized[t]["authorization_id"]}
                    | ({"writer": authorized[t]["writer"]} if "writer" in authorized[t] else {})
                    if t in authorized else {}
                ))
        batches.append(dict(batch=batch, audited_attempts=[t for t, _ in attempts]))
    out = root / "coverage"
    if out.resolve() != out:
        raise ValueError(f"Diretório de cobertura não pode passar por symlink: {out}")
    status = {"role": plan["role"], "goal": plan["goal"], "accepted": len(rows),
              "missing_count": plan["goal"] - len(rows), "missing_units": missing,
              "selected_units": selected, "batches": batches, "complete": not missing,
              "quarantined_candidates": len(quarantine)}
    if dry_run:
        return status
    out.mkdir(exist_ok=True)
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
    p.add_argument("phase", choices=("plan", *PHASES, "authorize-pending", "run-batch", "collect", "selftest"))
    p.add_argument("--role", choices=ROLES)
    p.add_argument("--workspace", type=Path, help="Cópia de trabalho da auditoria, fora do snapshot")
    p.add_argument("--writer", default=WRITER)
    p.add_argument("--judge", default=JUDGE)
    p.add_argument("--batch", type=int, help="Lote 1-based no plan.json")
    p.add_argument("--pending-ids", help="IDs separados por vírgula, somente em authorize-pending")
    p.add_argument("--pending-writer", help="Redator por tentativa, somente em authorize-pending")
    p.add_argument("--pending-judge", help="Juiz por tentativa, somente em authorize-pending")
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--allow-model", action="store_true", help="Obrigatório em write/judge/run-batch")
    p.add_argument("--standalone-profile", type=Path, help="Perfil privado, autenticado, para fases de modelo")
    p.add_argument("--orientacao-redator", type=Path, help="Arquivo UTF-8, somente em export")
    a = p.parse_args()
    if a.orientacao_redator is not None and a.phase != "export":
        p.error("--orientacao-redator permitido somente em export")
    if (a.pending_ids is not None) != (a.phase == "authorize-pending"):
        p.error("--pending-ids é obrigatório e exclusivo de authorize-pending")
    if (a.pending_writer is not None or a.pending_judge is not None) and a.phase != "authorize-pending":
        p.error("--pending-writer e --pending-judge são exclusivos de authorize-pending")
    if a.phase == "authorize-pending" and a.role != "holdout_externo":
        p.error("authorize-pending exclusivo de holdout_externo")
    if a.judge == PENDING_JUDGE or a.writer == PENDING_WRITER:
        p.error("Sol 6.1 Low só pode ser selecionado via authorize-pending")
    if a.phase == "selftest":
        selftest()
        return 0
    if not a.role:
        p.error("--role obrigatório")
    if a.workspace is None:
        p.error("--workspace obrigatório")
    if a.attempt < 1 or a.timeout < 1:
        p.error("--attempt e --timeout positivos")
    if a.phase in MODEL_PHASES and (not a.allow_model or a.standalone_profile is None):
        p.error("Fase de modelo requer --allow-model e --standalone-profile")
    workspace = a.workspace.resolve()
    if workspace.is_relative_to(REPO):
        p.error("--workspace deve ficar fora do repositório")
    profile = validate_profile(a.standalone_profile, workspace) if a.phase in MODEL_PHASES else None
    guida = a.orientacao_redator.read_bytes().decode("utf-8") if a.orientacao_redator is not None else None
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
            if a.phase in {"collect", "authorize-pending"}:
                official = official_plans()[a.role] | dict(writer=a.writer, judge=a.judge)
                if plan != official:
                    raise ValueError("Plano não corresponde ao oficial")
                if a.phase == "collect":
                    return collect(root, plan)
            batches = plan["eligible_batches"]
            if a.batch is None or not 1 <= a.batch <= len(batches):
                p.error(f"--batch obrigatório, no intervalo 1..{len(batches)}")
            if a.phase == "authorize-pending":
                authorize_pending(root, plan, a.batch, a.attempt, a.pending_ids.split(","),
                                  writer=a.pending_writer, judge=a.pending_judge)
                return 0
            directory = root / f"batch-{a.batch:04d}" / f"t{a.attempt}"
            auth = pending_authorization(directory, plan, a.batch, a.attempt)
            ids = auth["blueprint_ids"] if auth else batches[a.batch - 1]
            judge = auth["judge"] if auth else a.judge
            writer = auth.get("writer", a.writer) if auth else a.writer
            for step in PHASES if a.phase == "run-batch" else (a.phase,):
                phase(step, root, a.role, ids, a.batch, a.attempt,
                      a.timeout, writer, judge, profile=profile, orientacao_redator=guida)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"runner: {exc}")
