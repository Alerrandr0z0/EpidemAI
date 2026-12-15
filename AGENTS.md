# Agent guidance

## Delivery boundaries

- Commit each completed, verified stage separately; do not accumulate completed stages until the end. Keep unrelated working-tree changes out of those commits.
- PET-SAUDE is outside the current scope. Do not modify that repository or implement its integration unless explicitly authorized.

## Runtime and dependencies

- Use Python 3.12 and `uv`; the checked-in `uv.lock` is authoritative. `make instalar` runs `uv sync --locked --all-extras`.
- On Linux, `torch` and `torchvision` resolve from the explicit CPU-only PyTorch index. Do not casually replace this with the default CUDA wheels.
- The Makefile exports `PYTHONPATH=src:experiments` and the `EPIDEMAI_*` data paths. Prefer Make targets or `uv run --locked --all-extras` so commands use the managed environment.

## Layout and boundaries

- Production code is only `src/epidemai/`; `experiments/` contains measurement/evaluation scripts and is intentionally excluded from the wheel. Tests are in `tests/`.
- `src/epidemai/` follows strict acyclic layering enforced by `.importlinter` (`docs/adr/ADR-008-arquitetura-pacotes-contratos.md`): `epidemai.http` (`api.py`) → `epidemai.aplicacao` (`container.py`, `orquestrador_chat.py`, `roteador_nlu.py`, `contratos.py`) → independent domain subsystems `epidemai.rag` | `epidemai.consultas` | `epidemai.nlu` → pure `epidemai.core` (`config.py`, `telemetria.py`, `contratos.py`). Import canonical modules directly (e.g., `epidemai.http.api`, `epidemai.rag.indexacao.indexar`, `epidemai.core.config`); legacy root compatibility shims were removed and only `epidemai.__init__` retains lazy top-level exports.
- Retrieval uses pure Convex Fusion (`colibri-32k-ov-int8` OpenVINO INT8 dense + BM25S lexical), with no cross-encoder reranker in production.
- NLU runtime is canonical and linear in `src/epidemai/nlu/` (single v8/K5 `2.0.0` architecture on `nlu-caminho-b-v8`, OpenVINO INT8/NumPy runtime with optional PyTorch `ModeloNLU`); training/evaluation import it. Do not recreate copies under `experiments/` or import experimental loaders from production.
- NLU v8 predicts components/decisions/dependencies, not executable query parameters. `epidemai.consultas` (`PlanejadorEncoder` and `escopo.py`) must materialize only the slots declared in the catalog; unknown restrictions and unsupported dependencies must clarify, never fall back to the historical Bi-Encoder.
- HTTP analytical requests now use `epidemai.consultas` (`catalogo`/`orquestrador`): propose first, execute only the signed confirmed plan. Do not reconnect the historical SRAG SQL modules as a fallback. Their standalone tests were discarded with legacy SRAG/SQL cleanup.
- `EPIDEMAI_CAPACIDADES` selects a trusted provider-owned catalog; no neighboring-repo default. Show `recorte_publico` and arguments before confirmation; never persist its token or reinterpret confirmation through the LLM. See `docs/integracoes-consultas.md`.
- The documental shortcut is deliberately limited to complete single-word definitions without history. Do not grow it into an SRAG rules engine or map NLU v8 `fora_escopo` to DOCUMENTAL: the evaluated model has no documental route label.
- The service is the HTTP/API owner: `epidemai.http.api` → `epidemai.aplicacao.orquestrador_chat` → `epidemai.rag` (`pipeline`, `recuperacao`, `geracao`) + `epidemai.consultas`. Consumers should use REST, not import this package from the neighboring SRAGBack repo.
- The local stack is split across processes: LLM server (`gwenedeg`/`llama-server`) on `:8081`, EpidemAI on `:8002`, and SRAGBack/SRAGFront in neighboring repositories on `:8001`/`:5174`. This repo intentionally has no SRAGBack target.
- `data/epidemai.db`, embedding caches, Hugging Face model caches, and GGUF LLM weights are runtime state, not wheel/image contents. Index changes go through `make indexar`, which builds, validates, benchmarks, and publishes atomically.

## Verification

- Fast local loop: `make test-fast`. It excludes `slow` and `integration`; `tests/conftest.py` uses a tiny SQLite corpus and deterministic vectors, so tests must not require a downloaded model, live LLM, or production index.
- Full suite: `make test-all`; focused test: `uv run --locked --all-extras pytest tests/test_api.py -q` (replace the path or add `-k` as needed).
- Match CI before a broad change, in this order: `make lint`, `make arquitetura`, `make format-check`, `make type-check`, `make test-fast`, `make audit`, then `uv build`. `make verificar-testes` checks that existing assertions were not weakened.
- `make lint` is intentionally a narrow Ruff error/import check. `make format-check` currently covers the documented incremental file `tests/test_llm_tipagem_regressao.py`; do not expand either scope silently.
- `make type-check` covers a deliberate list of contract/config modules with `mypy --follow-imports=skip --ignore-missing-imports`, not the whole tree.

## Running the service

- `make subir` starts the LLM server (`gwenedeg`/`llama-server`) and the API, waits for readiness, and warms the LLM engine; `make doctor` diagnoses the complete chain; `make parar` stops local processes. `make llm`/`make serve` are the focused alternatives.
- `GET /health` is liveness-only and should remain independent of the index, models, and LLM. `/status` reports dependency state; `/buscar` exercises retrieval without inference; `/perguntar` runs the full pipeline.
- The API and Docker services are intentionally bound to loopback on the host and have no authentication. Do not expose them publicly by changing the compose port bindings without adding an appropriate security design.
- Docker uses `docker compose up -d` (`api` builds from `Dockerfile --target api`, while `llm` runs `jeko/gwenedeg:latest`). Keep model weights, the SQLite index, and Hugging Face cache mounted as volumes; the API uses one worker because the Retriever/pipeline hold process state.

## Documentation and experiments

- `docs/PENDENCIAS.md` is the live measurement/backlog record; `docs/archive/` is historical. Do not turn archived reports/specs into parallel plans.
- Defaults in `src/epidemai/core/config.py` are measurement-backed. When changing retrieval/chunking defaults, update the relevant measurement record and focused tests rather than relying on intuition.
- Evaluation and benchmark commands can reindex or run for minutes; use the corresponding `make avaliar*` or `make benchmark-estagios` target explicitly and avoid mixing their generated data with the production index.
