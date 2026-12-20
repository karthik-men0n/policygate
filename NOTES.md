# Engineering notes

## Environment and pinned τ² source

- Python 3.12.16 (managed by uv 0.14.0). The system Python 3.11 was used only to install `uv`; the project environment is `.venv` with Python 3.12.
- τ²-bench source commit: `9daa383b5fe51615248e320759c86a9e100ba5fa` (2026-12-18). The repository is large because it contains historical results, so `D:\tau2-bench` is a shallow, blob-filtered sparse checkout with `src/`, `data/tau2/domains/retail`, `data/tau2/domains/airline`, and `data/tau2/domains/mock`. The installed editable package is `tau2==2.0.0` from that commit.
- No τ² source file was modified. `policygate.run_tau2` registers `gated_agent` before importing `tau2.cli.main`, and the CLI accepts it (verified with `--help` and `--dry-run`).
- Windows redirected stdout defaulted to cp1252 and crashed when τ² printed its Greek-symbol help text. `policygate/run_tau2.py` reconfigures stdout/stderr to UTF-8 before importing τ²; this is a Windows I/O fix, not a τ² patch.

## Differences found against SPEC §4 (source followed)

1. **Modified pending-order status is singular in the source.** `tau2/domains/retail/data_model.py` defines `"pending (item modified)"`, while SPEC §7's `once_per_order` table says `"pending (items modified)"`. The check follows the installed source and also accepts the plural spelling defensively. The unit test uses the source spelling.
2. **`get_item_details` returns a `Variant`, not an object with `product_id`.** The source `Variant` has `item_id`, `options`, `available`, and `price` only. `build_state` maps the item to a product when a result actually contains `product_id`, as SPEC §6 says, but in normal τ² use the product mapping comes from `get_product_details` or order items.
3. **Current `LLMAgent.__init__` has an `additional_stop_tool_names` parameter** in addition to the four arguments listed in SPEC §4. `GatedAgent` passes the four documented arguments and inherits the default empty set; ordinary retail/airline agents do not use terminating tools.
4. **Current text-run results are monolithic JSON** at `data/simulations/<save-to>/results.json`, matching SPEC §13. `Results.load` also auto-detects the directory format used by voice runs, so the metrics/replay tools accept either.
5. **τ² CLI defaults/options have grown on `main`.** The commands in SPEC §13 still parse; a dry run confirmed `--agent gated_agent`, seed 300, the substring scorer and the model arguments. No `--benchmark` flag is required for a custom text run.

## Implementation decisions

- `Gate.check_detailed` returns the documented `GateResult` plus all applicable `RuleOutcome` rows (including passes) for the demo. `Gate.check` remains the compact API used by tests and evaluation. `GatedAgent` logs the documented `GateResult` fields and adds `conv_id` and `args` so false-block attribution is possible.
- `GatedAgent` has optional in-memory callbacks for demo SSE events. They do not alter state, persistence, or gate decisions and are `None` in τ² benchmark runs.
- The status check accepts both singular and plural `pending (item modified)` spellings; this cannot weaken a policy precondition because both indicate a previously modified pending order.
- `gift_card_covers_total` and `gift_card_covers_difference` short-circuit to pass for a non-gift-card method (after the user profile is observed), matching the explicit OR in SPEC §7. Item/product validity is enforced independently by `same_product`.
- `items_in_order` and `same_product` treat empty equal lists literally as “every id/each pair”, matching the table wording. Real τ² write tools separately reject unusable empty item lists.
- The compiler verifies quotes with the same whitespace normalisation used by the rule loader. This accepts line-wrapped exact policy text while rejecting paraphrase or altered words. Unknown checks and non-matching quotes are dropped before YAML is written.
- Savings row mapping is defensive because no live response was available. Candidate field names cover common actual/Opus/savings/cache/token spellings; raw rows are retained and unmapped values remain `n/a`.

## Verification performed

- `uv run pytest -q`: **64 passed** (one third-party `audioop` deprecation warning from τ²).
- `uv run python -m eval.bench_gate`: 1,000 calls per domain, p95 below 5 ms, zero check errors; numbers are in `results/gate_latency.md`.
- `uv run python -m eval.make_scenarios`: generated six scenarios from the retail database only (no tasks read).
- `uv run python -m eval.verify_scenarios`: 6/6 ideal demo writes matched their expected rule outcome using actual τ² read-tool responses. This is offline verification, not the live model demo.
- `uv run python -m policygate.run_tau2 run ... --dry-run`: CLI accepted `gated_agent`, seed 300, Fireworks base URL, `openai/auto`, and substring scorer. No model request was made.
- `uv run python -m eval.metrics` and `eval.replay`: generated reports with `n/a`/zero replayed calls because no live arm outputs exist.
- `uv run python -m policygate.savings`: generated `results/cost.md` stating credentials are missing.
- `uv run python -m policygate.compiler ...`: generated `results/compiler.md` stating the live call was not run because `FIREWORKS_API_KEY` is missing.

## Pending live work (blocked only by missing credentials)

- No `FIREWORKS_API_KEY`, `NEXUS_ACCOUNT_ID`, or filled `.env` exists in this environment. Consequently no live smoke run, 50-task × 2-trial arms, claims call, compiler call, usageSavings request, or browser-driven model demo was attempted.
- Once credentials are present: run `bash eval/run_all.sh`, then `eval.metrics`, `eval.replay`, both compiler commands, and `policygate.savings`; manually walk the six demo scenarios in both Enforce and Off modes; record a short demo video/GIF and a Nexus usage screenshot for the README.
