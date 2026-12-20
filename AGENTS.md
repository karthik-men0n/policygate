# AGENTS.md: instructions for the coding agent (Codex on Fireworks Nexus)

**SPEC.md is the technical specification. Read it fully before your first task, and reread the relevant section before each milestone.** Work one milestone (SPEC §16) at a time and commit after each.

## Non-negotiable rules

1. **Never commit or log secrets.**
   - `.env` is gitignored.
   - Never put any key in `--agent-llm-args` or `--user-llm-args`: tau2 writes those into result files.
   - Never send provider keys (such as `x-anthropic-api-key`) from code. Claude access comes from the account-level Provider Key.
2. **The rules come from policy text only.** Use the reference rule files in `rules/` and the compiler. Never open tau2 task files (`tasks.json`, `evaluation_criteria`, expected actions) when writing rules, checks, prompts or scenarios. Only `eval/metrics.py` and `eval/replay.py` may read tasks.
3. **Every reported number comes from a script output in `results/`.** Never type a number by hand. Report bad numbers too.
4. **Keep the tests green.** Run `uv run pytest -q` after every change, and never continue on red.
5. **Log every model call and every gate decision** to `runs/ledger.jsonl` (SPEC §3.2, §9).
6. **Follow the tau2 source over the spec.** If tau2's source differs from SPEC §4, follow the source and write the difference in `NOTES.md`.
7. **Keep it minimal.** Use plain Python, FastAPI and vanilla JS. Add no extra frameworks. Added complexity needs a reason, written in `NOTES.md`.

## Environment

- Python 3.12, `uv`; tau2-bench installed with `uv add --editable ../tau2-bench`.
- Fireworks OpenAI-compatible endpoint `https://api.fireworks.ai/inference/v1`, model `auto` (Nexus Auto). The response's `model` field is the model that actually served the call.
- In the shell that runs tau2: `export OPENAI_API_KEY=$FIREWORKS_API_KEY`.
- tau2 model strings: `openai/auto` (agent) and `openai/$USER_MODEL` (simulated customer), both with `{"api_base":"https://api.fireworks.ai/inference/v1","temperature":0}`.
- Always pass `--communicate-scorer substring`.
- Model category: open + closed. Nexus Auto may route turns to Claude. Report the open/closed mix.

## Commit messages

Use the form `M<n>: <what changed>` (for example `M3: gate + reference rules, quotes verified`).
