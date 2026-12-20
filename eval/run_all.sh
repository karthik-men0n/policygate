#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root in Git Bash/WSL. .env must never be committed.
set -a
source .env
set +a
export OPENAI_API_KEY="$FIREWORKS_API_KEY"
export USER_MODEL="${USER_MODEL:-glm-latest}"

A='{"api_base":"https://api.fireworks.ai/inference/v1","temperature":0}'
COMMON=(
  --agent-llm openai/auto
  --agent-llm-args "$A"
  --user-llm "openai/$USER_MODEL"
  --user-llm-args "$A"
  --communicate-scorer substring
  --max-concurrency "${PG_MAX_CONCURRENCY:-8}"
  --seed 300
)
R=(uv run python -m policygate.run_tau2 run)

# Smoke tests first (2 tasks, 1 trial, one arm per agent implementation).
"${R[@]}" --domain retail --agent llm_agent "${COMMON[@]}" \
  --num-tasks 2 --num-trials 1 --save-to pg_smoke_base
"${R[@]}" --domain retail --agent gated_agent "${COMMON[@]}" \
  --num-tasks 2 --num-trials 1 --save-to pg_smoke_gated

# Four benchmark arms: 50 tasks x 2 trials each, default seed 300.
ARM=(--num-tasks 50 --num-trials 2)
"${R[@]}" --domain retail  --agent llm_agent   "${COMMON[@]}" "${ARM[@]}" --save-to pg_base_retail
"${R[@]}" --domain airline --agent llm_agent   "${COMMON[@]}" "${ARM[@]}" --save-to pg_base_airline
"${R[@]}" --domain retail  --agent gated_agent "${COMMON[@]}" "${ARM[@]}" --save-to pg_gate_retail
"${R[@]}" --domain airline --agent gated_agent "${COMMON[@]}" "${ARM[@]}" --save-to pg_gate_airline

uv run python -m eval.metrics
uv run python -m eval.replay
