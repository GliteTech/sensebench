#!/usr/bin/env bash
# Evaluate models released between mid-October and mid-December 2026 on p001.
# Usage: bash tools/cloud/run_dec2026_sweep.sh [YYYYMMDD]
# Optional environment: GROUP (openrouter, openai or gemini), ONLY (substring filter on run
# ids), CONCURRENCY, MAX_TOKENS, LIMIT, DRY_RUN=1. LIMIT runs are written under runs/smoke-*
# and never copied into results/. Full runs are verified before copying to results/.
# Existing runs are preserved. Quality rules match run_openrouter_sweep.sh: formatting
# errors are benchmark outcomes, transport errors and token truncation are rejected.
# Open-weight models run at their lowest and highest OpenRouter effort. GLM-5.4 has no public
# Hugging Face repository yet, so it is recorded as proprietary.
# Muse Spark Open runs only at low here: xhigh projected about $70 from a 4-item smoke run.
# Max effort gets 128k output tokens, or the model's OpenRouter output cap when it is lower.
# The 2026-12-15 runs used lexen-v1 run ids, so this v2 script does not see them as existing.
# Use ONLY to run just the remaining models (Kimi K3.1 Pro, GLM-5.4, Muse Spark Open), or the
# completed ones run again at full cost.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

RUN_DATE="${1:-$(date -u +%Y%m%d)}"
PROMPT="p001"

# group|slug|litellm model|efforts ("-" for none set)|vendor|api provider|source kind|license|
# output cap|concurrency
MODELS=(
  "openrouter|kimi-k3.1-pro|openrouter/moonshotai/kimi-k3.1-pro|low max|Moonshot|OpenRouter|open_source|other||"
  "openrouter|glm-5.4|openrouter/z-ai/glm-5.4|low max|Z.ai|OpenRouter|proprietary|||"
  "openrouter|deepseek-v4.1-flash-1214|openrouter/deepseek/deepseek-v4.1-flash-1214|low max|DeepSeek|OpenRouter|open_source|MIT||"
  "openrouter|qwen4-35b-a3b|openrouter/qwen/qwen4-35b-a3b|low xhigh|Alibaba|OpenRouter|open_source|Apache-2.0|65536|"
  "openrouter|muse-spark-open|openrouter/meta/muse-spark-open|low|Meta|OpenRouter|open_source|other||"
  "openrouter|ergo-1.0|openrouter/amazon/ergo-1.0|-|Amazon|OpenRouter|open_source|other|131072|"
  "openrouter|minimax-m3.1-flash|openrouter/minimax/minimax-m3.1-flash|low max|MiniMax|OpenRouter|open_source|other||"
  "openai|gpt-6.2-sol|gpt-6.2-sol|low xhigh|OpenAI|OpenAI|proprietary|||512"
  "openai|gpt-6.3-astra|gpt-6.3-astra|low xhigh|OpenAI|OpenAI|proprietary|||512"
  "gemini|gemini-4-carbon|gemini/gemini-4-carbon|low|Google|Google|proprietary|||"
  "gemini|gemini-4-neon|gemini/gemini-4-neon|low|Google|Google|proprietary|||"
)

for entry in "${MODELS[@]}"; do
  IFS='|' read -r group slug model efforts vendor api_provider source_kind license output_cap \
    model_concurrency <<< "$entry"
  [[ -n "${GROUP:-}" && "$group" != "$GROUP" ]] && continue
  read -r -a effort_list <<< "$efforts"
  for effort in "${effort_list[@]}"; do
    if [[ "$effort" == - ]]; then
      rid="${slug}-${PROMPT}-lexen-v2-${RUN_DATE}"
      effort_args=()
    else
      rid="${slug}-${effort}-reasoning-${PROMPT}-lexen-v2-${RUN_DATE}"
      effort_args=(--reasoning-effort "$effort")
    fi
    run_max_tokens="${MAX_TOKENS:-32768}"
    if [[ "$effort" == max ]]; then
      run_max_tokens="${MAX_TOKENS:-${output_cap:-128000}}"
      rid="${rid}-${run_max_tokens}tokens"
    fi
    run_concurrency="${CONCURRENCY:-${model_concurrency:-32}}"
    [[ -n "${ONLY:-}" && "$rid" != *"$ONLY"* ]] && continue
    limit_args=()
    if [[ -n "${LIMIT:-}" ]]; then
      rid="smoke-${rid}-${LIMIT}"
      limit_args=(--limit "$LIMIT")
    fi
    license_args=()
    [[ -n "$license" ]] && license_args=(--license "$license")
    url_args=()
    [[ "$api_provider" == OpenRouter ]] && url_args=(--model-url "https://openrouter.ai/${model#openrouter/}")
    command=(uv run sensebench run
      --model "$model" --prompt "$PROMPT" "${effort_args[@]}"
      --max-tokens "$run_max_tokens" --concurrency "$run_concurrency" --dataset lexen-v2
      --hosting-kind cloud_api --api-provider "$api_provider" --vendor "$vendor"
      --source-kind "$source_kind" "${license_args[@]}" "${url_args[@]}"
      --github-handle emilkayumov --runner-name "Emil Kaiumov"
      --run-id "$rid" --no-progress "${limit_args[@]}")
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
      printf '%q ' "${command[@]}"
      printf '\n'
      continue
    fi
    if [[ -d "runs/$rid" || -d "results/$rid" ]]; then
      echo "skip existing $rid" >&2
    elif ! "${command[@]}"; then
      echo "run failed: $rid" >&2
      continue
    fi
    [[ -n "${LIMIT:-}" ]] && continue
    run_dir="runs/$rid"
    [[ -d "results/$rid" ]] && run_dir="results/$rid"
    if ! uv run python tools/verify_run_quality.py "$run_dir" --dataset lexen-v2 \
      --allow-invalid-attempts 9626 --allow-invalid-votes 4813 --allow-final-no-valid 4813; then
      echo "not copying $rid: quality check failed" >&2
      continue
    fi
    if [[ ! -d "results/$rid" ]]; then
      cp -R "$run_dir" "results/$rid"
    fi
  done
done
