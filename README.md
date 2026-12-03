# SenseBench

[![PyPI](https://img.shields.io/pypi/v/sensebench)](https://pypi.org/project/sensebench/)
[![Python](https://img.shields.io/pypi/pyversions/sensebench)](https://pypi.org/project/sensebench/)
[![CI](https://github.com/GliteTech/sensebench/actions/workflows/ci.yml/badge.svg)](https://github.com/GliteTech/sensebench/actions/workflows/ci.yml)
[![Code license](https://img.shields.io/pypi/l/sensebench?label=code)](LICENSE)
[![Data license: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey.svg)](https://github.com/GliteTech/lexen/blob/main/LICENSE)

SenseBench is a benchmark and leaderboard for evaluating English word sense disambiguation (WSD) on
[lexEN](https://github.com/GliteTech/lexen) and related datasets. A model is shown a target word in
context plus its candidate WordNet senses and must answer with the index of the correct sense.
Prompts are immutable, registered definitions; runs produce fully auditable artifacts that anyone
can re-verify down to the raw API responses.

**Live leaderboard:** <https://sense-bench.com/>

## Install

Requires Python 3.12+.

```bash
uv tool install sensebench   # or: pipx install sensebench / pip install sensebench
```

For development, clone this repository and run `uv sync`.

## Configure API keys

SenseBench calls models through [LiteLLM](https://docs.litellm.ai/), so any supported provider
works. Export the provider key, or put it in a `.env` file in your working directory (see
`.env.example`):

```bash
export OPENAI_API_KEY=...
```

## Run a benchmark

```bash
sensebench run \
  --model gpt-5.5 \
  --reasoning-effort medium \
  --max-tokens 4096 \
  --prompt p001 \
  --github-handle your-github-handle
```

For reasoning models, always pass `--reasoning-effort` explicitly (it is recorded in the run
metadata and shown on the leaderboard) and give the thinking budget headroom with `--max-tokens`.
Pass `--github-handle` so the run is eligible for leaderboard submission (you can also stamp it
later with `sensebench set-runner`).

On first use this downloads the NLTK WordNet corpus and the registered dataset release (`lexen-v1`,
cached under `~/.cache/sensebench/`, integrity-checked against a pinned SHA-256 hash). The run
preflights the model with a single call, evaluates every item with a live progress bar, writes
`runs/<run-id>/`, and ends with an accuracy summary and submission instructions:

```text
run:     gpt-5.5-medium-reasoning-p001-lexen-v1-20260614
model:   gpt-5.5 (reasoning effort: medium)
prompt:  p001 — 5+1 Context, Frequency-Ordered WordNet Glosses
dataset: lexen-v1 (4,861 items)
policy:  votes_per_item=1 concurrency=512 max_tokens=4096
runner:  github:your-github-handle
preflight OK: gpt-5.5
Evaluating items: 100%|██████████| 4861/4861 [01:02<00:00, 78.0item/s, acc 0.941, cost $31.12]
run_id: gpt-5.5-medium-reasoning-p001-lexen-v1-20260614
accuracy: 0.9405 (4572/4861 correct)
items: success=4848 monosemous=0 no_valid_vote=13 no_candidates=0
votes: invalid_output=13 transport_error=0
calls: 5001  cost: $31.12  elapsed: 62.1s
artifacts: runs/gpt-5.5-medium-reasoning-p001-lexen-v1-20260614

Submit this run to the public leaderboard:
  1. Verify it: sensebench verify runs/<run-id> --dataset lexen-v1 --prompt p001
  2. Fork https://github.com/GliteTech/sensebench and copy the run directory to results/<run-id>/
  3. Open a pull request titled submit-<run-id>
CI re-verifies every submitted run from the raw artifacts; a maintainer reviews each submission,
and the leaderboard updates when the pull request is merged.
```

Useful flags:

* `--limit 25` for a cheap smoke run (not leaderboard-eligible)
* `--run-id my-run` to name the run yourself (otherwise generated from model, prompt, and dataset)
* `--temperature`, `--max-tokens`, `--seed`, `--reasoning-effort` for sampling control
* `--source-kind open_source`, `--license`, `--model-url`, `--vendor` to record model metadata shown
  on the leaderboard
* `--hosting-kind self_hosted --endpoint-base-url http://...` for self-hosted models

Each run directory contains:

* `run.json` — run metadata, policy, and totals
* `predictions.jsonl` — one record per item with candidates, votes, and correctness
* `calls.jsonl.gz` — every raw API request and response

### Running Claude Haiku 5.5

Use `--model claude-haiku-5-5` with `ANTHROPIC_API_KEY`. The supported reasoning settings are
`none`, `low`, `medium`, `high`, `xhigh`, and `max`. For this model, `none` explicitly disables
thinking at Anthropic's default medium effort; the other settings use adaptive thinking. Omit
temperature and top-p. See
[Anthropic's effort documentation](https://platform.claude.com/docs/en/build-with-claude/effort).

From a repository checkout, run all six settings on p001–p004 with:

```bash
bash tools/cloud/run_haiku_5_5.sh
```

The script preserves existing runs and copies verified full runs into `results/`. Semantic retries
and formatting failures remain in the artifacts, with unresolved answers scored as incorrect;
transport errors and truncated responses fail the quality gate. Set `DRY_RUN=1` to list the 24
commands, or `LIMIT=4` for smoke runs that stay under `runs/`. `PROMPTS`, `EFFORTS`,
`ANTHROPIC_CONCURRENCY`, and `MAX_TOKENS` can narrow or configure the sweep. Max effort defaults to
128,000 output tokens and concurrency 32 (`MAX_CONCURRENCY`); other modes use 32,768 tokens and
concurrency 64. Max-effort run IDs include the output cap to preserve earlier attempts.

### Running GPT-6 Luna

Use `--model gpt-6-luna` with `OPENAI_API_KEY`. Run all four prompts at `none`, `low`, `medium`,
`high`, `xhigh`, and `max` effort with:

```bash
bash tools/cloud/run_luna_6.sh
```

The script uses the same verification and artifact-preservation rules as the Haiku sweep. Use
`DRY_RUN=1`, `LIMIT=4`, `PROMPTS`, or `EFFORTS` to inspect or narrow it. `OPENAI_CONCURRENCY`
defaults to 64; max effort uses `MAX_CONCURRENCY` (32). Output limits are 32,768 tokens, or 128,000
at max effort, and can be overridden with `MAX_TOKENS`. The runner passes native OpenAI reasoning
settings and includes reasoning tokens in the output limit. Max uses the Responses API because Chat
Completions rejects that level. See the
[official GPT-6 Luna documentation](https://developers.openai.com/api/docs/models/gpt-6-luna).

### Running OpenRouter models

SenseBench calls providers through LiteLLM, so any model available on
[OpenRouter](https://openrouter.ai) works with the `openrouter/` model prefix and an
`OPENROUTER_API_KEY`:

```bash
export OPENROUTER_API_KEY=...
sensebench run \
  --model openrouter/qwen/qwen3-235b-a22b \
  --vendor Alibaba \
  --api-provider OpenRouter \
  --source-kind open_source \
  --max-tokens 4096 \
  --prompt p001 \
  --concurrency 100 \
  --github-handle your-github-handle \
  --runner-name "Your Name" \
  --runner-contact "you@example.com"
```

The same prefix pattern works for every other LiteLLM provider (`gemini/`, `anthropic/`, `mistral/`,
...). OpenRouter responses report billed cost directly, so SenseBench records that provider-reported
cost even when LiteLLM has no static pricing entry for the model.

The runner supports high concurrency, and the default is `512`. Effective throughput still depends
on the OpenRouter account, selected model, and upstream provider routing. If a run stalls or returns
rate-limit errors, reduce `--concurrency` and check the OpenRouter dashboard or response errors for
the current limit. A full `lexen-v1` run evaluates 4,861 items, so use `--limit` first for a cheap
smoke test.

For example, to run Gemma 4 26B through OpenRouter:

```bash
sensebench run \
  --model openrouter/google/gemma-4-26b-a4b-it \
  --vendor Google \
  --api-provider OpenRouter \
  --source-kind open_source \
  --model-url https://openrouter.ai/google/gemma-4-26b-a4b-it \
  --max-tokens 1024 \
  --prompt p001 \
  --concurrency 100 \
  --github-handle your-github-handle \
  --runner-name "Your Name" \
  --runner-contact "you@example.com"
```

Some models return otherwise valid answers inside markdown fences or with small wrappers around the
JSON object. SenseBench normalizes common unambiguous forms during extraction and verification, but
older run artifacts produced before that parser behavior should be rerun before submission.

## Self-hosted models (vLLM)

Open-weight models can be benchmarked against a local [vLLM](https://docs.vllm.ai/) server:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000 --max-model-len 8192
export HOSTED_VLLM_API_KEY=dummy
sensebench run --prompt p001 --model meta-llama/Llama-3.1-8B-Instruct \
  --hosting-kind self_hosted --endpoint-base-url http://localhost:8000/v1 \
  --source-kind open_source --hourly-rate-usd 2.50 --github-handle your-github-handle
```

GPU details and the vLLM engine version are collected automatically when the endpoint is on
localhost, and `--hourly-rate-usd` enables the machine-time cost metric. See
[docs/self_hosted.md](docs/self_hosted.md) for the full operator runbook, including the vast.ai
batch tooling under `tools/self_hosted/`.

### GPUs and reference rates

Self-hosted results on the leaderboard were produced on rented single-GPU vast.ai instances of
these classes. Reference rates were last computed on **2026-07-14**:

| GPU | VRAM | Reference rate | Rate actually paid |
| --- | --- | --- | --- |
| A100 80GB | 80 GB HBM2e | $1.09/h | $1.09/h |
| H100 80GB | 80 GB HBM3 | $2.26/h | $1.60/h – $2.54/h |
| H200 141GB | 141 GB HBM3e | $3.66/h | $3.58/h – $3.82/h |
| B300 288GB | 288 GB HBM3e | $6.72/h | $6.72/h |

A run records the rate its machine was actually rented at, and its cost in `run.json` is machine
time multiplied by that rate — the figure the run's artifacts can be verified against. Spot prices
move between rentals, though, so the rate a model happened to get says more about the hour it ran
than about the model. Pricing every model at whatever the market charged that day makes actual cost
useless for comparing models against each other.

The leaderboard therefore prices machine-time runs at a fixed **reference rate** per GPU class, and
that is what its cost-per-million-items column, Pareto charts, and cost ranking use. Each reference
rate is the mean of what we paid for that class across distinct rentals; the rates are frozen
constants in `src/sensebench/leaderboard/gpu.py`, so adding a run never silently re-prices the runs
already on the board. They are not tracked against the live spot market, so they drift from current
prices until revised — `GPU_REFERENCE_RATES_AS_OF` records when they were last computed, and moves
in the same commit as any rate change. Run detail pages show both figures. Re-derive the table from
the submitted runs with:

```bash
uv run python tools/compute_gpu_rates.py --check
```

Machine-time runs on a GPU class with no reference rate keep the cost computed from the rate paid.

## Verify a run

Verification replays the full chain — prompt rendering, answer extraction, vote decisions, and
correctness against gold — from the stored artifacts:

```bash
sensebench verify runs/<run-id> --dataset lexen-v1 --prompt p001
```

## Dataset

[lexEN](https://github.com/GliteTech/lexen) is Glite's verified English WSD evaluation set.
`lexen-v1` contains 4,861 polysemous items derived from the Senseval-2, Senseval-3, SemEval-2013,
and SemEval-2015 all-words tasks, with candidate senses drawn from WordNet 3.0. It is built on Maru
2022's ALL_NEW corrections and applies a same-protocol three-annotator consensus review to 363
suspicious items, changing 211 gold labels and removing 56 unresolvable items relative to the source
set.

The default dataset is `lexen-v1`. From a source checkout, pass `--dataset lexen-v2` to
`uv run sensebench run` to evaluate on the 4,813-item journal release. It excludes 48 v1 targets
for which a lemma or part-of-speech correction changed the candidate senses. See the
[lexEN v2 release](https://github.com/GliteTech/lexen/releases/tag/lexen-v2).

The dataset is licensed separately from this software: **lexEN data is CC BY-NC 4.0**, inherited from
[Maru et al. 2022](https://github.com/SapienzaNLP/wsd-hard-benchmark), and is released for research
and non-commercial evaluation only. See [License](#license).

Dataset releases are immutable JSONL exports published as
[GitHub release assets](https://github.com/GliteTech/lexen/releases) and downloaded automatically on
first use. Every release is pinned inside the package by URL, SHA-256 content hash, and item count,
and the loader rejects any file that does not match.

```bash
sensebench fetch-dataset lexen-v1
sensebench fetch-dataset lexen-v2
```

## Prompts

Registered prompts are immutable JSON definitions under `src/sensebench/prompts/registered/`. Any
benchmark-relevant change requires a new prompt ID. See `docs/prompts.md`.

## Submitting results

Anyone can submit a run to the public leaderboard:

1. Run the benchmark with the released package, your own API key, and your `--github-handle`.
2. Verify it locally: `sensebench verify runs/<run-id> --dataset lexen-v1 --prompt p001`.
3. Open a pull request that places the complete run directory (`run.json`, `predictions.jsonl`,
   `calls.jsonl.gz`) under `results/<run-id>/`.

Runner identity is required for submissions: `run.json` must carry the submitter's GitHub handle.
Stamp an existing run with `sensebench set-runner runs/<run-id> --github-handle <handle>`.

CI re-verifies every submitted run from the raw API responses and builds a site preview. Every pull
request is then reviewed by a maintainer: a run appears on the leaderboard only after the pull
request is accepted and merged, which deploys the updated site automatically. Partial runs and runs
that fail verification are rejected.

## Leaderboard

`sensebench leaderboard` aggregates verified run directories from `results/` into
`leaderboard.json`. Every run is re-verified before inclusion, and accuracy is recomputed from the
predictions rather than trusted from metadata.

## Website

The public leaderboard site is generated as static GitHub Pages output:

```bash
sensebench site build --results-dir results --output-dir _site --strict
```

The generated site includes an interactive leaderboard with bootstrap confidence intervals and rank
ranges, Pareto charts, reference baselines (MFS, BEM, ESCHER, ConSeC, Glite LENS) scored on the same
items, paired statistical run comparisons, static run-detail pages, dataset and prompt reference
pages, submission instructions, a sitemap, and static JSON under `_site/data/`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check src tests tools
uv run mypy src
uv run python tools/verify_prompt.py --all
uv run sensebench site build --results-dir results --output-dir _site --strict
```

The social sharing card (`og:image`) is the paper's cost/accuracy Pareto figure with a header
band above it. The figure is hand-curated in the paper repository, so it is committed here as
`tools/assets/pareto-figure.png` rather than regenerated. To refresh it, re-render the figure
there, trim its margins, overwrite the asset, and rebuild the card:

```bash
uv run python tools/make_og_card.py
```

The header carries no run or model counts, so the card does not go stale as runs are merged.

## About Glite

SenseBench is built and maintained by [Glite](https://glite.ai), the company behind the Glite
language-learning app. Showing readers the right dictionary sense for a word in context is at the
core of the Glite product, which is why Glite develops and publishes
[lexEN](https://github.com/GliteTech/lexen), SenseBench, and the public leaderboard as open
resources for the WSD community.

## License

Code Apache-2.0; lexEN data CC BY-NC 4.0 (inherited from Maru et al. 2022), research and
non-commercial evaluation only.

The two are licensed separately and the distinction matters:

* **This software** — the `sensebench` package, the runner, the verifier, and the site builder — is
  [Apache-2.0](LICENSE). Use it commercially if you wish.
* **The lexEN dataset** is not ours to relicense. It derives from
  [Maru et al. 2022](https://github.com/SapienzaNLP/wsd-hard-benchmark), distributed under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so lexEN inherits that
  restriction. Full terms, including the provenance of every source package, are in the
  [lexEN licence notice](https://github.com/GliteTech/lexen/blob/main/LICENSE).
* **Run artifacts** submitted to `results/` are covered by this repository's Apache-2.0 licence.

When a form asks for a single licence identifier for the *dataset*, the answer is `cc-by-nc-4.0`.
