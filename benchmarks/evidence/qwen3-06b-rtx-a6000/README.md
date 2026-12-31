<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen3-0.6B on RTX A6000

This is a single-node evaluation of frozen learned forward-pass models. It does
not add a supported system or a downloadable profile. The experiment used
[AISim a42d532b](https://github.com/ai-dynamo/aisim/commit/a42d532b00457f03ae730c03428706d13327c8de)
on December 13, 2026. The eight runs in [captures.csv](captures.csv) contain
7,872 measured requests and 136,912 busy steps. All requests completed and
tokenizer counts matched. The separate pilot is excluded.

## Held-out results

Each model was fit on seeds 41 and 42 and tested on separate server runs
with seeds 51 and 52. Both alternating exports of each run stay in the same
split. Replay used recorded arrivals and token counts, a frozen model,
correction disabled and fallback denied.

| TP | Steps | Step median APE | Step p95 APE | Requests | Response median APE | Response p95 APE |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 33,459 | 0.99% | 4.46% | 1,968 | 2.05% | 24.11% |
| 2 | 34,902 | 1.27% | 5.34% | 1,968 | 2.91% | 33.77% |

Absolute percentage error is 100 × |prediction − observation| / observation
per step or request. The response tail is substantially wider than the step
tail. No acceptance threshold was applied.

| TP | Measured client mean (ms) | Median (ms) | p90 (ms) |
|---|---:|---:|---:|
| 1 | 6,182.89 | 2,982.37 | 14,882.47 |
| 2 | 3,869.09 | 2,039.63 | 9,269.58 |

The client clock started immediately before opening the local HTTP request
and ended after parsing the response, checking usage and hashing prompt
prefixes. It includes that client overhead and excludes prompt construction,
initial tokenization and model startup. Requests were non-streaming, so TTFT,
TPOT and ITL are unavailable. These distributions pool different lengths and
concurrencies and should not be used to infer a fixed-workload speedup.

## Collection

- Qwen/Qwen3-0.6B and tokenizer at `c1899de289a04d12100db370d81485cdf75e47ca`.
  Native Python wheels for Dynamo 1.7.0, vLLM 0.33.0, Torch 2.14.0 and
  Transformers 5.20.2. No container. Wheel source commits are unknown.
- One RTX A6000 for TP1 or two connected by NVLink for TP2. One aggregated
  worker, PP1, attention DP1. Dynamo recorded scheduler wall time in seconds
  on DP rank 0, normally between successive updates. This is a proxy for
  forward time. TP ranks were not timed separately or summed. Rank lockstep
  was not independently verified.
- Requested BF16 weights and KV cache, 16-token blocks, synchronous scheduling,
  40,960 context tokens, 8,192 tokens per batch and 256 sequences. The observed
  backend was FlashAttention 2 with FULL_AND_PIECEWISE graphs. Runtime graph
  sizes were 1, 2, 4, multiples of 8 through 256, then multiples of 16 through
  512. Replay used observed capacities of 378,928 and 768,832 tokens respectively.
- Each fresh worker initialized before client traffic. Prefix caching was on.
  Two serial 32-output-token warmups per run preceded measurement. Exclude
  their first 64 busy rows per run. Graph initialization preceded the workload,
  with no separate graph iteration count available. No forced cache flush.
- Each seed shuffled 36 synthetic combinations of prompt targets (64, 512,
  2,048 or 9,000 repetitions of "hello" plus a request identifier and chat
  template), output tokens (32, 128 or 512), and concurrency (1, 8 or 32).
  Each cell used twice its concurrency in requests with a 5 ms stagger per
  slot. Sampling used temperature zero and ignored EOS.
- Phase seconds use job start, client start, measurement start, client
  completion and job end. GPU-seconds are estimated as measured wall seconds
  times TP for these successful jobs only. Scheduler accounting, pilot and
  retry costs are unknown. Clocks were dynamic. Shared-memory tracker warnings
  occurred at shutdown. The campaign exited successfully and the GPUs were idle
  afterward.

## Audit

This directory includes the trained models [TP1](models/tp1.learned.json)
and [TP2](models/tp2.learned.json). Their source paths are relative to the
evidence directory. Captures, worker logs, launch records, job timings,
selection inputs and outputs, replay configurations and evaluation results
are retained outside Git. To request access, tag @kacytran1122 on
[PR #1393](https://github.com/ai-dynamo/aisim/pull/1393) and specify the
TP setting and seeds, or request the full set listed in [SHA256SUMS](SHA256SUMS).
Access is arranged privately.

Copy `SHA256SUMS` and the committed `models/` into a working copy of the
retained evidence. Run all blocks from that directory in the same Bash
session. Use a separate AISim checkout for the original experiment revision.
The [source build](https://github.com/ai-dynamo/aisim/blob/a42d532b00457f03ae730c03428706d13327c8de/docs/getting-started/installation.md#use-current-source)
requires uv, Rust/Cargo and a C/C++ toolchain. The `learned` extra installs
the trainer.

```bash
set -e
shasum -a 256 -c SHA256SUMS
work=$(mktemp -d)
AISIM_SRC="$work/aisim"
git clone --filter=blob:none --no-checkout https://github.com/ai-dynamo/aisim.git "$AISIM_SRC"
git -C "$AISIM_SRC" checkout --detach a42d532b00457f03ae730c03428706d13327c8de
unset PYTHONPATH UV_PROJECT_ENVIRONMENT
uv sync --project "$AISIM_SRC/python/aisim" --locked --python 3.13 --extra learned
source "$AISIM_SRC/python/aisim/.venv/bin/activate"
test "$(command -v python)" = "$VIRTUAL_ENV/bin/python"
test "$(command -v aisim)" = "$VIRTUAL_ENV/bin/aisim"
export AICONFIGURATOR_MODEL_CONFIGS_PATH="$work/model_configs"
mkdir "$AICONFIGURATOR_MODEL_CONFIGS_PATH"
cp config.json "$AICONFIGURATOR_MODEL_CONFIGS_PATH/Qwen--Qwen3-0.6B_config.json"
```

Each run's `aggregated.selection.json` starts after the first 64 busy rows.
To reproduce the alternating exports without overwriting the originals,
stage each trace with its selection ranges and capture report in a fresh directory.

```bash
for run in server-evidence/collection/tp{1,2}/seed{41,42,51,52}; do
    dest="$work/$run"
    mkdir -p "$dest/receipts"
    cp -RL "$run/traces" "$run/aggregated.selection.json" "$dest/"
    cp "$run/receipts/aggregated.capture.json" "$dest/receipts/"
    python "$AISIM_SRC/scripts/fpm_accuracy/prepare_native_training.py" \
        --run-dir "$dest" --role aggregated
    for file in selected/aggregated.{train,test}.jsonl receipts/aggregated.selection.json; do
        cmp "$run/$file" "$dest/$file"
    done
done
```

On an M5 Pro with Python 3.13.14 and scikit-learn 1.9.1, both models passed
AISim’s schema checks and loaded in Rust at `8b826756`. Each tree had
finite values and exactly one parent per non-root node. Refitting from
the selected files reproduced both committed models byte for byte.

| Model | Trees | Nodes |
|---|---:|---:|
| TP1 | 1,800 | 84,056 |
| TP2 | 1,800 | 84,600 |

Use the pinned Qwen configuration (`config.json`) for replay.
Both exports from seeds 41 and 42 feed the fit. Seeds 51 and 52 are held out.
The commands below write new models and replay outputs under `$work`.
Replay uses the committed models. Replay traces live under `validation/tpN/`,
separate from the training captures under `server-evidence/collection/`.
The loop updates only the three local paths in a temporary YAML copy.
Match replay `requests.jsonl` rows to the
held-out client logs by session ID and compare `e2e_latency_ms` with
`elapsed_seconds * 1000`.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for t in 1 2; do
    root=server-evidence/collection/tp$t
    python -m aisim_core.sdk.fpm_learned train \
        --fpm "$root"/seed{41,42}/selected/aggregated.{train,test}.jsonl \
        --worker-type aggregated --features fpm5 --join-ranks none \
        --identity "tp$t.identity.json" --holdout-frac 0 --seed 42 \
        --out "$work/tp$t.learned.json"
    cmp "$work/tp$t.learned.json" "models/tp$t.learned.json"
    python -m aisim_core.sdk.fpm_learned evaluate --model "models/tp$t.learned.json" \
        --fpm "$root"/seed{51,52}/selected/aggregated.{train,test}.jsonl --join-ranks none
    for s in 51 52; do
        python - "$t" "$s" "$work/tp$t-seed$s.yaml" <<'PYTHON'
from pathlib import Path
import sys
import yaml

tp, seed, target = sys.argv[1:]
base = Path.cwd()
source = base / "validation" / f"tp{tp}" / f"seed{seed}.yaml"
config = yaml.safe_load(source.read_text())
trace = source.with_suffix(".requests.jsonl")
systems = base / "systems"
model = base / "models" / f"tp{tp}.learned.json"
for path in (trace, systems / "rtx_a6000_nvlink.yaml", model):
    if not path.is_file():
        raise FileNotFoundError(path)
config["traffic"]["source"]["paths"] = [str(trace)]
config["engine"]["systems_paths"] = [str(systems)]
timing = config["engine"]["workers"]["aggregated"]["timing"]
timing["estimator_config"]["fpm_learned"]["artifact_path"] = str(model)
Path(target).write_text(yaml.safe_dump(config, sort_keys=False))
PYTHON
        aisim predict --stack engine -c "$work/tp$t-seed$s.yaml" \
            --output-dir "$work/replay-tp$t-seed$s" --capture-per-request --detail source
    done
done
```
