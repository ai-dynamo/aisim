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

[SHA256SUMS](SHA256SUMS) identifies the original captures, worker logs,
launch records, job timings, learned models and evaluation outputs retained
outside Git. The inputs are not bundled. From the original evidence directory,
verify the hashes with `shasum -a 256 -c SHA256SUMS` after copying the manifest there.

The commands below use paths relative to that directory. The seed-specific
replay YAML files require local artifact paths. The public dataset format
and system registration remain open for review.

```bash
for t in 1 2; do
    root=server-evidence/collection/tp$t
    python -m aisim_core.sdk.fpm_learned train \
        --fpm "$root"/seed{41,42}/selected/aggregated.{train,test}.jsonl \
        --worker-type aggregated --features fpm5 --join-ranks none \
        --identity "tp$t.identity.json" --holdout-frac 0 --seed 42 \
        --out "models/tp$t.learned.json"
    python -m aisim_core.sdk.fpm_learned evaluate --model "models/tp$t.learned.json" \
        --fpm "$root"/seed{51,52}/selected/aggregated.{train,test}.jsonl --join-ranks none
    for s in 51 52; do
        aisim predict --stack engine -c "validation/tp$t/seed$s.yaml" \
            --output-dir "replay-tp$t-seed$s" --capture-per-request --detail source
    done
done
```
