<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Capture checks for the TRT-LLM deployment

The [setup page](../../../docs/perf-model/fpm-self-service/native-trtllm-setup.md#qualify-the-native-capture)
asks for pilot checks before a capture is trusted. This page records them as
they passed for the runs of this folder. The label check here compared the
label with `gpuForwardTimeMS / 1000`, which these runs published. The setup
page's label check, against the iteration timer, was run on 2 December 2026
and is in
[the folder for the released label](../fpm_trtllm_agentx_iterlatency_20261202/capture-checks.md).
The frozen-model score of these runs is in the
[README](README.md#b-only). The checks ran on
25 November 2026 (UTC), before the captures, in two jobs: 6406962 (aggregated)
and 6406963 (P/D). Each job started the workers with the raw-stats tap on,
sent the 41 pilot requests, stopped the workers and ran the checks.

Both jobs loaded the files in `engine/` byte for byte and used the same
container image, Dynamo change and source package as the six capture jobs.
Neither pilot ran on the node of the captures it qualifies. The aggregated
pilot ran on the node the P/D captures used later. The captures ran with the
pilot settings off: no raw-stats tap and, for P/D, no transfer records and the
default log level. So the checks qualify the configuration, not each capture.

| Check | Aggregated | Prefill | Decode |
| --- | --- | --- | --- |
| Job | 6406962 | 6406963 | 6406963 |
| Worker loads and registers | Context 262,144, batch 256, 42,367,744 KV tokens | Context 262,144, batch 256, 43,066,880 KV tokens | Context 262,144, batch 256, 43,066,880 KV tokens |
| Requests sent / failed | 41 / 0 | 41 / 0 | Same client |
| Two streaming chat requests | 16 and 16 output tokens, with usage | 16 and 16 output tokens, with usage | Same client |
| 250,000-token request | 250,000 prompt and 16 output tokens | 250,000 prompt and 16 output tokens | KV receipt of 918,317,056 bytes reported by each of four ranks |
| Busy passes matched to the engine | 325 of 325 | 169 of 169 | 772 of 772 |
| Prefill tokens skipped (minimum to pass) | 199,808 (199,488) | 199,808 (199,488) | Not applicable |
| Cached prefix reported as existing context | 99,840 and 99,968 tokens | 99,840 and 99,968 tokens | Not applicable |
| KV transfer receipts | Not applicable | 41 of 41 requests sent by ranks 0 to 3 | 41 of 41 requests on ranks 0 to 3; multi-chunk request 60,850,176 bytes reported by each rank |

- Context and batch are the `max_seq_len` and `max_batch_size` arguments each
  worker logged before it built the engine. KV tokens are the capacity the
  engine reported after load. The frontend listed the model with a
  262,144-token context window, which is the worker's setting passed on.
- The largest batch the pilot scheduled in one pass was 30 requests
  (aggregated), 2 (prefill) and 6 (decode). Batch 256 loaded; the pilot did not
  reach it.
- A pass is matched when its five counters and its label in the native trace
  equal the engine's raw stats, with the label equal to
  `gpuForwardTimeMS / 1000`. The iteration timer (`iterLatencyMS`) differed
  from the GPU timer on every busy pass, so the two cannot be confused.
- With reuse on, the repeat and the extension of the 100,000-token prompt must
  together skip at least 199,488 tokens. That is twice 99,744, which is
  100,000 less two 128-token blocks. The server reported 99,840 and 99,968
  cached tokens for them.
- The KV byte figures are the `kv_cache_size` column of each decode rank's
  receipt. Each of the four prefill ranks logged a send of one quarter of that
  figure: 229,579,264 bytes for the 250,000-token request and 15,212,544 for
  the multi-chunk request. Read it as the size each rank reported, not as
  bytes each rank received.
- The P/D job has one client for both roles.

The tools in `scripts/fpm_self_service/trtllm_pilot/` reproduce the reuse and
transfer reports from the files below. The two reuse reports come out byte for
byte. The three timing reports were written by the earlier version of
`check_pilot_timing.py`, which compared the label with
`gpuForwardTimeMS / 1000`. The current tool expects the iteration timer and
rejects these traces. Only excerpts of the worker logs are kept here, so run
`check_handoff.py` with `--prefill-log prefill/worker-log-excerpt.log` and
`--decode-log decode/worker-log-excerpt.log`. Its report then matches
`handoff.json` except for file paths, the two log hashes and the two log line
numbers. The jobs ran earlier copies of the same tools.

The pilot jobs did not run the shared validator, which is the first command
of the setup page's check block. Run now on these three traces, with the
identity in the log excerpts, it reports each of them valid with no issues.

Receipts are under `receipts/6406962/` (aggregated) and `receipts/6406963/`
(P/D):

- `client.jsonl`: one line per request, with token counts and the server's
  usage. The 39 completion lines hold hashes of the prompt and the reply. The
  two chat lines hold the one-sentence question and the number of stream
  chunks. There is no other prompt or reply text. `smoke.log` is the client's
  closing line.
- `registered-models.json`, `kv-capacity.json`, `gpu-memory-after-load.csv`
  and `exit.json`: the frontend's model list at registration, each worker's KV
  capacity, GPU memory after load and the exit status of every process.
- `ROLE/engine-pilot.jsonl`: the raw engine stats written by the tap.
  `ROLE/traces/*.jsonl.gz`: the same worker's native trace.
- `ROLE/timing-check.json`, `ROLE/reuse-check.json` (aggregated and prefill)
  and `handoff.json` (P/D): the three reports.
- `ROLE/transfers/*.csv` (P/D): TRT-LLM's KV transfer records. The decode
  `*_gen_transfer_summary.csv` files are the receipts `handoff.json` reads.
  The prefill files hold the sends. Their times are local, eight hours behind
  the UTC times elsewhere.
- `ROLE/worker-log-excerpt.log`: 45 lines of the worker log, unchanged: the
  engine arguments, the KV capacity, the trace and publisher start, and the 41
  lines that map a request to its engine ID. The full logs are not published.
  For the P/D job, `handoff.json` gives the hashes of the full prefill and
  decode logs and the line of the multi-chunk request in each. The hash of
  the full aggregated log is not recorded here.
- Paths that begin `/pilot-run/pilot/` in `handoff.json`, `smoke.log` and the
  log excerpts are the run folder inside the container, which is
  `receipts/JOB/` here. `/models/...` in the excerpts is the model folder
  inside the container.

## The 41 pilot requests

| Pilot request | Aggregated (6406962) | P/D (6406963) |
| --- | ---: | ---: |
| Requests sent / failed | 41 / 0 | 41 / 0 |
| Warm-up: prompt / output tokens | 128 / 16 | 128 / 16 |
| Chat 1: prompt / output tokens / chunks | 46 / 16 / 17 | 46 / 16 / 17 |
| Chat 2: prompt / output tokens / chunks | 41 / 16 / 17 | 41 / 16 / 17 |
| Multi-chunk prompt (three prefill budgets) | 24,576 | 12,288 |
| Long prompt, cold: prompt / cached tokens | 100,000 / 0 | 100,000 / 0 |
| Long prompt, repeat: prompt / cached tokens | 100,000 / 99,840 | 100,000 / 99,840 |
| Long prompt, extension: prompt / cached tokens | 104,096 / 99,968 | 102,048 / 99,968 |
| Near the limit: prompt / output tokens | 250,000 / 16 | 250,000 / 16 |
| Near the limit: seconds | 4.17 | 5.81 |
| Burst: requests / output tokens each | 32 / 64 | 32 / 64 |
| Burst: prompt tokens | 4,096 to 32,768 | 2,048 to 16,384 |
| After the idle pause: prompt / output tokens | 512 / 16 | 512 / 16 |
| Prompt tokens sent, all requests | 1,169,223 | 859,975 |
| Prefill tokens computed by the worker | 969,415 | 660,167 |
| Client time, first start to last end (s) | 32.6 | 25.6 |

Token counts are the server's usage in `client.jsonl`. Totals and seconds are
derived from it. Prefill tokens computed is `prefill_tokens_computed` in
`reuse-check.json`. The exact repeat of the long prompt returned different
text from the cold request in both jobs (`repeat_text_matches_cold` is false);
the reuse check does not require the texts to match, and the cause was not
looked into.
