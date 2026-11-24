<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Collect native TRT-LLM forward-pass measurements

This is the pilot configuration for the original `deepseek-ai/DeepSeek-V4.1-Flash`
checkpoint and tokenizer at revision `fb2764a5cf321eaa5070ca8f9e892818f477c16d`.
The original checkpoint served on four B200s for aggregated inference and
eight on one host for separate prefill and decode. The pilot matched the GPU
timer and all five counters on 99 aggregated, 8 prefill and 106 decode passes.
A 3,072-token prompt completed across the P/D pair with positive KV transfer
receipts on all four decode ranks. Repeat the timing and transfer checks
below when qualifying another deployment. The upstream TP4 transfer example
uses an NVFP4 checkpoint.
[Checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/fb2764a5cf321eaa5070ca8f9e892818f477c16d) ·
[Upstream P/D test](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tests/integration/defs/disaggregated/test_disaggregated.py#L3056-L3123)

## Prepare the worker and frontend

Use Dynamo 1.7.0 with the TRT-LLM GPU timing change applied and the
TRT-LLM 1.4.0rc2 PyTorch backend. The base linux/amd64 image is
`nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime@sha256:f49b925f4b87dddc8e4ce22bfdfa263720608fcad57126b56fa240032b380157`.
The pilot producer is Dynamo commit
`a00ba2c9b06ad7fd16028665da8f3edcdd19218d`, based on
`1a96a04cc606e5f36c5a473f5127cf9b860679c2` (v1.7.0). If using the
pilot Git bundle, first fetch its producer ref into a Dynamo checkout
containing v1.7.0:

```bash
git -C "$DYNAMO_SRC" bundle verify "$DYNAMO_BUNDLE"
git -C "$DYNAMO_SRC" fetch "$DYNAMO_BUNDLE" refs/heads/codex/trtllm-fpm-gpu-timing
```

Use an image built with this producer or apply its four Python modules to
a disposable writable copy of the pinned image. In that copy, mount the
Dynamo source checkout read-only and run these commands in Bash. The
comparison checks all four installed files against the release before
replacing any of them.

```bash
source /opt/dynamo/venv/bin/activate
(
  set -euo pipefail
  base=1a96a04cc606e5f36c5a473f5127cf9b860679c2
  producer=a00ba2c9b06ad7fd16028665da8f3edcdd19218d
  subtree=components/src/dynamo/trtllm
  modules=(backend_args.py constants.py publisher.py workers/llm_worker.py)
  pkg=$(python3 -c 'from importlib.util import find_spec; print(next(iter(find_spec("dynamo.trtllm").submodule_search_locations)))')
  staging=$(mktemp -d)
  for commit in "$base" "$producer"; do
    mkdir "$staging/$commit"
    git -C "$DYNAMO_SRC" archive "$commit:$subtree" -- "${modules[@]}" | tar -x -C "$staging/$commit"
  done
  for module in "${modules[@]}"; do cmp "$pkg/$module" "$staging/$base/$module"; done
  for module in "${modules[@]}"; do
    cp "$staging/$producer/$module" "$pkg/$module"
    cmp "$pkg/$module" "$staging/$producer/$module"
  done
)
python3 -m dynamo.trtllm --help
```

Check the help lists `--fpm-timing-source` with `gpuForwardTimeMS`.
Use the same Python environment for serving. Save the publisher revision,
module hashes and image digest with the capture.

In Bash, set `MODEL_PATH` to the local pinned snapshot and `RUN` to a new,
absolute path on a writable volume. All processes in these examples share a
filesystem and network namespace. Start each topology and measurement window
in its own directory. Use the GPU ordinals visible inside the allocation.

```bash
export MODEL=deepseek-ai/DeepSeek-V4.1-Flash
mkdir "${RUN:?set RUN to a fresh absolute path}"
test -r "${MODEL_PATH:?set MODEL_PATH to the mounted snapshot}/config.json"
export DYN_NAMESPACE=trt-bc DYN_DISCOVERY_BACKEND=file DYN_FILE_KV="$RUN/discovery"
export DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
mkdir "$DYN_FILE_KV"
DYN_SYSTEM_PORT=8080 DYN_HTTP_PORT=8000 python3 -m dynamo.frontend --http-host 127.0.0.1 \
  >"$RUN/frontend.log" 2>&1 & frontend=$!
```

Save the common settings as `$RUN/engine.yaml`. The 2,048-token iteration
budget allows a 3,072-token smoke prompt to exercise chunked prefill.
The model's configuration selects its attention layout and weight format.
Capture the engine's effective settings, including KV dtype and CUDA Graph
sizes, in each role's startup log.

```yaml
tensor_parallel_size: 4
pipeline_parallel_size: 1
moe_expert_parallel_size: 4
enable_attention_dp: false
max_batch_size: 8
max_num_tokens: 2048
max_seq_len: 8192
enable_chunked_prefill: true
disable_overlap_scheduler: true
speculative_config: null
enable_iter_perf_stats: true
iter_perf_stats_interval: 1
attn_backend: TRTLLM
allreduce_strategy: NCCL
trust_remote_code: true
custom_tokenizer: deepseek_v41
cuda_graph_config:
  enable_padding: true
  batch_sizes: [1, 2, 4, 8]
kv_cache_config:
  host_cache_size: 0
  tokens_per_block: 128
  enable_block_reuse: false
  enable_partial_reuse: false
  free_gpu_memory_fraction: 0.6
```

## Start the measured workers

Set `AIS_REPO` to the AISim checkout in the serving environment. For the
first run, tap the worker's existing stats reader to record raw iteration
IDs, GPU and host timers, and batch counters. The pilot tap writes to
disk synchronously. Set `FPM_PILOT=0` for the three measurement windows.

```bash
PILOT_TOOLS="${AIS_REPO:?set AIS_REPO to the mounted AISim checkout}/scripts/fpm_self_service/trtllm_pilot"
FPM_PILOT=1
export DYN_FPM_TRACE=1 DYN_FPM_MODE=full DYN_TRTLLM_FPM_TIMING_SOURCE=gpuForwardTimeMS
worker() {
  local role=$1
  shift
  local -a entry=(-m dynamo.trtllm)
  if [[ $FPM_PILOT == 1 ]]; then
    entry=("$PILOT_TOOLS/probe_worker.py" "$RUN/$role/engine-pilot.jsonl")
    if [[ $role != aggregated ]]; then
      export DYN_LOG=info TLLM_ENABLE_CACHE_TRANSFER_PERF_INFO=1
      export TRTLLM_KVCACHE_TIME_OUTPUT_PATH="$RUN/$role/transfers"
      mkdir "$TRTLLM_KVCACHE_TIME_OUTPUT_PATH" || return 1
    fi
  fi
  exec python3 "${entry[@]}" --model-path "$MODEL_PATH" --served-model-name "$MODEL" \
    --extra-engine-args "$RUN/engine.yaml" --kv-block-size 128 --gpus-per-node 4 "$@"
}
```

For aggregated serving, start one worker.

```bash
mkdir -p "$RUN/aggregated/traces"
CUDA_VISIBLE_DEVICES=0,1,2,3 DYN_SYSTEM_PORT=8081 DYN_FPM_OUTPUT_PATH="$RUN/aggregated/traces/fpm" \
  worker aggregated --disaggregation-mode agg >"$RUN/aggregated.log" 2>&1 & aggregated=$!
```

For P/D, start one worker per role with disjoint GPU masks. Both use
the NIXL Python transceiver and UCX. The override enables a 2 GiB host
KV tier per TP rank, or 8 GiB per role and 16 GiB across both roles.
The common YAML explicitly disables this tier for aggregated serving.
Reserve additional host RAM for checkpoint loading, pinned model tables
and engine warmup. The runtime can size an unspecified KV tier using
node memory even if the job has a lower cgroup limit. The pilot saves
transfer CSVs under each role's `transfers/` directory and records
request-to-engine ID mappings in the worker logs.

```bash
mkdir -p "$RUN"/{prefill,decode}/traces
pd='{"cache_transceiver_config":{"backend":"NIXL","transceiver_runtime":"PYTHON"},"kv_cache_config":{"host_cache_size":2147483648}}'
export TRTLLM_NIXL_KVCACHE_BACKEND=UCX TRTLLM_NIXL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0,1,2,3 DYN_SYSTEM_PORT=8081 DYN_FPM_OUTPUT_PATH="$RUN/prefill/traces/fpm" \
  worker prefill --disaggregation-mode prefill --override-engine-args "$pd" >"$RUN/prefill.log" 2>&1 & prefill=$!
CUDA_VISIBLE_DEVICES=4,5,6,7 DYN_SYSTEM_PORT=8082 DYN_FPM_OUTPUT_PATH="$RUN/decode/traces/fpm" \
  worker decode --disaggregation-mode decode --override-engine-args "$pd" >"$RUN/decode.log" 2>&1 & decode=$!
```

### Start ranks explicitly on Slurm

On a host where the default TRT-LLM executor stalls while spawning its MPI
children, start the four ranks with the release's `trtllm-llmapi-launch`.
Use the image's matching Open MPI binaries and libraries. On a single
Pyxis node, launch the container with `srun --mpi=none` and run each local
`mpirun` outside the outer task's MPI rank environment. Set each role's
GPU mask and its transfer variables before starting `mpirun` so that
every rank inherits them. With an MPI environment allowlist, also pass
the role's `DYN_*`, NIXL and transfer-report settings explicitly with
`-x NAME`. P/D uses two independent four-rank groups.
[TRT-LLM Slurm launcher](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/examples/disaggregated/README.md#use-slurm)

The measured single-node runs used 48 CPUs and 1,000 GiB of host RAM for
aggregated serving, and 96 CPUs and 1,800 GiB for the P/D pair. An earlier
aggregated launch reached a 500 GiB host-memory limit during startup.
Both topologies set `OMPI_MCA_pml=ob1`,
`OMPI_MCA_btl=self,tcp` and `OMPI_MCA_btl_tcp_if_include=lo` for MPI
control traffic on that host. P/D transferred KV blocks with NIXL/UCX.

For that launch mode, replace the final `exec python3` in the Bash
`worker` function with the following command. The application writes its
PID before starting Dynamo. After the client drains, signal the PID in
`$RUN/$role/app.pid` and wait for the outer launcher to exit. This lets
the worker close its native traces. A root-mapped container requires the
Open MPI root-launch settings for that environment.

```bash
exec mpirun --bind-to none -np 4 -x CUDA_VISIBLE_DEVICES trtllm-llmapi-launch \
  bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' bash "$RUN/$role/app.pid" \
  python3 "${entry[@]}" --model-path "$MODEL_PATH" --served-model-name "$MODEL" \
  --extra-engine-args "$RUN/engine.yaml" --kv-block-size 128 --gpus-per-node 4 "$@"
```

## Qualify the native capture

The smoke client waits for the named model at `/v1/models` and issues nine
completions, including a 3,072-token prompt and a concurrent burst. After
the client finishes, send SIGTERM to each worker and wait for it to close its
traces. Then stop the frontend. Keep all worker exit statuses and logs.

```bash
python3 "$PILOT_TOOLS/smoke.py" --wait-seconds 5400 --output "$RUN/client.jsonl"
# In the aggregated deployment:
kill -TERM "$aggregated"
wait "$aggregated"
# In the P/D deployment, use these two commands instead:
# kill -TERM "$prefill" "$decode"
# wait "$prefill"; wait "$decode"
kill -TERM "$frontend"
wait "$frontend"
```

Read the namespace, component and producer ID from each worker's
`FPM trace initialized` log entry and the worker ID and selected timer from
`FpmDirectPublisher initialized`. Check role registration and record each
worker lifetime. Run the shared validator with the expected identity, then
compare raw busy stats with the five exported counters and the GPU timer in
seconds. Repeat for each role. For P/D, match the completed long request to
the worker transfer ID and the bytes received by all four decode ranks.

```bash
python3 "$AIS_REPO/scripts/fpm_accuracy/validate_native_capture.py" \
  --trace-dir "$RUN/$FPM_ROLE/traces" \
  --expect "$FPM_ROLE" "$NAMESPACE" "$COMPONENT" "$PRODUCER_ID" "$WORKER_ID" 0 \
  --report "$RUN/$FPM_ROLE/capture.json"
python3 "$PILOT_TOOLS/check_pilot_timing.py" --role "$FPM_ROLE" \
  --raw "$RUN/$FPM_ROLE/engine-pilot.jsonl" "$RUN/$FPM_ROLE"/traces/*.jsonl.gz \
  >"$RUN/$FPM_ROLE/timing-check.json"
# P/D pilot only:
python3 "$PILOT_TOOLS/check_handoff.py" "$RUN/decode/transfers" --client "$RUN/client.jsonl" \
  --prefill-log "$RUN/prefill.log" --decode-log "$RUN/decode.log" >"$RUN/handoff.json"
```

Inspect omitted busy timings and the reported work classes before training.
The checker requires evidence of a continued prefill chunk on prefill-capable
workers and decode work on decode-capable workers. [Timing qualification](e2e-gbdt.md#trt-llm-gpu-forward-pilot)

## Train and adapt

Collect three distinct windows with the same settings and fresh workload
inputs. Capture both P/D workers together. Validate the closed native files
per role and window, then follow the shared selection, training, evaluation
and adaptation procedure. Fit each role on the first window, evaluate its
frozen model on the second, then use `adapt_gbdt.py --record-predictions`
on the later feedback window. The training identity uses `backend: trtllm`,
`backend_version: 1.4.0rc2`, the actual serving role, and the resolved
per-worker topology. Retain the adaptation receipt and restored prediction.
[B and B+C procedure](e2e-gbdt.md#trt-llm-gpu-forward-pilot)
