#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# gpt-oss-120b on 2x H100 with the InferenceX gptoss-fp4-h100-vllm recipe (commit be81eacf):
# the recipe's serve flags and client, TP2, 1k/1k and 8k/1k. One server per concurrency.
#   BENCH=<InferenceX checkout>/utils/bench_serving/benchmark_serving.py ./serve_h100.sh
# Needs venvs with vllm==0.21.0 (/tmp/v21) and vllm==0.32.0 (/tmp/v32, also the client Python).
set -u
MODEL=openai/gpt-oss-120b
OUT=${OUT:-./gptoss}; mkdir -p "$OUT"
run_case() {  # tag venv env...
  local tag=$1 venv=$2; shift 2
  cat > "$OUT/config.yaml" <<CFG
no-enable-prefix-caching: true
max-cudagraph-capture-size: 2048
max-num-batched-tokens: 8192
max-model-len: 10240
CFG
  for conc in 4 16 64; do
    if curl -s localhost:8890/v1/models > /dev/null; then echo "port 8890 already serves" >&2; exit 1; fi
    env "$@" "$venv/bin/vllm" serve $MODEL --port 8890 --config "$OUT/config.yaml" \
      --gpu-memory-utilization=0.9 --tensor-parallel-size=2 --max-num-seqs="$conc" \
      > "$OUT/server_${tag}_c${conc}.log" 2>&1 &
    local pid=$! ready=0
    for _ in $(seq 1 180); do
      kill -0 $pid 2> /dev/null || { echo "server ${tag}_c${conc} exited" >&2; exit 1; }
      curl -sf localhost:8890/v1/models > /dev/null && { ready=1; break; }
      sleep 5
    done
    [ $ready = 1 ] || { echo "server ${tag}_c${conc} not ready after 900 s" >&2; kill $pid; exit 1; }
    for wl in 1024:1024 8192:1024; do
      isl=${wl%:*}; osl=${wl#*:}
      /tmp/v32/bin/python "$BENCH" --model $MODEL --backend vllm --base-url http://0.0.0.0:8890 \
        --dataset-name random --random-input-len "$isl" --random-output-len "$osl" --random-range-ratio 0.8 \
        --num-prompts $((conc * 10)) --max-concurrency "$conc" --request-rate inf --ignore-eos \
        --num-warmups $((2 * conc)) --percentile-metrics ttft,tpot,itl,e2el --save-result \
        --result-dir "$OUT" --result-filename "${tag}_isl${isl}_osl${osl}_c${conc}.json"
    done
    kill $pid; wait $pid 2> /dev/null; sleep 5
  done
}
run_case v0210_marlin /tmp/v21 VLLM_MXFP4_USE_MARLIN=1
run_case v0210_triton /tmp/v21 VLLM_MXFP4_USE_MARLIN=0
run_case v0320_default /tmp/v32 VLLM_MXFP4_USE_MARLIN=1  # stopped after concurrency 4 in the recorded run
