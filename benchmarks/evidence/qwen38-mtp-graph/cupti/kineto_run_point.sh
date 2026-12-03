#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Inside the SGLang v0.5.23 container: one InferenceX point (effective InferenceX args, MTP NEXTN, simulated acceptance)
# served WITHOUT Nsight Systems (stock launcher, no FPM hooks), a real AgentX load, and one /start_profile window of
# SGLang's torch profiler (Kineto/CUPTI, activities CPU+GPU, no stacks or shapes) taken CAPTURE_DELAY s into the profiling
# phase. No cudaProfilerStart and no nsys injection: the GB300 capture-range hang path is not used. Stock SGLang emits its
# step spans (scheduler.run_batch, step[...], draft, draft_extend) as record_function ranges, so no NVTX hook is loaded.
# Hang rule (spec gb300-capture.md): "Stop profiling" not logged within WINDOW_TIMEOUT (120 s) of the window start, or a
# trace without kernels under graph launches. The trace export after "Stop profiling" may take up to EXPORT_TIMEOUT.
# Environment (all optional but POINT_FILE/RUN/C): TIER_SECONDS=1200 CAPTURE_DELAY=300 NUM_STEPS=150 N_WINDOWS=1 WINDOW_GAP=45
#   PROFILE_BY_STAGE=0|1 RANGE_END=repeat-shutdown:N|stop-shutdown|repeat:N WINDOW_TIMEOUT=60 ATTEMPTS=2
#   NSYS_STEP_NVTX=1 (NVTX step spans, see nsys_hooks/sitecustomize.py) NSYS_EXTRA_ARGS="" EXTRA_SERVER_ARGS="" EXTRA_SERVER_ENV=""
set -euo pipefail
: "${POINT_FILE:?}" "${RUN:?}" "${C:?}"
TIER_SECONDS=${TIER_SECONDS:-1200}
CAPTURE_DELAY=${CAPTURE_DELAY:-300}
NUM_STEPS=${NUM_STEPS:-120}
N_WINDOWS=${N_WINDOWS:-1}
WINDOW_GAP=${WINDOW_GAP:-45}
WINDOW_TIMEOUT=${WINDOW_TIMEOUT:-120}
EXPORT_TIMEOUT=${EXPORT_TIMEOUT:-900}
PROFILE_BY_STAGE=${PROFILE_BY_STAGE:-0}     # 1: separate prefill and decode ranges (two cudaProfilerStart/Stop pairs per request)
RANGE_END=${RANGE_END:-}                    # default: repeat-shutdown:<ranges expected>
NSYS_STEP_NVTX=0   # the hook would turn SGLang's record_function spans into NVTX-only ranges
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-5400}
QUIESCE_START=${QUIESCE_START:-0}   # 1: freeze the AgentX client and let the server drain before /start_profile (cudaProfilerStart on an idle GPU)
ATTEMPTS=${ATTEMPTS:-2}     # nsys/CUPTI sometimes hangs the scheduler at a capture-range transition (a3-a5): restart the server and retry
SEED=${SEED:-42}
PORT=$((31000 + SLURM_JOB_ID % 20000))   # jobs may share a node and its network namespace
URL=http://127.0.0.1:$PORT
NSYS_DIR=$RUN/kineto
mkdir -p "$NSYS_DIR"
# shellcheck disable=SC1090
source "$POINT_FILE"
# The container's /root can be the user's NFS home, which was at its quota on one B200 cluster (EDQUOT on every cache write: flashinfer
# autotune, triton, flashinfer JIT). A HOME on the storage root, seeded once with copies of those caches, keeps the server and client
# off it on every cluster.
ORIG_HOME=${HOME:-/root}
export HOME=${NSYS_HOME:-$C/nsys/home}
mkdir -p "$HOME/.cache"
if [ ! -e "$HOME/.seeded" ]; then
  for d in .cache/flashinfer .cache/sglang .triton .nv .deep_gemm; do
    if [ -d "$ORIG_HOME/$d" ] && [ ! -e "$HOME/$d" ]; then mkdir -p "$(dirname "$HOME/$d")"; cp -a "$ORIG_HOME/$d" "$HOME/$d" 2>/dev/null || true; fi
  done
  touch "$HOME/.seeded"
fi

ev() { echo "{\"event\": \"$1\", \"unix_s\": $(date +%s.%N)${2:+, $2}}" >> "$RUN/events.jsonl"; }

server_args+=(--model-path /model --tokenizer-path /model --host 127.0.0.1 --port "$PORT")
[ -n "${EXTRA_SERVER_ARGS:-}" ] && server_args+=($EXTRA_SERVER_ARGS)   # shellcheck disable=SC2206
# Same synthetic acceptance as the step-capture jobs (run_point.sh).
server_env+=(PYTHONNOUSERSITE=1 "SGLANG_SIMULATE_ACC_LEN=$ACC_LEN" "SGLANG_SIMULATE_ACC_METHOD=$ACC_METHOD"
             "SGLANG_SIMULATE_ACC_TOKEN_MODE=$ACC_TOKEN_MODE" SGLANG_LOG_FORWARD_ITERS=0
             HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1)
if [ "$NSYS_STEP_NVTX" = 1 ]; then server_env+=(NSYS_STEP_NVTX=1 "PYTHONPATH=$RUN/nsys_hooks${PYTHONPATH:+:$PYTHONPATH}"); fi
[ -n "${EXTRA_SERVER_ENV:-}" ] && server_env+=($EXTRA_SERVER_ENV)       # shellcheck disable=SC2206

# One command per hazard: tracing the scheduler subprocess (spawned), kernels inside CUDA graphs, capture window opened by
# cudaProfilerStart/Stop from the scheduler (repeat: one report per range), no CPU sampling.
if [ "$PROFILE_BY_STAGE" = 1 ]; then RANGES_PER_WINDOW=2; else RANGES_PER_WINDOW=1; fi
RANGE_END=${RANGE_END:-repeat-shutdown:$((RANGES_PER_WINDOW * N_WINDOWS))}   # nsys ends the app after the last range
launcher=(python3 -m sglang.launch_server)

{
  echo "point=$POINT_ID sku=$SKU tp=$TP ep=$EP gpus=$GPUS conc=$CONC seed=$SEED tier_seconds=$TIER_SECONDS"
  echo "capture: delay=$CAPTURE_DELAY num_steps=$NUM_STEPS windows=$N_WINDOWS gap=$WINDOW_GAP nvtx_hook=$NSYS_STEP_NVTX"
  printf 'server_env:'; printf ' %q' "${server_env[@]}"; echo
  printf 'server_args:'; printf ' %q' "${server_args[@]}"; echo
  echo "kineto: num_steps=$NUM_STEPS window_timeout=$WINDOW_TIMEOUT export_timeout=$EXPORT_TIMEOUT (no nsys)"
  python3 - <<'PY'
import importlib.metadata as m, sglang
print("sglang", sglang.__version__)
for p in ("sgl-kernel", "flashinfer-python", "torch", "triton", "transformers", "nvtx"):
    try: print(p, m.version(p))
    except Exception: print(p, "n/a")
PY
  git -C /sgl-workspace/sglang rev-parse HEAD 2>/dev/null || true
  "$C/venv/bin/agentx" --version
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,clocks.max.sm,power.limit --format=csv
  lscpu | grep -E "^(Architecture|Model name|Socket|Thread|Core|CPU\(s\)):"
  echo "image=${IMAGE_REF:-unknown}"
  command -v pkill pgrep || echo "WARNING: pkill/pgrep missing in the image: stop_all cannot kill a hung server"
  echo "--- container storage: /root is the real NFS home (over quota on one B200 cluster, EDQUOT in attempt a1); HOME is moved to $C/nsys/home"
  df -h / /root /tmp "$C" 2>&1 || true
  for d in /root/.cache "$HOME/.cache"; do mkdir -p "$d" 2>/dev/null; { dd if=/dev/zero of="$d/.wtest" bs=1M count=200 2>&1 | tail -1 | sed "s|^|write test $d: |"; } || true; rm -f "$d/.wtest"; done
} > "$RUN/provenance.txt" 2>&1

kill_server() {   # patterns are anchored so they never match the nsys process itself (its command line contains "sglang.launch_server")
  if pgrep -f "^sglang::|^(/opt/sglang/bin/)?python3 -m sglang.launch_server" > /dev/null 2>&1; then
    pkill -TERM -f "^(/opt/sglang/bin/)?python3 -m sglang.launch_server" 2>/dev/null || true
    sleep 15
    # A scheduler spinning in the CUDA driver after a capture-range transition ignores SIGTERM (a3-a5), and nsys leaves the server
    # tree behind when it ends the app itself (a6, stop-shutdown: "re-parented processes"): end every server process the hard way.
    pkill -KILL -f "^sglang::" 2>/dev/null || true
    pkill -KILL -f "^(/opt/sglang/bin/)?python3 -m sglang.launch_server" 2>/dev/null || true
    pkill -KILL -f "multiprocessing.resource_tracker" 2>/dev/null || true
  fi
  for _ in $(seq 1 30); do   # the next attempt needs the GPU memory back (a6 attempt 2 died with an OOM on the leftovers)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1 || echo 0)   # busiest GPU
    [ "${used:-0}" -lt 4000 ] && break
    sleep 2
  done
}
stop_all() {
  if [ -n "${client_pid:-}" ]; then
    kill -INT "$client_pid" 2>/dev/null || true
    sleep 3
    pkill -KILL -f "^aiperf " 2>/dev/null || true           # no client may outlive its attempt: it would load the next attempt's server
    pkill -KILL -f "venv/bin/agentx profile" 2>/dev/null || true
  fi
  [ -n "${nsys_pid:-}" ] || return 0
  kill_server
  for _ in $(seq 1 120); do kill -0 "$nsys_pid" 2>/dev/null || return 0; sleep 5; done   # nsys converts the capture to .nsys-rep here
  kill -INT "$nsys_pid" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$nsys_pid" 2>/dev/null || return 0; sleep 5; done
  kill -KILL "$nsys_pid" 2>/dev/null || true
}
trap 'stop_all' EXIT
ev job_start "\"port\": $PORT"

mkdir -p "$C/cache"   # the client writes an mmap cache here (homes have a small quota); the server env stays as in run_point.sh
if [ "$PROFILE_BY_STAGE" = 1 ]; then stage_json=true; else stage_json=false; fi
SLOG=""
done_count() { local n; n=$(grep -c "Profiling done" "$SLOG" 2>/dev/null || true); echo "${n:-0}"; }

# One attempt = server under nsys + AgentX load + capture windows. Returns 0 when every window completed (the report is then
# written when nsys ends the app, or when stop_all ends it), 1 when the server died, the client died or a window hung.
attempt() {
  local n=$1 AD=$NSYS_DIR/try$1 out=$RUN/c$CONC-s$SEED-try$1 w before code t0
  mkdir -p "$AD" "$out"
  SLOG=$RUN/server-try$n.log
  ev attempt_start "\"attempt\": $n"
  env "${server_env[@]}" "${launcher[@]}" "${server_args[@]}" > "$SLOG" 2>&1 &
  nsys_pid=$!
  client_pid=""
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  until curl -sf "$URL/health_generate" > /dev/null; do
    kill -0 "$nsys_pid" 2>/dev/null || { echo "attempt $n: server exited during startup" >&2; ev server_exited "\"attempt\": $n"; return 1; }
    [ "$SECONDS" -lt "$deadline" ] || { echo "attempt $n: server startup timeout" >&2; return 1; }
    sleep 10
  done
  ev server_ready "\"attempt\": $n, \"startup_s\": $SECONDS"
  curl -sf "$URL/server_info" > "$RUN/server_info.json" 2>/dev/null || curl -sf "$URL/get_server_info" > "$RUN/server_info.json" || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do curl -sf -X POST "$URL/flush_cache" > /dev/null && break; sleep 5; done   # cold prefix cache, like a fresh deployment
  ev tier_start "\"attempt\": $n, \"seed\": $SEED, \"concurrency\": $CONC"
  HF_HOME=$C/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 AIPERF_HTTP_TCP_USER_TIMEOUT=900000 XDG_CACHE_HOME=$C/cache \
    "$C/venv/bin/agentx" profile --url "$URL" --model "$SERVED_NAME" --tokenizer /model \
    --concurrency "$CONC" --benchmark-duration "$TIER_SECONDS" --random-seed "$SEED" \
    --tokenizer-trust-remote-code --server-metrics "$URL/metrics" \
    --output-artifact-dir "$out/aiperf_artifacts" \
    --public-dataset "$CORPUS_LOADER" > "$out/benchmark.log" 2>&1 &
  client_pid=$!
  # AgentX warms up first (floods the server), then logs "Phase profiling (profiling) started".
  until grep -q "Phase profiling (profiling) started" "$out/benchmark.log" 2>/dev/null; do
    kill -0 "$client_pid" 2>/dev/null || { echo "attempt $n: client exited before the profiling phase" >&2; ev client_exited "\"attempt\": $n"; return 1; }
    kill -0 "$nsys_pid" 2>/dev/null || { echo "attempt $n: server died during warmup" >&2; ev server_exited "\"attempt\": $n"; return 1; }
    sleep 5
  done
  ev profiling_phase_started "\"attempt\": $n"
  sleep "$CAPTURE_DELAY"
  for w in $(seq 1 "$N_WINDOWS"); do
    kill -0 "$nsys_pid" 2>/dev/null || { echo "attempt $n: nsys exited before window $w" >&2; ev nsys_exited_before_window "\"attempt\": $n, \"window\": $w"; return 1; }
    before=$(done_count); stops_before=$(grep -c 'Stop profiling' "$SLOG" 2>/dev/null || true)
    ev window_request "\"attempt\": $n, \"window\": $w, \"profiling_done_before\": $before"
    # Without by-stage SGLang opens ONE range (cudaProfilerStart at once) and closes it NUM_STEPS scheduler iterations later: a mix of
    # prefill and decode batches. With by-stage the prefill range ends at the first decode batch, then a decode range follows.
    if [ "$QUIESCE_START" = 1 ]; then
      # a3-a8 + GB300: every empty-trace attempt hung at cudaProfilerStart with work in flight; start with the GPU idle instead.
      pkill -STOP -f "^aiperf " 2>/dev/null || true; pkill -STOP -f "venv/bin/agentx profile" 2>/dev/null || true
      for _ in $(seq 1 60); do   # sglang:num_running_reqs 0 and no queue
        run=$(curl -s -m 5 "$URL/metrics" | grep -E '^sglang:(num_running_reqs|num_queue_reqs)\{' | awk '{s+=$NF} END {print s+0}')
        [ "${run:-1}" = 0 ] && break
        sleep 1
      done
      ev quiesced "\"attempt\": $n, \"inflight\": ${run:-unknown}"
    fi
    code=$(curl -s -o "$RUN/start_profile_try${n}_$w.out" -w '%{http_code}' --max-time 60 -X POST "$URL/start_profile" \
      -H 'Content-Type: application/json' \
      -d "{\"output_dir\": \"$AD\", \"num_steps\": $NUM_STEPS, \"activities\": [\"CPU\", \"GPU\"], \"profile_by_stage\": false, \"with_stack\": false, \"record_shapes\": false}" || true)
    ev window_started "\"attempt\": $n, \"window\": $w, \"http\": \"$code\""
    [ "$code" = 200 ] || { echo "attempt $n: start_profile window $w returned http $code (scheduler hung at CUPTI start?)" >&2; ev window_failed "\"attempt\": $n, \"window\": $w, \"http\": \"$code\""; return 1; }
    t0=$SECONDS
    until [ "$(grep -c 'Stop profiling' "$SLOG" 2>/dev/null || true)" -ge $((stops_before + 1)) ]; do
      kill -0 "$nsys_pid" 2>/dev/null && [ $((SECONDS - t0)) -lt "$WINDOW_TIMEOUT" ] || break
      sleep 2
    done
    if [ "$(grep -c 'Stop profiling' "$SLOG" 2>/dev/null || true)" -lt $((stops_before + 1)) ]; then
      echo "attempt $n: window $w did not reach 'Stop profiling' in ${WINDOW_TIMEOUT}s (hang)" >&2
      ev window_timeout "\"attempt\": $n, \"window\": $w, \"health\": \"$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$URL/health" || true)\""; return 1
    fi
    ev window_collected "\"attempt\": $n, \"window\": $w, \"collect_s\": $((SECONDS - t0))"
    t0=$SECONDS
    until [ "$(done_count)" -ge $((before + 1)) ]; do
      kill -0 "$nsys_pid" 2>/dev/null && [ $((SECONDS - t0)) -lt "$EXPORT_TIMEOUT" ] || break
      sleep 5
    done
    ev window_done "\"attempt\": $n, \"window\": $w, \"profiling_done\": $(done_count), \"export_s\": $((SECONDS - t0))"
    [ "$(done_count)" -ge $((before + 1)) ] || { echo "attempt $n: trace export did not finish in ${EXPORT_TIMEOUT}s" >&2; ev export_timeout "\"attempt\": $n"; return 1; }
    tr=$(ls "$AD"/*-TP-0*.trace.json.gz 2>/dev/null | head -1)
    [ -n "$tr" ] || { echo "attempt $n: no rank-0 trace file" >&2; ev no_trace "\"attempt\": $n"; return 1; }
    python3 "$RUN/kineto_to_d1.py" "$tr" "$AD/report" --check > "$AD/check.json" 2> "$AD/check.err" \
      || { echo "attempt $n: trace structure check failed (empty kernel trace?)" >&2; ev empty_trace "\"attempt\": $n, \"check\": $(cat "$AD/check.json" 2>/dev/null || echo null)"; return 1; }
    ev trace_checked "\"attempt\": $n, \"check\": $(cat "$AD/check.json")"
    [ "$w" -lt "$N_WINDOWS" ] && sleep "$WINDOW_GAP"
  done
  ev capture_done "\"attempt\": $n"
  return 0
}

ok=0
for n in $(seq 1 "$ATTEMPTS"); do
  if attempt "$n"; then ok=$n; fi
  stop_all; client_pid=""; nsys_pid=""
  ev attempt_end "\"attempt\": $n, \"ok\": $([ "$ok" = "$n" ] && echo true || echo false)"
  [ "$ok" = "$n" ] && break
done
trap - EXIT
ev server_stopped

ls -laR "$NSYS_DIR" > "$RUN/kineto_ls.txt" 2>&1 || true
[ "$ok" != 0 ] || { echo "no attempt completed its capture window" >&2; ev no_successful_capture; exit 1; }
ev job_end "\"ok_attempt\": $ok"
