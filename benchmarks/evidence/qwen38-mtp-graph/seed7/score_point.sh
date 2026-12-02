#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Score one held-out point (seed 7, profiling window) of the Qwen3.8 step captures on one AISim build.
# Usage: score_point.sh POINT CELL SHARDS TIMING OUT_DIR
#   POINT   point ID (for example 447623); the outputs are OUT_DIR/POINT.{json,pairs.jsonl.gz,log}
#   CELL    the scorer's cell label (for example gb300-tp4-ep4-c3)
#   SHARDS  the point's published step-capture directory, data/fpm/<model>/<system>/sglang/0.5.23/<config> (for 447623:
#           nvidia--Qwen3.8-Flash-Next-NVFP4/gb300/.../native-tp4-ep4-mtp3-c3-v0523 at aisim-data 2b50e884)
#   TIMING  the point's AISim timing config (system, TP/EP, nextn 3, KV dtype; op data aisim-data 257447fc)
# Environment: PY (Python of the build's virtual environment), SCORER (an AISim checkout holding
#   scripts/fpm_accuracy/score_sglang_steps.py, scorer commit 2cdec2be8), EVENTS (optional: intervals to exclude),
#   SEEDS (default: the scorer's held-out seed 7).
set -euo pipefail
POINT=$1 CELL=$2 SHARDS=$(realpath "$3") TIMING=$(realpath "$4") OUT=$(realpath -m "$5")
: "${PY:?set PY to the build venv python}" "${SCORER:?set SCORER to the scorer checkout}"
EXCLUDE=()
if [ -n "${EVENTS:-}" ]; then EXCLUDE=(--exclude-intervals "$(realpath "$EVENTS")"); fi
mkdir -p "$OUT"
cd "$SCORER"
PYTHONPATH=$SCORER "$PY" -m scripts.fpm_accuracy.score_sglang_steps score --shards "$SHARDS" --timing-config "$TIMING" \
  --cell "$CELL" ${SEEDS:+--seeds $SEEDS} "${EXCLUDE[@]}" \
  --gate prefill=10 --gate verify=5 --gate draft=5 --gate draft_extend=5 \
  --out "$OUT/$POINT.json" --pairs-out "$OUT/$POINT.pairs.jsonl.gz" > "$OUT/$POINT.log" 2>&1
