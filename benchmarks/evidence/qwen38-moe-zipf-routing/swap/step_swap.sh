#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Part 3: swap test. The collector's MoE case at 32 tokens with the router input from 20 serving draws (4 points x 5 draws, as the
# collector averages 5 draws per point) against its own power_law_1.2 draw, same harness and CUDA graph; then 28 and 36 tokens.
# Plain runs give the collector's latency; nsys runs give the fused_moe duration of every launch (tied to its draw).
#
# Runs inside the lmsysorg/sglang:v0.5.23 image on one H200. The script as run differs only in its paths, which are now:
#   AISIM  python/aisim of this repository at the collector commit of the run (2e08f1b58)
#   SWAP   this directory (collector_driver.py, hooks/, serving_analysis/)
#   OUT    the output directory
set -x
export PYTHONPATH=$AISIM:$SWAP/hooks
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
D=$SWAP/serving_analysis
S=$OUT
mkdir -p $S
drv() { # label mode tokens [draws]
  local label=$1 mode=$2 tokens=$3 draws=${4:-}
  mkdir -p $S/$label
  MOE_DIAG_OUT=$S/$label MOE_DIAG_LABEL=$label python3 $SWAP/collector_driver.py $mode --out $S/$label --tokens $tokens --label _$label ${draws:+--draws $draws}
  echo "RUN_DONE $label rc=$?"
}
drv ctl32_a run 32,32,32,32
drv swap32_a swap 32,32,32,32 $D/draws_serving_32.json
drv ctl32_b run 32,32,32,32
drv swap32_b swap 32,32,32,32 $D/draws_serving_32.json
drv ctl28 run 28,28,28,28
drv swap28 swap 28,28,28,28 $D/draws_serving_28.json
drv ctl36 run 36,36,36,36
drv swap36 swap 36,36,36,36 $D/draws_serving_36.json
for pair in "nsys_ctl32 run 32,32,32,32" "nsys_swap32 swap 32,32,32,32 $D/draws_serving_32.json"; do
  set -- $pair
  label=$1; mode=$2; tokens=$3; draws=${4:-}
  mkdir -p $S/$label
  MOE_DIAG_OUT=$S/$label MOE_DIAG_LABEL=$label nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    --force-overwrite=true -o $S/$label/rep python3 $SWAP/collector_driver.py $mode --out $S/$label --tokens $tokens --label _$label ${draws:+--draws $draws}
  echo "NSYS_DONE $label rc=$?"
  (cd $S/$label && for r in cuda_gpu_trace nvtx_gpu_proj_trace; do nsys stats --force-export=true -r $r -f csv -o rep rep.nsys-rep > /dev/null 2>&1 || echo "stats $r failed"; done)
done
for f in $S/*/moe_perf_*.txt; do echo "== $f"; cat $f | cut -d, -f7,14,15; done
echo SWAP_DONE
