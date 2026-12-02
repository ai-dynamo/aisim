#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Per-op verify GEMM table (gemm_mech.py) for each captured cell: the run, with its workspace paths replaced by
# these inputs (two point maps and two published roots were merged into one of each):
#   CODE       the scorer checkout (holds nsys/d1_analyze.py, nsys/d1_families.py, timing/<point>.json and
#              scripts/fpm_accuracy/score_sglang_steps.py); run from it so scripts.fpm_accuracy imports
#   POINT_MAP  tab-separated "<point>\t<published config>" lines
#   PUBLISHED  the published step-capture configs (<config>/step-capture/seed42/c*/profiling.jsonl.gz)
#   NSYS       the nsys captures (nsys-<point>-<job>-try<n>/report*.csv)
# Output: <point>-bs<bs>.txt here.
set -u
: "${CODE:?}" "${POINT_MAP:?}" "${PUBLISHED:?}" "${NSYS:?}"
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$CODE"
run(){ p=$1; bs=$2; shift 2; a=""; for r in "$@"; do a="$a $NSYS/$r/report"; done
  CFG=$(grep -h "^$p	" "$POINT_MAP" | head -1 | cut -f2)
  PYTHONPATH=$PWD timeout 3000 python "$HERE/gemm_mech.py" "$CODE" $p $CFG "$PUBLISHED" $bs $a > "$HERE/$p-bs$bs.txt" 2>&1 \
    && echo "done $p" || echo "FAIL $p"; }
run 447675 2 nsys-447675-3100201-try2 nsys-447675-3102470-try2 &
run 447676 2 nsys-447676-3119225-try1 &
run 447676 4 nsys-447676-3119225-try1 &
run 447622 2 nsys-447622-2484192-try2 &
run 447141 1 nsys-447141-1744001-try1 nsys-447141-1744469-try1 &
run 447134 9 nsys-447134-1744000-try1 nsys-447134-1746959-try1 &
run 447790 8 nsys-447790-6671089-try1 nsys-447790-6676519-try1 &
run 447796 8 nsys-447796-6727601-try1 &
wait
