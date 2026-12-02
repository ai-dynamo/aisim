#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Score every held-out point on one build, six at a time.
# Usage: score_all.sh POINTS_TSV OUT_DIR
#   POINTS_TSV: one line per point with the arguments of score_point.sh, tab-separated: POINT CELL SHARDS TIMING.
#   The environment is that of score_point.sh.
set -uo pipefail
OUT=$2
while IFS=$'\t' read -r point cell shards timing; do
  "$(dirname "$0")/score_point.sh" "$point" "$cell" "$shards" "$timing" "$OUT" &
  while [ "$(jobs -r | wc -l)" -ge 6 ]; do wait -n; done
done < "$1"
wait
