#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs inside one framework image: time every requested tokenizer for that framework.
# Usage: run_entries.sh FRAMEWORK OUT_DIR CODE_DIR TOKENIZER_DIR PAYLOADS COUNT REPEATS KEY...
set -uo pipefail
framework=$1 out=$2 code=$3 tok=$4 payloads=$5 count=$6 repeats=$7
shift 7
# SGLang's tokenizer worker count is part of an entry's identity and HOST_COST_TOKENIZER_WORKERS names one deployment's
# count, so it may not be stamped on several keys at once.
if [ "$framework" = sglang ] && [ -n "${HOST_COST_TOKENIZER_WORKERS:-}" ] && [ "$#" -gt 1 ]; then
    echo "HOST_COST_TOKENIZER_WORKERS applies to every key of a job: run one SGLang key per job" >&2
    exit 2
fi
export PYTHONPATH="$code/python/aisim" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
for key in "$@"; do
    start=$(date +%s)
    python3 -m collector.host_cpu.run --framework "$framework" --tokenizer "$key" --model "$tok/$key" \
        --payloads "$payloads" --count "$count" --repeats "$repeats" --output "$out/$framework/$key" \
        > "$out/$framework-$key.log" 2>&1
    status=$?
    # One line per entry: wall seconds in the allocation, for the GPU-hour ledger.
    echo "$framework $key $status $start $(date +%s)" >> "$out/entries.txt"
done
