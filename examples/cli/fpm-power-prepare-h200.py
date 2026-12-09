# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the captured-arrival H200 power example from the pinned profile."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import yaml

EXAMPLES = Path(__file__).resolve().parent
DATASET = "https://huggingface.co/datasets/ai-dynamo/aisim-data/resolve"
REVISION = "d52be03b2c3b986921674122d5402eed6a2b8af2"
PROFILE = "data/fpm/Qwen--Qwen3-32B-FP8/h200-sxm/vllm/0.34.0/pure-tp2/fpm"
PROFILE_FILES = {
    "fpm_forward_perf.parquet": (
        "9daa1ac9e5ae0d3e485123c85008c3feed28da7a214c98cdfefa696503dce520"
    ),
    "fpm_forward_perf.metadata.json": (
        "66389b3e01ed11e90bcd344eaeb320687be7987ed9483b76ea65775fd3231c1c"
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    systems = output / "systems"
    profile_dir = systems / "data/h200_sxm/vllm/0.34.0"
    profile_dir.mkdir(parents=True, exist_ok=True)
    for name, expected_hash in PROFILE_FILES.items():
        with urlopen(f"{DATASET}/{REVISION}/{PROFILE}/{name}", timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError(f"Pinned profile checksum mismatch for {name}")
        (profile_dir / name).write_bytes(data)

    config = yaml.safe_load((EXAMPLES / "fpm-power-predict.yaml").read_text())
    model = config["engine"]["ais_perf_model"]
    model["systems_paths"] = [str(systems), "default"]
    model["estimator_config"]["fpm_interpolation"] = {
        "fpm_parquet_path": str(profile_dir / "fpm_forward_perf.parquet"),
    }
    loads = json.loads((EXAMPLES / "fpm-power-h200-submit-ns.json").read_text())
    for concurrency, submit_times_ns in loads.items():
        name = f"h200-c{concurrency}"
        trace = output / f"{name}.jsonl"
        with trace.open("w", encoding="utf-8") as stream:
            for index, submit_ns in enumerate(submit_times_ns):
                request_id = f"c{concurrency}-{index}"
                record = {
                    "request_id": request_id,
                    "session_id": request_id,
                    "timestamp": submit_ns / 1e6,
                    "input_length": 2048,
                    "output_length": 256,
                    "hash_ids": list(range(index * 128 + 1, index * 128 + 129)),
                }
                stream.write(json.dumps(record) + "\n")
        config["traffic"] = {
            "source": {"type": "trace", "format": "mooncake", "block_size": 16, "paths": [str(trace)]},
            "load": {"type": "trace_timestamps"},
        }
        (output / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


if __name__ == "__main__":
    main()
