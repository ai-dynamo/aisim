#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Issue bounded token-ID completions to a local Dynamo frontend and record the outcomes."""

import argparse
import hashlib
import json
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def request_json(url, body=None, timeout=300):
    encoded = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=encoded, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_for_model(base_url, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            listing = request_json(base_url + "/v1/models", timeout=5)
            if any(item.get("id") == MODEL for item in listing["data"]):
                return
        except (OSError, KeyError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"{MODEL} did not register at {base_url} within {seconds}s")


def complete(base_url, name, seed, count, output_tokens=16):
    rng = random.Random(seed)
    tokens = [rng.randrange(1024, 32768) for _ in range(count)]
    row = {
        "name": name,
        "seed": seed,
        "prompt_tokens": count,
        "max_tokens": output_tokens,
        "prompt_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "started_ns": time.time_ns(),
    }
    payload = {
        "model": MODEL,
        "prompt": tokens,
        "max_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": False,
    }
    try:
        reply = request_json(base_url + "/v1/completions", payload)
        usage = reply["usage"]
        row.update(id=reply["id"], finish_reason=reply["choices"][0]["finish_reason"], usage=usage)
        if usage["prompt_tokens"] != count or usage["completion_tokens"] != output_tokens:
            raise ValueError(f"Unexpected token counts: {usage}")
        if row["finish_reason"] != "length":
            raise ValueError(f"Unexpected finish reason: {row['finish_reason']}")
    except urllib.error.HTTPError as exc:
        row["error"] = f"HTTP {exc.code}: {exc.read(2000).decode(errors='replace')}"
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        row["error"] = str(exc)
    row["finished_ns"] = time.time_ns()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True, help="New client JSONL receipt")
    parser.add_argument("--wait-seconds", type=int, default=900, help="Frontend readiness timeout")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    wait_for_model(base, args.wait_seconds)
    with args.output.open("x", buffering=1) as target:

        def record(row):
            target.write(json.dumps(row) + "\n")
            if "error" in row:
                raise RuntimeError(f"{row['name']}: {row['error']}")

        record(complete(base, "warmup", 1, 128))
        record(complete(base, "back_to_back_1", 2, 512))
        record(complete(base, "back_to_back_2", 2, 512))
        time.sleep(2)
        record(complete(base, "after_idle", 2, 512))
        record(complete(base, "multi_chunk", 3, 3072))
        with ThreadPoolExecutor(max_workers=4) as pool:
            burst = [pool.submit(complete, base, f"burst_{i}", 10 + i, 256 * (i + 1)) for i in range(4)]
            rows = [future.result() for future in burst]
        for row in rows:
            target.write(json.dumps(row) + "\n")
        for row in rows:
            if "error" in row:
                raise RuntimeError(f"{row['name']}: {row['error']}")
    print(f"All nine completions passed. Receipts: {args.output}")


if __name__ == "__main__":
    main()
