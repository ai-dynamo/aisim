# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the CPU reductions from AISim's pinned DeepSeek replay recipes."""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def download(url, path, sha256=None):
    if not path.exists():
        payload = urllib.request.urlopen(url, timeout=90).read()
        if sha256 and hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError(f"Archive digest differs for {path}")
        path.write_bytes(payload)
    if sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Cached archive digest differs for {path}")
    return path


def reduce_profile(gpu, root):
    recipe = (
        REPO / f"python/aisim/collector/fpm_forward/recipes/dsv41_{gpu}_tp4_full.json"
    )
    pin = json.loads(recipe.read_text())
    manifest = json.loads(
        (
            REPO
            / "python/aisim/src/aisim_core/systems/profiles/dsv41_fpm/four_gpu_hf_dataset.json"
        ).read_text()
    )
    base = f"https://huggingface.co/datasets/{manifest['repo_id']}/resolve/{manifest['revision']}/"
    path = manifest["profiles"][gpu + "-tp4-full"]["files"][0]["path"]
    provenance = base + path.rsplit("/", 1)[0] + "/provenance/"
    url = f"https://huggingface.co/datasets/{pin['repo_id']}/resolve/{pin['revision']}/{pin['filename']}"
    archive = download(url, root / (gpu + "-source.tar.gz"), pin["sha256"])
    src = root / (gpu + "-src")
    with tarfile.open(archive) as bundle:
        if not all(member.isfile() for member in bundle):
            raise ValueError("Expected a regular-file source bundle")
        bundle.extractall(src, filter="data")

    files = {
        "gb200": {
            "raw-archive": "gb200-tp4-full-raw.tar.gz",
            "prepared-archive": "gb200-tp4-full-prepared.tar.gz",
        },
        "b200": {
            "raw-archive": "original/raw-evidence.tar.gz",
            "terminal": "original/job-exit.json",
        },
        "h200": {
            "formal-raw": "original/formal/raw-evidence.tar.gz",
            "formal-prepared": "original/formal/prepared-source.tar.gz",
            "qualification-raw": "original/qualification/raw-evidence.tar.gz",
            "qualification-prepared": "original/qualification/prepared-source.tar.gz",
            "terminal": "original/job-exit.json",
        },
    }
    work = root / (gpu + "-verified")
    options = []
    for flag, relative in files[gpu].items():
        local = download(
            provenance + relative, root / (gpu + "-" + relative.replace("/", "-"))
        )
        options.extend(["--" + flag, local])
    # Each upstream recipe verifies its input evidence and the regenerated table.
    subprocess.run(
        [
            sys.executable,
            "-B",
            src / "entrypoint.py",
            "reduce",
            *options,
            "--work",
            work,
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", choices=["gb200", "h200", "b200"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reduce_profile(args.gpu, args.output.resolve())
