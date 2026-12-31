# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report which MXFP8 linear and MoE kernels vLLM selects for MiniMax-M3-MXFP8.

Loads the checkpoint's real config truncated to M3_LAYERS layers (default 4,
which includes MoE layers) with dummy weights, so it fits one GPU. vLLM logs
"Using <kernel> for MXFP8 GEMM" and "Using '<backend>' MxFp8 MoE backend."
"""

import json
import os
import shutil
import tempfile
from pathlib import Path


def main():
    from huggingface_hub import snapshot_download

    source = snapshot_download(
        "MiniMaxAI/MiniMax-M3-MXFP8",
        allow_patterns=["*.json", "*.py", "*.jinja", "*.txt", "*.model", "tokenizer*"],
    )
    with tempfile.TemporaryDirectory(prefix="m3mini_") as tmpdir:
        model = str(Path(tmpdir) / "model")
        shutil.copytree(
            source,
            model,
            ignore=shutil.ignore_patterns(
                "*.safetensors", "model.safetensors.index.json"
            ),
        )
        path = Path(model) / "config.json"
        config = json.loads(path.read_text())
        layers = int(os.environ.get("M3_LAYERS", "4"))
        text = config["text_config"]
        text["num_hidden_layers"] = layers
        text["moe_layer_freq"] = text["moe_layer_freq"][:layers]
        sparse = text["sparse_attention_config"]
        for key in ("sparse_disable_index_value", "sparse_attention_freq"):
            sparse[key] = sparse[key][:layers]
        path.write_text(json.dumps(config, indent=1))
        print("layers", layers, "moe_layer_freq", text["moe_layer_freq"], flush=True)

        from vllm import LLM, SamplingParams

        llm = LLM(
            model=model,
            load_format="dummy",
            trust_remote_code=True,
            enforce_eager=True,
            max_model_len=4096,
            block_size=128,
            gpu_memory_utilization=0.85,
            tensor_parallel_size=int(os.environ.get("TP", "1")),
            enable_expert_parallel=os.environ.get("EP", "0") == "1",
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        out = llm.generate(
            ["hello world"], SamplingParams(max_tokens=4, ignore_eos=True)
        )
        print("generated tokens:", len(out[0].outputs[0].token_ids), flush=True)


if __name__ == "__main__":
    main()
