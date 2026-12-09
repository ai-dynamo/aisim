# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a two-request GLM prefill control with the pinned vLLM CPU scheduler and KV cache managers."""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

VLLM_COMMIT = "4ba787ec9959e566d3b587a796dff07673324da5"
SCHEDULER_CACHE_SOURCES_SHA256 = "21aeea473d0c8e282ff90d4a0009743f734040b318e5a5df16d76f15ebc17bf9"


def snapshot_scheduler_sources(checkout, snapshot):
    v1 = checkout / "vllm/v1"
    sources = [
        *(checkout / "vllm/config").rglob("*.py"),
        *(v1 / "core").rglob("*.py"),
        *(v1 / name for name in ("kv_cache_interface.py", "outputs.py", "request.py")),
    ]
    digest = hashlib.sha256()
    pinned = {}
    for source in sorted(sources, key=lambda path: path.relative_to(checkout).as_posix()):
        relative = source.relative_to(checkout)
        name = ".".join(relative.with_suffix("").parts).removesuffix(".__init__")
        content = source.read_bytes()
        digest.update(relative.as_posix().encode() + b"\0" + hashlib.sha256(content).digest())
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        pinned[name] = target
    if digest.hexdigest() != SCHEDULER_CACHE_SOURCES_SHA256:
        raise ValueError(f"expected the vLLM config, scheduler and cache sources at {VLLM_COMMIT}")
    return pinned


def generate(checkout):
    sys.path.insert(0, str(checkout.resolve()))
    with TemporaryDirectory() as temp:
        snapshot = Path(temp).resolve()
        pinned = snapshot_scheduler_sources(checkout, snapshot)
        import vllm.v1

        if loaded := pinned.keys() & sys.modules.keys():
            raise ValueError(f"{min(loaded)} was imported from outside the verified vLLM snapshot")
        # The regular package supplies its other modules and compiled extensions from the checkout.
        vllm.__path__.insert(0, str(snapshot / "vllm"))
        vllm.v1.__path__.insert(0, str(snapshot / "vllm/v1"))
        try:
            return run_scheduler(pinned)
        finally:
            vllm.v1.__path__.pop(0)
            vllm.__path__.pop(0)


def run_scheduler(pinned):
    import torch
    from vllm.config import CacheConfig, DeviceConfig, SchedulerConfig, VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched import scheduler as upstream
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request
    from vllm.v1.structured_output import StructuredOutputManager

    block, budget, max_len = 2176, 8192, 131072
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        cache_config=CacheConfig(
            block_size=block, enable_prefix_caching=True, mamba_cache_mode="align", mamba_block_size=block
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=max_len,
            is_encoder_decoder=False,
            max_num_batched_tokens=budget,
            max_num_seqs=256,
            async_scheduling=False,
            long_prefill_token_threshold=0,
        ),
    )
    # Supply a text-only model configuration and two cache groups without loading the model weights.
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.model_config = SimpleNamespace(
        skip_tokenizer_init=True,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=max_len,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        multimodal_config=None,
        return_sampling_mask=False,
        is_moe=False,
        enable_trace_replay=False,
        attention_chunk_size=None,
    )
    register_all_kvcache_specs(config)
    attention = FullAttentionSpec(block_size=block, num_kv_heads=1, head_size=1, dtype=torch.float32)
    mamba = MambaSpec(
        block_size=block,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=16,
    )
    pool = KVCacheConfig(
        num_blocks=512,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["attention"], attention),
            KVCacheGroupSpec(["mamba"], mamba),
        ],
    )
    config.cache_config.num_gpu_blocks = pool.num_blocks
    scheduler = upstream.Scheduler(config, pool, StructuredOutputManager(config), block, hash_block_size=block)
    if not (scheduler.need_mamba_block_aligned_split and scheduler.mamba_has_prefill_checkpoint_blocks):
        raise ValueError("the control requires block-aligned Mamba prefill checkpoints")
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block, sha256)
    sampling = SamplingParams(max_tokens=1, ignore_eos=True)

    def schedule(name, lengths):
        requests = {}
        for i, length in enumerate(lengths):
            request = Request(
                request_id=f"{name}-{i}",
                prompt_token_ids=[i + 1] * length,
                sampling_params=sampling,
                pooling_params=None,
                block_hasher=hasher,
            )
            requests[request.request_id] = request
            scheduler.add_request(request)
        chunks, variances = [], []
        while scheduler.has_unfinished_requests():
            output = scheduler.schedule()
            ids = list(output.num_scheduled_tokens)
            if not ids or len(chunks) >= 10:
                raise ValueError(f"the {name} control failed to finish within ten scheduler forwards")
            step, tokens = [], []
            for rid in ids:
                request = requests[rid]
                end = request.num_computed_tokens
                width = output.num_scheduled_tokens[rid]
                step.append([end - width, width])
                # The model runner samples one token on each completed prompt.
                tokens.append([9] if end == request.num_prompt_tokens else [])
            chunks.append(step)
            variances.append(statistics.pvariance(requests[rid].num_prompt_tokens for rid in ids))
            scheduler.update_from_output(
                output,
                ModelRunnerOutput(
                    req_ids=ids,
                    req_id_to_index={rid: i for i, rid in enumerate(ids)},
                    sampled_token_ids=tokens,
                ),
            )
        return chunks, variances

    seeds, prompts = [4352, 4352], [4416, 4480]
    seed_chunks, _ = schedule("seed", seeds)
    # Force a cold retry after both seeds finished, so the observed read differs from the requested prefix.
    if not scheduler.reset_prefix_cache():
        raise ValueError("the scheduler failed to reset the seeded prefix cache")
    chunks, variances = schedule("prefill", prompts)
    if len(chunks) <= 1 or not any(len(step) > 1 for step in chunks):
        raise ValueError("the cold prefill control requires multiple forwards and a shared dispatch")
    for name, source in pinned.items():
        module = sys.modules.get(name)
        if module is not None and Path(module.__file__).resolve() != source:
            raise ValueError(f"{name} was imported from outside the verified vLLM snapshot")
    return {
        "vllm_scheduler_cache_commit": VLLM_COMMIT,
        "scheduler_sha256": hashlib.sha256(Path(upstream.__file__).read_bytes()).hexdigest(),
        "scheduler_cache_sources_sha256": SCHEDULER_CACHE_SOURCES_SHA256,
        "block_size": block,
        "token_budget": scheduler.max_num_scheduled_tokens,
        "prefix_cache_reset_after_seed": True,
        "scene": {"prompts": prompts, "seeds": seeds, "dispatch_chunks": chunks},
        "seed_chunks": seed_chunks,
        "prefill_length_variances": variances,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(generate(args.vllm_checkout), indent=2) + "\n")
