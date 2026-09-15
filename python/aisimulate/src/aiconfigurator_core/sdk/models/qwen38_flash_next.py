# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-Flash-Next hybrid GDN/QSA/MoE text model."""

from __future__ import annotations

import math
from dataclasses import replace

import aiconfigurator_core.sdk.operations as ops
from aiconfigurator_core.sdk import common
from aiconfigurator_core.sdk.models.base import register_model
from aiconfigurator_core.sdk.models.qwen35 import Qwen35Model


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


def _next_prime(value: int) -> int:
    candidate = value + 1
    while not _is_prime(candidate):
        candidate += 1
    return candidate


@register_model("QWEN38_FLASH_NEXT")
class Qwen38FlashNextModel(Qwen35Model):
    """Text-only Qwen3.8-Flash-Next model for the pinned SGLang runtime."""

    def __init__(self, *args, **kwargs) -> None:
        # Qwen35Model receives extra_params inside its positional BaseModel
        # payload. Validate after construction starts but before its dynamic
        # graph builders are called by reading the same position as BaseModel.
        candidate = args[12] if len(args) > 12 else kwargs.get("extra_params")
        if not isinstance(candidate, common.Qwen38FlashNextConfig):
            raise TypeError("Qwen38FlashNextModel requires Qwen38FlashNextConfig extra_params")
        model_config = args[11] if len(args) > 11 else kwargs.get("model_config")
        placement = getattr(model_config, "qwen_ple_placement", None)
        if placement not in {"resident", "pinned", "file"}:
            raise ValueError(
                "Qwen3.8-Flash-Next requires qwen_ple_placement to be explicitly set to 'resident', 'pinned', or 'file'"
            )
        candidate = replace(candidate, ple_placement=placement)
        if len(args) > 12:
            args = (*args[:12], candidate, *args[13:])
        else:
            kwargs["extra_params"] = candidate
        if kwargs.get("backend_name") != common.BackendName.sglang.value:
            raise ValueError("Qwen3.8-Flash-Next is currently modeled only for the SGLang backend")
        super().__init__(*args, **kwargs)
        if self._nextn:
            raise ValueError("Qwen3.8-Flash-Next MTP is not modeled; nextn must be 0")
        if self.config.cp_size != 1:
            raise ValueError("Qwen3.8-Flash-Next context parallelism is not modeled; cp_size must be 1")

    @property
    def activation_hidden_size(self) -> int:
        return self.extra_params.hc_count * self._hidden_size

    @property
    def ple_host_weight_bytes(self) -> float:
        """Per-rank PLE table bytes outside device memory when offloaded."""
        return sum(float(getattr(op, "_host_weight_bytes", 0.0)) for op in self.context_ops)

    def _ple_padded_vocab_size(self) -> int:
        cfg: common.Qwen38FlashNextConfig = self.extra_params
        ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
        total = 0
        prime = cfg.ngram_vocab_size_base - 1
        for _ in range(ngram_heads):
            prime = _next_prime(prime)
            total += prime
        multiple = cfg.make_ngram_vocab_size_divisible_by
        return math.ceil(total / multiple) * multiple

    def _qsa_op(self, phase: str, count: float):
        cfg: common.Qwen38FlashNextConfig = self.extra_params
        graph_mode = "eager" if phase == "context" else "cuda_graph"
        overlap_mode = "serial" if phase == "context" else "auto"
        return ops.QwenQSAModule(
            f"{phase}_qsa_module",
            count,
            phase,
            self._hidden_size,
            self._num_heads,
            self._num_kv_heads,
            self._head_size,
            self.config.tp_size,
            cfg.indexer_n_heads,
            cfg.indexer_kv_heads,
            cfg.indexer_head_dim,
            cfg.indexer_budget,
            cfg.indexer_compress_ratio,
            self._projection_gemm_quant_mode,
            self.config.kvcache_quant_mode,
            graph_mode,
            overlap_mode,
        )

    def _hc_ops(self, phase: str) -> list:
        cfg: common.Qwen38FlashNextConfig = self.extra_params
        graph_mode = "eager" if phase == "context" else "cuda_graph"
        return [
            ops.QwenHCModule(
                f"{phase}_hc_mix",
                2 * self._num_layers + 1,
                "mix",
                self._hidden_size,
                cfg.hc_count,
                cfg.hc_lowrank,
                common.GEMMQuantMode.bfloat16,
                graph_mode,
            ),
            ops.QwenHCModule(
                f"{phase}_hc_combine",
                2 * self._num_layers,
                "combine",
                self._hidden_size,
                cfg.hc_count,
                cfg.hc_lowrank,
                common.GEMMQuantMode.bfloat16,
                graph_mode,
            ),
        ]

    def _ple_op(self, phase: str):
        cfg: common.Qwen38FlashNextConfig = self.extra_params
        graph_mode = "eager" if phase == "context" else "cuda_graph"
        prefetch_mode = "none" if cfg.ple_placement == "resident" else "overlap_previous_layer"
        return ops.QwenPLEModule(
            f"{phase}_ple_module",
            len(cfg.ple_layer_ids),
            phase,
            self.config.tp_size,
            self._hidden_size,
            cfg.ple_embed_dim,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            self._ple_padded_vocab_size(),
            cfg.ple_conv_kernel_size,
            cfg.ple_embedding_dtype,
            cfg.ple_placement,
            graph_mode,
            prefetch_mode,
        )

    @staticmethod
    def _without_replaced_qwen35_ops(op_list: list, phase: str) -> list:
        replaced = {
            f"{phase}_gdn_norm",
            f"{phase}_full_attn_norm",
            f"{phase}_qkv_gemm",
            f"{phase}_attention",
            f"{phase}_proj_gemm",
        }
        return [op for op in op_list if op._name not in replaced and not op._name.endswith("_ffn_norm")]

    def _build_context_ops(self) -> None:
        super()._build_context_ops()
        count = self.extra_params.layer_types.count("full_attention")
        retained = self._without_replaced_qwen35_ops(self.context_ops, "context")
        insertion = min(2, len(retained))
        modules = [self._ple_op("context"), *self._hc_ops("context"), self._qsa_op("context", count)]
        self.context_ops = retained[:insertion] + modules + retained[insertion:]

    def _build_generation_ops(self) -> None:
        super()._build_generation_ops()
        count = self.extra_params.layer_types.count("full_attention")
        retained = self._without_replaced_qwen35_ops(self.generation_ops, "generation")
        insertion = min(2, len(retained))
        modules = [self._ple_op("generation"), *self._hc_ops("generation"), self._qsa_op("generation", count)]
        self.generation_ops = retained[:insertion] + modules + retained[insertion:]

    def _qsa_kv_bytes_per_token(self) -> float:
        cfg: common.Qwen38FlashNextConfig = self.extra_params
        tp = self.config.tp_size
        qsa_layers = cfg.layer_types.count("full_attention")
        full_kv = 2 * math.ceil(self._num_kv_heads / tp) * self._head_size
        # Index keys are replicated BF16 even when the full KV uses another dtype.
        compressed_index_bytes = cfg.indexer_kv_heads * cfg.indexer_head_dim * 2 / cfg.indexer_compress_ratio
        return qsa_layers * (full_kv * self.config.kvcache_quant_mode.value.memory + compressed_index_bytes)

    def _qsa_state_bytes_per_request(self) -> int:
        """Pending BF16 keys per layer plus one shared three-axis int64 RoPE ring."""
        cfg: common.Qwen38FlashNextConfig = self.extra_params
        qsa_layers = cfg.layer_types.count("full_attention")
        return cfg.indexer_compress_ratio * (qsa_layers * cfg.indexer_kv_heads * cfg.indexer_head_dim * 2 + 3 * 8)

    def _ple_state_bytes_per_request(self) -> float:
        cfg: common.Qwen38FlashNextConfig = self.extra_params
        ngram_context = max(cfg.ngram_size - 1, 0) * 8
        conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        conv_state = len(cfg.ple_layer_ids) * cfg.hc_count * self._hidden_size * conv_state_len * 2
        return ngram_context + conv_state

    def get_kvcache_elements_per_token(self) -> int:
        bytes_per_element = self.config.kvcache_quant_mode.value.memory
        return math.ceil(self._qsa_kv_bytes_per_token() / bytes_per_element)

    def get_kvcache_bytes_per_sequence(self, seq_len: int) -> float:
        return (
            max(0, seq_len) * self._qsa_kv_bytes_per_token()
            + self._gdn_state_bytes_per_request()
            + self._ple_state_bytes_per_request()
            + self._qsa_state_bytes_per_request()
        )

    def get_kvcache_max_tokens(
        self,
        kv_budget_bytes: float,
        *,
        qwen_qsa_request_slots: int | None = None,
        qwen_qsa_page_size: int | None = None,
        qwen_mamba_state_slots: int | None = None,
    ) -> int:
        """Optionally budget physical QSA request slots and its padding page.

        Slots include reserved slot zero; page size is the runtime full-KV page
        size. Mamba state slots size both GDN and PLE pools independently of
        QSA request slots. Omission retains the one-slot state estimate.
        """
        fixed = (
            self._gdn_state_bytes_per_request()
            + self._ple_state_bytes_per_request()
            + self._qsa_state_bytes_per_request()
        )
        if qwen_mamba_state_slots is not None:
            if (
                isinstance(qwen_mamba_state_slots, bool)
                or not isinstance(qwen_mamba_state_slots, int)
                or not 1 <= qwen_mamba_state_slots <= 2**32 - 1
            ):
                raise ValueError("qwen_mamba_state_slots must be a positive u32 integer including the padding slot")
            fixed += (qwen_mamba_state_slots - 1) * (
                self._gdn_state_bytes_per_request() + self._ple_state_bytes_per_request()
            )
        per_token = self._qsa_kv_bytes_per_token()
        page = 1
        if qwen_qsa_request_slots is not None or qwen_qsa_page_size is not None:
            for name, value in (
                ("qwen_qsa_request_slots", qwen_qsa_request_slots),
                ("qwen_qsa_page_size", qwen_qsa_page_size),
            ):
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{name} must be a positive integer when sizing the QSA pool")
            page = qwen_qsa_page_size
            if page <= 1 or page % self.extra_params.indexer_compress_ratio:
                raise ValueError("qwen_qsa_page_size must be > 1 and divisible by the QSA compression ratio")
            fixed += (qwen_qsa_request_slots - 1) * self._qsa_state_bytes_per_request()
            # Full KV and compressed K both reserve one full-KV padding page.
            fixed += page * per_token
        if kv_budget_bytes <= fixed or per_token <= 0:
            return 0
        return int((kv_budget_bytes - fixed) // (page * per_token)) * page
