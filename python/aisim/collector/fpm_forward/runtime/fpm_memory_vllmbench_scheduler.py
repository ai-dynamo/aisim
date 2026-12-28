# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe the scheduler of AISim's vLLM launcher after normal initialization.

The counterpart of fpm_memory_scheduler.py for a cell of the launcher, in an image without Dynamo. The worker
observers of fpm_memory_worker.py subclass vLLM's own worker and serve both producers.

The name of each class holds ``VllmBenchScheduler``: the launcher keeps a ``--scheduler-cls`` that names its
scheduler and refuses any other (vllmbench_launcher.py, ``_apply_benchmark_engine_args``).
"""

from fpm_memory_observer import observe, observe_cpu
from vllmbench_scheduler import VllmBenchScheduler


class FpmExecutionVllmBenchScheduler(VllmBenchScheduler):
    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        observe_cpu("scheduler", dp_rank=self._fpm_dp_rank)


class FpmResourceVllmBenchScheduler(FpmExecutionVllmBenchScheduler):
    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        observe("scheduler", self, dp_rank=self._fpm_dp_rank, cache_config=kv_cache_config)
