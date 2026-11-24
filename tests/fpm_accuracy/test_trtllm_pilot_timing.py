# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from scripts.fpm_self_service.trtllm_pilot import probe_worker
from scripts.fpm_self_service.trtllm_pilot.check_pilot_timing import FIELDS, verify


class PilotTimingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.raw = Path(self.temp.name) / "engine.jsonl"
        self.trace = Path(self.temp.name) / "trace.jsonl.gz"
        self.stats, self.rows = [], []
        for index, shape in enumerate(
            [(1, 0, 2048, 0, 0), (1, 0, 1024, 2048, 0), (0, 1, 0, 0, 3072)]
        ):
            self.stats.append(
                {
                    "iter": 20 + index,
                    "schedulerMode": "non_overlap",
                    "gpuForwardTimeMS": 2.5,
                    "iterLatencyMS": 5.0,
                    "inflightBatchingStats": dict(zip((f for f, _ in FIELDS), shape)),
                }
            )
            self.rows.append(
                {
                    "event": {
                        "schema": "dynamo.fpm.trace.v1",
                        "capture_mode": "full",
                        "source": {
                            "namespace": "test",
                            "component": "worker",
                            "producer_id": "1",
                        },
                        "fpm": {
                            "worker_id": "1",
                            "dp_rank": 0,
                            "counter_id": 3 + 2 * index,
                            "scheduled_requests": dict(
                                zip((f for _, f in FIELDS), shape)
                            ),
                            "wall_time": 0.0025,
                        },
                    }
                }
            )

    def check(self, role):
        self.raw.write_text("".join(json.dumps(row) + "\n" for row in self.stats))
        with gzip.open(self.trace, "wt") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in self.rows)
        return verify(self.raw, [self.trace], role)

    def test_role_work_and_scheduler(self):
        self.assertEqual(
            self.check("aggregated")["matched_prefill_with_prior_context"], 1
        )
        # Decode workers may also run prefill admission. Role labels describe
        # deployment, while the capture records the pass type independently.
        self.assertEqual(self.check("decode")["matched_decode"], 1)
        self.stats.pop()
        self.rows.pop()
        self.assertEqual(self.check("prefill")["matched_prefill"], 2)
        with self.assertRaisesRegex(ValueError, "No measured decode"):
            self.check("aggregated")
        self.stats.pop()
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "continued prefill"):
            self.check("prefill")
        self.stats[0]["schedulerMode"] = "overlap"
        with self.assertRaisesRegex(ValueError, "serial scheduler"):
            self.check("prefill")

    def test_distinguish_raw_and_native_sequences(self):
        self.stats[1]["iter"] = self.stats[0]["iter"]
        with self.assertRaisesRegex(ValueError, "increasing measured engine"):
            self.check("aggregated")
        self.stats[1]["iter"] += 1
        self.rows[1]["event"]["fpm"]["counter_id"] = self.rows[0]["event"]["fpm"][
            "counter_id"
        ]
        with self.assertRaisesRegex(ValueError, "increasing native FPM"):
            self.check("aggregated")

    def test_worker_tap_preserves_the_single_stats_reader(self):
        stats = self.stats[0] | {"unrelated": "keep on worker"}
        observed = []

        class BaseLLM:
            async def get_stats_async(self, timeout):
                observed.append(timeout)
                yield stats

        get_stats = BaseLLM.get_stats_async
        module = ModuleType("tensorrt_llm.llmapi.llm")
        module.BaseLLM = BaseLLM

        async def drain():
            self.assertEqual(
                [row async for row in BaseLLM().get_stats_async(timeout=1)], [stats]
            )

        def run_worker(name, run_name, alter_sys):
            self.assertEqual(
                (name, run_name, alter_sys), ("dynamo.trtllm", "__main__", True)
            )
            self.assertEqual(probe_worker.sys.argv[1:], ["--model", "test-model"])
            asyncio.run(drain())
            raise RuntimeError("worker stopped")

        with (
            patch.dict(
                probe_worker.os.environ, DYN_TRTLLM_FPM_TIMING_SOURCE="gpuForwardTimeMS"
            ),
            patch.dict(probe_worker.sys.modules, {module.__name__: module}),
            patch.object(
                probe_worker.sys,
                "argv",
                ["probe_worker.py", str(self.raw), "--model", "test-model"],
            ),
            patch.object(probe_worker.runpy, "run_module", run_worker),
            self.assertRaisesRegex(RuntimeError, "worker stopped"),
        ):
            probe_worker.main()
        self.assertEqual(observed, [1])
        self.assertIs(BaseLLM.get_stats_async, get_stats)
        self.assertEqual(json.loads(self.raw.read_text()), self.stats[0])


if __name__ == "__main__":
    unittest.main()
