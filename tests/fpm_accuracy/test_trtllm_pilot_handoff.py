# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.fpm_self_service.trtllm_pilot import smoke
from scripts.fpm_self_service.trtllm_pilot.check_handoff import check


class HandoffTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client, self.prefill, self.decode = [
            self.root / name for name in ("client", "prefill", "decode")
        ]
        self.client.write_text(
            json.dumps(
                {
                    "name": "multi_chunk",
                    "id": "cmpl-user-uuid",
                    "finish_reason": "length",
                    "prompt_tokens": 3072,
                    "max_tokens": 16,
                    "usage": {"prompt_tokens": 3072, "completion_tokens": 16},
                }
            )
            + "\n"
        )
        for role, local_id in [(self.prefill, 11), (self.decode, 22)]:
            role.write_text(
                f"[INFO] Engine ID map: request_id=user-uuid trtllm_client_id={local_id} disagg_request_id=123\n"
            )

    def receipts(self, transfer, ranks):
        for rank in ranks:
            (self.root / f"worker_{rank}_gen_transfer_summary.csv").write_text(
                f"RequestID,kv_cache_size\n{transfer},65536\n"
            )

    def run_check(self):
        return check(self.root, self.client, self.prefill, self.decode)

    def test_links_client_to_both_workers_and_all_ranks(self):
        self.receipts(123, range(4))
        evidence = self.run_check()
        self.assertEqual(evidence["prefill"]["trtllm_client_id"], "11")
        self.assertEqual(evidence["decode"]["trtllm_client_id"], "22")
        self.assertEqual(set(evidence["matched_transfer"]["ranks"]), set(range(4)))
        self.assertEqual(evidence["matched_transfer"]["ranks"][3]["line"], 2)

    def test_unrelated_transfer_cannot_qualify(self):
        self.receipts(999, range(4))
        with self.assertRaisesRegex(
            ValueError, "No decode receipts for completed request"
        ):
            self.run_check()

    def test_distinct_worker_mappings_cannot_qualify(self):
        self.receipts(123, range(4))
        self.decode.write_text(
            self.decode.read_text().replace(
                "disagg_request_id=123", "disagg_request_id=999"
            )
        )
        with self.assertRaisesRegex(ValueError, "mappings disagree"):
            self.run_check()

    def test_requires_all_tp_ranks(self):
        self.receipts(123, range(3))
        with self.assertRaisesRegex(ValueError, "receipts from ranks"):
            self.run_check()

    def test_smoke_receipt_matches_handoff_input(self):
        def completion(url, payload):
            self.assertEqual(url, "http://localhost/v1/completions")
            self.assertEqual(payload["model"], smoke.MODEL)
            self.assertTrue(payload["ignore_eos"])
            return {
                "id": "cmpl-user-uuid",
                "choices": [{"finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": len(payload["prompt"]),
                    "completion_tokens": payload["max_tokens"],
                },
            }

        with patch.object(smoke, "request_json", completion):
            row = smoke.complete("http://localhost", "multi_chunk", 3, 3072)
        self.client.write_text(json.dumps(row) + "\n")
        self.receipts(123, range(4))
        self.assertEqual(self.run_check()["client"]["receipt"], row)


if __name__ == "__main__":
    unittest.main()
