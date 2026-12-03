# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The long-context smoke client and the prefix-reuse check that reads its receipt."""

import gzip
import hashlib
import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.fpm_self_service.trtllm_pilot import check_reuse, smoke_long_context
from scripts.fpm_self_service.trtllm_pilot.check_handoff import multi_chunk_receipt


class FakeFrontend(BaseHTTPRequestHandler):
    fail_on = None
    cut_short_on = None
    error_cut_short_on = None
    stream_ending = "done"
    served = smoke_long_context.MODEL

    def log_message(self, *args):
        pass

    def _json(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._json({"data": [{"id": self.served}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["model"] == self.served
        if self.path == "/v1/completions":
            prompt = body["prompt"]
            if self.fail_on == len(prompt):
                return self._json({"error": "too long"}, status=400)
            if self.cut_short_on == len(prompt):
                # Declare more bytes than are sent, then close the connection.
                self.send_response(200)
                self.send_header("Content-Length", "1000")
                self.end_headers()
                self.wfile.write(b'{"id": "cmpl-cut"')
                return None
            if self.error_cut_short_on == len(prompt):
                # An error status whose chunked body ends inside its first chunk.
                self.send_response(500)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"10\r\nabc")
                return None
            assert body["ignore_eos"] is True and body["stream"] is False
            digest = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            usage = {
                "prompt_tokens": len(prompt),
                "completion_tokens": body["max_tokens"],
                "prompt_tokens_details": {"cached_tokens": 0},
            }
            choices = [{"finish_reason": "length", "text": digest}]
            return self._json({"id": "cmpl-" + digest[:12], "choices": choices, "usage": usage})
        assert self.path == "/v1/chat/completions" and body["stream"] is True
        assert body["stream_options"] == {"include_usage": True} and body["ignore_eos"] is True
        chunks = [
            {"id": "chatcmpl-1", "choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
            {"id": "chatcmpl-1", "choices": [{"delta": {"content": "1 2"}, "finish_reason": None}]},
            {"id": "chatcmpl-1", "choices": [{"delta": {}, "finish_reason": "length"}]},
            {
                "id": "chatcmpl-1",
                "choices": [],
                "usage": {"prompt_tokens": 21, "completion_tokens": body["max_tokens"]},
            },
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        if self.stream_ending == "eof":
            return
        if self.stream_ending == "error_payload":
            self.wfile.write(b'data: {"error": {"message": "late stream failure"}}\n\n')
        elif self.stream_ending == "error_event":
            self.wfile.write(b'event: error\ndata: {"message": "late stream failure"}\n\n')
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def frontend(monkeypatch):
    # The client must reach a local frontend even where a proxy is set for outside traffic.
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    FakeFrontend.fail_on = FakeFrontend.cut_short_on = FakeFrontend.error_cut_short_on = None
    FakeFrontend.served = smoke_long_context.MODEL
    FakeFrontend.stream_ending = "done"
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeFrontend)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


SMALL = ["--budget", "64", "--long-tokens", "1000", "--near-max-tokens", "2500", "--burst", "12", "--wait-seconds", "5"]


def test_pilot_requests_cover_long_context_reuse_and_a_wide_burst(tmp_path, frontend):
    receipt = tmp_path / "client.jsonl"
    smoke_long_context.main(["--base-url", frontend, "--output", str(receipt), "--mode", "pilot", *SMALL])
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    by_name = {row["name"]: row for row in rows}
    first = ["warmup", "chat_stream_1", "chat_stream_2", "multi_chunk", "long_cold", "long_repeat", "long_extend"]
    assert [row["name"] for row in rows[:8]] == [*first, "near_max"]
    assert rows[-1]["name"] == "after_idle" and sum(row["name"].startswith("burst_") for row in rows) == 12
    assert not any("error" in row for row in rows)
    assert by_name["multi_chunk"]["prompt_tokens"] == 3 * 64
    assert by_name["long_repeat"]["prompt_sha256"] == by_name["long_cold"]["prompt_sha256"]
    assert by_name["long_extend"]["prompt_tokens"] == 1000 + 32 and by_name["near_max"]["prompt_tokens"] == 2500
    # The extension starts with the long prompt, so it can reuse that prefix.
    long_prompt = smoke_long_context.token_ids(4, 1000)
    assert long_prompt == (smoke_long_context.token_ids(4, 1000) + smoke_long_context.token_ids(5, 32))[:1000]
    assert by_name["chat_stream_1"]["usage"]["completion_tokens"] == 16
    assert by_name["chat_stream_1"]["stream_chunks"] == 4
    assert len({row["prompt_sha256"] for row in rows if row["name"].startswith("burst_")}) == 12


def test_window_requests_are_short_and_keep_the_transfer_probe(tmp_path, frontend):
    receipt = tmp_path / "smoke.jsonl"
    smoke_long_context.main(["--base-url", frontend, "--output", str(receipt), "--mode", "window", *SMALL])
    names = [json.loads(line)["name"] for line in receipt.read_text().splitlines()]
    assert names == ["warmup", "chat_stream_1", "chat_stream_2", "multi_chunk"]


@pytest.mark.parametrize("ending", ["eof", "error_payload", "error_event"])
def test_stream_failure_after_valid_usage_stops_the_pilot(tmp_path, frontend, ending):
    FakeFrontend.stream_ending = ending
    receipt = tmp_path / "client.jsonl"
    detail = r"Stream ended before data: \[DONE\]" if ending == "eof" else "Streamed error: .*late stream failure"
    with pytest.raises(RuntimeError, match=f"chat_stream_1: ValueError: {detail}"):
        smoke_long_context.main(["--base-url", frontend, "--output", str(receipt), "--mode", "window", *SMALL])
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    assert [row["name"] for row in rows] == ["warmup", "chat_stream_1"]
    assert "error" not in rows[0] and "error" in rows[1]


def test_transfer_check_accepts_the_multi_chunk_request(tmp_path, frontend):
    receipt = tmp_path / "client.jsonl"
    options = ["--mode", "window", "--budget", "4096", "--wait-seconds", "5"]
    smoke_long_context.main(["--base-url", frontend, "--output", str(receipt), *options])
    # check_handoff.py correlates this request with the decode ranks' transfer receipts.
    found = multi_chunk_receipt(receipt)["receipt"]
    assert found["prompt_tokens"] == 3 * 4096 and found["id"].startswith("cmpl-")


def test_first_failed_request_stops_the_run_and_stays_in_the_receipt(tmp_path, frontend):
    FakeFrontend.fail_on = 1000
    receipt = tmp_path / "client.jsonl"
    with pytest.raises(RuntimeError, match="long_cold: HTTP 400"):
        smoke_long_context.main(["--base-url", frontend, "--output", str(receipt), "--mode", "pilot", *SMALL])
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    assert rows[-1]["name"] == "long_cold" and "error" in rows[-1]


def test_a_reply_cut_short_is_recorded_as_that_requests_failure(tmp_path, frontend):
    FakeFrontend.cut_short_on = 1000
    receipt = tmp_path / "client.jsonl"
    with pytest.raises(RuntimeError, match="long_cold: IncompleteRead"):
        smoke_long_context.main(["--base-url", frontend, "--output", str(receipt), "--mode", "pilot", *SMALL])
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    assert [row["name"] for row in rows][-2:] == ["multi_chunk", "long_cold"] and "error" in rows[-1]


def test_an_error_reply_cut_short_is_recorded_as_that_requests_failure(tmp_path, frontend):
    FakeFrontend.error_cut_short_on = 1000
    receipt = tmp_path / "client.jsonl"
    with pytest.raises(RuntimeError, match="long_cold: HTTP 500: body not readable"):
        smoke_long_context.main(["--base-url", frontend, "--output", str(receipt), "--mode", "pilot", *SMALL])
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    assert [row["name"] for row in rows][-2:] == ["multi_chunk", "long_cold"] and "error" in rows[-1]


def test_the_client_ignores_a_proxy_set_before_it_starts(frontend):
    # The opener is built when the module loads, so load it again with the fixture's proxy settings in place.
    reloaded = importlib.reload(smoke_long_context)
    reloaded.wait_for_model(frontend, reloaded.MODEL, 2)


def test_the_client_waits_for_and_requests_the_named_model(tmp_path, frontend):
    FakeFrontend.served = "example/another-model"
    # The pilot plan sends every kind of request, the burst included. SMALL keeps the readiness wait short.
    options = ["--base-url", frontend, "--mode", "pilot", *SMALL]
    smoke_long_context.main([*options, "--output", str(tmp_path / "named.jsonl"), "--model", FakeFrontend.served])
    assert len((tmp_path / "named.jsonl").read_text().splitlines()) == 9 + 12
    with pytest.raises(RuntimeError, match="DeepSeek-V4.1-Flash did not register"):
        smoke_long_context.main([*options, "--output", str(tmp_path / "default.jsonl"), "--wait-seconds", "1"])


def fpm_row(counter, prefill=0, new=0, prior=0, decode=0):
    scheduled = {
        "num_prefill_requests": prefill,
        "sum_prefill_tokens": new,
        "sum_prefill_kv_tokens": prior,
        "num_decode_requests": decode,
        "sum_decode_kv_tokens": 0,
    }
    fpm = {"worker_id": "p", "dp_rank": 0, "counter_id": counter, "wall_time": 0.01, "scheduled_requests": scheduled}
    source = {"namespace": "n", "component": "backend", "producer_id": "p"}
    return {"event": {"schema": "dynamo.fpm.trace.v1", "capture_mode": "full", "source": source, "fpm": fpm}}


def reuse_case(tmp_path, reuse):
    long_tokens, budget, block = 100000, 4096, 128
    client = tmp_path / "client.jsonl"
    requests = [
        ("warmup", 128, "a"),
        ("long_cold", long_tokens, "L"),
        ("long_repeat", long_tokens, "L"),
        ("long_extend", long_tokens + 2048, "E"),
    ]
    client.write_text(
        "".join(
            json.dumps(
                {"name": name, "prompt_tokens": count, "prompt_sha256": digest, "usage": {"prompt_tokens": count}}
            )
            + "\n"
            for name, count, digest in requests
        )
    )
    rows, counter = [fpm_row(0)], 1

    def prefill(total, cached=0):
        nonlocal counter
        done = cached
        while done < total:
            step = min(budget, total - done)
            rows.append(fpm_row(counter, prefill=1, new=step, prior=done))
            rows.append(fpm_row(counter + 1, decode=1))
            counter += 2
            done += step

    kept = (long_tokens // block) * block if reuse else 0
    prefill(128)
    prefill(long_tokens)
    prefill(long_tokens, kept)
    prefill(long_tokens + 2048, kept)
    segment = tmp_path / "fpm.p.000000.jsonl.gz"
    with gzip.open(segment, "wt") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    return client, [segment]


def test_reuse_on_is_confirmed_from_skipped_tokens_and_the_context_counter(tmp_path):
    client, segments = reuse_case(tmp_path, reuse=True)
    report = check_reuse.summarize(client, segments, "on")
    assert report["prefill_tokens_skipped"] == 2 * 99968
    assert [hit["existing_context_tokens"] for hit in report["passes_reporting_the_cached_prefix"]] == [99968, 99968]
    assert [hit["new_tokens"] for hit in report["passes_reporting_the_cached_prefix"]] == [32, 2080]
    with pytest.raises(ValueError, match="Reuse is off"):
        check_reuse.summarize(client, segments, "off")


def test_reuse_off_requires_every_prompt_token_to_be_computed(tmp_path):
    client, segments = reuse_case(tmp_path, reuse=False)
    report = check_reuse.summarize(client, segments, "off")
    assert report["prefill_tokens_skipped"] == 0 and not report["passes_reporting_the_cached_prefix"]
    with pytest.raises(ValueError, match="Reuse is on but the worker skipped 0"):
        check_reuse.summarize(client, segments, "on")


def test_reuse_check_rejects_a_long_prompt_that_a_cold_chunk_could_imitate(tmp_path):
    client, segments = reuse_case(tmp_path, reuse=True)
    assert check_reuse.summarize(client, segments, "on", budget=4096)["prefill_tokens_skipped"] == 2 * 99968
    # 100,000 is a multiple of 10,000, so a prompt that reused nothing would also report 100,000 tokens of context.
    with pytest.raises(ValueError, match="multiple of the 10000-token prefill budget"):
        check_reuse.summarize(client, segments, "on", budget=10000)
    # The range a reused prompt reports starts two blocks below it, at 99,744 tokens. 12 x 8,312 is 99,744.
    with pytest.raises(ValueError, match="multiple of the 8312-token prefill budget"):
        check_reuse.summarize(client, segments, "on", budget=8312)
    # 7 x 14,249 is 99,743, one token below the range.
    assert check_reuse.summarize(client, segments, "on", budget=14249)["prefill_tokens_skipped"] == 2 * 99968


def test_reuse_check_rejects_a_burst_prompt_as_long_as_the_long_prompt(tmp_path):
    client, segments = reuse_case(tmp_path, reuse=True)
    receipt = client.read_text()

    def with_burst(tokens):
        row = {"name": "burst_7", "prompt_tokens": tokens, "prompt_sha256": "B", "usage": {"prompt_tokens": tokens}}
        client.write_text(receipt + json.dumps(row) + "\n")

    # Burst prompts share passes, so a cold one can report any amount of context below its own length.
    with_burst(99744)
    check_reuse.summarize(client, segments, "on")
    with_burst(99745)
    with pytest.raises(ValueError, match="A burst prompt has 99745 tokens"):
        check_reuse.summarize(client, segments, "on")


def test_reuse_check_command_line_passes_the_budget(tmp_path, capsys):
    client, segments = reuse_case(tmp_path, reuse=True)
    options = ["--client", str(client), "--reuse", "on", *map(str, segments)]
    check_reuse.main([*options, "--budget", "4096"])
    assert json.loads(capsys.readouterr().out)["prefill_tokens_skipped"] == 2 * 99968
    with pytest.raises(ValueError, match="multiple of the 10000-token prefill budget"):
        check_reuse.main([*options, "--budget", "10000"])


def test_reuse_check_needs_a_complete_pilot_receipt(tmp_path):
    client, segments = reuse_case(tmp_path, reuse=True)
    client.write_text(client.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="no long_cold"):
        check_reuse.summarize(client, segments, "on")
