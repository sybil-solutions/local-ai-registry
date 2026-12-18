"""Small deterministic streams. No GPUs, credentials or outside connections."""
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import evidence
import lab
import sweep


def sample(tag):
    return dict(tag=tag, start_ns=0, first_ns=10_000_000, last_ns=110_000_000, end_ns=200_000_000,
                completion_tokens=11, prompt_tokens=4, finish="stop")


def encode(obj):
    return (json.dumps(obj) + "\n").encode()


def setup_run():
    launch = dict(ctx=100, seqs=2, cards=1, config=None)
    recipe = dict(card="test", model="demo", engine="vllm@test", weights="example", set={})
    proof = dict(at="2026-01-02", gpu="fixture", on="owner", gates=" ".join(lab.GATES), tps=100,
                 served="demo", prefill=80, launch_sha256=lab.launch_hash(launch))
    ev = dict(ok=dict.fromkeys(lab.GATES, True), chat=dict(finish="stop", content="ok"),
              reasoning=dict(thinking_chars=10, content="130"),
              tools=dict(call=[dict(function=dict(name="get_weather", arguments='{"city":"Paris"}'))],
                         code="example", reply="example"),
              context=dict(prompt_tokens=80, content="58213", seconds=1), prefill=dict(value=80),
              speed=dict(tokens_in_window=100, tokens_total=100, window_s=1, counted="tokenizer"))
    gates = encode(dict(recipe=recipe, where=dict(on="owner", gpu="fixture"), passed=True,
                        proof=proof, evidence=ev, launch_config_sha256=None))
    proof["log"] = "sha256:" + evidence.sha(gates[:-1])[:16]
    recipe["proof"] = [proof]
    with patch("sweep.stream", side_effect=lambda url, model, tag, epoch, timeout: sample(tag)), redirect_stdout(io.StringIO()):
        trace = dict(schema=sweep.SUITE, at="2026-01-02T10:00:00+00:00", card="test", cards=1, machines=1,
                     model="demo", served="demo", launch_sha256=proof["launch_sha256"], proof_log=proof["log"],
                     seqs=2, waves=3, limit=8, prompt=sweep.PROMPT, counts="usage.completion_tokens",
                     **sweep.run("http://fixture", "demo", 2, 3, 8))
    return recipe, launch, gates, trace


class SweepTest(unittest.TestCase):
    def test_running_endpoint_to_verified_attempt(self):
        recipe, launch, gates, _ = setup_run()
        barrier = threading.Barrier(2, timeout=5)
        paired = {sweep.tag_for(f"2/{wave}", i) for wave in range(3) for i in range(2)}
        seen = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(encode({"data": [{"id": "demo", "max_model_len": 100}]}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                tag = body["messages"][0]["content"][1:13]
                seen.append(tag)
                if tag in paired:
                    barrier.wait()
                self.send_response(200)
                self.end_headers()
                for event in (dict(choices=[dict(delta=dict(content="a"))]),
                              dict(choices=[dict(delta=dict(content="b"), finish_reason="stop")]),
                              dict(choices=[], usage=dict(prompt_tokens=30, completion_tokens=5))):
                    self.wfile.write(b"data: " + encode(event))
                self.wfile.write(b"data: [DONE]\n")

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            root = Path(tmp)
            path = root / "recipe.json"
            path.write_bytes(encode(recipe))
            argv = ["sweep.py", "--recipe", str(path), "--endpoint", f"http://127.0.0.1:{server.server_port}", "--timeout", "1200"]
            try:
                with (patch.multiple(lab, ROOT=root, RUNS=root / "runs", render=lambda r: launch),
                      patch("sys.argv", argv), redirect_stdout(io.StringIO())):
                    self.assertEqual(sweep.main(), 0)
            finally:
                server.shutdown()
                worker.join()
            self.assertEqual(len(set(seen)), 10)  # warm-up + 3 singles + 3 pairs
            trace, = (root / "runs").glob("*.sweep.json")
            raw = trace.read_bytes()
            self.assertNotIn(b"127.0.0.1", raw)
            self.assertEqual(json.loads(raw)["timeout_s"], 1200)
            self.assertEqual(evidence.validate(recipe, launch, gates, raw)["waves"], 3)

    def test_usage_trailer_counts_tokens_and_truncated_streams_fail_closed(self):
        chunks = [dict(choices=[dict(delta=dict(reasoning="first"))]),
                  dict(choices=[dict(delta=dict(content="second"), finish_reason="stop")]),
                  dict(choices=[], usage=dict(prompt_tokens=4, completion_tokens=11))]
        stream = [b"data: " + encode(row) for row in chunks] + [b"data: [DONE]\n"]
        def read(lines):
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"".join(lines))):
                return sweep.stream("http://fixture", "demo", "one", 0)
        result = read(stream)
        self.assertEqual(result["completion_tokens"], 11)
        self.assertNotIn("second", json.dumps(result))
        for bad in (stream[:-1], stream[:2] + stream[-1:], stream[:1] + stream[2:],
                    [stream[0], stream[1].replace(b"stop", b"length"), *stream[2:]]):
            with self.assertRaises(ValueError):
                read(bad)

    def test_wall_includes_queue_and_trailer_and_decode_excludes_each_first_token(self):
        self.assertEqual(sweep.metrics([sample("a"), sample("b")]),
                         dict(decode_tps=200, wall_tps=110, ttft_ms=10))

    def test_slow_streams_use_the_selected_deadline_even_while_receiving_events(self):
        body = b'data: {"choices":[{"delta":{"reasoning":"a"}}]}\n' * 2
        with (patch("urllib.request.urlopen", return_value=io.BytesIO(body)) as request,
              patch("time.monotonic_ns", side_effect=[0, 0, 0, 201 * 10**9]),
              self.assertRaisesRegex(TimeoutError, "200 seconds")):
            sweep.stream("http://fixture", "demo", "one", 0, timeout=200)
        self.assertEqual(request.call_args.kwargs["timeout"], 200)

    def test_failure_retains_request_without_recording_endpoint_or_extra_levels(self):
        def run(url, model, tag, epoch, timeout):
            self.assertEqual(timeout, 1200)
            if tag == sweep.tag_for("2/0", 0):
                raise OSError("private address")
            return sample(tag)
        with patch("sweep.stream", side_effect=run), redirect_stdout(io.StringIO()):
            result = sweep.run("http://fixture", "demo", 8, 3, 8, timeout=1200)
        self.assertFalse(result["complete"])
        self.assertTrue(result["rows"][1]["failed"])
        self.assertNotIn("median", result["rows"][1])
        self.assertEqual(result["rows"][2]["skipped"], "prior failure")
        self.assertNotIn("private", json.dumps(result))

    def test_attach_roundtrip_and_file_integrity(self):
        recipe, launch, gates, trace = setup_run()
        raw = encode(trace)
        result = evidence.validate(recipe, launch, gates, raw)
        self.assertEqual([x["concurrency"] for x in result["levels"]], [1, 2])
        self.assertEqual(trace["rows"][2]["skipped"], "capacity")
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            recipe_path = root / "recipe.json"
            recipe_path.write_bytes(encode(recipe))
            with patch.multiple(lab, ROOT=root, REG=root):
                evidence.attach(recipe_path, recipe, raw, gates)
                attached = json.loads(recipe_path.read_bytes())
                self.assertEqual(evidence.summary(attached, launch), result)
                gate, record = evidence.paths(attached["proof"][0])
                record.write_bytes(raw + b"\n")
                with self.assertRaisesRegex(ValueError, "digest"):
                    evidence.summary(attached, launch)
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    evidence.attach(recipe_path, recipe, raw, gates)
                self.assertEqual(gate.read_bytes(), gates)
                self.assertEqual(record.read_bytes(), raw + b"\n")

    def test_incomplete_or_inconsistent_results_cannot_be_published(self):
        for mutate in [
            lambda t: t.update(complete=False), lambda t: t.update(waves=2),
            lambda t: t.update(timeout_s=False), lambda t: t.update(timeout_s=0),
            lambda t: t.update(timeout_s=sweep.MAX_TIMEOUT + 1),
            lambda t: t.update(seqs=8), lambda t: t.update(cards=2),
            lambda t: t.update(launch_sha256="b" * 64), lambda t: t.update(proof_log="sha256:" + "f" * 16),
            lambda t: t.update(limit=1), lambda t: t["rows"].pop(),
            lambda t: t["rows"][2].update(skipped="prior failure"),
            lambda t: t["rows"][0]["median"].update(decode_tps=999),
            lambda t: t["rows"][1]["waves"][0]["requests"].pop(),
            lambda t: t["rows"][1]["waves"][0]["requests"][1].update(tag="different"),
            lambda t: t["rows"][0]["waves"][0]["requests"][0].update(completion_tokens=True),
            lambda t: t["rows"][0]["waves"][0]["requests"][0].update(first_ns=-1),
            lambda t: t["warmup"]["requests"][0].update(finish="length"),
            lambda t: t["rows"][1]["waves"][0]["requests"][0].update(completion_tokens=12),
            lambda t: t["rows"][1]["waves"][0]["requests"][0].update(start_ns=120_000_000, first_ns=130_000_000,
                                                                     last_ns=230_000_000, end_ns=300_000_000),
        ]:
            with self.subTest(line=mutate.__code__.co_firstlineno):
                recipe, launch, gates, trace = setup_run()
                mutate(trace)
                with self.assertRaises(ValueError):
                    evidence.validate(recipe, launch, gates, encode(trace))

    def test_run_must_match_latest_proof_and_retain_actual_gate_evidence(self):
        recipe, launch, gates, trace = setup_run()
        for change in (dict(proxy="other"), dict(legacy=True), dict(reported=True), dict(withdrawn=True),
                       dict(failed=True), dict(tps=0), dict(gates="load chat"), dict(served="different")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                altered = {**recipe, "proof": [{**recipe["proof"][0], **change}]}
                evidence.validate(altered, launch, gates, encode(trace))
        for mutate in (lambda r: r.update(passed=False), lambda r: r["recipe"].update(weights="changed"),
                       lambda r: r["evidence"]["ok"].update(chat=False),
                       lambda r: r["evidence"]["speed"].update(counted="characters"),
                       lambda r: r["evidence"]["speed"].update(window_s=10),
                       lambda r: r["evidence"]["context"].update(prompt_tokens=5)):
            run = json.loads(gates)
            mutate(run)
            raw = encode(run)
            trace["proof_log"] = recipe["proof"][0]["log"] = "sha256:" + evidence.sha(raw[:-1])[:16]
            with self.assertRaises(ValueError):
                evidence.validate(recipe, launch, raw, encode(trace))

    def test_no_paths_from_recipe_strings(self):
        with self.assertRaises(ValueError):
            evidence.paths({"log": "sha256:../outside", "sweep": "sha256:" + "a" * 64})
