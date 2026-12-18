"""Campaigns validate the complete plan without rentals, then preserve individual outcomes."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import campaign
import lab


class CampaignTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.plan = root / "plan.txt"
        self.row = ("rtx-pro-6000-blackwell-96gb nvidia/Qwen3.8-27B-NVFP4@" + "a" * 40 +
                    " qwen3.8-27b ctx=262144")
        self.opts = [str(self.plan), "--engine", "vllm"]
        files = patch.multiple(lab, RUNS=root / "runs", RECIPES=root / "recipes")
        files.start()
        self.addCleanup(files.stop)
        self.log = io.StringIO()
        out = contextlib.redirect_stdout(self.log)
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def test_examples_are_dry_runnable(self):
        for name, engine in [("exl3-gaps", "tabbyapi-exl3"), ("vllm-nvfp4", "vllm"), ("sglang-fp8", "sglang")]:
            with self.subTest(name=name), patch.object(campaign, "run", side_effect=AssertionError("rental")):
                args = [str(lab.ROOT / "lab/plans" / (name + ".txt")), "--engine", engine, "--dry-run"]
                self.assertEqual(campaign.main(args), 0)
        self.assertFalse(lab.RUNS.exists())

    def test_only_exact_pass_is_reused_and_duplicates_are_coalesced(self):
        self.plan.write_text("   # comment\n" + self.row + " # inline\n" + self.row, encoding="utf-8")
        with patch.object(campaign, "run", return_value=0) as run:
            campaign.main(self.opts)
            jobs = run.call_args.args[0]
            self.assertEqual(len(jobs), 1)
            job = jobs[0]
            self.assertEqual(job.argv[0], sys.executable)
            self.assertEqual(len(job.request), 64)
            card, weights, model, setting = self.row.split()
            recipe, launch = lab.plan_try(argparse.Namespace(card=card, model=model, weights=weights,
                                                           engine="vllm", set=[setting]))
            proof = dict(launch_sha256=lab.launch_hash(launch), tps=20, gates=" ".join(lab.GATES))
            job.path.parent.mkdir(parents=True)
            for change in [{}, {"failed": True}, {"legacy": True}, {"proxy": "other"}, {"withdrawn": True},
                           {"gates": "load"}, {"tps": 0}, {"launch_sha256": "0"*64}]:
                job.path.write_text(json.dumps({**recipe, "proof": [{**proof, **change}]}), encoding="utf-8")
                campaign.main(self.opts)
                self.assertEqual(bool(run.call_args.args[0]), bool(change))
            job.path.write_text(json.dumps({**recipe, "proof": [proof]}), encoding="utf-8")
            campaign.main([*self.opts, "--rerun"])
            self.assertEqual(run.call_args.args[0][0].request, job.request)
            self.plan.write_text(self.row.replace("a" * 40, "b" * 40), encoding="utf-8")
            campaign.main(self.opts)
            self.assertNotEqual(run.call_args.args[0][0].request, job.request)

    def test_invalid_or_conflicting_plan_cannot_start_paid_work(self):
        with patch.object(campaign, "run", side_effect=AssertionError("rental")), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                campaign.main([*self.opts, "--jobs", "0"])
            for other in ["missing args", self.row + " bad-key=2", self.row.replace("a" * 40, "b" * 40)]:
                self.plan.write_text(self.row + "\n" + other, encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "plan.txt:2"):
                    campaign.main(self.opts)
        for option in [{"cards": 2}, {"machines": 2}, {"companion": {"cards": 1}}]:
            with self.assertRaisesRegex(SystemExit, "one GPU"):
                lab.check_rental({"image": "example", **option})

    def test_failures_propagate_and_another_attempt_keeps_prior_logs(self):
        jobs = [campaign.Job(str(i) * 64, i + 1, Path(f"out{i}.json"),
                             [sys.executable, "-c", f"print('result{i}'); raise SystemExit({i})"]) for i in [0, 1]]
        with patch.object(campaign.time, "sleep", return_value=None):
            self.assertEqual(campaign.run(jobs, 2), 1)
            self.assertEqual(campaign.run(jobs[:1], 1), 0)
        logs = list(lab.RUNS.glob("campaign-*/*.log"))
        self.assertEqual(len(logs), 3)
        self.assertEqual(sorted(f.read_text(encoding="utf-8").strip() for f in logs), ["result0", "result0", "result1"])
        states = [json.loads(row)["state"] for path in lab.RUNS.glob("campaign-*/jobs.jsonl")
                  for row in path.read_text(encoding="utf-8").splitlines()]
        self.assertCountEqual(states, ["START"] * 3 + ["PASS", "PASS", "FAIL"])

    def test_interruption_terminates_and_reaps_children(self):
        child = Mock()
        child.poll.return_value = None
        child.wait.return_value = 143
        with patch("campaign.subprocess.Popen", return_value=child), patch("campaign.time.sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                campaign.run([campaign.Job("a", 1, self.plan, ["fake"])], 1)
        child.terminate.assert_called_once()
        child.wait.assert_called_once()

    def test_concurrent_evidence_files_are_unique(self):
        first = lab.save_attempt("same.second", ".json", "one")
        second = lab.save_attempt("same.second", ".json", "two")
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_text(encoding="utf-8"), "one")
        self.assertEqual(second.read_text(encoding="utf-8"), "two")
