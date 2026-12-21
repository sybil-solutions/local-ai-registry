#!/usr/bin/env python3
"""Run a plan of lab tries. Each line is <card> <weights@revision> <model> [key=value ...]."""

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time

import lab


@dataclass
class Job:
    request: str
    line: int
    path: Path
    argv: list


def accepted(path, recipe, launch):
    """Reuse only a passing direct test of the exact request."""
    if not path.exists():
        return False
    current = json.loads(path.read_bytes())
    proof = (current.get("proof") or [{}])[0]
    tps = proof.get("tps")
    return (all(current.get(k) == v for k, v in recipe.items())
            and proof.get("launch_sha256") == lab.launch_hash(launch)
            and not any(proof.get(k) for k in ("withdrawn", "failed", "legacy", "reported", "proxy"))
            and set(lab.GATES) <= set(proof.get("gates", "").split())
            and type(tps) in (float, int) and math.isfinite(tps) and tps >= lab.MIN_TPS)


def jobs(args):
    targets, todo = {}, []
    for number, line in enumerate(args.plan.read_text(encoding="utf-8").splitlines(), 1):
        try:
            tokens = shlex.split(line, comments=True)
            if not tokens:
                continue
            card, weights, model, *settings = tokens
            recipe, launch = lab.plan_try(argparse.Namespace(card=card, weights=weights, model=model,
                                                           set=settings, engine=args.engine))
            path = lab.recipe_path(recipe, launch)
            request = lab.launch_hash({"recipe": recipe, "launch": launch, "gates": lab.GATES, "min_tps": lab.MIN_TPS})
            if path in targets:
                old, previous = targets[path]
                if old != request:
                    raise ValueError(f"line {previous} also writes {path.name} with a different launch")
                print(f"duplicate of line {previous}: {path.name}")
                continue
            targets[path] = request, number
            if not args.rerun and accepted(path, recipe, launch):
                print(f"skip {request[:12]} {path.name}: exact passing proof")
                continue
            lab.check_rental(launch)
        except (SystemExit, ValueError, KeyError) as error:
            raise SystemExit(f"{args.plan}:{number}: {error}") from error
        argv = [sys.executable, str(lab.ROOT / "lab" / "lab.py"), "try", weights, "--model", model,
                "--engine", args.engine, "--card", card, "--max-price", str(args.max_price),
                "--min-cuda", str(args.min_cuda), "--min-inet", str(args.min_inet), "--disk", str(args.disk)]
        if args.any_host:
            argv.append("--any-host")
        for setting in settings:
            argv.extend(["--set", setting])
        print(f"plan {request[:12]} {card} {path.name}")
        todo.append(Job(request, number, path, argv))
    return todo


def run(todo, limit):
    if not todo:
        return 0
    lab.RUNS.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix="campaign-", dir=lab.RUNS))
    print(f"Logs in {attempt}", flush=True)
    queue, running, failed = deque(todo), {}, 0
    with (attempt / "jobs.jsonl").open("x", encoding="utf-8") as events:
        def record(job, state, code=None):
            events.write(json.dumps({"request": job.request, "line": job.line, "target": job.path.name,
                                     "state": state, "time": time.time(), "exit_code": code}) + "\n")
            events.flush()
            print(f"{state} {job.request[:12]} {job.path.name}", flush=True)

        try:
            while queue or running:
                if queue and len(running) < limit:
                    job = queue.popleft()
                    label = f"{attempt.name}-{job.request[:12]}"
                    with (attempt / f"{job.request}.log").open("x", encoding="utf-8") as log:
                        child = subprocess.Popen([*job.argv, "--label", label], stdout=log, stderr=subprocess.STDOUT)
                    running[child] = job
                    record(job, "START")
                for child in list(running):
                    code = child.poll()
                    if code is not None:
                        record(running.pop(child), "FAIL" if code else "PASS", code)
                        failed += int(code != 0)
                if running:
                    time.sleep(3 if queue and len(running) < limit else 1)
        finally:
            # lab.py handles SIGTERM, saves evidence and releases a rented host.
            for child in running:
                if child.poll() is None:
                    child.terminate()
            for child, job in running.items():
                record(job, "CANCEL", child.wait())
    return int(failed > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--engine", default="tabbyapi-exl3")
    parser.add_argument("--max-price", type=float, default=2.0)
    parser.add_argument("--min-cuda", type=float, default=13.0)
    parser.add_argument("--min-inet", type=int, default=300)
    parser.add_argument("--disk", type=int, default=90)
    parser.add_argument("--any-host", action="store_true", help="vast: also unverified hosts")
    parser.add_argument("--dry-run", action="store_true", help="validate and show the whole plan without renting")
    parser.add_argument("--rerun", action="store_true", help="also repeat exact passing launches")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.disk < 1 or not math.isfinite(args.max_price) or args.max_price <= 0:
        parser.error("--jobs, --disk and --max-price must be positive")
    todo = jobs(args)
    print(f"{len(todo)} job(s), at most {args.jobs} running at once")
    return 0 if args.dry_run else run(todo, args.jobs)


if __name__ == "__main__":
    def terminated(*_):
        raise SystemExit("terminated")

    signal.signal(signal.SIGTERM, terminated)
    sys.exit(main())
