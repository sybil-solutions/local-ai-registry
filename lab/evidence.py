#!/usr/bin/env python3
"""Check a captured sweep against its six-gate run. Use --attach to include both in a recipe submission."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import tempfile

import lab
import sweep


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 128 * 1024,
            f"missing or oversized evidence file: {path.name}")
    return path.read_bytes()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check_gates(recipe, launch, raw):
    proof = sweep.accepted(recipe, launch)
    # lab.py hashes the JSON before appending one newline to the file.
    require(proof["log"] == "sha256:" + sha(raw.removesuffix(b"\n"))[:16], "gate log digest mismatch")
    run = json.loads(raw)
    require(run["passed"] is True and run["recipe"] == {k: v for k, v in recipe.items() if k != "proof"},
            "gate run did not pass for these recipe inputs")
    require(run["proof"] == {k: v for k, v in proof.items() if k not in ("log", "sweep")}
            and run["launch_config_sha256"] == (launch.get("config") or {}).get("sha256")
            and all(run["where"].get(k) == proof.get(k) for k in ("on", "gpu")), "gate proof mismatch")
    ev = run["evidence"]
    require(all(ev["ok"].get(g) is True for g in lab.GATES), "missing or failed lab gate")
    require(ev["chat"]["finish"] == "stop" and ev["chat"]["content"].strip(), "chat evidence missing")
    answer = ev["reasoning"]
    require(answer["thinking_chars"] > 0 and lab.train_answer(answer["content"])
            and "<think>" not in answer["content"], "reasoning evidence missing")
    tools = ev["tools"]
    call = tools["call"][0]["function"]
    require(call["name"] == "get_weather" and "paris" in json.loads(call["arguments"])["city"].lower()
            and tools["code"] and tools["code"] in tools["reply"], "tool evidence missing")
    context = ev["context"]
    prompt = context["prompt_tokens"]
    require(type(prompt) is int and launch["ctx"] * 0.6 <= prompt <= launch["ctx"]
            and "58213" in context["content"], "context evidence missing")
    prefill = None if context.get("retried") or not context["seconds"] else round(prompt / context["seconds"])
    require(ev["prefill"]["value"] == proof["prefill"] == prefill, "prefill mismatch")
    speed = ev["speed"]
    n, seconds = speed["tokens_in_window"], speed["window_s"]
    # Lab records the rate and duration independently, both to one decimal.
    require(speed["counted"] == "tokenizer" and type(n) is int and 0 < n <= speed["tokens_total"]
            and seconds > 0 and (seconds - 0.05) * (proof["tps"] - 0.05) <= n <=
            (seconds + 0.05) * (proof["tps"] + 0.05), "invalid acceptance speed")
    return prompt


def check_wave(wave, c, label, timeout):
    samples = wave["requests"]
    require(len(samples) == c and set(wave) == {"requests", *sweep.RATE_KEYS}, f"incomplete C{c} wave")
    for index, req in enumerate(samples):
        times = [req[k] for k in ("start_ns", "first_ns", "last_ns", "end_ns")]
        require(set(req) == {"tag", "start_ns", "first_ns", "last_ns", "end_ns",
                             "completion_tokens", "prompt_tokens", "finish"}
                and req["tag"] == sweep.tag_for(label, index) and req["finish"] == "stop"
                and type(req["completion_tokens"]) is int and req["completion_tokens"] >= 2
                and type(req["prompt_tokens"]) is int and req["prompt_tokens"] >= 1
                and all(type(t) is int for t in times) and 0 <= times[0] <= times[1] < times[2] <= times[3]
                and times[2] - times[0] <= timeout * 10**9,
                f"invalid request in C{c} wave")
    require(max(r["start_ns"] for r in samples) < min(r["last_ns"] for r in samples),
            f"C{c} requests did not overlap")
    rates = sweep.metrics(samples)
    require(wave == {"requests": samples, **rates}, f"C{c} rates differ from the request timings")
    return rates


def validate(recipe, launch, gates, raw):
    prompt = check_gates(recipe, launch, gates)
    proof = recipe["proof"][0]
    trace = json.loads(raw)
    seqs = launch.get("seqs") or 1
    expected = dict(schema=sweep.SUITE, card=recipe["card"], cards=launch.get("cards", 1),
                    machines=launch.get("machines", 1), model=recipe["model"], served=proof["served"],
                    launch_sha256=lab.launch_hash(launch), proof_log=proof["log"], seqs=seqs,
                    prompt=sweep.PROMPT, counts="usage.completion_tokens")
    require(all(trace[k] == v for k, v in expected.items()) and trace["complete"] is True, "sweep identity or status mismatch")
    # Original v1 captures used a fixed three-minute deadline.
    timeout = trace.get("timeout_s", 180)
    require(type(timeout) is int and 1 <= timeout <= sweep.MAX_TIMEOUT, "invalid stream timeout")
    require(set(trace) - {"timeout_s"} == {*expected, "at", "warmup", "rows", "limit", "waves", "complete"}, "unexpected sweep fields")
    at = dt.datetime.fromisoformat(trace["at"])
    require(at.tzinfo is not None and at.date() >= dt.date.fromisoformat(proof["at"]), "invalid sweep date")
    waves = trace["waves"]
    require(type(waves) is int and 3 <= waves <= 10 and trace["limit"] in sweep.LEVELS,
            "a published sweep needs at least three waves")
    check_wave(trace["warmup"], 1, "warmup", timeout)
    levels = []
    for c, row in zip(sweep.LEVELS, trace["rows"], strict=True):
        if c > seqs:
            require(row == {"concurrency": c, "skipped": "capacity"}, f"unsupported C{c} must be skipped")
            continue
        require(c <= trace["limit"] and row.get("concurrency") == c and len(row.get("waves", [])) == waves
                and set(row) == {"waves", "concurrency", "median"}, f"missing or incomplete C{c}")
        rates = [check_wave(w, c, f"{c}/{i}", timeout) for i, w in enumerate(row["waves"])]
        median = sweep.medians(rates)
        require(median == row["median"], f"incorrect median for C{c}")
        levels.append(dict(concurrency=c, **median))
    return dict(schema=sweep.SUITE, at=trace["at"], launch_sha256=proof["launch_sha256"], proof_log=proof["log"],
                sha256=sha(raw), waves=waves, context_tokens=prompt, levels=levels)


def paths(proof):
    require(re.fullmatch(r"sha256:[0-9a-f]{16}", proof["log"])
            and re.fullmatch(r"sha256:[0-9a-f]{64}", proof["sweep"]), "invalid evidence digest")
    root = lab.REG / "evidence"
    require(not root.is_symlink(), "invalid evidence directory")
    return root / (proof["log"][7:] + ".json"), root / (proof["sweep"][7:] + ".sweep.json")


def summary(recipe, launch):
    """Only derived numbers enter the catalog. Keep raw requests in the source checkout."""
    proof = recipe["proof"][0]
    gates, trace = paths(proof)
    raw = read(trace)
    require(proof["sweep"] == "sha256:" + sha(raw), "sweep digest mismatch")
    return validate(recipe, launch, read(gates), raw)


def attach(path, recipe, raw, gates):
    candidate = {**recipe, "proof": [{**recipe["proof"][0], "sweep": "sha256:" + sha(raw)}, *recipe["proof"][1:]]}
    text = json.dumps(candidate, separators=(",", ":")) + "\n"
    require(len(text.encode()) <= lab.MAX_RECIPE_BYTES, "recipe too large, review older proofs")
    targets = paths(candidate["proof"][0])
    for dest, data in zip(targets, (gates, raw)):
        dest.parent.mkdir(exist_ok=True)
        try:
            with dest.open("xb") as file:
                file.write(data)
        except FileExistsError:
            require(read(dest) == data, f"refusing to overwrite {dest.name}")
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as out:
        out.write(text)
    new = Path(out.name)
    new.chmod(path.stat().st_mode & 0o777)
    new.replace(path)
    for target in (*targets, path):
        print(target.relative_to(lab.ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--gates", type=Path, help="passing lab/runs/<attempt>.json")
    parser.add_argument("--sweep", type=Path, help="complete lab/runs/<attempt>.sweep.json")
    parser.add_argument("--attach", action="store_true", help="copy verified inputs and bind the trace to the latest proof")
    args = parser.parse_args()
    if bool(args.gates) != bool(args.sweep) or (args.attach and not args.sweep):
        parser.error("supply both --gates and --sweep to verify new data or use --recipe alone to check committed evidence")
    try:
        recipe = json.loads(args.recipe.read_bytes())
        launch = lab.render(recipe)
        if args.sweep:
            gates, raw = read(args.gates), read(args.sweep)
            result = validate(recipe, launch, gates, raw)
            if args.attach:
                require(args.recipe.resolve() == lab.recipe_path(recipe, launch) and not args.recipe.is_symlink(),
                        "attach to the canonical recipe path in this checkout")
                attach(args.recipe.resolve(), recipe, raw, gates)
        else:
            result = summary(recipe, launch)
        print(json.dumps(result, indent=2))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
