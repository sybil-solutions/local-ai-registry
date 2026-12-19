# Measuring a recipe on a running server

Run from the registry root with Python 3.12. A sweep makes real inference requests. Use an idle, authorized endpoint with the exact GPU count, image, weights and arguments recorded by the passing lab run. The server must support OpenAI-compatible chat streams, a stop reason and a final usage record. The model name and advertised context are checked when available. They cannot establish the host's GPU allocation. Check that allocation separately.

## Capture

Keep the original JSON path printed after the six gates pass. Set `RECIPE` to the new recipe file, `GATES` to that successful attempt in `lab/runs/`, and `ENDPOINT` to the server origin without `/v1`. Supply `LAB_API_KEY` through the process environment only when required.

```sh
python3 lab/sweep.py --recipe "$RECIPE" --endpoint "$ENDPOINT" --waves 3
```

Record the exact new `.sweep.json` path printed by the command as `TRACE`. The output is a separate attempt every time. Keep failed traces for diagnosis. A failure stops subsequent levels, exits nonzero and leaves the recipe untouched. A shorter diagnostic run can use `--max-concurrency 2` or `--waves 1`.

The default timeout is 900 seconds per stream. Use `--timeout 1800` for a slow endpoint or long reasoning replies. Each capture records the deadline. The original v1 runner used 180 seconds when this field was absent. Responses must finish naturally. A timeout or length limit fails the wave.

## Verify and attach

Review the two records for private data first. The sweep stores relative nanosecond offsets, prompt tags and server token counts. The gate record can contain generated replies and hardware details.

```sh
python3 lab/evidence.py --recipe "$RECIPE" --gates "$GATES" --sweep "$TRACE"
python3 lab/evidence.py --recipe "$RECIPE" --gates "$GATES" --sweep "$TRACE" --attach
python3 lab/evidence.py --recipe "$RECIPE"
make
```

Attachment copies the two validated records into `registry/evidence/` and adds a SHA-256 reference to the latest proof. Commit the two paths printed by the tool alongside the launch, recipe and generated files. The check recomputes the original gate log ID, compares the launch and recipe inputs, and recomputes every rate and median. CI checks the evidence even for recipes filtered out of the catalog. Reviewers still need to assess the reported hardware and benchmark conditions.

## How to read the numbers

- The acceptance gate uses a separate long prompt for C1 decode. It keeps its original meaning and ranking. Sweeps are optional supporting evidence. Missing measurements remain unknown.
- Suite `local-ai-registry/stream-sweep/1` uses one excluded warm-up and a tagged short-story prompt with temperature zero when the model supports it. Every level up to the declared sequence count needs 3–10 complete waves. Requests start together. Capacity above eight is outside this suite. For eight sequences and three waves there are 45 timed responses and one warm-up.
- Aggregate decode tok/s divides the sum of server completion tokens minus one per request by the time from the first nonempty token event to the last across the wave. Reasoning counts as output. A speculative engine can send several tokens per event. The server's usage record supplies the token count.
- End-to-end tok/s divides all completion tokens by time from first request start to last stream completion. Time to first token is the median delay from each request's start to its first nonempty event, including reasoning. The catalog reports the median of each metric across waves.
- `recipe.sweep.levels` is the derived series. `context_tokens` is the input length actually exercised by the separate retrieval gate. A sweep with short prompts says nothing about running eight full context windows at once.

## Replay

The Python and JavaScript SDKs request the recipe's number of NVIDIA GPUs **per machine**. On a shared machine, select specific idle devices in the generated Docker command. For example, replace `--gpus 1` with `--gpus device=2` to choose GPU 2. Verify the resulting visible devices. On a multi-machine setup, follow the profile's network and rank instructions on every host.
