#!/usr/bin/env python3
"""OpenAI-compatible server for Qwen4-35B-A3B EXL3 on exllamav3, MTP speculative decoding always on.

Endpoints: GET /v1/models, POST /v1/chat/completions (stream and non-stream), POST /v1/completions,
POST /v1/token/encode, GET /health.
Chat output: text before </think> is returned as `reasoning_content`, the rest as `content`; Qwen4 XML tool calls
(<tool_call><function=...><parameter=...>) are returned as OpenAI `tool_calls`.
Reasoning control: `reasoning_effort` (xhigh/high/low/off) or chat_template_kwargs.enable_thinking.
"""
import argparse, asyncio, json, os, sys, time, types, uuid
from pathlib import Path

EXL = os.environ.get("EXLLAMAV3_DIR")
if EXL:
    sys.path.insert(0, EXL)
import torch
from exllamav3 import AsyncGenerator, AsyncJob, model_init, GreedySampler, ComboSampler
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

THINK_CLOSE, TOOL_OPEN = "</think>", "<tool_call>"


def load_tool_parser(model_dir):
    """Import the model's own qwen4_detector.py with its two SGLang base types stubbed out."""
    for name in ["sglang", "sglang.srt", "sglang.srt.function_call"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    b = types.ModuleType("sglang.srt.function_call.base_format_detector")
    b.BaseFormatDetector = type("BaseFormatDetector", (), {"__init__": lambda self: None})
    c = types.ModuleType("sglang.srt.function_call.core_types")
    c.StreamingParseResult = c.ToolCallItem = lambda **kw: kw
    sys.modules[b.__name__], sys.modules[c.__name__] = b, c
    import importlib.util
    spec = importlib.util.spec_from_file_location("qwen4_detector", Path(model_dir) / "qwen4_detector.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._calls


class Engine:
    def __init__(self, args):
        self.args = args
        model, config, cache, tokenizer, draft_model, draft_config, draft_cache = model_init.init(args)
        if draft_model is None:
            raise SystemExit("MTP draft model not loaded: run with -mtp (speculative decoding is always on)")
        from transformers import AutoTokenizer
        tokenizer.hf_tokenizer = AutoTokenizer.from_pretrained(config.directory, trust_remote_code=True)
        self.model, self.config, self.cache, self.tokenizer = model, config, cache, tokenizer
        self.ctx = cache.max_num_tokens
        self.gen = None
        self.gen_kwargs = dict(
            model=model, cache=cache, tokenizer=tokenizer, max_batch_size=args.max_batch_size,
            max_chunk_size=args.chunk_size, draft_model=draft_model, draft_cache=draft_cache,
            num_draft_tokens=args.num_draft_tokens, dynamic_draft_tokens=args.dynamic_draft,
            draft_confidence=args.draft_confidence, sparse_draft_head=getattr(args, "sparse_draft_head", 0),
            hybrid_draft_tokens=args.hybrid_draft_tokens)
        self.eos = config.eos_token_id_list
        self.parse_calls = load_tool_parser(config.directory)

    def render(self, body):
        kw = dict(body.get("chat_template_kwargs") or {})
        if body.get("reasoning_effort") is not None:
            kw["reasoning_effort"] = body["reasoning_effort"]
        msgs = body["messages"]
        for m in msgs:   # template reads tool_calls[].function.arguments as a dict
            for tc in m.get("tool_calls") or []:
                f = tc.get("function", {})
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"])
                    except json.JSONDecodeError:
                        pass
        ids = self.tokenizer.hf_chat_template(msgs, add_generation_prompt=True, tools=body.get("tools"), **kw)
        return ids, self._ends_with_open_think(ids)

    def _ends_with_open_think(self, ids):
        tail = self.tokenizer.decode(ids[0, -4:], decode_special_tokens=True)
        return tail.endswith("<think>")

    def sampler(self, body):
        t = body.get("temperature", 0.6)
        if t is None or t <= 0:
            return GreedySampler()
        return ComboSampler(temperature=t, top_p=body.get("top_p", 0.95) or 1.0, top_k=body.get("top_k", 20) or 0,
                            min_p=body.get("min_p", 0.0) or 0.0,
                            pres_p=body.get("presence_penalty", 0.0) or 0.0,
                            freq_p=body.get("frequency_penalty", 0.0) or 0.0,
                            rep_p=body.get("repetition_penalty", 1.0) or 1.0)

    def job(self, ids, body):
        room = self.ctx - ids.shape[-1] - 1
        if room <= 0:
            raise ValueError(f"prompt of {ids.shape[-1]} tokens does not fit the {self.ctx}-token context")
        mx = body.get("max_completion_tokens") or body.get("max_tokens") or room   # default: to end of context
        stop = list(self.eos) + [s for s in ([body["stop"]] if isinstance(body.get("stop"), str) else body.get("stop") or [])]
        return AsyncJob(self.gen, input_ids=ids, max_new_tokens=min(mx, room), stop_conditions=stop,
                        sampler=self.sampler(body), seed=body.get("seed"))


class ChatSplitter:
    """Incremental split of raw model text into reasoning / content / tool-call text."""
    def __init__(self, thinking, parse_tools):
        self.in_think, self.parse_tools = thinking, parse_tools
        self.buf, self.tool_text, self.in_tool = "", "", False

    def feed(self, text, final=False):
        out_r, out_c = "", ""
        self.buf += text
        while self.buf:
            if self.in_think:
                i = self.buf.find(THINK_CLOSE)
                if i >= 0:
                    out_r += self.buf[:i]; self.buf = self.buf[i + len(THINK_CLOSE):]; self.in_think = False
                    continue
                keep = 0 if final else _partial(self.buf, THINK_CLOSE)
                out_r += self.buf[:len(self.buf) - keep]; self.buf = self.buf[len(self.buf) - keep:]
                break
            if self.in_tool:
                self.tool_text += self.buf; self.buf = ""
                break
            if self.parse_tools:
                i = self.buf.find(TOOL_OPEN)
                if i >= 0:
                    out_c += self.buf[:i]; self.tool_text = self.buf[i:]; self.buf = ""; self.in_tool = True
                    break
                keep = 0 if final else _partial(self.buf, TOOL_OPEN)
            else:
                keep = 0
            out_c += self.buf[:len(self.buf) - keep]; self.buf = self.buf[len(self.buf) - keep:]
            break
        return out_r, out_c


def _partial(text, tag):
    for n in range(min(len(text), len(tag) - 1), 0, -1):
        if tag.startswith(text[-n:]):
            return n
    return 0


def tool_calls_out(calls):
    return [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "index": i,
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
            for i, c in enumerate(calls)]


def build_app(eng: Engine, name: str):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app):
        eng.gen = AsyncGenerator(**eng.gen_kwargs)   # needs the running event loop
        yield
        await eng.gen.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/token/encode")
    async def token_encode(request: Request):
        text = (await request.json()).get("text") or ""
        ids = eng.tokenizer.encode(text, add_bos=False, encode_special_tokens=False)
        toks = ids[0].tolist() if ids.numel() else []
        return {"tokens": toks, "length": len(toks)}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "exllamav3",
                                            "max_model_len": eng.ctx}]}

    def usage(r):
        p = r.get("prompt_tokens", 0); n = r.get("new_tokens", 0)
        u = {"prompt_tokens": p, "completion_tokens": n, "total_tokens": p + n}
        if r.get("cached_tokens"):
            u["prompt_tokens_details"] = {"cached_tokens": r["cached_tokens"]}
        if r.get("accepted_draft_tokens") is not None:
            u["spec_decode"] = {"accepted": r.get("accepted_draft_tokens"), "rejected": r.get("rejected_draft_tokens")}
        return u

    def finish_reason(r, calls):
        if calls:
            return "tool_calls"
        return "length" if r.get("eos_reason") == "max_new_tokens" else "stop"

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        try:
            ids, thinking = eng.render(body)
            job = eng.job(ids, body)
        except Exception as e:
            return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error"}}, status_code=400)
        tools = body.get("tools")
        split = ChatSplitter(thinking, bool(tools))
        rid, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())

        if not body.get("stream"):
            reasoning, content, last = "", "", {}
            try:
                async for r in job:
                    a, b = split.feed(r.get("text", "")); reasoning += a; content += b; last = r
            except asyncio.CancelledError:
                await job.cancel(); raise
            a, b = split.feed("", final=True); reasoning += a; content += b
            calls = eng.parse_calls(split.tool_text, tools) if split.tool_text else []
            msg = {"role": "assistant", "content": content if content or not calls else None}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = tool_calls_out(calls)
            elif split.tool_text:
                msg["content"] = (content or "") + split.tool_text
            return {"id": rid, "object": "chat.completion", "created": created, "model": name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason(last, calls)}],
                    "usage": usage(last)}

        include_usage = (body.get("stream_options") or {}).get("include_usage", False)

        async def events():
            def chunk(delta, fr=None, u=None):
                d = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": name,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": fr}]}
                if u is not None:
                    d["usage"] = u
                return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"
            yield chunk({"role": "assistant", "content": ""})
            last = {}
            try:
                async for r in job:
                    last = r
                    a, b = split.feed(r.get("text", ""))
                    if a:
                        yield chunk({"reasoning_content": a})
                    if b:
                        yield chunk({"content": b})
                a, b = split.feed("", final=True)
                if a:
                    yield chunk({"reasoning_content": a})
                if b:
                    yield chunk({"content": b})
                calls = eng.parse_calls(split.tool_text, tools) if split.tool_text else []
                if calls:
                    yield chunk({"tool_calls": tool_calls_out(calls)})
                elif split.tool_text:
                    yield chunk({"content": split.tool_text})
                yield chunk({}, finish_reason(last, calls))
                if include_usage:
                    d = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": name,
                         "choices": [], "usage": usage(last)}
                    yield "data: " + json.dumps(d) + "\n\n"
                yield "data: [DONE]\n\n"
            except (asyncio.CancelledError, GeneratorExit):
                await job.cancel()   # client went away: free the slot instead of decoding to the cap
                raise

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt", "")
        ids = eng.tokenizer.encode(prompt if isinstance(prompt, str) else prompt[0], add_bos=False,
                                   encode_special_tokens=True)
        try:
            job = eng.job(ids, body)
        except Exception as e:
            return JSONResponse({"error": {"message": str(e)}}, status_code=400)
        text, last = "", {}
        async for r in job:
            text += r.get("text", ""); last = r
        return {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion", "created": int(time.time()),
                "model": name, "choices": [{"index": 0, "text": text, "finish_reason": finish_reason(last, [])}],
                "usage": usage(last)}

    return app


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    model_init.add_args(ap, default_cache_size=262144, cache=True, add_draft_model_args=True,
                        default_chunk_size=4096)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", default="qwen4-35b-a3b")
    ap.add_argument("--max-batch-size", dest="max_batch_size", type=int, default=16)
    args = ap.parse_args()
    if not args.mtp:
        print(" -- MTP forced on (speculative decoding is always on in this recipe)")
        args.mtp = True
    eng = Engine(args)
    uvicorn.run(build_app(eng, args.served_model_name), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
