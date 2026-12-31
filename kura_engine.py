"""Kura Engine: a phone-call LLM server on MLX.

One GPU thread runs every call in one batch. Three things make it fit calls:
  * the system prompt and tools are read once and shared by all callers;
  * after a reply, the call's history is read in the background while the caller listens, so the next turn only
    has to read the caller's new words;
  * callers join and leave the running batch at any token.

Speaks the part of the OpenAI chat API that Kura uses. It has no authentication: keep it on loopback.
"""
import argparse
import asyncio
import copy
import itertools
import json
import logging
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import mlx.core as mx
from aiohttp import web
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.sample_utils import make_sampler

LOG = logging.getLogger("kura_engine")
STOP_TEXT = ("<eos>", "<turn|>", "<|tool_response>")
MIN_SNAPSHOT_GAIN = 16  # tokens; a smaller saving is not worth another snapshot


@dataclass
class Request:
    messages: list
    tools: list
    max_tokens: int
    temperature: float
    emit: object  # called on the GPU thread with one dict per event
    background: bool = False
    cancelled: bool = False
    created: float = field(default_factory=time.perf_counter)
    first: float | None = None
    n_prompt: int = 0
    n_out: int = 0
    text: str = ""
    tool: list | None = None  # token ids of a tool call being written
    called: bool = False
    detok: object = None


def shared(a: list, b: list) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


class Engine:
    def __init__(self, path: str, calls: int) -> None:
        self.path, self.calls = path, calls
        self.inbox: queue.Queue = queue.Queue()
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.snapshots: OrderedDict = OrderedDict()  # tuple(tokens) -> KV cache
        self.systems: dict = {}  # system prompt + tools -> its shared tokens
        self.active: dict[int, Request] = {}
        threading.Thread(target=self._thread, daemon=True, name="gpu").start()

    # --- called from any thread
    def submit(self, r: Request) -> None:
        self.inbox.put(r)

    # --- GPU thread
    def _thread(self) -> None:
        try:
            self.model, self.tok = load(self.path)
            ids = [self.tok.convert_tokens_to_ids(t) for t in STOP_TEXT]
            self.tool_start = self.tok.convert_tokens_to_ids(self.tok.tool_call_start)
            self.tool_end = self.tok.convert_tokens_to_ids(self.tok.tool_call_end)
            self.gen = BatchGenerator(self.model, completion_batch_size=2 * self.calls, prefill_batch_size=self.calls,
                                      prefill_step_size=256, stop_tokens=[[i] for i in ids])
            self.stops = set(ids)
            self.ready.set()
            while True:
                self._admit()
                for x in self.gen.next()[1]:
                    self._token(x)
        except BaseException as exc:
            self.error = exc
            LOG.exception("engine stopped")
            self.ready.set()
            for r in [*self.active.values(), *self._drain()]:
                r.emit({"error": f"engine stopped: {exc!r}"})

    def _drain(self) -> list:
        out = []
        while not self.inbox.empty():
            out.append(self.inbox.get())
        return out

    def _admit(self) -> None:
        new = self._drain() if self.active else [self.inbox.get(), *self._drain()]
        for r in new:
            if r.cancelled:
                continue
            try:
                self._start(r)
            except Exception as exc:  # one bad request must not take the other calls down
                LOG.exception("request refused")
                r.emit({"error": repr(exc)})
        gone = [uid for uid, r in self.active.items() if r.cancelled]
        if gone:
            self.gen.remove(gone)
            for uid in gone:
                del self.active[uid]

    def _render(self, messages: list, tools: list, generate: bool) -> list:
        return list(self.tok.apply_chat_template(messages, tools=tools or None, add_generation_prompt=generate,
                                                 enable_thinking=False))

    def _system(self, r: Request) -> None:
        """Read a system prompt + tools once: the part that is the same whatever the caller says."""
        head = [m for m in r.messages[:1] if m["role"] == "system"]
        key = json.dumps([head, r.tools], sort_keys=True)
        if key in self.systems:
            return
        a, b = (self._render([*head, {"role": "user", "content": c}], r.tools, True) for c in ("a", "7"))
        tokens = a[:shared(a, b)]
        cache = self.model.make_cache()
        for i in range(0, len(tokens), 512):
            self.model(mx.array([tokens[i:i + 512]]), cache=cache)
            mx.eval([c.state for c in cache])
        self.systems[key] = tuple(tokens)
        self.snapshots[tuple(tokens)] = cache

    def _start(self, r: Request) -> None:
        self._system(r)
        tokens = self._render(r.messages, r.tools, not r.background)
        best = max((k for k in self.snapshots if len(k) < len(tokens) and tuple(tokens[:len(k)]) == k), key=len, default=())
        if best:
            self.snapshots.move_to_end(best)
        if r.background and len(tokens) - len(best) < MIN_SNAPSHOT_GAIN:
            return
        cache = copy.deepcopy(self.snapshots[best]) if best else None
        r.n_prompt, r.detok = len(tokens) - len(best), self.tok.detokenizer
        uid, = self.gen.insert([tokens[len(best):]], max_tokens=[r.max_tokens], caches=[cache], all_tokens=[list(best)],
                               samplers=[make_sampler(r.temperature)])
        self.active[uid] = r

    def _token(self, x) -> None:
        r = self.active.get(x.uid)
        if r is None:
            return
        if r.background:
            if x.finish_reason:
                del self.active[x.uid]
                self._remember(x.all_tokens, x.prompt_cache)
            return
        r.first = r.first or time.perf_counter()
        r.n_out += 1
        if x.token == self.tool_start:
            r.tool = []
        elif x.token == self.tool_end and r.tool is not None:
            self._tool_call(r)
        elif r.tool is not None:
            r.tool.append(x.token)
        elif x.token not in self.stops:
            r.detok.add_token(x.token)
            self._say(r, r.detok.last_segment)
        if x.finish_reason:
            del self.active[x.uid]
            r.detok.finalize()
            self._say(r, r.detok.last_segment)
            now = time.perf_counter()
            r.emit({"finish": "tool_calls" if r.called else x.finish_reason, "timings": {
                "prompt_n": r.n_prompt, "prompt_ms": (r.first - r.created) * 1e3, "predicted_n": r.n_out,
                "predicted_per_second": (r.n_out - 1) / (now - r.first) if r.n_out > 1 else 0.0}})
            if r.text and not r.called and r.max_tokens > 1:  # read the history now, while the caller listens
                self.inbox.put(Request([*r.messages, {"role": "assistant", "content": r.text.strip()}], r.tools, 1, 0.0,
                                       lambda event: None, background=True))

    def _say(self, r: Request, piece: str) -> None:
        if piece:
            r.text += piece
            r.emit({"text": piece})

    def _tool_call(self, r: Request) -> None:
        raw = self.tok.decode(r.tool)
        r.tool = None
        try:
            calls = self.tok.tool_parser(raw, r.tools)
        except ValueError as exc:
            LOG.warning("unreadable tool call %r: %s", raw, exc)
            r.emit({"error": f"the model wrote an unreadable tool call: {exc}"})
            r.cancelled = True
            return
        r.called = True
        for c in calls if isinstance(calls, list) else [calls]:
            r.emit({"tool": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}})

    def _remember(self, tokens: list, cache: list) -> None:
        held = cache[0].offset  # what the cache really contains; the last sampled token may not be in it
        self.snapshots[tuple(tokens[:held])] = cache
        keep = set(self.systems.values())
        calls = [k for k in self.snapshots if k not in keep]
        for k in calls[:max(0, len(calls) - 2 * self.calls)]:
            del self.snapshots[k]


def app(engine: Engine) -> web.Application:
    ids = itertools.count(1)

    async def health(_):
        if engine.error:
            return web.json_response({"status": "failed", "error": repr(engine.error)}, status=500)
        return web.json_response({"status": "ok"} if engine.ready.is_set() else {"status": "loading"},
                                 status=200 if engine.ready.is_set() else 503)

    async def props(_):
        return web.json_response({"total_slots": engine.calls})

    async def chat(request):
        if engine.error:
            return web.json_response({"error": repr(engine.error)}, status=500)
        try:
            b = await request.json()
            messages, tools, limit = b["messages"], b.get("tools") or [], int(b.get("max_tokens", 200))
            if not isinstance(messages, list) or not messages or limit < 1:
                raise ValueError("messages must be a non-empty list and max_tokens at least 1")
        except (KeyError, ValueError, TypeError) as exc:
            return web.json_response({"error": repr(exc)}, status=400)
        loop, events = asyncio.get_running_loop(), asyncio.Queue()
        r = Request(messages, tools, limit, float(b.get("temperature", 0.0)),
                    lambda e: loop.call_soon_threadsafe(events.put_nowait, e))
        stream, cid, text, calls = bool(b.get("stream")), f"kura-{next(ids)}", "", []
        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})

        async def send(delta, finish=None, **extra):
            data = {"id": cid, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
            await out.write(b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n")

        engine.submit(r)
        try:
            if stream:
                await out.prepare(request)
            while True:
                e = await events.get()
                if "error" in e:
                    if not stream:
                        return web.json_response({"error": e["error"]}, status=500)
                    await out.write(b"data: " + json.dumps({"error": e["error"]}).encode() + b"\n\n")
                    return out
                if "text" in e:
                    text += e["text"]
                    if stream:
                        await send({"content": e["text"]})
                elif "tool" in e:
                    calls.append({"index": len(calls), "id": f"{cid}-{len(calls)}", "type": "function", "function": e["tool"]})
                    if stream:
                        await send({"tool_calls": [calls[-1]]})
                else:
                    break
            if stream:
                await send({}, e["finish"], timings=e["timings"])
                await out.write(b"data: [DONE]\n\n")
                return out
            return web.json_response({"id": cid, "object": "chat.completion", "timings": e["timings"], "choices": [
                {"index": 0, "finish_reason": e["finish"],
                 "message": {"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})}}]})
        except ConnectionError:
            LOG.info("caller left")
            return out
        finally:
            r.cancelled = True  # no effect once finished; frees the place if the caller hung up

    a = web.Application(client_max_size=4 << 20)
    a.add_routes([web.get("/health", health), web.get("/props", props), web.post("/v1/chat/completions", chat)])
    return a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calls", type=int, default=8)
    ap.add_argument("--port", type=int, default=8899)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(app(Engine(a.model, a.calls)), host="127.0.0.1", port=a.port, print=None, handler_cancellation=True)


if __name__ == "__main__":
    main()
