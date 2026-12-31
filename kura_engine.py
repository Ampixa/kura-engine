"""Kura Engine: a phone-call LLM server on MLX.

One GPU thread runs every call in one batch. Three things make it fit calls:
  * the system prompt and tools are read once and shared by all callers;
  * a caller's memory is set aside after each reply, so the next turn only reads their new words;
  * new words are read in the same pass that writes everyone else's replies (see lanes.py).

Speaks the part of the OpenAI chat API that Kura uses. It has no authentication: keep it on loopback.
"""
import argparse
import asyncio
import itertools
import json
import logging
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from aiohttp import web

from lanes import CHUNK, SCRATCH, TRIM, Lanes, Snapshot

LOG = logging.getLogger("kura_engine")
STOP_TEXT = ("<eos>", "<turn|>", "<|tool_response>")
MAX_SYSTEMS = 4  # system prompts kept in memory


@dataclass
class Request:
    messages: list
    tools: list
    max_tokens: int
    temperature: float
    emit: object  # called on the GPU thread with one dict per event
    cancelled: bool = False
    created: float = field(default_factory=time.perf_counter)
    first: float | None = None
    n_prompt: int = 0
    n_out: int = 0
    tool: list | None = None  # token ids of a tool call being written
    called: bool = False
    detok: object = None
    system: tuple = ()
    todo: list = field(default_factory=list)  # tokens still to be read
    next: int = 0  # the last word written, not yet in memory


def shared(a: list, b: list) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


class Engine:
    def __init__(self, path: str, calls: int) -> None:
        self.path, self.calls = path, calls
        self.inbox: queue.Queue = queue.Queue()
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self.system_ids: OrderedDict = OrderedDict()  # system prompt + tools -> the tokens all its callers share
        self.systems: dict[tuple, Snapshot] = {}
        self.parked: list[Snapshot] = []  # callers who are talking or listening, oldest first
        self.waiting: list[Request] = []
        self.reading: dict[int, Request | tuple] = {}  # scratch row -> a request, or the tokens of a system prompt
        self.writing: list[Request] = []  # same order as the rows in Lanes
        threading.Thread(target=self._thread, daemon=True, name="gpu").start()

    # --- called from any thread
    def submit(self, r: Request) -> None:
        self.inbox.put(r)

    # --- GPU thread
    def _thread(self) -> None:
        try:
            self.lanes = Lanes(self.path, self.calls)
            self.tok = self.lanes.tok
            self.stops = {self.tok.convert_tokens_to_ids(t) for t in STOP_TEXT}
            self.tool_start = self.tok.convert_tokens_to_ids(self.tok.tool_call_start)
            self.tool_end = self.tok.convert_tokens_to_ids(self.tok.tool_call_end)
            self.ready.set()
            while True:
                self._intake()
                self._start()
                if self.reading or self.writing:
                    self._step()
        except BaseException as exc:
            self.error = exc
            LOG.exception("engine stopped")
            self.ready.set()
            left = [*self.waiting, *self.writing, *(r for r in self.reading.values() if isinstance(r, Request))]
            while True:  # also answers requests that arrive later
                for r in left:
                    r.emit({"error": f"engine stopped: {exc!r}"})
                left = [self.inbox.get()]

    def _intake(self) -> None:
        busy = self.waiting or self.reading or self.writing
        new = [] if busy else [self.inbox.get()]
        while not self.inbox.empty():
            new.append(self.inbox.get())
        for r in new:
            try:
                self._prepare(r)
                self.waiting.append(r)
            except Exception as exc:  # one bad request must not take the other calls down
                LOG.exception("request refused")
                r.emit({"error": repr(exc)})
        self.waiting = [r for r in self.waiting if not r.cancelled]
        for k in [k for k, r in self.reading.items() if isinstance(r, Request) and r.cancelled]:
            del self.reading[k]
        for row in reversed([i for i, r in enumerate(self.writing) if r.cancelled]):
            self._leave(row)

    def _render(self, messages: list, tools: list) -> list:
        return list(self.tok.apply_chat_template(messages, tools=tools or None, add_generation_prompt=True, enable_thinking=False))

    def _prepare(self, r: Request) -> None:
        r.todo, r.detok = self._render(r.messages, r.tools), self.tok.detokenizer
        head = [m for m in r.messages[:1] if m["role"] == "system"]
        key = json.dumps([head, r.tools], sort_keys=True)
        if key not in self.system_ids:  # the part that is the same whatever the caller says
            a, b = (self._render([*head, {"role": "user", "content": c}], r.tools) for c in ("a", "7"))
            self.system_ids[key] = tuple(a[:shared(a, b)])
        self.system_ids.move_to_end(key)
        r.system = self.system_ids[key]

    def _start(self) -> None:
        """Give waiting callers a scratch row, starting from the most that is already in memory."""
        for r in list(self.waiting):
            free = [k for k in range(SCRATCH) if k not in self.reading]
            requests = sum(isinstance(x, Request) for x in self.reading.values())
            if not free:
                return
            row = self.lanes.scratch(free[0])
            if r.system not in self.systems:  # read it once; everyone who needs it waits
                if r.system not in self.reading.values():
                    self.lanes.tokens[row] = []
                    self.reading[free[0]] = r.system
                continue
            if len(self.writing) + requests >= self.calls:
                return
            limit = len(r.todo) - 1  # at least one token must be read to get the first word
            best, keep = self.systems[r.system], min(len(r.system), limit)
            for s in self.parked:
                n = min(shared(s.tokens, r.todo), limit)
                if n > keep and len(s.tokens) - n <= TRIM:
                    best, keep = s, n
            if len(best.tokens) - keep > TRIM:
                raise RuntimeError("the system prompt is longer than the text that contains it")
            self.lanes.load(row, best, keep)
            self.parked = [s for s in self.parked if s is not best]  # replaced when this reply ends
            r.todo, r.n_prompt = r.todo[keep:], len(r.todo) - keep
            self.waiting.remove(r)
            self.reading[free[0]] = r

    def _step(self) -> None:
        n = len(self.writing)
        # The GPU works in blocks of 32 tokens, so fill one up. With nobody writing, nobody is held up by bigger ones.
        room = CHUNK if not n else 32 - n if n <= 24 else 64 - n
        parts, ends = [], []
        for k, r in sorted(self.reading.items(), key=lambda x: not isinstance(x[1], Request)):  # callers before system prompts
            if room <= 0:
                break
            is_call = isinstance(r, Request)
            todo = r.todo if is_call else r[len(self.lanes.tokens[self.lanes.scratch(k)]):]
            new = list(todo[:min(room, CHUNK)])
            done = is_call and len(new) == len(todo)
            if is_call:
                r.todo = r.todo[len(new):]
            room -= len(new)
            parts.append((k, new, done))
            if done:
                ends.append((k, r))
        scores = self.lanes.step([r.next for r in self.writing], parts)
        if scores is not None:
            words = self.lanes.pick(scores, [r.temperature for r in [*self.writing, *(r for _, r in ends)]])
            for k, r in ends:
                del self.reading[k]
                self.lanes.join(k)
                self.writing.append(r)
            for row in reversed([i for i, (r, w) in enumerate(zip(list(self.writing), words)) if self._word(r, w)]):
                self._leave(row)
        for k, r in list(self.reading.items()):
            row = self.lanes.scratch(k)
            if not isinstance(r, Request) and len(self.lanes.tokens[row]) == len(r):
                self.systems[r] = self.lanes.park(row)
                del self.reading[k]
                keep = list(dict.fromkeys(reversed(self.system_ids.values())))[:MAX_SYSTEMS]
                needed = {x.system for x in self.waiting}
                self.systems = {t: s for t, s in self.systems.items() if t in keep or t in needed}

    def _leave(self, row: int) -> None:
        """The reply is over or was interrupted: set the caller's memory aside for their next turn."""
        self.parked = [*self.parked, self.lanes.park(row)][-(self.calls + 2):]
        self.lanes.leave(row)
        last = self.writing.pop()
        if row < len(self.writing):
            self.writing[row] = last

    def _word(self, r: Request, word: int) -> bool:
        """Pass one word on to the caller. True when the reply is over."""
        r.first = r.first or time.perf_counter()
        r.n_out += 1
        r.next = word
        if word == self.tool_start:
            r.tool = []
        elif word == self.tool_end and r.tool is not None:
            if not self._tool_call(r):
                return True
        elif r.tool is not None:
            r.tool.append(word)
        elif word not in self.stops:
            r.detok.add_token(word)
            self._say(r, r.detok.last_segment)
        if word not in self.stops and r.n_out < r.max_tokens:
            return False
        r.detok.finalize()
        self._say(r, r.detok.last_segment)
        now = time.perf_counter()
        r.emit({"finish": "tool_calls" if r.called else "stop" if word in self.stops else "length", "timings": {
            "prompt_n": r.n_prompt, "prompt_ms": (r.first - r.created) * 1e3, "predicted_n": r.n_out,
            "predicted_per_second": (r.n_out - 1) / (now - r.first) if r.n_out > 1 else 0.0}})
        return True

    def _say(self, r: Request, piece: str) -> None:
        if piece:
            r.emit({"text": piece})

    def _tool_call(self, r: Request) -> bool:
        raw = self.tok.decode(r.tool)
        r.tool = None
        try:
            calls = self.tok.tool_parser(raw, r.tools)
        except ValueError as exc:
            LOG.warning("unreadable tool call %r: %s", raw, exc)
            r.emit({"error": f"the model wrote an unreadable tool call: {exc}"})
            return False
        r.called = True
        for c in calls if isinstance(calls, list) else [calls]:
            r.emit({"tool": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}})
        return True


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
