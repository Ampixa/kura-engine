"""Worst case: N callers all finish speaking at the same instant, for three turns, each with their own history.

check_burst.py N... (server on 8899, needs runs/amounts.json). First words come from the stream, as a caller would get them."""
import json
import sys
import threading
import time
import urllib.request

d = json.load(open("runs/amounts.json"))
MORE = ["मेरो फोन नम्बर नौ आठ चार एक दुई तीन चार पाँच छ सात हो।", "हजुर, अनि यो कहिले सम्म आउँछ?"]


def turn(messages):
    q = urllib.request.Request("http://127.0.0.1:8899/v1/chat/completions", json.dumps(
        {"messages": messages, "tools": d["tools"], "max_tokens": 80, "stream": True}).encode(), {"Content-Type": "application/json"})
    t, first, text, info = time.perf_counter(), None, "", {}
    with urllib.request.urlopen(q, timeout=120) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            e = json.loads(line[6:])
            if "error" in e:
                raise RuntimeError(e["error"])
            delta = e["choices"][0]["delta"]
            first = first or time.perf_counter() - t
            text += delta.get("content") or ""
            info = e.get("timings") or info
    return first * 1e3, text, info


for n in map(int, sys.argv[1:]):
    talks = [list(d["rows"][i * 7 % 162]["messages"]) for i in range(n)]
    for k in range(3):
        out = [None] * n
        ts = [threading.Thread(target=lambda i=i: out.__setitem__(i, turn(talks[i]))) for i in range(n)]
        [t.start() for t in ts], [t.join() for t in ts]
        if None in out:
            sys.exit("FAILED: a caller got no reply")
        first = sorted(o[0] for o in out)
        print(f"{n:3} at once, turn {k + 1}: first word typical {first[n // 2]:4.0f} ms, slowest {first[-1]:4.0f} ms; new tokens read, most "
              f"{max(o[2]['prompt_n'] for o in out):3}; tokens/s slowest {min(o[2]['predicted_per_second'] for o in out):3.0f}", flush=True)
        if k < 2:
            for m, o in zip(talks, out):
                m += [{"role": "assistant", "content": o[1].strip()}, {"role": "user", "content": MORE[k]}]
            time.sleep(.3)
