"""Does the reply repeat the caller's rupee amount correctly? Kura's real prompt, 162 amounts.

dump FILE | ask FILE OUT (server on 8899) | plain FILE OUT MODEL (no engine: full prompt from scratch) | score FILE OUT...
"""
import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

D = "एक दुई तीन चार पाँच छ सात आठ नौ".split()


def dump(out):
    sys.path.insert(0, str(Path.home() / "kura_hat/src"))
    from kura_hat.modes import get_mode
    from kura_hat.prompts import build_messages
    from kura_hat.workflow import ALL_TOOLS
    system = get_mode("khalti").system_prompt
    rows = [{"a": a, "b": b, "hundred": h, "messages": build_messages(
        [], f"मैले हिजो {D[a]} हजार {D[b]} {'सय ' if h else ''}रुपैया bank बाट load गरेको थिएँ अहिलेसम्म आएन", [], {"system_prompt": system})}
        for h in (0, 1) for a in range(9) for b in range(9)]
    Path(out).write_text(json.dumps({"tools": ALL_TOOLS, "rows": rows}, ensure_ascii=False))


def ask(src, out):
    d = json.loads(Path(src).read_text())

    def one(r):
        body = {"messages": r["messages"], "tools": d["tools"], "max_tokens": 80, "temperature": 0, "seed": 0}
        q = urllib.request.Request("http://127.0.0.1:8899/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(q, timeout=120))["choices"][0]["message"].get("content") or ""
    one(d["rows"][0])
    with ThreadPoolExecutor(8) as pool:
        Path(out).write_text(json.dumps(list(pool.map(one, d["rows"])), ensure_ascii=False))


def plain(src, out, model):
    from mlx_lm import generate, load
    m, t = load(model)
    t.add_eos_token("<turn|>")
    d = json.loads(Path(src).read_text())
    Path(out).write_text(json.dumps({i: generate(m, t, t.apply_chat_template(d["rows"][i]["messages"], tools=d["tools"], add_generation_prompt=True,
                                     enable_thinking=False), max_tokens=80) for i in range(0, 162, 12)}, ensure_ascii=False))


def score(src, *outs):
    rows = json.loads(Path(src).read_text())["rows"]
    norm = lambda s: s.replace("पाच", "पाँच").replace("तिन", "तीन").replace("छः", "छ").replace(",", "")
    for out in outs:
        got = json.loads(Path(out).read_text())
        got = got if isinstance(got, dict) else dict(enumerate(got))
        n = {"right": 0, "wrong": 0, "not repeated": 0}
        bad = []
        for i, text in got.items():
            r = rows[int(i)]
            text = norm(text)
            said = re.search(rf"({'|'.join(D)}) हजार(?: ({'|'.join(D)})(?![\u0900-\u097f])( सय)?)?", text)
            digits = re.search(r"[0-9०-९]{4,}", text)
            want = (r["a"] + 1) * 1000 + (r["b"] + 1) * (100 if r["hundred"] else 1)
            value = (int(digits[0]) if digits else (D.index(said[1]) + 1) * 1000 + ((D.index(said[2]) + 1) * (100 if said[3] else 1) if said[2] else 0)
                     if said else None)
            k = "not repeated" if value is None else "right" if value == want else "wrong"
            n[k] += 1
            if k == "wrong":
                bad.append((want, value, text[:90]))
        print(out, n)
        for b in bad[:4]:
            print("   ", *b)


globals()[sys.argv[1]](*sys.argv[2:])
