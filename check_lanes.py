"""Is lanes.py the same model? Feeds identical tokens to it and to the plain mlx-lm model and compares the word scores.

Callers have different lengths, join while others are writing, leave, are set aside and brought back, and take tokens back.
The plain model read in one go and read in pieces gives the size of ordinary rounding differences.
check_lanes.py MODEL (needs runs/amounts.json)
"""
import json
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from lanes import TRIM, Lanes

WRITE = 24
path = sys.argv[1]
d = json.load(open("runs/amounts.json"))


def texts(tok):
    talk = [{"role": "user", "content": "मेरो फोन नम्बर नौ आठ चार एक हो।"}, {"role": "assistant", "content": "हजुर, धन्यवाद। अरू के सहयोग गरौं?"}]
    out = []
    for i, turns in ((3, 0), (50, 9), (90, 2), (130, 0), (160, 30)):
        m = d["rows"][i]["messages"]
        out.append(list(tok.apply_chat_template([m[0], *talk * turns, *m[1:]], tools=d["tools"], add_generation_prompt=True, enable_thinking=False)))
    return out


def compare(name, got, want):
    diff = mx.abs(got - want).max(axis=-1)
    top = mx.sort(want, axis=-1)[:, -2:]
    gap = top[:, 1] - top[:, 0]
    same = got.argmax(-1) == want.argmax(-1)
    missed = [round(g, 2) for g, s in zip(gap.tolist(), same.tolist()) if not s]
    print(f"{name:34} same word {sum(same.tolist()):4} of {len(missed) + sum(same.tolist())}  score difference: typical {mx.median(diff).item():.2f}, "
          f"largest {diff.max().item():.2f}  score gap where the word differs: {missed}")
    return sum(same.tolist()) / got.shape[0]


model, tok = load(path)
prompts = texts(tok)
print("prompt lengths", [len(p) for p in prompts])
forced, truth, pieces = [], [], []
for p in prompts:  # the plain model writes; both are then judged on these same tokens
    c = make_prompt_cache(model)
    for j in range(0, len(p), 512):
        y = model(mx.array([p[j:j + 512]]), cache=c)[0, -1]
        mx.eval(y, [x.state for x in c])
    out, rows = [], []
    for _ in range(WRITE):
        rows.append(y.astype(mx.float32))
        out.append(y.argmax().item())
        y = model(mx.array([[out[-1]]]), cache=c)[0, -1]
    forced.append(out)
    pieces.append(mx.stack(rows))
    full = model(mx.array([p + out]))[0, len(p) - 1:len(p) + WRITE - 1].astype(mx.float32)
    truth.append(full)
    mx.eval(pieces[-1], full)
floor = compare("plain in pieces vs in one go", mx.concatenate(pieces), mx.concatenate(truth))
del model, c, y
mx.clear_cache()

L = Lanes(path, 6)
got = [[] for _ in prompts]
where, snaps = {}, {}


def one(k, i, tokens, chunk):
    """Read `tokens` for prompt i in scratch row k while everyone else keeps writing."""
    for j in range(0, len(tokens), chunk):
        done = j + chunk >= len(tokens)
        order = sorted(where, key=where.get)
        writing = [forced[w][len(got[w]) - 1] for w in order]
        s = L.step(writing, [(k, tokens[j:j + chunk], done)])
        if s is not None:
            s = s.astype(mx.float32)
            mx.eval(s)
        for n, w in enumerate(order):
            got[w].append(s[n])
            if len(got[w]) == WRITE:
                retire(w)
        if done:
            got[i].append(s[-1])
            where[i] = L.join(k)


def retire(w):
    row = where.pop(w)
    snaps[w] = L.park(row)
    last = L.n - 1
    L.leave(row)
    for o in where:
        if where[o] == last:
            where[o] = row


for i, p in enumerate(prompts):
    L.tokens[L.scratch(i % 4)] = []
    one(i % 4, i, p, (128, 97, 128, 61, 128)[i])
while where:
    order = sorted(where, key=where.get)
    s = L.step([forced[w][len(got[w]) - 1] for w in order], []).astype(mx.float32)
    mx.eval(s)
    for n, w in enumerate(order):
        got[w].append(s[n])
    for w in order:
        if len(got[w]) == WRITE:
            retire(w)
ok = compare("lanes vs plain in one go", mx.stack([y for g in got for y in g]), mx.concatenate(truth))

again = []  # bring each caller back, take back everything after the prompt's last token but `back`, and read it again
for w, back in zip(snaps, (23, TRIM, 60, 100, TRIM)):
    all_tokens = prompts[w] + forced[w]
    snap = snaps[w]
    keep = len(snap.tokens) - back
    L.load(L.scratch(0), snap, keep)
    rest = all_tokens[keep:len(prompts[w]) + WRITE - 1]
    s = L.step([], [(0, rest, True)])[0].astype(mx.float32)
    mx.eval(s)
    again.append((s, truth[w][-1]))
ok2 = compare("after taking tokens back", mx.stack([a for a, _ in again]), mx.stack([b for _, b in again]))
print("GPU memory", round(mx.get_active_memory() / 1e9, 2), "GB")
sys.exit(0 if ok >= floor - 0.03 and ok2 == 1 else "FAILED: differs more than ordinary rounding")
