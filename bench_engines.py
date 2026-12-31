"""MLX side: shared 2,200-token prompt cached once, then N calls each add 24 tokens and write 60."""
import copy
import json
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import make_prompt_cache

PREFIX, NEW, GEN = 2200, 24, 60
model, tok = load(sys.argv[1])
words = tok.encode("तपाईंको खातामा रकम आएको छैन भने कृपया आफ्नो फोन नम्बर बताउनुहोस्। ") * 200
prefix = words[:PREFIX]


def prefill():
    cache = make_prompt_cache(model)
    t = time.perf_counter()
    mx.eval(model(mx.array([prefix]), cache=cache)[:, -1])
    mx.eval([c.state for c in cache])
    return cache, time.perf_counter() - t


prefill()
base, dt = prefill()
print(json.dumps({"engine": "mlx", "prefill_tok_s": round(PREFIX / dt)}), flush=True)
for n in [1, 1, 2, 4, 8, 12]:
    gen = BatchGenerator(model, completion_batch_size=n, prefill_batch_size=n, stop_tokens=[])
    t0 = time.perf_counter()
    uids = gen.insert([words[i:i + NEW] for i in range(n)], max_tokens=[GEN] * n, caches=[copy.deepcopy(base) for _ in range(n)])
    first, count = {}, dict.fromkeys(uids, 0)
    while rs := gen.next_generated():
        now = time.perf_counter()
        for r in rs:
            first.setdefault(r.uid, now)
            count[r.uid] += 1
    end = time.perf_counter()
    gen.close()
    assert set(count.values()) <= {GEN, GEN + 1}, count
    start = max(first.values())
    print(json.dumps({"calls": n, "all_started_ms": round((start - t0) * 1e3), "tok_s_per_call": round((GEN - 1) / (end - start), 1),
                      "tok_s_total": round(n * (GEN - 1) / (end - start)), "peak_gb": round(mx.get_peak_memory() / 1e9, 1)}), flush=True)
