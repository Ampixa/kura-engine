"""Does the engine say what the plain model says? Same prompts, once through the server and once from scratch."""
import json
import sys
import threading
import time
import urllib.request

SYS = "You are a phone receptionist. Reply in Nepali in one or two short sentences. " * 12
ASK = ["मेरो रिचार्ज आएन, के गर्ने?", "नमस्ते, मेरो नाम राम हो।", "मेरो खाता खुल्दैन।", "Hello, I lost my card."]
TOOL = [{"type": "function", "function": {"name": "get_balance", "description": "Get the caller's account balance",
         "parameters": {"type": "object", "properties": {"phone": {"type": "string"}}, "required": ["phone"]}}}]


def chat(messages, tools=None, n=40):
    b = {"messages": messages, "max_tokens": n, **({"tools": tools} if tools else {})}
    q = urllib.request.Request("http://127.0.0.1:8899/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(q, timeout=60))
    return r["choices"][0], r["timings"]


def main():
    for _ in range(90):
        try:
            urllib.request.urlopen("http://127.0.0.1:8899/health", timeout=1)
            break
        except OSError:
            time.sleep(1)
    s = [{"role": "system", "content": SYS}]
    solo = [chat([*s, {"role": "user", "content": a}]) for a in ASK]
    together = [None] * len(ASK)
    ts = [threading.Thread(target=lambda i=i: together.__setitem__(i, chat([*s, {"role": "user", "content": ASK[i]}]))) for i in range(len(ASK))]
    [t.start() for t in ts], [t.join() for t in ts]
    talk = [*s, {"role": "user", "content": ASK[0]}, {"role": "assistant", "content": solo[0][0]["message"]["content"].strip()},
            {"role": "user", "content": "धन्यवाद। अरू के चाहिन्छ?"}]
    time.sleep(.5)
    second = chat(talk)
    c, _ = chat([{"role": "system", "content": "Use tools when they help."}, {"role": "user", "content": "What is the balance for 9800000000?"}], TOOL)
    out = {"prompts": [[*s, {"role": "user", "content": a}] for a in ASK] + [talk],
           "engine": [x[0]["message"]["content"] for x in solo] + [second[0]["message"]["content"]]}
    json.dump(out, open("runs/check.json", "w"), ensure_ascii=False)
    print("same alone and together:", [a[0]["message"]["content"] == b[0]["message"]["content"] for a, b in zip(solo, together)])
    print("second turn read", second[1]["prompt_n"], "new tokens in", round(second[1]["prompt_ms"]), "ms")
    print("tool call:", c["finish_reason"], c["message"].get("tool_calls"))


def scratch(path):
    from mlx_lm import generate, load
    m, t = load(path)
    t.add_eos_token("<turn|>")
    d = json.load(open("runs/check.json"))
    for p, e in zip(d["prompts"], d["engine"]):
        g = generate(m, t, t.apply_chat_template(p, add_generation_prompt=True, enable_thinking=False), max_tokens=40)
        print("same as plain model:", g.strip() == e.strip(), "" if g.strip() == e.strip() else f"\n  plain  {g!r}\n  engine {e!r}")


scratch(sys.argv[1]) if len(sys.argv) > 1 else main()
