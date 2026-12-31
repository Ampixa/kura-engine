# kura-engine

Our own LLM server for Kura phone calls, for Macs with Apple silicon. It runs Gemma-4 E4B on MLX, with no llama.cpp.

**Status: experimental, not for live calls yet.** It has not been tested with real phone audio, voice output or long runs.

## Results (M4 Pro, 24 GB, 2026-12-31)

Live-paced computer-generated Nepali callers with speech recognition running and Kura's real prompt. Time from the end of the caller's
speech to the first 20 characters of the reply, typical / 95% within, both engines without early start, 5 to 90 turns per row:

| Calls | kura-engine | llama.cpp |
|---:|---:|---:|
| 1 | 307 / 394 ms | 275 / 299 ms |
| 4 | 287 / 480 ms | 302 / 517 ms |
| 8 | 264 / 308 ms | 302 / 744 ms |
| 12 | 259 / 321 ms | 656 / 1083 ms |
| 16 | 248 / 299 ms | 880 / 1313 ms |
| 20 | 252 / 303 ms | not run |

These callers are spread out. If everyone finishes speaking at the same instant (`check_burst.py`), the first word takes, typical / slowest:
8 callers 0.36 / 0.57 s, 12 callers 0.5 / 0.9 s, 20 callers 0.8 / 1.9 s.

Memory: 5.6 GB when started for 8 calls, 7.3 GB for 20, plus table pages that macOS can take back.

Rupee amounts repeated wrongly, out of 162 (one sentence pattern, typed text): kura-engine 0, llama.cpp 1. The ready-made
`Anotos/Gemma-4-E4B-Heretic-MLX-4bit` weights got 26 wrong, so use `convert_gguf.py`.

## How it works

- **One pass for everyone** (`lanes.py`): new words are read in the same GPU pass that writes the other callers' replies.
- **Nothing is read twice:** the system prompt and tools are shared, and each caller's memory is kept between turns.
- **The per-layer word table stays on disk.** It is about half of the model, and each token needs one row of it.
- **Do not use early start** (sending half-finished sentences): it filled most of the GPU's time and made replies slower.
- It speaks the part of the OpenAI chat API that Kura uses, including streaming and tool calls.

MLX does the GPU maths. `mlx-lm` only provides the model's layers, the tokenizer and the tool-call parser. There is no
authentication, so it only listens on this Mac.

## Run

```bash
uv venv --python 3.12 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python convert_gguf.py MODEL.gguf MLX_MODEL_DIR models/kura-e4b-q4km
.venv/bin/python kura_engine.py --model models/kura-e4b-q4km --calls 8      # port 8899
```

## Files

| File | What it does |
|---|---|
| `kura_engine.py` | the server: who is read, who writes, and the API |
| `lanes.py` | the GPU side: one memory lane per caller |
| `convert_gguf.py` | converts a Q4_K_M GGUF to MLX and compares every tensor with the original |
| `check_lanes.py` | word scores against the plain model, with callers joining and leaving. Run after every change |
| `check_amounts.py` | does the reply repeat the caller's rupee amount correctly? Run after every change |
| `check_engine.py` | replies alone, together and against the plain model; tool calls |
| `check_burst.py` | everyone speaks at once, three turns with history |
| `compare.sh` | live-paced calls through this engine, then llama.cpp |

`check_amounts.py dump` needs `~/kura_hat`, and `compare.sh` also needs the local `~/github/kura-link` working copy.
Models and results (`models/`, `runs/`) stay out of Git.
