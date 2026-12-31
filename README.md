# kura-engine

Our own LLM server for Kura phone calls, for Macs with Apple silicon. It runs Gemma-4 E4B on MLX, with no llama.cpp.

**Status: experimental, not for live calls yet.** Rupee amounts repeated wrongly, out of 162 (`check_amounts.py`):

| Engine and model file | Wrong |
|---|---:|
| kura-engine, weights converted from the GGUF with `convert_gguf.py` | 0 |
| llama.cpp, the GGUF itself | 1 |
| kura-engine, the ready-made `Anotos/Gemma-4-E4B-Heretic-MLX-4bit` | 26 |

So use the converted weights, not the ready-made file. Only one sentence pattern has been tested, with typed text.

## How it works

- One GPU thread runs all calls as one batch, and callers can join or leave at any token.
- The system prompt and tools are read once and shared by all callers.
- After each reply, the call's history is read in the background, so the next turn only reads the caller's new words.
- It speaks the part of the OpenAI chat API that Kura uses, including streaming and tool calls.

`mlx-lm` still provides the model code and the batching. It has no authentication, so it only listens on this Mac.

## Run

```bash
uv venv --python 3.12 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python convert_gguf.py MODEL.gguf MLX_MODEL_DIR models/kura-e4b-q4km
.venv/bin/python kura_engine.py --model models/kura-e4b-q4km --calls 8      # port 8899
```

## Files

| File | What it does |
|---|---|
| `kura_engine.py` | the server |
| `convert_gguf.py` | converts a Q4_K_M GGUF to MLX and compares every tensor with the original |
| `check_engine.py` | short test: replies alone, batched and against the plain model; tool calls |
| `check_amounts.py` | does the reply repeat the caller's rupee amount correctly? 162 amounts, Kura's real prompt |
| `bench_engines.py` | raw MLX speed at 1 to 12 calls |
| `compare.sh` | live-paced calls through this engine, then llama.cpp |

`check_amounts.py dump` needs `~/kura_hat`, and `compare.sh` also needs the local `~/github/kura-link` working copy.
Models and results (`models/`, `runs/`) stay out of Git.
