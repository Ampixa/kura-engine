#!/bin/zsh
# Same live-paced calls through our engine, then llama.cpp. One at a time: they share the GPU.
set -u
L=~/github/kura-link; E=~/github/kura-engine; R=$E/runs; PY=~/kura_hat/.venv/bin/python; cd $L
M=$(grep '^/' $R/dl.log); G=$(echo ~/.cache/huggingface/hub/models--llmfan46*/snapshots/1465f37b*/*Q4_K_M.gguf)
$PY asr_worker.py --model $L/models/asr32m > $R/worker.log 2>&1 & W=$!
trap 'kill $W ${S:-} 2>/dev/null' EXIT
wait_up() { for i in {1..90}; do curl -sf -m1 http://127.0.0.1:8899/health >/dev/null && nc -z 127.0.0.1 8850 && return; sleep 1; done; echo "not ready"; exit 1; }
measure() { $PY capacity.py --cable 127.0.0.1:8850 --seconds 40 --plan $2 --out $R/$1.jsonl; }
echo "## ours"; $E/.venv/bin/python $E/kura_engine.py --model $M --calls 12 > $R/engine.log 2>&1 & S=$!
wait_up; measure ours 1:local-head,4:local-head,8:local-head,12:local-head; kill $S; wait $S 2>/dev/null; sleep 3
echo "## llama.cpp"; llama-server -m $G --host 127.0.0.1 --port 8899 -c 65536 -np 8 -ngl 99 -fa on -t 4 -tb 4 --no-kv-unified --cache-ram 0 --ctx-checkpoints 4 --reasoning off --jinja --seed 0 > $R/llm.log 2>&1 & S=$!
wait_up; measure llama 1:local-head,4:local-head,8:local-head
echo done
