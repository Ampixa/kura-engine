#!/bin/bash
# Same live-paced calls through our engine, then llama.cpp. One at a time: they share the GPU.
# compare.sh MLX_MODEL MODEL.gguf   (needs the local kura-link working copy and ~/kura_hat)
E=$(cd "$(dirname "$0")" && pwd); L=~/github/kura-link; R=$E/runs; PY=~/kura_hat/.venv/bin/python; M=$(cd "$1" && pwd); G=$2; cd $L
$PY asr_worker.py --model $L/models/asr32m > $R/worker.log 2>&1 & W=$!
trap 'kill $W $S 2>/dev/null' EXIT
up() { for i in {1..90}; do curl -sf -m1 http://127.0.0.1:8899/health >/dev/null && nc -z 127.0.0.1 8850 2>/dev/null && return; sleep 1; done; echo "not ready"; exit 1; }
measure() { $PY capacity.py --cable 127.0.0.1:8850 --seconds 45 --plan "$2" --out $R/$1.jsonl; echo "memory: $(footprint $S 2>/dev/null | grep -m1 -oE 'Footprint: .*')"; }
echo "## ours"; $E/.venv/bin/python $E/kura_engine.py --model $M --calls 20 > $R/engine.log 2>&1 & S=$!
up; measure ours 1:local-plain,4:local-plain,8:local-plain,12:local-plain,16:local-plain,20:local-plain; kill $S; wait $S 2>/dev/null; sleep 3
echo "## llama.cpp"; llama-server -m $G --host 127.0.0.1 --port 8899 -c 65536 -np 16 -ngl 99 -fa on -t 4 -tb 4 --no-kv-unified --cache-ram 0 --ctx-checkpoints 4 --reasoning off --jinja --seed 0 > $R/llm.log 2>&1 & S=$!
up; measure llama 1:local-plain,4:local-plain,8:local-plain,12:local-plain,16:local-plain
grep -E 'ERROR|WARN' $R/engine.log | head
