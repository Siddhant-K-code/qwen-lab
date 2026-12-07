#!/usr/bin/env bash
# Experiment B: the Qwen4#16 polling curve on every reasoning effort, then the end-of-context nudge.
set -uo pipefail
cd "$(dirname "$0")"
URL=${URL:-http://127.0.0.1:8000}
C=${C:-16}
python3 run_polling.py --url "$URL" --model qwen4-35b-a3b --efforts none,low,high,xhigh \
  --polls 0,1,2,5,10,25,50,100 --reasoning both --n 20 --concurrency "$C" --out polling.jsonl
for nudge in user system; do
  python3 run_polling.py --url "$URL" --model qwen4-35b-a3b --efforts none,high,xhigh \
    --polls 10,50 --reasoning both --n 20 --nudge "$nudge" --concurrency "$C" --out nudge.jsonl
done
echo B-DONE
