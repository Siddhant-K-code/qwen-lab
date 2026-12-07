#!/usr/bin/env bash
# Restart the box's vLLM server in each configuration and collect what experiments C, D and E need.
# Runs on the laptop: the box is reached as ssh host $Q4_SSH_HOST (default q4), and the server as http://127.0.0.1:18000 through the tunnel.
#
#   ./run_servers.sh D-default D-aggregate D-invariant D-sorted D-sorted-lp D-stable D-stable-lp E-fp8-nvfp4 E-fp8-fp8 E-fp8-auto E-bf16-auto
set -euo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")"
SSH=(ssh ${Q4_SSH_CONFIG:+-F "$Q4_SSH_CONFIG"} "${Q4_SSH_HOST:-q4}")
URL=http://127.0.0.1:18000
R=results
PY=(uv run -q --with numpy python)
WIN=$R/kld/windows.json
CACHE=$R/wiki_corpus.txt
mkdir -p "$R/kld/logprobs" "$R/indexer" "$R/routing"
# Prompt logprobs over 32K tokens need small prefill chunks (8,192 x 248K-vocab fp32 logits is 8 GB). Routed-expert
# capture requires prefix caching; prompt-logprob requests skip cache reads anyway, and every routed text is distinct.
E_EXTRA="--max-num-batched-tokens 2048 --enable-return-routed-experts"
# BF16: 66 GiB on the GPU, and its n-gram table takes 64 GiB of host RAM (FP8's: 33 GiB). The box has 70 GB, so the
# table stays in the checkpoint files and rows are read from disk.
BF16_EXTRA="$E_EXTRA --engram-config.disk_offload true"
# Patched top-k: the image's QSA indexer with indexer/<name>_topk.py appended, mounted over the original.
QSA=/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
SORTED="-v /data/qsa_indexer_sorted.py:$QSA:ro"
STABLE="-v /data/qsa_indexer_stable.py:$QSA:ro"

restart() {  # env assignments for /data/serve.sh
  echo "== restart: $*"
  "${SSH[@]}" "env $* /data/serve.sh"
  for i in $(seq 1 240); do
    if curl -sf "$URL/v1/models" >/dev/null; then echo "   up after $((i * 5))s"; return 0; fi
    if ! "${SSH[@]}" 'docker ps -q -f name=^qwen4$' | grep -q .; then
      "${SSH[@]}" 'docker logs --tail 40 qwen4' || true; echo "   container died"; return 1
    fi
    sleep 5
  done
  echo "   not up after 1200s"; return 1
}

e_collect() {  # label: logprobs (twice for the first config, as a noise floor) and routes
  local label=$1
  [ -f "$WIN" ] || "${PY[@]}" kld/collect_logprobs.py --url $URL --make-windows --windows "$WIN" --cache "$CACHE"
  "${PY[@]}" kld/collect_logprobs.py --url $URL --windows "$WIN" --label "$label" --out $R/kld/logprobs
  [ "${2:-}" = repeat ] && "${PY[@]}" kld/collect_logprobs.py --url $URL --windows "$WIN" --label "$label-rerun" --out $R/kld/logprobs
  (cd routing && "${PY[@]}" collect.py --url $URL --texts ../$R/routing/texts.json --out ../$R/routing/$label)
}

patch_topk() {  # sorted | stable
  "${SSH[@]}" "docker run --rm --entrypoint cat vllm/vllm-openai:qwen4 $QSA > /data/qsa_indexer_$1.py &&
    cat >> /data/qsa_indexer_$1.py" < indexer/$1_topk.py
}

if [ "${1:-}" != _one ]; then  # each step in its own process, so one failure does not stop the rest
  for step in "$@"; do
    echo "== $(date '+%H:%M:%S') step $step"
    "$SELF" _one "$step" || echo "== step $step FAILED ($?)"
  done
  exit 0
fi
step=$2
  case $step in
    D-default)
      (cd indexer && python3 determinism.py --url $URL --label default --cache ../$CACHE --out ../$R/indexer/determinism.jsonl) ;;
    D-aggregate)
      (cd indexer && for s in 0 1 2; do
         python3 aggregate.py --url $URL --seed-ids $s --cache ../$CACHE --out ../$R/indexer/aggregate.$s.jsonl \
           > ../$R/indexer/aggregate.$s.log 2>&1 &
       done; wait) ;;
    D-invariant)
      restart 'ENVS="-e VLLM_BATCH_INVARIANT=1"' ;
      (cd indexer && python3 determinism.py --url $URL --label batch-invariant --cache ../$CACHE --out ../$R/indexer/determinism.jsonl) ;;
    D-sorted)
      patch_topk sorted && restart "ENVS=\"$SORTED\"" &&
      (cd indexer && python3 determinism.py --url $URL --label sorted-topk --cache ../$CACHE --out ../$R/indexer/determinism.jsonl) ;;
    D-stable)  # the greedy test again, with the tie-stable top-k
      patch_topk stable && restart "ENVS=\"$STABLE\"" &&
      (cd indexer && python3 determinism.py --url $URL --label stable-topk --cache ../$CACHE --out ../$R/indexer/determinism.jsonl) ;;
    D-sorted-lp)  # E's noise-floor pair again, with sorted top-k
      patch_topk sorted && restart MTP=0 KV=nvfp4 "EXTRA=\"$E_EXTRA\"" "ENVS=\"$SORTED\"" &&
      for l in sorted-fp8-nvfp4 sorted-fp8-nvfp4-rerun; do
        "${PY[@]}" kld/collect_logprobs.py --url $URL --windows "$WIN" --label $l --out $R/kld/logprobs
      done ;;
    D-stable-lp)  # the same pair with a deterministic, tie-stable top-k in place of the kernel
      patch_topk stable && restart MTP=0 KV=nvfp4 "EXTRA=\"$E_EXTRA\"" "ENVS=\"$STABLE\"" &&
      for l in stable-fp8-nvfp4 stable-fp8-nvfp4-rerun; do
        "${PY[@]}" kld/collect_logprobs.py --url $URL --windows "$WIN" --label $l --out $R/kld/logprobs
      done ;;
    E-fp8-nvfp4) restart MTP=0 KV=nvfp4 "EXTRA=\"$E_EXTRA\"" && e_collect fp8-nvfp4 repeat ;;
    E-fp8-fp8)   restart MTP=0 KV=fp8 "EXTRA=\"$E_EXTRA\"" && e_collect fp8-fp8 ;;
    E-fp8-auto)  restart MTP=0 KV=auto "EXTRA=\"$E_EXTRA\"" && e_collect fp8-auto ;;
    E-bf16-auto) restart MODEL=Qwen4-35B-A3B MTP=0 KV=auto MAXLEN=65536 SEQS=16 "EXTRA=\"$BF16_EXTRA\"" && e_collect bf16-auto repeat ;;
    E-bf16-nvfp4) restart MODEL=Qwen4-35B-A3B MTP=0 KV=nvfp4 MAXLEN=65536 SEQS=16 "EXTRA=\"$BF16_EXTRA\"" && e_collect bf16-nvfp4 ;;
    S-default) restart ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
