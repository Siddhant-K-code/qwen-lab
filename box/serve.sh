#!/usr/bin/env bash
# Serve Qwen4-35B-A3B with the vLLM recipe flags for RTX PRO 6000, plus host-RAM adjustments.
#   MODEL=Qwen4-35B-A3B-FP8 KV=nvfp4 MTP=1 MAXLEN=auto SEQS=64 EXTRA="..." /data/serve.sh
set -euo pipefail
NAME=${NAME:-qwen4}
MODEL=${MODEL:-Qwen4-35B-A3B-FP8}
KV=${KV:-nvfp4}
MTP=${MTP:-1}
MAXLEN=${MAXLEN:-auto}
SEQS=${SEQS:-64}
EXTRA=${EXTRA:-}
spec=()
[ "$MTP" = 1 ] && spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":3,\"index_share_for_mtp_iteration\":true}")
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --privileged --ipc=host -p 8000:8000 \
  -e VLLM_USE_RUST_FRONTEND=${RUST:-0} ${ENVS:-} \
  -v /data/models:/models \
  vllm/vllm-openai:qwen4 \
  --model /models/$MODEL --served-model-name qwen4-35b-a3b \
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 \
  --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" --language-model-only --disable-flashinfer-autotune \
  --kv-cache-dtype "$KV" --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  "${spec[@]}" $EXTRA
echo "started $NAME ($MODEL kv=$KV mtp=$MTP); logs: docker logs -f $NAME"
