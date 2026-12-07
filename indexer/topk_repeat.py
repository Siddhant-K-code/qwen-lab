#!/usr/bin/env python3
"""Is the top-k that picks Qwen4's attention blocks repeatable? Kernel-level test, no model needed.

Calls the same `_topk` dispatch vLLM's Qwen4 QSA indexer uses for prefill and decode (on sm_120 that is
`persistent_topk`), 20 times on fixed scores, and counts how often the chosen indices come back in the same order and
as the same set. Run inside the vLLM container on the GPU (the server can keep running; this needs under 1 GB):

  docker cp indexer/topk_repeat.py qwen4:/tmp/ && docker exec qwen4 python3 /tmp/topk_repeat.py
"""
import json

import torch
import vllm._custom_ops  # noqa: F401  registers torch.ops._C
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _TOPK_WORKSPACE_BYTES, _topk

TOKEN_TOPK, RATIO, ROWS, RUNS = 2048, 4, 64, 20
K = TOKEN_TOPK // RATIO  # 512 compressed blocks


def run(score, visible, prefill):
    ws = torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device="cuda")
    outs = []
    for _ in range(RUNS):
        idx = torch.full((score.shape[0], K), -7, dtype=torch.int32, device="cuda")
        _topk(score, visible, TOKEN_TOPK, RATIO, idx, ws, "auto", prefill)
        torch.cuda.synchronize()
        outs.append(idx.cpu())
    same_order = sum(torch.equal(o, outs[0]) for o in outs)
    same_set = sum(torch.equal(o.sort(1).values, outs[0].sort(1).values) for o in outs)
    first = outs[0][0]
    ascending = bool((first[first >= 0].diff() > 0).all())
    return {"same_order": same_order, "same_set": same_set, "runs": RUNS, "ascending": ascending}


def main():
    torch.manual_seed(0)
    print(torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
    res = []
    for prefill in (True, False):
        rows = ROWS if prefill else 8
        for blocks in (256, 512, 513, 1024, 8192):
            width = (blocks + 3) // 4 * 4
            score = torch.randn(rows, width, device="cuda")
            visible = torch.full((rows,), blocks, dtype=torch.int32, device="cuda")
            r = {"prefill": prefill, "visible_blocks": blocks, "tokens": blocks * RATIO, "scores": "distinct",
                 **run(score, visible, prefill)}
            res.append(r)
            print(json.dumps(r))
        score = torch.zeros(rows, 4096, device="cuda")
        score[:, :256] = 1.0  # 256 clear winners, 3,840 tied for the last 256 places
        visible = torch.full((rows,), 4096, dtype=torch.int32, device="cuda")
        r = {"prefill": prefill, "visible_blocks": 4096, "tokens": 4096 * RATIO, "scores": "tied at k",
             **run(score, visible, prefill)}
        res.append(r)
        print(json.dumps(r))


if __name__ == "__main__":
    main()
