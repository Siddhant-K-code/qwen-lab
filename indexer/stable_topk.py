# --- appended by run_servers.sh (step D-stable-lp) ---
# A deterministic stand-in for the QSA top-k kernel. With the order sorted (indexer/sorted_topk.py), long windows still
# differ between runs, later. The indexer score is a sum of ReLUs over heads, so exact ties (blocks at 0.0) are common,
# and the kernel breaks ties at the cutoff differently from run to run (results/indexer/topk_repeat.jsonl, "tied at k").
# Here a stable descending sort keeps the lower block id on a tie, and the chosen ids are written ascending: valid ids
# first, then -1 padding, as the kernel's consumers expect. Slower than the kernel; a test, not a fix.
_STABLE_ROWS = 256


def _topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, topk_backend, prefill):
    k = token_topk // compress_ratio
    n = min(k, logits.shape[1])
    big = torch.iinfo(block_indices.dtype).max
    cols = torch.arange(logits.shape[1], device=logits.device)
    for start in range(0, logits.shape[0], _STABLE_ROWS):
        rows = slice(start, min(start + _STABLE_ROWS, logits.shape[0]))
        live = cols[None, :] < visible_blocks[rows, None]
        scores = torch.where(live, logits[rows], float("-inf"))
        order = scores.sort(dim=1, descending=True, stable=True).indices[:, :n]
        keyed = torch.where(torch.gather(live, 1, order), order, big).sort(dim=1).values
        block_indices[rows, :n].copy_(torch.where(keyed == big, -1, keyed))
        if n < k:
            block_indices[rows, n:k].fill_(-1)
