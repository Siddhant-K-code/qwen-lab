
# --- appended by run_servers.sh (steps D-sorted and D-sorted-lp) ---
# The QSA top-k kernel picks the right blocks but writes them in a run-dependent order (results/indexer/topk_repeat.jsonl),
# and the sparse attention adds the blocks up in that order. Sorting each row fixes the order without changing the set.
# Rows keep the kernel's layout: valid block ids first, then -1 padding.
_unsorted_topk = _topk


def _topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, topk_backend, prefill):
    _unsorted_topk(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, topk_backend,
                   prefill)
    big = torch.iinfo(block_indices.dtype).max
    keyed = torch.where(block_indices < 0, big, block_indices).sort(dim=1).values
    block_indices.copy_(torch.where(keyed == big, -1, keyed))
