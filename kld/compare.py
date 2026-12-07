#!/usr/bin/env python3
"""Compare top-K prompt logprobs from collect_logprobs.py against a reference configuration.

For every scored position, KLD(ref || test) is computed over the reference's top-K tokens plus one bucket for the
rest of the vocabulary. A token in the reference top-K that is missing from the test top-K gets the test's K-th
logprob, an upper bound, so the KLD here is a close estimate rather than the full-vocabulary value. We also report
perplexity on the window's real next tokens (exact) and how often the two configs agree on the top token.

  python3 compare.py --dir logprobs --ref bf16-auto --out kld.json
"""
import argparse
import glob
import json
import os

import numpy as np


def kld(ref_ids, ref_lps, test_ids, test_lps):
    out = np.zeros(len(ref_ids))
    for i in range(len(ref_ids)):
        r_ok = ref_ids[i] >= 0
        if not r_ok.any():
            out[i] = np.nan
            continue
        t_map = {int(t): float(lp) for t, lp in zip(test_ids[i], test_lps[i]) if t >= 0}
        floor = min(t_map.values()) if t_map else -30.0
        p = np.exp(ref_lps[i][r_ok].astype(np.float64))
        q = np.exp(np.array([t_map.get(int(t), floor) for t in ref_ids[i][r_ok]]))
        p_tail, q_tail = max(1 - p.sum(), 1e-12), max(1 - q.sum(), 1e-12)
        out[i] = float(np.sum(p * (np.log(p) - np.log(q))) + p_tail * (np.log(p_tail) - np.log(q_tail)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="logprobs")
    ap.add_argument("--ref", default="bf16-auto")
    ap.add_argument("--out", default="kld.json")
    a = ap.parse_args()
    runs = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(os.path.join(a.dir, "*.npz")))}
    ref = runs[a.ref]
    windows = sorted({k.split("/")[0] for k in ref.files})
    rows = []
    for label, run in runs.items():
        for w in windows:
            if f"{w}/ids" not in run.files:
                continue
            actual = run[f"{w}/actual"]
            row = {"label": label, "window": w, "ppl": float(np.exp(-np.nanmean(actual)))}
            if label != a.ref:
                k = kld(ref[f"{w}/ids"], ref[f"{w}/lps"], run[f"{w}/ids"], run[f"{w}/lps"])
                k = k[~np.isnan(k)]
                top_ref, top_run = ref[f"{w}/ids"][:, 0], run[f"{w}/ids"][:, 0]
                valid = top_ref >= 0
                row.update(kld_mean=float(k.mean()), kld_median=float(np.median(k)),
                           kld_p99=float(np.percentile(k, 99)), kld_max=float(k.max()),
                           top1_agree=float((top_ref[valid] == top_run[valid]).mean()),
                           ppl_ref=float(np.exp(-np.nanmean(ref[f"{w}/actual"]))))
                row["ppl_delta_pct"] = 100 * (row["ppl"] / row["ppl_ref"] - 1)
            rows.append(row)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    with open(a.out, "w") as fh:
        json.dump({"ref": a.ref, "rows": rows}, fh, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
