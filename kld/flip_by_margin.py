#!/usr/bin/env python3
"""Is a text's top-token flip rate just a sign of how unsure the model already is?

Bins every scored position by the reference's margin between its top two tokens (p1 - p2) and reports, per text,
how often a test config picks a different top token inside each bin. If two texts flip at different rates at the
same margin, the difference is not explained by confidence alone.

  python3 flip_by_margin.py --dir logprobs --ref bf16-auto --test fp8-auto fp8-nvfp4 --out flip_by_margin.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

BINS = (0.0, 0.05, 0.15, 0.4, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("logprobs"))
    ap.add_argument("--ref", default="bf16-auto")
    ap.add_argument("--test", nargs="+", default=["fp8-auto", "fp8-nvfp4"])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    ref = np.load(a.dir / f"{a.ref}.npz")
    windows = sorted({k.split("/")[0] for k in ref.files})
    out = {"ref": a.ref, "bins": BINS, "tests": {}}
    for label in a.test:
        run = np.load(a.dir / f"{label}.npz")
        out["tests"][label] = {}
        print(f"{label} vs {a.ref}: flip rate (positions) by reference top-1 margin")
        for w in windows:
            ids, lps, test_ids = ref[f"{w}/ids"], ref[f"{w}/lps"], run[f"{w}/ids"]
            valid = ids[:, 0] >= 0
            margin = np.exp(lps[valid, 0]) - np.exp(lps[valid, 1])
            flip = ids[valid, 0] != test_ids[valid, 0]
            cells = []
            for lo, hi in zip(BINS, BINS[1:]):
                m = (margin >= lo) & ((margin < hi) if hi < 1 else (margin <= hi))
                cells.append({"lo": lo, "hi": hi, "positions": int(m.sum()),
                              "flip": float(flip[m].mean()) if m.any() else None})
            out["tests"][label][w] = {"flip": float(flip.mean()), "bins": cells}
            print(f"  {w:<12}" + "".join(f"{100 * c['flip']:7.1f}% ({c['positions']:>5})" if c["flip"] is not None
                                         else f"{'-':>16}" for c in cells))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
