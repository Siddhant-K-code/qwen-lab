"""Experiment E charts and summary: how far do FP8 weights and a quantised KV cache move the model's next-token
distribution away from BF16?

    uv run --with matplotlib --with numpy python charts_E.py --fonts DIR

Reads results/kld/logprobs/*.npz (kld/collect_logprobs.py, via run_servers.sh E-*). Every config is compared with
bf16-auto; a "<label>-rerun" file is compared with <label> instead, which gives the run-to-run noise floor. Writes
results/kld/summary.json and results/charts/kld.svg|png and kld-by-text.svg|png.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

import house as H

_spec = importlib.util.spec_from_file_location("compare", H.HERE / "kld" / "compare.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

NAMES = {
    "fp8-nvfp4": "FP8 weights, NVFP4 KV (recipe)",
    "fp8-fp8": "FP8 weights, FP8 KV",
    "fp8-auto": "FP8 weights, BF16 KV",
    "bf16-nvfp4": "BF16 weights, NVFP4 KV",
    "bf16-auto-rerun": "BF16 rerun (noise floor)",
    "fp8-nvfp4-rerun": "Recipe rerun (noise floor)",
    "sorted-fp8-nvfp4-rerun": "Recipe rerun, sorted top-k",
    "stable-fp8-nvfp4-rerun": "Recipe rerun, stable top-k",
}
ORDER = list(NAMES)


def compare_pair(ref, run):
    windows = sorted({k.split("/")[0] for k in ref.files} & {k.split("/")[0] for k in run.files})
    out = {}
    for w in windows:
        k = compare.kld(ref[f"{w}/ids"], ref[f"{w}/lps"], run[f"{w}/ids"], run[f"{w}/lps"])
        k = k[~np.isnan(k)]
        top_ref, top_run = ref[f"{w}/ids"][:, 0], run[f"{w}/ids"][:, 0]
        valid = top_ref >= 0
        ppl_ref = float(np.exp(-np.nanmean(ref[f"{w}/actual"])))
        ppl = float(np.exp(-np.nanmean(run[f"{w}/actual"])))
        out[w] = {"positions": int(len(k)), "kld_mean": float(k.mean()), "kld_p99": float(np.percentile(k, 99)),
                  "top1_flip": float(1 - (top_ref[valid] == top_run[valid]).mean()), "ppl": ppl,
                  "ppl_ref": ppl_ref, "ppl_delta_pct": 100 * (ppl / ppl_ref - 1)}
    return out


def pooled(per_window, suffix):
    """Position-weighted means over windows whose name ends with suffix ("-2k" or "-32k")."""
    ws = [v for w, v in per_window.items() if w.endswith(suffix)]
    if not ws:
        return None
    n = np.array([v["positions"] for v in ws], float)
    return {key: float(np.average([v[key] for v in ws], weights=n))
            for key in ("kld_mean", "kld_p99", "top1_flip", "ppl_delta_pct")} | {"positions": int(n.sum())}


def summarise(runs, ref_label):
    out = {"ref": ref_label, "configs": {}}
    for label, run in runs.items():
        if label == ref_label:
            continue
        base = label[:-len("-rerun")] if label.endswith("-rerun") else ref_label
        if base not in runs:
            continue
        per = compare_pair(runs[base], run)
        out["configs"][label] = {"vs": base, "windows": per, "2k": pooled(per, "-2k"), "32k": pooled(per, "-32k")}
    return out


def chart(plt, s):
    labels = [l for l in ORDER if l in s["configs"]]
    fig, axes = plt.subplots(1, 2, figsize=(H.WIDTH, 0.62 * len(labels) + 2.3), sharey=True)
    h = 0.36
    for ax, (key, title, scale) in zip(axes, (("kld_mean", "Mean KL divergence (nats)", 1),
                                              ("top1_flip", "Top token changes", 100))):
        vmax = 0
        for i, label in enumerate(labels):
            c = s["configs"][label]
            for j, (length, colour) in enumerate((("2k", H.STONE), ("32k", H.TEAL))):
                if not c.get(length):
                    continue
                v = c[length][key] * scale
                vmax = max(vmax, v)
                y = i + (j - 0.5) * h
                ax.barh(y, v, h * 0.9, color=colour if "rerun" not in label else H.TRACK,
                        edgecolor=colour if "rerun" in label else "none", linewidth=1)
                fmt = f"{v:.1f}%" if scale == 100 else (f"{v:.4f}" if v < 0.01 else f"{v:.3f}")
                ax.text(v, y, "  " + fmt, va="center", fontsize=9.5, color=H.INK)
        H.bar_axis(ax, [NAMES.get(l, l) for l in labels], xmax=vmax * 1.35 or 1, pct=False)
        if ax is axes[1]:
            ax.invert_yaxis()  # the y axis is shared, so bar_axis's inversion must happen once
        ax.set_xticks([])
        ax.set_title(title)
    from matplotlib.patches import Patch
    legend = ([Patch(color=H.STONE), Patch(color=H.TEAL)], ["2K-token windows", "32K-token windows"])
    return fig, legend


TEXTS = {"english-2k": "English Wikipedia", "chinese-2k": "Chinese Wikipedia", "maths-2k": "Maths (LaTeX)",
         "python-2k": "Python source"}


def chart_by_text(plt, s):
    """Top-token changes per 2K text for the KV cache alone, FP8 weights alone and the recipe, against the reference."""
    cfgs = [(l, c) for l, c in (("bf16-nvfp4", H.TEAL_LIGHT), ("fp8-auto", H.STONE), ("fp8-nvfp4", H.TEAL))
            if l in s["configs"]]
    texts = [t for t in TEXTS if all(t in s["configs"][l]["windows"] for l, _ in cfgs)]
    fig, ax = plt.subplots(figsize=(H.WIDTH, (0.3 * len(cfgs) + 0.1) * len(texts) + 2.0))
    h = 0.8 / max(len(cfgs), 1)
    vmax = 0
    for i, t in enumerate(texts):
        for j, (label, colour) in enumerate(cfgs):
            v = 100 * s["configs"][label]["windows"][t]["top1_flip"]
            vmax = max(vmax, v)
            y = i + (j - (len(cfgs) - 1) / 2) * h
            ax.barh(y, v, h * 0.9, color=colour)
            ax.text(v, y, f"  {v:.1f}%", va="center", fontsize=9.5, color=H.INK)
    H.bar_axis(ax, [TEXTS[t] for t in texts], xmax=vmax * 1.25, pct=False)
    ax.set_xticks([])
    ax.set_title("Next tokens that change, 2K-token windows")
    from matplotlib.patches import Patch
    legend = ([Patch(color=c) for _, c in cfgs], [NAMES[l] for l, _ in cfgs])
    return fig, legend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    ap.add_argument("--dir", type=Path, default=H.HERE / "results" / "kld")
    ap.add_argument("--ref", default="bf16-auto")
    a = ap.parse_args()
    runs = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(str(a.dir / "logprobs" / "*.npz")))}
    ref = a.ref if a.ref in runs else "fp8-auto"
    s = summarise(runs, ref)
    (a.dir / "summary.json").write_text(json.dumps(s, indent=1))
    for label, c in s["configs"].items():
        print(label, "vs", c["vs"], {k: c[k] for k in ("2k", "32k")})
    plt = H.setup_style(a.fonts)
    fig, legend = chart(plt, s)
    ref_name = "BF16 weights with a BF16 KV cache" if ref == "bf16-auto" else ref
    H.finish(fig, "kld", "Every change moves the output about as far, and they do not add up",
             f"Next-token distributions on Wikipedia, Python, Chinese and maths text, compared with {ref_name}. "
             "A 4-bit KV cache alone costs nearly as much as FP8 weights alone, and both together little more. "
             "Reruns compare one config with itself: at 32K, the indexer alone moves the recipe almost as far, "
             "and a stable top-k brings that to zero.",
             legend=legend,
             source="Qwen4-35B-A3B, BF16 and FP8 on 1x NVIDIA RTX PRO 6000, 7 Dec 2026")
    fig, legend = chart_by_text(plt, s)
    H.finish(fig, "kld-by-text", "Chinese pays the most for every shortcut",
             f"Share of positions where the most likely next token differs from {ref_name}. "
             "At the same gap between its top two tokens, Chinese still changes more often than English "
             "in every config.", legend=legend,
             source="Qwen4-35B-A3B, BF16 and FP8 on 1x NVIDIA RTX PRO 6000, 7 Dec 2026")


if __name__ == "__main__":
    main()
