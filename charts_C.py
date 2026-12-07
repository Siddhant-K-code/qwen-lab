"""Experiment C: Qwen4's expert map, and how far quantisation moves it.

    uv run --with matplotlib --with numpy python charts_C.py --fonts DIR [--ref fp8-auto] [--quant-ref bf16-auto]

Reads results/routing/<label>/{routes.npz,meta.json} (routing/collect.py, one directory per server config). The map
uses --ref (FP8 weights with a BF16 KV cache by default); every other config is compared token by token with
--quant-ref (the BF16 weights, or --ref if that run is missing).
Writes results/routing/summary.json and results/charts/routing-{specialists,overlap,depth,probe,quant}.svg|png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import house as H

ROUTING = H.HERE / "results" / "routing"
LABELS = {"english": "English", "german": "German", "hindi": "Hindi", "japanese": "Japanese", "chinese": "Chinese",
          "python": "Python", "maths": "LaTeX maths", "json": "JSON tool calls"}
CONFIGS = {"bf16-auto": "BF16 weights, BF16 KV cache", "fp8-auto": "FP8 weights, BF16 KV cache",
           "fp8-fp8": "FP8 weights, FP8 KV cache", "fp8-nvfp4": "FP8 weights, NVFP4 KV cache",
           "bf16-nvfp4": "BF16 weights, NVFP4 KV cache"}
LANGS = ("english", "german", "hindi", "japanese", "chinese")
WRAPPED = {"maths": "LaTeX\nmaths", "json": "JSON\ntool calls"}
TOP_N = 32


def load(label: str):
    d = ROUTING / label
    meta = json.loads((d / "meta.json").read_text())
    npz = np.load(d / "routes.npz")
    return meta, {name: npz[t["key"]].astype(np.int64) for name, t in meta["texts"].items()}


def js_divergence(p, q):
    m = (p + q) / 2

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return (kl(p, m) + kl(q, m)) / 2


def expert_counts(arr: np.ndarray, n_experts: int) -> np.ndarray:
    """[tokens, layers, k] routes -> [layers, experts] counts."""
    t, layers, k = arr.shape
    out = np.zeros((layers, n_experts))
    for l in range(layers):
        out[l] = np.bincount(arr[:, l, :].ravel(), minlength=n_experts)
    return out


def routing_stats(meta, routes, n_experts):
    names = [n for n, t in meta["texts"].items() if t["kind"] == "domain"]
    counts = np.array([expert_counts(routes[n], n_experts) for n in names])  # domain, layer, expert
    tokens = np.array([routes[n].shape[0] for n in names], float)
    rate = counts / tokens[:, None, None]
    share = counts / counts.sum(2, keepdims=True)
    layers = counts.shape[1]
    pairs = [(a, b) for a in range(len(names)) for b in range(a + 1, len(names))]
    specialisation = [float(np.mean([js_divergence(share[a, l], share[b, l]) for a, b in pairs])) for l in range(layers)]

    def top(i, l):
        return set(np.argsort(share[i, l])[::-1][:TOP_N].tolist())

    overlap = [[float(np.mean([len(top(a, l) & top(b, l)) / TOP_N for l in range(layers)])) for b in range(len(names))]
               for a in range(len(names))]
    # Same definition as the Ergo study: preference is an expert's rate on its top domain over its summed rates on
    # all domains, so each domain counts equally whatever its token count.
    specialists = []
    for l in range(layers):
        for e in range(n_experts):
            r = rate[:, l, e]
            if r.max() < 0.10:
                continue
            i = int(r.argmax())
            specialists.append({"layer": l, "expert": e, "domain": names[i], "rate": float(r[i]),
                                "preference": float(r[i] / r.sum()), "max_other_rate": float(np.delete(r, i).max()),
                                "rates": {n: float(x) for n, x in zip(names, r)}})
    specialists.sort(key=lambda s: (-s["preference"], -s["rate"]))
    best = {}
    for s in sorted(specialists, key=lambda s: -(s["rate"] * s["preference"])):
        if s["preference"] >= 0.9:
            best.setdefault(s["domain"], s)
    strong = {n: sum(1 for s in specialists if s["domain"] == n and s["preference"] >= 0.9 and s["rate"] >= 0.5)
              for n in names}
    return {"domains": names, "tokens_per_domain": tokens.tolist(), "layers": layers, "num_experts": n_experts,
            "top_k": int(routes[names[0]].shape[2]), "specialisation_js": specialisation, "top_n": TOP_N,
            "top_overlap": overlap, "best_specialist_per_domain": best, "strong_specialists": strong,
            "specialists_top20": specialists[:20],
            "experts_used": {n: [int((counts[i, l] > 0).sum()) for l in range(layers)] for i, n in enumerate(names)}}


def probe_rates(meta, routes, experts):
    """Share of each probe's tokens routed to each (layer, expert)."""
    out = {}
    for name, t in meta["texts"].items():
        if t["kind"] != "probe":
            continue
        arr = routes[name]
        out[name] = {"group": t["group"], "tokens": int(arr.shape[0]),
                     "rate": {f"L{l}/E{e}": float((arr[:, l, :] == e).any(1).mean()) for l, e in experts}}
    return out


def notation_free_maths(meta, routes, n_experts, n=2):
    """The n experts that fire most on maths whatever the notation: highest minimum rate over the four maths probes,
    minus the highest rate on the LaTeX-without-maths and code controls."""
    maths = [n for n, t in meta["texts"].items() if t["kind"] == "probe" and n.startswith("maths:")]
    controls = [n for n in ("LaTeX without maths", "code: python", "code: javascript") if n in meta["texts"]]
    if not maths:
        return None

    def rates(name):  # layer, expert
        arr = routes[name]
        return np.array([np.bincount(arr[:, l, :].ravel(), minlength=n_experts) for l in range(arr.shape[1])]) \
            / arr.shape[0]

    score = np.min([rates(n) for n in maths], 0) - (np.max([rates(n) for n in controls], 0) if controls else 0)
    out = []
    for idx in np.argsort(score.ravel())[::-1][:n]:
        l, e = np.unravel_index(int(idx), score.shape)
        out.append({"layer": int(l), "expert": int(e), "score": float(score[l, e])})
    return out


def agreement(ref_meta, ref, meta, test):
    """Per layer: mean share of the k experts both configs pick, and share of tokens with the identical set. Also, by
    the reference's pick rank (vLLM returns picks in router-score order, strongest first), how often the test config
    drops that pick, over layers 1 and up (layer 0 sees only embeddings and never changes)."""
    overlap, identical, n = None, None, 0
    dropped, n_rank = None, 0
    for name, t in ref_meta["texts"].items():
        if name not in meta["texts"] or meta["texts"][name]["ids"] != t["ids"]:
            continue
        r = ref[name][:, 1:]
        d = np.array([(~np.any(test[name][:, 1:] == r[:, :, j:j + 1], axis=2)).sum() for j in range(r.shape[2])])
        dropped = d if dropped is None else dropped + d
        n_rank += r.shape[0] * r.shape[1]
        a, b = np.sort(ref[name], axis=2), np.sort(test[name], axis=2)
        k = a.shape[2]
        inter = np.array([[len(set(a[i, l]) & set(b[i, l])) for l in range(a.shape[1])] for i in range(a.shape[0])])
        o, s = (inter / k).sum(0), (inter == k).sum(0)
        overlap = o if overlap is None else overlap + o
        identical = s if identical is None else identical + s
        n += a.shape[0]
    return {"tokens": n, "overlap_by_layer": (overlap / n).tolist(), "identical_by_layer": (identical / n).tolist(),
            "overlap": float(overlap.sum() / n / len(overlap)), "identical": float(identical.sum() / n / len(identical)),
            "dropped_by_rank": (dropped / n_rank).tolist()}


def chart_specialists(plt, s):
    names = s["domains"]
    picks = [s["best_specialist_per_domain"][d] for d in names if d in s["best_specialist_per_domain"]]
    m = np.array([[p["rates"][n] * 100 for n in names] for p in picks])
    fig, ax = plt.subplots(figsize=(H.WIDTH, 1.6 + 0.62 * len(picks)))
    ax.grid(False)
    ax.imshow(m, cmap=H.teal_cmap(), vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(names)), [WRAPPED.get(n, LABELS.get(n, n)) for n in names])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(picks)), [f"Layer {p['layer']}, expert {p['expert']}" for p in picks])
    for i, p in enumerate(picks):
        for j, n in enumerate(names):
            v = m[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=12 if n == p["domain"] else 10.5,
                    fontweight="bold" if n == p["domain"] else "normal",
                    color="white" if v > 45 else (H.INK if v >= 10 else H.MUTED))
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(picks)), minor=True)
    ax.grid(which="minor", color=H.PAPER, linewidth=3)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    k, n = s["top_k"], s["num_experts"]
    H.finish(fig, "routing-specialists", "Qwen4 has experts that fire for one kind of text and almost nothing else",
             f"Share of each domain's tokens routed to the expert. Each token picks {k} of {n} experts, so chance is "
             f"{100 * k / n:.0f}%. {int(s['tokens_per_domain'][0]):,} tokens per domain; {CONFIGS[s['ref']]}.")
    plt.close(fig)


def chart_overlap(plt, s):
    names = s["domains"]
    m = np.array(s["top_overlap"]) * 100
    np.fill_diagonal(m, np.nan)
    fig, ax = plt.subplots(figsize=(H.WIDTH, 7.6))
    ax.grid(False)
    ax.imshow(m, cmap=H.teal_cmap(), vmin=0, vmax=80)
    ax.set_xticks(range(len(names)), [LABELS.get(n, n) for n in names])
    ax.xaxis.tick_top()
    import matplotlib.pyplot as plt_
    plt_.setp(ax.get_xticklabels(), rotation=30, ha="left", rotation_mode="anchor")
    ax.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names])
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=12,
                        fontweight="bold" if m[i, j] >= 38 else "normal",
                        color="white" if m[i, j] > 42 else (H.INK if m[i, j] >= 15 else H.INK2))
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color=H.PAPER, linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    langs = sum(1 for n in names if n in LANGS)
    ax.axhline(langs - 0.5, color=H.INK, linewidth=1.4)
    ax.axvline(langs - 0.5, color=H.INK, linewidth=1.4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    H.finish(fig, "routing-overlap", "Languages share experts. Code, maths and JSON keep their own",
             f"% of the {TOP_N} busiest experts two domains have in common, mean over all {s['layers']} layers. "
             "The black lines split human languages from the rest.")
    plt.close(fig)


def chart_depth(plt, s, full_attention):
    ys = s["specialisation_js"]
    xs = list(range(len(ys)))
    fig, ax = plt.subplots(figsize=(H.WIDTH, 4.8))
    for l in full_attention:
        ax.axvspan(l - 0.5, l + 0.5, color=H.TRACK, linewidth=0, zorder=0)
    ax.plot(xs, ys, color=H.TEAL, linewidth=2.4, solid_capstyle="round")
    ax.scatter(xs, ys, s=20, color=H.TEAL, zorder=3, edgecolor=H.PAPER, linewidth=1.2)
    hi = int(np.argmax(ys))
    ax.scatter([hi], [ys[hi]], s=60, color=H.TEAL_DARK, zorder=4, edgecolor=H.PAPER, linewidth=1.5)
    ax.annotate(f"Layer {hi}: {ys[hi]:.2f}, the widest split", (hi, ys[hi]), xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=10.5, fontweight="bold", color=H.TEAL_DARK)
    ax.set_xlabel("Layer (shaded: the 10 full-attention layers; the rest use linear attention)")
    ax.set_ylabel("Mean Jensen-Shannon divergence")
    ax.set_xlim(-0.7, len(ys) - 0.3)
    ax.set_ylim(0, max(ys) * 1.2)
    ax.grid(axis="x", visible=False)
    ax.spines["left"].set_visible(False)
    H.finish(fig, "routing-depth", "Routing splits by domain as text moves deeper",
             f"How different the {len(s['domains'])} domains' expert choices are at each layer "
             "(0 = identical, 1 = disjoint).")
    plt.close(fig)


def chart_probe(plt, s, probes):
    """Probe fire rates for the two notation-free maths experts and the LaTeX and Devanagari specialists, with controls."""
    maths_rows = [("maths: LaTeX", True), ("maths: Unicode", True), ("maths: plain English", True),
                  ("maths: Python", True), ("LaTeX without maths", False), ("code: python", False)]
    # (panel name, expert, [(probe, same subject as the expert?)])
    latex_rows = [(name, name == "maths: LaTeX") for name, _ in maths_rows]
    spec = [("Maths", sp, maths_rows) for sp in s.get("notation_free_maths") or []]
    best = s["best_specialist_per_domain"]
    spec += [
        ("LaTeX only", best.get("maths"), latex_rows),
        ("Devanagari", best.get("hindi"), [("Hindi, Devanagari", True), ("Marathi, Devanagari", True),
                                                  ("Nepali, Devanagari", True), ("Hindi, Latin letters", False),
                                                  ("English (same paragraph)", False)]),
        ("Japanese", best.get("japanese"), [("Japanese (same paragraph)", True), ("Chinese (same paragraph)", False),
                                            ("English with Chinese words", False),
                                            ("English (same paragraph)", False)]),
    ]
    panels = [(name, f"L{sp['layer']}/E{sp['expert']}", [r for r in rows if r[0] in probes])
              for name, sp, rows in spec if sp][:4]
    if not panels:
        return None
    rows = 2 if len(panels) > 2 else 1
    fig, axes = plt.subplots(rows, 2, figsize=(H.WIDTH, 3.9 * rows))
    out = {}
    for ax, (name, key, rows_) in zip(np.ravel(axes), panels):
        keys, hits = [r[0] for r in rows_], [r[1] for r in rows_]
        vals = [probes[k]["rate"][key] * 100 for k in keys]
        out[key] = dict(zip(keys, [round(v, 1) for v in vals]))
        ax.barh(range(len(keys)), [100] * len(keys), height=0.66, color=H.TRACK, zorder=0)
        ax.barh(range(len(keys)), vals, height=0.66, color=[H.TEAL if h else H.STONE for h in hits])
        H.bar_axis(ax, keys, xmax=118)
        ax.set_xticks([])
        ax.grid(False)
        l, e = key[1:].split("/E")
        ax.set_title(f"{name} (layer {l}, expert {e})")
        for i, (h, v) in enumerate(zip(hits, vals)):
            ax.text(101.5, i, f"{v:.0f}%", va="center", ha="left", fontsize=11.5 if h else 10.5,
                    fontweight="bold" if h else "normal", color=H.TEAL_DARK if h else H.INK2)
    for ax in np.ravel(axes)[len(panels):]:
        ax.set_visible(False)
    from matplotlib.patches import Patch
    H.finish(fig, "routing-probe", "Two experts read the maths. A third reads only the LaTeX",
             f"Share of each probe's tokens routed to the expert. Chance is "
             f"{100 * s['top_k'] / s['num_experts']:.0f}%. Teal: the expert's own subject; grey: controls.",
             legend=([Patch(color=H.TEAL), Patch(color=H.STONE)], ["Same subject as the expert", "Control"]))
    plt.close(fig)
    return out


def _byte_decoder():
    """Inverse of the GPT-2 byte-to-unicode table that byte-level BPE token pieces are written in."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_strings(pieces):
    """Decode token pieces to text, merging pieces that split a UTF-8 character into the next one."""
    dec, out, buf, idx = _byte_decoder(), [], b"", []
    for i, p in enumerate(pieces):
        buf += bytes(dec[c] for c in p)
        idx.append(i)
        try:
            out.append((buf.decode("utf-8"), list(idx)))
            buf, idx = b"", []
        except UnicodeDecodeError:
            continue
    return out


def chart_switch(plt, meta, routes, panels, title, subtitle):
    """Each panel: an expert and a text, drawn token by token, teal where the expert fires."""
    import warnings
    from matplotlib.patches import Rectangle
    size, line_h, title_h, gap = 14, 26, 24, 22
    w_in, m = H.WIDTH, 0.32
    width = (w_in - 2 * m) * 72
    fig = plt.figure(figsize=(w_in, 6))
    renderer = fig.canvas.get_renderer()

    def measure(s):
        probe = fig.text(0, 0, s, fontsize=size)
        w = probe.get_window_extent(renderer).width * 72 / fig.dpi
        probe.remove()
        return w

    space = measure("a a") - measure("aa")
    blocks, y = [], 0.0
    for label, name, (layer, expert) in panels:
        fire = (routes[name][:, layer, :] == expert).any(1)
        blocks.append(("title", 0.0, y, f"{label}: the expert fires on {100 * fire.mean():.0f}% of tokens", False, 0))
        y += title_h
        words = []  # each word: leading spaces, then its tokens as (text, fires, width)
        for text, idx in token_strings(meta["texts"][name]["pieces"]):
            lead = len(text) - len(text.lstrip(" "))
            body = text.strip(" ").replace("\n", " ")
            if lead or not words:
                words.append([lead, []])
            if body:
                words[-1][1].append((body, bool(fire[idx].any()), measure(body)))
        x = 0.0
        for lead, toks in words:
            ww = sum(w for _, _, w in toks)
            x += space * lead if x else 0.0
            if x + ww > width:
                x, y = 0.0, y + line_h
            for body, on, w in toks:
                blocks.append(("token", x, y, body, on, w))
                x += w
        y += line_h + gap
    body_h = (y - gap) / 72
    tlines, slines = H._wrap(title, 19, w_in - 2 * m), H._wrap(subtitle, 11.5, w_in - 2 * m)
    header = 0.30 + len(tlines) * 0.33 + 0.10 + len(slines) * 0.22 + 0.18 + 0.15
    footer = 0.48 + 0.15
    h_in = header + body_h + footer
    fig.set_size_inches(w_in, h_in)
    ax = fig.add_axes((m / w_in, footer / h_in, 1 - 2 * m / w_in, body_h / h_in))
    ax.axis("off")
    ax.set_xlim(0, width)
    ax.set_ylim(body_h * 72, 0)
    for kind, x, y0, s, on, w in blocks:
        if kind == "title":
            ax.text(x, y0, s, fontsize=12.5, fontweight="bold", color=H.INK, va="top", ha="left")
            continue
        mid = y0 + line_h / 2
        if on:
            ax.add_patch(Rectangle((x, mid - 11), w, 22, color=H.TEAL, linewidth=0))
        ax.text(x, mid, s, fontsize=size, color=H.PAPER if on else H.INK2, va="center_baseline", ha="left")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H.finish(fig, "routing-switch", title, subtitle)
    plt.close(fig)

def chart_quant(plt, agree, ref):
    from matplotlib.lines import Line2D
    order = [c for c in ("bf16-nvfp4", "fp8-auto", "fp8-fp8", "fp8-nvfp4") if c in agree]
    if not order:
        return
    shades = [H.TEAL_LIGHT, H.STONE, H.INK2, H.TEAL][-len(order):]
    by_rank = all("dropped_by_rank" in agree[c] for c in order)
    if by_rank:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(H.WIDTH, 4.8), gridspec_kw={"width_ratios": [1.7, 1]})
    else:
        fig, ax = plt.subplots(figsize=(H.WIDTH, 4.8))
    for c, color in zip(order, shades):
        lw = 2.6 if c == "fp8-nvfp4" else 1.6
        ys = [100 * (1 - v) for v in agree[c]["identical_by_layer"]]
        ax.plot(range(len(ys)), ys, color=color, linewidth=lw, marker="o", markersize=3.5)
        if by_rank:
            d = [100 * v for v in agree[c]["dropped_by_rank"]]
            ax2.plot(range(1, len(d) + 1), d, color=color, linewidth=lw, marker="o", markersize=4)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Tokens with a different expert set")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", visible=False)
    ax.set_title("By layer")
    last = agree[order[-1]]
    if by_rank:
        k = len(last["dropped_by_rank"])
        ax2.set_xticks(range(1, k + 1))
        ax2.set_xlabel("BF16 pick, strongest first")
        ax2.set_ylabel("Pick dropped")
        ax2.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax2.grid(axis="x", visible=False)
        ax2.set_title("By router rank")
    handles = [Line2D([], [], color=c, linewidth=2.6 if o == "fp8-nvfp4" else 1.6) for o, c in zip(order, shades)]
    rank_note = (f" Its first pick changes {100 * last['dropped_by_rank'][0]:.1f}% of the time, its eighth "
                 f"{100 * last['dropped_by_rank'][-1]:.0f}%." if by_rank else "")
    H.finish(fig, "routing-quant", "Quantisation swaps the router's weakest picks, not its strongest",
             f"Share of prompt tokens whose 8 chosen experts differ from {CONFIGS[ref]}, and how often each of its "
             f"picks goes missing. {CONFIGS[order[-1]]}: {100 * (1 - last['identical']):.0f}% of token-layers "
             f"differ.{rank_note}",
             legend=(handles, [CONFIGS[o] for o in order]),
             source="Qwen4-35B-A3B, BF16 and FP8 on 1x NVIDIA RTX PRO 6000, 7 Dec 2026")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=Path)
    ap.add_argument("--ref", default="fp8-auto")
    ap.add_argument("--quant-ref", default="bf16-auto")
    a = ap.parse_args()
    labels = sorted(p.name for p in ROUTING.iterdir() if (p / "routes.npz").exists())
    ref = a.ref if a.ref in labels else labels[0]
    qref = a.quant_ref if a.quant_ref in labels else ref
    cfg = json.loads((H.HERE / "results" / "model_config.json").read_text())
    n_experts = cfg.get("num_experts") or cfg["text_config"]["num_experts"]
    full_attention = [i for i, t in enumerate(cfg.get("layer_types") or cfg["text_config"]["layer_types"])
                      if t == "full_attention"]
    meta, routes = load(ref)
    s = routing_stats(meta, routes, n_experts)
    s["ref"] = ref
    s["notation_free_maths"] = notation_free_maths(meta, routes, n_experts)
    experts = [(sp["layer"], sp["expert"]) for sp in s["notation_free_maths"] or []]
    for dom in s["domains"]:
        for sp in [x for x in s["specialists_top20"] if x["domain"] == dom][:1] + \
                  ([s["best_specialist_per_domain"][dom]] if dom in s["best_specialist_per_domain"] else []):
            experts.append((sp["layer"], sp["expert"]))
    probes = probe_rates(meta, routes, sorted(set(experts)))
    s["probes"] = probes
    s["parallel_tokenizer"] = meta["parallel"]
    s["agreement_ref"] = qref
    s["agreement_vs_ref"] = {}
    qmeta, qroutes = (meta, routes) if qref == ref else load(qref)
    for label in labels:
        if label != qref:
            m2, r2 = load(label)
            s["agreement_vs_ref"][label] = agreement(qmeta, qroutes, m2, r2)
    (ROUTING / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    plt = H.setup_style(a.fonts)
    chart_specialists(plt, s)
    chart_overlap(plt, s)
    chart_depth(plt, s, full_attention)
    chart_probe(plt, s, probes)
    chart_quant(plt, s["agreement_vs_ref"], qref)
    chart_switch(plt, meta, routes,
                 [("The paragraph in English", "English (same paragraph)", (39, 25)),
                  ("The same paragraph with four German words", "English with German words", (39, 25))],
                 "One German word, and the German expert takes over the paragraph",
                 "Layer 39, expert 25, which fires on 97% of German text. Teal: tokens the router sends to it. "
                 "It stays off until the first German word, then stays on for most of the English that follows.")
    for d, sp in s["best_specialist_per_domain"].items():
        print(f"{d:9s} L{sp['layer']:02d}/E{sp['expert']:03d} rate {sp['rate']:.2f} pref {sp['preference']:.2f}")
    for label, ag in s["agreement_vs_ref"].items():
        print(f"{label:11s} vs {qref}: identical {ag['identical']:.3f} overlap {ag['overlap']:.3f} ({ag['tokens']} tokens)"
              f" dropped by rank {[round(x, 3) for x in ag['dropped_by_rank']]}")


if __name__ == "__main__":
    main()
