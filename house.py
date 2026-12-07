"""House chart style for the Qwen4 study: Source Sans 3 on the siddhantkhare.com paper colour, warm neutrals and one
teal accent. Shared by every chart script here; the same styles/theme.json drives the Ergo study's charts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CHARTS = HERE / "results" / "charts"
THEME = json.loads((HERE / "styles" / "theme.json").read_text())
_C = THEME["colors"]
PAPER, INK, INK2, MUTED = _C["paper"], _C["ink"], _C["ink2"], _C["muted"]
GRID, RULE, CONTROL, STONE, TRACK = _C["grid"], _C["rule"], _C["control"], _C["stone"], _C["track"]
TEAL, TEAL_DARK, TEAL_MID, TEAL_LIGHT, TEAL_WASH = (_C["teal"], _C["teal_dark"], _C["teal_mid"],
                                                    _C["teal_light"], _C["teal_wash"])
SOURCE = "Qwen4-35B-A3B, FP8 on 1x NVIDIA RTX PRO 6000, 7 Dec 2026"
CREDIT = THEME["credit"]
WIDTH = THEME["chart_width_in"]
DPI = THEME["chart_dpi"]


def setup_style(fonts: Path | None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    family = ["DejaVu Sans"]
    if fonts and fonts.is_dir():
        for f in fonts.glob("*.ttf"):
            font_manager.fontManager.addfont(str(f))
        if any(fonts.glob("SourceSans3*.ttf")):
            family = ["Source Sans 3", "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": family, "font.size": 11.5, "text.color": INK, "axes.labelcolor": INK2,
        "axes.labelsize": 11, "axes.edgecolor": RULE, "axes.linewidth": 0.9, "axes.facecolor": PAPER,
        "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 10.5, "ytick.labelsize": 11, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 9, "figure.dpi": 110,
        "savefig.dpi": DPI, "svg.fonttype": "none", "legend.frameon": False, "legend.fontsize": 10.5,
        "legend.handlelength": 1.0, "legend.handleheight": 0.9, "legend.columnspacing": 1.4,
    })
    return plt


def _wrap(text: str, size: float, width_in: float) -> list[str]:
    """Wrap into the fewest lines that fit, with balanced line lengths (no orphaned last word)."""
    import math
    import textwrap
    chars = int(width_in * 72 / (size * 0.44))
    n = max(1, math.ceil(len(text) / chars))
    for width in range(math.ceil(len(text) / n), chars + 1):
        lines = textwrap.wrap(text, width)
        if len(lines) <= n:
            return lines
    return textwrap.wrap(text, chars) or [""]


def finish(fig, name: str, title: str, subtitle: str, source: str | None = None, legend=None):
    """Lay out the header (rule, accent bar, title, subtitle), the plot area and the footer, then save."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    source = source or SOURCE
    w, h = fig.get_size_inches()
    m = 0.32  # outer margin, inches
    tlines = _wrap(title, 19, w - 2 * m)
    slines = _wrap(subtitle, 11.5, w - 2 * m)
    header = 0.30 + len(tlines) * 0.33 + 0.10 + len(slines) * 0.22 + (0.34 if legend else 0) + 0.18
    footer = 0.48
    fig.tight_layout(rect=(m / w, footer / h, 1 - m / w, 1 - header / h), w_pad=2.2, h_pad=1.6)
    fx, fy = (lambda x: x / w), (lambda y: 1 - y / h)
    fig.add_artist(Line2D([fx(m), fx(w - m)], [fy(0.12)] * 2, color=INK, linewidth=1.1))
    fig.add_artist(Rectangle((fx(m), fy(0.30)), fx(0.62), 0.045 / h, color=TEAL, linewidth=0))
    y = 0.42
    for line in tlines:
        fig.text(fx(m), fy(y), line, ha="left", va="top", fontsize=19, fontweight="bold", color=INK)
        y += 0.33
    y += 0.08
    for line in slines:
        fig.text(fx(m), fy(y), line, ha="left", va="top", fontsize=11.5, color=INK2)
        y += 0.22
    if legend:
        handles, labels = legend
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(fx(m) - 0.006, fy(y + 0.04)),
                   ncols=len(labels), borderaxespad=0, handletextpad=0.5)
    fig.add_artist(Line2D([fx(m), fx(w - m)], [footer / h - 0.16 / h] * 2, color=RULE, linewidth=0.8))
    fig.text(fx(m), (footer - 0.24) / h, CREDIT, ha="left", va="top", fontsize=9.5, fontweight="bold", color=INK)
    fig.text(fx(w - m), (footer - 0.24) / h, source, ha="right", va="top", fontsize=9.5, color=MUTED)
    CHARTS.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(CHARTS / f"{name}.{ext}", metadata={"Date": None} if ext == "svg" else None)


def bar_axis(ax, labels, xmax=100, pct=True):
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    if pct:
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)


def teal_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("house", [PAPER, TEAL_WASH, TEAL_LIGHT, TEAL_MID, TEAL, TEAL_DARK])
