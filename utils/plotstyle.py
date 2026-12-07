"""Matplotlib style helpers.

V3.0 s10.2 asks for English figure labels, but three diagnostics are
inherently Chinese (era-marker terms, source-line fingerprints, category
names).  Rather than dropping them we register a CJK-capable font so the
glyphs render, and keep every axis/title/footer text in English.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib import font_manager                   # noqa: E402

_CJK_CANDIDATES = [
    "Microsoft YaHei", "Microsoft YaHei UI", "SimHei", "SimSun", "DengXian",
    "NSimSun", "FangSong", "KaiTi", "Noto Sans CJK SC", "Source Han Sans SC",
    "Source Han Sans CN", "WenQuanYi Micro Hei", "PingFang SC",
    "Hiragino Sans GB", "Arial Unicode MS",
]

resolved_font: str | None = None


def setup_cjk_font(verbose: bool = False) -> str | None:
    """Point matplotlib at the first installed CJK font. Returns its name."""
    global resolved_font
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_CANDIDATES:
        if name in available:
            resolved_font = name
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            if verbose:
                print(f"[plotstyle] CJK font: {name}")
            return name
    resolved_font = None
    plt.rcParams["axes.unicode_minus"] = False
    if verbose:
        print("[plotstyle] WARNING no CJK font found; Chinese glyphs will "
              "render as boxes")
    return None


def base_style():
    setup_cjk_font()
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.grid": True,
        "grid.alpha": .25,
        "grid.linewidth": .5,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })