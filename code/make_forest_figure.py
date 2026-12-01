#!/usr/bin/env python3
"""Forest plot of the key paired contrasts (data: analysis/forest_data.json, written by analysis_uncertainty.py)."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.dont_write_bytecode = True
data_path, out_pdf = sys.argv[1], sys.argv[2]
data = json.load(open(data_path))

fams = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = "Liberation Serif" if "Liberation Serif" in fams else "serif"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Liberation Serif"
plt.rcParams["mathtext.it"] = "Liberation Serif:italic"
plt.rcParams["mathtext.bf"] = "Liberation Serif:bold"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2de"
C_ALL, C_B = "#2a78d6", "#eb6834"

panels = [("wis14", "(a) Recent-14-day $R_t$ WIS, first minus second model"),
          ("nc_logwis", "(b) Nowcast log-WIS, first minus second model")]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw={"width_ratios": [1.0, 0.82]})
for ax, (metric, title) in zip(axes, panels):
    items = [c for c in data if c["metric"] == metric][::-1]
    ys = range(len(items))
    for y, c in zip(ys, items):
        for sub, col, mk, dy in (("Overall", C_ALL, "o", 0.16), ("LayerB", C_B, "D", -0.16)):
            st = c[sub]
            ax.plot([st["lo"], st["hi"]], [y + dy, y + dy], color=col, lw=2.0, solid_capstyle="round", zorder=3)
            ax.plot(st["est"], y + dy, marker=mk, ms=6.5, color=col, mec="white", mew=1.2, zorder=4)
    ax.axvline(0, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([c["label"] for c in items], fontsize=9, color=INK)
    ax.set_ylim(-0.7, len(items) - 0.3)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="x", labelsize=9, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("difference (negative favours the first model)", fontsize=9, color=MUTED)
handles = [plt.Line2D([0], [0], color=C_ALL, marker="o", lw=2, ms=6, label="All 700 outbreaks"),
           plt.Line2D([0], [0], color=C_B, marker="D", lw=2, ms=6, label="Layer B (held out of training)")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(out_pdf, bbox_inches="tight")
print("wrote", out_pdf)
