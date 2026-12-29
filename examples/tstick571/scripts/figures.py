"""figures.py - figures for the report, from the trimmed takes and the results CSVs.

Run after trim_takes.py, evaluate.py and controlled.py (default settings):

    python examples/tstick571/scripts/figures.py

Writes figures/final_takes.png, figures/speed_effect.png, figures/controlled_grid.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
from matplotlib.colors import TwoSlopeNorm          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "..")]   # this example, then pyGVF
from common import GESTURES, ROOT, SETTINGS, load_trimmed   # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
COL = {1: "#1f77b4", 2: "#d95f02", 3: "#b8860b"}   # circle blue, swing orange, mini jab gold (same in every figure)
MARK = {1: "o", 2: "s", 3: "^"}
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
lo, hi = SETTINGS["init_speed"]


def letter(ax, s):
    ax.text(-0.16, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=10)


def final_takes():
    seg = load_trimmed("final")
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 5.4), sharey=True)
    for r, g in enumerate(GESTURES):
        for c, (col, lab) in enumerate(zip(["ax", "ay", "az"], "xyz")):
            ax = axs[r, c]
            for k in range(1, 16):
                d = seg[f"g{g}_take{k:02d}"]
                tmpl = k <= 5
                ax.plot(d.t_s, d[col], color=COL[g] if tmpl else "#b0b0b0", lw=1.1 if tmpl else 0.7,
                        alpha=0.9 if tmpl else 0.8, zorder=2 if tmpl else 1)
            ax.margins(0.04)
            if r == 0:
                ax.set_title(f"{lab} axis")
            if c == 0:
                ax.set_ylabel(f"{GESTURES[g].capitalize()}\nAcceleration (m/s²)")
            if r == 2:
                ax.set_xlabel("Time from FSR press (s)")
    axs[0, 2].plot([], [], color="#1f77b4", lw=1.1, label="templates (takes 1-5)")
    axs[0, 2].plot([], [], color="#b0b0b0", lw=0.7, label="tests (takes 6-15)")
    axs[0, 2].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "final_takes.png"))
    plt.close(fig)


def speed_effect():
    R = pd.read_csv(os.path.join(RES, f"evaluate_final_A_{SETTINGS['n_particles']}p_speed{lo:g}-{hi:g}.csv"))
    seg = load_trimmed("final")
    tmean = {g: np.mean([len(seg[f"g{g}_take{k:02d}"]) for k in range(1, 6)]) for g in GESTURES}
    per = R.groupby(["test", "gesture"]).agg(correct=("ok", "sum"), speed=("speed", "median"),
                                             frames=("frames", "first")).reset_index()
    per["ratio"] = per.frames / per.gesture.map(tmean)
    per["expected"] = 1 / per.ratio
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    off = {1: -0.06, 2: 0, 3: 0.06}
    for g in GESTURES:
        d = per[per.gesture == g]
        axs[0].scatter(d.ratio, d.correct + off[g], color=COL[g], marker=MARK[g], s=26, label=GESTURES[g], linewidths=0)
        ok = d.correct >= 2
        axs[1].scatter(d[ok].expected, d[ok].speed, color=COL[g], marker=MARK[g], s=26, linewidths=0)
        axs[1].scatter(d[~ok].expected, d[~ok].speed, facecolors="none", edgecolors=COL[g], marker=MARK[g], s=26)
    axs[0].axvline(1, color="#999999", lw=1, ls="--", zorder=0)
    axs[0].set_yticks([0, 1, 2, 3]); axs[0].set_ylim(-0.4, 3.4)
    axs[0].set_xlabel("Take duration / template duration (> 1 = slower)")
    axs[0].set_ylabel("Runs recognized (of 3 seeds)")
    axs[0].set_title("Recognition against tempo")
    axs[0].legend(loc="lower left")
    axs[1].plot([0, 2], [0, 2], color="#999999", lw=1, ls="--", zorder=0)
    axs[1].scatter([], [], facecolors="none", edgecolors="black", s=26, label="recognized in < 2 of 3 runs")
    axs[1].legend(loc="upper left")
    axs[1].set_xlim(0.35, 1.85); axs[1].set_ylim(-0.1, 2.0)
    axs[1].set_xlabel("Expected speed (template / take duration)")
    axs[1].set_ylabel("GVF speed estimate (median of 3 runs)")
    axs[1].set_title("Speed estimate on performed takes")
    for a_, s in zip(axs, "ab"):
        letter(a_, s)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "speed_effect.png"))
    plt.close(fig)


def controlled_grid():
    W = pd.read_csv(os.path.join(RES, f"controlled_final_A_speed{lo:g}-{hi:g}.csv"))
    speeds = sorted(W.speed_applied.unique()); scales = sorted(W.scale_applied.unique())
    B = W[W.ok & W.ok_base]
    g = lambda d, c, f: d.groupby(["speed_applied", "scale_applied"])[c].agg(f).unstack()
    mats = [(g(W, "ok", "mean") * 100, "Recognized (%)", "viridis", None, "{:.0f}"),
            ((g(B, "speed_ratio", "median").T / np.array(speeds)).T, "Speed estimate / applied", "RdBu_r",
             TwoSlopeNorm(1.0, 0.6, 1.4), "{:.2f}"),
            (g(B, "scale_ratio", "median") / np.array(scales), "Scale estimate / applied", "RdBu_r",
             TwoSlopeNorm(1.0, 0.6, 1.4), "{:.2f}")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, (M, title, cmap, norm, fmt) in zip(axs, mats):
        ax.imshow(M.values, cmap=cmap, norm=norm, vmin=None if norm else 50, vmax=None if norm else 100,
                  origin="lower", aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                dark = (norm is None and v < 75) or (norm is not None and abs(v - 1) > 0.25)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7, color="white" if dark else "black")
        ax.set_xticks(range(len(scales))); ax.set_xticklabels([f"×{c:g}" for c in scales])
        ax.set_title(title); ax.set_xlabel("Applied scale")
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].set_yticks(range(len(speeds))); axs[0].set_yticklabels([f"×{s:g}" for s in speeds])
    axs[0].set_ylabel("Applied speed")
    for a_, s in zip(axs, "abc"):
        letter(a_, s)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "controlled_grid.png"))
    plt.close(fig)


if __name__ == "__main__":
    final_takes(); speed_effect(); controlled_grid()
    print("saved figures/final_takes.png, figures/speed_effect.png, figures/controlled_grid.png")
