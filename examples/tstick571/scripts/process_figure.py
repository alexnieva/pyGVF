"""process_figure.py - the report's figure explaining GVF: particles on the templates
part-way through a test take (a), the gesture probabilities at that frame (b), and the
four steps run at every frame (c).

    python examples/tstick571/scripts/process_figure.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "..")]   # this example, then pyGVF
from common import ROOT, SETTINGS, Setup  # noqa: E402
from pygvf import GVF, GVFConfig, GVFParameters, GVFState  # noqa: E402

TEST, FRACTION, SEED, AXIS = "g1_take06", 0.10, 0, 0     # a circle, 10% in, x axis

S = Setup("final", "B", **SETTINGS)                       # one template per gesture
x = S.x(TEST)
stop = max(2, int(FRACTION * len(x)))
f = GVF(GVFConfig(input_dimensions=3),
        GVFParameters(number_particles=SETTINGS["n_particles"], tolerance=SETTINGS["tolerance"],
                      dynamics_spreading=tuple(SETTINGS["init_speed"])), seed=SEED)
for t in S.tmpl_x:
    f.add_gesture_template(t)
f.set_state(GVFState.FOLLOWING)
f.start_gesture()
for i in range(stop):
    out = f.update(x[i])
P, w, lik = f.get_particles_positions(), f.w, out.likelihoods
T = [t - t[0] for t in S.tmpl_x]
y_obs = x[stop - 1, AXIS] - x[0, AXIS]
print(f"{TEST} frame {stop} of {len(x)}: probabilities {np.round(lik, 2)}")

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
names, cols, mk = ["circle", "swing", "mini jab"], ["#1f77b4", "#d95f02", "#b8860b"], ["o", "s", "^"]
fig = plt.figure(figsize=(7.2, 3.1))
a = fig.add_axes([0.07, 0.16, 0.37, 0.70])
c = fig.add_axes([0.505, 0.16, 0.10, 0.70])
b = fig.add_axes([0.655, 0.0, 0.345, 1.0])
b.set_axis_off(); b.set_xlim(0, 1); b.set_ylim(0, 1)

for k in range(3):
    a.plot(np.linspace(0, 1, len(T[k])), T[k][:, AXIS], color=cols[k], lw=1.0, alpha=0.85, label=names[k])
    m = P[:, 0].astype(int) == k
    pos = np.clip(P[m, 1], 0, 1) * (len(T[k]) - 1)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, len(T[k]) - 1); fr = pos - i0
    yv = P[m, 3 + AXIS] * ((1 - fr) * T[k][i0, AXIS] + fr * T[k][i1, AXIS])
    a.scatter(P[m, 1], yv, s=4 + 400 * w[m], color=cols[k], marker=mk[k], alpha=0.6, lw=0, zorder=3)
a.legend(loc="upper right", fontsize=7, frameon=False, handlelength=1.2, title="template", title_fontsize=7)
a.axhline(y_obs, color="#6B6B6B", lw=0.8, ls="--")
a.text(0.99, y_obs - 0.13, f"current reading (frame {stop}, x axis)", color="#6B6B6B", fontsize=7, ha="right", va="top",
       bbox=dict(fc="white", ec="none", alpha=0.85, pad=1), zorder=4)
a.set_xlim(-0.02, 1.0); a.set_ylim(-3.2, 2.1)
a.set_xlabel("Phase: position along the template\n(0 = its first sample, 1 = its last)", fontsize=8)
a.set_ylabel("Acceleration, x axis (scaled)", fontsize=8)
a.set_title(f"Particles at frame {stop} of {len(x)} of a circle", loc="left", fontsize=9)
a.text(-0.17, 1.03, "a", transform=a.transAxes, fontsize=10, weight="bold")

c.bar(range(3), lik, color=cols, width=0.7)
for k in range(3):
    c.text(k, lik[k] + 0.02, f"{lik[k]:.2f}", ha="center", va="bottom", fontsize=7)
c.set_xticks(range(3)); c.set_xticklabels(["circle", "swing", "mini jab"], rotation=90, fontsize=7)
c.set_ylim(0, 1.08); c.set_yticks([0, 0.5, 1])
c.set_ylabel("Gesture probability", fontsize=8)
c.set_title("Same frame", loc="left", fontsize=9)
c.text(-0.75, 1.03, "b", transform=c.transAxes, fontsize=10, weight="bold")

steps = [("1  Predict", "move each particle along its\ntemplate by its speed, plus noise"),
         ("2  Weight", "compare the incoming sample with\neach particle's scaled template value"),
         ("3  Resample", "when few particles hold the weight,\nduplicate them and drop the rest"),
         ("4  Estimate", "gesture = summed weight;\nphase, speed, scale = weighted means")]
ys = [0.86, 0.62, 0.38, 0.14]
for (head, text), cy in zip(steps, ys):
    b.add_patch(FancyBboxPatch((0.10, cy - 0.10), 0.89, 0.20, boxstyle="round,pad=0.005,rounding_size=0.02",
                               fc="#f2f2f2", ec="#6B6B6B", lw=0.8))
    b.text(0.13, cy + 0.055, head, ha="left", va="center", fontsize=9, weight="bold")
    b.text(0.13, cy - 0.035, text, ha="left", va="center", fontsize=7, linespacing=1.1)
for y0, y1 in zip(ys[:-1], ys[1:]):
    b.add_patch(FancyArrowPatch((0.55, y0 - 0.10), (0.55, y1 + 0.10), arrowstyle="-|>", mutation_scale=8,
                                color="#333333", lw=0.9))
b.plot([0.10, 0.04, 0.04], [ys[-1], ys[-1], ys[0]], color="#333333", lw=0.9)
b.add_patch(FancyArrowPatch((0.04, ys[0]), (0.10, ys[0]), arrowstyle="-|>", mutation_scale=8, color="#333333", lw=0.9))
b.text(0.015, 0.5, "next frame", rotation=90, ha="center", va="center", fontsize=7, color="#6B6B6B")
b.text(0.02, 0.98, "c", fontsize=10, weight="bold")

out_path = os.path.join(ROOT, "figures", "gvf_process.png")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
fig.savefig(out_path, dpi=400, bbox_inches="tight")
print("saved", out_path)
