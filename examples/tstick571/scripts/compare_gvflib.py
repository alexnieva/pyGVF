"""compare_gvflib.py - run Caramiaux's C++ GVFlib on the same templates and test takes as
pyGVF, and score both with the same measures.

    sh examples/tstick571/gvflib/build.sh                      # once: fetch GVFlib and compile
    python examples/tstick571/scripts/compare_gvflib.py        # final set, option A
    python examples/tstick571/scripts/compare_gvflib.py --option B --init-speed 0.5 1.6

GVFlib runs in two modes (see gvflib/gvflib_run.cpp):
  matched  acceleration and rotation off, all settings as in pyGVF
  own      GVFlib's own model, with its acceleration and rotation states

Writes results/gvflib_<mode>_<set>_<option>_<particles>p_speed<lo>-<hi>.csv, with the same
columns as evaluate.py, so the two can be compared row by row.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "..")]   # this example, then pyGVF
from common import ROOT, SETTINGS, Setup, confident_from, variation_labels   # noqa: E402
from gvflib_runner import GVFlibRunner   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--set", default="final", choices=["final", "practice"])
p.add_argument("--option", default="A", choices=["A", "B"])
p.add_argument("--mode", default="both", choices=["matched", "own", "both"])
p.add_argument("--particles", type=int, default=SETTINGS["n_particles"])
p.add_argument("--tolerance", type=float, default=SETTINGS["tolerance"])
p.add_argument("--init-speed", type=float, nargs=2, default=SETTINGS["init_speed"])
p.add_argument("--seeds", type=int, default=3)
a = p.parse_args()
opt = a.option if a.set == "final" else "single"
lo, hi = a.init_speed

S = Setup(a.set, a.option, n_particles=a.particles, tolerance=a.tolerance, init_speed=a.init_speed)
labels = variation_labels() if a.set == "final" else {}
modes = ["matched", "own"] if a.mode == "both" else [a.mode]
for mode in modes:
    G = GVFlibRunner(S, mode)
    rows = []
    for take in S.tests:
        g = int(take[1])
        for seed in range(a.seeds):
            r = G.run(S.x(take), seed)
            rows.append(dict(test=take, gesture=g, label=labels.get(take, ""), seed=seed, pred=r["pred"],
                             ok=r["pred"] == g, confident_from=confident_from(r["probs"], g),
                             speed=r["speed"], scale=r["scale"], frames=len(S.seg[take]),
                             ms_mean=r["ms_mean"], ms_p95=r["ms_p95"], nan_frames=r["nan"]))
    R = pd.DataFrame(rows)
    name = f"gvflib_{mode}_{a.set}_{opt}_{a.particles}p_speed{lo:g}-{hi:g}.csv"
    R.to_csv(os.path.join(ROOT, "results", name), index=False)
    print(f"GVFlib ({mode}): {a.set}, option {opt}, {a.particles} particles, tolerance {a.tolerance}, init speed {lo}-{hi}")
    print(f"recognized: {int(R.ok.sum())}/{len(R)}  by gesture: {R.groupby('gesture').ok.sum().to_dict()}")
    print(f"confident after (median share of gesture): {R.confident_from.median():.3f}")
    print(f"time per frame: mean {R.ms_mean.mean():.3f} ms, p95 {R.ms_p95.max():.3f} ms")
    if R.nan_frames.sum():
        print(f"frames with undefined (NaN) estimates: {int(R.nan_frames.sum())}")
    print(f"saved results/{name}")
