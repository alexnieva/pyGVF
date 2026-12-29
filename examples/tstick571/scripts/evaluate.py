"""evaluate.py - recognize the held-out test takes and summarize.

    python examples/tstick571/scripts/evaluate.py                         # final set, Option A, current settings
    python examples/tstick571/scripts/evaluate.py --option B              # one template per gesture
    python examples/tstick571/scripts/evaluate.py --init-speed 0.5 1.6    # original starting speed range
    python examples/tstick571/scripts/evaluate.py --set practice

Writes results/evaluate_<set>_<option>_<particles>p_speed<lo>-<hi>.csv (one row per
test take and seed) and prints recognition, early recognition and time per frame.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "..")]   # this example, then pyGVF
from common import ROOT, SETTINGS, Setup, confident_from, variation_labels   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--set", default="final", choices=["final", "practice"])
p.add_argument("--option", default="A", choices=["A", "B"])
p.add_argument("--particles", type=int, default=SETTINGS["n_particles"])
p.add_argument("--tolerance", type=float, default=SETTINGS["tolerance"])
p.add_argument("--init-speed", type=float, nargs=2, default=SETTINGS["init_speed"])
p.add_argument("--seeds", type=int, default=3)
a = p.parse_args()
# the practice set has one template per gesture, so options A and B are the same there
opt = a.option if a.set == "final" else "single"

S = Setup(a.set, a.option, n_particles=a.particles, tolerance=a.tolerance, init_speed=a.init_speed)
labels = variation_labels() if a.set == "final" else {}
rows = []
for n in S.tests:
    g = int(n[1])
    for seed in range(a.seeds):
        r = S.run(S.x(n), seed)
        rows.append(dict(test=n, gesture=g, label=labels.get(n, ""), seed=seed, pred=r["pred"],
                         ok=r["pred"] == g, confident_from=confident_from(r["probs"], g),
                         speed=r["speed"], scale=r["scale"], frames=len(S.seg[n]),
                         ms_mean=r["ms_mean"], ms_p95=r["ms_p95"]))
R = pd.DataFrame(rows)
lo, hi = a.init_speed
name = f"evaluate_{a.set}_{opt}_{a.particles}p_speed{lo:g}-{hi:g}.csv"
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
R.to_csv(os.path.join(ROOT, "results", name), index=False)

print(f"{a.set}, option {opt}, {a.particles} particles, tolerance {a.tolerance}, init speed {lo}-{hi}")
print(f"recognized: {int(R.ok.sum())}/{len(R)}  by gesture: {R.groupby('gesture').ok.sum().to_dict()}")
print(f"confident after (median share of gesture): {R.confident_from.median():.3f}")
print(f"time per frame: mean {R.ms_mean.mean():.3f} ms, p95 {R.ms_p95.max():.3f} ms")
miss = R[~R.ok].groupby(["test", "label", "pred"]).size()
if len(miss):
    print("misses (test, label, predicted -> seeds):")
    print(miss.to_string())
print(f"saved results/{name}")
