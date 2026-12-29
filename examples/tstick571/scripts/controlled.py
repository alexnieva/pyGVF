"""controlled.py - controlled speed and size test.

Each test take is time-stretched and scaled by known factors; GVF's estimates are
compared with those on the unchanged take (same seed).

    python examples/tstick571/scripts/controlled.py                       # final set, 5 x 5 grid
    python examples/tstick571/scripts/controlled.py --set practice
    python examples/tstick571/scripts/controlled.py --init-speed 0.5 1.6
    python examples/tstick571/scripts/controlled.py --engine gvflib-matched   # the C++ GVFlib (build it first)

Writes results/controlled_<set>_<option>_speed<lo>-<hi>.csv and prints tables.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "..")]   # this example, then pyGVF
from common import ROOT, SETTINGS, Setup, transform   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--set", default="final", choices=["final", "practice"])
p.add_argument("--option", default="A", choices=["A", "B"])
p.add_argument("--init-speed", type=float, nargs=2, default=SETTINGS["init_speed"])
p.add_argument("--speeds", type=float, nargs="+", default=[0.5, 0.7, 1.0, 1.4, 2.0])
p.add_argument("--scales", type=float, nargs="+", default=[0.6, 0.8, 1.0, 1.2, 1.5])
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--engine", default="pygvf", choices=["pygvf", "gvflib-matched", "gvflib-own"])
a = p.parse_args()
# the practice set has one template per gesture, so options A and B are the same there
opt = a.option if a.set == "final" else "single"
if 1.0 not in a.speeds or 1.0 not in a.scales:
    raise SystemExit("speeds and scales must include 1.0 (the unchanged take is the reference)")

S = Setup(a.set, a.option, init_speed=a.init_speed)
engine = S
if a.engine != "pygvf":
    from gvflib_runner import GVFlibRunner
    engine = GVFlibRunner(S, a.engine.split("-")[1])
rows = []
for n in S.tests:
    x0 = S.x(n)
    for s in a.speeds:
        for c in a.scales:
            for seed in range(a.seeds):
                r = engine.run(transform(x0, s, c), seed)
                rows.append(dict(test=n, gesture=int(n[1]), speed_applied=s, scale_applied=c, seed=seed,
                                 pred=r["pred"], speed=r["speed"], scale=r["scale"]))
W = pd.DataFrame(rows)
W["ok"] = W.pred == W.gesture
base = W[(W.speed_applied == 1) & (W.scale_applied == 1)].set_index(["test", "seed"])[["speed", "scale", "ok"]]
W = W.join(base, on=["test", "seed"], rsuffix="_base")
W["speed_ratio"] = W.speed / W.speed_base
W["scale_ratio"] = W.scale / W.scale_base
lo, hi = a.init_speed
prefix = "" if a.engine == "pygvf" else a.engine.replace("-", "_") + "_"
name = f"{prefix}controlled_{a.set}_{opt}_speed{lo:g}-{hi:g}.csv"
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
W.to_csv(os.path.join(ROOT, "results", name), index=False)

grid = lambda d, col, f: d.groupby(["speed_applied", "scale_applied"])[col].agg(f).unstack().round(2)
B = W[W.ok & W.ok_base]                      # estimates only where both versions were recognized
print(f"{a.engine}: {a.set}, option {opt}, init speed {lo}-{hi}: {len(W)} runs, ratios from {len(B)}")
print("recognized (share):"); print(grid(W, "ok", "mean"))
print("median speed estimate / applied speed:"); print((grid(B, "speed_ratio", "median").T / np.array(a.speeds)).T.round(2))
print("median scale estimate / applied scale:"); print((grid(B, "scale_ratio", "median") / np.array(a.scales)).round(2))
print("recognized by gesture and applied speed:"); print(W.groupby(["gesture", "speed_applied"]).ok.mean().unstack().round(2))
print(f"saved results/{name}")
