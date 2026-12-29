"""common.py - shared pieces of the T-Stick 571 evaluation scripts.

Data sets, templates, preprocessing and one GVF run, so that every script uses
exactly the same settings.
"""
import glob
import os
import re
import time

import numpy as np
import pandas as pd

from pygvf import GVF, GVFConfig, GVFParameters, GVFState
from pygvf.variations import confident_from as _confident_from
from pygvf.variations import transform  # noqa: F401 (used by the scripts)

ROOT = os.path.dirname(os.path.abspath(__file__))   # examples/tstick571
GESTURES = {1: "circle", 2: "swing", 3: "mini jab"}
AXES = ["ax", "ay", "az"]                       # accelerometer only (chosen on the practice set)

# Which takes are templates and which are tests, per data set
SETS = {
    # practice set: 5 kept takes per gesture; one template each (median duration), so
    # option A and B are the same here
    "practice": dict(templates={1: ["g1_take04"], 2: ["g2_take04"], 3: ["g3_take05"]},
                     tests=["g1_take01", "g1_take02", "g1_take03", "g1_take05",
                            "g2_take02", "g2_take03", "g2_take05", "g2_take06",
                            "g3_take01", "g3_take02", "g3_take03", "g3_take04"]),
    # final set: takes 01-05 are templates, 06-15 are tests
    "final": dict(templates={g: [f"g{g}_take{k:02d}" for k in range(1, 6)] for g in GESTURES},
                  tests=[f"g{g}_take{k:02d}" for g in GESTURES for k in range(6, 16)]),
}

# GVF settings. tolerance chosen on the practice set; init_speed widened after the
# practice-set controlled test (original value: (0.5, 1.6)).
SETTINGS = dict(n_particles=1000, tolerance=0.8, init_speed=(0.3, 2.5))


def load_trimmed(dataset):
    folder = os.path.join(ROOT, "data", "trimmed", dataset)
    files = sorted(glob.glob(os.path.join(folder, "g*_take*.csv")))
    if not files:
        raise SystemExit(f"No trimmed takes in {folder}. Run scripts/trim_takes.py first.")
    return {os.path.basename(p)[:-4]: pd.read_csv(p) for p in files}


class Setup:
    """Templates and scaling for one data set; run(x, seed) follows one input."""

    def __init__(self, dataset, option="A", **settings):
        self.seg = load_trimmed(dataset)
        spec = SETS[dataset]
        tm = spec["templates"]
        all_tmpl = [t for ts in tm.values() for t in ts]
        if option == "B":                       # one template per gesture: the median-duration one
            tm = {g: [self._median_take(ts)] for g, ts in tm.items()}
        self.templates = [(g, t) for g in GESTURES for t in tm[g]]
        self.group = np.array([g for g, _ in self.templates])
        self.tests = spec["tests"]
        # each axis divided by its standard deviation over all of the set's templates
        # (the same scaling for option A and B)
        self.sd = pd.concat([self.seg[t][AXES] for t in all_tmpl]).std()
        self.tmpl_x = [self.x(t) for _, t in self.templates]
        self.settings = {**SETTINGS, **settings}

    def _median_take(self, takes):
        lens = {t: len(self.seg[t]) for t in takes}
        m = np.median(list(lens.values()))
        return min(lens, key=lambda t: abs(lens[t] - m))

    def x(self, take):
        return (self.seg[take][AXES] / self.sd).to_numpy()

    def run(self, x, seed):
        """Run GVF over one gesture. Returns the recognized gesture and estimates."""
        s = self.settings
        f = GVF(GVFConfig(input_dimensions=len(AXES)),
                GVFParameters(number_particles=s["n_particles"], tolerance=s["tolerance"],
                              dynamics_spreading=tuple(s["init_speed"])), seed=seed)
        for t in self.tmpl_x:
            f.add_gesture_template(t)
        f.set_state(GVFState.FOLLOWING)
        f.start_gesture()
        est, ms = [], []
        for i, obs in enumerate(x):
            t0 = time.perf_counter()
            out = f.update(obs)
            ms.append((time.perf_counter() - t0) * 1e3)
            k = out.likeliest_gesture
            pg = self.gesture_probs(out)
            est.append((pg, float(out.dynamics[k]), float(np.mean(out.scalings[k]))))
        pg = est[-1][0]
        mid = est[int(0.25 * len(x)):int(0.9 * len(x))]  # middle of the gesture
        return dict(pred=int(pg.argmax() + 1), probs=[p[0] for p in est],
                    speed=float(np.median([m[1] for m in mid])),
                    scale=float(np.median([m[2] for m in mid])),
                    ms_mean=float(np.mean(ms)), ms_p95=float(np.percentile(ms, 95)))

    def gesture_probs(self, out):
        """GVF weights summed over each gesture's templates."""
        return np.array([out.likelihoods[self.group == g].sum() for g in GESTURES])


def confident_from(probs, gesture, level=0.8):
    """First frame from which the right gesture stays above `level`, as a share of the take."""
    return _confident_from(probs, gesture - 1, level)


def variation_labels():
    """Alex's notes on the final test takes (GesturesVariations06-15.txt)."""
    path = os.path.join(ROOT, "data", "raw", "final", "GesturesVariations06-15.txt")
    out = {}
    for line in open(path):
        m = re.match(r"G(\d)-(\d+):\s*(.+)", line.strip())
        if m:
            out[f"g{m[1]}_take{int(m[2]):02d}"] = m[3].strip()
    return out
