"""gvflib_runner.py - run Caramiaux's C++ GVFlib (built by gvflib/build.sh) on one take and
summarize it exactly as Setup.run in common.py summarizes pyGVF."""
import os
import subprocess
import tempfile

import numpy as np

from common import GESTURES, ROOT

BIN = os.path.join(ROOT, "gvflib", "gvflib_run")


class GVFlibRunner:
    """GVFlib with the templates and settings of a Setup (common.py).

    mode: "matched" (acceleration and rotation off, settings as in pyGVF) or
          "own" (GVFlib's own model, with acceleration and rotation states)."""

    def __init__(self, setup, mode="matched"):
        if not os.path.exists(BIN):
            raise SystemExit("GVFlib runner not built: run  sh examples/tstick571/gvflib/build.sh  first")
        self.S, self.mode = setup, mode
        self.dir = tempfile.mkdtemp(prefix="gvflib_")
        self.tmpl_files = [self._write(x, f"tmpl_{t}") for (g, t), x in zip(setup.templates, setup.tmpl_x)]
        self.group = np.array([g for g, _ in setup.templates])

    def _write(self, arr, name):
        path = os.path.join(self.dir, name + ".txt")
        np.savetxt(path, arr, fmt="%.9g")
        return path

    def run(self, x, seed):
        s = self.S.settings
        lo, hi = s["init_speed"]
        test_file = self._write(x, "test")
        cmd = [BIN, self.mode, str(seed), str(s["n_particles"]), str(s["tolerance"]), str(lo), str(hi),
               test_file] + self.tmpl_files
        lines = [l.split() for l in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split("\n")]
        probs, speed, scale, ms, nan = [], [], [], [], 0
        for v in lines:
            if not v:
                continue
            vals = np.array(v[3:], dtype=float).reshape(-1, 3)   # per template: probability, speed, scale
            nan += int(np.isnan(vals).any())
            pt = np.nan_to_num(vals[:, 0])
            k = int(pt.argmax())
            probs.append(np.array([pt[self.group == g].sum() for g in GESTURES]))
            speed.append(vals[k, 1])
            scale.append(vals[k, 2])
            ms.append(float(v[1]))
        n = len(probs)
        mid = slice(int(0.25 * n), int(0.9 * n))
        return dict(pred=int(probs[-1].argmax() + 1), probs=probs,
                    speed=float(np.nanmedian(speed[mid])), scale=float(np.nanmedian(scale[mid])),
                    ms_mean=float(np.mean(ms)), ms_p95=float(np.percentile(ms, 95)), nan=nan)
