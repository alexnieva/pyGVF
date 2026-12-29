"""trim_takes.py - turn raw recordings into trimmed takes.

For each raw CSV from record571.py: rebuild time from the stick's frame counter,
cut to the FSR press, and write data/trimmed/<set>/<take>.csv plus a quality
table data/trimmed/<set>/qc.csv.

    python examples/tstick571/scripts/trim_takes.py            # both sets
    python examples/tstick571/scripts/trim_takes.py final
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "..")]   # this example, then pyGVF
import load571                                    # noqa: E402
from common import ROOT                          # noqa: E402


def trim_set(name):
    raw = sorted(glob.glob(os.path.join(ROOT, "data", "raw", name, "g*_take*.csv")))
    takes = {os.path.basename(p)[:-4]: load571.load_take(p) for p in raw}
    # frame period: stick counter against the computer's clock, over all takes of the set
    period = sum(t["span"][1] for t in takes.values()) / sum(t["span"][0] for t in takes.values())
    out = os.path.join(ROOT, "data", "trimmed", name)
    os.makedirs(out, exist_ok=True)
    rows = []
    for n, tk in takes.items():
        pr = load571.presses(tk["fsr"], period)
        r = dict(take=n, frames=len(tk["frame"]), lost=int(tk["frame"][-1] + 1 - len(tk["frame"])), presses=len(pr))
        if len(pr) == 1:
            s, e = pr[0]
            df = load571.trimmed(tk, period)
            df.to_csv(os.path.join(out, f"{n}.csv"), index=False)
            r.update(dur_s=round(len(df) * period, 3), lost_in_press=int(np.sum(tk["steps"][s:e] > 1)))
        rows.append(r)
    qc = pd.DataFrame(rows)
    qc.to_csv(os.path.join(out, "qc.csv"), index=False)
    bad = qc[qc.presses != 1]
    print(f"{name}: {len(takes)} takes, frame period {period * 1000:.2f} ms, "
          f"{int((qc.presses == 1).sum())} trimmed" + (f", NOT trimmed: {list(bad.take)}" if len(bad) else ""))


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["practice", "final"]):
        trim_set(name)
