
"""load571.py - load T-Stick 571 takes recorded with tools/record_osc.py, rebuild time
from the stick's frame counter, trim to the FSR press (with pygvf.segment)."""
import numpy as np, pandas as pd
from pygvf.segment import trigger_spans
P = '/TStick_571'; FSR_ON = 600; MIN_PRESS_S = 0.15; MERGE_MS = 50

def load_take(path):
    d = pd.read_csv(path, comment='#', low_memory=False)
    get = lambda a, n: d[d.address == a][[f'v{i+1}' for i in range(n)]].to_numpy(float)
    accl, gyro, fsr, cnt = get(f'{P}/raw/accl', 3), get(f'{P}/raw/gyro', 3), get(f'{P}/raw/fsr', 1), get(f'{P}/test/counter', 1)
    t = d[d.address == f'{P}/test/counter'].t_s.to_numpy()
    n = min(len(accl), len(gyro), len(fsr), len(cnt)); c = cnt[:n, 0]
    return dict(frame=c - c[0], accl=accl[:n], gyro=gyro[:n], fsr=fsr[:n, 0], steps=np.diff(c), span=(c[-1] - c[0], t[n-1] - t[0]))

def presses(fsr, period):
    """spans where FSR > FSR_ON; gaps under MERGE_MS are joined; spans under MIN_PRESS_S dropped."""
    return trigger_spans(fsr, FSR_ON, period, merge_s=MERGE_MS / 1000, min_s=MIN_PRESS_S)

def trimmed(tk, period):
    (s, e), = presses(tk['fsr'], period)
    df = pd.DataFrame(np.c_[tk['frame'][s:e+1] - tk['frame'][s], tk['accl'][s:e+1], tk['gyro'][s:e+1], tk['fsr'][s:e+1]],
                      columns=['frame', 'ax', 'ay', 'az', 'gx', 'gy', 'gz', 'fsr'])
    df.insert(1, 't_s', df.frame * period)
    return df
