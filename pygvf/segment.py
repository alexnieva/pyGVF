"""Cut a recording into gestures with a trigger signal held during each gesture.

The trigger can be any channel that is high while the performer marks a gesture:
a button, a pressure sensor (FSR), a foot pedal.
"""
import numpy as np


def trigger_spans(trigger, threshold, frame_period, merge_s=0.05, min_s=0.15):
    """Spans (first, last frame, inclusive) where `trigger` is above `threshold`.

    Gaps shorter than `merge_s` seconds are joined (a brief dip is not a release);
    spans shorter than `min_s` seconds are dropped (a brush is not a press).
    """
    on = np.asarray(trigger) > threshold
    if not on.any():
        return []
    edges = np.flatnonzero(np.diff(on.astype(int)))
    starts = [i + 1 for i in edges if not on[i]]
    ends = [i for i in edges if on[i]]
    if on[0]:
        starts = [0] + starts
    if on[-1]:
        ends = ends + [len(on) - 1]
    spans = []
    for s, e in zip(starts, ends):
        if spans and (s - spans[-1][1] - 1) * frame_period < merge_s:
            spans[-1][1] = e
        else:
            spans.append([s, e])
    return [tuple(x) for x in spans if (x[1] - x[0] + 1) * frame_period >= min_s]


def segment(data, trigger, threshold, frame_period, **kw):
    """The rows of `data` (frames x dimensions) inside each trigger span."""
    data = np.asarray(data)
    return [data[s:e + 1] for s, e in trigger_spans(trigger, threshold, frame_period, **kw)]
