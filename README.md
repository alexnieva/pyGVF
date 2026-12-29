# pyGVF

A Python implementation of the Gesture Variation Follower (GVF; Caramiaux, Montecchio, Tanaka and Bevilacqua 2014).

GVF is a particle filter. It follows a gesture while it is being performed and estimates, at every frame, which recorded template it matches, how far through the template the performer is (alignment, or phase), and how the performance differs from it in speed (dynamics) and size (scalings). It needs only one or a few recordings of each gesture, and works with any stream of numbers: accelerometers, gyroscopes, motion-capture markers, a mouse, audio features.

## How the code is organized

The module layout and names mirror GVFlib, the C++ library in Caramiaux's ofxGVF repository, so that the two can be read side by side:

| pyGVF | GVFlib (C++) | What it is |
|---|---|---|
| `pygvf/gvf.py`: `GVF` | `GVF.h`, `GVF.cpp` | The particle filter: states, templates, `start_gesture`, `update`, `estimates` |
| `pygvf/gesture.py`: `GVFGesture` | `GVFGesture.h` | One gesture template (frames x dimensions) |
| `pygvf/utils.py`: `GVFConfig`, `GVFParameters`, `GVFOutcomes`, `GVFState` | `GVFUtils.h`, `GVF::GVFState` | Configuration, parameters, outcomes and modes |

Method names follow GVFlib's in Python style (`addGestureTemplate` becomes `add_gesture_template`, `getNumberOfGestureTemplates` becomes `get_number_of_gesture_templates`).

Additions with no counterpart in GVFlib:

| Path | What it is |
|---|---|
| `pygvf/segment.py` | Cut a recording into gestures with a trigger held during each one (a button, a pressure sensor) |
| `pygvf/variations.py` | Controlled speed and scale changes for testing; an early-recognition measure |
| `tools/record_osc.py` | Recorder for any instrument that sends Open Sound Control (OSC): live plot, one CSV per take |

Differences from GVFlib's behaviour: Gaussian likelihood only (no Student's *t*), no rotations and no online segmentation; templates are interpolated linearly between frames; weights are kept in the log domain so they cannot all underflow to zero; systematic resampling can select every particle. This is an independent implementation of the published method and contains no GVFlib code.

## Install

Python 3.9 or later.

```
git clone https://github.com/<username>/pyGVF.git
cd pyGVF
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[examples]"         # or: pip install -e .   (NumPy only, no examples)
```

## Use

The project is called pyGVF; in code the package is imported in lower case, as Python modules are named (`import pygvf`).

```python
import numpy as np
from pygvf import GVF, GVFConfig, GVFParameters, GVFState

gvf = GVF(GVFConfig(input_dimensions=3), GVFParameters(tolerance=0.8), seed=0)

# 1. Templates: one or more recordings per gesture, each an array of frames x dimensions.
gvf.set_state(GVFState.LEARNING)
for take in my_templates:
    gvf.start_gesture()
    for x in take:
        gvf.add_observation(x)
# (or, from arrays: gvf.add_gesture_template(take))

# 2. Following: call start_gesture() when a gesture begins, then update() at every frame.
gvf.set_state(GVFState.FOLLOWING)
gvf.start_gesture()
for x in incoming_frames:
    out = gvf.update(x)
    k = out.likeliest_gesture          # index of the likeliest template
    out.likelihoods[k]                 # its probability
    out.alignments[k]                  # phase, 0 to 1
    out.dynamics[k]                    # speed relative to the template
    out.scalings[k]                    # size relative to the template, per dimension
```

Several templates can share a label (`GVFGesture.from_array(take, label="circle")`); `out.by_label(gvf.get_gesture_labels())` sums their probabilities.

Things to set for your own data:

- **Scaling of the input.** `tolerance` is in the units of the data. Dividing each dimension by its standard deviation over the templates makes a tolerance around 0.5-1 a reasonable start.
- **`dynamics_spreading`**, the range of starting speeds (default 0.3-2.5 times the template speed). Performances outside it are hard to follow.
- **`translate`** (on by default): templates and input are shifted so their first sample is the origin. Turn it off when absolute position matters.

## Recording from an OSC instrument

```
python tools/record_osc.py --listen                   # list the addresses that arrive
python tools/record_osc.py --plot /my/instrument/accel:3 --plot /my/instrument/button:1 --gesture 1
```

In the plot window: space starts and stops a take (saved at once as `g<gesture>_take<NN>.csv`), x deletes the last take, 1-9 change the gesture number, q quits. Every OSC message is saved with its arrival time; `--plot` only chooses what is drawn.

## Example: the T-Stick 571

`examples/tstick571/` holds a complete evaluation on three gestures performed with a fifth-generation T-Stick, with its recordings, scripts, results and report (MUMT 621 final project, McGill University, Fall 2026). It also runs the original C++ GVFlib on the same data for comparison: the two agree within the variation between random seeds. See its [README](examples/tstick571/README.md).

## References

Caramiaux, Baptiste, Nicola Montecchio, Atau Tanaka, and Frédéric Bevilacqua. 2014. "Adaptive Gesture Recognition with Variation Estimation for Interactive Systems." *ACM Transactions on Interactive Intelligent Systems* 4 (4): 18. https://doi.org/10.1145/2643204.

GVFlib and its openFrameworks, Max and Pure Data wrappers: https://github.com/bcaramiaux/ofxGVF (LGPL v3).

## Licence

Copyright (C) 2026 Alex Nieva.

pyGVF is free software under the GNU Lesser General Public License, version 3 (LGPL v3), the licence of the original GVFlib: see `LICENSE`, which adds its permissions to the GNU General Public License, version 3, in `COPYING`. pyGVF is an independent implementation of the published method and contains no GVFlib code.
