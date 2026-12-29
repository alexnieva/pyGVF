# Example: gesture variation following on the T-Stick 571

Evaluation of pyGVF on three gestures performed with the T-Stick 571, a fifth-generation Sopranino T-Stick (Niyonsenga and Wanderley 2024). Final project for MUMT 621 (Music Information Acquisition, Preservation, and Retrieval), McGill University, Fall 2026. The report is in `report/`.

## Contents

| Path | What it is |
|---|---|
| `load571.py` | Loads a take, rebuilds time from the stick's frame counter, trims it to the force-sensing resistor (FSR) press (with `pygvf.segment`) |
| `common.py` | Shared evaluation settings: data sets, templates, scaling, one GVF run |
| `scripts/trim_takes.py` | Raw takes to trimmed takes, with a quality table |
| `scripts/evaluate.py` | Recognition of the held-out test takes |
| `scripts/controlled.py` | Controlled speed and scale test on time-stretched and scaled takes |
| `scripts/figures.py` | The report's data figures |
| `scripts/process_figure.py` | The report's figure explaining how GVF works |
| `data/raw/practice`, `data/raw/final` | Recordings (one CSV per take, one row per OSC message) |
| `data/trimmed/` | Takes trimmed to the FSR press (made by `trim_takes.py`) |
| `results/`, `figures/` | Outputs of the scripts |
| `report/` | The project description (LaTeX, ISMIR template) and its PDF |

## The instrument and the data

- T-Stick 571, firmware 240401. Inputs used: the 3-axis accelerometer (m/s²) and the FSR; the gyroscope is recorded too.
- It sends about 20 OSC addresses at about 134.7 frames per second over Wi-Fi to UDP port 8000. Each frame carries the stick's counter (`/TStick_571/test/counter`), which gives the time axis; arrival times on the computer are not used.
- Gestures: 1 = circle, 2 = swing, 3 = mini jab (three short jabs, both hands on the stick). The performer holds the FSR pressed from the start to the end of each gesture; takes are trimmed to the span where it exceeds 600 (about 90 at rest, 2300 pressed). Dips shorter than 50 ms are ignored, and presses shorter than 0.15 s dropped.
- Practice set (`data/raw/practice`): 5 takes per gesture, used to choose the settings. One template per gesture (the take of median duration), 12 tests.
- Final set (`data/raw/final`): 15 takes per gesture. Takes 1-5 are templates; takes 6-15 are tests, performed with deliberate variations noted in `GesturesVariations06-15.txt` (slow, fast, small, large, and combinations).

## Settings

In `common.py`: accelerometer only, each axis divided by its standard deviation over the set's templates; 1000 particles; tolerance 0.8; starting speed range 0.3-2.5. The tolerance and the input were chosen on the practice set. The starting speed range was first 0.5-1.6 and was widened after the practice-set controlled test showed it limited the speed estimates; both versions can be run.

- Option A: all five templates of each gesture; a gesture's probability is the sum over its templates.
- Option B: one template per gesture, the take of median duration.

## Reproducing the results

From the repository's top folder, after `pip install -e ".[examples]"`:

```
python examples/tstick571/scripts/trim_takes.py                         # data/raw -> data/trimmed
python examples/tstick571/scripts/evaluate.py                           # final set, option A: 74/90
python examples/tstick571/scripts/evaluate.py --init-speed 0.5 1.6      # original speed range: 71/90
python examples/tstick571/scripts/evaluate.py --option B --init-speed 0.5 1.6   # 56/90
python examples/tstick571/scripts/evaluate.py --particles 3000 --init-speed 0.5 1.6   # 3000 particles: 74/90
python examples/tstick571/scripts/evaluate.py --set practice --init-speed 0.5 1.6   # 33/36
python examples/tstick571/scripts/controlled.py                         # speed x scale grid (a few minutes)
python examples/tstick571/scripts/controlled.py --init-speed 0.5 1.6
python examples/tstick571/scripts/figures.py
python examples/tstick571/scripts/process_figure.py
```

Runs use fixed random seeds (0, 1, 2), so every number is reproducible; only the time per frame changes from machine to machine.

## Recording new takes

```
python tools/record_osc.py --listen
python tools/record_osc.py --plot /TStick_571/raw/accl:3:"Acceleration (m/s²)" \
    --plot /TStick_571/raw/gyro:3:"Angular rate (rad/s)" --plot /TStick_571/raw/fsr:1:FSR \
    --gesture 1 --outdir examples/tstick571/data/raw/new
```

The stick must send to this computer's IP address, port 8000.

## Reference

Niyonsenga, Albert-Ngabo, and Marcelo M. Wanderley. 2024. "Take Five: Improving Maintainability and Reliability of the T-Stick." In *Proceedings of the International Conference on New Interfaces for Musical Expression (NIME)*, 5-11. Utrecht. https://doi.org/10.5281/zenodo.13904766.
