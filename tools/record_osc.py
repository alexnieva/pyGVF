#!/usr/bin/env python3
"""
record_osc.py - record any instrument's Open Sound Control (OSC) messages to CSV,
with a live plot, one file per take. Every message is saved; --plot only chooses
what is drawn.

Usage:
    python tools/record_osc.py --listen                      # 1) list the OSC addresses that arrive, then Ctrl-C
    python tools/record_osc.py --plot /dev/accl:3 --plot /dev/button:1 --gesture 2
                                                             # 2) record takes of gesture 2

--plot ADDRESS[:N[:LABEL]] draws the first N values of ADDRESS (default N = 1) in a
panel of its own; give it once per panel. Example for the T-Stick 571:
    python tools/record_osc.py --plot /TStick_571/raw/accl:3:"Acceleration (m/s²)" \
        --plot /TStick_571/raw/gyro:3:"Angular rate (rad/s)" --plot /TStick_571/raw/fsr:1:FSR

Keys in the plot window (click it first so it has the keyboard):
    space    start / stop a take; it is saved at once as g<gesture>_take<NN>.csv
    x        delete the take just saved (only the most recent one)
    1 ... 9  change the gesture number used in the file name
    q        quit

Each take is saved as one CSV file (default folder: ./takes), one row per OSC message:
    t_s      arrival time in seconds since the take started (Mac clock)
    address  OSC address, e.g. /TStick_571/raw/accl
    index    message number for that address within the take (0, 1, 2, ...)
    v1 ...   the values in the message
Lines that start with # at the top hold notes about the take (pandas: read_csv(path, comment="#")).
Nothing is merged, resampled or trimmed here: that happens later, offline.
"""
import argparse
import csv
import os
import socket
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime

import numpy as np

try:
    from pythonosc.dispatcher import Dispatcher
    from pythonosc.osc_server import BlockingOSCUDPServer
except ImportError:
    sys.exit("python-osc is missing. Install it with:  pip install python-osc")


def parse_panel(spec):
    """'ADDRESS[:N[:LABEL]]' -> (address, n, label)."""
    parts = spec.split(":", 2)
    n = int(parts[1]) if len(parts) > 1 and parts[1] else 1
    return parts[0], n, parts[2] if len(parts) > 2 else parts[0]

WINDOW_S = 5.0  # seconds shown in the live plot


class Receiver:
    """Receives OSC messages in a background thread and stamps each one on arrival."""

    def __init__(self, ip, port, keep_s=WINDOW_S + 1):
        self.lock = threading.Lock()
        self.t0 = time.perf_counter_ns()
        self.keep_s = keep_s
        self.recent = defaultdict(deque)      # address -> deque of (t, values), last keep_s seconds
        self.counts = defaultdict(int)        # address -> messages since start
        self.recording = False
        self.take_t0 = 0.0
        self.take = []                        # rows (t_s, address, values) of the current take
        disp = Dispatcher()
        disp.set_default_handler(self._on_message)
        self.server = BlockingOSCUDPServer((ip, port), disp)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()

    def now(self):
        return (time.perf_counter_ns() - self.t0) / 1e9

    def _on_message(self, address, *args):
        t = self.now()                        # stamp first, before anything else
        values = tuple(args)
        with self.lock:
            self.counts[address] += 1
            dq = self.recent[address]
            dq.append((t, values))
            while dq and t - dq[0][0] > self.keep_s:
                dq.popleft()
            if self.recording:
                self.take.append((t - self.take_t0, address, values))

    def start_take(self):
        with self.lock:
            self.take = []
            self.take_t0 = self.now()
            self.recording = True

    def stop_take(self):
        with self.lock:
            self.recording = False
            rows, self.take = self.take, []
        return rows

    def snapshot(self, address):
        with self.lock:
            return list(self.recent.get(address, ()))

    def counts_copy(self):
        with self.lock:
            return dict(self.counts)


def local_ip():
    """The Mac's address on the current network (no packet is sent)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.8.1", 9))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "unknown"


def arrival_stats(times):
    """Rate, median interval, longest gap and share of near-zero intervals (clumping) in ms."""
    t = np.asarray(times)
    if len(t) < 3:
        return None
    dt = np.diff(t) * 1000
    dur = t[-1] - t[0]
    return dict(n=len(t), rate=len(t) / dur if dur > 0 else 0.0, median_ms=float(np.median(dt)),
                max_gap_ms=float(dt.max()), clumped_pct=float(np.mean(dt < 0.5) * 100))


def report(rows):
    by_addr = defaultdict(list)
    for t, a, _ in rows:
        by_addr[a].append(t)
    dur = rows[-1][0] if rows else 0.0
    print(f"\nTake: {len(rows)} messages, {dur:.2f} s")
    for a in sorted(by_addr):
        s = arrival_stats(by_addr[a])
        if s:
            print(f"  {a}: {s['n']} msgs, {s['rate']:.1f}/s, median interval {s['median_ms']:.1f} ms, "
                  f"longest gap {s['max_gap_ms']:.1f} ms, {s['clumped_pct']:.0f}% arrived together")
        else:
            print(f"  {a}: {len(by_addr[a])} msgs")


def next_name(outdir, gesture):
    k = 1
    while os.path.exists(os.path.join(outdir, f"g{gesture}_take{k:02d}.csv")):
        k += 1
    return f"g{gesture}_take{k:02d}"


def save_take(rows, path, meta):
    width = max((len(r[2]) for r in rows), default=0)
    counters = defaultdict(int)
    with open(path, "w", newline="") as f:
        for k, v in meta.items():
            f.write(f"# {k}: {v}\n")
        w = csv.writer(f)
        w.writerow(["t_s", "address", "index"] + [f"v{i + 1}" for i in range(width)])
        for t, a, vals in rows:
            w.writerow([f"{t:.6f}", a, counters[a]] + list(vals) + [""] * (width - len(vals)))
            counters[a] += 1


def autosave(rows, args, state, started_at):
    """Save the take at once under the next free name. Returns the path, or None."""
    if not rows:
        print("\nNo messages arrived during the take: nothing saved. Is the instrument sending here?")
        return None
    report(rows)
    path = os.path.join(args.outdir, next_name(args.outdir, state["gesture"]) + ".csv")
    meta = {"recorded": started_at, "gesture": state["gesture"], "port": args.port,
            "plotted": " ".join(a for a, _, _ in args.panels), "recorder": "pyGVF tools/record_osc.py",
            "note": "t_s = arrival time on this computer"}
    save_take(rows, path, meta)
    print(f"Saved {path}   (press x in the plot window to delete this take)")
    return path


def listen(rec):
    print("Listening. Every address that arrives is listed every 2 s. Ctrl-C to stop.")
    last = {}
    try:
        while True:
            time.sleep(2)
            c = rec.counts_copy()
            if not c:
                print("  nothing yet...")
                continue
            for a in sorted(c):
                print(f"  {a}: {(c[a] - last.get(a, 0)) / 2:.0f}/s")
            print()
            last = c
    except KeyboardInterrupt:
        pass


def run_plot(rec, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    for key in ("keymap.save", "keymap.quit", "keymap.fullscreen", "keymap.grid"):
        plt.rcParams[key] = []                         # keep s, q, f, g free for this program
    state = {"gesture": args.gesture, "started_at": None}

    PANELS = args.panels
    fig, axs = plt.subplots(len(PANELS), 1, sharex=True, figsize=(10, 2.3 * len(PANELS) + 0.6), squeeze=False)
    axs = axs[:, 0]
    colors = ["#1f77b4", "#d95f02", "#555555"]
    styles = ["-", "--", ":"]
    lines = []
    for ax, (name, k, label) in zip(axs, PANELS):
        ls = [ax.plot([], [], color=colors[i % 3], ls=styles[i % 3], lw=1.2, label=f"v{i + 1}")[0]
              for i in range(k)]
        ax.set_ylabel(label)
        ax.set_xlim(-WINDOW_S, 0)
        if k > 1:
            ax.legend(loc="upper left", ncol=min(k, 6), frameon=False)
        lines.append(ls)
    axs[-1].set_xlabel("Time (s, 0 = now)")
    status = fig.text(0.01, 0.005, "", fontsize=9, family="monospace")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))

    def update(_):
        now = rec.now()
        for ax, (name, k, _), ls in zip(axs, PANELS, lines):
            snap = rec.snapshot(name)
            if not snap:
                continue
            t = np.array([s[0] for s in snap]) - now
            v = np.array([list(s[1][:k]) + [np.nan] * (k - len(s[1][:k])) for s in snap], dtype=float)
            for i, line in enumerate(ls):
                line.set_data(t, v[:, i])
            ax.relim()
            ax.autoscale_view(scalex=False)
        first = PANELS[0][0]
        acc = [s[0] for s in rec.snapshot(first) if now - s[0] <= 1.0]
        st = arrival_stats(acc)
        line = (f"{first} last 1 s: {st['rate']:.0f} msgs/s, longest gap {st['max_gap_ms']:.0f} ms, "
                f"{st['clumped_pct']:.0f}% arrived together" if st else f"{first}: no data in the last second")
        status.set_text(line)
        if rec.recording:
            fig.suptitle(f"RECORDING gesture {state['gesture']}  {now - rec.take_t0:.1f} s   (space = stop)",
                         color="#c00000")
        else:
            fig.suptitle(f"Ready: gesture {state['gesture']}   (space = record, x = delete last, "
                         f"1-9 = gesture, q = quit)", color="black")
        return []

    def on_key(event):
        try:
            if event.key == " ":
                if not rec.recording:
                    state["started_at"] = datetime.now().isoformat(timespec="seconds")
                    rec.start_take()
                    print(f"\nRecording gesture {state['gesture']}... (space to stop)")
                else:
                    rows = rec.stop_take()
                    state["last"] = autosave(rows, args, state, state["started_at"])
            elif event.key == "x" and not rec.recording:
                if state.get("last") and os.path.exists(state["last"]):
                    os.remove(state["last"])
                    print(f"Deleted {state['last']}")
                    state["last"] = None
                else:
                    print("Nothing to delete (x only deletes the most recent take, once).")
            elif event.key and event.key.isdigit() and event.key != "0" and not rec.recording:
                state["gesture"] = int(event.key)
                print(f"Gesture set to {state['gesture']}")
            elif event.key == "q":
                plt.close(fig)
        except Exception as e:                       # report problems instead of stopping
            print(f"Problem handling key {event.key!r}: {e!r}")

    fig.canvas.mpl_connect("key_press_event", on_key)
    anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # noqa: F841 (keep a reference)
    plt.show()


def main():
    p = argparse.ArgumentParser(description="Record OSC messages to CSV with a live plot, one file per take.")
    p.add_argument("--port", type=int, default=8000, help="UDP port the instrument sends to (default 8000)")
    p.add_argument("--plot", action="append", default=[], metavar="ADDRESS[:N[:LABEL]]",
                   help="draw the first N values of ADDRESS; repeat for more panels")
    p.add_argument("--gesture", type=int, default=1, help="gesture number for file names (default 1)")
    p.add_argument("--outdir", default="takes", help="folder for the CSV files (default ./takes)")
    p.add_argument("--listen", action="store_true", help="only print the OSC addresses that arrive")
    args = p.parse_args()
    if not args.listen and not args.plot:
        p.error("give at least one --plot ADDRESS (run with --listen to see the addresses)")
    args.panels = [parse_panel(s) for s in args.plot]

    try:
        rec = Receiver("0.0.0.0", args.port)
    except OSError as e:
        sys.exit(f"Cannot listen on port {args.port}: {e}\nIs Max (or another recorder) still using it?")
    rec.start()
    os.makedirs(args.outdir, exist_ok=True)
    print(f"Listening on port {args.port}. The instrument should send to {local_ip()}:{args.port}")
    if args.listen:
        listen(rec)
    else:
        run_plot(rec, args)


if __name__ == "__main__":
    main()
