"""Sanity-check recorded watch data, trimmed CSVs and the train/test dataset.

Read-only: never modifies any data file.

    python aux_tooling/validate_recordings.py                 # raw recordings, trimmed CSVs, train/ + test/
    python aux_tooling/validate_recordings.py --only MM-30DBP  # recordings whose name contains this
    python aux_tooling/validate_recordings.py --plots out_dir  # also save one diagnostic PNG each

Checks for each raw recording (its WristMotion.csv):
  timing     ~100 Hz, no gaps / duplicate / out-of-order timestamps
  units      gravity has magnitude 1 g (would be 9.81 if exported in m/s^2)
  attitude   the quaternion predicts the same gravity direction the watch reports
  physics    gravity + acceleration equals the raw watch accelerometer
             (WatchAccelerometerUncalibrated.csv). This is the key test that the
             acceleration columns are real and not damped/flattened. A small timing offset
             between the two streams is found and removed first; impact spikes are excluded.
  movement   how much the wrist moves vs the training set (train/) for the same exercise
  spikes     brief impacts above 3 g (dropping/racking dumbbells, knocks). They are real but
             not exercise motion: trim them out. They also used to squash plot y-axes.
Trimmed CSVs (output folder) and the dataset CSVs (train/, test/): header, 100 Hz grid,
gravity/quaternion magnitudes, empty cells, spikes and movement level.

Exit code 1 if any check FAILs.
"""
from __future__ import annotations

import argparse
import collections
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trim_core as tc  # noqa: E402

SPIKE_G = 3.0          # |acceleration| above this is treated as an impact
CALM_G = 1.0           # samples above this are left out of the physics comparison
PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "info"


@dataclass
class Result:
    name: str
    checks: List[Tuple[str, str, str]] = field(default_factory=list)  # (check, status, detail)
    plot_data: dict = field(default_factory=dict)

    def add(self, check: str, status: str, detail: str) -> None:
        self.checks.append((check, status, detail))

    @property
    def worst(self) -> str:
        order = {FAIL: 3, WARN: 2, PASS: 1, INFO: 0}
        return max((s for _, s, _ in self.checks), key=order.get, default=INFO)


# ---------------------------------------------------------------------------- helpers
def cols(d: tc.SensorData, *names: str) -> np.ndarray:
    return np.column_stack([d.column(n) for n in names])


def gravity_from_quaternion(q: np.ndarray) -> np.ndarray:
    """Gravity direction in the device frame predicted by attitude quaternions (w,x,y,z):
    R^T @ (0, 0, -1)."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return -np.column_stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def spike_events(t: np.ndarray, a: np.ndarray, thresh: float = SPIKE_G) -> List[Tuple[float, float]]:
    """(time, peak |a|) of impacts, merging peaks closer than 0.25 s."""
    am = np.linalg.norm(a, axis=1)
    idx = np.where(am > thresh)[0]
    events: List[Tuple[float, float]] = []
    for i in idx:
        if events and t[i] - events[-1][0] < 0.25:
            if am[i] > events[-1][1]:
                events[-1] = (events[-1][0], float(am[i]))
        else:
            events.append((float(t[i]), float(am[i])))
    return events


def movement_level(a: np.ndarray, g: np.ndarray, rot: np.ndarray) -> Optional[float]:
    """90th percentile of |acceleration| over the active part (2 s windows with above-median
    rotation), ignoring spikes. Comparable between raw recordings and trimmed sets."""
    am = np.linalg.norm(a, axis=1)
    ok = np.isfinite(am) & np.isfinite(np.linalg.norm(rot, axis=1))
    am, rot = am[ok], rot[ok]
    w = 200
    n = len(am) // w
    if n < 2:
        return float(np.percentile(am[am < CALM_G], 90)) if (am < CALM_G).any() else None
    energy = np.array([np.linalg.norm(rot[i * w:(i + 1) * w], axis=1).mean() for i in range(n)])
    act = np.repeat(energy >= np.median(energy), w)
    act = np.concatenate([act, np.zeros(len(am) - len(act), bool)]) & (am < CALM_G)
    return float(np.percentile(am[act], 90)) if act.any() else None


def train_reference(cfg: dict) -> Dict[str, List[float]]:
    """Movement level of every training CSV, by exercise code."""
    ref: Dict[str, List[float]] = collections.defaultdict(list)
    for f in tc.list_public(tc.split_dir(cfg, "train")):
        try:
            d = tc.load_public(f.path)
        except Exception:  # noqa: BLE001
            continue
        lvl = movement_level(cols(d, "accelerationX", "accelerationY", "accelerationZ"),
                             cols(d, "gravityX", "gravityY", "gravityZ"),
                             cols(d, "rotationRateX", "rotationRateY", "rotationRateZ"))
        if lvl is not None:
            ref[f.activity.upper()].append(lvl)
    return ref


def compare_movement(res: Result, level: Optional[float], codes: List[str],
                     ref: Dict[str, List[float]]) -> None:
    if level is None:
        res.add("movement", INFO, "not enough data to measure")
        return
    vals = [v for c in codes for v in ref.get(c.upper(), [])]
    if not vals:
        res.add("movement", INFO, f"accel p90 {level:.2f} g (no training files for "
                f"{'/'.join(codes) or 'this exercise'} to compare)")
        return
    med = float(np.median(vals))
    ratio = level / med
    status = PASS if 0.5 <= ratio <= 2.0 else WARN
    note = "" if status == PASS else (" much less movement than the training set: check the "
                                      "watch was snug and the reps are in the recording"
                                      if ratio < 0.5 else " much more movement than the training set")
    res.add("movement", status, f"accel p90 {level:.2f} g vs train {codes[0]} median {med:.2f} g "
            f"({ratio:.1f}x, n={len(vals)}){note}")


# ----------------------------------------------------------------------- raw recordings
def check_recording(rec: tc.Recording, cfg: dict, exercises: List[tc.Exercise],
                    ref: Dict[str, List[float]]) -> Result:
    res = Result(rec.name)
    src = rec.export_source(cfg["export_sensor"])
    if src is None:
        res.add("data", INFO, f"no {cfg['export_sensor']} data (watch didn't record): skipped")
        return res
    w = tc.load_sensor(src)
    needed = ["accelerationX", "accelerationY", "accelerationZ", "gravityX", "gravityY",
              "gravityZ", "rotationRateX", "rotationRateY", "rotationRateZ",
              "quaternionW", "quaternionX", "quaternionY", "quaternionZ"]
    mapping = tc.match_export_fields(w.columns)
    missing = [f for f in needed if mapping.get(f) is None]
    if missing:
        res.add("columns", FAIL, "missing " + ", ".join(missing))
        return res
    c = lambda *names: np.column_stack([w.column(mapping[n]) for n in names])  # noqa: E731
    t = w.t
    a = c("accelerationX", "accelerationY", "accelerationZ")
    g = c("gravityX", "gravityY", "gravityZ")
    rot = c("rotationRateX", "rotationRateY", "rotationRateZ")
    q = c("quaternionW", "quaternionX", "quaternionY", "quaternionZ")

    # timing (load_sensor sorts and de-duplicates, so look at the raw column for those)
    head = [h.strip().lower() for h in src.open(encoding="utf-8-sig").readline().split(",")]
    try:
        raw_t = np.loadtxt(src, delimiter=",", skiprows=1, usecols=[head.index("seconds_elapsed")])
    except ValueError:
        raw_t = t  # no seconds_elapsed column (time-only file): use the loaded times
    dt = np.diff(raw_t)
    rate = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 0
    bad_order, dups, gap = int((dt < 0).sum()), int((dt == 0).sum()), float(dt.max() if dt.size else 0)
    ok = 95 <= rate <= 105 and bad_order == 0 and dups == 0 and gap <= cfg["max_gap_s"]
    res.add("timing", PASS if ok else WARN,
            f"{rate:.1f} Hz, max gap {gap * 1000:.0f} ms, {dups} duplicate, {bad_order} out-of-order")

    gm = float(np.mean(np.linalg.norm(g, axis=1)))
    res.add("units", PASS if abs(gm - 1) < 0.02 else FAIL,
            f"mean |gravity| {gm:.3f} g" + ("" if abs(gm - 1) < 0.02 else
                                           " (expected 1.0: wrong units or broken sensor fusion?)"))

    gq = gravity_from_quaternion(q)
    ang = np.degrees(np.arccos(np.clip(np.sum(gq * g, 1) / np.linalg.norm(g, axis=1), -1, 1)))
    med_ang = float(np.median(ang))
    res.add("attitude", PASS if med_ang < 2 else WARN,
            f"quaternion vs gravity direction: median {med_ang:.1f} deg apart")

    rawf = next((f for f in rec.path.iterdir()
                 if f.stem.lower() == "watchaccelerometeruncalibrated" and tc.has_data_rows(f)), None)
    if rawf is None:
        res.add("physics", INFO, "no WatchAccelerometerUncalibrated.csv to compare with")
    else:
        u = tc.load_sensor(rawf)
        ux = [u.column(k) for k in ("x", "y", "z")]
        best = None
        for lag_ms in range(-60, 61, 5):
            tt = t + lag_ms / 1000
            inside = (tt > u.t[0]) & (tt < u.t[-1])
            raw = np.column_stack([np.interp(tt, u.t, x) for x in ux])
            rms = float(np.sqrt(np.mean((raw[inside] - (g + a)[inside]) ** 2)))
            if best is None or rms < best[1]:
                best = (lag_ms, rms, raw, inside)
        lag, _, raw, inside = best
        calm = inside & (np.linalg.norm(a, axis=1) < CALM_G)
        rms = float(np.sqrt(np.mean((raw[calm] - (g + a)[calm]) ** 2)))
        slope = float(np.sum((raw - g)[calm] * a[calm]) / np.sum(a[calm] ** 2))
        ok = rms < 0.05 and 0.85 <= slope <= 1.15
        res.add("physics", PASS if ok else FAIL,
                f"gravity+acceleration vs raw accelerometer: error {rms:.3f} g, scale {slope:.2f} "
                f"(1.00 = acceleration is full-size), stream offset {lag:+d} ms"
                + ("" if ok else " -> acceleration does NOT match the raw sensor"))
        res.plot_data["raw_dyn"] = (raw - g)
        res.plot_data["calm"] = calm

    events = spike_events(t, a)
    if events:
        top = sorted(events, key=lambda e: -e[1])[:4]
        res.add("spikes", WARN, f"{len(events)} impact(s) > {SPIKE_G:g} g, biggest: "
                + ", ".join(f"{p:.1f} g at {s:.1f} s" for s, p in top)
                + " -> trim these out (racking/dropping weights, knocks)")
    else:
        res.add("spikes", PASS, f"none above {SPIKE_G:g} g (max {np.linalg.norm(a, axis=1).max():.1f} g)")

    ex = rec.guess_labels(exercises).get("exercise")
    compare_movement(res, movement_level(a, g, rot), [ex.code, *ex.aliases] if ex else [], ref)
    res.plot_data.update(t=t, a=a, events=events)
    return res


# --------------------------------------------------------- trimmed and dataset CSVs
def check_trimmed(path: Path, cfg: dict, exercises: List[tc.Exercise],
                  ref: Dict[str, List[float]]) -> Result:
    res = Result(path.name)
    header = [h.strip() for h in path.open(encoding="utf-8-sig").readline().split(",")]
    res.add("header", PASS if header == tc.OUTPUT_HEADER else FAIL,
            "matches the dataset format" if header == tc.OUTPUT_HEADER else
            f"differs: {set(header) ^ set(tc.OUTPUT_HEADER) or 'column order'}")
    d = tc.load_public(path)
    dt = np.diff(d.t)
    ok = dt.size and np.allclose(dt, 1 / cfg["sample_rate_hz"], atol=1e-6)
    res.add("timing", PASS if ok else FAIL, f"{len(d.t):,} rows on a "
            f"{'uniform 100 Hz' if ok else 'NON-uniform'} grid")
    g = cols(d, "gravityX", "gravityY", "gravityZ")
    q = cols(d, "quaternionW", "quaternionX", "quaternionY", "quaternionZ")
    a = cols(d, "accelerationX", "accelerationY", "accelerationZ")
    rot = cols(d, "rotationRateX", "rotationRateY", "rotationRateZ")
    fin = np.isfinite(d.values).all(1)
    gm = float(np.mean(np.linalg.norm(g[fin], axis=1)))
    qm = float(np.mean(np.linalg.norm(q[fin], axis=1)))
    res.add("units", PASS if abs(gm - 1) < 0.02 and abs(qm - 1) < 0.01 else FAIL,
            f"mean |gravity| {gm:.3f} g, |quaternion| {qm:.3f}")
    empty = int((~fin).sum())
    res.add("empty", PASS if empty == 0 else WARN, f"{empty} rows with empty sensor cells")
    events = spike_events(d.t[fin], a[fin])
    res.add("spikes", WARN if events else PASS,
            (f"{len(events)} impact(s) > {SPIKE_G:g} g, biggest {max(p for _, p in events):.1f} g "
             f"at {max(events, key=lambda e: e[1])[0]:.1f} s -> consider trimming tighter")
            if events else f"none above {SPIKE_G:g} g")
    code = ""
    try:
        import csv
        with path.open(encoding="utf-8-sig") as fh:
            row = next(csv.DictReader(fh))
            code = (row.get("activity") or "").strip()
    except (StopIteration, OSError):
        pass
    ex = next((e for e in exercises if e.code.upper() == code.upper()), None)
    compare_movement(res, movement_level(a[fin], g[fin], rot[fin]),
                     [ex.code, *ex.aliases] if ex else ([code] if code else []), ref)
    res.plot_data.update(t=d.t[fin], a=a[fin], events=events)
    return res


# --------------------------------------------------------------------------------- output
def print_result(res: Result) -> None:
    mark = {PASS: "PASS", WARN: "WARN", FAIL: "FAIL", INFO: "  - "}
    print(f"\n{res.name}  [{res.worst}]")
    for check, status, detail in res.checks:
        print(f"  {mark[status]:4s}  {check:9s} {detail}")


def save_plot(res: Result, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pd = res.plot_data
    if "a" not in pd:
        return
    t, a = pd["t"], pd["a"]
    am = np.linalg.norm(a, axis=1)
    rows = 2 if "raw_dyn" in pd else 1
    fig, axes = plt.subplots(rows, 1, figsize=(12, 3.2 * rows), squeeze=False)
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e6e5e0"
    ax = axes[0, 0]
    ax.plot(t, am, color="#2a78d6", lw=0.7)
    lo, hi = np.percentile(am, [0.5, 99.5])
    ax.set_ylim(0, hi * 1.15 + 0.05)
    labelled: List[float] = []
    for s, p in sorted(pd.get("events", []), key=lambda e: -e[1]):  # biggest first
        ax.axvline(s, color="#c98500", lw=0.8, alpha=0.6)
        if all(abs(s - x) > 2.0 for x in labelled):  # don't overprint nearby labels
            ax.annotate(f"{p:.1f} g", (s, hi * 1.1), color="#c98500", fontsize=8, ha="center")
            labelled.append(s)
    ax.set_title("|acceleration| (y-axis ignores spikes; impacts marked in amber)",
                 loc="left", fontsize=10, color=ink)
    ax.set_ylabel("g", color=ink2)
    if rows == 2:
        dyn, calm = pd["raw_dyn"], pd["calm"]
        k = int(np.argmax(np.convolve(am * calm, np.ones(500), "valid")))   # busiest 5 s
        sl = slice(k, k + 500)
        ax2 = axes[1, 0]
        ax2.plot(t[sl], dyn[sl, 0], color="#8d8c84", lw=2.2, label="raw accelerometer - gravity")
        ax2.plot(t[sl], a[sl, 0], color="#2a78d6", lw=0.9, label="WristMotion accelerationX")
        ax2.set_title("Physics check, X axis, busiest 5 s: the two lines should lie on top of "
                      "each other", loc="left", fontsize=10, color=ink)
        ax2.set_ylabel("g", color=ink2)
        ax2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8,
                   frameon=False)
    for axx in axes[:, 0]:
        axx.grid(True, color=grid, lw=0.6)
        axx.tick_params(colors=ink2, labelsize=8)
        for sp in axx.spines.values():
            sp.set_color(grid)
    axes[-1, 0].set_xlabel("seconds", color=ink2)
    fig.suptitle(f"{res.name}  [{res.worst}]", x=0.01, ha="left", fontsize=11, color=ink)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{Path(res.name).stem}.png", dpi=100)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", help="only check names containing this text")
    ap.add_argument("--plots", type=Path, help="folder to save one diagnostic PNG per file")
    ap.add_argument("--no-trimmed", action="store_true", help="skip the trimmed CSVs")
    ap.add_argument("--no-dataset", action="store_true", help="skip the train/ and test/ CSVs")
    args = ap.parse_args()

    cfg = tc.load_config()
    exercises = tc.load_exercises(cfg)
    print("Reading training-set reference data...", flush=True)
    ref = train_reference(cfg)
    results: List[Result] = []

    raw_dir = tc.resolve_path(cfg["raw_data_dir"])
    print(f"\n=== Raw recordings: {tc.to_config_path(raw_dir)} ===")
    if not raw_dir.is_dir():
        print("  (folder not found on this machine - skipped)")
    for rec in tc.list_recordings(raw_dir):
        if args.only and args.only.lower() not in rec.name.lower():
            continue
        try:
            res = check_recording(rec, cfg, exercises, ref)
        except Exception as e:  # noqa: BLE001
            res = Result(rec.name)
            res.add("load", FAIL, str(e))
        print_result(res)
        results.append(res)
        if args.plots:
            save_plot(res, args.plots)

    csv_dirs = []
    if not args.no_trimmed:
        csv_dirs.append(("Trimmed CSVs", tc.resolve_path(cfg["output_dir"])))
    if not args.no_dataset:
        csv_dirs += [("Train set", tc.split_dir(cfg, "train")),
                     ("Test set", tc.split_dir(cfg, "test"))]
    for title, folder in csv_dirs:
        if not folder.is_dir():
            continue
        print(f"\n=== {title}: {tc.to_config_path(folder)} ===")
        for f in sorted(folder.glob("*.csv")):
            if args.only and args.only.lower() not in f.name.lower():
                continue
            try:
                res = check_trimmed(f, cfg, exercises, ref)
            except Exception as e:  # noqa: BLE001
                res = Result(f.name)
                res.add("load", FAIL, str(e))
            print_result(res)
            results.append(res)
            if args.plots:
                save_plot(res, args.plots)

    counts = collections.Counter(r.worst for r in results)
    print(f"\n=== Summary: {len(results)} checked - {counts.get(PASS, 0)} pass, "
          f"{counts.get(WARN, 0)} warn, {counts.get(FAIL, 0)} fail, {counts.get(INFO, 0)} skipped ===")
    if args.plots:
        print(f"Plots saved in {args.plots}")
    return 1 if counts.get(FAIL) else 0


if __name__ == "__main__":
    sys.exit(main())
