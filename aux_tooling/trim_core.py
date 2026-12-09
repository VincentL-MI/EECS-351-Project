"""Non-GUI logic for the Data Handler (data_handler.py): config, recordings, sensor loading, export.

Kept separate from the GUI so it can be imported from notebooks or tested on its own.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent
CONFIG_PATH = TOOL_DIR / "data_handler_config.json"

DEFAULT_CONFIG = {
    "raw_data_dir": "data_raw_ours",
    "output_dir": "data_formatted",
    "exercises_file": "aux_tooling/exercises.json",
    "export_sensor": "WristMotion",
    "sample_rate_hz": 100,
    "max_gap_s": 0.1,
    "filename_template": "{date}_{code}{weight}{set}_R{reps}-{start}",
    "unknown_reps_token": "UNK",
    "train_dir": "train",
    "test_dir": "test",
    "phone_mode": False,
    "phone_output_dir": "data_formatted_phone",
    "public_data_dir": "data_raw_public",
}

# Column layout of the dataset CSVs (train/, test/). Exports follow it exactly.
WRIST_FIELDS = [
    "rotationRateX", "rotationRateY", "rotationRateZ",
    "gravityX", "gravityY", "gravityZ",
    "accelerationX", "accelerationY", "accelerationZ",
    "quaternionW", "quaternionX", "quaternionY", "quaternionZ",
]
OUTPUT_HEADER = (
    ["secondsElapsed"]
    + ["wristMotion_" + f for f in WRIST_FIELDS]
    + ["weight", "set", "reps", "activity", "activityEncoded"]
)

def is_watch_sensor(stem: str) -> bool:
    """SensorLogger names Apple Watch streams WristMotion, Watch*, and HeartRate; everything
    else (Accelerometer, Gyroscope, Gravity, Orientation, Magnetometer, ...) is the phone.
    The dataset is watch-only, so only watch streams may ever be exported."""
    s = stem.lower()
    return s == "wristmotion" or s.startswith("watch") or s == "heartrate"


# ------------------------------------------------------------------- phone mode
# A phone worn on the wrist records the same CoreMotion device-motion quantities as the
# watch's WristMotion stream, but SensorLogger splits them over four files. Phone mode
# merges them into one virtual stream, PhoneWristMotion, with WristMotion's column names
# and units, so the exported CSVs have exactly the same columns as the watch ones.
PHONE_MOTION_STEM = "PhoneWristMotion"
PHONE_MOTION_SOURCES = ("Gyroscope", "Gravity", "Accelerometer", "Orientation")
STANDARD_GRAVITY = 9.80665


def is_exportable(stem: str) -> bool:
    """Watch streams, plus the merged phone stream (phone mode)."""
    return is_watch_sensor(stem) or stem.lower() == PHONE_MOTION_STEM.lower()


def is_phone_motion(path: Path) -> bool:
    return path.stem.lower() == PHONE_MOTION_STEM.lower()


def export_sensor(cfg: dict) -> str:
    """The stream exports are built from in the current mode."""
    return PHONE_MOTION_STEM if cfg.get("phone_mode") else cfg["export_sensor"]


def output_dir_key(cfg: dict) -> str:
    """Config key of the export folder in the current mode. Phone CSVs get their own folder
    so they're never mixed into the watch training data by accident."""
    return "phone_output_dir" if cfg.get("phone_mode") else "output_dir"


def output_dir(cfg: dict) -> Path:
    key = output_dir_key(cfg)
    return resolve_path(cfg.get(key) or DEFAULT_CONFIG[key])


def split_dir(cfg: dict, which: str) -> Path:
    """The dataset folder the models read: which = "train" or "test"."""
    key = f"{which}_dir"
    return resolve_path(cfg.get(key) or DEFAULT_CONFIG[key])


# Files in a recording folder that are not plottable sensor streams.
NON_SENSOR_FILES = {"Metadata", "Manifest", "Annotation"}

_DATETIME_SUFFIX = re.compile(r"-(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$")


# --------------------------------------------------------------------------- config
def resolve_path(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path)


def to_config_path(path: Path) -> str:
    """Store paths inside the repo as relative (portable across machines)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, encoding="utf-8") as fh:
            cfg.update(json.load(fh))
    else:
        save_config(cfg)
    return cfg


def save_config(cfg: dict) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")


# ------------------------------------------------------------------------ exercises
@dataclass
class Exercise:
    name: str
    code: str
    encoded: int
    aliases: List[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.name} ({self.code})"


def load_exercises(cfg: dict) -> List[Exercise]:
    with open(resolve_path(cfg["exercises_file"]), encoding="utf-8") as fh:
        data = json.load(fh)
    items = data["exercises"] if isinstance(data, dict) else data
    return [
        Exercise(e["name"], e["code"], int(e.get("encoded", -1)), list(e.get("aliases", [])))
        for e in items
    ]


# ----------------------------------------------------------------------- recordings
@dataclass
class Recording:
    path: Path
    metadata: Dict[str, str]

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def start_time(self) -> Optional[datetime]:
        """Local wall-clock time the recording started (seconds_elapsed == 0)."""
        text = self.metadata.get("recording time")
        if not text:
            m = _DATETIME_SUFFIX.search(self.name)
            text = m.group(1) if m else None
        if not text:
            return None
        try:
            return datetime.strptime(text, "%Y-%m-%d_%H-%M-%S")
        except ValueError:
            return None

    @property
    def device(self) -> str:
        return self.metadata.get("device name", "")

    def _csv_files(self) -> List[Path]:
        return [f for f in self.path.iterdir()
                if f.is_file() and f.suffix.lower() == ".csv" and not f.name.startswith(".")]

    def export_source(self, sensor: str) -> Optional[Path]:
        """The CSV exports are built from (matched case-insensitively), or None if it's
        missing or has no data rows. For the merged phone stream this is a virtual path
        (the file doesn't exist; load_sensor builds it from the phone CSVs)."""
        if sensor.lower() == PHONE_MOTION_STEM.lower():
            if all(self.export_source(s) is not None for s in PHONE_MOTION_SOURCES):
                return self.path / f"{PHONE_MOTION_STEM}.csv"
            return None
        for f in self._csv_files():
            if f.stem.lower() == sensor.lower() and has_data_rows(f):
                return f
        return None

    def sensor_files(self, first: str = "WristMotion") -> List[Path]:
        """Every CSV in the folder with at least one data row (whatever sensors the
        recording happens to have), the export sensor first, then alphabetical. With
        first=PhoneWristMotion, the merged phone stream is listed first if it can be built."""
        skip = {n.lower() for n in NON_SENSOR_FILES}
        files = [f for f in self._csv_files()
                 if f.stem.lower() not in skip and has_data_rows(f)]
        files = sorted(files, key=lambda f: (f.stem.lower() != first.lower(), f.stem.lower()))
        if first.lower() == PHONE_MOTION_STEM.lower():
            merged = self.export_source(PHONE_MOTION_STEM)
            if merged is not None:
                files.insert(0, merged)
        return files

    def guess_labels(self, exercises: List[Exercise]) -> Dict[str, object]:
        """Best-effort guess of exercise/reps/set from the folder name, e.g.
        'MM-PULL_x5-2026-...' -> APULL, 5 reps; 'KL-SBLP-Set1-...' -> SBLP, set 1."""
        stem = _DATETIME_SUFFIX.sub("", self.name)
        out: Dict[str, object] = {}
        m = re.search(r"x(\d+)(?=$|[-_\s])", stem, re.I)
        if m:
            out["reps"] = int(m.group(1))
        m = re.search(r"set[\s_-]*(\d+)", stem, re.I)
        if m:
            out["set"] = int(m.group(1))
        lookup = {}
        for ex in exercises:
            for token in [ex.code, *ex.aliases, ex.name.replace(" ", "")]:
                lookup[token.upper()] = ex
        for token in re.split(r"[-_\s]+", stem):
            token = re.sub(r"x\d+$", "", token, flags=re.I).upper()
            if token in lookup:
                out["exercise"] = lookup[token]
                break
        return out


def split_recording_name(rec: Recording) -> Tuple[str, str]:
    """('MM-SQUAT_x6', '16 Nov 2026 · 12:44:23') for display."""
    title = _DATETIME_SUFFIX.sub("", rec.name) or rec.name
    st = rec.start_time
    return title, (st.strftime("%d %b %Y · %H:%M:%S") if st else "")


def has_data_rows(path: Path) -> bool:
    """True if the CSV has a header plus at least one non-blank row."""
    try:
        if path.stat().st_size == 0:
            return False
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            lines = 0
            for line in fh:
                if line.strip():
                    lines += 1
                    if lines >= 2:
                        return True
    except OSError:
        pass
    return False


def read_metadata(folder: Path) -> Dict[str, str]:
    meta = folder / "Metadata.csv"
    if not meta.exists() or meta.stat().st_size == 0:
        return {}
    with open(meta, newline="", encoding="utf-8-sig", errors="replace") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return {}
    return {k.strip(): v.strip() for k, v in zip(rows[0], rows[1])}


def list_recordings(raw_dir: Path) -> List[Recording]:
    if not raw_dir.is_dir():
        return []
    return [
        Recording(d, read_metadata(d))
        for d in sorted(raw_dir.iterdir(), key=lambda p: p.name.lower())
        if d.is_dir() and not d.name.startswith(".")
    ]


# -------------------------------------------------------------------------- sensors
@dataclass
class SensorData:
    path: Path
    t: np.ndarray                  # seconds_elapsed, sorted, unique
    columns: List[str]             # value column names (excludes time columns)
    values: np.ndarray             # shape (len(t), len(columns))

    def column(self, name: str) -> np.ndarray:
        return self.values[:, self.columns.index(name)]


def _parse_tolerant(path: Path, ncols: int) -> np.ndarray:
    """Slow but forgiving CSV parse: text cells become NaN, short rows are padded,
    long rows truncated."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for row in reader:
            if not row or not any(c.strip() for c in row):
                continue
            vals = []
            for cell in row[:ncols]:
                try:
                    vals.append(float(cell))
                except ValueError:
                    vals.append(np.nan)
            vals.extend([np.nan] * (ncols - len(vals)))
            rows.append(vals)
    return np.array(rows, dtype=float).reshape(-1, ncols)


def _parse_filled(path: Path, ncols: int) -> np.ndarray:
    """Fast path for CSVs with empty cells and/or text columns (e.g. the dataset CSVs):
    fill empty cells with 'nan', skip columns that hold text, then use numpy's C parser.
    Raises ValueError for ragged files (the tolerant parser handles those)."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        fh.readline()
        body = fh.read()
    sample = [ln.split(",") for ln in body.splitlines()[:300] if ln.strip()]
    if not sample or any(len(r) != ncols for r in sample):
        raise ValueError("ragged rows")

    def numeric(j: int) -> bool:
        for r in sample:
            cell = r[j].strip()
            if cell:
                try:
                    float(cell)
                except ValueError:
                    return False
        return True

    cols = [j for j in range(ncols) if numeric(j)]
    body = re.sub(r"(?<=,)(?=,|\r|\n|$)", "nan", body)        # empty cells mid/end of row
    body = re.sub(r"^(?=,)", "nan", body, flags=re.M)             # empty first cell
    vals = np.loadtxt(io.StringIO(body), delimiter=",", usecols=cols, ndmin=2, dtype=float)
    data = np.full((vals.shape[0], ncols), np.nan)
    data[:, cols] = vals
    return data


def _epoch_ns(folder: Path) -> Optional[float]:
    try:
        return float(read_metadata(folder)["recording epoch time"]) * 1e6
    except (KeyError, ValueError):
        return None


def load_sensor(path: Path) -> SensorData:
    """Load any SensorLogger-style CSV. Time comes from 'seconds_elapsed', or failing
    that from a 'time' column (relative to the recording epoch in Metadata.csv so it
    lines up with the other sensors). Every other column that holds numbers is kept.
    The virtual PhoneWristMotion.csv is built from the phone CSVs (load_phone_motion)."""
    if is_phone_motion(path) and not path.exists():
        return load_phone_motion(path.parent)
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        header = next(csv.reader(fh), None)
    if not header:
        raise ValueError(f"{path.name} is empty")
    header = [h.strip() for h in header]
    # Normalise names so 'seconds_elapsed' and 'secondsElapsed' are both recognised.
    lower = [re.sub(r"[^a-z0-9]", "", h.lower()) for h in header]
    lower = ["seconds_elapsed" if h == "secondselapsed" else h for h in lower]
    try:
        data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, dtype=float)
        if data.shape[1] != len(header):
            raise ValueError("column count mismatch")
    except ValueError:
        try:
            data = _parse_filled(path, len(header))
        except ValueError:
            data = _parse_tolerant(path, len(header))
    if data.size == 0:
        raise ValueError(f"{path.name} has no data rows")

    if "seconds_elapsed" in lower:
        t = data[:, lower.index("seconds_elapsed")]
    elif "time" in lower:
        raw = data[:, lower.index("time")]
        finite = raw[np.isfinite(raw)]
        if finite.size == 0:
            raise ValueError(f"{path.name}: the 'time' column has no numbers")
        mag = np.nanmax(np.abs(finite))
        scale = 1e9 if mag > 1e17 else 1e6 if mag > 1e14 else 1e3 if mag > 1e11 else 1.0
        epoch = _epoch_ns(path.parent) if scale == 1e9 else None
        base = epoch if epoch is not None else float(np.nanmin(finite))
        t = (raw - base) / scale
    else:
        raise ValueError(f"{path.name} has no 'seconds_elapsed' or 'time' column")

    keep = [i for i, h in enumerate(lower)
            if h not in ("time", "seconds_elapsed") and np.isfinite(data[:, i]).any()]
    ok = np.isfinite(t)
    t, vals = t[ok], data[ok][:, keep]
    if t.size == 0:
        raise ValueError(f"{path.name} has no rows with a valid time")
    order = np.argsort(t, kind="stable")
    t, uniq = np.unique(t[order], return_index=True)
    return SensorData(path, t, [header[i] for i in keep], vals[order][uniq])


def _pick(sd: SensorData, *names: str) -> np.ndarray:
    """Column by name, ignoring case."""
    lower = [c.lower() for c in sd.columns]
    for n in names:
        if n.lower() in lower:
            return sd.column(sd.columns[lower.index(n.lower())])
    raise ValueError(f"{sd.path.name} has no {' / '.join(names)} column")


def _on_grid(sd: SensorData, col: np.ndarray, t: np.ndarray) -> np.ndarray:
    """col (sampled at sd.t) on the time base t. The phone streams normally share
    timestamps exactly; otherwise interpolate (NaN outside sd's span)."""
    if len(sd.t) == len(t) and np.allclose(sd.t, t):
        return col
    ok = np.isfinite(col)
    if ok.sum() < 2:
        return np.full(len(t), np.nan)
    return np.interp(t, sd.t[ok], col[ok], left=np.nan, right=np.nan)


def gravity_from_quaternion(q: np.ndarray) -> np.ndarray:
    """Unit gravity direction in the device frame implied by attitude quaternions (w, x, y,
    z), in CoreMotion's convention (world z up, gravity = (0, 0, -1) when lying face up)."""
    w, x, y, z = q.T
    return -np.column_stack([2 * (x * z - w * y), 2 * (y * z + w * x),
                             1 - 2 * (x * x + y * y)])


def load_phone_motion(folder: Path) -> SensorData:
    """Merge a phone recording's Gyroscope, Gravity, Accelerometer and Orientation CSVs into
    one stream laid out like the watch's WristMotion.csv:

      rotationRateX/Y/Z   <- Gyroscope x/y/z            (rad/s, unchanged)
      gravityX/Y/Z        <- Gravity x/y/z              (m/s^2 -> g)
      accelerationX/Y/Z   <- Accelerometer x/y/z        (gravity-free user accel, m/s^2 -> g)
      quaternionW/X/Y/Z   <- Orientation qw/qx/qy/qz
      pitch, roll, yaw    <- Orientation (radians, unchanged)

    On iOS (SensorLogger, standardisation off) all four come from the same CoreMotion
    device-motion sample as the watch's WristMotion, so the axes and signs already match;
    SensorLogger only scales acceleration and gravity by 9.80665 to m/s^2. Both corrections
    are worked out from the data rather than assumed: the unit from |gravity| (~9.8 vs ~1),
    and the sign by checking gravity against the attitude quaternion (flipped if they
    disagree, e.g. Android's opposite accelerometer convention)."""
    rec = Recording(folder, read_metadata(folder))
    src = {}
    for name in PHONE_MOTION_SOURCES:
        p = rec.export_source(name)
        if p is None:
            raise ValueError(f"Phone mode needs {name}.csv with data in {folder.name}")
        src[name] = load_sensor(p)
    gyro, grav, acc, ori = (src[n] for n in PHONE_MOTION_SOURCES)
    t = gyro.t

    def vec(sd: SensorData) -> np.ndarray:
        return np.column_stack([_on_grid(sd, _pick(sd, a), t) for a in "xyz"])

    rot, g, a = vec(gyro), vec(grav), vec(acc)
    q = np.column_stack([_on_grid(ori, _pick(ori, "qw", "quaternionW"), t),
                         _on_grid(ori, _pick(ori, "qx", "quaternionX"), t),
                         _on_grid(ori, _pick(ori, "qy", "quaternionY"), t),
                         _on_grid(ori, _pick(ori, "qz", "quaternionZ"), t)])

    g_mag = np.nanmedian(np.linalg.norm(g, axis=1))
    if np.isfinite(g_mag) and g_mag > 3:          # m/s^2 -> g (WristMotion is in g)
        g, a = g / STANDARD_GRAVITY, a / STANDARD_GRAVITY
    agree = np.nansum(g * gravity_from_quaternion(q), axis=1)
    if np.nanmedian(agree) < 0:                   # opposite sign convention
        g, a = -g, -a

    cols = [*WRIST_FIELDS]
    values = [rot, g, a, q]
    for angle in ("pitch", "roll", "yaw"):
        try:
            values.append(_on_grid(ori, _pick(ori, angle), t)[:, None])
            cols.append(angle)
        except ValueError:
            pass
    return SensorData(folder / f"{PHONE_MOTION_STEM}.csv", t, cols, np.hstack(values))


def group_columns(columns: List[str]) -> List[Tuple[str, List[str]]]:
    """Group axis components so each group gets one plot:
    rotationRateX/Y/Z -> 'rotationRate'; qx/qw -> 'quaternion'; x/y/z -> 'x / y / z';
    anything else (pitch, roll, yaw, bpm) shares one group."""
    groups: Dict[str, List[str]] = {}
    for c in columns:
        m = re.match(r"^(.+[a-z])([XYZW])$", c) or re.match(r"^(.+?)[_\-\s]([xyzwXYZW])$", c)
        if m:
            key = m.group(1)
        elif re.match(r"^q[xyzw]$", c):
            key = "quaternion"
        elif c in ("x", "y", "z", "w"):
            key = "x / y / z"
        else:
            key = ""
        groups.setdefault(key, []).append(c)
    out = []
    for key, cols in groups.items():
        if key == "":
            key = " / ".join(cols)
        out.append((key, cols))
    return out


# --------------------------------------------------------------------------- export
@dataclass
class ExportRequest:
    recording: Recording
    exercise: Exercise
    start_s: float
    end_s: float
    reps: Optional[int]            # None = unknown
    set_no: Optional[int] = None
    weight: Optional[float] = None


def _num_token(x: float) -> str:
    """61 -> '61', 7.5 -> '7_5' (matches the dataset's file naming)."""
    s = f"{x:g}"
    return s.replace(".", "_")


def build_filename(req: ExportRequest, cfg: dict) -> str:
    template = cfg["filename_template"]
    rec_start = req.recording.start_time
    seg_start = rec_start + timedelta(seconds=req.start_s) if rec_start else None
    fields = {
        "date": rec_start.strftime("%d%m%y") if rec_start else "000000",
        "code": req.exercise.code,
        "reps": str(req.reps) if req.reps is not None else cfg.get("unknown_reps_token", "UNK"),
        "weight": f"_W{_num_token(req.weight)}" if req.weight is not None else "",
        "set": f"_S{req.set_no}" if req.set_no is not None else "",
        "start": seg_start.strftime("%Y-%m-%d_%H-%M-%S") if seg_start else "unknown",
        "recording": req.recording.name,
    }
    name = template.format(**fields)
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)  # keep it valid on Windows too
    return name if name.lower().endswith(".csv") else name + ".csv"


def _norm_field(name: str) -> str:
    n = re.sub(r"[^a-z0-9]", "", name.lower())
    return n[len("wristmotion"):] if n.startswith("wristmotion") and len(n) > 11 else n


def match_export_fields(columns: List[str]) -> Dict[str, Optional[str]]:
    """Map each output field to the source column holding it, ignoring column order,
    extra columns, case, underscores and a 'wristMotion_' prefix. None = not present."""
    lookup: Dict[str, str] = {}
    for c in columns:
        lookup.setdefault(_norm_field(c), c)
    return {f: lookup.get(_norm_field(f)) for f in WRIST_FIELDS}


def export_matrix(wrist: SensorData) -> Tuple[SensorData, List[str]]:
    """The 13 output fields as a SensorData (absent fields are all-NaN columns),
    plus the list of absent fields."""
    mapping = match_export_fields(wrist.columns)
    nan = np.full(len(wrist.t), np.nan)
    cols = [wrist.column(c) if c is not None else nan for c in mapping.values()]
    missing = [f for f, c in mapping.items() if c is None]
    return SensorData(wrist.path, wrist.t, list(WRIST_FIELDS), np.column_stack(cols)), missing


def resample(src: SensorData, start_s: float, end_s: float, hz: float,
             max_gap_s: float) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate src onto a uniform grid starting at start_s.
    Returns (grid relative to start_s, values). Samples outside the recorded
    span, or inside a gap longer than max_gap_s, are NaN."""
    step = 1.0 / hz
    n = int(np.floor((end_s - start_s) / step + 1e-9)) + 1
    rel = np.round(np.arange(n) * step, 6)
    abs_t = start_s + rel
    t = src.t
    out = np.full((n, src.values.shape[1]), np.nan)
    if len(t) < 2:
        return rel, out
    for j in range(src.values.shape[1]):
        col = src.values[:, j]
        ok = ~np.isnan(col)
        if ok.sum() >= 2:
            out[:, j] = np.interp(abs_t, t[ok], col[ok], left=np.nan, right=np.nan)
    idx = np.clip(np.searchsorted(t, abs_t), 1, len(t) - 1)
    gap = (t[idx] - t[idx - 1]) > max_gap_s
    out[gap] = np.nan
    return rel, out


def build_export_rows(req: ExportRequest, wrist: SensorData, cfg: dict) -> List[List[str]]:
    if not is_exportable(wrist.path.stem):
        raise ValueError(f"{wrist.path.name} is a raw phone stream; only watch data or the "
                         f"merged {PHONE_MOTION_STEM} stream (phone mode) can be exported")
    sub, missing = export_matrix(wrist)
    if len(missing) == len(WRIST_FIELDS):
        raise ValueError(f"{wrist.path.name} has none of the data-stream columns")
    rel, vals = resample(sub, req.start_s, req.end_s,
                         float(cfg["sample_rate_hz"]), float(cfg["max_gap_s"]))
    # Linear interpolation denormalises quaternions slightly; renormalise (only
    # possible when all four components are present).
    if not any(f.startswith("quaternion") for f in missing):
        q = vals[:, 9:13]
        norm = np.linalg.norm(q, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            vals[:, 9:13] = q / norm
    vals = np.round(vals, 6)

    tail = [
        "" if req.weight is None else repr(float(req.weight)),
        "" if req.set_no is None else repr(float(req.set_no)),
        "" if req.reps is None else repr(float(req.reps)),
        req.exercise.code,
        str(req.exercise.encoded),
    ]
    rows = []
    for t, row in zip(rel, vals):
        rows.append([repr(round(float(t), 2))]
                    + ["" if np.isnan(v) else repr(float(v)) for v in row]
                    + tail)
    return rows


def export_csv(req: ExportRequest, wrist: SensorData, cfg: dict, out_path: Path) -> int:
    if req.end_s <= req.start_s:
        raise ValueError("Trim end must be after trim start")
    rows = build_export_rows(req, wrist, cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file then swap it in, so a failed save never leaves a half file
    # (and an overwritten file is only replaced once the new one is complete).
    tmp = out_path.with_name("." + out_path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        # The dataset CSVs use Windows line endings (CRLF); match them exactly.
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(OUTPUT_HEADER)
        w.writerows(rows)
    os.replace(tmp, out_path)
    return len(rows)


# ------------------------------------------------------------------- format check
def blank_sensor_cells(wrist: SensorData, start_s: float, end_s: float,
                       cfg: dict) -> Tuple[int, int, Dict[str, int], List[str]]:
    """Exactly which data-stream cells the export would leave empty.
    Returns (rows with any empty cell in a field the source has, total rows,
    {column: empty count} for those fields, fields the source doesn't have at all)."""
    sub, missing = export_matrix(wrist)
    _, vals = resample(sub, start_s, end_s, float(cfg["sample_rate_hz"]),
                       float(cfg["max_gap_s"]))
    present = [i for i, f in enumerate(WRIST_FIELDS) if f not in missing]
    empty = np.isnan(vals[:, present])
    per_col = {"wristMotion_" + WRIST_FIELDS[i]: int(n)
               for i, n in zip(present, empty.sum(axis=0)) if n}
    rows = int(np.count_nonzero(empty.any(axis=1))) if present else 0
    return rows, len(vals), per_col, missing


def format_issues(req: ExportRequest, wrist: Optional[SensorData],
                  cfg: dict) -> List[Tuple[str, str]]:
    """Problems with the data-stream (wristMotion_*) columns of the CSV that would be saved.
    Returns (level, message): 'error' = can't save, 'warn' = some sensor cells would be empty.
    Only the 13 output fields matter: other columns/sensors in the recording are ignored,
    and empty weight/set/reps cells are allowed."""
    if wrist is None or req.end_s <= req.start_s:
        return []
    if not is_exportable(wrist.path.stem):
        return [("error", f"{wrist.path.name} is a raw phone stream. Set export_sensor in "
                 "data_handler_config.json to a watch stream (WristMotion), or turn on phone "
                 "mode to export the merged phone stream.")]
    rows, total, per_col, missing = blank_sensor_cells(wrist, req.start_s, req.end_s, cfg)
    if len(missing) == len(WRIST_FIELDS):
        return [("error", f"{wrist.path.name} has none of the {len(WRIST_FIELDS)} "
                 "data-stream columns, so there's nothing to export.")]
    issues: List[Tuple[str, str]] = []
    if missing:
        names = ", ".join("wristMotion_" + f for f in missing)
        issues.append(("warn", f"{wrist.path.name} has no {names} column"
                       f"{'s' if len(missing) > 1 else ''}, so "
                       f"{'they' if len(missing) > 1 else 'it'} will be empty on every row."))
    if rows:
        n_present = len(WRIST_FIELDS) - len(missing)
        if len(per_col) == n_present and len(set(per_col.values())) == 1:
            where = "all data-stream columns" if not missing else "the other data-stream columns"
        else:
            where = ", ".join(f"{c} ({n:,})" for c, n in per_col.items())
        share = "<0.1%" if rows / total < 0.001 else f"{rows / total:.1%}"
        issues.append(("warn", f"{rows:,} of {total:,} rows ({share}) will have empty "
                       f"sensor values in {where}: the trim covers time with no "
                       f"{'phone' if is_phone_motion(wrist.path) else 'watch'} data or "
                       f"a gap longer than {cfg['max_gap_s']} s."))
    return issues


# ------------------------------------------------------------- saved-file tracking
# Which recording a CSV in the output folder came from is read back from its title,
# so the "saved" state survives restarts and follows files added/removed by hand.
_TEMPLATE_PATTERNS = {
    "date": r"(?P<date>\d{6})",
    "code": r"(?P<code>[A-Za-z0-9]+?)",
    "weight": r"(?:_W\d+(?:_\d+)?)?",
    "set": r"(?:_S\d+)?",
    "reps": r"(?P<reps>[A-Za-z0-9]+?)",
    "start": r"(?P<start>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})",
    "recording": r"(?P<recording>.+?)",
}


def title_pattern(cfg: dict) -> "re.Pattern[str]":
    """Regex that matches file names produced by cfg['filename_template']."""
    parts = re.split(r"(\{[a-z]+\})", cfg["filename_template"])
    regex, seen = "", set()
    for part in parts:
        m = re.fullmatch(r"\{([a-z]+)\}", part)
        if m and m.group(1) in _TEMPLATE_PATTERNS:
            key = m.group(1)
            pat = _TEMPLATE_PATTERNS[key]
            if key in seen:  # a field used twice: only the first gets a named group
                pat = re.sub(r"\?P<[a-z]+>", "", pat)
            seen.add(key)
            regex += pat
        else:
            regex += re.escape(part)
    return re.compile("^" + regex + r"(?:\.csv)?$", re.I)


@dataclass
class SavedFile:
    path: Path
    code: Optional[str]
    start: Optional[datetime]
    recording: Optional[str]


def scan_saved(out_dir: Path, cfg: dict) -> List[SavedFile]:
    """CSV files in the output folder whose names follow the filename template."""
    if not out_dir.is_dir():
        return []
    pat = title_pattern(cfg)
    found = []
    for f in sorted(out_dir.iterdir()):
        if not f.is_file() or f.suffix.lower() != ".csv" or f.name.startswith("."):
            continue
        m = pat.match(f.name)
        if not m:
            continue
        g = m.groupdict()
        start = None
        if g.get("start"):
            try:
                start = datetime.strptime(g["start"], "%Y-%m-%d_%H-%M-%S")
            except ValueError:
                pass
        found.append(SavedFile(f, g.get("code"), start, g.get("recording")))
    return found


def recording_span(rec: Recording, sensor: str) -> Optional[Tuple[datetime, datetime]]:
    """Wall-clock (start, end) of a recording's export stream. Reads only the header and
    the last line of the CSV, so it's cheap to do for every recording."""
    start = rec.start_time
    src = rec.export_source(sensor)
    if start is None or src is None:
        return None
    if is_phone_motion(src):  # virtual: the merged stream is on the Gyroscope time base
        src = rec.export_source(PHONE_MOTION_SOURCES[0])
    try:
        with open(src, newline="", encoding="utf-8-sig", errors="replace") as fh:
            header = [h.strip().lower() for h in next(csv.reader(fh))]
        with open(src, "rb") as fh:
            fh.seek(max(0, src.stat().st_size - 8192))
            lines = [ln for ln in fh.read().decode("utf-8", "replace").splitlines() if ln.strip()]
        last = next(csv.reader([lines[-1]]))
        if "seconds_elapsed" in header:
            end_s = float(last[header.index("seconds_elapsed")])
        else:
            end_s = float(load_sensor(src).t[-1])
    except (OSError, ValueError, IndexError, StopIteration):
        return None
    return start, start + timedelta(seconds=end_s)


def assign_saved(files: List[SavedFile], recordings: List[Recording],
                 spans: Dict[str, Tuple[datetime, datetime]],
                 exercises: List[Exercise]) -> Dict[str, List[Path]]:
    """Map recording name -> saved files that came from it. A title names its recording
    directly if the template has {recording}; otherwise its {start} time must fall inside
    the recording's span (1 s slack for rounding). If recordings overlap in time, the one
    whose folder name suggests the same exercise code wins, then the latest-starting one."""
    out: Dict[str, List[Path]] = {}
    by_name = {r.name: r for r in recordings}
    guessed = {r.name: (r.guess_labels(exercises).get("exercise") or None) for r in recordings}
    slack = timedelta(seconds=1)
    for f in files:
        target = None
        if f.recording and f.recording in by_name:
            target = f.recording
        elif f.start is not None:
            cands = [n for n, (a, b) in spans.items() if a - slack <= f.start <= b + slack]
            if len(cands) > 1 and f.code:
                same = [n for n in cands
                        if guessed.get(n) and guessed[n].code.upper() == f.code.upper()]
                cands = same or cands
            if cands:
                target = max(cands, key=lambda n: spans[n][0])
        if target:
            out.setdefault(target, []).append(f.path)
    return out


def move_to_trash(path: Path) -> bool:
    """Move a file to the OS trash/recycle bin (recoverable). Returns False if the
    platform can't, in which case the file is left alone."""
    try:
        from PySide6.QtCore import QFile
        res = QFile.moveToTrash(str(path))
        ok = res[0] if isinstance(res, tuple) else bool(res)
        return ok and not path.exists()
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------- labelled dataset CSVs (read-only)
@dataclass
class PublicFile:
    path: Path
    activity: str
    weight: Optional[float]
    set_no: Optional[float]
    reps: Optional[float]
    encoded: Optional[float]

    @property
    def recorded(self) -> Optional[datetime]:
        m = _DATETIME_SUFFIX.search(self.path.stem)
        try:
            return datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S") if m else None
        except ValueError:
            return None


def _num_or_none(text: str) -> Optional[float]:
    try:
        v = float(text)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def list_public(folder: Path) -> List[PublicFile]:
    """Labelled CSVs (train/, test/, trimmed output) with their labels, read from the
    first data row of each file (the file names aren't always well formed). Only reads;
    never writes."""
    out = []
    if not folder.is_dir():
        return out
    for f in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if not f.is_file() or f.suffix.lower() != ".csv" or f.name.startswith("."):
            continue
        try:
            with open(f, newline="", encoding="utf-8-sig", errors="replace") as fh:
                reader = csv.reader(fh)
                header = [h.strip() for h in next(reader)]
                row = next(reader, [])
        except (OSError, StopIteration):
            continue
        get = dict(zip(header, row)).get
        out.append(PublicFile(f, (get("activity") or "").strip() or "?",
                              _num_or_none(get("weight")), _num_or_none(get("set")),
                              _num_or_none(get("reps")), _num_or_none(get("activityEncoded"))))
    return out


def load_public(path: Path) -> SensorData:
    """A labelled CSV's sensor columns (wristMotion_*), named without the prefix so they plot
    like the raw recordings. Label columns (weight, set, ...) are left out."""
    d = load_sensor(path)
    keep = [i for i, c in enumerate(d.columns) if c.lower().startswith("wristmotion_")]
    if not keep:  # unexpected layout: show whatever numeric columns there are
        keep = list(range(len(d.columns)))
    names = [re.sub(r"^wristmotion_", "", d.columns[i], flags=re.I) for i in keep]
    return SensorData(path, d.t, names, d.values[:, keep])


# ------------------------------------------------------------------ ideal filtering
FILTER_KINDS = ("none", "lowpass", "highpass", "bandpass")


def sample_rate(t: np.ndarray) -> float:
    """Sampling rate from the median time step (the CSVs here are on a 100 Hz grid)."""
    dt = np.diff(t)
    dt = dt[dt > 0]
    return 1.0 / float(np.median(dt)) if dt.size else 1.0


def _fill_nans(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Linearly bridge NaNs (edges held flat) so an FFT can run; returns (filled, nan mask)."""
    bad = ~np.isfinite(y)
    if not bad.any():
        return y, bad
    idx = np.arange(len(y))
    good = ~bad
    if good.sum() == 0:
        return np.zeros_like(y), bad
    return np.interp(idx, idx[good], y[good]), bad


def passband_mask(freqs: np.ndarray, kind: str, f_lo: float, f_hi: float) -> np.ndarray:
    if kind == "lowpass":
        return freqs <= f_hi
    if kind == "highpass":
        return freqs >= f_lo
    if kind == "bandpass":
        return (freqs >= f_lo) & (freqs <= f_hi)
    return np.ones_like(freqs, dtype=bool)


@dataclass
class Spectrum:
    """Forward FFT of every column, computed once per file so that moving a cutoff only
    needs a masked inverse FFT."""
    freqs: np.ndarray
    spec: np.ndarray          # (n_freqs, n_cols) complex
    nan_mask: np.ndarray      # (n, n_cols) cells that were NaN in the input
    n: int
    fs: float


def prepare_spectrum(values: np.ndarray, fs: float) -> Spectrum:
    filled = np.empty_like(values, dtype=float)
    bad = np.zeros(values.shape, dtype=bool)
    for j in range(values.shape[1]):
        filled[:, j], bad[:, j] = _fill_nans(values[:, j].astype(float))
    n = values.shape[0]
    return Spectrum(np.fft.rfftfreq(n, d=1.0 / fs), np.fft.rfft(filled, axis=0), bad, n, fs)


def apply_ideal(sp: Spectrum, kind: str, f_lo: float, f_hi: float) -> np.ndarray:
    keep = passband_mask(sp.freqs, kind, f_lo, f_hi)
    out = np.fft.irfft(sp.spec * keep[:, None], n=sp.n, axis=0)
    out[sp.nan_mask] = np.nan
    return out


def ideal_filter(values: np.ndarray, fs: float, kind: str, f_lo: float,
                 f_hi: float) -> np.ndarray:
    """Ideal (brick-wall) filter applied column by column: FFT, zero every frequency bin
    outside the pass band, inverse FFT. Low-pass keeps 0..f_hi, high-pass keeps f_lo..fs/2,
    band-pass keeps f_lo..f_hi. NaN cells stay NaN."""
    if kind == "none" or values.shape[0] < 2:
        return values
    return apply_ideal(prepare_spectrum(values, fs), kind, f_lo, f_hi)


def magnitude_spectrum(values: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Average single-sided magnitude spectrum of the columns (each with its mean removed),
    for showing where a signal's energy is. Returns (frequencies Hz, magnitude)."""
    n = values.shape[0]
    if n < 2 or values.shape[1] == 0:
        return np.zeros(1), np.zeros(1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    acc = np.zeros(len(freqs))
    used = 0
    for j in range(values.shape[1]):
        y, bad = _fill_nans(values[:, j].astype(float))
        if bad.all():
            continue
        acc += np.abs(np.fft.rfft(y - y.mean())) * 2 / n
        used += 1
    return freqs, acc / max(used, 1)


def recorder_of(rec: Recording) -> str:
    """Who made a recording: the letters before the first '-'/'_' of its folder name,
    e.g. 'MM-SQUAT_x6-2026-...' -> 'MM', 'KL_-_Walk-...' -> 'KL'."""
    m = re.match(r"^([A-Za-z]+)(?=[-_ ])", rec.name)
    return m.group(1).upper() if m else "?"


def trimmed_origins(files: List[Path], recordings: List[Recording],
                    spans: Dict[str, Tuple[datetime, datetime]], exercises: List[Exercise],
                    cfg: dict) -> Dict[Path, Recording]:
    """Map each trimmed CSV back to the raw recording it was cut from (via its title, the
    same matching used for the 'saved' badges). Files that can't be matched are left out."""
    if not files:
        return {}
    by_name = {r.name: r for r in recordings}
    saved = scan_saved(files[0].parent, cfg)
    out: Dict[Path, Recording] = {}
    for rec_name, paths in assign_saved(saved, recordings, spans, exercises).items():
        for p in paths:
            out[p] = by_name[rec_name]
    return out


# ------------------------------------------------------------ train/test split (bins)
# The bins are the dataset folders the models read (train_dir / test_dir, i.e. train/ and
# test/). The pool is our trimmed CSVs (output_dir, a staging area) plus the public dataset
# (public_data_dir): files are copied from it into a bin, so the pool is never changed.
@dataclass
class PoolFile:
    """A labelled CSV in the pool or a bin, with what's needed to sort it: exercise, who
    recorded it and when."""
    path: Path                    # where the file is (pool folder, or a bin)
    source: str                   # "trimmed" (has a copy in output_dir), "public" (a copy in
                                  # public_data_dir) or "dataset" (only in a bin)
    info: PublicFile
    who: str                      # recorder initials ("MM") or "?"
    when: Optional[datetime]      # when the recording was made

    @property
    def name(self) -> str:
        return self.path.name


def _with_origins(files: List[PublicFile], source: str, recordings: List[Recording],
                  spans: Dict[str, Tuple[datetime, datetime]], exercises: List[Exercise],
                  cfg: dict) -> List[PoolFile]:
    """PoolFiles for CSVs in one folder, with who/when taken from the raw recording each
    was cut from (when it can be found in raw_data_dir)."""
    origins = trimmed_origins([f.path for f in files], recordings, spans, exercises, cfg)
    out = []
    for f in files:
        rec = origins.get(f.path)
        when = rec.start_time if rec and rec.start_time else f.recorded
        out.append(PoolFile(f.path, source, f, recorder_of(rec) if rec else "?", when))
    return out


def pool_files(cfg: dict, recordings: List[Recording],
               spans: Dict[str, Tuple[datetime, datetime]],
               exercises: List[Exercise]) -> List[PoolFile]:
    """Every CSV that can be put in a bin: our trimmed CSVs (output_dir) and the public
    dataset (public_data_dir). Only reads."""
    ours = _with_origins(list_public(resolve_path(cfg["output_dir"])), "trimmed",
                         recordings, spans, exercises, cfg)
    public = [PoolFile(f.path, "public", f, "Public", f.recorded)
              for f in list_public(public_dir(cfg))]
    return ours + public


def bin_files(bin_dir: Path, pool: List[PoolFile], recordings: List[Recording],
              spans: Dict[str, Tuple[datetime, datetime]], exercises: List[Exercise],
              cfg: dict) -> List[PoolFile]:
    """The CSVs in a bin. One with a copy in the pool takes its details from that pool
    entry; the rest (source 'dataset') are matched to the raw recordings on their own."""
    by_name = {p.name: p for p in pool}
    out, alone = [], []
    for f in list_public(bin_dir):
        src = by_name.get(f.path.name)
        if src is not None:
            out.append(PoolFile(f.path, src.source, src.info, src.who, src.when))
        else:
            alone.append(f)
    return out + _with_origins(alone, "dataset", recordings, spans, exercises, cfg)


def place_in_bin(paths: List[Path], target: Path, other: Path) -> Tuple[int, List[str]]:
    """Put files in the `target` bin: files from the `other` bin are moved, anything else is
    copied (the source folders are never changed). A file can only be in one bin, so a copy
    of it in `other` is removed. Returns (number placed, problems)."""
    import shutil
    target.mkdir(parents=True, exist_ok=True)
    placed, problems = 0, []
    for p in paths:
        p = Path(p)
        dest = target / p.name
        try:
            if p.resolve().parent == target.resolve():
                continue
            if p.resolve().parent == other.resolve():
                os.replace(p, dest)
            else:
                shutil.copy2(p, dest)
                twin = other / p.name
                if twin.exists():
                    twin.unlink()
            placed += 1
        except OSError as e:
            problems.append(f"{p.name}: {e}")
    return placed, problems


def remove_from_bin(paths: List[Path], bin_dirs: List[Path],
                    pool_names: set) -> Tuple[int, List[str]]:
    """Take files out of a bin. Copies of pool files are deleted; a file that exists only in
    the bin (e.g. a dataset CSV with no trimmed copy) goes to the Trash instead, so nothing
    unique is lost. Only touches bin files."""
    bins = {d.resolve() for d in bin_dirs}
    removed, problems = 0, []
    for p in paths:
        p = Path(p)
        if p.resolve().parent not in bins or not p.exists():
            continue
        try:
            if p.name in pool_names:
                p.unlink()
            elif not move_to_trash(p):
                problems.append(f"{p.name}: couldn't move it to the Trash, left in place")
                continue
            removed += 1
        except OSError as e:
            problems.append(f"{p.name}: {e}")
    return removed, problems


# ------------------------------------------------------------ exercise coverage
# How much data there is per exercise: in the public dataset (public_data_dir) vs what we
# recorded ourselves (raw recordings + trimmed CSVs), and how much of each is in the
# train/test folders. Used to decide which exercises are worth adding to training.
@dataclass
class Coverage:
    code: str                          # canonical code (exercises.json code when known)
    name: str = ""                     # "" when the code isn't in exercises.json
    encoded: Optional[int] = None
    public_files: int = 0
    public_reps: float = 0.0           # sum of the known rep counts
    public_unknown_reps: int = 0       # public files whose rep count is blank
    public_seconds: float = 0.0
    our_recordings: List[str] = field(default_factory=list)  # raw recording folder names
    our_trimmed: int = 0
    our_reps: float = 0.0
    our_unknown_reps: int = 0
    our_seconds: float = 0.0
    recorded_by: Dict[str, int] = field(default_factory=dict)  # initials -> raw recordings
    train_public: int = 0
    train_ours: int = 0
    test_public: int = 0
    test_ours: int = 0

    @property
    def in_train(self) -> int:
        return self.train_public + self.train_ours

    @property
    def in_test(self) -> int:
        return self.test_public + self.test_ours

    @property
    def status(self) -> str:
        """training: already in train/; candidate: has public data but isn't trained on;
        ours only: only our own data, not trained on; no data: listed but nothing recorded;
        unlabelled: the raw recordings whose exercise couldn't be guessed."""
        if self.code == UNRECOGNISED:
            return "unlabelled"
        if self.in_train:
            return "training"
        if self.public_files:
            return "candidate"
        if self.our_recordings or self.our_trimmed:
            return "ours only"
        return "no data"


UNRECOGNISED = "?"  # Coverage.code for raw recordings whose exercise can't be guessed

# path -> (mtime_ns, size, rows): counting rows reads the whole file, so remember it
_ROWS_CACHE: Dict[str, Tuple[int, int, int]] = {}


def data_rows(path: Path) -> int:
    """Number of data rows in a CSV (lines minus the header), cached by mtime/size."""
    try:
        st = path.stat()
    except OSError:
        return 0
    hit = _ROWS_CACHE.get(str(path))
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return hit[2]
    lines, last = 0, b"\n"
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    lines += last != b"\n"  # last line without a trailing newline
    rows = max(lines - 1, 0)
    _ROWS_CACHE[str(path)] = (st.st_mtime_ns, st.st_size, rows)
    return rows


def public_dir(cfg: dict) -> Path:
    return resolve_path(cfg.get("public_data_dir") or DEFAULT_CONFIG["public_data_dir"])


def exercise_coverage(cfg: dict, exercises: List[Exercise],
                      recordings: Optional[List[Recording]] = None) -> List[Coverage]:
    """One Coverage per exercise that appears anywhere: exercises.json, the public dataset,
    our raw recordings, our trimmed CSVs, train/ or test/. Codes are matched through
    exercises.json aliases (so public NGCR counts as NCCR). A train/test file counts as
    public when a file with the same name is in public_data_dir. Only reads."""
    canon: Dict[str, Exercise] = {}
    for ex in exercises:
        for token in [ex.code, *ex.aliases]:
            canon[token.upper()] = ex
    rows: Dict[str, Coverage] = {}

    def entry(code: str) -> Coverage:
        ex = canon.get(code.upper())
        key = ex.code if ex else code.upper()
        if key not in rows:
            rows[key] = (Coverage(key, ex.name, ex.encoded) if ex else Coverage(key))
        return rows[key]

    for ex in exercises:
        entry(ex.code)
    hz = float(cfg.get("sample_rate_hz") or 100)

    pub = public_dir(cfg)
    public_names = set()
    for f in list_public(pub):
        public_names.add(f.path.name)
        c = entry(f.activity)
        if c.encoded is None and f.encoded is not None:
            c.encoded = int(f.encoded)
        c.public_files += 1
        if f.reps is None:
            c.public_unknown_reps += 1
        else:
            c.public_reps += f.reps
        c.public_seconds += data_rows(f.path) / hz

    for f in list_public(resolve_path(cfg["output_dir"])):
        c = entry(f.activity)
        c.our_trimmed += 1
        if f.reps is None:
            c.our_unknown_reps += 1
        else:
            c.our_reps += f.reps
        c.our_seconds += data_rows(f.path) / hz

    if recordings is None:
        recordings = list_recordings(resolve_path(cfg["raw_data_dir"]))
    for rec in recordings:
        ex = rec.guess_labels(exercises).get("exercise")
        c = entry(ex.code) if ex else entry(UNRECOGNISED)
        c.our_recordings.append(rec.name)
        who = recorder_of(rec)
        if who.upper() in canon or not 1 <= len(who) <= 3:  # e.g. 'Walk-2026-...'
            who = "?"
        c.recorded_by[who] = c.recorded_by.get(who, 0) + 1

    for which in ("train", "test"):
        for f in list_public(split_dir(cfg, which)):
            c = entry(f.activity)
            src = "public" if f.path.name in public_names else "ours"
            attr = f"{which}_{src}"
            setattr(c, attr, getattr(c, attr) + 1)

    order = {"training": 0, "candidate": 1, "ours only": 2, "no data": 3, "unlabelled": 4}
    return sorted(rows.values(), key=lambda c: (order[c.status],
                                                -c.public_files, c.code))


def coverage_table(rows: List[Coverage]) -> str:
    """Plain-text version of the coverage table (for the terminal)."""
    head = ["Code", "Exercise", "Status", "Pub files", "Pub reps", "Pub min",
            "Our recs", "Our CSVs", "Our min", "Train p/o", "Test p/o"]
    body = []
    for c in rows:
        reps = f"{c.public_reps:g}" + ("+?" if c.public_unknown_reps else "")
        body.append([
            c.code, c.name or ("(unrecognised recordings)" if c.code == UNRECOGNISED
                               else "— not in exercises.json"),
            c.status, str(c.public_files), reps if c.public_files else "0",
            f"{c.public_seconds / 60:.1f}", str(len(c.our_recordings)), str(c.our_trimmed),
            f"{c.our_seconds / 60:.1f}", f"{c.train_public}/{c.train_ours}",
            f"{c.test_public}/{c.test_ours}"])
    widths = [max(len(r[i]) for r in [head, *body]) for i in range(len(head))]
    fmt = lambda r: "  ".join(v.ljust(w) if i < 3 else v.rjust(w)  # noqa: E731
                              for i, (v, w) in enumerate(zip(r, widths)))
    lines = [fmt(head), "  ".join("-" * w for w in widths), *map(fmt, body)]
    unrec = next((c for c in rows if c.code == UNRECOGNISED), None)
    if unrec:
        lines += ["", "Recordings whose exercise couldn't be guessed from the folder name "
                      "(add an alias in exercises.json):",
                  *("  " + n for n in unrec.our_recordings)]
    lines += ["", "p/o = public / ours.  Pub reps '+?' = some files have no rep count."]
    return "\n".join(lines)
