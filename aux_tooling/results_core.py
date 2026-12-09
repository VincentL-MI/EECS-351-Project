"""Read a training-run results folder (results/<stamp>/ from models/trad_models.py, or
results/<stamp>_cnn/ from models/cnn.py)
and build a PDF report from it. No Qt in here: results_viewer.py (the GUI) and the command
line below both use it.

The folder layout has changed between runs, so everything here is optional:
  * <Model>.png              confusion matrix image (newer runs)
  * <Model>.txt              sklearn classification_report text (newer runs only)
  * <Model>_<YYYYMMDD_HHMMSS>.png   older naming, several of the same model per folder
  * features_summary.txt / features_summary_<stamp>.txt   run parameters + class counts
  * anything else (e.g. features_cache.pkl) is listed but otherwise ignored

Headless export:
    python aux_tooling/results_core.py results/20261127_173315 --pdf report.pdf
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import re
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "results"

IMAGE_EXT = {".png", ".jpg", ".jpeg"}
STAMP_RE = re.compile(r"(\d{8})_(\d{6})")
SUFFIX_STAMP_RE = re.compile(r"^(.*?)_(\d{8}_\d{6})$")
SUMMARY_RE = re.compile(r"^features_summary(?:_(\d{8}_\d{6}))?$", re.I)
STATS_MARKER = "Train feature stats"   # the huge describe() table starts here; stop reading

# classification_report rows: "<label>  0.83  0.98  0.90  90" (label may contain spaces)
ROW_RE = re.compile(r"^\s*(?P<label>\S.*?)\s+(?P<p>\d*\.\d+)\s+(?P<r>\d*\.\d+)"
                    r"\s+(?P<f>\d*\.\d+)\s+(?P<s>\d+)\s*$")
ACC_RE = re.compile(r"^\s*accuracy\s+(?P<a>\d*\.\d+)\s+(?P<s>\d+)\s*$", re.I)


def natural_key(s: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def pretty_stamp(stamp: Optional[str]) -> Optional[str]:
    """'20261127_173315' -> '2026-11-27 17:33:15' (None if it isn't a stamp)."""
    if not stamp:
        return None
    m = STAMP_RE.search(stamp)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").strftime(
            "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- reports
@dataclass
class ReportRow:
    label: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class Report:
    classes: List[ReportRow]
    averages: List[ReportRow]          # macro avg, weighted avg, micro avg ...
    accuracy: Optional[float]
    support: Optional[int]
    accuracy_estimated: bool           # True if rebuilt from recall x support
    raw: str

    def avg(self, name: str) -> Optional[ReportRow]:
        for r in self.averages:
            if r.label.lower().startswith(name):
                return r
        return None


def parse_report(text: str) -> Optional[Report]:
    """Parse sklearn's classification_report text. None if it doesn't look like one."""
    classes, averages = [], []
    acc = support = None
    for line in text.splitlines():
        m = ACC_RE.match(line)
        if m:
            acc, support = float(m["a"]), int(m["s"])
            continue
        m = ROW_RE.match(line)
        if m:
            row = ReportRow(m["label"].strip(), float(m["p"]), float(m["r"]), float(m["f"]),
                            int(m["s"]))
            (averages if row.label.lower().endswith("avg") else classes).append(row)
    if not classes:
        return None
    estimated = False
    if acc is None:
        micro = next((r for r in averages if r.label.lower().startswith("micro")), None)
        total = sum(r.support for r in classes)
        if micro is not None:          # sklearn prints micro avg instead of accuracy sometimes
            acc, support = micro.f1, micro.support
        elif total:
            acc, support, estimated = sum(r.recall * r.support for r in classes) / total, total, True
    if support is None:
        support = sum(r.support for r in classes)
    return Report(classes, averages, acc, support, estimated, text)


# ---------------------------------------------------------------------- run summary
@dataclass
class RunSummary:
    path: Path
    features_source: Optional[str] = None      # "recalculated" / "loaded from ..."
    config_name: Optional[str] = None          # e.g. "data_split.json"
    config: Optional[dict] = None
    train_windows: Optional[int] = None
    test_windows: Optional[int] = None
    n_features: Optional[int] = None
    train_counts: Optional[Dict[str, int]] = None
    test_counts: Optional[Dict[str, int]] = None
    extras: List[Tuple[str, str]] = field(default_factory=list)   # unrecognised "Key: value"
    problems: List[str] = field(default_factory=list)


def _read_header(path: Path) -> str:
    """Everything before the feature-stats table (which can be 300 KB+)."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(STATS_MARKER):
                break
            out.append(line)
    return "".join(out)


def _literal_dict(s: str) -> Optional[Dict[str, int]]:
    try:
        d = ast.literal_eval(s.strip())
        return {str(k): v for k, v in d.items()} if isinstance(d, dict) else None
    except (ValueError, SyntaxError):
        return None


def parse_summary(path: Path) -> RunSummary:
    s = RunSummary(path)
    try:
        text = _read_header(path)
    except OSError as e:
        s.problems.append(f"Couldn't read {path.name}: {e}")
        return s

    # Embedded config: a line ending in ".json:" followed by a JSON object.
    consumed: List[Tuple[int, int]] = []
    m = re.search(r"^([^\n]*?\.json)\s*:\s*$", text, re.M)
    if m:
        s.config_name = m.group(1).strip()
        brace = text.find("{", m.end())
        if brace != -1:
            try:
                cfg, end = json.JSONDecoder().raw_decode(text, brace)
                if isinstance(cfg, dict):
                    s.config = cfg
                consumed.append((m.start(), end))
            except json.JSONDecodeError as e:
                s.problems.append(f"{s.config_name} in {path.name} isn't valid JSON ({e.msg})")
                consumed.append((m.start(), m.end()))
    else:
        s.problems.append(f"No run parameters (.json block) found in {path.name}")

    rest = text
    for a, b in reversed(consumed):
        rest = rest[:a] + rest[b:]

    first = True
    for line in rest.splitlines():
        line = line.strip()
        if not line:
            continue
        prefix = next((p for p in ("features", "raw windows")
                       if line.lower().startswith(p)), None) if first else None
        if prefix:   # "Features recalculated" (trad_models) / "Raw windows ..." (cnn)
            s.features_source = line[len(prefix):].strip()
            first = False
            continue
        first = False
        handled = False
        for attr, rx in (("train_windows", r"Train:\s*(\d+)\s*windows"),
                         ("test_windows", r"Test:\s*(\d+)\s*windows"),
                         ("n_features", r"(\d+)\s*features\b")):
            mm = re.search(rx, line, re.I)
            if mm:
                setattr(s, attr, int(mm.group(1)))
                handled = True
        mm = re.match(r"(Train|Test) class counts:\s*(\{.*\})", line, re.I)
        if mm:
            setattr(s, f"{mm.group(1).lower()}_counts", _literal_dict(mm.group(2)))
            handled = True
        if handled:
            continue
        mm = re.match(r"^([A-Za-z][\w /().-]{0,40}?)\s*:\s*(.+)$", line)
        if mm:
            s.extras.append((mm.group(1), mm.group(2)))
        else:
            s.extras.append(("Note", line))
    return s


# ---------------------------------------------------------------------------- runs
@dataclass
class ModelResult:
    stem: str
    name: str                          # display name, e.g. "Decision Tree 15"
    stamp: Optional[str]               # only for older "<Model>_<stamp>" files
    image: Optional[Path] = None
    report_path: Optional[Path] = None
    report: Optional[Report] = None
    report_problem: Optional[str] = None

    @property
    def accuracy(self) -> Optional[float]:
        return self.report.accuracy if self.report else None

    @property
    def title(self) -> str:
        p = pretty_stamp(self.stamp)
        return f"{self.name}  ({p})" if p else self.name


@dataclass
class Run:
    path: Path
    models: List[ModelResult]
    summary: Optional[RunSummary]
    extra_summaries: List[Path]
    other_files: List[str]

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def when(self) -> str:
        p = pretty_stamp(self.path.name)
        if p:
            return p
        try:
            return dt.datetime.fromtimestamp(self.path.stat().st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S") + " (folder modified)"
        except OSError:
            return ""

    @property
    def config(self) -> dict:
        return (self.summary.config if self.summary else None) or {}

    @property
    def best(self) -> Optional[ModelResult]:
        scored = [m for m in self.models if m.accuracy is not None]
        return max(scored, key=lambda m: m.accuracy) if scored else None

    def notes(self) -> List[str]:
        """Plain-language notes about anything missing or unusual in this folder."""
        n = []
        if self.summary is None:
            n.append("No features_summary file, so the run parameters weren't recorded.")
        else:
            n.extend(self.summary.problems)
        if self.extra_summaries:
            n.append(f"{len(self.extra_summaries) + 1} feature summaries in this folder; showing "
                     f"the newest ({self.summary.path.name}).")
        if not self.models:
            n.append("No model outputs (confusion matrices or reports) in this folder.")
        else:
            no_rep = [m.title for m in self.models if m.report is None]
            if no_rep and len(no_rep) == len(self.models):
                n.append("No classification reports saved in this run (older output format), "
                         "so accuracy isn't available.")
            elif no_rep:
                n.append("No classification report for: " + ", ".join(no_rep) + ".")
            no_img = [m.title for m in self.models if m.image is None]
            if no_img:
                n.append("No confusion-matrix image for: " + ", ".join(no_img) + ".")
            n.extend(f"{m.title}: {m.report_problem}" for m in self.models if m.report_problem)
            if any(m.report and m.report.accuracy_estimated for m in self.models):
                n.append("Some accuracies (marked ≈) were rebuilt from per-class recall × support "
                         "because the report had no accuracy line.")
        if self.other_files:
            n.append("Other files (ignored): " + ", ".join(self.other_files))
        return n


def is_run_dir(path: Path) -> bool:
    try:
        for f in path.iterdir():
            if f.is_file() and (f.suffix.lower() in IMAGE_EXT or SUMMARY_RE.match(f.stem)
                                or f.suffix.lower() == ".txt"):
                return True
    except OSError:
        pass
    return False


def load_run(path: Path) -> Run:
    path = Path(path)
    files = sorted((f for f in path.iterdir() if f.is_file() and not f.name.startswith(".")),
                   key=lambda f: natural_key(f.name))
    summaries, images, texts, others = [], {}, {}, []
    for f in files:
        ext = f.suffix.lower()
        if ext == ".txt" and SUMMARY_RE.match(f.stem):
            summaries.append(f)
        elif ext in IMAGE_EXT:
            images[f.stem] = f
        elif ext == ".txt":
            texts[f.stem] = f
        else:
            others.append(f.name)

    summary = extra = None
    if summaries:
        def order(f: Path):
            m = SUMMARY_RE.match(f.stem)
            return (m.group(1) or "", f.stat().st_mtime)
        summaries.sort(key=order)
        summary, extra = parse_summary(summaries[-1]), summaries[:-1]

    models: List[ModelResult] = []
    for stem in sorted(set(images) | set(texts), key=natural_key):
        m = SUFFIX_STAMP_RE.match(stem)
        base, stamp = (m.group(1), m.group(2)) if m else (stem, None)
        mr = ModelResult(stem=stem, name=base.replace("_", " ").strip() or stem, stamp=stamp,
                         image=images.get(stem))
        if stem in texts:
            try:
                raw = texts[stem].read_text(encoding="utf-8", errors="replace")
            except OSError as e:
                raw, mr.report_problem = "", f"couldn't read {texts[stem].name} ({e})"
            rep = parse_report(raw) if raw else None
            if rep is None and stem not in images:
                others.append(texts[stem].name)    # a stray text file, not a model
                continue
            mr.report_path, mr.report = texts[stem], rep
            if rep is None and not mr.report_problem:
                mr.report_problem = (f"{texts[stem].name} isn't a classification report; "
                                     "shown as plain text")
        models.append(mr)
    models.sort(key=lambda m: (m.stamp or "", natural_key(m.name)))
    return Run(path, models, summary, extra or [], others)


def list_runs(root: Path) -> List[Path]:
    """Run folders directly inside root, newest first."""
    try:
        dirs = [d for d in Path(root).iterdir() if d.is_dir() and not d.name.startswith(".")]
    except OSError:
        return []
    dirs = [d for d in dirs if is_run_dir(d)]

    def key(d: Path):
        m = STAMP_RE.search(d.name)
        return (1, m.group(0)) if m else (0, str(d.stat().st_mtime))
    return sorted(dirs, key=key, reverse=True)


# --------------------------------------------------------------------- parameters
def _compress_list(items: list) -> str:
    """['wristMotion_gravityX', 'wristMotion_gravityY'] -> 'wristMotion_{gravityX, gravityY}'."""
    strs = [str(x) for x in items]
    if len(strs) >= 3 and all(isinstance(x, str) for x in items):
        pre = strs[0]
        for s in strs[1:]:
            while not s.startswith(pre):
                pre = pre[:-1]
        cut = max(pre.rfind("_"), pre.rfind("/"), pre.rfind("-"))
        pre = pre[:cut + 1] if cut >= 3 else ""
        if pre:
            return f"{pre}{{{', '.join(s[len(pre):] for s in strs)}}}"
    return ", ".join(strs)


def format_value(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, list):
        return _compress_list(v) if v else "(none)"
    if isinstance(v, dict):
        return json.dumps(v, separators=(", ", ": "))
    if v is None:
        return "(none)"
    return str(v)


def param_rows(run: Run) -> List[Tuple[str, str]]:
    """Key/value rows describing how the run was configured. Works with any config keys."""
    rows: List[Tuple[str, str]] = []
    s = run.summary
    for k, v in run.config.items():
        if k.startswith("_"):                  # "_help" comments etc.
            continue
        rows.append((k, format_value(v)))
    if s:
        if s.features_source:
            rows.append(("features", s.features_source))
        rows.extend(s.extras)
    return rows


def data_rows(run: Run) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str, str]]]:
    """(window/feature totals, per-class [class, train, test] counts)."""
    s = run.summary
    if s is None:
        return [], []
    totals = [(k, f"{v:,}") for k, v in (("Train windows", s.train_windows),
                                         ("Test windows", s.test_windows),
                                         ("Features", s.n_features)) if v is not None]
    tr, te = s.train_counts or {}, s.test_counts or {}
    order = [str(c) for c in run.config.get("classes", [])]
    labels = order + sorted((set(tr) | set(te)) - set(order), key=natural_key)
    counts = [(c, f"{tr[c]:,}" if c in tr else "–", f"{te[c]:,}" if c in te else "–")
              for c in labels if c in tr or c in te]
    return totals, counts


def fmt_acc(m: ModelResult) -> str:
    if m.accuracy is None:
        return "–"
    return ("≈" if m.report.accuracy_estimated else "") + f"{m.accuracy * 100:.0f}%"


def fmt_f1(m: ModelResult, which: str) -> str:
    r = m.report.avg(which) if m.report else None
    return f"{r.f1:.2f}" if r else "–"


# ---------------------------------------------------------------------------- PDF
class _Flow:
    """Lays content down a portrait Letter page top to bottom, starting new pages as needed.
    All measurements are in inches from the top-left of the page."""
    W, H, M = 8.5, 11.0, 0.7
    INK, INK_2, INK_3 = "#1a1a19", "#4a4a45", "#8d8c84"
    RULE, ZEBRA, ACCENT = "#d6d5cf", "#f4f3ef", "#2a6fc4"

    def __init__(self, pdf, footer: str) -> None:
        from matplotlib.figure import Figure
        self._Figure = Figure
        self.pdf, self.footer = pdf, footer
        self.fig = None
        self.page = 0
        self.y = self.M

    # coordinate helpers
    def fx(self, x: float) -> float:
        return x / self.W

    def fy(self, y: float) -> float:
        return 1 - y / self.H

    @property
    def width(self) -> float:
        return self.W - 2 * self.M

    def new_page(self) -> None:
        self.flush()
        self.fig = self._Figure(figsize=(self.W, self.H))
        self.page += 1
        self.y = self.M
        self.fig.text(self.fx(self.M), self.fy(self.H - self.M / 2), self.footer, fontsize=7.5,
                      color=self.INK_3, va="center")
        self.fig.text(self.fx(self.W - self.M), self.fy(self.H - self.M / 2), str(self.page),
                      fontsize=7.5, color=self.INK_3, va="center", ha="right")

    def need(self, h: float) -> None:
        if self.fig is None or self.y + h > self.H - self.M:
            self.new_page()

    def flush(self) -> None:
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            self.fig = None

    def gap(self, h: float) -> None:
        self.y += h

    def text(self, s: str, size=10.0, weight="normal", color=None, family=None,
             wrap: Optional[int] = None, keep: float = 0.0) -> None:
        lines = []
        for para in s.split("\n"):
            lines.extend(textwrap.wrap(para, wrap) if wrap and para else [para])
        lh = size / 72 * 1.35
        self.need(lh * len(lines) + keep)
        for ln in lines:
            self.fig.text(self.fx(self.M), self.fy(self.y), ln, fontsize=size, weight=weight,
                          color=color or self.INK, family=family or "sans-serif", va="top")
            self.y += lh

    def section(self, s: str) -> None:
        self.gap(0.12)
        self.text(s.upper(), size=8.5, weight="bold", color=self.INK_3, keep=0.6)
        self.gap(0.04)

    def rule(self, y: float, x0: float, x1: float, color=None, lw=0.6) -> None:
        from matplotlib.lines import Line2D
        self.fig.add_artist(Line2D([self.fx(x0), self.fx(x1)], [self.fy(y), self.fy(y)],
                                   transform=self.fig.transFigure, color=color or self.RULE,
                                   lw=lw))

    def table(self, header: List[str], rows: List[List[str]], widths: List[float],
              align: List[str], bold_rows=(), wrap: Optional[List[Optional[int]]] = None,
              size=9.0, mono_cols=()) -> None:
        """widths are fractions of the text width. Cells may wrap (wrap = chars per line)."""
        from matplotlib.patches import Rectangle
        lh = size / 72 * 1.35
        pad = 0.07
        xs, acc = [], self.M
        for w in widths:
            xs.append(acc)
            acc += w * self.width
        x_end = acc

        def draw_row(cells, bold, shade, color):
            split = [textwrap.wrap(c, wrap[i]) or [""] if wrap and wrap[i] else [c]
                     for i, c in enumerate(cells)]
            h = max(len(s) for s in split) * lh + 2 * pad
            self.need(h)
            top = self.y
            if shade:
                self.fig.add_artist(Rectangle((self.fx(self.M), self.fy(top + h)),
                                              (x_end - self.M) / self.W, h / self.H,
                                              transform=self.fig.transFigure,
                                              color=self.ZEBRA, lw=0, zorder=-1))
            for i, lines in enumerate(split):
                a = align[i]
                x = xs[i] + 0.06 if a == "left" else xs[i] + widths[i] * self.width - 0.06
                for j, ln in enumerate(lines):
                    self.fig.text(self.fx(x), self.fy(top + pad + j * lh), ln, fontsize=size,
                                  weight="bold" if bold else "normal", color=color,
                                  family="monospace" if i in mono_cols else "sans-serif",
                                  ha=a, va="top")
            self.y += h
            return top

        self.need(lh * 3 + 4 * pad)
        draw_row(header, True, False, self.INK_2)
        self.rule(self.y, self.M, x_end, color=self.INK_3, lw=0.8)
        for r, cells in enumerate(rows):
            draw_row(cells, r in bold_rows, r % 2 == 1, self.INK)
        self.rule(self.y, self.M, x_end)

    def image(self, path: Path, max_w: float, max_h: float) -> None:
        import matplotlib.image as mpimg
        img = mpimg.imread(str(path))
        h_px, w_px = img.shape[:2]
        w = min(max_w, max_h * w_px / h_px)
        h = w * h_px / w_px
        self.need(h)
        x = self.M + (self.width - w) / 2
        ax = self.fig.add_axes([self.fx(x), self.fy(self.y + h), w / self.W, h / self.H])
        ax.imshow(img, interpolation="none")   # embed at native resolution
        ax.axis("off")
        self.y += h


def _report_table(flow: _Flow, rep: Report) -> None:
    rows = [[r.label, f"{r.precision:.2f}", f"{r.recall:.2f}", f"{r.f1:.2f}", f"{r.support:,}"]
            for r in rep.classes]
    bold = []
    if rep.accuracy is not None:
        bold.append(len(rows))
        rows.append(["Accuracy", "", "", ("≈" if rep.accuracy_estimated else "")
                     + f"{rep.accuracy:.2f}", f"{rep.support:,}" if rep.support else ""])
    for a in rep.averages:
        rows.append([a.label[0].upper() + a.label[1:], f"{a.precision:.2f}", f"{a.recall:.2f}",
                     f"{a.f1:.2f}", f"{a.support:,}"])
    flow.table(["Class", "Precision", "Recall", "F1-score", "Support"], rows,
               [0.36, 0.16, 0.16, 0.16, 0.16], ["left", "right", "right", "right", "right"],
               bold_rows=bold)


def export_pdf(run: Run, out: Path) -> int:
    """Write the report. Returns the number of pages."""
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages

    with matplotlib.rc_context({"font.family": "sans-serif", "pdf.fonttype": 42}):
        with PdfPages(str(out)) as pdf:
            info = pdf.infodict()
            info["Title"] = f"Model results – {run.name}"
            flow = _Flow(pdf, f"Model results · {run.name}")
            flow.new_page()

            # 1. Accuracy summary: the first thing on the first page.
            flow.text(f"Model results – {run.name}", size=17, weight="bold")
            flow.gap(0.04)
            flow.text(f"{run.when}   ·   {rel(run.path)}", size=9, color=flow.INK_3)
            flow.section("Accuracy")
            if run.models:
                best = run.best
                rows, bold = [], []
                for i, m in enumerate(run.models):
                    if best is not None and m.accuracy == best.accuracy:
                        bold.append(i)
                    rows.append([m.title, fmt_acc(m), fmt_f1(m, "macro"), fmt_f1(m, "weighted"),
                                 f"{m.report.support:,}" if m.report and m.report.support else "–"])
                flow.table(["Model", "Accuracy", "Macro F1", "Weighted F1", "Test windows"],
                           rows, [0.40, 0.15, 0.15, 0.15, 0.15],
                           ["left", "right", "right", "right", "right"], bold_rows=bold,
                           wrap=[48, None, None, None, None])
                if best is None:
                    flow.gap(0.06)
                    flow.text("No classification reports were saved in this run, so accuracy "
                              "isn't available.", size=8.5, color=flow.INK_2, wrap=110)
            else:
                flow.text("No model outputs in this folder.", size=9.5, color=flow.INK_2)

            # 2. Parameters + data (compact, still on page 1 when it fits).
            params = param_rows(run)
            flow.section("Run parameters"
                         + (f"  ({run.summary.config_name})" if run.summary and
                            run.summary.config_name else ""))
            if params:
                flow.table(["Parameter", "Value"], [[k, v] for k, v in params], [0.22, 0.78],
                           ["left", "left"], wrap=[22, 88], size=8.5)
            else:
                flow.text("Not recorded for this run.", size=9.5, color=flow.INK_2)
            totals, counts = data_rows(run)
            if totals or counts:
                flow.section("Data")
                if totals:
                    flow.text("   ·   ".join(f"{k}: {v}" for k, v in totals), size=9)
                    flow.gap(0.08)
                if counts:
                    flow.table(["Class", "Train windows", "Test windows"], [list(c) for c in counts],
                               [0.30, 0.20, 0.20], ["left", "right", "right"], size=8.5)
            notes = run.notes()
            if notes:
                flow.section("Notes")
                for n in notes:
                    flow.text("• " + n, size=8.5, color=flow.INK_2, wrap=115)

            # 3. One page per model: confusion matrix, then the numbers behind it.
            for m in run.models:
                flow.new_page()
                flow.text(m.title, size=15, weight="bold")
                sub = []
                if m.accuracy is not None:
                    sub.append(f"Accuracy {fmt_acc(m)}")
                if m.report and m.report.support:
                    sub.append(f"{m.report.support:,} test windows")
                files = [p.name for p in (m.image, m.report_path) if p is not None]
                sub.append(" + ".join(files))
                flow.text("   ·   ".join(sub), size=9, color=flow.INK_3)
                flow.gap(0.15)
                if m.image is not None:
                    try:
                        flow.image(m.image, max_w=flow.width, max_h=5.4)
                    except Exception as e:   # noqa: BLE001 - a bad image shouldn't stop export
                        flow.text(f"Couldn't read {m.image.name}: {e}", size=9, color=flow.INK_2)
                else:
                    flow.text("No confusion-matrix image saved for this model.", size=9.5,
                              color=flow.INK_2)
                flow.gap(0.2)
                flow.section("Classification report")
                if m.report is not None:
                    _report_table(flow, m.report)
                elif m.report_path is not None:
                    flow.text(m.report_path.read_text(errors="replace").rstrip() or "(empty file)",
                              size=8, family="monospace")
                else:
                    flow.text("No classification report saved for this model (older output "
                              "format), so there are no numbers to show.", size=9.5,
                              color=flow.INK_2, wrap=100)
            flow.flush()
            return flow.page


# ---------------------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export a results folder to a PDF report.")
    ap.add_argument("run", type=Path, help="a run folder, e.g. results/20261127_173315")
    ap.add_argument("--pdf", type=Path, help="output PDF (default: <run>/<run>_report.pdf)")
    a = ap.parse_args(argv)
    if not a.run.is_dir():
        print(f"Not a folder: {a.run}", file=sys.stderr)
        return 1
    run = load_run(a.run)
    out = a.pdf or a.run / f"{run.name}_report.pdf"
    pages = export_pdf(run, out)
    print(f"{len(run.models)} models -> {out} ({pages} pages)")
    for n in run.notes():
        print("  note:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
