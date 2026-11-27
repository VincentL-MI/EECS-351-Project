"""Results Viewer: browse training-run folders (results/<stamp>/), see the parameters each
run used and every model's confusion matrix + classification report, and export a PDF.

Run from the repo root (with the venv active):
    python aux_tooling/results_viewer.py                      # browse results/
    python aux_tooling/results_viewer.py results/20261127_173315   # open one run
"""
from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Same look as the Data Handler: reuse its theme, panels, list rows and macOS fix.
from data_handler import (  # noqa: E402
    ACCENT, BORDER, SUCCESS, SURFACE, TEXT, TEXT_2, TEXT_3, WARN, ElidedLabel, Panel,
    TwoLineDelegate, apply_theme, label, section, unhide_qt_plugins,
)
import results_core as rc  # noqa: E402

from PySide6.QtCore import QFileSystemWatcher, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence, QPixmap  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
    QSplitter, QVBoxLayout, QWidget,
)

IMG_W = 560   # on-screen width of a confusion-matrix image (logical px)


def html_table(header: List[str], rows: List[List[str]], align: List[str],
               bold_rows=(), highlight_rows=()) -> str:
    """Dark-theme rich-text table for a QLabel."""
    def cell(text, a, tag="td", style=""):
        return (f'<{tag} align="{a}" style="padding:4px 10px; {style}">'
                f"{html.escape(text)}</{tag}>")
    out = [f'<table cellspacing="0" cellpadding="0" style="border-collapse:collapse;">', "<tr>"]
    out += [cell(h, align[i], "th", f"color:{TEXT_3}; font-weight:600; "
                 f"border-bottom:1px solid {BORDER};") for i, h in enumerate(header)]
    out.append("</tr>")
    for r, cells in enumerate(rows):
        style = ""
        if r in bold_rows:
            style += "font-weight:600;"
        if r in highlight_rows:
            style += f"color:{SUCCESS};"
        bg = f' bgcolor="{SURFACE}"' if r % 2 else ""
        out.append(f"<tr{bg}>" + "".join(cell(c, align[i], style=style)
                                          for i, c in enumerate(cells)) + "</tr>")
    out.append("</table>")
    return "".join(out)


def rich(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setTextFormat(Qt.RichText)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lab


class MainWindow(QMainWindow):
    def __init__(self, start: Optional[Path]) -> None:
        super().__init__()
        self.setWindowTitle("Results Viewer")
        self.root_dir = rc.DEFAULT_RESULTS
        self.runs: Dict[Path, rc.Run] = {}
        self.run: Optional[rc.Run] = None

        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(lambda _p: self._rescan_timer.start())
        self._rescan_timer = QTimer(self)
        self._rescan_timer.setSingleShot(True)
        self._rescan_timer.setInterval(400)   # training writes files one at a time
        self._rescan_timer.timeout.connect(self.rescan)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_main())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 1100])

        act = QAction(self)
        act.setShortcut(QKeySequence("Ctrl+E"))
        act.triggered.connect(self.export_pdf)
        self.addAction(act)

        if start is not None:
            self.open_path(start)
        else:
            self.set_root(self.root_dir)
        self.statusBar().showMessage("Ready")

    # ------------------------------------------------------------------ layout
    def _build_left(self) -> QWidget:
        panel = Panel()
        panel.setMinimumWidth(230)
        head = QHBoxLayout()
        head.addWidget(label("Runs", "h1"))
        head.addStretch(1)
        self.run_count = label("", "faint")
        head.addWidget(self.run_count)
        panel.lay.addLayout(head)
        self.root_label = ElidedLabel("", "path")
        panel.lay.addWidget(self.root_label)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_list)
        panel.lay.addWidget(self.search)
        self.run_list = QListWidget()
        self.run_list.setUniformItemSizes(True)
        self.run_list.setMouseTracking(True)
        self.run_list.setItemDelegate(TwoLineDelegate(self._run_row))
        self.run_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.run_list.currentItemChanged.connect(self._run_selected)
        panel.lay.addWidget(self.run_list, 1)
        row = QHBoxLayout()
        b = QPushButton("Open folder…")
        b.setToolTip("Pick a results folder (lists every run in it) or a single run folder")
        b.clicked.connect(self._choose_folder)
        row.addWidget(b)
        b = QPushButton("Rescan")
        b.clicked.connect(lambda: self.rescan())
        row.addWidget(b)
        panel.lay.addLayout(row)
        return panel

    def _build_main(self) -> QWidget:
        panel = Panel()
        panel.setMinimumWidth(640)
        top = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        self.title = label("", "h1")
        titles.addWidget(self.title)
        self.run_path = ElidedLabel("", "path")
        titles.addWidget(self.run_path)
        top.addLayout(titles, 1)
        self.finder_btn = QPushButton("Show in Finder")
        self.finder_btn.clicked.connect(self._open_run_dir)
        top.addWidget(self.finder_btn)
        self.export_btn = QPushButton("Export PDF…")
        self.export_btn.setObjectName("primary")
        self.export_btn.setToolTip("Accuracy summary, then each confusion matrix with its "
                                   "classification report (Ctrl/Cmd+E)")
        self.export_btn.clicked.connect(self.export_pdf)
        top.addWidget(self.export_btn)
        panel.lay.addLayout(top)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        panel.lay.addWidget(self.scroll, 1)
        return panel

    # --------------------------------------------------------------- run list
    def set_root(self, root: Path, select: Optional[Path] = None) -> None:
        self.root_dir = Path(root)
        self.root_label.setText(rc.rel(self.root_dir))
        for d in self._watcher.directories():
            self._watcher.removePath(d)
        if self.root_dir.is_dir():
            self._watcher.addPath(str(self.root_dir))
        self.rescan(select=select)

    def rescan(self, select: Optional[Path] = None) -> None:
        keep = select or (self.run.path if self.run else None)
        paths = rc.list_runs(self.root_dir)
        if rc.is_run_dir(self.root_dir):     # the folder itself holds results
            paths.insert(0, self.root_dir)
        self.runs = {}
        for p in paths:
            try:
                self.runs[p] = rc.load_run(p)
            except OSError as e:
                self.statusBar().showMessage(f"Couldn't read {p.name}: {e}", 6000)
        # Watch each run folder too, so files written by a training run in progress appear.
        for p in self.runs:
            if str(p) not in self._watcher.directories():
                self._watcher.addPath(str(p))

        self.run_list.blockSignals(True)
        self.run_list.clear()
        current = None
        for p in self.runs:
            it = QListWidgetItem()
            it.setData(Qt.UserRole, str(p))
            self.run_list.addItem(it)
            if keep is not None and p.resolve() == Path(keep).resolve():
                current = it
        self.run_list.blockSignals(False)
        self.run_count.setText(f"{len(self.runs)}")
        self._filter_list(self.search.text())
        if current is not None:
            self.run_list.setCurrentItem(current)
            self._show_run(self.runs[Path(current.data(Qt.UserRole))])
        elif self.run_list.count():
            self.run_list.setCurrentRow(0)
        else:
            self._show_run(None)

    def _run_row(self, index):
        run = self.runs.get(Path(index.data(Qt.UserRole)))
        if run is None:
            return ("?", "", "", TEXT_3, True)
        when = rc.pretty_stamp(run.name)
        title = when or run.name
        bits = [f"{len(run.models)} model{'s' if len(run.models) != 1 else ''}"]
        classes = run.config.get("classes")
        if classes:
            bits.append(f"{len(classes)} classes")
        best = run.best
        if best is not None:
            badge, col = f"best {rc.fmt_acc(best)}", SUCCESS
        elif run.models:
            badge, col = "no reports", WARN
        else:
            badge, col = "no models", TEXT_3
        return (title, " · ".join(bits), badge, col, not run.models)

    def _filter_list(self, text: str) -> None:
        t = text.strip().lower()
        for i in range(self.run_list.count()):
            it = self.run_list.item(i)
            run = self.runs.get(Path(it.data(Qt.UserRole)))
            hay = " ".join([run.name, run.when, *(m.name for m in run.models),
                            *map(str, run.config.get("classes", []))]).lower() if run else ""
            it.setHidden(bool(t) and t not in hay)

    def _run_selected(self, cur, _prev) -> None:
        if cur is not None:
            self._show_run(self.runs.get(Path(cur.data(Qt.UserRole))))

    # ------------------------------------------------------------- run detail
    def _show_run(self, run: Optional[rc.Run]) -> None:
        self.run = run
        self.export_btn.setEnabled(run is not None)
        self.finder_btn.setEnabled(run is not None)
        y = self.scroll.verticalScrollBar().value()
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 4, 6, 4)
        lay.setSpacing(10)
        if run is None:
            self.title.setText("No runs")
            self.run_path.setText(f"No result folders in {rc.rel(self.root_dir)}")
            lay.addStretch(1)
            self.scroll.setWidget(body)
            return
        self.title.setText(f"{run.name}   ·   {run.when}")
        self.run_path.setText(rc.rel(run.path))

        notes = run.notes()
        if notes:
            b = label("\n".join("• " + n for n in notes), "banner", wrap=True)
            b.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(b)

        top = QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(self._accuracy_panel(run), 3)
        top.addWidget(self._data_panel(run), 2)
        lay.addLayout(top)
        lay.addWidget(self._params_panel(run))
        if run.models:
            lay.addWidget(section("Confusion matrices"))
        for m in run.models:
            lay.addWidget(self._model_panel(m))
        lay.addStretch(1)
        self.scroll.setWidget(body)
        QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(y))

    def _accuracy_panel(self, run: rc.Run) -> QWidget:
        p = Panel()
        p.lay.addWidget(label("Accuracy", "h1"))
        if not run.models:
            p.lay.addWidget(label("No model outputs in this folder.", "muted"))
        else:
            best = run.best
            top_rows = [i for i, m in enumerate(run.models)
                        if best is not None and m.accuracy == best.accuracy]
            rows = [[m.title, rc.fmt_acc(m), rc.fmt_f1(m, "macro"), rc.fmt_f1(m, "weighted"),
                     f"{m.report.support:,}" if m.report and m.report.support else "–"]
                    for m in run.models]
            p.lay.addWidget(rich(html_table(
                ["Model", "Accuracy", "Macro F1", "Weighted F1", "Test windows"], rows,
                ["left", "right", "right", "right", "right"], top_rows, top_rows)))
        p.lay.addStretch(1)
        return p

    def _data_panel(self, run: rc.Run) -> QWidget:
        p = Panel()
        p.lay.addWidget(label("Data", "h1"))
        totals, counts = rc.data_rows(run)
        if not totals and not counts:
            p.lay.addWidget(label("Not recorded for this run.", "muted"))
        if totals:
            p.lay.addWidget(label("   ·   ".join(f"{k}: {v}" for k, v in totals), "muted",
                                  wrap=True))
        if counts:
            p.lay.addWidget(rich(html_table(["Class", "Train", "Test"],
                                            [list(c) for c in counts],
                                            ["left", "right", "right"])))
        p.lay.addStretch(1)
        return p

    def _params_panel(self, run: rc.Run) -> QWidget:
        p = Panel()
        name = run.summary.config_name if run.summary and run.summary.config_name else ""
        head = QHBoxLayout()
        head.addWidget(label("Run parameters", "h1"))
        head.addStretch(1)
        if name or run.summary:
            head.addWidget(label(" · ".join(x for x in (
                name, run.summary.path.name if run.summary else "") if x), "faint"))
        p.lay.addLayout(head)
        rows = rc.param_rows(run)
        if not rows:
            p.lay.addWidget(label("Not recorded for this run.", "muted"))
            return p
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        for i, (k, v) in enumerate(rows):
            kl = label(k, "muted")
            kl.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            vl = label(v, "", wrap=True)
            vl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            vl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            grid.addWidget(kl, i, 0)
            grid.addWidget(vl, i, 1)
        p.lay.addLayout(grid)
        return p

    def _model_panel(self, m: rc.ModelResult) -> QWidget:
        p = Panel()
        head = QHBoxLayout()
        head.addWidget(label(m.title, "h1"))
        if m.accuracy is not None:
            acc = label(f"Accuracy {rc.fmt_acc(m)}", "")
            acc.setStyleSheet(f"color:{ACCENT}; font-weight:600;")
            head.addWidget(acc)
        head.addStretch(1)
        files = [x.name for x in (m.image, m.report_path) if x is not None]
        head.addWidget(label(" + ".join(files), "faint"))
        p.lay.addLayout(head)

        row = QHBoxLayout()
        row.setSpacing(16)
        if m.image is not None:
            img = QLabel()
            pix = QPixmap(str(m.image))
            if pix.isNull():
                img.setText(f"Couldn't load {m.image.name}")
                img.setObjectName("muted")
            else:
                dpr = self.devicePixelRatioF()
                w = min(IMG_W, pix.width())
                pix = pix.scaledToWidth(int(w * dpr), Qt.SmoothTransformation)
                pix.setDevicePixelRatio(dpr)
                img.setPixmap(pix)
            img.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            row.addWidget(img, 0, Qt.AlignTop)
        else:
            row.addWidget(label("No confusion-matrix image saved.", "muted"), 0, Qt.AlignTop)

        right = QVBoxLayout()
        right.addWidget(section("Classification report"))
        if m.report is not None:
            rep = m.report
            rows = [[r.label, f"{r.precision:.2f}", f"{r.recall:.2f}", f"{r.f1:.2f}",
                     f"{r.support:,}"] for r in rep.classes]
            bold = []
            if rep.accuracy is not None:
                bold.append(len(rows))
                rows.append(["Accuracy", "", "", ("≈" if rep.accuracy_estimated else "")
                             + f"{rep.accuracy:.2f}", f"{rep.support:,}" if rep.support else ""])
            rows += [[a.label[0].upper() + a.label[1:], f"{a.precision:.2f}", f"{a.recall:.2f}",
                      f"{a.f1:.2f}", f"{a.support:,}"] for a in rep.averages]
            right.addWidget(rich(html_table(
                ["Class", "Precision", "Recall", "F1", "Support"], rows,
                ["left", "right", "right", "right", "right"], bold)))
        elif m.report_path is not None:
            raw = label(m.report_path.read_text(errors="replace").rstrip(), "path")
            raw.setTextInteractionFlags(Qt.TextSelectableByMouse)
            right.addWidget(raw)
        else:
            right.addWidget(label("Not saved for this model (older output format).", "muted",
                                  wrap=True))
        right.addStretch(1)
        row.addLayout(right, 1)
        p.lay.addLayout(row)
        return p

    # ----------------------------------------------------------------- actions
    def open_path(self, path: Path) -> None:
        path = Path(path).resolve()
        if not path.is_dir():
            QMessageBox.warning(self, "Not a folder", f"{path} is not a folder.")
            self.set_root(self.root_dir)
            return
        # A single run folder: list its siblings and select it. Otherwise: list its runs.
        if rc.is_run_dir(path) and not rc.list_runs(path):
            self.set_root(path.parent, select=path)
        else:
            self.set_root(path)

    def _choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(
            self, "Choose a results folder or a single run", str(self.root_dir))
        if d:
            self.open_path(Path(d))

    def _open_run_dir(self) -> None:
        if self.run:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run.path)))

    def export_pdf(self) -> None:
        if self.run is None:
            return
        run = self.run
        default = run.path / f"{run.name}_report.pdf"
        out, _ = QFileDialog.getSaveFileName(self, "Export PDF", str(default), "PDF (*.pdf)")
        if not out:
            return
        out_path = Path(out)
        if out_path.suffix.lower() != ".pdf":
            out_path = out_path.with_suffix(".pdf")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            run = rc.load_run(run.path)      # pick up anything written since it was shown
            pages = rc.export_pdf(run, out_path)
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export failed", f"Couldn't write {out_path}:\n\n{e}")
            return
        QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(
            f"Exported {len(run.models)} models, {pages} pages → {rc.rel(out_path)}", 8000)
        box = QMessageBox(self)
        box.setWindowTitle("PDF exported")
        box.setText(f"Saved {pages} pages to\n{rc.rel(out_path)}")
        open_btn = box.addButton("Open", QMessageBox.AcceptRole)
        box.addButton("Close", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_path)))


def main() -> int:
    problem = unhide_qt_plugins()
    if problem:
        print(problem, file=sys.stderr)
        return 1
    start = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Results Viewer")
    apply_theme(app)
    win = MainWindow(start)
    win.resize(1440, 920)
    win.setMinimumSize(1000, 640)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
