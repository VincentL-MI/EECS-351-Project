"""Data Handler: view raw SensorLogger recordings, trim a segment, label it with an
exercise and save it in the dataset CSV format; view the train/test and trimmed CSVs;
move trimmed CSVs into the train/ and test/ folders the models read, by drag and drop; and
compare how much data each exercise has in the public dataset vs ours (Exercise coverage).

Run from the repo root (with the venv active):
    python aux_tooling/data_handler.py
    python aux_tooling/data_handler.py --coverage   # per-exercise data counts, public vs
                                                    # ours (same as the Exercise coverage tab)
"""
from __future__ import annotations

import html
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np
from PySide6.QtCore import QFileSystemWatcher, QMimeData, QPoint, QRect, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (QAction, QColor, QDesktopServices, QFont, QKeySequence, QPainter,
                           QPalette)
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractSpinBox, QApplication, QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QLayout, QLineEdit, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QCheckBox, QGraphicsItem, QGraphicsView, QSplitter, QStyle, QStyledItemDelegate,
    QHeaderView, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton, QVBoxLayout,
    QWidget,
)
import pyqtgraph as pg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trim_core as tc  # noqa: E402

# ----------------------------------------------------------------------------- theme
# Dark surface + categorical series order validated for dark mode
# (blue, orange, aqua, yellow ...). Colour follows the axis component, never rank.
SURFACE = "#1a1a19"
WINDOW = "#121211"
PANEL = "#1f1f1d"
RAISED = "#2a2a27"
BORDER = "#34342f"
TEXT = "#f0efec"
TEXT_2 = "#c3c2b7"
TEXT_3 = "#8d8c84"
ACCENT = "#3987e5"
ACCENT_HOVER = "#5598e7"
SUCCESS = "#0ca30c"
WARN = "#c98500"
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500",
          "#d55181", "#0ca30c", "#9085e9", "#e66767"]
AXIS_SLOT = {"x": 0, "y": 1, "z": 2, "w": 3}

QSS = f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QWidget#root {{ background: {WINDOW}; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
QLabel#h1 {{ font-size: 15px; font-weight: 600; }}
QLabel#section {{ color: {TEXT_3}; font-size: 11px; font-weight: 600;
                  letter-spacing: 1px; padding-top: 6px; }}
QLabel#muted {{ color: {TEXT_2}; }}
QLabel#faint {{ color: {TEXT_3}; font-size: 12px; }}
QLabel#path {{ color: {TEXT_2}; font-family: Menlo, Consolas, "DejaVu Sans Mono", monospace;
               font-size: 12px; }}
QLabel#fmt_ok {{ color: #8fd18f; background: #14301a; border: 1px solid #23502c;
                 border-radius: 6px; padding: 6px 8px; font-size: 12px; }}
QLabel#fmt_idle {{ color: {TEXT_3}; background: {SURFACE}; border: 1px solid {BORDER};
                   border-radius: 6px; padding: 6px 8px; font-size: 12px; }}
QLabel#fmt_warn {{ background: #3a2f12; color: #f3d38a; border: 1px solid #5c4a1a;
                   border-radius: 6px; padding: 6px 8px; font-size: 12px; }}
QLabel#fmt_err {{ background: #3d1716; color: #f5a3a1; border: 1px solid #6a2523;
                  border-radius: 6px; padding: 6px 8px; font-size: 12px; }}
QCheckBox {{ spacing: 6px; color: {TEXT_2}; }}
QSpinBox:disabled {{ color: {TEXT_3}; background: {SURFACE}; }}
QLabel#banner {{ background: #3a2f12; color: #f3d38a; border: 1px solid #5c4a1a;
                 border-radius: 6px; padding: 6px 8px; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px;
    padding: 5px 8px; min-height: 20px; selection-background-color: {ACCENT}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT}; }}
QLineEdit[readOnly="true"] {{ background: {SURFACE}; color: {TEXT_2};
    font-family: Menlo, Consolas, "DejaVu Sans Mono", monospace; font-size: 12px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {BORDER};
    selection-background-color: {ACCENT}; outline: none; padding: 4px; }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget#bin {{ border: 1px dashed {BORDER}; border-radius: 8px; padding: 2px; }}
QListWidget#bin[dropping="true"], QListWidget#pool[dropping="true"] {{
    border: 1px solid {ACCENT}; border-radius: 8px; background: #182433; }}
QLabel#filename {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px;
    padding: 7px 8px; color: {TEXT};
    font-family: Menlo, Consolas, "DejaVu Sans Mono", monospace; font-size: 12px; }}
QPushButton {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px;
               padding: 6px 12px; }}
QPushButton:hover {{ border-color: {TEXT_3}; }}
QPushButton:disabled {{ color: {TEXT_3}; }}
QPushButton#primary {{ background: {ACCENT}; border: none; color: white; font-weight: 600;
                       padding: 10px 14px; font-size: 14px; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: #2b3a4d; color: {TEXT_3}; }}
QToolButton#chip {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 12px;
                    padding: 3px 10px; color: {TEXT_3}; }}
QToolButton#chip:checked {{ background: #23446e; border-color: {ACCENT}; color: {TEXT}; }}
QTabWidget::pane {{ border: none; }}
QTabBar {{ background: {WINDOW}; }}
QTabBar::tab {{ background: transparent; color: {TEXT_2}; padding: 8px 16px; margin: 6px 2px 0 2px;
                border: none; border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QSplitter::handle {{ background: transparent; }}
QTableWidget {{ background: transparent; alternate-background-color: {SURFACE}; border: none;
                outline: none; selection-background-color: #23446e; selection-color: {TEXT}; }}
QTableWidget::item {{ padding: 0 8px; border: none; }}
QHeaderView::section {{ background: {PANEL}; color: {TEXT_3}; border: none;
                        border-bottom: 1px solid {BORDER}; padding: 6px 8px; font-size: 12px;
                        font-weight: 600; }}
QHeaderView::section:hover {{ color: {TEXT}; }}
QTableCornerButton::section {{ background: {PANEL}; border: none; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 30px; }}
QStatusBar {{ background: {PANEL}; color: {TEXT_2}; border-top: 1px solid {BORDER}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in [
        (QPalette.Window, WINDOW), (QPalette.WindowText, TEXT), (QPalette.Base, RAISED),
        (QPalette.AlternateBase, PANEL), (QPalette.Text, TEXT), (QPalette.Button, RAISED),
        (QPalette.ButtonText, TEXT), (QPalette.Highlight, ACCENT),
        (QPalette.HighlightedText, "#ffffff"), (QPalette.ToolTipBase, RAISED),
        (QPalette.ToolTipText, TEXT), (QPalette.PlaceholderText, TEXT_3),
    ]:
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(TEXT_3))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(TEXT_3))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
    pg.setConfigOptions(antialias=False, background=SURFACE, foreground=TEXT_2)


def series_color(col: str, i: int) -> str:
    last = col[-1].lower() if col else ""
    if last in AXIS_SLOT and (len(col) <= 2 or col[-1].isupper() or col[-2] in "_- "):
        return SERIES[AXIS_SLOT[last]]
    return SERIES[i % len(SERIES)]


def short_name(col: str, group: str) -> str:
    if group == "quaternion" and len(col) == 2:
        return col[1].upper()
    if col.startswith(group) and len(col) > len(group):
        rest = col[len(group):].lstrip("_- ")
        return rest.upper() if len(rest) == 1 else rest
    return col


def section(text: str) -> QLabel:
    lab = QLabel(text.upper())
    lab.setObjectName("section")
    return lab


def label(text: str = "", obj: str = "", wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if obj:
        lab.setObjectName(obj)
    lab.setWordWrap(wrap)
    return lab


def breakable(path: str) -> str:
    """Allow word-wrap after '/', '_' and '-' so long paths wrap at sensible points."""
    zw = "​"
    return path.replace("/", "/" + zw).replace("_", "_" + zw).replace("-", "-" + zw)


class Panel(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(14, 12, 14, 12)
        self.lay.setSpacing(8)


class ElidedLabel(QLabel):
    """Single-line label that elides (…) instead of clipping or forcing a wider window.
    The full text is always available as a tooltip."""

    def __init__(self, text: str = "", obj: str = "", mode=Qt.ElideMiddle) -> None:
        super().__init__(text)
        self._mode = mode
        if obj:
            self.setObjectName(obj)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(20, super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), self._mode, rect.width())
        p.setPen(self.palette().color(QPalette.WindowText))
        p.drawText(rect, int(self.alignment() | Qt.AlignVCenter), text)


class FlowLayout(QLayout):
    """Lays widgets out left-to-right and wraps onto new lines (for the plot chips)."""

    def __init__(self, parent=None, spacing: int = 6) -> None:
        super().__init__(parent)
        self._items: List = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i):  # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):  # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._layout(QRect(0, 0, width, 0), dry=True)

    def setGeometry(self, rect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._layout(rect, dry=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for it in self._items:
            size = size.expandedTo(it.minimumSize())
        return size

    def _layout(self, rect, dry: bool) -> int:
        x, y, line_h = rect.x(), rect.y(), 0
        for it in self._items:
            hint = it.sizeHint()
            if x + hint.width() > rect.right() + 1 and line_h > 0:
                x, y, line_h = rect.x(), y + line_h + self._spacing, 0
            if not dry:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y()


def spike_toggle(plots: "PlotStack") -> QCheckBox:
    box = QCheckBox("Ignore spikes in y-scale")
    box.setChecked(plots.robust_y)
    box.setToolTip("Scale each plot to the bulk of the visible data so brief impact spikes "
                   "don't flatten everything else. Off-scale peaks are noted in the plot "
                   "title; hover still shows true values.")
    box.toggled.connect(plots.set_robust_y)
    return box


class GroupChips(QWidget):
    """Wrapping row of toggle chips, one per plot group ("Plots: rotationRate gravity ...")."""

    def __init__(self, on_toggle) -> None:
        super().__init__()
        self._on_toggle = on_toggle
        self._key = None
        self.row = FlowLayout(self)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.hide()

    def set_groups(self, key: str, groups: List[str], hidden: set) -> None:
        sig = [key, *groups]
        if sig == self._key:
            return
        self._key = sig
        while self.row.count():
            w = self.row.takeAt(0).widget()
            if w:  # remove now, not at the next event loop, so old chips never overlap
                w.hide()
                w.setParent(None)
                w.deleteLater()
        if len(groups) <= 1:
            self.hide()
            return
        title = label("Plots", "faint")
        title.setFixedHeight(26)
        self.row.addWidget(title)
        for g in groups:
            chip = QToolButton()
            chip.setObjectName("chip")
            chip.setText(g.replace("&", "&&"))
            chip.setCheckable(True)
            chip.setChecked(g not in hidden)
            chip.setCursor(Qt.PointingHandCursor)
            chip.setToolTip(f"Show/hide the {g} plot")
            chip.toggled.connect(lambda on, g=g: self._on_toggle(g, on))
            self.row.addWidget(chip)
        self.show()
        self.row.invalidate()


class TwoLineDelegate(QStyledItemDelegate):
    """List rows with a bold title, then a faint second line and an optional right-hand
    badge. row_fn(index) -> (title, subtitle, badge, badge_colour, dimmed)."""

    ROW_H = 48

    def __init__(self, row_fn) -> None:
        super().__init__()
        self.row_fn = row_fn

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(option.rect.width(), self.ROW_H)

    def paint(self, p: QPainter, option, index) -> None:
        title, sub, badge, badge_col, dim = self.row_fn(index)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = option.rect.adjusted(0, 2, -4, -2)
        selected = bool(option.state & QStyle.State_Selected)
        hovered = bool(option.state & QStyle.State_MouseOver)
        if selected or hovered:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#23446e" if selected else RAISED))
            p.drawRoundedRect(r, 6, 6)
        inner = r.adjusted(10, 5, -10, -5)
        f1 = QFont(option.font)
        f1.setWeight(QFont.DemiBold)
        p.setFont(f1)
        p.setPen(QColor(TEXT_2 if dim and not selected else TEXT))
        fm = p.fontMetrics()
        top = QRect(inner.left(), inner.top(), inner.width(), inner.height() // 2)
        p.drawText(top, Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(title, Qt.ElideRight, top.width()))
        f2 = QFont(option.font)
        f2.setPointSizeF(max(option.font.pointSizeF() - 1.5, 8))
        p.setFont(f2)
        fm2 = p.fontMetrics()
        bottom = QRect(inner.left(), inner.top() + inner.height() // 2,
                       inner.width(), inner.height() - inner.height() // 2)
        bw = fm2.horizontalAdvance(badge) + 4 if badge else 0
        if badge:
            p.setPen(QColor(badge_col))
            p.drawText(bottom, Qt.AlignRight | Qt.AlignVCenter, badge)
        p.setPen(QColor(TEXT_3))
        p.drawText(bottom.adjusted(0, 0, -bw - 6, 0), Qt.AlignLeft | Qt.AlignVCenter,
                   fm2.elidedText(sub, Qt.ElideRight, bottom.width() - bw - 6))
        p.restore()


# ------------------------------------------------------------------------ plot area
class PlotStack(QWidget):
    """Stacked, x-linked plots (one per column group) sharing one trim region.

    Performance notes (the trim drag used to re-stroke every curve on every mouse move):
    - each curve is cached as a device-pixel bitmap, so moving the trim band or the hover
      line only re-blits it; curves are re-rendered only when the view pans/zooms;
    - axes/grids are cached the same way;
    - curves use thin, non-antialiased cosmetic pens (Qt's fast line path), finite-data
      checks are skipped when the data has no NaNs, and long recordings are peak-
      downsampled to the screen width;
    - plots are reused when switching to data with the same column layout;
    - the hover readout rewrites the title text without triggering a layout pass.
    """

    MIN_PLOT_H = 118
    TITLE_SIZE = "9.5pt"

    def __init__(self, on_region_changed=None, editable: bool = True,
                 empty_text: str = "Select a recording on the left to view its sensor data."
                 ) -> None:
        super().__init__()
        self._on_region_changed = on_region_changed
        self.editable = editable  # False: plain viewer, no trim band or dimming
        self._syncing = False
        self._dragging = False
        self.data: Optional[tc.SensorData] = None
        self.groups: List = []
        self._signature = None
        self.plots: List[pg.PlotItem] = []
        self.curves: List[List[pg.PlotDataItem]] = []
        self.ghosts: List[List[pg.PlotDataItem]] = []   # faint "original" curves (viewer)
        self.ghost_data: Optional[tc.SensorData] = None
        self._ghost_applied = None
        self.regions: List[pg.LinearRegionItem] = []
        self.shades: List = []
        self.cursors: List[pg.InfiniteLine] = []
        self.bounds = (0.0, 1.0)
        self.region = (0.0, 1.0)
        self._hover_idx: Optional[int] = None
        # Robust y-scaling: fit each plot's y-axis to the bulk of the visible data (0.5-99.5
        # percentile) so a few impact spikes don't squash the real movement into a flat line.
        self.robust_y = True
        self._clipped: Dict[int, float] = {}   # plot index -> most extreme off-scale value
        self._yscale_timer = QTimer(self)
        self._yscale_timer.setSingleShot(True)
        self._yscale_timer.setInterval(30)
        self._yscale_timer.timeout.connect(self._rescale_y)

        self.glw = pg.GraphicsLayoutWidget()
        self.glw.ci.setContentsMargins(4, 4, 12, 4)
        self.glw.ci.setSpacing(6)
        self.glw.setViewportUpdateMode(QGraphicsView.BoundingRectViewportUpdate)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.glw)
        self.empty = label(empty_text, "muted")
        self.empty.setAlignment(Qt.AlignCenter)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.empty)
        lay.addWidget(self.scroll)
        self.scroll.hide()
        self._proxy = pg.SignalProxy(self.glw.scene().sigMouseMoved, rateLimit=60,
                                     slot=self._mouse_moved)

    # -- building
    def show_message(self, text: str) -> None:
        self.empty.setText(text)
        self.empty.show()
        self.scroll.hide()

    def set_data(self, data: tc.SensorData, visible_groups: List[str],
                 bounds, region, keep_view: bool,
                 ghost: Optional[tc.SensorData] = None) -> None:
        """ghost: optional second copy of the data (same columns) drawn faintly behind,
        e.g. the unfiltered signal when a filter is applied."""
        old_range = self.plots[0].viewRange()[0] if (keep_view and self.plots) else None
        self.ghost_data = ghost
        groups = [g for g in tc.group_columns(data.columns) if g[0] in visible_groups]
        signature = tuple((g, tuple(c)) for g, c in groups)
        self.data = data
        self.bounds = bounds
        self.region = region
        self._hover_idx = None
        if not groups:
            self.glw.clear()
            self.plots, self.curves, self.regions, self.shades, self.cursors = [], [], [], [], []
            self.ghosts = []
            self._signature = None
            self.groups = []
            self.show_message("All plot groups are hidden. Turn one on with the chips above.")
            return
        self.empty.hide()
        self.scroll.show()
        if signature == self._signature and self.plots:
            self._update_data()
        else:
            self.groups = groups
            self._signature = signature
            self._build()
        if old_range is not None:
            self.plots[0].setXRange(*old_range, padding=0)
        else:
            self.fit_all()
        self._rescale_y()

    def _build(self) -> None:
        self.glw.clear()
        self.plots, self.curves, self.regions, self.shades, self.cursors = [], [], [], [], []
        self.ghosts = []
        self._clipped = {}
        self._ghost_applied = None
        for gi, (gname, cols) in enumerate(self.groups):
            p = self.glw.addPlot(row=gi, col=0)
            p.setMenuEnabled(False)
            p.hideButtons()
            p.showGrid(x=True, y=True, alpha=0.12)
            p.setMouseEnabled(x=True, y=False)
            p.setClipToView(True)
            p.setDownsampling(auto=True, mode="peak")
            p.getAxis("left").setWidth(58)
            for ax in ("left", "bottom"):
                axis = p.getAxis(ax)
                axis.setPen(pg.mkPen(BORDER))
                axis.setTextPen(pg.mkPen(TEXT_2))
                # Axes also draw the grid across the whole plot: cache them too.
                axis.setCacheMode(QGraphicsItem.DeviceCoordinateCache)
            vb = p.getViewBox()
            if self.robust_y:
                vb.disableAutoRange(axis="y")
            else:
                vb.enableAutoRange(axis="y")
                vb.setAutoVisible(y=True)
            if gi == len(self.groups) - 1:
                p.setLabel("bottom", "seconds elapsed (s)", color=TEXT_2)
            else:
                p.getAxis("bottom").setStyle(showValues=False)
            ghosts = []
            for _col in cols:
                g = p.plot(pen=pg.mkPen(QColor(141, 140, 132, 120), width=1, cosmetic=True),
                           antialias=False)
                g.setZValue(-1)
                g.curve.setCacheMode(QGraphicsItem.DeviceCoordinateCache)
                ghosts.append(g)
            self.ghosts.append(ghosts)
            curves = []
            for ci, col in enumerate(cols):
                c = p.plot(pen=pg.mkPen(series_color(col, ci), width=1, cosmetic=True),
                           name=col, antialias=False)
                c.curve.setCacheMode(QGraphicsItem.DeviceCoordinateCache)
                curves.append(c)
            if self.editable:
                self._add_trim_items(p)
            cur = pg.InfiniteLine(angle=90, movable=False,
                                  pen=pg.mkPen(TEXT_3, width=1, style=Qt.DashLine))
            cur.setVisible(False)
            p.addItem(cur, ignoreBounds=True)
            # Clip the title so a long hover readout never spills over its neighbours.
            p.titleLabel.setFlag(QGraphicsItem.ItemClipsChildrenToShape, True)
            if self.plots:
                p.setXLink(self.plots[0])
            self.plots.append(p)
            self.curves.append(curves)
            self.cursors.append(cur)
        self.glw.setMinimumHeight(self.MIN_PLOT_H * len(self.groups) + 30)
        self.plots[0].sigXRangeChanged.connect(lambda *_: self._yscale_timer.start())
        self._update_data()
        for gi in range(len(self.groups)):
            # Full setTitle once (sizes the title row); hover updates bypass layout.
            self.plots[gi].setTitle(self._title_html(gi, None), size=self.TITLE_SIZE,
                                    justify="left")

    def _add_trim_items(self, p: pg.PlotItem) -> None:
        """Trim band (draggable) plus the dimmed areas outside it."""
        # Dim what gets trimmed away; highlight what is kept.
        shades = []
        for _ in range(2):
            s = pg.LinearRegionItem((0, 1), movable=False,
                                    brush=pg.mkBrush(0, 0, 0, 120), pen=pg.mkPen(None))
            s.setZValue(5)
            for ln in s.lines:
                ln.setPen(pg.mkPen(None))
            p.addItem(s, ignoreBounds=True)
            shades.append(s)
        reg = pg.LinearRegionItem((0, 1),
                                  brush=pg.mkBrush(57, 135, 229, 28),
                                  hoverBrush=pg.mkBrush(57, 135, 229, 45),
                                  pen=pg.mkPen(TEXT, width=2),
                                  hoverPen=pg.mkPen(ACCENT_HOVER, width=3))
        reg.setZValue(10)
        reg.sigRegionChanged.connect(self._region_moved)
        reg.sigRegionChangeFinished.connect(self._region_finished)
        p.addItem(reg, ignoreBounds=True)
        self.regions.append(reg)
        self.shades.append(tuple(shades))

    def _update_data(self) -> None:
        t = self.data.t
        lo, hi = self.bounds
        # setBounds() clamps the previous recording's band and emits sigRegionChanged;
        # ignore those so they don't overwrite the new recording's trim.
        self._syncing = True
        try:
            for p, curves, (gname, cols) in zip(self.plots, self.curves, self.groups):
                for c, col in zip(curves, cols):
                    y = self.data.column(col)
                    finite = bool(np.isfinite(y).all())
                    c.setData(t, y, connect="all" if finite else "finite",
                              skipFiniteCheck=finite)
                p.getViewBox().setLimits(xMin=lo - 5, xMax=hi + 5)
            if self._ghost_applied is not self.ghost_data:  # only redraw ghosts on change
                self._ghost_applied = self.ghost_data
                g = self.ghost_data
                for ghosts, (gname, cols) in zip(self.ghosts, self.groups):
                    for gc, col in zip(ghosts, cols):
                        if g is not None and col in g.columns:
                            gc.setData(g.t, g.column(col), connect="finite")
                        else:
                            gc.setData([], [])
            for reg in self.regions:
                reg.setBounds((lo, hi))
        finally:
            self._syncing = False
        for gi in range(len(self.groups)):
            self._set_title_fast(gi, None)
        self.set_region(*self.region)

    def set_robust_y(self, on: bool) -> None:
        self.robust_y = on
        for p in self.plots:
            vb = p.getViewBox()
            if on:
                vb.disableAutoRange(axis="y")
            else:
                vb.enableAutoRange(axis="y")
                vb.setAutoVisible(y=True)
        self._rescale_y()

    def _rescale_y(self) -> None:
        """Fit each plot's y-axis to the 0.5-99.5 percentile of what's visible, and note
        in its title when rarer peaks go off-scale (hover still shows true values)."""
        if not self.plots or self.data is None:
            return
        self._clipped = {}
        if self.robust_y:
            x0, x1 = self.plots[0].viewRange()[0]
            sources = [self.data] + ([self.ghost_data] if self.ghost_data is not None else [])
            for gi, (gname, cols) in enumerate(self.groups):
                chunks = []
                for src in sources:
                    i0, i1 = np.searchsorted(src.t, [x0, x1])
                    i0, i1 = max(i0 - 1, 0), min(i1 + 1, len(src.t))
                    for c in cols:
                        if c in src.columns:
                            chunks.append(src.column(c)[i0:i1])
                if not chunks:
                    continue
                vals = np.concatenate(chunks)
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue
                sample = vals[:: max(1, vals.size // 10000)]  # plenty for a 0.5-99.5% range
                lo, hi = np.percentile(sample, [0.5, 99.5])
                pad = max((hi - lo) * 0.08, 1e-3 * max(1.0, abs(hi), abs(lo)))
                lo, hi = lo - pad, hi + pad
                self.plots[gi].setYRange(lo, hi, padding=0)
                vmin, vmax = float(vals.min()), float(vals.max())
                if vmax > hi or vmin < lo:
                    self._clipped[gi] = vmax if abs(vmax) >= abs(vmin) else vmin
        for gi in range(len(self.groups)):
            self._set_title_fast(gi, self._hover_idx)

    def _title_html(self, gi: int, idx: Optional[int]) -> str:
        gname, cols = self.groups[gi]
        parts = [f"<b style='color:{TEXT}'>{html.escape(gname)}</b>"]
        if idx is not None:
            parts.append(f"<span style='color:{TEXT_3}'>@ {self.data.t[idx]:.2f} s</span>")
        for ci, col in enumerate(cols):
            if len(cols) == 1:  # single series: the title names it, no legend swatch
                if idx is not None:
                    v = self.data.column(col)[idx]
                    parts.append(f"<span style='color:{TEXT}'>{v:+.3f}</span>")
                break
            swatch = f"<span style='color:{series_color(col, ci)}'>&#9644;</span>"
            text = html.escape(short_name(col, gname))
            if idx is not None:
                v = self.data.column(col)[idx]
                text += f" <span style='color:{TEXT}'>{v:+.3f}</span>"
            parts.append(f"{swatch}&nbsp;<span style='color:{TEXT_2}'>{text}</span>")
        if self.ghost_data is not None:
            parts.append(f"<span style='color:{TEXT_3}'>&#9644;&nbsp;original</span>")
        if gi in self._clipped:
            parts.append(f"<span style='color:{WARN}'>&#9650; peaks off-scale "
                         f"(up to {self._clipped[gi]:+.1f})</span>")
        return "&nbsp;&nbsp;&nbsp;".join(parts)

    def _set_title_fast(self, gi: int, idx: Optional[int]) -> None:
        html = (f"<span style='font-size:{self.TITLE_SIZE}; color:{TEXT_2}'>"
                f"{self._title_html(gi, idx)}</span>")
        self.plots[gi].titleLabel.item.setHtml(html)

    # -- interaction
    def _mouse_moved(self, evt) -> None:
        if not self.plots or self._dragging:
            return
        pos = evt[0]
        x = None
        for p in self.plots:
            if p.sceneBoundingRect().contains(pos):
                x = p.vb.mapSceneToView(pos).x()
                break
        idx = None
        if x is not None and self.data is not None and len(self.data.t):
            idx = int(np.clip(np.searchsorted(self.data.t, x), 0, len(self.data.t) - 1))
        for cur in self.cursors:
            cur.setVisible(x is not None)
            if x is not None:
                cur.setPos(x)
        if idx != self._hover_idx:
            self._hover_idx = idx
            for gi in range(len(self.groups)):
                self._set_title_fast(gi, idx)

    def _region_moved(self, item) -> None:
        if self._syncing:
            return
        if not self._dragging:
            self._dragging = True
            for cur in self.cursors:
                cur.setVisible(False)
        self.set_region(*item.getRegion(), source=item)
        self._on_region_changed(*self.region)

    def _region_finished(self, _item) -> None:
        self._dragging = False

    def set_region(self, start: float, end: float, source=None) -> None:
        start, end = sorted((start, end))
        self.region = (start, end)
        if not self.editable:
            return
        self._syncing = True
        try:
            for reg, (left, right) in zip(self.regions, self.shades):
                if reg is not source:
                    reg.setRegion((start, end))
                left.setRegion((self.bounds[0] - 5, start))
                right.setRegion((end, self.bounds[1] + 5))
        finally:
            self._syncing = False

    def fit_all(self) -> None:
        if self.plots:
            lo = min(self.bounds[0], float(self.data.t[0]))
            hi = max(self.bounds[1], float(self.data.t[-1]))
            self.plots[0].setXRange(lo, hi, padding=0.01)

    def zoom_selection(self) -> None:
        if self.plots:
            a, b = self.region
            pad = max((b - a) * 0.05, 0.25)
            self.plots[0].setXRange(a - pad, b + pad, padding=0)


# ------------------------------------------------------------------------ filter bar
class FilterBar(QWidget):
    """Ideal-filter controls for the viewer: filter type, cutoffs (boxes or dragging on a
    spectrum of the visible data) and whether to show the original signal behind it."""

    LABELS = {"none": "None", "lowpass": "Low-pass", "highpass": "High-pass",
              "bandpass": "Band-pass"}

    def __init__(self, on_change) -> None:
        super().__init__()
        self._on_change = on_change
        self._syncing = False
        self.kind = "none"
        self.f_lo, self.f_hi = 0.5, 15.0
        self.nyq = 50.0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(label("Filter", "muted"))
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.kind_btns = {}
        for kind, text in self.LABELS.items():
            b = QToolButton()
            b.setObjectName("chip")
            b.setText(text)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip({"none": "Show the data as recorded",
                          "lowpass": "Keep slow changes, remove everything above the cutoff",
                          "highpass": "Remove slow drift/offset below the cutoff",
                          "bandpass": "Keep only frequencies between the two cutoffs"}[kind])
            self.group.addButton(b)
            self.kind_btns[kind] = b
            b.clicked.connect(lambda _=False, k=kind: self.set_kind(k))
            row.addWidget(b)
        self.kind_btns["none"].setChecked(True)
        row.addStretch(1)
        self.show_orig = QCheckBox("Show original")
        self.show_orig.setChecked(True)
        self.show_orig.setToolTip("Draw the unfiltered signal faintly behind the filtered one")
        self.show_orig.toggled.connect(lambda _on: self._on_change())
        row.addWidget(self.show_orig)
        lay.addLayout(row)

        # spectrum with draggable pass band (only shown while a filter is active)
        self.detail = QWidget()
        dl = QVBoxLayout(self.detail)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(4)
        cut_row = QHBoxLayout()
        cut_row.setSpacing(8)
        self.lo_label = label("", "muted")
        self.lo_spin = self._spin(self.f_lo)
        self.hi_label = label("", "muted")
        self.hi_spin = self._spin(self.f_hi)
        self.lo_spin.valueChanged.connect(self._spins_changed)
        self.hi_spin.valueChanged.connect(self._spins_changed)
        for w in (self.lo_label, self.lo_spin, self.hi_label, self.hi_spin):
            cut_row.addWidget(w)
        cut_row.addSpacing(6)
        self.caption = label("", "faint", wrap=True)
        cut_row.addWidget(self.caption, 1)
        dl.addLayout(cut_row)
        self.spec_plot = pg.PlotWidget()
        self.spec_plot.setFixedHeight(125)
        self.spec_plot.setViewportUpdateMode(QGraphicsView.BoundingRectViewportUpdate)
        sp = self.spec_plot.getPlotItem()
        sp.setMenuEnabled(False)
        sp.hideButtons()
        sp.showGrid(x=True, y=True, alpha=0.12)
        sp.setMouseEnabled(x=True, y=False)
        sp.setLogMode(x=False, y=True)
        sp.getAxis("left").setWidth(58)
        for ax in ("left", "bottom"):
            sp.getAxis(ax).setPen(pg.mkPen(BORDER))
            sp.getAxis(ax).setTextPen(pg.mkPen(TEXT_2))
        sp.setLabel("bottom", "frequency (Hz)", color=TEXT_2)
        sp.setTitle(f"<span style='color:{TEXT}'><b>Spectrum</b></span>"
                    f"<span style='color:{TEXT_3}'>&nbsp;&nbsp;average of the visible columns"
                    "&nbsp;·&nbsp;drag the white lines to move the cutoffs</span>",
                    size="9.5pt", justify="left")
        self.spec_curve = sp.plot(pen=pg.mkPen(ACCENT, width=1, cosmetic=True), antialias=False)
        self.stop_shades = []
        for _ in range(2):
            s = pg.LinearRegionItem((0, 0), movable=False, brush=pg.mkBrush(0, 0, 0, 140),
                                    pen=pg.mkPen(None))
            for ln in s.lines:
                ln.setPen(pg.mkPen(None))
            s.setZValue(5)
            sp.addItem(s, ignoreBounds=True)
            self.stop_shades.append(s)
        self.band = pg.LinearRegionItem((self.f_lo, self.f_hi),
                                        brush=pg.mkBrush(57, 135, 229, 30),
                                        hoverBrush=pg.mkBrush(57, 135, 229, 45),
                                        pen=pg.mkPen(TEXT, width=2),
                                        hoverPen=pg.mkPen(ACCENT_HOVER, width=3))
        self.band.setZValue(10)
        self.band.sigRegionChanged.connect(self._band_moved)
        sp.addItem(self.band, ignoreBounds=True)
        dl.addWidget(self.spec_plot)
        lay.addWidget(self.detail)
        self._update_controls()

    def _spin(self, value: float) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setDecimals(2)
        s.setRange(0.01, 50.0)
        s.setSingleStep(0.5)
        s.setSuffix(" Hz")
        s.setKeyboardTracking(False)
        s.setValue(value)
        s.setMinimumWidth(96)
        return s

    @property
    def show_original(self) -> bool:
        return self.show_orig.isChecked()

    def set_kind(self, kind: str) -> None:
        self.kind = kind
        self.kind_btns[kind].setChecked(True)
        if kind == "bandpass" and self.f_lo >= self.f_hi:
            self.f_lo = max(0.01, self.f_hi / 4)
        self._update_controls()
        self._on_change()

    def set_nyquist(self, nyq: float) -> None:
        self.nyq = nyq
        self.f_lo = min(self.f_lo, nyq)
        self.f_hi = min(self.f_hi, nyq)
        self._syncing = True
        for s in (self.lo_spin, self.hi_spin):
            s.setRange(0.01, nyq)
        self._syncing = False
        self.spec_plot.getPlotItem().setXRange(0, nyq, padding=0.01)
        self.spec_plot.getPlotItem().getViewBox().setLimits(xMin=0, xMax=nyq)
        self._update_controls()

    def set_spectrum(self, freqs: np.ndarray, mag: np.ndarray) -> None:
        keep = freqs > 0  # DC is removed; log axis can't show 0 anyway
        y = np.maximum(mag[keep], 1e-9)
        self.spec_curve.setData(freqs[keep], y)

    # -- internal sync between buttons, boxes and the band on the spectrum
    def _update_controls(self) -> None:
        k = self.kind
        self._syncing = True
        try:
            self.lo_spin.setValue(self.f_lo)
            self.hi_spin.setValue(self.f_hi)
            show_lo = k in ("highpass", "bandpass")
            show_hi = k in ("lowpass", "bandpass")
            self.lo_label.setText("Cutoff" if k == "highpass" else "From")
            self.hi_label.setText("Cutoff" if k == "lowpass" else "to")
            for w, on in ((self.lo_label, show_lo), (self.lo_spin, show_lo),
                          (self.hi_label, show_hi), (self.hi_spin, show_hi)):
                w.setVisible(on)
            self.show_orig.setVisible(k != "none")
            self.detail.setVisible(k != "none")
            lo, hi = self._band()
            self.band.setBounds((0, self.nyq))
            self.band.setRegion((lo, hi))
            # Low-pass pins the left edge at 0 Hz, high-pass pins the right edge at Nyquist.
            self.band.lines[0].setMovable(k in ("highpass", "bandpass"))
            self.band.lines[1].setMovable(k in ("lowpass", "bandpass"))
            self.band.movable = k == "bandpass"
            self._shade(lo, hi)
            self._caption(lo, hi)
        finally:
            self._syncing = False

    def _band(self):
        if self.kind == "lowpass":
            return 0.0, self.f_hi
        if self.kind == "highpass":
            return self.f_lo, self.nyq
        return self.f_lo, self.f_hi

    def _shade(self, lo: float, hi: float) -> None:
        self.stop_shades[0].setRegion((-1, lo))
        self.stop_shades[1].setRegion((hi, self.nyq + 1))

    def _caption(self, lo: float, hi: float) -> None:
        how = ("Ideal (brick-wall) filter: FFT → every frequency outside the blue band is set to "
               "zero → inverse FFT. Sharp cutoffs can add ringing near sudden changes.")
        what = {"lowpass": f"Keeps 0 – {hi:.2f} Hz (slow movement), removes everything faster.",
                "highpass": f"Removes 0 – {lo:.2f} Hz (offset, gravity, slow drift), keeps "
                            "everything faster.",
                "bandpass": f"Keeps only {lo:.2f} – {hi:.2f} Hz."}.get(self.kind, "")
        self.caption.setText(f"<span style='color:{TEXT_2}'>{what}</span>&nbsp;&nbsp;{how}")

    def _spins_changed(self) -> None:
        if self._syncing:
            return
        lo, hi = self.lo_spin.value(), self.hi_spin.value()
        if self.kind == "bandpass" and lo >= hi:  # keep the band the right way round
            if self.sender() is self.lo_spin:
                hi = min(self.nyq, lo + 0.5)
            else:
                lo = max(0.01, hi - 0.5)
        self.f_lo, self.f_hi = lo, hi
        self._update_controls()
        self._on_change()

    def _band_moved(self, _item) -> None:
        if self._syncing:
            return
        lo, hi = self.band.getRegion()
        if self.kind in ("highpass", "bandpass"):
            self.f_lo = max(0.01, lo)
        if self.kind in ("lowpass", "bandpass"):
            self.f_hi = max(0.02, hi)
        self._syncing = True
        try:
            self.lo_spin.setValue(self.f_lo)
            self.hi_spin.setValue(self.f_hi)
            self._shade(*self._band())
            self._caption(*self._band())
        finally:
            self._syncing = False
        self._on_change()


# ------------------------------------------------------------------------ viewer tab
class DataTab(QWidget):
    """Read-only viewer for the dataset CSVs (train/, test/) and for our trimmed CSVs (same
    format): pick a file, zoom/pan/hover, and try ideal filters on it. Nothing here writes
    to disk."""

    SOURCES = {"train": ("Train set", "train_dir"),
               "test": ("Test set", "test_dir"),
               "trimmed": ("Our trimmed data", "output_dir")}

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        self.source = "train"
        self.files: List[tc.PublicFile] = []
        self.raw: Optional[tc.SensorData] = None
        self.spectrum: Optional[tc.Spectrum] = None
        self._cache: Dict[Path, tuple] = {}   # path -> (SensorData, Spectrum, mtime)
        self._origin: Dict[Path, tc.Recording] = {}  # CSV -> raw recording it was cut from
        self._hidden: set = set()
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(15)
        self._filter_timer.timeout.connect(lambda: self._apply_filter(keep_view=True))

        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(10)
        split.setChildrenCollapsible(False)
        outer.addWidget(split)

        # left: source switch + file list
        left = Panel()
        left.setMinimumWidth(240)
        src_row = QHBoxLayout()
        src_row.setSpacing(6)
        self.src_group = QButtonGroup(self)
        self.src_btns = {}
        for key, text in (("train", "Train"), ("test", "Test"), ("trimmed", "Our trimmed")):
            b = QToolButton()
            b.setObjectName("chip")
            b.setText(text)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.set_source(k))
            self.src_group.addButton(b)
            self.src_btns[key] = b
            src_row.addWidget(b)
        src_row.addStretch(1)
        self.src_btns["train"].setChecked(True)
        left.lay.addLayout(src_row)
        head = QHBoxLayout()
        self.heading = label(self.SOURCES["train"][0], "h1")
        head.addWidget(self.heading)
        head.addStretch(1)
        self.count = label("", "faint")
        head.addWidget(self.count)
        left.lay.addLayout(head)
        self.dir_label = ElidedLabel("", "path")
        left.lay.addWidget(self.dir_label)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter, e.g. APULL or 30DBP…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_list)
        left.lay.addWidget(self.search)
        self.list = QListWidget()
        self.list.setUniformItemSizes(True)
        self.list.setMouseTracking(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setItemDelegate(TwoLineDelegate(self._row))
        self.list.currentItemChanged.connect(self._selected)
        left.lay.addWidget(self.list, 1)
        b = QPushButton("Rescan")
        b.clicked.connect(self.reload)
        left.lay.addWidget(b)
        split.addWidget(left)

        # centre: header, filter bar, plots
        centre = Panel()
        centre.setMinimumWidth(560)
        top = QHBoxLayout()
        self.title = ElidedLabel("", "h1", mode=Qt.ElideRight)
        top.addWidget(self.title, 1)
        ro = label("Read-only", "faint")
        ro.setToolTip("This tab only displays CSVs; filtering is for viewing and is never "
                      "saved.")
        top.addWidget(ro)
        centre.lay.addLayout(top)
        self.info = ElidedLabel("", "faint", mode=Qt.ElideRight)
        centre.lay.addWidget(self.info)
        self.path_label = ElidedLabel("", "path")
        centre.lay.addWidget(self.path_label)
        self.filters = FilterBar(self._filter_changed)
        centre.lay.addWidget(self.filters)
        self.chips = GroupChips(self._toggle)
        centre.lay.addWidget(self.chips)
        self.plots = PlotStack(editable=False, empty_text="Select a CSV on the left to view it.")
        centre.lay.addWidget(self.plots, 1)
        bottom = QHBoxLayout()
        b = QPushButton("Fit all")
        b.clicked.connect(lambda: self.plots.fit_all())
        bottom.addWidget(b)
        bottom.addWidget(spike_toggle(self.plots))
        bottom.addSpacing(8)
        bottom.addWidget(ElidedLabel("Scroll to zoom  ·  drag to pan  ·  hover for values  ·  "
                                     "filters are only for viewing, files are never changed",
                                     "faint", mode=Qt.ElideRight), 1)
        centre.lay.addLayout(bottom)
        split.addWidget(centre)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([300, 1200])

    # -- source / list
    def folder(self) -> Path:
        if self.source == "trimmed":  # follows the watch/phone mode of the Trim tab
            return tc.output_dir(self.win.cfg)
        return tc.split_dir(self.win.cfg, self.source)

    def ensure_loaded(self) -> None:
        self.reload()  # cheap (reads one row per file); also picks up newly saved files

    def set_source(self, source: str) -> None:
        if source == self.source:
            return
        self.source = source
        self.src_btns[source].setChecked(True)
        self.list.setCurrentRow(-1)
        self.raw = None
        self.reload()
        if self.list.currentItem() is None:
            self.plots.show_message("Select a CSV on the left to view it.")
            self.title.setText("")
            self.info.setText("")
            self.path_label.setText("")

    def reload(self) -> None:
        folder = self.folder()
        heading = self.SOURCES[self.source][0]
        if self.source == "trimmed" and self.win.cfg.get("phone_mode"):
            heading += " (phone)"
        self.heading.setText(heading)
        self.dir_label.setText(tc.to_config_path(folder))
        cur = self.list.currentItem()
        prev = cur.data(Qt.UserRole).path if cur is not None else None
        self.files = tc.list_public(folder)
        w = self.win
        self._origin = tc.trimmed_origins([f.path for f in self.files], w.recordings,
                                          w._spans, w.exercises, w.cfg)
        names = self._names()
        self.list.blockSignals(True)
        self.list.clear()
        for f in self.files:
            rec = self._origin.get(f.path)
            who = tc.recorder_of(rec) if rec else ""
            # item text is what the filter box searches: file name, code, exercise name and
            # (for our data) who recorded it
            item = QListWidgetItem(f"{f.path.name} {f.activity} "
                                   f"{names.get(f.activity.upper(), '')} {who}")
            item.setData(Qt.UserRole, f)
            item.setToolTip(self._tooltip(f))
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.count.setText(str(len(self.files)))
        self._filter_list(self.search.text())
        if not self.files:
            what = ("Save some trimmed CSVs in the Trim & label tab first."
                    if self.source == "trimmed" else
                    f"Add CSVs in the Train/test split tab, or set {self.SOURCES[self.source][1]} "
                    "in data_handler_config.json.")
            self.plots.show_message(f"No CSVs found in\n{folder}\n\n{what}")
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole).path == prev:
                self.list.blockSignals(True)
                self.list.setCurrentRow(i)
                self.list.blockSignals(False)
                break

    def _names(self) -> Dict[str, str]:
        return {e.code.upper(): e.name for e in self.win.exercises}

    @staticmethod
    def _fmt(v: Optional[float]) -> str:
        return "?" if v is None else f"{v:g}"

    def _row(self, index):
        f: tc.PublicFile = index.data(Qt.UserRole)
        title = f"{f.activity}  ·  set {self._fmt(f.set_no)}  ·  {self._fmt(f.reps)} reps"
        rec = self._origin.get(f.path)
        when_dt = rec.start_time if rec and rec.start_time else f.recorded
        when = when_dt.strftime("%d %b %Y · %H:%M:%S") if when_dt else f.path.stem
        if rec:
            return title, when, f"by {tc.recorder_of(rec)}", TEXT_2, False
        badge = f"W {self._fmt(f.weight)}" if f.weight is not None else "by ?"
        return title, when, badge, TEXT_3, False

    def _tooltip(self, f: tc.PublicFile) -> str:
        lines = [f.path.name, ""]
        rec = self._origin.get(f.path)
        if rec is None:
            lines.append("Recorded by: unknown (no matching recording in "
                         f"{tc.to_config_path(tc.resolve_path(self.win.cfg['raw_data_dir']))})")
            if f.recorded:
                lines.append(f"Segment starts: {f.recorded:%a %d %b %Y, %H:%M:%S}")
            return "\n".join(lines)
        lines.append(f"Recorded by: {tc.recorder_of(rec)}")
        if rec.start_time:
            lines.append(f"Recorded: {rec.start_time:%a %d %b %Y, %H:%M:%S}")
        lines.append(f"From recording: {rec.name}")
        if rec.start_time and f.recorded:
            offset = (f.recorded - rec.start_time).total_seconds()
            lines.append(f"Segment starts: {f.recorded:%H:%M:%S} ({offset:.0f} s into the "
                         "recording)")
        return "\n".join(lines)

    def _filter_list(self, text: str) -> None:
        text = text.strip().lower()
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setHidden(bool(text) and text not in item.text().lower())

    # -- file selection
    def _selected(self, item, _prev=None) -> None:
        if item is None:
            return
        f: tc.PublicFile = item.data(Qt.UserRole)
        name = self._names().get(f.activity.upper())
        self.title.setText(f"{name} ({f.activity})" if name else f.activity)
        self.path_label.setText(tc.to_config_path(f.path))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            mtime = f.path.stat().st_mtime
            hit = self._cache.get(f.path)
            if hit is None or hit[2] != mtime:   # re-read if the file changed on disk
                if len(self._cache) > 40:
                    self._cache.pop(next(iter(self._cache)))
                data = tc.load_public(f.path)
                self._cache[f.path] = (data, tc.prepare_spectrum(data.values,
                                                                 tc.sample_rate(data.t)), mtime)
            self.raw, self.spectrum, _ = self._cache[f.path]
        except Exception as e:  # noqa: BLE001
            self.raw = self.spectrum = None
            self.plots.show_message(f"Could not read {f.path.name}:\n{e}")
            self.chips.set_groups("", [], set())
            return
        finally:
            QApplication.restoreOverrideCursor()
        t = self.raw.t
        dur = t[-1] - t[0] if len(t) > 1 else 0.0
        enc = f"  ·  activityEncoded {self._fmt(f.encoded)}" if f.encoded is not None else ""
        rec = self._origin.get(f.path)
        who = ""
        if rec is not None:
            who = f"recorded by {tc.recorder_of(rec)}"
            if rec.start_time:
                who += f" on {rec.start_time:%d %b %Y, %H:%M}"
            who += "  ·  "
        self.info.setText(f"{who}weight {self._fmt(f.weight)}  ·  set {self._fmt(f.set_no)}  ·  "
                          f"reps {self._fmt(f.reps)}{enc}  ·  {dur:.1f} s  ·  {len(t):,} rows"
                          f"  ·  {self.spectrum.fs:.0f} Hz")
        self.filters.set_nyquist(self.spectrum.fs / 2)
        self.chips.set_groups("viewer", [g for g, _ in tc.group_columns(self.raw.columns)],
                              self._hidden)
        self._update_spectrum()
        self._apply_filter(keep_view=False)
        self.win.statusBar().showMessage(f"{f.path.name}: {len(t):,} rows · {dur:.1f} s "
                                         "(read-only)")

    def _visible_cols(self) -> List[int]:
        groups = tc.group_columns(self.raw.columns)
        cols = [c for g, cs in groups if g not in self._hidden for c in cs]
        return [self.raw.columns.index(c) for c in cols]

    def _update_spectrum(self) -> None:
        if self.raw is None:
            return
        idx = self._visible_cols()
        if not idx:
            return
        sp = self.spectrum
        mag = np.abs(sp.spec[:, idx]) * 2 / sp.n
        mag[0] = 0  # remove the mean (DC) so the plot shows movement, not offset
        self.filters.set_spectrum(sp.freqs, mag.mean(axis=1))

    # -- filtering
    def _filter_changed(self) -> None:
        self._filter_timer.start()   # coalesce rapid cutoff drags

    def _apply_filter(self, keep_view: bool) -> None:
        if self.raw is None:
            return
        fb = self.filters
        visible = [g for g, _ in tc.group_columns(self.raw.columns) if g not in self._hidden]
        t = self.raw.t
        bounds = (float(t[0]), float(t[-1])) if len(t) else (0.0, 1.0)
        if fb.kind == "none":
            shown, ghost = self.raw, None
        else:
            vals = tc.apply_ideal(self.spectrum, fb.kind, fb.f_lo, fb.f_hi)
            shown = tc.SensorData(self.raw.path, t, self.raw.columns, vals)
            ghost = self.raw if fb.show_original else None
        self.plots.set_data(shown, visible, bounds, bounds, keep_view, ghost=ghost)

    def _toggle(self, group: str, on: bool) -> None:
        (self._hidden.discard if on else self._hidden.add)(group)
        self._update_spectrum()
        self._apply_filter(keep_view=True)


# ------------------------------------------------------------------- train/test split
MIME_PATHS = "application/x-datahandler-paths"


class DropList(QListWidget):
    """File list you can drag from and drop onto (the pool and the train/test bins). A drop
    is passed to on_drop(paths, role) after the drag finishes; the lists are then rebuilt
    from disk, so nothing here moves items itself."""

    def __init__(self, role: str, row_fn, on_drop, on_delete=None,
                 empty_text: str = "") -> None:
        super().__init__()
        self.role = role
        self._on_drop = on_drop
        self._on_delete = on_delete
        self.empty_text = empty_text
        self.setObjectName("pool" if role == "pool" else "bin")
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setDefaultDropAction(Qt.CopyAction)
        self.setUniformItemSizes(True)
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setItemDelegate(TwoLineDelegate(row_fn))

    def selected_paths(self) -> List[Path]:
        return [it.data(Qt.UserRole).path for it in self.selectedItems() if not it.isHidden()]

    # -- drag out
    def mimeTypes(self):  # noqa: N802
        return [MIME_PATHS, "text/uri-list"]

    def mimeData(self, items):  # noqa: N802
        md = QMimeData()
        md.setData(MIME_PATHS, "\n".join(str(it.data(Qt.UserRole).path)
                                         for it in items).encode())
        return md

    def supportedDropActions(self):  # noqa: N802
        return Qt.CopyAction

    # -- drop in (from another list, or .csv files from Finder/Explorer)
    @staticmethod
    def _paths(md) -> List[Path]:
        if md.hasFormat(MIME_PATHS):
            return [Path(p) for p in bytes(md.data(MIME_PATHS)).decode().split("\n") if p]
        if md.hasUrls():
            return [Path(u.toLocalFile()) for u in md.urls()
                    if u.isLocalFile() and u.toLocalFile().lower().endswith(".csv")]
        return []

    def _set_dropping(self, on: bool) -> None:
        self.setProperty("dropping", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if e.source() is not self and self._paths(e.mimeData()):
            e.setDropAction(Qt.CopyAction)
            e.accept()
            self._set_dropping(True)
        else:
            e.ignore()

    def dragMoveEvent(self, e) -> None:  # noqa: N802
        if e.source() is not self and self._paths(e.mimeData()):
            e.setDropAction(Qt.CopyAction)
            e.accept()
        else:
            e.ignore()

    def dragLeaveEvent(self, e) -> None:  # noqa: N802
        self._set_dropping(False)
        e.accept()

    def dropEvent(self, e) -> None:  # noqa: N802
        self._set_dropping(False)
        paths = self._paths(e.mimeData())
        # Copy (never Move) so Qt doesn't delete rows from the source list itself.
        e.setDropAction(Qt.CopyAction)
        e.accept()
        if paths:   # after the drag returns, so the source list isn't rebuilt mid-drag
            QTimer.singleShot(0, lambda: self._on_drop(paths, self.role))

    def keyPressEvent(self, e) -> None:  # noqa: N802
        if self._on_delete and e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            paths = self.selected_paths()
            if paths:
                self._on_delete(paths)
            return
        super().keyPressEvent(e)

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        if self.empty_text and not any(not self.item(i).isHidden()
                                       for i in range(self.count())):
            p = QPainter(self.viewport())
            p.setPen(QColor(TEXT_3))
            p.drawText(self.viewport().rect().adjusted(16, 16, -16, -16),
                       int(Qt.AlignCenter | Qt.TextWordWrap), self.empty_text)


class SplitTab(QWidget):
    """Build the train/test split by hand: drag CSVs from our trimmed data (output_dir) or the
    public dataset (public_data_dir) into the Train / Test bins, which are the train/ and test/
    folders the models read. Bins hold copies, so the source folders are never changed. A
    file can only be in one bin at a time."""

    BINS = {"train": ("Train", "train_dir"),
            "test": ("Test", "test_dir")}

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        self.pool: List[tc.PoolFile] = []
        self.bins: Dict[str, List[tc.PoolFile]] = {"train": [], "test": []}
        self._where: Dict[str, str] = {}      # file name -> bin it's in
        self._who_col: Dict[str, str] = {}
        self.source = "all"                   # pool source filter: all / trimmed / public
        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(lambda _p: self._reload_timer.start())
        self._reload_timer = QTimer(self)
        self._reload_timer.setSingleShot(True)
        self._reload_timer.setInterval(250)
        self._reload_timer.timeout.connect(self.reload)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(10)
        split.setChildrenCollapsible(False)
        outer.addWidget(split, 1)

        # left: every available CSV
        left = Panel()
        left.setMinimumWidth(380)
        head = QHBoxLayout()
        head.addWidget(label("Available data", "h1"))
        head.addStretch(1)
        self.pool_count = label("", "faint")
        head.addWidget(self.pool_count)
        left.lay.addLayout(head)
        self.pool_path = ElidedLabel("", "path")
        left.lay.addWidget(self.pool_path)
        src_row = QHBoxLayout()
        src_row.setSpacing(6)
        grp = QButtonGroup(self)
        self.src_btns = {}
        for key, text, tip in (("all", "All", "Our trimmed CSVs and the public CSVs"),
                               ("trimmed", "Ours", "Trimmed CSVs we recorded (output_dir)"),
                               ("public", "Public", "The public dataset (public_data_dir)")):
            b = QToolButton()
            b.setObjectName("chip")
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self._set_source(k))
            grp.addButton(b)
            self.src_btns[key] = b
            src_row.addWidget(b)
        self.src_btns["all"].setChecked(True)
        src_row.addStretch(1)
        self.hide_binned = QCheckBox("Hide files in a bin")
        self.hide_binned.setToolTip("Only list files that aren't in Train or Test yet")
        self.hide_binned.toggled.connect(lambda _: self._apply_filters())
        src_row.addWidget(self.hide_binned)
        left.lay.addLayout(src_row)
        filt = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter: code, name, MM, KL, Public, date (24 Nov)…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _: self._apply_filters())
        filt.addWidget(self.search, 3)
        self.ex_filter = QComboBox()
        self.ex_filter.setMinimumWidth(150)
        self.ex_filter.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.ex_filter.currentIndexChanged.connect(lambda _: self._apply_filters())
        filt.addWidget(self.ex_filter, 2)
        left.lay.addLayout(filt)
        self.pool_list = DropList("pool", lambda i: self._row(i, in_pool=True), self._drop,
                                  empty_text="No CSVs match the filters.")
        self.pool_list.setToolTip("")
        left.lay.addWidget(self.pool_list, 1)
        btns = QHBoxLayout()
        for key in ("train", "test"):
            b = QPushButton(f"Add selected to {self.BINS[key][0]}  →")
            b.clicked.connect(lambda _=False, k=key: self._place(
                self.pool_list.selected_paths(), k))
            btns.addWidget(b)
        left.lay.addLayout(btns)
        left.lay.addWidget(label("Drag files into a bin (⇧/⌘-click to pick several). Drag a "
                                 "file back here, or press Delete in a bin, to take it out.",
                                 "faint", wrap=True))
        split.addWidget(left)

        # right: the two bins
        self.bin_lists: Dict[str, DropList] = {}
        self.bin_counts: Dict[str, QLabel] = {}
        self.bin_paths: Dict[str, ElidedLabel] = {}
        self.bin_summaries: Dict[str, QLabel] = {}
        for key in ("train", "test"):
            split.addWidget(self._bin_panel(key))
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 1)
        split.setSizes([560, 460, 460])

        self.check = label("", "fmt_idle", wrap=True)
        self.check.setTextFormat(Qt.RichText)
        outer.addWidget(self.check)

    def _bin_panel(self, key: str) -> QWidget:
        title = self.BINS[key][0]
        p = Panel()
        p.setMinimumWidth(300)
        head = QHBoxLayout()
        head.addWidget(label(title, "h1"))
        head.addStretch(1)
        self.bin_counts[key] = label("", "faint")
        head.addWidget(self.bin_counts[key])
        p.lay.addLayout(head)
        self.bin_paths[key] = ElidedLabel("", "path")
        p.lay.addWidget(self.bin_paths[key])
        summary = label("", "muted", wrap=True)
        summary.setTextFormat(Qt.RichText)
        summary.setStyleSheet("font-size: 12px;")
        self.bin_summaries[key] = summary
        p.lay.addWidget(summary)
        lst = DropList(key, lambda i: self._row(i, in_pool=False), self._drop,
                       on_delete=self._remove,
                       empty_text=f"Drag CSVs here to use them for {title.lower()}ing.")
        self.bin_lists[key] = lst
        p.lay.addWidget(lst, 1)
        row = QHBoxLayout()
        b = QPushButton("Remove selected")
        b.clicked.connect(lambda: self._remove(lst.selected_paths()))
        row.addWidget(b)
        b = QPushButton("Clear…")
        b.clicked.connect(lambda: self._clear(key))
        row.addWidget(b)
        row.addStretch(1)
        b = QPushButton("Open folder")
        b.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self.bin_dir(key)))))
        row.addWidget(b)
        p.lay.addLayout(row)
        return p

    # -- data
    def bin_dir(self, key: str) -> Path:
        return tc.split_dir(self.win.cfg, key)

    def ensure_loaded(self) -> None:
        self.reload()

    def reload(self) -> None:
        w = self.win
        for key in self.BINS:
            self.bin_dir(key).mkdir(parents=True, exist_ok=True)
        self.pool = tc.pool_files(w.cfg, w.recordings, w._spans, w.exercises)
        self.pool_path.setText(f"{tc.to_config_path(tc.resolve_path(w.cfg['output_dir']))}/  +  "
                               f"{tc.to_config_path(tc.public_dir(w.cfg))}/")
        for key in self.BINS:
            self.bins[key] = tc.bin_files(self.bin_dir(key), self.pool, w.recordings,
                                          w._spans, w.exercises, w.cfg)
            self.bin_paths[key].setText(tc.to_config_path(self.bin_dir(key)) + "/")
        self._where = {f.name: key for key in self.BINS for f in self.bins[key]}
        everyone = self.pool + [f for key in self.BINS for f in self.bins[key]]
        recorders = sorted({f.who for f in everyone} - {"?", "Public"})
        self._who_col = {who: SERIES[i % len(SERIES)] for i, who in enumerate(recorders)}
        self._who_col.update({"Public": TEXT_3, "?": WARN})
        self._fill(self.pool_list, self.pool)
        for key in self.BINS:
            self._fill(self.bin_lists[key], self.bins[key])
        self._fill_exercise_filter()
        self._apply_filters()
        self._update_summaries()
        self._watch()

    def _watch(self) -> None:
        cfg = self.win.cfg
        dirs = {str(tc.resolve_path(cfg["output_dir"])), str(tc.public_dir(cfg))}
        dirs |= {str(self.bin_dir(k)) for k in self.BINS}
        dirs = {d for d in dirs if Path(d).is_dir()}
        current = set(self._watcher.directories())
        if current - dirs:
            self._watcher.removePaths(list(current - dirs))
        if dirs - current:
            self._watcher.addPaths(list(dirs - current))

    def _names(self) -> Dict[str, str]:
        return {e.code.upper(): e.name for e in self.win.exercises}

    def _fill(self, lst: DropList, files: List[tc.PoolFile]) -> None:
        selected = set(lst.selected_paths())
        scroll = lst.verticalScrollBar().value()
        names = self._names()
        lst.blockSignals(True)
        lst.clear()
        for f in sorted(files, key=lambda f: (f.info.activity.upper(),
                                              f.when or datetime.min, f.name)):
            when = f"{f.when:%d %b %Y %Y-%m-%d}" if f.when else ""
            # item text is what the filter box searches
            item = QListWidgetItem(f"{f.name} {f.info.activity} "
                                   f"{names.get(f.info.activity.upper(), '')} {f.who} "
                                   f"{f.source} {when}")
            item.setData(Qt.UserRole, f)
            item.setToolTip(self._tooltip(f))
            lst.addItem(item)
            item.setSelected(f.path in selected)
        lst.blockSignals(False)
        lst.verticalScrollBar().setValue(scroll)

    def _fill_exercise_filter(self) -> None:
        current = self.ex_filter.currentData()
        names = self._names()
        counts: Dict[str, int] = {}
        for f in self.pool:
            counts[f.info.activity] = counts.get(f.info.activity, 0) + 1
        self.ex_filter.blockSignals(True)
        self.ex_filter.clear()
        self.ex_filter.addItem("All exercises", None)
        for code in sorted(counts, key=str.upper):
            name = names.get(code.upper())
            self.ex_filter.addItem(f"{code} · {name} ({counts[code]})" if name
                                   else f"{code} ({counts[code]})", code)
        i = self.ex_filter.findData(current) if current else 0
        self.ex_filter.setCurrentIndex(max(i, 0))
        self.ex_filter.blockSignals(False)

    def _set_source(self, source: str) -> None:
        self.source = source
        self._apply_filters()

    def _apply_filters(self) -> None:
        text = self.search.text().strip().lower()
        code = self.ex_filter.currentData()
        hide_binned = self.hide_binned.isChecked()
        shown = 0
        for i in range(self.pool_list.count()):
            item = self.pool_list.item(i)
            f: tc.PoolFile = item.data(Qt.UserRole)
            hide = ((self.source != "all" and f.source != self.source)
                    or (code is not None and f.info.activity != code)
                    or (hide_binned and f.name in self._where)
                    or (bool(text) and text not in item.text().lower()))
            item.setHidden(hide)
            shown += not hide
        total = len(self.pool)
        self.pool_count.setText(f"{shown} of {total}" if shown != total else str(total))
        self.pool_list.viewport().update()

    # -- rows
    def _row(self, index, in_pool: bool):
        f: tc.PoolFile = index.data(Qt.UserRole)
        info = f.info
        name = self._names().get(info.activity.upper(), "")
        title = f"{info.activity}  ·  {name}" if name else info.activity
        bits = [f"{f.when:%d %b %Y · %H:%M}" if f.when else "date unknown"]
        if info.set_no is not None:
            bits.append(f"set {info.set_no:g}")
        bits.append(f"{info.reps:g} reps" if info.reps is not None else "? reps")
        if info.weight is not None:
            bits.append(f"W {info.weight:g}")
        badge = "by ?" if f.who == "?" else f.who
        col = self._who_col.get(f.who, TEXT_2)
        dim = False
        if in_pool and f.name in self._where:
            badge += f"  ·  in {self._where[f.name]}"
            dim = True
        return title, "  ·  ".join(bits), badge, col, dim

    def _tooltip(self, f: tc.PoolFile) -> str:
        names = self._names()
        src = {"trimmed": "Our trimmed data (a copy is in the trimmed folder)",
               "public": "Public dataset (a copy is in the public data folder)",
               "dataset": "Dataset only (no copy in the trimmed or public folder)"}[f.source]
        lines = [f.name, "",
                 f"Exercise: {names.get(f.info.activity.upper(), '?')} ({f.info.activity})",
                 f"Recorded by: {f.who if f.who not in ('?',) else 'unknown'}",
                 f"Recorded: {f.when:%a %d %b %Y, %H:%M:%S}" if f.when else "Recorded: unknown",
                 f"Source: {src}"]
        if f.name in self._where:
            lines.append(f"In bin: {self._where[f.name]}")
        return "\n".join(lines)

    # -- summaries
    @staticmethod
    def _counts(values) -> str:
        c: Dict[str, int] = {}
        for v in values:
            c[v] = c.get(v, 0) + 1
        return "  ·  ".join(f"{html.escape(k)} ×{n}"
                            for k, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))

    def _update_summaries(self) -> None:
        for key in self.BINS:
            files = self.bins[key]
            self.bin_counts[key].setText(f"{len(files)} file{'s' * (len(files) != 1)}")
            if not files:
                self.bin_summaries[key].setText(f"<span style='color:{TEXT_3}'>Empty</span>")
                continue
            dates = sorted({f.when.date() for f in files if f.when})
            day_counts = self._counts(f"{f.when:%d %b %y}" if f.when else "?"
                                      for f in sorted(files, key=lambda f: f.when or datetime.min))
            b = f"<span style='color:{TEXT_3}'>"
            self.bin_summaries[key].setText(
                f"{b}Exercises</span>&nbsp; {self._counts(f.info.activity for f in files)}<br>"
                f"{b}Recorded by</span>&nbsp; {self._counts(f.who for f in files)}<br>"
                f"{b}Dates ({len(dates)})</span>&nbsp; {day_counts}")
        train = {f.info.activity for f in self.bins["train"]}
        test = {f.info.activity for f in self.bins["test"]}
        hint = (f"The models train on <code>{html.escape(tc.to_config_path(self.bin_dir('train')))}/</code> "
                f"and test on <code>{html.escape(tc.to_config_path(self.bin_dir('test')))}/</code> "
                "(<code>data_dirs</code> / <code>test_groups</code> in knn-configs/data_split.json).")
        problems = []
        if test - train:
            problems.append("In Test but not in Train (the model can't learn these): "
                            + ", ".join(sorted(test - train)))
        if train and test and train - test:
            problems.append("In Train but not tested: " + ", ".join(sorted(train - test)))
        if problems:
            obj, text = "fmt_warn", "⚠ " + "<br>⚠ ".join(map(html.escape, problems))
        elif not (train and test):
            obj, text = "fmt_idle", ("Both bins are empty." if not (train or test)
                                     else f"{'Test' if train else 'Train'} is empty.")
        else:
            obj, text = "fmt_ok", (f"✓ {len(self.bins['train'])} train / "
                                   f"{len(self.bins['test'])} test files, every exercise "
                                   "in Test is also in Train.")
        self.check.setObjectName(obj)
        self.check.style().unpolish(self.check)
        self.check.style().polish(self.check)
        self.check.setText(f"{text}<br><span style='color:{TEXT_3}'>{hint}</span>")

    # -- actions
    def _drop(self, paths: List[Path], role: str) -> None:
        if role == "pool":
            self._remove(paths)
        else:
            self._place(paths, role)

    def _place(self, paths: List[Path], key: str) -> None:
        if not paths:
            self.win.statusBar().showMessage("Select some files first.", 4000)
            return
        other = "test" if key == "train" else "train"
        n, problems = tc.place_in_bin(paths, self.bin_dir(key), self.bin_dir(other))
        self.reload()
        self._report(f"Put {n} file{'s' * (n != 1)} in {self.BINS[key][0]} "
                     f"({tc.to_config_path(self.bin_dir(key))})", problems)

    def _remove(self, paths: List[Path]) -> None:
        if not paths:
            self.win.statusBar().showMessage("Select some files first.", 4000)
            return
        n, problems = tc.remove_from_bin(paths, [self.bin_dir(k) for k in self.BINS],
                                         {f.name for f in self.pool})
        self.reload()
        self._report(f"Took {n} file{'s' * (n != 1)} out of the bins", problems)

    def _clear(self, key: str) -> None:
        files = self.bins[key]
        if not files:
            return
        title = self.BINS[key][0]
        ok = QMessageBox.question(
            self, f"Clear {title}",
            f"Take all {len(files)} files out of {tc.to_config_path(self.bin_dir(key))}?\n\n"
            "This removes them from the dataset the models use. Files with a copy in the "
            "trimmed or public data folder are deleted from the bin; files that exist only in "
            "the bin are moved to the Trash.")
        if ok == QMessageBox.Yes:
            self._remove([f.path for f in files])

    def _report(self, msg: str, problems: List[str]) -> None:
        self.win.statusBar().showMessage(msg, 6000)
        if problems:
            QMessageBox.warning(self, "Some files weren't changed", "\n".join(problems[:20]))


# ---------------------------------------------------------------------- main window
class SortItem(QTableWidgetItem):
    """Table cell that sorts by a number (Qt.UserRole + 1) instead of its text."""

    def __lt__(self, other) -> bool:  # noqa: D105
        a, b = self.data(Qt.UserRole + 1), other.data(Qt.UserRole + 1)
        if a is None or b is None:
            return super().__lt__(other)
        return a < b


class MinutesBar(QStyledItemDelegate):
    """Paints the 'Minutes of data' cell as two bars, public (blue) over ours (orange), on
    a scale shared by every row, with the numbers on the right."""

    def __init__(self, scale_fn) -> None:
        super().__init__()
        self.scale_fn = scale_fn

    def paint(self, p: QPainter, option, index) -> None:
        vals = index.data(Qt.UserRole)
        if not vals:
            return super().paint(p, option, index)
        pub, ours = vals
        if option.state & QStyle.State_Selected:
            p.fillRect(option.rect, QColor("#23446e"))
        r = option.rect.adjusted(8, 6, -8, -6)
        text_w = 78
        bar_w = max(r.width() - text_w - 8, 10)
        scale = max(self.scale_fn(), 1e-9)
        h = max((r.height() - 2) // 2, 3)
        p.save()
        p.setPen(Qt.NoPen)
        for i, (v, col) in enumerate(((pub, SERIES[0]), (ours, SERIES[1]))):
            y = r.top() + i * (h + 2)
            p.setBrush(QColor(RAISED))
            p.drawRoundedRect(QRect(r.left(), y, bar_w, h), 2, 2)
            if v > 0:
                p.setBrush(QColor(col))
                p.drawRoundedRect(QRect(r.left(), y, max(int(bar_w * v / scale), 2), h), 2, 2)
        p.setPen(QColor(TEXT_2))
        p.drawText(QRect(r.right() - text_w, option.rect.top(), text_w, option.rect.height()),
                   Qt.AlignRight | Qt.AlignVCenter, f"{pub:.1f} / {ours:.1f}")
        p.restore()


class CoverageTab(QWidget):
    """How much data there is per exercise in the public dataset vs what we recorded, and
    what is already in train/ and test/, to help decide which exercises to add. Read-only."""

    COLS = ["Code", "Exercise", "Status", "Public\nfiles", "Public\nreps",
            "Minutes of data\npublic / ours", "Our\nrecordings", "Our\nCSVs",
            "Train\npub/ours", "Test\npub/ours"]
    STATUS_COL = {"training": SUCCESS, "candidate": ACCENT, "ours only": WARN,
                  "no data": TEXT_3, "unlabelled": TEXT_3}
    FILTERS = (("all", "All"), ("candidate", "Candidates"), ("training", "Training"),
               ("ours only", "Ours only"))

    def __init__(self, win: "MainWindow") -> None:
        super().__init__()
        self.win = win
        self.rows: List[tc.Coverage] = []
        self.status_filter = "all"
        self._max_min = 1.0

        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(10)
        split.setChildrenCollapsible(False)
        outer.addWidget(split)

        main = Panel()
        head = QHBoxLayout()
        head.addWidget(label("Exercise coverage", "h1"))
        head.addStretch(1)
        self.count = label("", "faint")
        head.addWidget(self.count)
        main.lay.addLayout(head)
        self.sources = label("", "faint", wrap=True)
        self.sources.setTextFormat(Qt.RichText)
        main.lay.addWidget(self.sources)

        ctl = QHBoxLayout()
        ctl.setSpacing(6)
        group = QButtonGroup(self)
        for key, text in self.FILTERS:
            b = QToolButton()
            b.setObjectName("chip")
            b.setText(text)
            b.setCheckable(True)
            b.setChecked(key == "all")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self._set_filter(k))
            group.addButton(b)
            ctl.addWidget(b)
        ctl.addSpacing(10)
        self.known_only = QCheckBox("Only exercises in exercises.json")
        self.known_only.setToolTip("Hide public codes that aren't in exercises.json yet")
        self.known_only.toggled.connect(lambda _: self._apply_filters())
        ctl.addWidget(self.known_only)
        ctl.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter by code or name…")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(260)
        self.search.textChanged.connect(lambda _: self._apply_filters())
        ctl.addWidget(self.search)
        b = QPushButton("Rescan")
        b.clicked.connect(self.reload)
        ctl.addWidget(b)
        main.lay.addLayout(ctl)

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setDefaultSectionSize(30)
        hh = self.table.horizontalHeader()
        # fixed widths: ResizeToContents leaves room for a sort arrow in every column
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setStretchLastSection(False)
        hh.setMinimumSectionSize(56)
        for col, width in {0: 84, 2: 96, 3: 74, 4: 78, 5: 176, 6: 90, 7: 66,
                           8: 84, 9: 84}.items():
            self.table.setColumnWidth(col, width)
        hh.setSortIndicatorShown(True)
        hh.setSortIndicator(2, Qt.AscendingOrder)  # by status: training, candidates, ...
        self.table.setItemDelegateForColumn(5, MinutesBar(lambda: self._max_min))
        self.table.itemSelectionChanged.connect(self._show_details)
        tips = {3: "CSVs in the public dataset folder",
                4: "Total reps in the public CSVs ('+?' = some files have no rep count)",
                5: "Minutes of labelled data: public (blue) and our trimmed CSVs (orange)",
                6: "Raw SensorLogger recordings, matched by folder name",
                7: "Our trimmed CSVs (output_dir)",
                8: "Files in train/: from the public dataset / from our data",
                9: "Files in test/: from the public dataset / from our data"}
        for col, tip in tips.items():
            self.table.horizontalHeaderItem(col).setToolTip(tip)
        main.lay.addWidget(self.table, 1)
        legend = QHBoxLayout()
        for text, col in (("■ public", SERIES[0]), ("■ ours", SERIES[1])):
            lab = label(text, "faint")
            lab.setStyleSheet(f"color: {col};")
            legend.addWidget(lab)
        legend.addSpacing(8)
        legend.addWidget(ElidedLabel(
            "Status: training = already in train/  ·  candidate = public data exists, not "
            "trained on yet  ·  ours only = no public data  ·  click a column to sort",
            "faint", mode=Qt.ElideRight), 1)
        main.lay.addLayout(legend)
        split.addWidget(main)

        side = Panel()
        side.setMinimumWidth(280)
        side.lay.addWidget(section("Details"))
        self.details = label("Select an exercise to see its details.", "muted", wrap=True)
        self.details.setTextFormat(Qt.RichText)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.details.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.details)
        side.lay.addWidget(scroll, 1)
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([1200, 280])

    def ensure_loaded(self) -> None:
        self.reload()  # ~0.3 s the first time (counts rows), then cached

    def reload(self) -> None:
        w = self.win
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.rows = tc.exercise_coverage(w.cfg, w.exercises, w.recordings)
        finally:
            QApplication.restoreOverrideCursor()
        cfg = w.cfg
        paths = [("public", tc.public_dir(cfg)),
                 ("our recordings", tc.resolve_path(cfg["raw_data_dir"])),
                 ("our CSVs", tc.resolve_path(cfg["output_dir"])),
                 ("train", tc.split_dir(cfg, "train")), ("test", tc.split_dir(cfg, "test"))]
        self.sources.setText("  ·  ".join(
            f"{name}: <code>{html.escape(tc.to_config_path(p))}/</code>"
            + ("" if p.is_dir() else f" <span style='color:{WARN}'>(missing)</span>")
            for name, p in paths))
        self._max_min = max([max(c.public_seconds, c.our_seconds) / 60 for c in self.rows]
                            + [1.0])
        selected = self._selected_code()
        sort_col = self.table.horizontalHeader().sortIndicatorSection()
        sort_order = self.table.horizontalHeader().sortIndicatorOrder()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.rows))
        for r, c in enumerate(self.rows):
            self._fill_row(r, c)
        self.table.setSortingEnabled(True)
        if 0 <= sort_col < len(self.COLS):
            self.table.sortItems(sort_col, sort_order)
        self._apply_filters()
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).data(Qt.UserRole) == selected:
                self.table.selectRow(r)
                break
        self._show_details()

    @staticmethod
    def _reps(total: float, unknown: int, files: int) -> str:
        if not files:
            return "–"
        if unknown and not total:
            return "?"
        return f"{total:g}" + ("+?" if unknown else "")

    def _fill_row(self, r: int, c: tc.Coverage) -> None:
        order = {"training": 0, "candidate": 1, "ours only": 2, "no data": 3, "unlabelled": 4}
        name = c.name or ("(couldn't guess exercise)" if c.code == tc.UNRECOGNISED
                          else "not in exercises.json")
        cells = [
            (c.code, c.code),
            (name, name.lower()),
            (c.status, order[c.status]),
            (str(c.public_files) if c.public_files else "–", c.public_files),
            (self._reps(c.public_reps, c.public_unknown_reps, c.public_files), c.public_reps),
            ("", (c.public_seconds + c.our_seconds) / 60),
            (str(len(c.our_recordings)) if c.our_recordings else "–", len(c.our_recordings)),
            (str(c.our_trimmed) if c.our_trimmed else "–", c.our_trimmed),
            (f"{c.train_public} / {c.train_ours}" if c.in_train else "–", c.in_train),
            (f"{c.test_public} / {c.test_ours}" if c.in_test else "–", c.in_test),
        ]
        for col, (text, key) in enumerate(cells):
            it = SortItem(text)
            it.setData(Qt.UserRole + 1, key)
            if col >= 3:
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if text == "–":
                it.setForeground(QColor(TEXT_3))
            self.table.setItem(r, col, it)
        code_item = self.table.item(r, 0)
        code_item.setData(Qt.UserRole, c.code)
        bold = code_item.font()
        bold.setBold(True)
        code_item.setFont(bold)
        if not c.name:
            self.table.item(r, 1).setForeground(QColor(TEXT_3))
        self.table.item(r, 2).setForeground(QColor(self.STATUS_COL[c.status]))
        self.table.item(r, 5).setData(Qt.UserRole, (c.public_seconds / 60, c.our_seconds / 60))
        self.table.item(r, 5).setToolTip(f"Public: {c.public_seconds / 60:.1f} min\n"
                                         f"Ours: {c.our_seconds / 60:.1f} min")

    def _set_filter(self, key: str) -> None:
        self.status_filter = key
        self._apply_filters()

    def _apply_filters(self) -> None:
        text = self.search.text().strip().lower()
        by_code = {c.code: c for c in self.rows}
        shown = 0
        for r in range(self.table.rowCount()):
            c = by_code.get(self.table.item(r, 0).data(Qt.UserRole))
            hide = (c is None
                    or (self.status_filter != "all" and c.status != self.status_filter)
                    or (self.known_only.isChecked() and not c.name)
                    or (bool(text) and text not in f"{c.code} {c.name}".lower()))
            self.table.setRowHidden(r, hide)
            shown += not hide
        n = len(self.rows)
        self.count.setText(f"{shown} of {n} exercises" if shown != n else f"{n} exercises")

    def _selected_code(self) -> Optional[str]:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        return self.table.item(rows[0].row(), 0).data(Qt.UserRole)

    def _show_details(self) -> None:
        code = self._selected_code()
        c = next((c for c in self.rows if c.code == code), None)
        if c is None:
            self.details.setText("Select an exercise to see its details.")
            return
        esc = html.escape
        dim = f"<span style='color:{TEXT_3}'>"
        title = ("Unlabelled recordings" if c.code == tc.UNRECOGNISED
                 else c.name or c.code)
        out = [f"<b style='font-size:15px'>{esc(title)}</b><br>"
               f"{dim}{esc(c.code)}"
               + (f" · activityEncoded {c.encoded}" if c.encoded is not None else "")
               + "</span><br>"
               f"<span style='color:{self.STATUS_COL[c.status]}'>{esc(c.status)}</span>"]

        def block(title: str, lines: List[str]) -> None:
            out.append(f"<br><br>{dim}{title.upper()}</span><br>" + "<br>".join(lines))

        block("Public dataset", [
            f"{c.public_files} files · {self._reps(c.public_reps, c.public_unknown_reps, c.public_files)} reps"
            f" · {c.public_seconds / 60:.1f} min"] if c.public_files else ["none"])
        ours = []
        if c.our_trimmed:
            ours.append(f"{c.our_trimmed} trimmed CSVs · "
                        f"{self._reps(c.our_reps, c.our_unknown_reps, c.our_trimmed)} reps · "
                        f"{c.our_seconds / 60:.1f} min")
        if c.our_recordings:
            who = ", ".join(f"{k} ×{n}" for k, n in sorted(c.recorded_by.items(),
                                                           key=lambda kv: -kv[1]))
            ours.append(f"{len(c.our_recordings)} raw recordings (by {esc(who)}):")
            ours += [f"&nbsp;&nbsp;• <code>{esc(n)}</code>" for n in c.our_recordings]
        block("Our data", ours or ["none"])
        block("In the split", [f"train: {c.train_public} public + {c.train_ours} ours",
                               f"test: {c.test_public} public + {c.test_ours} ours"])

        tips = []
        if c.code == tc.UNRECOGNISED:
            tips.append("These recordings' folder names don't match any code or alias. Add the "
                        "token (e.g. DEAD) to an exercise's <code>aliases</code> in "
                        "aux_tooling/exercises.json, then Reload list on the Trim tab.")
        elif not c.name:
            enc = c.encoded if c.encoded is not None else "?"
            tips.append("Not in exercises.json, so it can't be picked when trimming our "
                        "recordings. To add it, put this in aux_tooling/exercises.json "
                        "(fill in the name):<br><code>{\"name\": \"…\", \"code\": "
                        f"\"{esc(c.code)}\", \"encoded\": {enc}, \"aliases\": []}}</code>")
        if c.status == "candidate":
            tips.append(f"To train on it, add its public CSVs from "
                        f"<code>{esc(tc.to_config_path(tc.public_dir(self.win.cfg)))}/</code> "
                        "(and our trimmed ones) to train/ and test/ in the Train/test split "
                        "tab or Finder.")
        if c.public_files and c.in_train and not c.in_test:
            tips.append("In train but not in test, so it isn't being evaluated.")
        if c.in_test and not c.in_train:
            tips.append("In test but not in train: the models can't learn it.")
        if tips:
            block("Notes", tips)
        self.details.setText("".join(out))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Data Handler")
        self.cfg = tc.load_config()
        self.exercises: List[tc.Exercise] = []
        self.recordings: List[tc.Recording] = []
        self.rec: Optional[tc.Recording] = None
        self.sensor: Optional[tc.SensorData] = None
        self._cache: Dict[Path, tc.SensorData] = {}
        self._form_state: Dict[str, dict] = {}   # per-recording edits this session
        # recording name -> CSVs in the output folder that came from it (read from titles)
        self._exports: Dict[str, List[Path]] = {}
        self._spans: Dict[str, tuple] = {}       # recording name -> (start, end) wall clock
        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(lambda _p: self._rescan_timer.start())
        self._rescan_timer = QTimer(self)
        self._rescan_timer.setSingleShot(True)
        self._rescan_timer.setInterval(250)
        self._rescan_timer.timeout.connect(self.rescan_saved)
        self._hidden_groups: Dict[str, set] = {}  # sensor stem -> hidden group names
        self._updating = False
        self.export_data: Optional[tc.SensorData] = None
        self.export_src: Optional[Path] = None
        self._has_source: Dict[str, bool] = {}
        # Coalesce side-panel refreshes: a trim drag fires ~60 region changes a second,
        # but the file name / format check only needs to catch up once per frame.
        self._panel_timer = QTimer(self)
        self._panel_timer.setSingleShot(True)
        self._panel_timer.setInterval(40)
        self._panel_timer.timeout.connect(self._refresh_export_panel)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.setCentralWidget(self.tabs)
        root = QWidget()
        root.setObjectName("root")
        self.tabs.addTab(root, "Trim && label")
        self.data_tab = DataTab(self)
        self.data_tab.setObjectName("root")
        self.tabs.addTab(self.data_tab, "Viewer (read-only)")
        self.split_tab = SplitTab(self)
        self.split_tab.setObjectName("root")
        self.tabs.addTab(self.split_tab, "Train/test split")
        self.coverage_tab = CoverageTab(self)
        self.coverage_tab.setObjectName("root")
        self.tabs.addTab(self.coverage_tab, "Exercise coverage")
        # Re-read a tab's folders whenever it's opened (picks up newly saved files).
        self.tabs.currentChanged.connect(
            lambda i: getattr(self.tabs.widget(i), "ensure_loaded", lambda: None)())
        outer = QHBoxLayout(root)
        outer.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_center())
        splitter.addWidget(self._build_right())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([270, 900, 330])

        save_act = QAction(self)
        save_act.setShortcut(QKeySequence.Save)
        save_act.triggered.connect(self.save)
        self.addAction(save_act)

        self.reload_exercises()
        self.reload_recordings()
        self.statusBar().showMessage("Ready")

    # ------------------------------------------------------------------ layout
    def _build_left(self) -> QWidget:
        panel = Panel()
        panel.setMinimumWidth(220)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_row.addWidget(label("Source", "muted"))
        self.mode_group = QButtonGroup(self)
        self.mode_btns = {}
        for phone, text, tip in (
                (False, "Watch", "Export the Apple Watch WristMotion stream."),
                (True, "Phone on wrist",
                 "Export the phone's motion sensors (Gyroscope, Gravity, Accelerometer, "
                 "Orientation) merged into the same wristMotion_* columns and units as the "
                 "watch, for recordings where the phone was strapped to the wrist. Saved to "
                 "phone_output_dir so they don't mix with the watch CSVs.")):
            b = QToolButton()
            b.setObjectName("chip")
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, on=phone: self._set_phone_mode(on))
            self.mode_group.addButton(b)
            self.mode_btns[phone] = b
            mode_row.addWidget(b)
        mode_row.addStretch(1)
        self.mode_btns[self._phone_mode()].setChecked(True)
        panel.lay.addLayout(mode_row)
        head = QHBoxLayout()
        head.addWidget(label("Recordings", "h1"))
        head.addStretch(1)
        self.rec_count = label("", "faint")
        head.addWidget(self.rec_count)
        panel.lay.addLayout(head)
        self.raw_dir_label = ElidedLabel("", "path")
        panel.lay.addWidget(self.raw_dir_label)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_list)
        panel.lay.addWidget(self.search)
        self.rec_list = QListWidget()
        self.rec_list.setUniformItemSizes(True)
        self.rec_list.setMouseTracking(True)
        self.rec_list.setItemDelegate(TwoLineDelegate(self._recording_row))
        self.rec_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.rec_list.currentItemChanged.connect(self._recording_selected)
        panel.lay.addWidget(self.rec_list, 1)
        row = QHBoxLayout()
        b = QPushButton("Change folder…")
        b.clicked.connect(self._choose_raw_dir)
        row.addWidget(b)
        b = QPushButton("Rescan")
        b.clicked.connect(self.reload_recordings)
        row.addWidget(b)
        panel.lay.addLayout(row)
        return panel

    def _build_center(self) -> QWidget:
        panel = Panel()
        panel.setMinimumWidth(460)
        top = QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(label("Sensor", "muted"))
        self.sensor_combo = QComboBox()
        self.sensor_combo.setMinimumWidth(220)
        self.sensor_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.sensor_combo.currentIndexChanged.connect(self._sensor_selected)
        top.addWidget(self.sensor_combo)
        top.addSpacing(6)
        self.info_label = ElidedLabel("", "faint", mode=Qt.ElideRight)
        self.info_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(self.info_label, 1)
        panel.lay.addLayout(top)

        self.viewing_label = ElidedLabel("", "path")
        panel.lay.addWidget(self.viewing_label)

        self.chips = GroupChips(self._toggle_group)
        panel.lay.addWidget(self.chips)

        self.plots = PlotStack(self._region_from_plot)
        panel.lay.addWidget(self.plots, 1)

        bottom = QHBoxLayout()
        for text, fn in [("Fit all", lambda: self.plots.fit_all()),
                         ("Zoom to selection", lambda: self.plots.zoom_selection())]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            bottom.addWidget(b)
        bottom.addWidget(spike_toggle(self.plots))
        bottom.addSpacing(8)
        hint = ElidedLabel("Drag the white edges (or the shaded band) to trim  ·  "
                           "scroll to zoom  ·  drag to pan", "faint", mode=Qt.ElideRight)
        bottom.addWidget(hint, 1)
        panel.lay.addLayout(bottom)
        return panel

    def _build_right(self) -> QWidget:
        panel = Panel()
        lay = panel.lay
        lay.addWidget(label("Export", "h1"))

        self.banner = label("", "banner", wrap=True)
        self.banner.hide()
        lay.addWidget(self.banner)

        lay.addWidget(section("Trim"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.start_spin = self._time_spin()
        self.end_spin = self._time_spin()
        self.start_spin.valueChanged.connect(self._region_from_spins)
        self.end_spin.valueChanged.connect(self._region_from_spins)
        grid.addWidget(label("Start", "muted"), 0, 0)
        grid.addWidget(self.start_spin, 0, 1)
        grid.addWidget(label("End", "muted"), 1, 0)
        grid.addWidget(self.end_spin, 1, 1)
        lay.addLayout(grid)
        row = QHBoxLayout()
        self.duration_label = label("", "faint")
        row.addWidget(self.duration_label, 1)
        b = QPushButton("Select all")
        b.setToolTip("Reset the trim to the full recording")
        b.clicked.connect(self._reset_region)
        row.addWidget(b)
        lay.addLayout(row)

        lay.addWidget(section("Label"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.ex_combo = QComboBox()
        self.ex_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.ex_combo.setMinimumContentsLength(10)
        self.ex_combo.currentIndexChanged.connect(self._form_changed)
        ex_reload = QPushButton("Reload list")
        ex_reload.setToolTip("Re-read exercises.json after editing it")
        ex_reload.clicked.connect(self.reload_exercises)
        exhead = QHBoxLayout()
        exhead.addWidget(label("Exercise", "muted"))
        exhead.addStretch(1)
        exhead.addWidget(ex_reload)
        lay.addLayout(exhead)
        lay.addWidget(self.ex_combo)
        self.reps_spin = QSpinBox()
        self.reps_spin.setRange(1, 9999)
        self.reps_spin.valueChanged.connect(self._form_changed)
        self.reps_unknown = QCheckBox("Unknown")
        self.reps_unknown.setToolTip("Rep count not known: the reps column is left empty and "
                                     "the file name uses R" + self.cfg.get("unknown_reps_token", "UNK"))
        self.reps_unknown.toggled.connect(self._reps_unknown_toggled)
        reps_row = QHBoxLayout()
        reps_row.setSpacing(10)
        reps_row.addWidget(self.reps_spin, 1)
        reps_row.addWidget(self.reps_unknown)
        grid.addWidget(label("Reps", "muted"), 1, 0)
        grid.addLayout(reps_row, 1, 1)
        grid.setColumnMinimumWidth(0, 48)
        self.set_spin = QSpinBox()
        self.set_spin.setRange(0, 999)
        self.set_spin.setSpecialValueText("— (optional)")
        self.set_spin.valueChanged.connect(self._form_changed)
        grid.addWidget(label("Set", "muted"), 2, 0)
        grid.addWidget(self.set_spin, 2, 1)
        self.weight_spin = QDoubleSpinBox()
        self.weight_spin.setRange(0, 9999)
        self.weight_spin.setDecimals(1)
        self.weight_spin.setSingleStep(2.5)
        self.weight_spin.setSpecialValueText("— (optional)")
        self.weight_spin.valueChanged.connect(self._form_changed)
        grid.addWidget(label("Weight", "muted"), 3, 0)
        grid.addWidget(self.weight_spin, 3, 1)
        lay.addLayout(grid)

        lay.addWidget(section("Output"))
        lay.addWidget(label("Source CSV (exported data)", "faint"))
        self.source_label = label("—", "path", wrap=True)
        lay.addWidget(self.source_label)
        lay.addWidget(label("Save to folder", "faint"))
        self.out_label = label("", "path", wrap=True)
        lay.addWidget(self.out_label)
        row = QHBoxLayout()
        b = QPushButton("Change…")
        b.clicked.connect(self._choose_out_dir)
        row.addWidget(b)
        b = QPushButton("Open folder")
        b.clicked.connect(self._open_out_dir)
        row.addWidget(b)
        lay.addLayout(row)
        lay.addWidget(label("File name", "faint"))
        self.name_label = label("", "filename", wrap=True)
        self.name_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.name_label)
        self.saved_label = label("", "fmt_idle", wrap=True)
        self.saved_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.saved_label.hide()
        lay.addWidget(self.saved_label)
        lay.addWidget(label("Data-stream check", "faint"))
        self.fmt_label = label("", "fmt_ok", wrap=True)
        lay.addWidget(self.fmt_label)

        lay.addSpacing(6)
        self.save_btn = QPushButton("Save trimmed CSV")
        self.save_btn.setObjectName("primary")
        self.save_btn.setToolTip("Ctrl/Cmd + S")
        self.save_btn.clicked.connect(self.save)
        lay.addWidget(self.save_btn)
        self.result_label = label("", "faint", wrap=True)
        self.result_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.result_label)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(300)
        scroll.setMaximumWidth(460)
        return scroll

    def _time_spin(self) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setDecimals(2)
        s.setSingleStep(0.1)
        s.setSuffix(" s")
        s.setKeyboardTracking(False)
        s.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
        return s

    # ------------------------------------------------------------------ phone mode
    def _phone_mode(self) -> bool:
        return bool(self.cfg.get("phone_mode"))

    def _no_source_text(self) -> str:
        if self._phone_mode():
            return ("This recording has no phone motion data (it needs "
                    f"{', '.join(tc.PHONE_MOTION_SOURCES)})")
        return (f"This recording has no {self.cfg['export_sensor']} data "
                "(the watch didn't record)")

    def _set_phone_mode(self, on: bool) -> None:
        """Switch the export source between the watch and the wrist-worn phone. The choice
        is saved in the config. Trims are reset (the two streams cover different spans);
        exercise/reps/set/weight are kept."""
        self.mode_btns[on].setChecked(True)
        if self._phone_mode() == on:
            return
        self._stash_form()
        prev = self.rec.name if self.rec else None
        self.cfg["phone_mode"] = on
        tc.save_config(self.cfg)
        for st in self._form_state.values():
            st.pop("region", None)
        self.rec = None
        self.reload_recordings()
        for i in range(self.rec_list.count()):
            item = self.rec_list.item(i)
            if item.data(Qt.UserRole).name == prev:
                if self.rec_list.currentRow() == i:
                    self._recording_selected(item)
                else:
                    self.rec_list.setCurrentRow(i)
                break
        if on:
            n = sum(self._has_source.values())
            self.statusBar().showMessage(
                f"Phone mode: {n} of {len(self.recordings)} recordings have phone motion data. "
                f"Exports go to {tc.to_config_path(tc.output_dir(self.cfg))}", 8000)
        else:
            self.statusBar().showMessage("Watch mode: exporting WristMotion", 5000)

    # ------------------------------------------------------------------ data
    def reload_exercises(self) -> None:
        current = self.ex_combo.currentData()
        try:
            self.exercises = tc.load_exercises(self.cfg)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Exercises", f"Could not read exercises file:\n{e}")
            return
        self._updating = True
        self.ex_combo.clear()
        self.ex_combo.addItem("Choose exercise…", None)
        for ex in self.exercises:
            self.ex_combo.addItem(ex.label, ex.code)
        if current:
            i = self.ex_combo.findData(current)
            self.ex_combo.setCurrentIndex(max(i, 0))
        self._updating = False
        self._refresh_export_panel()

    def reload_recordings(self) -> None:
        raw = tc.resolve_path(self.cfg["raw_data_dir"])
        self.raw_dir_label.setText(tc.to_config_path(raw))
        self.recordings = tc.list_recordings(raw)
        sensor = tc.export_sensor(self.cfg)
        prev = self.rec.name if self.rec else None
        self.rec_list.blockSignals(True)
        self.rec_list.clear()
        self._has_source = {r.name: r.export_source(sensor) is not None
                            for r in self.recordings}
        self._spans = {r.name: sp for r in self.recordings
                       if (sp := tc.recording_span(r, sensor)) is not None}
        for r in self.recordings:
            item = QListWidgetItem(r.name)
            item.setData(Qt.UserRole, r)
            self.rec_list.addItem(item)
        self.rec_list.blockSignals(False)
        self.rescan_saved()
        self.rec_count.setText(str(len(self.recordings)))
        self._filter_list(self.search.text())
        if not self.recordings:
            self.plots.show_message(f"No recordings found in\n{raw}\n\n"
                                    "Use “Change folder…” to pick the raw data folder.")
        if prev:
            for i in range(self.rec_list.count()):
                if self.rec_list.item(i).data(Qt.UserRole).name == prev:
                    self.rec_list.setCurrentRow(i)
                    break

    def _recording_row(self, index):
        rec: tc.Recording = index.data(Qt.UserRole)
        no_watch = not self._has_source.get(rec.name, False)
        saved = len(self._exports.get(rec.name, []))
        title, when = tc.split_recording_name(rec)
        badge, col = "", TEXT_3
        if saved == 1:
            badge, col = "✓ saved", SUCCESS
        elif saved > 1:
            badge, col = f"⚠ saved ×{saved}", WARN
        elif no_watch:
            badge, col = ("no phone" if self._phone_mode() else "no watch"), WARN
        return title, when, badge, col, no_watch

    # ------------------------------------------------------------------ saved files
    def rescan_saved(self) -> None:
        """Re-read the output folder and work out which recordings already have CSVs
        there (from their titles). Runs at startup, after saves, on Rescan, when the
        output folder changes, and automatically when files appear/disappear on disk."""
        out_dir = tc.output_dir(self.cfg)
        self._watch_output(out_dir)
        try:
            files = tc.scan_saved(out_dir, self.cfg)
            self._exports = tc.assign_saved(files, self.recordings, self._spans, self.exercises)
        except (OSError, ValueError, KeyError) as e:
            self._exports = {}
            self.statusBar().showMessage(f"Couldn't scan {out_dir}: {e}", 8000)
        for i in range(self.rec_list.count()):
            item = self.rec_list.item(i)
            r = item.data(Qt.UserRole)
            tip = r.name
            if not self._has_source.get(r.name):
                tip += "\n" + self._no_source_text() + ": view only."
            saved = self._exports.get(r.name, [])
            if saved:
                tip += f"\n\nIn {tc.to_config_path(out_dir)}:\n" + "\n".join(
                    "  " + p.name for p in saved)
            item.setToolTip(tip)
        self.rec_list.viewport().update()
        self._refresh_export_panel()

    def _watch_output(self, out_dir: Path) -> None:
        current = self._watcher.directories()
        target = str(out_dir) if out_dir.is_dir() else None
        if current and current != [target]:
            self._watcher.removePaths(current)
        if target and target not in self._watcher.directories():
            self._watcher.addPath(target)

    def _filter_list(self, text: str) -> None:
        text = text.strip().lower()
        for i in range(self.rec_list.count()):
            item = self.rec_list.item(i)
            item.setHidden(bool(text) and text not in item.text().lower())

    def _load(self, path: Path) -> tc.SensorData:
        if path not in self._cache:
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
            self._cache[path] = tc.load_sensor(path)
        return self._cache[path]

    def _recording_selected(self, item, _prev=None) -> None:
        self._stash_form()
        if item is None:
            return
        self.result_label.setText("")
        self.rec = item.data(Qt.UserRole)
        export_stem = tc.export_sensor(self.cfg)
        files = self.rec.sensor_files(first=export_stem)
        self._updating = True
        self.sensor_combo.clear()
        for f in files:
            if tc.is_phone_motion(f):
                kind = "phone → wrist format · exported"
            else:
                kind = "watch" if tc.is_watch_sensor(f.stem) else "phone"
                if f.stem.lower() == export_stem.lower() and kind == "watch":
                    kind = "watch · exported"
            self.sensor_combo.addItem(f"{f.stem}   ({kind})", str(f))
        self._updating = False
        meta = self.rec.metadata
        start = self.rec.start_time
        bits = [b for b in (meta.get("device name"),
                            start.strftime("%a %d %b %Y, %H:%M:%S") if start else None) if b]
        self.info_label.setText("  ·  ".join(bits))

        # Trim bounds come from the export source so the selection is what gets saved.
        src = self.rec.export_source(export_stem)
        self.export_src = src
        self.export_data = None
        if src is not None:
            try:
                self.export_data = self._load(src)
            except Exception as e:  # noqa: BLE001
                self.statusBar().showMessage(f"Could not read {src.name}: {e}")
        self.sensor = None
        if files:
            try:
                self.sensor = self._load(files[0])
            except Exception:  # noqa: BLE001
                pass  # reported by _sensor_selected below
        lo, hi = self._bounds()
        self._updating = True
        for sp in (self.start_spin, self.end_spin):
            sp.setRange(lo, hi)
        self._updating = False
        self._restore_form()
        if not files:
            self.viewing_label.setText(str(self.rec.path))
            self.plots.show_message("This recording has no sensor CSVs with data.")
            self._rebuild_chips([])
        else:
            self._sensor_selected(0, fit=True)
        self._refresh_export_panel()

    def _sensor_selected(self, _idx=None, fit: bool = False) -> None:
        if self._updating or self.rec is None:
            return
        path_str = self.sensor_combo.currentData()
        if not path_str:
            return
        path = Path(path_str)
        if tc.is_phone_motion(path):
            self.viewing_label.setText(
                f"Viewing:  {tc.to_config_path(path.parent)}/  "
                f"{' + '.join(tc.PHONE_MOTION_SOURCES)}  →  wristMotion format (g, rad/s)")
        else:
            self.viewing_label.setText(f"Viewing:  {tc.to_config_path(path)}")
        self.viewing_label.setToolTip(str(path))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.sensor = self._load(path)
        except Exception as e:  # noqa: BLE001
            self.sensor = None
            self.plots.show_message(f"Could not read {path.name}:\n{e}")
            self._rebuild_chips([])
            return
        finally:
            QApplication.restoreOverrideCursor()
        if not self.sensor.columns:
            self.plots.show_message(f"{path.name} has no numeric columns to plot.")
            self._rebuild_chips([])
            return
        groups = [g for g, _ in tc.group_columns(self.sensor.columns)]
        self._rebuild_chips(groups)
        self._replot(keep_view=not fit)
        n = len(self.sensor.t)
        span = self.sensor.t[-1] - self.sensor.t[0] if n > 1 else 0
        rate = (n - 1) / span if span > 0 else 0
        rate_s = f"~{rate:.0f} Hz" if rate >= 10 else f"~{rate:.2g} Hz"
        self.statusBar().showMessage(f"{path.name}: {n:,} rows · {span:.1f} s · {rate_s}")

    def _bounds(self):
        d = self.export_data if self.export_data is not None else self.sensor
        if d is None or len(d.t) == 0:
            return (0.0, 1.0)
        return (float(d.t[0]), float(d.t[-1]))

    def _replot(self, keep_view: bool) -> None:
        if self.sensor is None:
            return
        stem = self.sensor.path.stem
        hidden = self._hidden_groups.get(stem, set())
        visible = [g for g, _ in tc.group_columns(self.sensor.columns) if g not in hidden]
        if self.export_data is None:  # bounds follow the viewed sensor
            lo, hi = self._bounds()
            self._updating = True
            for sp in (self.start_spin, self.end_spin):
                sp.setRange(lo, hi)
            self._updating = False
        self.plots.set_data(self.sensor, visible, self._bounds(), self._region(), keep_view)

    def _rebuild_chips(self, groups: List[str]) -> None:
        stem = self.sensor.path.stem if self.sensor is not None else ""
        self.chips.set_groups(stem, groups, self._hidden_groups.setdefault(stem, set()))

    def _toggle_group(self, group: str, on: bool) -> None:
        hidden = self._hidden_groups.setdefault(self.sensor.path.stem, set())
        (hidden.discard if on else hidden.add)(group)
        self._replot(keep_view=True)

    # ------------------------------------------------------------------ trim region
    def _region(self):
        st = self._form_state.get(self.rec.name, {}) if self.rec else {}
        return st.get("region", self._bounds())

    def _set_region(self, start: float, end: float) -> None:
        if self.rec is None:
            return
        self._form_state.setdefault(self.rec.name, {})["region"] = (start, end)
        self._updating = True
        self.start_spin.setValue(start)
        self.end_spin.setValue(end)
        self._updating = False
        self._panel_timer.start()

    def _region_from_plot(self, start: float, end: float) -> None:
        self._set_region(start, end)

    def _region_from_spins(self) -> None:
        if self._updating or self.rec is None:
            return
        a, b = self.start_spin.value(), self.end_spin.value()
        # The boxes show 2 decimals; keep the exact stored value for a box the user didn't
        # change, so e.g. editing Start doesn't stretch End past the last sample.
        old_a, old_b = self._region()
        if abs(a - round(old_a, 2)) < 1e-9:
            a = old_a
        if abs(b - round(old_b, 2)) < 1e-9:
            b = old_b
        if b < a:
            a, b = b, a
        lo, hi = self._bounds()
        a, b = max(a, lo), min(b, hi)
        self._form_state.setdefault(self.rec.name, {})["region"] = (a, b)
        self.plots.set_region(a, b)
        self._panel_timer.start()

    def _reset_region(self) -> None:
        if self.rec is None:
            return
        self._set_region(*self._bounds())
        self.plots.set_region(*self._bounds())

    # ------------------------------------------------------------------ form state
    def _stash_form(self) -> None:
        if self.rec is None:
            return
        st = self._form_state.setdefault(self.rec.name, {})
        st.update(code=self.ex_combo.currentData(), reps=self._reps(),
                  set=self.set_spin.value(), weight=self.weight_spin.value())

    def _restore_form(self) -> None:
        st = self._form_state.get(self.rec.name)
        if st is None or "code" not in st:
            guess = self.rec.guess_labels(self.exercises)
            ex = guess.get("exercise")
            st = self._form_state.setdefault(self.rec.name, {})
            st.update(code=ex.code if ex else None, reps=guess.get("reps"),
                      set=guess.get("set", 0), weight=0.0)
        self._updating = True
        i = self.ex_combo.findData(st["code"]) if st["code"] else 0
        self.ex_combo.setCurrentIndex(max(i, 0))
        self.reps_unknown.setChecked(st["reps"] is None)
        self.reps_spin.setEnabled(st["reps"] is not None)
        if st["reps"] is not None:
            self.reps_spin.setValue(st["reps"])
        self.set_spin.setValue(st["set"])
        self.weight_spin.setValue(st["weight"])
        self._updating = False
        self._set_region(*st.get("region", self._bounds()))

    def _reps(self) -> Optional[int]:
        return None if self.reps_unknown.isChecked() else self.reps_spin.value()

    def _reps_unknown_toggled(self, unknown: bool) -> None:
        self.reps_spin.setEnabled(not unknown)
        if not unknown and not self._updating:
            self.reps_spin.setFocus()
            self.reps_spin.selectAll()
        self._form_changed()

    def _form_changed(self, *_):
        if self._updating:
            return
        self._stash_form()
        self._refresh_export_panel()

    # ------------------------------------------------------------------ export
    def _current_request(self) -> Optional[tc.ExportRequest]:
        if self.rec is None:
            return None
        code = self.ex_combo.currentData()
        ex = next((e for e in self.exercises if e.code == code), None)
        if ex is None:
            return None
        a, b = self._region()
        return tc.ExportRequest(
            recording=self.rec, exercise=ex, start_s=a, end_s=b,
            reps=self._reps(),
            set_no=self.set_spin.value() or None,
            weight=self.weight_spin.value() or None,
        )

    def _refresh_export_panel(self) -> None:
        out_dir = tc.output_dir(self.cfg)
        self.out_label.setText(breakable(tc.to_config_path(out_dir)))
        self.out_label.setToolTip(str(out_dir))
        sensor = tc.export_sensor(self.cfg)
        problem = None
        if self.rec is None:
            problem = "Select a recording."
            self.source_label.setText("—")
        else:
            src = self.export_src
            if src is None:
                if self._phone_mode():
                    self.source_label.setText(breakable(
                        f"{tc.to_config_path(self.rec.path)}/"
                        f"{{{','.join(tc.PHONE_MOTION_SOURCES)}}}.csv"))
                else:
                    self.source_label.setText(
                        breakable(f"{tc.to_config_path(self.rec.path)}/{sensor}.csv"))
                problem = (f"{self._no_source_text()}, so it can be viewed but not exported."
                           + (" Switch Source to Watch to export the watch data."
                              if self._phone_mode() and self.rec.export_source(
                                  self.cfg["export_sensor"]) else ""))
            elif tc.is_phone_motion(src):
                self.source_label.setText(breakable(
                    f"{tc.to_config_path(src.parent)}/"
                    f"{{{','.join(tc.PHONE_MOTION_SOURCES)}}}.csv")
                    + f"<br><span style='color:{TEXT_3}'>merged into the wristMotion_* "
                    "columns (acceleration & gravity m/s² → g)</span>")
                self.source_label.setToolTip(str(src.parent))
            else:
                self.source_label.setText(breakable(tc.to_config_path(src)))
                self.source_label.setToolTip(str(src))
        if problem and self.rec is not None:
            self.banner.setText("⚠  " + problem)
            self.banner.show()
        else:
            self.banner.hide()

        a, b = self._region() if self.rec else (0.0, 0.0)
        dur = max(b - a, 0.0)
        hz = float(self.cfg["sample_rate_hz"])
        self.duration_label.setText(f"Duration {dur:.2f} s  ·  {int(dur * hz) + 1:,} rows"
                                    if self.rec else "")
        req = self._current_request()
        if req is None:
            self.name_label.setText(f"<span style='color:{TEXT_3}'>Choose an exercise to see "
                                    "the file name</span>")
        else:
            try:
                self.name_label.setText(breakable(tc.build_filename(req, self.cfg)))
            except (KeyError, ValueError) as e:
                self.name_label.setText(f"Bad filename_template in config: {e}")
        issues = self._format_issues(req) if problem is None else []
        errors = [m for lvl, m in issues if lvl == "error"]
        warns = [m for lvl, m in issues if lvl == "warn"]
        if problem is not None or req is None:
            self.fmt_label.setObjectName("fmt_idle")
            self.fmt_label.setText("Choose an exercise to check the data-stream columns."
                                   if problem is None else "—")
        elif errors or warns:
            self.fmt_label.setObjectName("fmt_err" if errors else "fmt_warn")
            self.fmt_label.setText("<br>".join(("✕ " if lvl == "error" else "⚠ ") + m
                                               for lvl, m in issues))
        else:
            self.fmt_label.setObjectName("fmt_ok")
            self.fmt_label.setText(f"✓ All {len(tc.WRIST_FIELDS)} data-stream columns are "
                                   "filled on every row.")
        self.fmt_label.style().unpolish(self.fmt_label)
        self.fmt_label.style().polish(self.fmt_label)
        self.save_btn.setEnabled(problem is None and req is not None and dur > 0
                                 and not errors)
        self._refresh_saved_label(req)
        if req is None and problem is None and self.rec is not None:
            self.save_btn.setToolTip("Choose an exercise first")
        else:
            self.save_btn.setToolTip("Ctrl/Cmd + S")

    def _refresh_saved_label(self, req: Optional[tc.ExportRequest]) -> None:
        saved = self._exports.get(self.rec.name, []) if self.rec else []
        name = None
        if req is not None:
            try:
                name = tc.build_filename(req, self.cfg)
            except (KeyError, ValueError):
                pass
        if not saved:
            self.saved_label.hide()
            return
        names = "<br>".join("&nbsp;&nbsp;• " + breakable(p.name) for p in saved)
        if len(saved) > 1:
            self.saved_label.setObjectName("fmt_warn")
            self.saved_label.setText(
                f"⚠ {len(saved)} files from this recording are already in the output folder. "
                f"Check they aren't the same set saved twice:<br>{names}")
        elif saved[0].name == name:
            self.saved_label.setObjectName("fmt_idle")
            self.saved_label.setText("Already saved with exactly this name; saving again "
                                     "will overwrite it.")
        else:
            self.saved_label.setObjectName("fmt_idle")
            self.saved_label.setText(f"Already saved from this recording as:<br>{names}")
        self.saved_label.style().unpolish(self.saved_label)
        self.saved_label.style().polish(self.saved_label)
        self.saved_label.show()

    def _format_issues(self, req: Optional[tc.ExportRequest]):
        if req is None:
            return []
        return tc.format_issues(req, self.export_data, self.cfg)

    def save(self) -> None:
        if self.tabs.currentIndex() != 0:  # Ctrl/Cmd+S only saves on the Trim tab
            return
        self._panel_timer.stop()
        self._refresh_export_panel()  # make sure the checks reflect the latest edits
        if not self.save_btn.isEnabled():
            return
        req = self._current_request()
        src = self.export_src
        if req is None or src is None:
            return
        warns = [m for lvl, m in self._format_issues(req) if lvl == "warn"]
        if warns:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Empty sensor values")
            box.setText("Some data-stream cells in this file will be empty:")
            box.setInformativeText("\n\n".join("• " + m for m in warns) + "\n\nSave anyway?")
            box.setStandardButtons(QMessageBox.Save | QMessageBox.Cancel)
            box.setDefaultButton(QMessageBox.Cancel)
            if box.exec() != QMessageBox.Save:
                return
        out_dir = tc.output_dir(self.cfg)
        name = tc.build_filename(req, self.cfg)
        out_path = out_dir / name
        self.rescan_saved()  # catch files added/removed outside the app since last scan
        existing = self._exports.get(self.rec.name, [])
        others = [p for p in existing if p.name != name]
        to_trash: List[Path] = []
        if others:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("Recording already saved")
            n = len(others)
            box.setText(f"{self.rec.name} already has {n} file{'s' if n > 1 else ''} in "
                        f"{tc.to_config_path(out_dir)}:\n\n"
                        + "\n".join("• " + p.name for p in others))
            info = ("Replace: move the existing file" + ("s" if n > 1 else "")
                    + " to the Trash and save this trim instead (e.g. you re-trimmed the "
                    "same set).\n\nKeep both: save this as an additional file (e.g. this "
                    "recording contains more than one set).")
            if out_path.exists():
                info += f"\n\nEither way, {name} already exists and will be overwritten."
            box.setInformativeText(info)
            replace_btn = box.addButton("Replace", QMessageBox.DestructiveRole)
            keep_btn = box.addButton("Keep both", QMessageBox.AcceptRole)
            cancel_btn = box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(cancel_btn)
            box.exec()
            clicked = box.clickedButton()
            if clicked is replace_btn:
                to_trash = others
            elif clicked is not keep_btn:
                return
        elif out_path.exists() and QMessageBox.question(
                self, "Overwrite?", f"{name}\nalready exists in {out_dir}.\n\nOverwrite it?"
        ) != QMessageBox.Yes:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rows = tc.export_csv(req, self._load(src), self.cfg, out_path)
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Save failed", str(e))
            return
        QApplication.restoreOverrideCursor()
        # Only remove the old files once the new one is safely written.
        failed = [p for p in to_trash if not tc.move_to_trash(p)]
        if failed:
            QMessageBox.warning(self, "Couldn't move to Trash",
                                "The new file was saved, but these couldn't be moved to the "
                                "Trash and are still in the output folder:\n\n"
                                + "\n".join(p.name for p in failed))
        self.rescan_saved()
        msg = f"Saved {rows:,} rows → {tc.to_config_path(out_path)}"
        if to_trash and len(failed) < len(to_trash):
            msg += f" (moved {len(to_trash) - len(failed)} old file(s) to Trash)"
        self.result_label.setText(f"<span style='color:{SUCCESS}'>✓</span> {breakable(msg)}")
        self.statusBar().showMessage(msg, 8000)

    # ------------------------------------------------------------------ folders
    def _choose_out_dir(self) -> None:
        key = tc.output_dir_key(self.cfg)
        what = "phone" if self._phone_mode() else "trimmed"
        d = QFileDialog.getExistingDirectory(
            self, f"Save {what} CSVs to", str(tc.output_dir(self.cfg)))
        if d:
            self.cfg[key] = tc.to_config_path(Path(d))
            tc.save_config(self.cfg)
            self.rescan_saved()
            self.statusBar().showMessage(f"Output folder set to {self.cfg[key]} "
                                         f"({key}, saved to config)", 6000)

    def _choose_raw_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(
            self, "Raw recordings folder", str(tc.resolve_path(self.cfg["raw_data_dir"])))
        if d:
            self.cfg["raw_data_dir"] = tc.to_config_path(Path(d))
            tc.save_config(self.cfg)
            self.rec = None
            self.reload_recordings()

    def _open_out_dir(self) -> None:
        d = tc.output_dir(self.cfg)
        d.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))


def unhide_qt_plugins() -> Optional[str]:
    """macOS: Qt skips plugin files that carry the Finder 'hidden' flag (UF_HIDDEN). If the
    macOS window plugin (libqcocoa) is hidden, QApplication aborts the whole process
    ("Python quit unexpectedly"). iCloud Drive keeps setting that flag on files inside
    dot-folders such as .venv when the project lives in a synced Documents/Desktop folder,
    so on every start clear it from every entry under PySide6's plugin folder (cheap,
    idempotent, harmless). Returns an error message if the plugin is still unusable."""
    if sys.platform != "darwin" or not hasattr(os, "chflags"):
        return None
    import stat
    import PySide6
    plugins = Path(PySide6.__file__).resolve().parent / "Qt" / "plugins"
    if not plugins.is_dir():
        return None
    for dirpath, dirnames, filenames in os.walk(plugins):
        for name in [dirpath, *(os.path.join(dirpath, n) for n in dirnames + filenames)]:
            try:
                st = os.stat(name, follow_symlinks=False)
                if st.st_flags & stat.UF_HIDDEN:
                    os.chflags(name, st.st_flags & ~stat.UF_HIDDEN, follow_symlinks=False)
            except OSError:
                pass
    cocoa = plugins / "platforms" / "libqcocoa.dylib"
    try:
        still_hidden = cocoa.exists() and bool(os.stat(cocoa).st_flags & stat.UF_HIDDEN)
    except OSError:
        still_hidden = False
    if not cocoa.exists() or still_hidden:
        return (f"Qt's macOS window plugin can't be loaded ({cocoa} is "
                f"{'hidden' if still_hidden else 'missing'}).\n"
                "Try:  chflags -R nohidden .venv   (or reinstall: pip install --force-reinstall "
                "PySide6)\nIf the project is in an iCloud-synced folder, see aux_tooling/README.md.")
    return None


def main() -> int:
    if "--coverage" in sys.argv[1:]:  # print the Exercise coverage table and exit (no GUI)
        cfg = tc.load_config()
        print(tc.coverage_table(tc.exercise_coverage(cfg, tc.load_exercises(cfg))))
        return 0
    problem = unhide_qt_plugins()
    if problem:
        print(problem, file=sys.stderr)
        return 1
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("Data Handler")
    apply_theme(app)
    win = MainWindow()
    win.resize(1480, 900)
    win.setMinimumSize(1100, 680)
    win.show()
    if win.rec_list.count():
        QTimer.singleShot(0, lambda: win.rec_list.setCurrentRow(0))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
