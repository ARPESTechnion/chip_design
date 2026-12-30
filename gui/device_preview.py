"""
Device preview: the Hall bar, Ring or JJ device the pipeline would place on one flake,
drawn in CleWin layer colours, redrawn a moment after every change to the
Contacts form (unsaved values included). Sits beside the Contacts form in
the Contact placement tab.

Flake: a test rectangle (length / width / rotation; ⟲ / ⟳ turn it by
ROTATE_STEP_DEG = 15°) or a real flake from a
run's cif_export_results/flakes/<image>.json. The device is placed alone on
an empty chip, so only the flake itself and the settings decide the result.
"""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from .image_view import wheel_factor, zoom_at
from .services.device_preview import MODES, Preview, RunFlake, flakes_from_file, preview, rectangle_flake

DEBOUNCE_MS = 250
ROTATE_STEP_DEG = 15.0   # the rotate buttons' and the Rotation box's step
FILL_ALPHA = {'flake': 90, 'cut': 110, 'internal': 170, 'external': 150, 'guide': 0}   # others (JJ layers): 150
STATUS_LINES = 4         # visible lines of the text under the drawing


def _polygons(geom):
    if geom is None or geom.is_empty:
        return
    if geom.geom_type == 'Polygon':
        yield geom
    elif hasattr(geom, 'geoms'):
        for g in geom.geoms:
            yield from _polygons(g)


def geom_path(geom) -> QPainterPath:
    """Shapely (Multi)Polygon -> QPainterPath, holes included, y flipped
    (scene y points down, chip y points up)."""
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    for poly in _polygons(geom):
        for ring in (poly.exterior, *poly.interiors):
            pts = [QPointF(x, -y) for x, y in ring.coords]
            if pts:
                path.moveTo(pts[0])
                for p in pts[1:]:
                    path.lineTo(p)
                path.closeSubpath()
    return path


class _Signals(QObject):
    done = Signal(int, object, str)   # token, Preview | None, error


class _Job(QRunnable):
    def __init__(self, token, cfg, mode, verts, signals):
        super().__init__()
        self.token, self.cfg, self.mode, self.verts, self.signals = token, cfg, mode, verts, signals

    def run(self) -> None:
        try:
            res, err = preview(self.cfg, self.mode, self.verts), ''
        except Exception as e:  # noqa: BLE001 -- show it, never kill the GUI
            res, err = None, f'{type(e).__name__}: {e}'
        try:
            self.signals.done.emit(self.token, res, err)
        except RuntimeError:
            pass


class _View(QGraphicsView):
    hovered = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QColor('#ffffff'))

    def wheelEvent(self, e) -> None:
        zoom_at(self, wheel_factor(e), e.position())

    def mouseMoveEvent(self, e) -> None:
        super().mouseMoveEvent(e)
        p = self.mapToScene(e.position().toPoint())
        self.hovered.emit(p.x(), -p.y())


class DevicePreview(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.cfg = None
        self.result: Preview | None = None
        self.run_flakes: list[RunFlake] = []
        self._token = 0
        self._running = False
        self._pending = False
        self._zoom_pending = True
        self._signals = _Signals(self)
        self._signals.done.connect(self._on_done)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._timer = QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self._timer.timeout.connect(self.run_now)

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        title = QLabel('<b>Device preview</b> — what the pipeline places on this flake with the values on the left')
        title.setWordWrap(True)
        v.addWidget(title)

        row1 = QHBoxLayout()
        self.mode_combo = QComboBox()
        for key, label in MODES.items():
            self.mode_combo.addItem(label, key)
        row1.addWidget(QLabel('Device'))
        row1.addWidget(self.mode_combo)
        row1.addSpacing(12)
        row1.addWidget(QLabel('Flake'))
        self.flake_combo = QComboBox()
        self.flake_combo.addItem('Test rectangle', None)
        self.flake_combo.setMinimumWidth(170)
        row1.addWidget(self.flake_combo, 1)
        load = QPushButton('Flakes from a run…')
        load.setToolTip('Load the flakes of one image from a run: <output>/cif_export_results/flakes/<image>.json')
        load.clicked.connect(self._load_run_flakes)
        row1.addWidget(load)
        v.addLayout(row1)

        row2 = QHBoxLayout()
        self.length = self._spin(row2, 'Length', 14.0, 0.5, 500.0, ' µm')
        self.width = self._spin(row2, 'Width', 6.0, 0.2, 500.0, ' µm')
        self.angle = self._spin(row2, 'Rotation', 0.0, -180.0, 180.0, '°', step=ROTATE_STEP_DEG)
        self.angle.setToolTip(f'Counter-clockwise. The arrows step by {ROTATE_STEP_DEG:g}°; any angle can be typed.')
        self.rotate_buttons = []
        for text, sign, tip in (('⟲', +1, 'counter-clockwise'), ('⟳', -1, 'clockwise')):
            b = QPushButton(f'{text} {ROTATE_STEP_DEG:g}°')
            b.setToolTip(f'Rotate the test rectangle {ROTATE_STEP_DEG:g}° {tip}')
            b.clicked.connect(lambda _=False, s=sign: self.rotate(s * ROTATE_STEP_DEG))
            row2.addWidget(b)
            self.rotate_buttons.append(b)
        row2.addStretch(1)
        v.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel('Zoom'))
        self.zoom_device = QPushButton('Device')
        self.zoom_device.setToolTip('Fit the flake, contacts and cut mask')
        self.zoom_device.clicked.connect(lambda: self.zoom('device'))
        self.zoom_pads = QPushButton('Pads')
        self.zoom_pads.setToolTip('Fit everything, including the bond pads')
        self.zoom_pads.clicked.connect(lambda: self.zoom('all'))
        row3.addWidget(self.zoom_device)
        row3.addWidget(self.zoom_pads)
        row3.addStretch(1)
        v.addLayout(row3)

        self.view = _View()
        self.view.hovered.connect(self._on_hover)
        v.addWidget(self.view, 1)
        # the legend floats over the drawing, outside the layout: other layers or
        # another device never resize anything around it
        self.legend = QLabel(self.view)
        self.legend.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.legend.setStyleSheet('background: rgba(255, 255, 255, 215); font-weight: bold; padding: 4px 6px')
        self.legend.move(6, 6)
        self.legend.hide()
        self.status = QLabel('Load a profile to see a preview.')
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.setAlignment(Qt.AlignmentFlag.AlignTop)
        # fixed height for the same reason (a long list of reasons scrolls)
        status_box = QScrollArea()
        status_box.setWidgetResizable(True)
        status_box.setFrameShape(QScrollArea.Shape.NoFrame)
        status_box.setWidget(self.status)
        status_box.setFixedHeight(STATUS_LINES * self.status.fontMetrics().lineSpacing() + 6)
        v.addWidget(status_box)
        self.hover_label = QLabel(' ')
        self.hover_label.setStyleSheet('color: #666')
        v.addWidget(self.hover_label)

        self.mode_combo.currentIndexChanged.connect(self._on_shape_change)
        self.flake_combo.currentIndexChanged.connect(self._on_flake_change)
        for w in (self.length, self.width, self.angle):
            w.valueChanged.connect(self._on_shape_change)

    def _spin(self, layout, label, value, lo, hi, suffix, step=0.5) -> QDoubleSpinBox:
        layout.addWidget(QLabel(label))
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(2)
        s.setSingleStep(step)
        s.setValue(value)
        s.setSuffix(suffix)
        s.setKeyboardTracking(False)
        layout.addWidget(s)
        return s

    # ---------------------------------------------------------------- inputs --

    def set_config(self, cfg, first: bool = False) -> None:
        """The Contacts form's current values (a ContactPlacementConfig)."""
        if cfg is None:
            return
        if first or self.cfg is None:
            # a flake just above the Hall size gate (the design doc's default)
            for w in (self.length, self.width):
                w.blockSignals(True)
            self.length.setValue(round(cfg.min_flake_length_for_hall + 5, 1))
            self.width.setValue(round(cfg.min_flake_width_for_hall + 2, 1))
            for w in (self.length, self.width):
                w.blockSignals(False)
            self._zoom_pending = True
        self.cfg = copy.deepcopy(cfg)
        self.schedule()

    def _load_run_flakes(self) -> None:
        start = str(Path.cwd())
        p, _ = QFileDialog.getOpenFileName(self, "An image's flakes from a run (cif_export_results/flakes)",
                                           start, 'Flake files (*.json)')
        if p:
            self.load_run_flakes(Path(p))

    def load_run_flakes(self, path: Path) -> int:
        try:
            flakes = flakes_from_file(path)
        except Exception as e:  # noqa: BLE001
            self.status.setText(f"<span style='color:#c62828'>Cannot read {path.name}: {e}</span>")
            return 0
        self.flake_combo.blockSignals(True)
        while self.flake_combo.count() > 1:
            self.flake_combo.removeItem(1)
        self.run_flakes = flakes
        for i, f in enumerate(flakes):
            self.flake_combo.addItem(f.label, i)
        self.flake_combo.blockSignals(False)
        if flakes:
            self.flake_combo.setCurrentIndex(1)
        return len(flakes)

    def _on_flake_change(self) -> None:
        test = self.flake_combo.currentData() is None
        for w in (self.length, self.width, self.angle, *self.rotate_buttons):
            w.setEnabled(test)
        self._zoom_pending = True
        self.schedule()

    def rotate(self, delta_deg: float) -> None:
        """Turn the test rectangle by delta_deg (counter-clockwise positive),
        wrapping round to stay within -180..180°."""
        a = (self.angle.value() + delta_deg + 180.0) % 360.0 - 180.0
        if a == -180.0 and delta_deg < 0:
            a = 180.0
        self.angle.setValue(a)

    def _on_shape_change(self) -> None:
        self._zoom_pending = True
        self.schedule()

    def flake_vertices(self):
        i = self.flake_combo.currentData()
        if i is None:
            return rectangle_flake(self.length.value(), self.width.value(), self.angle.value())
        return self.run_flakes[i].vertices_um

    # -------------------------------------------------------------- compute --

    def schedule(self) -> None:
        self._timer.start()

    def run_now(self) -> None:
        if self.cfg is None:
            return
        if self._running:
            self._pending = True
            return
        self._running = True
        self._token += 1
        self._pool.start(_Job(self._token, copy.deepcopy(self.cfg), self.mode_combo.currentData(),
                              list(self.flake_vertices()), self._signals))

    def _on_done(self, token: int, res, err: str) -> None:
        self._running = False
        if self._pending:
            self._pending = False
            self.run_now()
            return
        if err:
            self.status.setText(f"<span style='color:#c62828'>{err}</span>")
            return
        self.result = res
        self._draw()
        name = MODES.get(res.mode, res.mode)
        esc = lambda t: t.replace('&', '&amp;').replace('<', '&lt;')  # noqa: E731
        if res.ok:
            head = f"<span style='color:#2e7d32'><b>{name} placed</b></span> ({res.seconds:.2f}s)"
        else:
            head = f"<span style='color:#c62828'><b>No {name.lower()} fits this flake</b></span>"
        lines = [head] + [f"<span style='color:#c62828'>• {esc(r)}</span>" for r in res.reasons[:4]] \
            + [f"<span style='color:#555'>{esc(n)}</span>" for n in res.notes]
        self.status.setText('<br>'.join(lines))
        if self._zoom_pending:
            self._zoom_pending = False
            self.zoom('device')

    # ----------------------------------------------------------------- draw --

    def _update_legend(self, legend: dict) -> None:
        """Each layer drawn, named in its colour, over the drawing's corner."""
        self.legend.setText('<br>'.join(f"<span style='color:{color}'>■ {label}</span>"
                                        for label, color in legend.values()))
        self.legend.adjustSize()
        self.legend.setVisible(bool(legend))

    def _draw(self) -> None:
        scene = self.view.scene()
        scene.clear()
        res = self.result
        if res is None:
            return
        self._update_legend(res.legend)
        for key, (label, color) in res.legend.items():
            fill = QColor(color)
            fill.setAlpha(FILL_ALPHA.get(key, 150))
            pen = QPen(QColor(color), 0)
            if key == 'guide':
                pen.setStyle(Qt.PenStyle.DashLine)
            for g in res.layers.get(key, []):
                item = scene.addPath(geom_path(g), pen, QBrush(fill))
                item.setToolTip(label)
        rect = scene.itemsBoundingRect()
        scene.setSceneRect(rect.adjusted(-rect.width() * 0.1 - 1, -rect.height() * 0.1 - 1,
                                         rect.width() * 0.1 + 1, rect.height() * 0.1 + 1))

    def _bounds(self, which: str) -> QRectF | None:
        res = self.result
        if res is None:
            return None
        if which == 'device':
            geoms = [g for g in res.focus if g is not None and not g.is_empty]
        else:
            geoms = [g for k in res.legend for g in res.layers.get(k, []) if not g.is_empty]
        if not geoms:
            return None
        xs0, ys0, xs1, ys1 = zip(*(g.bounds for g in geoms))
        x0, y0, x1, y1 = min(xs0), min(ys0), max(xs1), max(ys1)
        pad = max(x1 - x0, y1 - y0) * 0.08
        return QRectF(x0 - pad, -y1 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad)

    def zoom(self, which: str) -> None:
        r = self._bounds(which)
        if r is not None:
            self.view.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)

    def _on_hover(self, x: float, y: float) -> None:
        self.hover_label.setText(f'x = {x:.2f} µm, y = {y:.2f} µm')

    def wait_idle(self, timeout_ms: int = 30_000) -> bool:
        """For tests: let the debounce fire and the worker finish."""
        from PySide6.QtCore import QCoreApplication, QElapsedTimer
        t = QElapsedTimer()
        t.start()
        while (self._timer.isActive() or self._running or self._pending) and t.elapsed() < timeout_ms:
            QCoreApplication.processEvents()
            self._pool.waitForDone(20)
        QCoreApplication.processEvents()
        return not (self._timer.isActive() or self._running or self._pending)
