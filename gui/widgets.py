"""
Editors for config fields, chosen by type and gui/field_meta.py, all with
the same small interface: value() / set_value(v) / changed signal.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QGraphicsScene, QGraphicsView, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from .image_view import wheel_factor, zoom_at
from .services.config_schema import FieldSpec
from .services.profiles import REPO

BIG = 1e9


class Editor(QWidget):
    changed = Signal()

    def value(self):
        raise NotImplementedError

    def set_value(self, v) -> None:
        raise NotImplementedError


class BoolEditor(Editor):
    def __init__(self, spec: FieldSpec):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.box = QCheckBox()
        self.box.toggled.connect(self.changed)
        h.addWidget(self.box)
        h.addStretch(1)

    def value(self):
        return self.box.isChecked()

    def set_value(self, v) -> None:
        self.box.setChecked(bool(v))


class NumberEditor(Editor):
    def __init__(self, spec: FieldSpec, is_int: bool):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        m = spec.meta
        self.is_int = is_int
        self.odd = m.get('odd', False)
        if is_int:
            self.box = QSpinBox()
            self.box.setRange(int(m.get('min', -2**31 + 1)), int(m.get('max', 2**31 - 1)))
        else:
            self.box = QDoubleSpinBox()
            self.box.setDecimals(m.get('decimals', 4))
            self.box.setRange(m.get('min', -BIG), m.get('max', BIG))
            self.box.setSingleStep(m.get('step', 0.1))
        self.box.setKeyboardTracking(False)
        self.box.setMinimumWidth(120)
        self.box.valueChanged.connect(self.changed)
        h.addWidget(self.box)
        if m.get('unit'):
            h.addWidget(QLabel(m['unit']))
        self.warn = QLabel()
        self.warn.setStyleSheet('color: #c62828')
        h.addWidget(self.warn)
        h.addStretch(1)
        self.changed.connect(self._check)

    def _check(self) -> None:
        v = self.value()
        self.warn.setText('must be odd (or 0 = off)' if self.odd and v and int(v) % 2 == 0 else '')

    def value(self):
        return int(self.box.value()) if self.is_int else float(self.box.value())

    def set_value(self, v) -> None:
        self.box.setValue(v)
        self._check()

    def problem(self) -> str | None:
        return self.warn.text() or None


class OptionalEditor(Editor):
    """Wraps another editor with a 'none' checkbox (Optional[...] fields)."""

    def __init__(self, inner: Editor):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.none = QCheckBox('none')
        self.inner = inner
        h.addWidget(self.none)
        h.addWidget(inner, 1)
        self.none.toggled.connect(lambda on: inner.setEnabled(not on))
        self.none.toggled.connect(self.changed)
        inner.changed.connect(self.changed)

    def value(self):
        return None if self.none.isChecked() else self.inner.value()

    def set_value(self, v) -> None:
        self.none.setChecked(v is None)
        if v is not None:
            self.inner.set_value(v)

    def problem(self) -> str | None:
        # 'none' ticked: the (empty, disabled) inner editor is not the value
        if self.none.isChecked():
            return None
        return self.inner.problem() if hasattr(self.inner, 'problem') else None


class ChoiceEditor(Editor):
    def __init__(self, spec: FieldSpec):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.box = QComboBox()
        for c in spec.choices:
            self.box.addItem(str(c), c)
        self.box.currentIndexChanged.connect(self.changed)
        h.addWidget(self.box)
        h.addStretch(1)

    def value(self):
        return self.box.currentData()

    def set_value(self, v) -> None:
        i = self.box.findData(v)
        if i < 0:  # a value the table doesn't know: keep it selectable
            self.box.addItem(str(v), v)
            i = self.box.count() - 1
        self.box.setCurrentIndex(i)


class TextEditor(Editor):
    def __init__(self, spec: FieldSpec):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        self.edit.textChanged.connect(self.changed)
        h.addWidget(self.edit, 1)
        self.kind = spec.meta.get('path')
        # folder (repo-relative) that relative values are resolved against: the
        # repo root for most paths, grid_preperation/ for marker_template_path
        self.base = REPO / spec.meta.get('path_base', '')
        self.optional = spec.optional  # empty text = None (shown as an empty box)
        if self.optional:
            self.edit.setPlaceholderText('(none)')
        if self.kind:
            b = QToolButton(text='…')
            b.clicked.connect(self._browse)
            h.addWidget(b)

    def _browse(self) -> None:
        start = self.edit.text() or str(self.base)
        start = start if Path(start).is_absolute() else str(self.base / start)
        if self.kind == 'dir':
            p = QFileDialog.getExistingDirectory(self, 'Choose folder', start)
        else:
            p, _ = QFileDialog.getOpenFileName(self, 'Choose file', start)
        if p:
            try:  # keep relative paths relative, like the hand-written configs
                p = str(Path(p).resolve().relative_to(self.base.resolve())).replace('\\', '/')
            except ValueError:
                pass
            self.edit.setText(p)

    def value(self):
        text = self.edit.text()
        return None if (self.optional and not text) else text

    def set_value(self, v) -> None:
        self.edit.setText('' if v is None else str(v))


class JsonEditor(Editor):
    def __init__(self, spec: FieldSpec):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.edit = QPlainTextEdit()
        self.edit.setMaximumHeight(90)
        self.edit.textChanged.connect(self.changed)
        self.warn = QLabel()
        self.warn.setStyleSheet('color: #c62828')
        v.addWidget(self.edit)
        v.addWidget(self.warn)
        self._last = None

    def value(self):
        try:
            self._last = json.loads(self.edit.toPlainText())
            self.warn.setText('')
        except json.JSONDecodeError as e:
            self.warn.setText(f'not valid JSON: {e.msg}')
        return self._last

    def set_value(self, v) -> None:
        self._last = v
        self.edit.setPlainText(json.dumps(v))

    def problem(self) -> str | None:
        self.value()
        return self.warn.text() or None


# --------------------------------------------------------------- ranges --

RANGE_AXES = {
    'HSVRange': (('h', 'H', 360.0, '°'), ('s', 'S', 100.0, '%'), ('v', 'V', 100.0, '%')),
    'RGBRange': (('r', 'R', 255.0, ''), ('g', 'G', 255.0, ''), ('b', 'B', 255.0, '')),
}


PICK_PERCENTILES = (2, 98)


def pixel_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:
    """One pixel's HSV in the config scale (H 0-360, S/V 0-100), by the same
    cv2 conversion HSVRange.in_range uses (H in OpenCV's 2 deg steps)."""
    import cv2
    h, s, v = cv2.cvtColor(np.uint8([[[r, g, b]]]), cv2.COLOR_RGB2HSV)[0, 0]
    return float(h) * 2.0, round(float(s) * 100.0 / 255.0, 1), round(float(v) * 100.0 / 255.0, 1)


def _hue_range(h_cv: np.ndarray) -> tuple[float, float]:
    """(h_min, h_max) in degrees over OpenCV hues (0-179, 2 deg steps), taken
    around the hue CIRCLE: the cut goes in the widest hue gap no selected
    pixel uses, so a red selection (hues near both 0 and 360) gives a range
    that wraps through 0 (h_min > h_max) instead of 0-360, which would match
    every hue. No hues (all grey) or no gap -> the full circle."""
    if h_cv.size == 0:
        return 0.0, 360.0
    used = np.bincount(h_cv.astype(int), minlength=180) > 0
    if used.all():
        return 0.0, 360.0
    # the widest circular run of unused hues; the selection starts right after it
    best_len, best_end, run = 0, 0, 0
    for i in range(360):
        if not used[i % 180]:
            run += 1
            if run > best_len:
                best_len, best_end = run, i % 180
        else:
            run = 0
    start = (best_end + 1) % 180
    rot = (h_cv.astype(float) - start) % 180
    lo, hi = np.percentile(rot, PICK_PERCENTILES)
    h_min, h_max = ((lo + start) % 180) * 2, ((hi + start) % 180) * 2
    return round(float(h_min), 1), round(float(h_max), 1)


def _region_range(img_rgb: np.ndarray, kind: str) -> dict[str, float]:
    """min/max per channel over an RGB region, in the config's own scale
    (HSV: H 0-360, S/V 0-100 -- the common-scale convention). Uses the
    2nd-98th percentile so a few stray pixels don't stretch the range.

    HSV is measured with the SAME conversion HSVRange.in_range uses
    (cv2.COLOR_*2HSV: H 0-179 in 2 deg steps, S/V 0-255), only rescaled, so a
    picked range converts back to exactly the OpenCV bounds of the pixels
    picked. (An earlier version used COLOR_RGB2HSV_FULL, H 0-255: its hues
    don't land on the pipeline's 2 deg grid, and about 1 pick in 6 missed the
    very colour that was clicked.) Hue is circular (see _hue_range), and only
    pixels with a defined hue count for it: OpenCV gives grey (S=0) and black
    (V=0) pixels H=0, which would drag the range towards red."""
    import cv2

    px = np.asarray(img_rgb).reshape(-1, 3).astype(np.uint8)
    out = {}
    if kind == 'RGBRange':
        for i, n in enumerate(('r', 'g', 'b')):
            lo, hi = np.percentile(px[:, i].astype(float), PICK_PERCENTILES)
            out[f'{n}_min'], out[f'{n}_max'] = round(float(lo), 1), round(float(hi), 1)
        return out
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    has_hue = (hsv[:, 1] > 0) & (hsv[:, 2] > 0)
    out['h_min'], out['h_max'] = _hue_range(hsv[has_hue, 0])
    for i, n in ((1, 's'), (2, 'v')):
        lo, hi = np.percentile(hsv[:, i].astype(float) * 100.0 / 255.0, PICK_PERCENTILES)
        out[f'{n}_min'], out[f'{n}_max'] = round(float(lo), 1), round(float(hi), 1)
    return out


class _PickView(QGraphicsView):
    """Zoomable image. Wheel = zoom, right/middle drag = pan, left drag =
    select a rectangle (a click selects a 5x5 px square). Rectangles are in
    image pixels."""
    picked = Signal(QRectF, bool)   # rect in image px, add (Shift held)
    hovered = Signal(QPointF)       # mouse position in image px (sampler)

    def __init__(self, pixmap: QPixmap):
        super().__init__()
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setScene(QGraphicsScene(self))
        self.item = self.scene().addPixmap(pixmap)
        self.overlay = self.scene().addPixmap(QPixmap())
        self.overlay.setZValue(1)
        self.marker_overlay = self.scene().addPixmap(QPixmap())   # "Show markers", under the match overlay
        self.marker_overlay.setZValue(0.5)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor('#202020'))
        self._start: QPointF | None = None
        self._pan: QPoint | None = None
        self._live = None
        self.rects: list = []

    def fit(self) -> None:
        self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def zoom(self, f: float) -> None:
        self.scale(f, f)

    def wheelEvent(self, e) -> None:
        zoom_at(self, wheel_factor(e), e.position())

    def mousePressEvent(self, e) -> None:
        if e.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan = e.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() == Qt.MouseButton.LeftButton:
            self._start = self.mapToScene(e.position().toPoint())
            self._live = self.scene().addRect(QRectF(self._start, self._start), QPen(QColor('#00e5ff'), 0))
            self._live.setZValue(2)

    def mouseMoveEvent(self, e) -> None:
        self.hovered.emit(self.mapToScene(e.position().toPoint()))
        if self._pan is not None:
            d = e.position().toPoint() - self._pan
            self._pan = e.position().toPoint()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
        elif self._start is not None and self._live is not None:
            self._live.setRect(QRectF(self._start, self.mapToScene(e.position().toPoint())).normalized())

    def mouseReleaseEvent(self, e) -> None:
        if self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        if self._start is None or self._live is None:
            return
        r = self._live.rect()
        if r.width() < 2 and r.height() < 2:   # a click: a 5x5 px square around it
            r = QRectF(r.center().x() - 2.5, r.center().y() - 2.5, 5, 5)
            self._live.setRect(r)
        add = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        live, self._live, self._start = self._live, None, None
        self.scene().removeItem(live)
        self.picked.emit(r, add)

    def mark(self, r: QRectF, add: bool) -> None:
        """Draw a selected rectangle (replacing the others unless add)."""
        if not add:
            self.clear_marks()
        it = self.scene().addRect(r, QPen(QColor('#00e5ff'), 0))
        it.setZValue(2)
        self.rects.append(it)

    def clear_marks(self) -> None:
        for it in self.rects:
            self.scene().removeItem(it)
        self.rects = []


PICK_HELP = (
    "<b>How the range is picked:</b> drag a rectangle over the colour you want (a click takes a 5×5 px spot). "
    "<b>Shift</b>+drag adds more regions. For each channel ({chans}) the range is the 2nd–98th percentile of "
    "all selected pixels, so a few stray pixels don't stretch it. "
    "<b>Wheel</b> zooms, <b>right-drag</b> pans. Tick <i>Show matching pixels</i> to see what the range "
    "catches in the whole image, and <i>Show markers</i> to shade what flake detection removes as "
    "markers (with the Flake detection tab's current values).")

def marker_masks_rgb(array_rgb: np.ndarray, config):
    """(marker pixels, dilation ring) of an RGB image, as
    flake_detection.detector.marker_masks; None when marker removal is off."""
    import cv2
    from flake_detection.detector import marker_masks
    return marker_masks(cv2.cvtColor(array_rgb, cv2.COLOR_RGB2BGR), config)


class PickFromImageDialog(QDialog):
    """Eyedropper: select one or more regions of a sample image to set the range."""

    def __init__(self, parent, kind: str, image_path: Path, cls=None):
        super().__init__(parent)
        self.kind, self.cls = kind, cls
        self.result_range: dict | None = None
        self.pixels: list[np.ndarray] = []
        v = QVBoxLayout(self)
        chans = 'H, S, V' if kind == 'HSVRange' else 'R, G, B'
        help_ = QLabel(PICK_HELP.format(chans=chans))
        help_.setWordWrap(True)
        v.addWidget(help_)
        self.view = _PickView(QPixmap())
        self.view.picked.connect(self.select)
        bar = QHBoxLayout()
        for text, fn in (('Zoom +', lambda: self.view.zoom(1.25)), ('Zoom −', lambda: self.view.zoom(0.8)),
                         ('Fit', self.view.fit), ('1:1', self.view.resetTransform),
                         ('Clear selection', self._clear), ('Other image…', self._other_image)):
            b = QPushButton(text)
            b.setAutoDefault(False)   # Enter must not press Zoom + (it accepts the range)
            b.clicked.connect(fn)
            bar.addWidget(b)
        self.show_mask = QCheckBox('Show matching pixels')
        self.show_mask.toggled.connect(self._update_overlay)
        self.show_mask.setEnabled(cls is not None)
        bar.addWidget(self.show_mask)
        self.show_markers = QCheckBox('Show markers')
        self.show_markers.setToolTip('Shade (alpha 0.5) every pixel flake detection removes as a marker: '
                                     'marker colour + bright crosshair arms, dilated. Uses the Flake '
                                     'detection tab\'s current values.')
        self.show_markers.toggled.connect(self._update_marker_overlay)
        bar.addWidget(self.show_markers)
        bar.addStretch(1)
        v.addLayout(bar)
        v.addWidget(self.view, 1)
        # colour sampler: the pixel under the mouse
        samp = QHBoxLayout()
        self.sample_swatch = QLabel()
        self.sample_swatch.setFixedSize(26, 26)
        self.sample_swatch.setStyleSheet('background: #444; border: 1px solid #888')
        samp.addWidget(self.sample_swatch)
        self.sample_label = QLabel('Move the mouse over the image to read a pixel.')
        self.sample_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.sample_label.setStyleSheet('font-family: Consolas, monospace')
        self.sample_label.setToolTip('HSV in the config scale (H 0–360°, S/V 0–100%), measured the same way '
                                     'the pipeline measures it, so it can be typed straight into a range.')
        samp.addWidget(self.sample_label, 1)
        v.addLayout(samp)
        self.view.hovered.connect(self.sample)
        sw = QHBoxLayout()
        self.swatches: dict[str, QLabel] = {}
        for key, title in (('min', 'Range min'), ('mean', 'Selection mean'), ('max', 'Range max')):
            box = QVBoxLayout()
            s = QLabel()
            s.setFixedSize(110, 56)
            box.addWidget(s)
            box.addWidget(QLabel(title), 0, Qt.AlignmentFlag.AlignHCenter)
            self.swatches[key] = s
            sw.addLayout(box)
        self.grad = QLabel()
        self.grad.setFixedHeight(56)
        self.grad.setMinimumWidth(200)
        gbox = QVBoxLayout()
        gbox.addWidget(self.grad)
        gbox.addWidget(QLabel('min → max'), 0, Qt.AlignmentFlag.AlignHCenter)
        sw.addLayout(gbox, 1)
        self.use_btn = QPushButton('✔  Use this range')
        self.use_btn.setMinimumHeight(56)
        self.use_btn.setStyleSheet('QPushButton { font-weight: bold; padding: 0 18px; background: #2e7d32; '
                                   'color: white; border-radius: 4px } '
                                   'QPushButton:disabled { background: #9e9e9e }')
        self.use_btn.setToolTip('Put this range into the field and close (Enter)')
        self.use_btn.setDefault(True)
        self.use_btn.clicked.connect(self.accept)
        sw.addWidget(self.use_btn)
        v.addLayout(sw)
        self.info = QLabel()
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.info)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Use this range')
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setAutoDefault(False)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v.addWidget(self.buttons)
        # fit the screen, so the buttons are never off its bottom edge
        scr = self.screen().availableGeometry() if self.screen() else None
        w, h = (min(1250, int(scr.width() * 0.9)), min(950, int(scr.height() * 0.88))) if scr else (1250, 950)
        self.resize(w, h)
        self._load(image_path)

    def _load(self, image_path: Path) -> None:
        self.image_path = Path(image_path)
        self.setWindowTitle(f'Pick a colour range — {self.image_path.name}')
        img = QImage(str(image_path)).convertToFormat(QImage.Format.Format_RGB888)
        self.array = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())[
            :, :img.width() * 3].reshape(img.height(), img.width(), 3).copy()
        self.view.item.setPixmap(QPixmap.fromImage(img))
        self.view.scene().setSceneRect(QRectF(0, 0, img.width(), img.height()))
        self._clear()
        self._update_marker_overlay()
        self.view.fit()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.view.fit()

    def _other_image(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, 'Sample image', str(self.image_path.parent),
                                           'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)')
        if p:
            RangeEditor.sample_image = Path(p)
            self._load(Path(p))

    def _clear(self) -> None:
        self.view.clear_marks()
        self.pixels = []
        self.result_range = None
        self.info.setText('Nothing selected yet.')
        for s in self.swatches.values():
            s.setStyleSheet('background: #444; border: 1px solid #888')
        self.grad.setStyleSheet('border: 1px solid #888')
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        self.use_btn.setEnabled(False)
        self._update_overlay()

    def select(self, r: QRectF, add: bool = False) -> None:
        """Select a region in image px (what a mouse drag does; Shift = add)."""
        h, w = self.array.shape[:2]
        x0, y0 = max(0, int(math.floor(r.left()))), max(0, int(math.floor(r.top())))
        x1, y1 = min(w, int(math.ceil(r.right()))), min(h, int(math.ceil(r.bottom())))
        if x1 <= x0 or y1 <= y0:
            return
        if not add:
            self.pixels = []
        self.view.mark(QRectF(x0, y0, x1 - x0, y1 - y0), add)
        self.pixels.append(self.array[y0:y1, x0:x1].reshape(-1, 3))
        px = np.concatenate(self.pixels)
        rr = self.result_range = _region_range(px, self.kind)
        names = ('h', 's', 'v') if self.kind == 'HSVRange' else ('r', 'g', 'b')
        n = len(self.pixels)
        self.info.setText('   '.join(f"{c.upper()} {rr[c + '_min']:g}–{rr[c + '_max']:g}" for c in names)
                          + f"     ({len(px)} px in {n} region{'s' if n > 1 else ''})")
        lo, hi = range_colors(self.kind, rr)
        mean = QColor(*[int(c) for c in px.mean(0)])
        for key, c in (('min', lo), ('mean', mean), ('max', hi)):
            self.swatches[key].setStyleSheet(f'background: {c.name()}; border: 1px solid #888')
            self.swatches[key].setToolTip(c.name())
        self.grad.setStyleSheet(
            f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {lo.name()}, stop:1 {hi.name()});"
            "border: 1px solid #888")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)
        self.use_btn.setEnabled(True)
        self._update_overlay()

    def sample(self, p: QPointF) -> None:
        """Show the pixel at image position p (what hovering does)."""
        h, w = self.array.shape[:2]
        x, y = int(math.floor(p.x())), int(math.floor(p.y()))
        if not (0 <= x < w and 0 <= y < h):
            self.sample_label.setText('(outside the image)')
            self.sample_swatch.setStyleSheet('background: #444; border: 1px solid #888')
            return
        r, g, b = (int(c) for c in self.array[y, x])
        hh, ss, vv = pixel_hsv(r, g, b)
        self.sample_label.setText(f'x {x:>5}  y {y:>5}    RGB {r:>3}, {g:>3}, {b:>3}    '
                                  f'HSV {hh:5.1f}°, {ss:5.1f}%, {vv:5.1f}%    #{r:02x}{g:02x}{b:02x}')
        self.sample_swatch.setStyleSheet(f'background: #{r:02x}{g:02x}{b:02x}; border: 1px solid #888')

    def _update_overlay(self) -> None:
        if not (self.show_mask.isChecked() and self.result_range and self.cls is not None):
            self.view.overlay.setPixmap(QPixmap())
            return
        import cv2
        mask = self.cls(**self.result_range).in_range(cv2.cvtColor(self.array, cv2.COLOR_RGB2BGR))
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[mask > 0] = (0, 229, 255, 150)
        q = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self.view.overlay.setPixmap(QPixmap.fromImage(q))


    def _update_marker_overlay(self) -> None:
        self.view.marker_overlay.setPixmap(QPixmap())
        if not self.show_markers.isChecked():
            return
        config = RangeEditor.detection_config()
        if config is None or not config.marker_removal_enabled:
            self.info.setText('No marker pixels to show: marker removal is off, or the Flake detection '
                              'values are not valid.')
            return
        from flake_detection.detector import MARKER_RING_ALPHA, MARKER_SHADE_ALPHA, MARKER_SHADE_BGR
        core, ring = marker_masks_rgb(self.array, config)
        h, w = core.shape
        rgba = np.zeros((h, w, 4), np.uint8)
        b, g, r = MARKER_SHADE_BGR   # same shading as the review window (shade_markers)
        rgba[ring > 0] = (r, g, b, round(255 * MARKER_RING_ALPHA))
        rgba[core > 0] = (r, g, b, round(255 * MARKER_SHADE_ALPHA))
        q = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self.view.marker_overlay.setPixmap(QPixmap.fromImage(q))


def range_colors(kind: str, v: dict) -> tuple[QColor, QColor]:
    """The colours at a range's min and max corners."""
    out = []
    for end in ('min', 'max'):
        if kind == 'HSVRange':
            out.append(QColor.fromHsvF(min(v[f'h_{end}'], 359.9) / 360.0, v[f's_{end}'] / 100.0,
                                       v[f'v_{end}'] / 100.0))
        else:
            out.append(QColor(int(v[f'r_{end}']), int(v[f'g_{end}']), int(v[f'b_{end}'])))
    return out[0], out[1]


class RangeEditor(Editor):
    """An RGBRange / HSVRange: min and max per channel, a preview swatch and
    an eyedropper. Values are in the config's own scale (HSV 0-360 / 0-100)."""

    sample_image: Path | None = None  # last image used by any eyedropper
    detection_config_source = None    # () -> DetectionConfig: the Flake detection form's values, for the
                                      # picker's "Show markers" (set by DetectTestTab)

    @staticmethod
    def detection_config():
        """The current DetectionConfig for the marker overlay, or None."""
        src = RangeEditor.detection_config_source
        if src is None:
            return None
        try:
            return src()
        except Exception:  # noqa: BLE001 -- an invalid form value just means no overlay
            return None

    def __init__(self, spec: FieldSpec):
        super().__init__()
        self.kind = spec.range_class
        self.cls = spec.base_type
        g = QHBoxLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        self.boxes: dict[str, QDoubleSpinBox] = {}
        for ch, label, top, unit in RANGE_AXES[self.kind]:
            g.addWidget(QLabel(f'{label}'))
            for end in ('min', 'max'):
                b = QDoubleSpinBox()
                b.setRange(0, top)
                b.setDecimals(1 if self.kind == 'HSVRange' else 0)
                b.setKeyboardTracking(False)
                tip = f'{label} {end} (0–{top:g}{unit})'
                if ch == 'h':
                    tip += ('\nHue is a circle (0° = 360° = red). H min > H max wraps through red: '
                            '340–20 is 340–360 plus 0–20.')
                b.setToolTip(tip)
                b.valueChanged.connect(self.changed)
                b.valueChanged.connect(self._paint_swatch)
                self.boxes[f'{ch}_{end}'] = b
                g.addWidget(b)
        self.swatch = QLabel()
        self.swatch.setFixedSize(90, 30)
        g.addWidget(self.swatch)
        pick = QPushButton('Pick from image…')
        pick.clicked.connect(self._pick)
        g.addWidget(pick)
        g.addStretch(1)

    def _paint_swatch(self) -> None:
        lo, hi = range_colors(self.kind, {k: b.value() for k, b in self.boxes.items()})
        self.swatch.setToolTip(f'min {lo.name()}  ->  max {hi.name()}')
        self.swatch.setStyleSheet(
            f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {lo.name()}, stop:1 {hi.name()});"
            "border: 1px solid #888")

    def _pick(self) -> None:
        img = RangeEditor.sample_image
        if img is None or not Path(img).exists():
            p, _ = QFileDialog.getOpenFileName(self, 'Sample image', str(REPO / 'flakes'),
                                               'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)')
            if not p:
                return
            img = RangeEditor.sample_image = Path(p)
        dlg = PickFromImageDialog(self, self.kind, Path(img), self.cls)
        if dlg.exec() and dlg.result_range:
            for k, val in dlg.result_range.items():
                self.boxes[k].setValue(val)

    def value(self):
        vals = {k: b.value() for k, b in self.boxes.items()}
        if self.kind == 'RGBRange':
            vals = {k: int(round(v)) for k, v in vals.items()}
        return self.cls(**vals)

    def set_value(self, v) -> None:
        d = dataclasses.asdict(v)
        for k, b in self.boxes.items():
            b.blockSignals(True)
            b.setValue(d[k])
            b.blockSignals(False)
        self._paint_swatch()
        self.changed.emit()


class _RangeSpec:
    """The two things RangeEditor reads from a FieldSpec, for one list item."""

    def __init__(self, cls):
        self.base_type = cls
        self.range_class = cls.__name__


class RangeListEditor(Editor):
    """A list[RGBRange] / list[HSVRange]: one RangeEditor per range, each with
    a remove button, and "Add range…", which opens the colour picker and adds
    the range picked there (cancel adds nothing)."""

    def __init__(self, spec: FieldSpec):
        super().__init__()
        self.cls = spec.range_list_class
        self.kind = self.cls.__name__
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.rows_box = QVBoxLayout()
        self.rows_box.setContentsMargins(0, 0, 0, 0)
        v.addLayout(self.rows_box)
        h = QHBoxLayout()
        self.add_btn = QPushButton('+ Add range…')
        self.add_btn.setToolTip('Pick another flake colour from an image; it is added as one more range '
                                '(a pixel matches if it is inside any of the ranges).')
        self.add_btn.clicked.connect(self._add_picked)
        h.addWidget(self.add_btn)
        self.count_label = QLabel()
        self.count_label.setStyleSheet('color: #666')
        h.addWidget(self.count_label)
        h.addStretch(1)
        v.addLayout(h)
        self.items: list[tuple[QWidget, RangeEditor]] = []
        self._update_count()

    def _add_row(self, value) -> RangeEditor:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        ed = RangeEditor(_RangeSpec(self.cls))
        ed.set_value(value)
        ed.changed.connect(self.changed)
        rm = QToolButton()          # first, so it stays in view when the row is wider than the form
        rm.setText('✕')
        rm.setToolTip('Remove this range')
        rm.clicked.connect(lambda: self._remove(row))
        h.addWidget(rm)
        h.addWidget(ed, 1)
        self.rows_box.addWidget(row)
        self.items.append((row, ed))
        self._update_count()
        return ed

    def _remove(self, row: QWidget) -> None:
        self.items = [(w, e) for w, e in self.items if w is not row]
        row.setParent(None)
        row.deleteLater()
        self._update_count()
        self.changed.emit()

    def _update_count(self) -> None:
        n = len(self.items)
        self.count_label.setText('no extra ranges' if n == 0 else f'{n} extra range{"s" if n > 1 else ""}')

    def add_range(self, value) -> None:
        self._add_row(value)
        self.changed.emit()

    def _add_picked(self) -> None:
        img = RangeEditor.sample_image
        if img is None or not Path(img).exists():
            p, _ = QFileDialog.getOpenFileName(self, 'Sample image', str(REPO / 'flakes'),
                                               'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)')
            if not p:
                return
            img = RangeEditor.sample_image = Path(p)
        dlg = PickFromImageDialog(self, self.kind, Path(img), self.cls)
        if dlg.exec() and dlg.result_range:
            vals = dict(dlg.result_range)
            if self.kind == 'RGBRange':
                vals = {k: int(round(x)) for k, x in vals.items()}
            self.add_range(self.cls(**vals))

    def value(self):
        return [ed.value() for _, ed in self.items]

    def set_value(self, v) -> None:
        for w, _ in self.items:
            w.setParent(None)
            w.deleteLater()
        self.items = []
        for r in v or []:
            self._add_row(r)
        self._update_count()
        self.changed.emit()


def make_editor(spec: FieldSpec) -> Editor:
    bt = spec.base_type
    if spec.range_class:
        ed: Editor = RangeEditor(spec)
    elif spec.range_list_class is not None:
        ed = RangeListEditor(spec)
    elif spec.meta.get('widget') == 'json' or bt in (list, dict) or getattr(bt, '__origin__', None) in (list, dict):
        ed = JsonEditor(spec)
    elif spec.choices:
        ed = ChoiceEditor(spec)
    elif bt is bool:
        ed = BoolEditor(spec)
    elif bt is int:
        ed = NumberEditor(spec, is_int=True)
    elif bt is float:
        ed = NumberEditor(spec, is_int=False)
    else:
        ed = TextEditor(spec)
    if spec.optional and not isinstance(ed, TextEditor):
        ed = OptionalEditor(ed)
    return ed
