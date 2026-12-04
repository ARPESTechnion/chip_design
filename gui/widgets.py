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
from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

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
        self.optional = spec.optional  # empty text = None (shown as an empty box)
        if self.optional:
            self.edit.setPlaceholderText('(none)')
        if self.kind:
            b = QToolButton(text='…')
            b.clicked.connect(self._browse)
            h.addWidget(b)

    def _browse(self) -> None:
        start = self.edit.text() or str(REPO)
        start = start if Path(start).is_absolute() else str(REPO / start)
        if self.kind == 'dir':
            p = QFileDialog.getExistingDirectory(self, 'Choose folder', start)
        else:
            p, _ = QFileDialog.getOpenFileName(self, 'Choose file', start)
        if p:
            try:  # keep repo-relative paths relative, like the hand-written configs
                p = str(Path(p).resolve().relative_to(REPO)).replace('\\', '/')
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


def _region_range(img_rgb: np.ndarray, kind: str) -> dict[str, float]:
    """min/max per channel over an RGB region, in the config's own scale
    (HSV: H 0-360, S/V 0-100 -- the common-scale convention). Uses the
    2nd-98th percentile so a few stray pixels don't stretch the range."""
    import cv2

    px = img_rgb.reshape(-1, 3).astype(np.uint8)
    if kind == 'RGBRange':
        vals = px.astype(float)
        names = ('r', 'g', 'b')
    else:
        hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV_FULL).reshape(-1, 3).astype(float)
        vals = np.stack([hsv[:, 0] * 360.0 / 256.0, hsv[:, 1] * 100.0 / 255.0, hsv[:, 2] * 100.0 / 255.0], 1)
        names = ('h', 's', 'v')
    out = {}
    for i, n in enumerate(names):
        lo, hi = np.percentile(vals[:, i], [2, 98])
        out[f'{n}_min'], out[f'{n}_max'] = round(float(lo), 1), round(float(hi), 1)
    return out


class _PickCanvas(QLabel):
    """Shows an image; drag a rectangle (or click) to select a region."""
    picked = Signal(QRect)

    def __init__(self, pixmap: QPixmap):
        super().__init__()
        self.setPixmap(pixmap)
        self.setFixedSize(pixmap.size())
        self._start: QPoint | None = None
        self._rect: QRect | None = None

    def mousePressEvent(self, e) -> None:
        self._start = e.position().toPoint()
        self._rect = QRect(self._start, QSize(1, 1))
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if self._start is not None:
            self._rect = QRect(self._start, e.position().toPoint()).normalized()
            self.update()

    def mouseReleaseEvent(self, e) -> None:
        if self._rect is not None:
            r = self._rect
            if r.width() < 3 and r.height() < 3:  # a click: a small square around it
                r = QRect(r.center() - QPoint(2, 2), QSize(5, 5))
            self.picked.emit(r)
        self._start = None

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if self._rect is not None:
            p = QPainter(self)
            p.setPen(QPen(QColor('#00e5ff'), 2))
            p.drawRect(self._rect)


class PickFromImageDialog(QDialog):
    """Eyedropper: drag over a region of a sample image to set the range."""

    def __init__(self, parent, kind: str, image_path: Path):
        super().__init__(parent)
        self.setWindowTitle(f'Pick a colour range from {image_path.name}')
        self.kind = kind
        img = QImage(str(image_path)).convertToFormat(QImage.Format.Format_RGB888)
        self.scale = min(1.0, 1100 / max(1, img.width()), 750 / max(1, img.height()))
        shown = img.scaled(int(img.width() * self.scale), int(img.height() * self.scale),
                           Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        ptr = img.constBits()
        self.array = np.frombuffer(ptr, np.uint8).reshape(img.height(), img.bytesPerLine())[:, :img.width() * 3] \
            .reshape(img.height(), img.width(), 3).copy()
        self.result_range: dict | None = None
        v = QVBoxLayout(self)
        v.addWidget(QLabel('Drag a rectangle over the colour you want (e.g. the flake, or bare substrate).'))
        canvas = _PickCanvas(QPixmap.fromImage(shown))
        canvas.picked.connect(self._picked)
        scroll = QScrollArea()
        scroll.setWidget(canvas)
        v.addWidget(scroll, 1)
        self.info = QLabel(' ')
        v.addWidget(self.info)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)
        v.addWidget(self.buttons)
        self.resize(min(1200, shown.width() + 60), min(900, shown.height() + 140))

    def _picked(self, r: QRect) -> None:
        s = self.scale
        x0, y0 = max(0, int(r.left() / s)), max(0, int(r.top() / s))
        x1, y1 = min(self.array.shape[1], int(math.ceil((r.right() + 1) / s))), \
            min(self.array.shape[0], int(math.ceil((r.bottom() + 1) / s)))
        if x1 <= x0 or y1 <= y0:
            return
        self.result_range = _region_range(self.array[y0:y1, x0:x1], self.kind)
        self.info.setText('  '.join(f"{k} {v:g}" for k, v in self.result_range.items())
                          + f"   ({(x1 - x0) * (y1 - y0)} px)")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(True)


class RangeEditor(Editor):
    """An RGBRange / HSVRange: min and max per channel, a preview swatch and
    an eyedropper. Values are in the config's own scale (HSV 0-360 / 0-100)."""

    sample_image: Path | None = None  # last image used by any eyedropper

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
                b.setToolTip(f'{label} {end} (0–{top:g}{unit})')
                b.valueChanged.connect(self.changed)
                b.valueChanged.connect(self._paint_swatch)
                self.boxes[f'{ch}_{end}'] = b
                g.addWidget(b)
        self.swatch = QLabel()
        self.swatch.setFixedSize(46, 22)
        g.addWidget(self.swatch)
        pick = QPushButton('Pick from image…')
        pick.clicked.connect(self._pick)
        g.addWidget(pick)
        g.addStretch(1)

    def _paint_swatch(self) -> None:
        v = {k: b.value() for k, b in self.boxes.items()}
        cols = []
        for end in ('min', 'max'):
            if self.kind == 'HSVRange':
                c = QColor.fromHsvF(min(v[f'h_{end}'], 359.9) / 360.0, v[f's_{end}'] / 100.0, v[f'v_{end}'] / 100.0)
            else:
                c = QColor(int(v[f'r_{end}']), int(v[f'g_{end}']), int(v[f'b_{end}']))
            cols.append(c.name())
        self.swatch.setStyleSheet(
            f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {cols[0]}, stop:1 {cols[1]});"
            "border: 1px solid #888")

    def _pick(self) -> None:
        start = str(RangeEditor.sample_image or REPO / 'flakes')
        p, _ = QFileDialog.getOpenFileName(self, 'Sample image', start, 'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)')
        if not p:
            return
        RangeEditor.sample_image = Path(p)
        dlg = PickFromImageDialog(self, self.kind, Path(p))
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


def make_editor(spec: FieldSpec) -> Editor:
    bt = spec.base_type
    if spec.range_class:
        ed: Editor = RangeEditor(spec)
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
