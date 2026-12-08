"""
"Make marker template…": cut a new crosshair template for grid prep's
marker detection out of an image of the grid.

The result has the same format as grid_preperation/crosshair_template.png
and TaS2005_marker_template.png: a single-channel PNG, marker white (255)
on black (0). Grid prep correlates it, pixel for pixel and without any
rescaling, against a binary mask of each image (markers._find_whole_template_candidates),
so the template must be:

- the marker as the pipeline's mask sees it: white where the marker is
  brighter than the substrate (markers._otsu_v_mask, Otsu on HSV V);
- at the pixel scale of the dataset's images. A crop from one of the
  dataset's own images already is; an image at another magnification is
  rescaled by (marker spacing in the dataset's images) / (marker spacing in
  this image), both in px -- adjacent markers are grid_pitch_um apart, so no
  microscope calibration is needed. Non-square pixels get their own Y factor.

The preview marks the core the pipeline will measure in it
(markers.template_core_offset_of); "Test on a dataset image…" runs the
real marker detection with the new template.
"""

from __future__ import annotations

import dataclasses
import math
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGraphicsScene,
    QGraphicsView, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton, QScrollArea,
    QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from .image_view import bgr_to_qimage, wheel_factor, zoom_at
from .services.profiles import REPO

IMAGES = 'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)'
TEMPLATE_DIR = REPO / 'grid_preperation'   # where marker_template_path is resolved (markers._TEMPLATE_DIR)

HELP = (
    "<b>How to make a template</b><ol style='margin-left:-20px'>"
    "<li>Open an image with the marker in it. Best: one of <i>this dataset's</i> flake images (same camera, "
    "objective and binning), so the template is already at the right pixel size.</li>"
    "<li>Check the mask: the marker must be <span style='color:#2e7d32'><b>green</b></span> (white in the template), "
    "the substrate not. The default (Otsu on brightness) is the mask the pipeline itself uses.</li>"
    "<li>Drag a rectangle around <b>one</b> marker: the whole cross with its arms and a small margin. Keep "
    "letters and dots out; whatever the rectangle cuts through is dropped.</li>"
    "<li>Another magnification? Set the scale in step 3.</li>"
    "<li><b>Test on a dataset image…</b>, then <b>Save template…</b>.</li></ol>"
    "Wheel zooms, right-drag pans."
)


def v_channel(bgr: np.ndarray) -> np.ndarray:
    """HSV V, the brightness the pipeline's Otsu mask splits (markers._otsu_v_mask)."""
    return bgr.max(axis=2) if bgr.ndim == 3 else bgr


def threshold(v: np.ndarray, t: int | None, invert: bool, blur_px: int) -> tuple[np.ndarray, int]:
    """(mask 0/255, threshold used); t None = Otsu, like the pipeline."""
    if blur_px > 0:
        k = blur_px * 2 + 1
        v = cv2.GaussianBlur(v, (k, k), 0)
    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if t is None:
        used, mask = cv2.threshold(v, 0, 255, mode | cv2.THRESH_OTSU)
    else:
        used, mask = cv2.threshold(v, int(t), 255, mode)
    return mask, int(used)


def clean(mask: np.ndarray, min_area: int, drop_edge: bool) -> np.ndarray:
    """Drop white regions smaller than min_area px and, with drop_edge, the
    regions the crop cuts through (letters and neighbours that cross the
    rectangle). Markers whose arms are separate from the core keep them."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    keep = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        if drop_edge and (x == 0 or y == 0 or x + bw == w or y + bh == h):
            continue
        keep.append(i)
    return np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)


def rescale(mask: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """Resize a binary mask and make it binary again."""
    if abs(fx - 1) < 1e-9 and abs(fy - 1) < 1e-9:
        return mask.copy()
    h, w = mask.shape
    size = (max(1, round(w * fx)), max(1, round(h * fy)))
    interp = cv2.INTER_AREA if fx * fy < 1 else cv2.INTER_LINEAR
    out = cv2.resize(mask, size, interpolation=interp)
    return np.where(out >= 128, 255, 0).astype(np.uint8)


def make_template(v: np.ndarray, crop: tuple[int, int, int, int], t: int | None = None, invert: bool = False,
                  blur_px: int = 0, min_area: int = 20, drop_edge: bool = False,
                  fx: float = 1.0, fy: float = 1.0) -> np.ndarray:
    """The template for crop (x, y, w, h) of brightness image v. Thresholded
    on the whole image (as the pipeline does on each image), then cropped,
    cleaned and rescaled."""
    mask, _ = threshold(v, t, invert, blur_px)
    x, y, w, h = crop
    return rescale(clean(mask[y:y + h, x:x + w], min_area, drop_edge), fx, fy)


class _ImageView(QGraphicsView):
    """Zoomable image. Wheel = zoom, right/middle drag = pan. Left button:
    drag a crop rectangle, or (measure mode) click two points."""
    cropped = Signal(QRectF)
    measured = Signal(float, float)     # dx, dy in image px

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = self.scene().addPixmap(QPixmap())
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor('#202020'))
        self.measuring = False
        self._start: QPointF | None = None
        self._pan = None
        self._live = None
        self.rect_item = None
        self._points: list[QPointF] = []
        self._marks: list = []

    def set_array(self, bgr: np.ndarray, fit: bool = False) -> None:
        self.item.setPixmap(QPixmap.fromImage(bgr_to_qimage(bgr)))
        self.scene().setSceneRect(self.item.boundingRect())
        if fit:
            self.fit()

    def fit(self) -> None:
        self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, e) -> None:
        zoom_at(self, wheel_factor(e), e.position())

    def set_measuring(self, on: bool) -> None:
        self.measuring = on
        self._points = []
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def show_rect(self, r: QRectF | None) -> None:
        if self.rect_item is not None:
            self.scene().removeItem(self.rect_item)
            self.rect_item = None
        if r is not None:
            self.rect_item = self.scene().addRect(r, QPen(QColor('#00e5ff'), 0))
            self.rect_item.setZValue(2)

    def _clear_marks(self) -> None:
        for it in self._marks:
            self.scene().removeItem(it)
        self._marks = []

    def mousePressEvent(self, e) -> None:
        if e.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan = e.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        p = self.mapToScene(e.position().toPoint())
        if self.measuring:
            if len(self._points) == 0:
                self._clear_marks()
            self._points.append(p)
            pen = QPen(QColor('#ffeb3b'), 0)
            r = 6 / max(1e-6, self.transform().m11())
            self._marks.append(self.scene().addEllipse(p.x() - r, p.y() - r, 2 * r, 2 * r, pen))
            if len(self._points) == 2:
                a, b = self._points
                self._marks.append(self.scene().addLine(a.x(), a.y(), b.x(), b.y(), pen))
                for it in self._marks:
                    it.setZValue(3)
                self.set_measuring(False)
                self.measured.emit(b.x() - a.x(), b.y() - a.y())
            return
        self._start = p
        self._live = self.scene().addRect(QRectF(p, p), QPen(QColor('#00e5ff'), 0))
        self._live.setZValue(2)

    def mouseMoveEvent(self, e) -> None:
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
            self.setCursor(Qt.CursorShape.CrossCursor if self.measuring else Qt.CursorShape.ArrowCursor)
            return
        if self._start is None or self._live is None:
            return
        r = self._live.rect()
        self.scene().removeItem(self._live)
        self._live, self._start = None, None
        if r.width() >= 4 and r.height() >= 4:
            self.cropped.emit(r)


class MeasureDialog(QDialog):
    """Click the centres of two adjacent markers in an image; gives their distance in px."""

    def __init__(self, parent, image_path: Path):
        super().__init__(parent)
        self.setWindowTitle(f'Marker spacing in {image_path.name}')
        self.distance: float | None = None
        v = QVBoxLayout(self)
        self.label = QLabel('Click the centres of two <b>horizontally adjacent</b> markers (e.g. AA and AB). '
                            'Wheel zooms, right-drag pans.')
        self.label.setWordWrap(True)
        v.addWidget(self.label)
        self.view = _ImageView()
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is not None:
            self.view.set_array(bgr)
        self.view.set_measuring(True)
        self.view.measured.connect(self._measured)
        v.addWidget(self.view, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = bb.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setEnabled(False)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        again = bb.addButton('Measure again', QDialogButtonBox.ButtonRole.ActionRole)
        again.clicked.connect(lambda: self.view.set_measuring(True))
        v.addWidget(bb)
        self.resize(1100, 800)
        QTimer.singleShot(0, self.view.fit)

    def _measured(self, dx: float, dy: float) -> None:
        self.distance = math.hypot(dx, dy)
        self.label.setText(f'Distance: <b>{self.distance:.1f} px</b> (Δx {dx:.1f}, Δy {dy:.1f}). '
                           'OK to use it, or Measure again.')
        self.ok.setEnabled(True)


class MarkerTemplateDialog(QDialog):
    def __init__(self, parent=None, grid_cfg=None, detection_cfg_path: Path | None = None,
                 dataset_dir: Path | None = None, image: Path | None = None, name: str = 'marker_template.png'):
        super().__init__(parent)
        self.setWindowTitle('Make a marker template')
        self.grid_cfg = grid_cfg
        self.detection_cfg_path = detection_cfg_path
        self.dataset_dir = Path(dataset_dir) if dataset_dir else None
        self.default_name = name
        self.bgr: np.ndarray | None = None
        self.v: np.ndarray | None = None
        self.image_path: Path | None = None
        self.crop: tuple[int, int, int, int] | None = None
        self.template: np.ndarray | None = None
        self.core: tuple[float, float] | None = None
        self.saved_path: Path | None = None
        self._timer = QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self.update_preview)

        h = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        intro = QLabel(HELP)
        intro.setWordWrap(True)
        lv.addWidget(intro)

        g1 = QGroupBox('1. Image')
        f1 = QFormLayout(g1)
        row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        row.addWidget(self.path_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(self._browse)
        row.addWidget(b)
        f1.addRow(row)
        lv.addWidget(g1)

        g2 = QGroupBox('2. Mask')
        f2 = QFormLayout(g2)
        self.otsu = QCheckBox('automatic (Otsu on brightness, as the pipeline)')
        self.otsu.setChecked(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 255)
        self.t_spin = QSpinBox()
        self.t_spin.setRange(0, 255)
        self.slider.valueChanged.connect(self.t_spin.setValue)
        self.t_spin.valueChanged.connect(self.slider.setValue)
        self.slider.setEnabled(False)
        self.t_spin.setEnabled(False)
        trow = QHBoxLayout()
        trow.addWidget(self.slider, 1)
        trow.addWidget(self.t_spin)
        f2.addRow('Threshold', self.otsu)
        f2.addRow('', trow)
        self.invert = QCheckBox('marker darker than the substrate')
        f2.addRow('Invert', self.invert)
        self.blur = QSpinBox()
        self.blur.setRange(0, 20)
        self.blur.setSuffix(' px')
        f2.addRow('Blur', self.blur)
        self.min_area = QSpinBox()
        self.min_area.setRange(0, 1_000_000)
        self.min_area.setValue(20)
        self.min_area.setSuffix(' px²')
        self.min_area.setToolTip('Inside the crop, drop white specks smaller than this')
        f2.addRow('Remove specks', self.min_area)
        self.drop_edge = QCheckBox('Drop regions the rectangle cuts (letters, neighbours)')
        self.drop_edge.setChecked(True)
        self.drop_edge.setToolTip('Crop the whole marker with a margin: whatever crosses the rectangle edge is '
                                  'removed, and the marker (arms included, even if separate) stays.')
        f2.addRow(self.drop_edge)
        self.show_mask = QCheckBox('Show the mask instead of the image')
        f2.addRow(self.show_mask)
        lv.addWidget(g2)

        g3 = QGroupBox('3. Scale')
        v3 = QVBoxLayout(g3)
        self.same = QRadioButton('Same scale as the dataset images')
        self.same.setToolTip('A flake image of this dataset (same camera, objective and binning): keep its pixels')
        self.other = QRadioButton('Different magnification or camera: rescale')
        grp = QButtonGroup(self)
        grp.addButton(self.same)
        grp.addButton(self.other)
        self.same.setChecked(True)
        v3.addWidget(self.same)
        v3.addWidget(self.other)
        self.scale_box = QWidget()
        f3 = QFormLayout(self.scale_box)
        f3.setContentsMargins(16, 0, 0, 0)
        expl = QLabel('Adjacent markers (AA → AB) are <code>grid_pitch_um</code> apart on every image, so their '
                      'spacing in px gives the factor: dataset spacing ÷ this image\'s spacing.')
        expl.setWordWrap(True)
        f3.addRow(expl)
        self.here_px = self._dspin(0, 1e5, 0, ' px')
        self.here_btn = QPushButton('Measure here')
        self.here_btn.setToolTip('Click the centres of two horizontally adjacent markers in this image')
        self.here_btn.clicked.connect(self._measure_here)
        r = QHBoxLayout()
        r.addWidget(self.here_px, 1)
        r.addWidget(self.here_btn)
        f3.addRow('Spacing here', r)
        self.data_px = self._dspin(0, 1e5, 0, ' px')
        self.data_btn = QPushButton('Measure in a dataset image…')
        self.data_btn.clicked.connect(self._measure_dataset)
        r = QHBoxLayout()
        r.addWidget(self.data_px, 1)
        r.addWidget(self.data_btn)
        f3.addRow('Spacing in dataset', r)
        self.fx = self._dspin(0.01, 100, 1.0, '', 4)
        self.fy = self._dspin(0.01, 100, 1.0, '', 4)
        self.square = QCheckBox('square pixels (Y = X)')
        self.square.setChecked(True)
        f3.addRow('Factor X', self.fx)
        r = QHBoxLayout()
        r.addWidget(self.fy, 1)
        r.addWidget(self.square)
        f3.addRow('Factor Y', r)
        v3.addWidget(self.scale_box)
        lv.addWidget(g3)

        g4 = QGroupBox('4. Template')
        v4 = QVBoxLayout(g4)
        self.preview = QLabel('Drag a rectangle around one marker.')
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(230)
        self.preview.setStyleSheet('background: #303030; color: #ddd')
        v4.addWidget(self.preview)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v4.addWidget(self.status)
        lv.addWidget(g4)
        lv.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(470)
        right = QVBoxLayout()
        self.view = _ImageView()
        self.view.cropped.connect(self.set_crop_rect)
        self.view.measured.connect(lambda dx, dy: self.here_px.setValue(math.hypot(dx, dy)))
        right.addWidget(self.view, 1)
        self.buttons = QDialogButtonBox()
        self.test_btn = self.buttons.addButton('Test on a dataset image…', QDialogButtonBox.ButtonRole.ActionRole)
        self.test_btn.clicked.connect(self._test_dialog)
        self.save_btn = self.buttons.addButton('Save template…', QDialogButtonBox.ButtonRole.AcceptRole)
        self.save_btn.clicked.connect(self._save_dialog)
        self.buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self.buttons.rejected.connect(self.reject)
        right.addWidget(self.buttons)
        h.addWidget(scroll)
        h.addLayout(right, 1)
        self.resize(1400, 900)

        self.otsu.toggled.connect(lambda on: (self.slider.setEnabled(not on), self.t_spin.setEnabled(not on)))
        for w in (self.otsu, self.invert, self.drop_edge, self.show_mask, self.same, self.square):
            w.toggled.connect(self.schedule)
        for w in (self.t_spin, self.blur, self.min_area, self.fx, self.fy):
            w.valueChanged.connect(self.schedule)
        self.fx.valueChanged.connect(lambda x: self.square.isChecked() and self.fy.setValue(x))
        self.square.toggled.connect(lambda on: (self.fy.setEnabled(not on), on and self.fy.setValue(self.fx.value())))
        self.here_px.valueChanged.connect(self._spacing_changed)
        self.data_px.valueChanged.connect(self._spacing_changed)
        self.fy.setEnabled(False)
        self._update_enabled()
        if image is not None:
            self.load_image(Path(image))

    @staticmethod
    def _dspin(lo, hi, val, suffix, decimals=1) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setValue(val)
        s.setSuffix(suffix)
        s.setKeyboardTracking(False)
        return s

    # --------------------------------------------------------------- inputs --

    def _browse(self) -> None:
        start = str(self.image_path or self.dataset_dir or REPO)
        p, _ = QFileDialog.getOpenFileName(self, 'Image with the marker', start, IMAGES)
        if p:
            self.load_image(Path(p))

    def load_image(self, path: Path) -> bool:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            self.status.setText(f"<span style='color:#c62828'>Cannot read {path.name}</span>")
            return False
        self.bgr, self.v, self.image_path = bgr, v_channel(bgr), Path(path)
        self.path_edit.setText(str(path))
        self.crop = None
        self.view.show_rect(None)
        self.update_preview(fit=True)
        return True

    def set_crop(self, x: int, y: int, w: int, h: int) -> None:
        if self.v is None:
            return
        H, W = self.v.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        self.crop = (x0, y0, x1 - x0, y1 - y0)
        self.view.show_rect(QRectF(x0, y0, x1 - x0, y1 - y0))
        self.update_preview()

    def set_crop_rect(self, r: QRectF) -> None:
        self.set_crop(round(r.x()), round(r.y()), round(r.width()), round(r.height()))

    def _measure_here(self) -> None:
        if self.bgr is not None:
            self.view.set_measuring(True)
            self.status.setText('Click the centres of two horizontally adjacent markers in the image.')

    def _measure_dataset(self) -> None:
        start = str(self.dataset_dir or self.image_path or REPO)
        p, _ = QFileDialog.getOpenFileName(self, 'A flake image of the dataset', start, IMAGES)
        if not p:
            return
        dlg = MeasureDialog(self, Path(p))
        if dlg.exec() and dlg.distance:
            self.data_px.setValue(dlg.distance)

    def _spacing_changed(self) -> None:
        here, data = self.here_px.value(), self.data_px.value()
        if here > 0 and data > 0:
            self.fx.setValue(data / here)

    def _update_enabled(self) -> None:
        self.scale_box.setEnabled(self.other.isChecked())

    def factors(self) -> tuple[float, float]:
        if self.same.isChecked():
            return 1.0, 1.0
        fx = self.fx.value()
        return fx, (fx if self.square.isChecked() else self.fy.value())

    # -------------------------------------------------------------- preview --

    def schedule(self) -> None:
        self._update_enabled()
        self._timer.start()

    def update_preview(self, fit: bool = False) -> None:
        if self.v is None:
            return
        from grid_preperation.markers import template_core_offset_of
        t = None if self.otsu.isChecked() else self.t_spin.value()
        mask, used = threshold(self.v, t, self.invert.isChecked(), self.blur.value())
        if t is None:
            for w in (self.t_spin, self.slider):
                w.blockSignals(True)
                w.setValue(used)
                w.blockSignals(False)
        if self.show_mask.isChecked():
            shown = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        else:
            tint = self.bgr.copy()
            tint[mask > 0] = (60, 200, 60)
            shown = cv2.addWeighted(self.bgr, 0.55, tint, 0.45, 0)
        self.view.set_array(shown, fit=fit)
        self.save_btn.setEnabled(False)
        self.test_btn.setEnabled(False)
        if self.crop is None:
            self.template = self.core = None
            self.preview.setPixmap(QPixmap())
            self.preview.setText('Drag a rectangle around one marker.')
            self.status.setText(f'Threshold {used}. {self.v.shape[1]} × {self.v.shape[0]} px image.')
            return
        x, y, w, h = self.crop
        fx, fy = self.factors()
        cut = mask[y:y + h, x:x + w]
        kept = clean(cut, self.min_area.value(), self.drop_edge.isChecked())
        dropped = (cv2.connectedComponents(clean(cut, self.min_area.value(), False))[0]
                   - cv2.connectedComponents(kept)[0])
        self.template = rescale(kept, fx, fy)
        self.core = template_core_offset_of(self.template)
        self._show_template()
        th, tw = self.template.shape
        lines = [f'Threshold {used}. Crop {w} × {h} px at ({x}, {y})'
                 + (f', scaled × {fx:.3f}' + (f' / {fy:.3f}' if fy != fx else '') if (fx, fy) != (1, 1) else '')
                 + f' → template <b>{tw} × {th} px</b>, {100 * (self.template > 0).mean():.0f}% white.']
        if dropped:
            lines.append(f'Dropped {dropped} region{"s" if dropped != 1 else ""} the rectangle cuts through. If an '
                         "arm is missing in the template, widen the rectangle: a core alone also matches the grid's dots.")
        if not self.template.any():
            lines.append("<span style='color:#c62828'>The template is empty: the marker is not in the mask "
                         "(try Invert or a manual threshold).</span>")
        elif self.core is None:
            lines.append("<span style='color:#c62828'>No solid core found. The pipeline needs the marker's core to "
                         "survive a 9 px erosion, i.e. be roughly 10 px or more across in the template — check the "
                         "mask and the scale.</span>")
        else:
            cx, cy = self.core
            lines.append(f"Core (red +) at ({cx:.1f}, {cy:.1f}) px, ({cx - tw / 2:+.1f}, {cy - th / 2:+.1f}) px "
                         'from the centre (grey +). The pipeline reports this point as the marker position.')
            if (self.template[0].any() or self.template[-1].any() or self.template[:, 0].any()
                    or self.template[:, -1].any()):
                lines.append("<span style='color:#b26a00'>Something touches the crop edge: if an arm is cut, "
                             'widen the rectangle.</span>')
            self.save_btn.setEnabled(True)
            self.test_btn.setEnabled(True)
        self.status.setText('<br>'.join(lines))

    def _show_template(self) -> None:
        tpl = cv2.cvtColor(self.template, cv2.COLOR_GRAY2BGR)
        th, tw = self.template.shape
        s = min(380 / tw, 220 / th, 4.0)
        big = cv2.resize(tpl, (max(1, round(tw * s)), max(1, round(th * s))), interpolation=cv2.INTER_NEAREST)
        a = 9
        for (cx, cy), col in (((tw / 2, th / 2), (160, 160, 160)), (self.core, (53, 57, 229))):
            if cx is None:
                continue
            X, Y = round(cx * s), round(cy * s)
            cv2.line(big, (X - a, Y), (X + a, Y), col, 2)
            cv2.line(big, (X, Y - a), (X, Y + a), col, 2)
        self.preview.setPixmap(QPixmap.fromImage(bgr_to_qimage(big)))

    # ----------------------------------------------------------- test, save --

    def test_on(self, image_path: Path) -> dict:
        """Run grid prep's marker detection on a dataset image with this template.
        Returns {'ok', 'text', 'left', 'right', 'spacing_px', 'best_corr', 'threshold', 'image'}."""
        from grid_preperation import markers
        out = {'ok': False, 'left': None, 'right': None, 'spacing_px': None, 'best_corr': None}
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None or self.template is None or self.grid_cfg is None:
            out['text'] = 'Cannot read the image.' if bgr is None else 'No template or no grid-prep config.'
            return out
        tmp = Path(tempfile.gettempdir()) / f'flakeforge_marker_{uuid.uuid4().hex}.png'
        cv2.imwrite(str(tmp), self.template)
        try:
            cfg = dataclasses.replace(self.grid_cfg, marker_template_path=str(tmp))
            search_h = max(self.template.shape[0], int(bgr.shape[0] * cfg.marker_search_top_fraction))
            top = bgr[:search_h]
            if self.template.shape[0] <= top.shape[0] and self.template.shape[1] <= top.shape[1]:
                corr = cv2.matchTemplate(markers._otsu_v_mask(top).astype(np.float32),
                                         self.template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
                out['best_corr'] = float(corr.max())
            out['threshold'] = cfg.crosshair_whole_match_threshold
            try:
                from flake_detection.config import DetectionConfig
                det = DetectionConfig.load(self.detection_cfg_path) if self.detection_cfg_path else DetectionConfig()
                pair = markers.find_top_markers(bgr, cfg, det)
                out.update(ok=True, left=pair.left_px, right=pair.right_px,
                           spacing_px=math.dist(pair.left_px, pair.right_px))
                out['text'] = (f"Both markers found: left ({pair.left_px[0]:.1f}, {pair.left_px[1]:.1f}), right "
                               f"({pair.right_px[0]:.1f}, {pair.right_px[1]:.1f}), {out['spacing_px']:.1f} px apart.")
            except Exception as e:  # noqa: BLE001 -- MarkerDetectionError and friends
                out['text'] = f'Marker detection failed: {e}'
        finally:
            markers._template_cache.pop(tmp, None)
            markers._template_core_offset_cache.pop(tmp, None)
            tmp.unlink(missing_ok=True)
        if out['best_corr'] is not None:
            good = out['best_corr'] >= out['threshold']
            out['text'] += (f" Whole-template correlation: best {out['best_corr']:.2f} (needs ≥ {out['threshold']:g}"
                            f"{'' if good else ' — too low: check the scale and the mask'}).")
        vis = bgr[:max(1, int(bgr.shape[0] * 0.6))].copy()
        for p, col in ((out['left'], (0, 0, 255)), (out['right'], (0, 200, 0))):
            if p is not None:
                X, Y, a = round(p[0]), round(p[1]), 25
                cv2.line(vis, (X - a, Y), (X + a, Y), col, 3)
                cv2.line(vis, (X, Y - a), (X, Y + a), col, 3)
        out['image'] = vis
        return out

    def _test_dialog(self) -> None:
        start = str(self.dataset_dir or self.image_path or REPO)
        p, _ = QFileDialog.getOpenFileName(self, 'A flake image of the dataset', start, IMAGES)
        if not p:
            return
        res = self.test_on(Path(p))
        dlg = QDialog(self)
        dlg.setWindowTitle(f'Test on {Path(p).name}')
        v = QVBoxLayout(dlg)
        colour = '#2e7d32' if res['ok'] else '#c62828'
        lab = QLabel(f"<span style='color:{colour}'>{res['text']}</span><br>Red + = left (the image's grid ID), "
                     'green + = right marker.')
        lab.setWordWrap(True)
        v.addWidget(lab)
        if res.get('image') is not None:
            view = _ImageView()
            view.set_array(res['image'])
            v.addWidget(view, 1)
            QTimer.singleShot(0, view.fit)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.resize(1100, 700)
        dlg.exec()

    def save_to(self, out: Path) -> None:
        if not cv2.imwrite(str(out), self.template):
            raise OSError(f'cannot write {out}')
        self.saved_path = Path(out)

    def _save_dialog(self) -> None:
        if self.template is None or self.core is None:
            return
        start = str(TEMPLATE_DIR / self.default_name)
        p, _ = QFileDialog.getSaveFileName(self, 'Save marker template', start, 'PNG (*.png)')
        if not p:
            return
        try:
            self.save_to(Path(p))
        except OSError as e:
            QMessageBox.warning(self, 'Not saved', str(e))
            return
        self.accept()


def config_value(path: Path) -> str:
    """marker_template_path for a saved template: relative to grid_preperation/
    (where the pipeline resolves it) when inside it, else absolute."""
    path = Path(path).resolve()
    try:
        return path.relative_to(TEMPLATE_DIR.resolve()).as_posix()
    except ValueError:
        return str(path)
