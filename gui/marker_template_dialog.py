"""
"Make marker template…": cut a new crosshair template for grid prep's
marker detection out of an image of the grid.

Four steps: load the full image, select one marker, threshold the
selection alone (Otsu over the selected pixels), then scale, test and save.

The result has the same format as grid_preperation/crosshair_template.png
and TaS2005_marker_template.png: a single-channel PNG, marker white (255)
on black (0). Grid prep correlates it, pixel for pixel and without any
rescaling, against a binary mask of each image (markers._find_whole_template_candidates),
so the template must be:

- marker white where it is brighter than the substrate, as in the
  pipeline's mask (markers._otsu_v_mask: Otsu on HSV V; here computed on the
  selection only);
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
    QSizePolicy, QSlider, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from .image_view import bgr_to_qimage, wheel_factor, zoom_at
from .services.profiles import REPO

IMAGES = 'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)'
TEMPLATE_DIR = REPO / 'grid_preperation'   # where marker_template_path is resolved (markers._TEMPLATE_DIR)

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


def clean(mask: np.ndarray, min_area: int, drop_edge: bool, removed=()) -> np.ndarray:
    """Drop white regions smaller than min_area px; with drop_edge, the
    regions the crop cuts through (letters and neighbours that cross the
    rectangle); and the regions containing any of the removed (x, y) points
    (clicked away by the user). Markers whose arms are separate from the
    core keep them."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    gone = {int(labels[py, px]) for px, py in removed if 0 <= px < w and 0 <= py < h}
    keep = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area or i in gone:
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


def erase(mask: np.ndarray, erased: np.ndarray | None) -> np.ndarray:
    """mask with the hand-erased pixels (erased > 0, selection px) set to 0.
    Applied before clean(), so erasing a thin bridge splits a region in two."""
    if erased is None or not erased.any():
        return mask
    return np.where(erased > 0, 0, mask).astype(np.uint8)


def paint(erased: np.ndarray, a: tuple[float, float], b: tuple[float, float], radius: int, on: bool) -> None:
    """Brush stroke from a to b (selection px) with a round brush of radius px,
    in place: on = erase, off = restore."""
    pa, pb = (round(a[0]), round(a[1])), (round(b[0]), round(b[1]))
    val = 255 if on else 0
    cv2.circle(erased, pa, radius, val, -1)
    cv2.line(erased, pa, pb, val, 2 * radius + 1)
    cv2.circle(erased, pb, radius, val, -1)


def make_template(v: np.ndarray, crop: tuple[int, int, int, int], t: int | None = None, invert: bool = False,
                  blur_px: int = 0, min_area: int = 20, drop_edge: bool = False,
                  fx: float = 1.0, fy: float = 1.0, removed=(), erased: np.ndarray | None = None) -> np.ndarray:
    """The template for crop (x, y, w, h) of brightness image v: the
    selection alone is thresholded (Otsu over its own pixels when t is None),
    hand-erased pixels dropped (erased: selection-sized, > 0 = erased), then
    cleaned (removed: points in selection px whose regions go) and rescaled."""
    x, y, w, h = crop
    mask, _ = threshold(v[y:y + h, x:x + w], t, invert, blur_px)
    return rescale(clean(erase(mask, erased), min_area, drop_edge, removed), fx, fy)


def test_marker_template(image_path: Path, grid_cfg, detection_cfg_path: Path | None = None,
                         template: np.ndarray | None = None, overrides: dict | None = None) -> dict:
    """Run grid prep's marker detection (markers.find_top_markers) on one
    image with grid_cfg -- with `template` (an array, e.g. one being made)
    in place of grid_cfg's marker_template_path when given.
    Returns {'ok', 'text', 'left', 'right', 'spacing_px', 'best_corr', 'threshold', 'image'}:
    'image' is the top 60 % of the image with red + = left, green + = right."""
    from grid_preperation import markers
    out = {'ok': False, 'left': None, 'right': None, 'spacing_px': None, 'best_corr': None, 'threshold': None}
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None or grid_cfg is None:
        out['text'] = 'Cannot read the image.' if bgr is None else 'No grid-prep config.'
        return out
    tmp = None
    try:
        if template is not None:
            tmp = Path(tempfile.gettempdir()) / f'flakeforge_marker_{uuid.uuid4().hex}.png'
            cv2.imwrite(str(tmp), template)
            cfg = dataclasses.replace(grid_cfg, marker_template_path=str(tmp))
        else:
            cfg = grid_cfg
        if overrides:
            cfg = dataclasses.replace(cfg, **overrides)
        try:
            tpl = template if template is not None else markers._load_template(cfg).astype(np.uint8)
        except Exception as e:  # noqa: BLE001 -- missing / unreadable template file
            out['text'] = f'Cannot load the marker template: {e}'
            return out
        search_h = max(tpl.shape[0], int(bgr.shape[0] * cfg.marker_search_top_fraction))
        top = bgr[:search_h]
        if tpl.shape[0] <= top.shape[0] and tpl.shape[1] <= top.shape[1]:
            corr = cv2.matchTemplate(markers._otsu_v_mask(top).astype(np.float32),
                                     tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
            out['best_corr'] = float(corr.max())
        out['threshold'] = cfg.crosshair_whole_match_threshold
        try:
            from flake_detection.config import DetectionConfig
            det = DetectionConfig.load(detection_cfg_path) if detection_cfg_path else DetectionConfig()
            pair = markers.find_top_markers(bgr, cfg, det)
            out.update(ok=True, left=pair.left_px, right=pair.right_px,
                       spacing_px=math.dist(pair.left_px, pair.right_px))
            out['text'] = (f"Both markers found: left ({pair.left_px[0]:.1f}, {pair.left_px[1]:.1f}), right "
                           f"({pair.right_px[0]:.1f}, {pair.right_px[1]:.1f}), {out['spacing_px']:.1f} px apart.")
        except Exception as e:  # noqa: BLE001 -- MarkerDetectionError and friends
            out['text'] = f'Marker detection failed: {e}'
    finally:
        if tmp is not None:
            markers._template_cache.pop(tmp, None)
            markers._template_core_offset_cache.pop(tmp, None)
            for k in [k for k in markers._marker_part_cache if k[0] == tmp]:
                markers._marker_part_cache.pop(k, None)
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
    out['bgr'] = bgr
    return out


def marker_closeup(bgr: np.ndarray, p, colour, half: int = 50, zoom: int = 4) -> np.ndarray:
    """A zoomed crop of bgr around marker position p with a thin + on the
    exact point (to judge where on the marker it lands)."""
    h, w = bgr.shape[:2]
    x, y = int(round(p[0])), int(round(p[1]))
    pad = cv2.copyMakeBorder(bgr, half, half, half, half, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    crop = pad[y:y + 2 * half, x:x + 2 * half]
    big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c = half * zoom + zoom // 2
    a = 3 * zoom
    cv2.line(big, (c - a, c), (c + a, c), colour, 1)
    cv2.line(big, (c, c - a), (c, c + a), colour, 1)
    return big


class _ClickLabel(QLabel):
    """The template preview: a click reports the point in template pixels."""
    clicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.scale = 1.0          # preview px per template px (set with the pixmap)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def mousePressEvent(self, e) -> None:
        pm = self.pixmap()
        if e.button() != Qt.MouseButton.LeftButton or pm is None or pm.isNull():
            return super().mousePressEvent(e)
        ox, oy = (self.width() - pm.width()) / 2, (self.height() - pm.height()) / 2   # centred pixmap
        x, y = (e.position().x() - ox) / self.scale, (e.position().y() - oy) / self.scale
        if 0 <= x <= pm.width() / self.scale and 0 <= y <= pm.height() / self.scale:
            self.clicked.emit(x, y)


class _ImageView(QGraphicsView):
    """Zoomable image. Wheel = zoom, right/middle drag = pan. Left button:
    drag a crop rectangle, or (measure mode) click two points, or (neither)
    click a point, or (brush > 0) paint: press, drag, release."""
    cropped = Signal(QRectF)
    clicked = Signal(float, float)      # x, y in image px
    measured = Signal(float, float)     # dx, dy in image px
    stroke_started = Signal(float, float)
    stroked = Signal(float, float)      # brush moved to x, y (image px) while pressed

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = self.scene().addPixmap(QPixmap())
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor('#202020'))
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.measuring = False
        self.selecting = True           # left-drag draws a rectangle
        self.brush = 0                  # brush radius in image px; 0 = no brush
        self._painting = False
        self.brush_cursor = self.scene().addEllipse(0, 0, 1, 1, QPen(QColor('#ffeb3b'), 0))
        self.brush_cursor.setZValue(4)
        self.brush_cursor.setVisible(False)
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

    def set_brush(self, radius: int) -> None:
        """Paint with a round brush of radius image px (0 = off)."""
        self.brush = max(0, int(radius))
        self._painting = False
        if not self.brush:
            self.brush_cursor.setVisible(False)

    def _move_brush_cursor(self, p: QPointF) -> None:
        r = self.brush + 0.5
        self.brush_cursor.setRect(p.x() - r, p.y() - r, 2 * r, 2 * r)
        self.brush_cursor.setVisible(True)

    def leaveEvent(self, e) -> None:
        self.brush_cursor.setVisible(False)
        super().leaveEvent(e)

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
        if self.brush and not self.selecting:
            self._painting = True
            self.stroke_started.emit(p.x(), p.y())
            return
        if not self.selecting:
            self.clicked.emit(p.x(), p.y())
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
            return
        p = self.mapToScene(e.position().toPoint())
        if self.brush and not self.selecting:
            self._move_brush_cursor(p)
            if self._painting:
                self.stroked.emit(p.x(), p.y())
        elif self._start is not None and self._live is not None:
            self._live.setRect(QRectF(self._start, p).normalized())

    def mouseReleaseEvent(self, e) -> None:
        if self._pan is not None:
            self._pan = None
            self.setCursor(Qt.CursorShape.CrossCursor if self.measuring else Qt.CursorShape.ArrowCursor)
            return
        if self._painting:
            self._painting = False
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


STEPS = ('Load the image', 'Select the marker', 'Threshold the selection', 'Scale, test and save')

STEP_HELP = (
    "Open the full image with the marker in it. Best: one of <i>this dataset's</i> flake images (same camera, "
    "objective and binning): then the template is already at the right pixel size and step 4 needs nothing.",
    "Drag a rectangle around <b>one</b> marker: the whole cross, all arms included, with a small margin. Wheel "
    "zooms, right-drag pans; drag again to redo it.",
    "Only the selected pixels are thresholded: the automatic threshold (Otsu) is computed from their brightness "
    "alone. The marker must be <span style='color:#2e7d32'><b>green</b></span> (white in the template), the "
    "substrate not. Removed parts show <span style='color:#c62828'><b>red</b></span>. Tools: "
    "<b>Click region</b> removes a whole region (a letter, dust); click it again to bring it back. "
    "<b>Eraser</b> paints pixels out by hand, e.g. where a letter touches an arm (erase the bridge, then click "
    "the letter away); <b>Restore</b> paints erased pixels back. Ctrl+Z undoes the last stroke.",
    "If the image was taken at another magnification or with another camera, rescale it to the dataset's pixel "
    "size. Then test the template on a dataset image and save it.",
)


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
        self.center_manual: tuple[float, float] | None = None   # marker position set by hand (template px)
        self.saved_path: Path | None = None
        self.removed: list[tuple[int, int]] = []    # clicked-away regions (points in selection px)
        self.erased: np.ndarray | None = None       # hand-erased pixels, selection-sized, 255 = erased
        self._undo: list[np.ndarray] = []           # erased before each stroke
        self._last_brush: tuple[float, float] | None = None
        self.step = 0
        self._shown_key = None
        self._timer = QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self.update_preview)

        h = QHBoxLayout(self)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 6, 0)
        self.step_labels = []
        for i, step_name in enumerate(STEPS):
            lab = QLabel(f'{i + 1}. {step_name}')
            self.step_labels.append(lab)
            lv.addWidget(lab)
        self.step_help = QLabel()
        self.step_help.setWordWrap(True)
        self.step_help.setStyleSheet('background: #eef3fb; padding: 6px; border-radius: 3px')
        lv.addWidget(self.step_help)
        self.pages = QStackedWidget()
        lv.addWidget(self.pages)

        # 1. load
        p1 = QWidget()
        f1 = QFormLayout(p1)
        row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        row.addWidget(self.path_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(self._browse)
        row.addWidget(b)
        f1.addRow(row)
        self.image_info = QLabel()
        f1.addRow(self.image_info)
        self.pages.addWidget(p1)

        # 2. select
        p2 = QWidget()
        v2 = QVBoxLayout(p2)
        self.crop_info = QLabel('No area selected yet.')
        self.crop_info.setWordWrap(True)
        v2.addWidget(self.crop_info)
        v2.addStretch(1)
        self.pages.addWidget(p2)

        # 3. threshold
        p3 = QWidget()
        f2 = QFormLayout(p3)
        self.otsu = QCheckBox('automatic (Otsu on the selection)')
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
        self.min_area.setToolTip('Drop white specks smaller than this')
        f2.addRow('Remove specks', self.min_area)
        self.drop_edge = QCheckBox('Drop regions the rectangle cuts (letters, neighbours)')
        self.drop_edge.setChecked(True)
        self.drop_edge.setToolTip('Whatever crosses the rectangle edge is removed; the marker (arms included, even '
                                  'if separate from the core) stays.')
        f2.addRow(self.drop_edge)
        self.show_mask = QCheckBox('Show the mask instead of the image')
        f2.addRow(self.show_mask)
        tools = QHBoxLayout()
        tools.addWidget(QLabel('Tool:'))
        self.tool_click = QRadioButton('Click region')
        self.tool_click.setToolTip('Left click: remove the whole white region under the mouse, or bring it back')
        self.tool_erase = QRadioButton('Eraser')
        self.tool_erase.setToolTip('Left drag: paint pixels out of the mask')
        self.tool_restore = QRadioButton('Restore')
        self.tool_restore.setToolTip('Left drag: paint erased pixels back (undoes the eraser only)')
        self.tool_group = QButtonGroup(self)
        for b in (self.tool_click, self.tool_erase, self.tool_restore):
            self.tool_group.addButton(b)
            tools.addWidget(b)
        self.tool_click.setChecked(True)
        tools.addStretch(1)
        f2.addRow(tools)          # full width: the label column is wide
        self.brush_size = QSpinBox()
        self.brush_size.setRange(1, 200)
        self.brush_size.setValue(4)
        self.brush_size.setSuffix(' px')
        self.brush_size.setToolTip('Brush radius, in pixels of the selection')
        brow = QHBoxLayout()
        brow.addWidget(QLabel('Brush radius:'))
        brow.addWidget(self.brush_size)
        self.undo_btn = QPushButton('Undo stroke')
        self.undo_btn.setShortcut('Ctrl+Z')
        self.undo_btn.clicked.connect(self.undo_stroke)
        self.clear_erase_btn = QPushButton('Clear erasing')
        self.clear_erase_btn.clicked.connect(self.clear_erasing)
        brow.addWidget(self.undo_btn)
        brow.addWidget(self.clear_erase_btn)
        brow.addStretch(1)
        f2.addRow(brow)
        self.pages.addWidget(p3)

        # 4. scale, test, save
        p4 = QWidget()
        v3 = QVBoxLayout(p4)
        v3.setContentsMargins(0, 0, 0, 0)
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
                      "spacing in px gives the factor: dataset spacing ÷ this image's spacing.")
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
        tr = QHBoxLayout()
        self.test_btn = QPushButton('Test on a dataset image…')
        self.test_btn.clicked.connect(self._test_dialog)
        self.save_btn = QPushButton('Save template…')
        self.save_btn.clicked.connect(self._save_dialog)
        self.test_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        tr.addWidget(self.test_btn)
        tr.addWidget(self.save_btn)
        tr.addStretch(1)
        v3.addLayout(tr)
        self.pages.addWidget(p4)

        # the template (steps 3 and 4)
        self.template_box = QGroupBox('Template')
        v4 = QVBoxLayout(self.template_box)
        self.preview = _ClickLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(230)
        self.preview.setStyleSheet('background: #303030; color: #ddd')
        self.preview.setToolTip('Click to put the marker position (red +) there, e.g. where two squares touch.')
        self.preview.clicked.connect(self.set_center)
        v4.addWidget(self.preview)
        crow = QHBoxLayout()
        crow.addWidget(QLabel('Marker position'))
        self.center_x = QDoubleSpinBox()
        self.center_y = QDoubleSpinBox()
        for sb, name in ((self.center_x, 'x'), (self.center_y, 'y')):
            sb.setDecimals(1)
            sb.setSingleStep(0.5)
            sb.setRange(0, 10000)
            sb.setPrefix(f'{name} ')
            sb.setSuffix(' px')
            sb.setToolTip('The point the pipeline reports as the marker position, in template pixels.')
            sb.valueChanged.connect(self._center_spin_changed)
            crow.addWidget(sb)
        self.center_auto_btn = QPushButton('Automatic')
        self.center_auto_btn.setToolTip('Back to the automatic position: the centre of the most square solid part.')
        self.center_auto_btn.clicked.connect(lambda: self.set_center(None))
        crow.addWidget(self.center_auto_btn)
        crow.addStretch(1)
        v4.addLayout(crow)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v4.addWidget(self.status)
        lv.addWidget(self.template_box)
        lv.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(470)
        right = QVBoxLayout()
        self.view = _ImageView()
        self.view.cropped.connect(self.set_crop_rect)
        self.view.clicked.connect(self._clicked)
        self.view.stroke_started.connect(self.start_stroke)
        self.view.stroked.connect(self.continue_stroke)
        self.view.measured.connect(lambda dx, dy: self.here_px.setValue(math.hypot(dx, dy)))
        right.addWidget(self.view, 1)
        nav = QHBoxLayout()
        self.back_btn = QPushButton('← Back')
        self.back_btn.clicked.connect(lambda: self.go_to(self.step - 1))
        self.next_btn = QPushButton('Next →')
        self.next_btn.setDefault(True)
        self.next_btn.clicked.connect(lambda: self.go_to(self.step + 1))
        cancel = QPushButton('Cancel')
        cancel.clicked.connect(self.reject)
        nav.addWidget(self.back_btn)
        nav.addStretch(1)
        nav.addWidget(self.next_btn)
        nav.addWidget(cancel)
        right.addLayout(nav)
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
        self.tool_group.buttonToggled.connect(lambda *_: self._apply_tool())
        self.brush_size.valueChanged.connect(lambda *_: self._apply_tool())
        self.here_px.valueChanged.connect(self._spacing_changed)
        self.data_px.valueChanged.connect(self._spacing_changed)
        self.fy.setEnabled(False)
        self.go_to(0)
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

    # ---------------------------------------------------------------- steps --

    def can_go(self, step: int) -> bool:
        """Steps open in order: 2 needs an image, 3 and 4 a selection."""
        if step <= 0:
            return True
        if step == 1:
            return self.bgr is not None
        return self.bgr is not None and self.crop is not None

    def go_to(self, step: int) -> None:
        step = max(0, min(len(STEPS) - 1, step))
        if not self.can_go(step):
            return
        self.step = step
        self.pages.setCurrentIndex(step)
        for i in range(self.pages.count()):   # the stack takes the current page's height, not the tallest's
            policy = QSizePolicy.Policy.Preferred if i == step else QSizePolicy.Policy.Ignored
            self.pages.widget(i).setSizePolicy(policy, policy)
        self.pages.adjustSize()
        for i, lab in enumerate(self.step_labels):
            style = ('font-weight: bold; color: #1565c0' if i == step
                     else 'color: #9e9e9e' if not self.can_go(i) else 'color: #424242')
            lab.setStyleSheet(style)
            lab.setText(f"{'▶ ' if i == step else '   '}{i + 1}. {STEPS[i]}")
        self.step_help.setText(STEP_HELP[step])
        self.template_box.setVisible(step >= 2)
        self.view.selecting = step == 1
        self.view.set_measuring(False)
        self._apply_tool()
        self._shown_key = None
        self._update_nav()
        self.update_preview()

    def _update_nav(self) -> None:
        self.back_btn.setEnabled(self.step > 0)
        last = self.step == len(STEPS) - 1
        self.next_btn.setVisible(not last)
        self.next_btn.setEnabled(not last and self.can_go(self.step + 1))
        self.scale_box.setEnabled(self.other.isChecked())

    # --------------------------------------------------------------- inputs --

    def _browse(self) -> None:
        start = str(self.image_path or self.dataset_dir or REPO)
        p, _ = QFileDialog.getOpenFileName(self, 'Image with the marker', start, IMAGES)
        if p:
            self.load_image(Path(p))

    def load_image(self, path: Path) -> bool:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            self.image_info.setText(f"<span style='color:#c62828'>Cannot read {path.name}</span>")
            return False
        self.bgr, self.v, self.image_path = bgr, v_channel(bgr), Path(path)
        self.path_edit.setText(str(path))
        self.image_info.setText(f'{bgr.shape[1]} × {bgr.shape[0]} px')
        self.crop = None
        self.template = self.core = None
        self.crop_info.setText('No area selected yet.')
        self.go_to(1)            # next: select the marker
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
        self.removed = []
        self.erased = np.zeros((y1 - y0, x1 - x0), np.uint8)
        self._undo = []
        self.center_manual = None
        self.crop_info.setText(f'Selected {x1 - x0} × {y1 - y0} px at ({x0}, {y0}). <b>Next</b> to threshold it, '
                               'or drag again.')
        self._update_nav()
        self.update_preview()

    def _clicked(self, x: float, y: float) -> None:
        """Step 3: a click on a region removes it from the template; a click
        on a removed one brings it back."""
        if self.step != 2 or self.crop is None:
            return
        self.toggle_region(int(x), int(y))

    def toggle_region(self, x: int, y: int) -> None:
        """(x, y) in selection px: remove the region there, or restore it."""
        cx, cy, w, h = self.crop
        t = None if self.otsu.isChecked() else self.t_spin.value()
        mask, _ = threshold(self.v[cy:cy + h, cx:cx + w], t, self.invert.isChecked(), self.blur.value())
        mask = erase(mask, self.erased)
        if not (0 <= x < w and 0 <= y < h) or not mask[y, x]:
            return
        _, labels = cv2.connectedComponents(mask, connectivity=8)
        lab = labels[y, x]
        same = [pt for pt in self.removed if labels[pt[1], pt[0]] == lab]
        if same:
            self.removed = [pt for pt in self.removed if pt not in same]
        else:
            self.removed.append((x, y))
        self.update_preview()

    # ---------------------------------------------------------------- brush --

    def _apply_tool(self) -> None:
        """Brush on in step 3 with Eraser or Restore chosen; else clicks."""
        brush = self.step == 2 and not self.tool_click.isChecked()
        self.view.set_brush(self.brush_size.value() if brush else 0)
        self.brush_size.setEnabled(not self.tool_click.isChecked())

    def start_stroke(self, x: float, y: float) -> None:
        """Brush pressed at (x, y), selection px: a new undoable stroke."""
        if self.step != 2 or self.erased is None:
            return
        self._undo.append(self.erased.copy())
        del self._undo[:-50]
        self._last_brush = (x, y)
        self.continue_stroke(x, y)

    def continue_stroke(self, x: float, y: float) -> None:
        """Brush dragged to (x, y): paint from the last point (no gaps on fast moves)."""
        if self.step != 2 or self.erased is None or self._last_brush is None:
            return
        paint(self.erased, self._last_brush, (x, y), self.brush_size.value(), self.tool_erase.isChecked())
        self._last_brush = (x, y)
        self.update_preview()

    def undo_stroke(self) -> None:
        if self._undo:
            self.erased = self._undo.pop()
            self.update_preview()

    def clear_erasing(self) -> None:
        if self.erased is not None and self.erased.any():
            self._undo.append(self.erased.copy())
            self.erased[:] = 0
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

    def factors(self) -> tuple[float, float]:
        if self.same.isChecked():
            return 1.0, 1.0
        fx = self.fx.value()
        return fx, (fx if self.square.isChecked() else self.fy.value())

    # -------------------------------------------------------------- preview --

    def schedule(self) -> None:
        self._update_nav()
        self._timer.start()

    def _show_in_view(self, key, arr: np.ndarray, rect: QRectF | None) -> None:
        """Show arr; fit it when what is shown changes (another step, image or selection)."""
        fit = key != self._shown_key
        self.view.set_array(arr, fit=fit)
        self.view.show_rect(rect)
        self._shown_key = key

    def update_preview(self) -> None:
        if self.v is None:
            return
        from grid_preperation.markers import template_core_offset_of
        full_key = ('full', self.step, str(self.image_path))
        if self.crop is None:
            self.template = self.core = None
            self.save_btn.setEnabled(False)
            self.test_btn.setEnabled(False)
            self._show_in_view(full_key, self.bgr, None)
            return
        x, y, w, h = self.crop
        rect = QRectF(x, y, w, h)
        cut_bgr = self.bgr[y:y + h, x:x + w]
        t = None if self.otsu.isChecked() else self.t_spin.value()
        mask, used = threshold(self.v[y:y + h, x:x + w], t, self.invert.isChecked(), self.blur.value())
        if t is None:
            for wdg in (self.t_spin, self.slider):
                wdg.blockSignals(True)
                wdg.setValue(used)
                wdg.blockSignals(False)
        raw = mask
        mask = erase(raw, self.erased)
        if self.step == 2:      # the selection alone, thresholded
            kept_all = clean(mask, self.min_area.value(), self.drop_edge.isChecked(), self.removed)
            gone = (raw > 0) & (kept_all == 0)
            if self.show_mask.isChecked():
                shown = cv2.cvtColor(kept_all, cv2.COLOR_GRAY2BGR)
                shown[gone] = (40, 40, 140)
            else:
                tint = cut_bgr.copy()
                tint[kept_all > 0] = (60, 200, 60)
                tint[gone] = (50, 50, 220)
                shown = cv2.addWeighted(cut_bgr, 0.55, tint, 0.45, 0)
            if self.erased is not None and self.erased.any():   # outline what was erased by hand
                contours, _ = cv2.findContours(self.erased, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(shown, contours, -1, (0, 235, 255), 1)
            self._show_in_view(('crop', self.crop, str(self.image_path)), shown, None)
        else:                   # the full image with the selection
            self._show_in_view(full_key, self.bgr, rect)
        fx, fy = self.factors()
        kept = clean(mask, self.min_area.value(), self.drop_edge.isChecked(), self.removed)
        dropped = (cv2.connectedComponents(clean(mask, self.min_area.value(), False))[0]
                   - cv2.connectedComponents(clean(mask, self.min_area.value(), self.drop_edge.isChecked()))[0])
        self.template = rescale(kept, fx, fy)
        self.core = template_core_offset_of(self.template)
        self._show_template()
        th, tw = self.template.shape
        lines = [f'Threshold {used}. Selection {w} × {h} px'
                 + (f', scaled × {fx:.3f}' + (f' / {fy:.3f}' if fy != fx else '') if (fx, fy) != (1, 1) else '')
                 + f' → template <b>{tw} × {th} px</b>, {100 * (self.template > 0).mean():.0f}% white.']
        n_erased = int(((raw > 0) & (mask == 0)).sum())
        if n_erased:
            lines.append(f'Erased by hand: {n_erased} white px (yellow outline). Ctrl+Z undoes a stroke.')
        if self.removed:
            lines.append(f'Removed by clicking: {len(self.removed)} region{"s" if len(self.removed) != 1 else ""} '
                         '(click again to bring one back).')
        if dropped:
            lines.append(f'Dropped {dropped} region{"s" if dropped != 1 else ""} the rectangle cuts through. If an '
                         "arm is missing in the template, go Back and widen the rectangle: a core alone also "
                         "matches the grid's dots.")
        ok = False
        if not self.template.any():
            lines.append("<span style='color:#c62828'>The template is empty: the marker is not in the mask "
                         "(try Invert or a manual threshold).</span>")
        elif self.marker_point() is None:
            lines.append("<span style='color:#c62828'>No solid core found, so no automatic marker position. Click "
                         "the template to set it by hand, or check the mask and the scale (the automatic position "
                         "needs a solid part roughly 10 px or more across).</span>")
        else:
            ok = True
            cx, cy = self.marker_point()
            how = ('set by hand; the pipeline then refines by matching the marker part around it '
                   '(marker_refine_mode marker_part)' if self.center_manual is not None
                   else 'automatic: the centre of the most square solid part. Click the template to choose it')
            lines.append(f"Marker position (red +) at ({cx:.1f}, {cy:.1f}) px, ({cx - tw / 2:+.1f}, {cy - th / 2:+.1f}) "
                         f'px from the centre (grey +): {how}.')
            if (self.template[0].any() or self.template[-1].any() or self.template[:, 0].any()
                    or self.template[:, -1].any()):
                lines.append("<span style='color:#b26a00'>Something touches the rectangle edge: if an arm is cut, "
                             'go Back and widen it.</span>')
        self.save_btn.setEnabled(ok)
        self.test_btn.setEnabled(ok)
        self.status.setText('<br>'.join(lines))
        self._sync_center_spins()

    def _show_template(self) -> None:
        tpl = cv2.cvtColor(self.template, cv2.COLOR_GRAY2BGR)
        th, tw = self.template.shape
        s = min(380 / tw, 220 / th, 4.0)
        big = cv2.resize(tpl, (max(1, round(tw * s)), max(1, round(th * s))), interpolation=cv2.INTER_NEAREST)
        a = 9
        self.preview.scale = s
        for pt, col in (((tw / 2, th / 2), (160, 160, 160)), (self.marker_point(), (53, 57, 229))):
            if pt is None:       # no core found: nothing to mark
                continue
            cx, cy = pt
            X, Y = round(cx * s), round(cy * s)
            cv2.line(big, (X - a, Y), (X + a, Y), col, 2)
            cv2.line(big, (X, Y - a), (X, Y + a), col, 2)
        self.preview.setPixmap(QPixmap.fromImage(bgr_to_qimage(big)))

    # ------------------------------------------------------ marker position --

    def marker_point(self) -> tuple[float, float] | None:
        """The marker position in the template: set by hand, else automatic."""
        return self.center_manual if self.center_manual is not None else self.core

    def set_center(self, x=None, y=None) -> None:
        """Set the marker position by hand (template px); None = automatic."""
        if x is None or self.template is None:
            self.center_manual = None
        else:
            th, tw = self.template.shape
            self.center_manual = (round(min(max(float(x), 0.0), tw), 1), round(min(max(float(y), 0.0), th), 1))
        self.update_preview()

    def _center_spin_changed(self) -> None:
        if getattr(self, '_syncing', False) or self.template is None:
            return
        self.set_center(self.center_x.value(), self.center_y.value())

    def _sync_center_spins(self) -> None:
        self._syncing = True
        try:
            pt = self.marker_point()
            if self.template is not None:
                th, tw = self.template.shape
                self.center_x.setMaximum(tw)
                self.center_y.setMaximum(th)
            for sb, val in ((self.center_x, pt[0] if pt else 0.0), (self.center_y, pt[1] if pt else 0.0)):
                sb.setValue(val)
                sb.setEnabled(self.template is not None)
            self.center_auto_btn.setEnabled(self.center_manual is not None)
        finally:
            self._syncing = False

    def config_changes(self) -> dict:
        """Grid-prep values that go with this template besides its path: the
        marker position (None = automatic) and, when it was set by hand, the
        refine mode that keeps it."""
        if self.center_manual is None:
            return {'marker_template_center_px': None}
        return {'marker_template_center_px': [float(self.center_manual[0]), float(self.center_manual[1])],
                'marker_refine_mode': 'marker_part'}

    # ----------------------------------------------------------- test, save --

    def test_on(self, image_path: Path) -> dict:
        """Run grid prep's marker detection on a dataset image with this template.
        Returns {'ok', 'text', 'left', 'right', 'spacing_px', 'best_corr', 'threshold', 'image'}."""
        if self.template is None or self.grid_cfg is None:
            return {'ok': False, 'left': None, 'right': None, 'spacing_px': None, 'best_corr': None,
                    'text': 'No template or no grid-prep config.'}
        return test_marker_template(image_path, self.grid_cfg, self.detection_cfg_path, self.template,
                                    overrides=self.config_changes())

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
        if self.template is None or self.marker_point() is None:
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
