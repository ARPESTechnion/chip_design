"""
Chip & grid view, beside the form in the Grid preparation tab: the marker
grid that calibration and placement assume, drawn straight from the
profile's configs (no image overlay; that is CleWin's job).

- 25 x 25 grid (letters A..Y) with two-letter grid IDs (row letter, column
  letter): marker = grid_origin_um + col * grid_column_step_um + row * grid_row_step_um,
  by default X = placement_x_offset_um + col * pitch, Y = placement_y_offset_um - row * pitch
  (CifExportConfig.grid_vectors, grid_preperation.calibration._placement_um);
- chip bounds from the template CIF (contact_placement.cif_export.chip_bounds_from_cif)
  and the contact keep-out margin (chip_border_margin_um);
- the crosshair template with its measured core offset (markers._template_core_offset);
- the template CIF itself (the profile's template_cif_path, or any CIF
  loaded with "Load template CIF…"), per layer in its CleWin colours;
- "Make marker template…" (marker_template_dialog) cuts a new crosshair
  template PNG for marker detection out of an image of the grid;
- "Test marker template…" (marker_test_dialog) runs marker detection with
  the profile's template on the input images, one or all, with close-ups;
- hover = grid ID + absolute coordinate; the rightmost column is flagged,
  since an image named there has no right-hand marker (default pair
  direction col+1) and fails calibration.

The view follows the grid-prep and contacts forms live (unsaved edits included).
"""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QGraphicsScene, QGraphicsView, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget,
)

from .image_view import wheel_factor, zoom_at
from .services.cif_view import CifDrawing, read_cif
from .services.profiles import REPO, Profile, resolve

N = 25  # grid letters A..Y (calibration._ALPHABET_SIZE)
LETTERS = [chr(ord('A') + i) for i in range(N)]
DOT_UM = 20.0


def grid_id(row: int, col: int) -> str:
    return LETTERS[row] + LETTERS[col]


def placement_um(row: int, col: int, cfg) -> tuple[float, float]:
    """Same formula as grid_preperation.calibration._placement_um."""
    return cfg.grid_marker_um(row, col)


def grid_pitch(cfg) -> float:
    """The AA -> AB distance (um): sets the size of the drawing's marks."""
    return math.hypot(*cfg.grid_vectors()[1])


def grid_extent(cfg) -> tuple[float, float, float, float]:
    corners = [placement_um(r, c, cfg) for r in (0, N - 1) for c in (0, N - 1)]
    xs, ys = [p[0] for p in corners], [p[1] for p in corners]
    return min(xs), min(ys), max(xs), max(ys)


def chip_bounds(grid_cfg) -> tuple[tuple | None, str]:
    """(bounds or None, where they came from)."""
    tpl = resolve(getattr(grid_cfg, 'template_cif_path', None))
    if tpl is None or not tpl.exists():
        return None, f'template CIF not found: {tpl}'
    try:
        from contact_placement.cif_export import chip_bounds_from_cif
        b = chip_bounds_from_cif(tpl)
    except Exception as e:  # noqa: BLE001
        return None, f'{tpl.name}: {e}'
    return b, tpl.name


def template_info(grid_cfg) -> tuple[Path | None, tuple[float, float] | None, str]:
    try:
        from grid_preperation.markers import _resolve_template_path, _template_core_offset
        path = _resolve_template_path(grid_cfg)
        return path, _template_core_offset(grid_cfg), ''
    except Exception as e:  # noqa: BLE001
        return None, None, str(e)


def warnings_for(grid_cfg, bounds, margin_um: float | None) -> list[str]:
    out = [f"Column {LETTERS[-1]} (A{LETTERS[-1]} … {LETTERS[-1]}{LETTERS[-1]}) is the rightmost column: an image "
           f"named there has no right-hand marker, so it fails calibration (pair direction col+1)."]
    try:
        grid_cfg.grid_vectors()
    except ValueError as e:
        return out + [str(e)]
    if grid_pitch(grid_cfg) <= 0:
        out.append('grid_pitch_um must be positive.')
    if bounds is not None:
        gx0, gy0, gx1, gy1 = grid_extent(grid_cfg)
        bx0, by0, bx1, by1 = bounds
        if gx0 < bx0 or gy0 < by0 or gx1 > bx1 or gy1 > by1:
            out.append(f"The grid ({gx0:.0f}…{gx1:.0f}, {gy0:.0f}…{gy1:.0f} µm) extends past the chip bounds "
                       f"({bx0:.0f}…{bx1:.0f}, {by0:.0f}…{by1:.0f} µm): check the grid origin and steps.")
        if margin_um and (bx1 - bx0 <= 2 * margin_um or by1 - by0 <= 2 * margin_um):
            out.append('chip_border_margin_um leaves no usable area on the chip.')
    return out


class _View(QGraphicsView):
    def __init__(self, tab: 'ChipGridTab'):
        super().__init__()
        self.tab = tab
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QColor('#fafafa'))

    def wheelEvent(self, e) -> None:
        zoom_at(self, wheel_factor(e), e.position())

    def mouseMoveEvent(self, e) -> None:
        super().mouseMoveEvent(e)
        p = self.mapToScene(e.position().toPoint())
        self.tab.hover(p.x(), -p.y())

    def mouseDoubleClickEvent(self, e) -> None:
        self.tab.fit()


def layer_path(layer) -> QPainterPath:
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.WindingFill)
    for x0, y0, w, h in layer.boxes:
        path.addRect(QRectF(x0, -(y0 + h), w, h))
    for pts in layer.polygons:
        path.addPolygon(QPolygonF([QPointF(x, -y) for x, y in pts]))
        path.closeSubpath()
    return path


class ChipGridTab(QWidget):
    use_template_requested = Signal(object)   # path of a CIF to make the profile's template
    marker_template_requested = Signal(object, object)   # PNG path, other grid-prep values that go with it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.profile: Profile | None = None
        self.mask_path: Path | None = None        # a CIF loaded with "Load template CIF…" (else the template)
        self.image_folder: Path | None = None     # the Run tab's input folder (the dataset's images)
        self.drawing: CifDrawing | None = None
        self._cif_cache: dict = {}
        self._paths: dict = {}
        self.layer_items: dict = {}
        self.layer_checks: dict[str, QCheckBox] = {}
        self.grid_cfg = None
        self.margin_um: float | None = None
        self.bounds = None
        self._hover_text = ''
        self._drawn_key = None

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.title = QLabel('No profile')
        self.title.setStyleSheet('font-weight: bold')
        top.addWidget(self.title, 1)
        fit = QPushButton('Fit')
        fit.clicked.connect(self.fit)
        top.addWidget(fit)
        self.enlarge_btn = QPushButton('⤢ Enlarge')
        self.enlarge_btn.setToolTip('Open the chip & grid view in its own (resizable) window; '
                                    'close that window to bring it back here.')
        self.enlarge_btn.clicked.connect(self.toggle_enlarged)
        top.addWidget(self.enlarge_btn)
        v.addLayout(top)
        tools = QHBoxLayout()
        self.show_template = QCheckBox('Show template')
        self.show_template.setChecked(True)
        self.show_template.toggled.connect(self._apply_layer_visibility)
        tools.addWidget(self.show_template)
        self.show_ids = QCheckBox('Grid IDs')
        self.show_ids.setChecked(True)
        self.show_ids.toggled.connect(self._redraw)
        tools.addWidget(self.show_ids)
        tools.addStretch(1)
        load = QPushButton('Load template CIF…')
        load.setToolTip('Show another chip template CIF under the grid.')
        load.clicked.connect(self._load_mask_dialog)
        tools.addWidget(load)
        conv = QPushButton('Make marker template…')
        conv.setToolTip("Cut a new crosshair template (binary PNG, like crosshair_template.png) for marker "
                        "detection out of an image of this grid.")
        conv.clicked.connect(self._make_marker_template)
        tools.addWidget(conv)
        self.test_marker_btn = QPushButton('Test marker template…')
        self.test_marker_btn.setToolTip("Run marker detection with the profile's marker template and this form's "
                                        'current values on the input images: one at a time or all at once.')
        self.test_marker_btn.clicked.connect(self._test_marker_template)
        tools.addWidget(self.test_marker_btn)
        v.addLayout(tools)
        self._window: QDialog | None = None
        self._home = None          # (splitter, placeholder) while shown in its own window
        self.compact = False

        self.split = split = QSplitter(Qt.Orientation.Horizontal)
        self.scene = QGraphicsScene(self)
        self.view = _View(self)
        self.view.setScene(self.scene)
        split.addWidget(self.view)

        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(6, 0, 0, 0)
        self.hover_label = QLabel('Hover over the grid to see a grid ID and its absolute coordinate.')
        self.hover_label.setWordWrap(True)
        self.hover_label.setMinimumHeight(80)
        self.hover_label.setStyleSheet('background: #eef3fb; padding: 6px; border-radius: 3px')
        sv.addWidget(self.hover_label)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sv.addWidget(self.info)
        sv.addWidget(QLabel('<b>Template CIF layers</b>'))
        self.mask_label = QLabel()
        self.mask_label.setWordWrap(True)
        sv.addWidget(self.mask_label)
        self.layers_box = QWidget()
        self.layers_grid = QGridLayout(self.layers_box)
        self.layers_grid.setContentsMargins(0, 0, 0, 0)
        sv.addWidget(self.layers_box)
        mb = QHBoxLayout()
        self.use_btn = QPushButton('Use as profile template')
        self.use_btn.setToolTip("Save this CIF as template_cif_path in the profile's grid-prep config.")
        self.use_btn.clicked.connect(lambda: self.use_template_requested.emit(self.mask_path))
        self.back_btn = QPushButton("Back to profile's template")
        self.back_btn.clicked.connect(lambda: self.load_mask(None))
        mb.addWidget(self.use_btn)
        mb.addWidget(self.back_btn)
        mb.addStretch(1)
        sv.addLayout(mb)
        sv.addWidget(QLabel('<b>Crosshair template</b> (red + = measured core, grey + = image centre)'))
        self.template_view = QLabel()
        self.template_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.template_view.setMinimumHeight(200)
        sv.addWidget(self.template_view)
        self.template_info = QLabel()
        self.template_info.setWordWrap(True)
        sv.addWidget(self.template_info)
        self.warnings = QLabel()
        self.warnings.setWordWrap(True)
        sv.addWidget(self.warnings)
        sv.addStretch(1)
        side_scroll = QScrollArea()
        side_scroll.setWidget(side)
        side_scroll.setWidgetResizable(True)
        split.addWidget(side_scroll)
        split.setSizes([950, 420])
        v.addWidget(split, 1)

    # ----------------------------------------------------------------- input --

    def set_profile(self, profile: Profile | None) -> None:
        self.profile = profile
        if profile is None:
            self.title.setText('No profile')
            return
        self.title.setText(f'Chip & grid of {profile.name}')
        self._drawn_key = None
        self.mask_path = None
        try:
            from contact_placement.config import ContactPlacementConfig
            from grid_preperation.config import CifExportConfig
            grid = CifExportConfig.load(profile.stage_configs['grid'])
            margin = ContactPlacementConfig.load(profile.stage_configs['contacts']).chip_border_margin_um
        except Exception as e:  # noqa: BLE001
            self.scene.clear()
            self.info.setText(f"<span style='color:#c62828'>Cannot load the profile's configs: {e}</span>")
            return
        self.update_config(grid, margin)

    def update_config(self, grid_cfg=None, margin_um: float | None = None) -> None:
        """Redraw for these values (None keeps the current one) -- the
        main window calls this on every edit."""
        if grid_cfg is not None:
            self.grid_cfg = grid_cfg
        if margin_um is not None:
            self.margin_um = margin_um
        if self.grid_cfg is None:
            return
        c = self.grid_cfg
        key = (c.grid_pitch_um, c.placement_x_offset_um, c.placement_y_offset_um, str(c.grid_origin_um),
               str(c.grid_column_step_um), str(c.grid_row_step_um),
               getattr(c, 'template_cif_path', None), getattr(c, 'marker_template_path', None), self.margin_um)
        if key == self._drawn_key:
            return   # an edit to some other field: nothing to redraw
        self._drawn_key = key
        self.bounds, self.bounds_source = chip_bounds(c)
        self._load_drawing()
        self._draw()
        self._fill_side()

    # ------------------------------------------------------------------ mask --

    def template_path(self) -> Path | None:
        return resolve(getattr(self.grid_cfg, 'template_cif_path', None)) if self.grid_cfg else None

    def load_mask(self, path: Path | None) -> None:
        """Show this CIF under the grid (None: the profile's template)."""
        self.mask_path = Path(path) if path else None
        if self.grid_cfg is not None:
            self._load_drawing()
            self._draw(fit=False)
            self._fill_side()

    def _load_mask_dialog(self) -> None:
        start = str((self.mask_path or self.template_path() or REPO).parent)
        p, _ = QFileDialog.getOpenFileName(self, 'Chip template (CIF)', start, 'CIF (*.cif);;All files (*)')
        if p:
            self.load_mask(Path(p))

    def _make_marker_template(self) -> None:
        from .marker_template_dialog import MarkerTemplateDialog
        name = f'{self.profile.name}_marker_template.png' if self.profile else 'marker_template.png'
        det = self.profile.detection_config if self.profile else None
        dlg = MarkerTemplateDialog(self, self.grid_cfg, det, self.image_folder, name=name)
        if dlg.exec() and dlg.saved_path is not None and self.profile is not None:
            # made for this profile: the main window offers to set marker_template_path
            self.marker_template_requested.emit(dlg.saved_path, dlg.config_changes())

    def _test_marker_template(self) -> None:
        from .marker_test_dialog import MarkerTestDialog
        det = self.profile.detection_config if self.profile else None
        MarkerTestDialog(self, self.grid_cfg, det, self.image_folder).exec()

    def _load_drawing(self) -> None:
        path = self.mask_path or self.template_path()
        self.drawing, self.drawing_error = None, ''
        if path is None or not path.exists():
            self.drawing_error = f'not found: {path}' if path else 'no template_cif_path set'
            return
        key = (str(path.resolve()), path.stat().st_mtime)
        if key not in self._cif_cache:
            try:
                d = read_cif(path)
            except Exception as e:  # noqa: BLE001
                self.drawing_error = f'{path.name}: {e}'
                return
            self._cif_cache = {key: (d, {n: layer_path(l) for n, l in d.layers.items()})}
        self.drawing, self._paths = self._cif_cache[key]

    def _apply_layer_visibility(self) -> None:
        on = self.show_template.isChecked()
        for name, item in self.layer_items.items():
            cb = self.layer_checks.get(name)
            item.setVisible(on and (cb is None or cb.isChecked()))

    def _redraw(self) -> None:
        if self.grid_cfg is not None:
            self._draw(fit=False)

    # ------------------------------------------------------------------ draw --

    def _draw(self, fit: bool = True) -> None:
        cfg = self.grid_cfg
        s = self.scene
        s.clear()
        self.layer_items = {}
        try:
            cfg.grid_vectors()
        except ValueError:
            s.addText('Invalid grid (see the warnings)')
            return
        pitch = grid_pitch(cfg)
        # scene coordinates: x = X_um, y = -Y_um (Qt's y axis points down)
        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            s.addRect(QRectF(x0, -y1, x1 - x0, y1 - y0), QPen(QColor('#333'), 0),
                      QBrush(QColor('#ffffff'))).setZValue(-3)
            m = self.margin_um or 0
            if m and x1 - x0 > 2 * m and y1 - y0 > 2 * m:
                pen = QPen(QColor('#c62828'), 0, Qt.PenStyle.DashLine)
                s.addRect(QRectF(x0 + m, -(y1 - m), x1 - x0 - 2 * m, y1 - y0 - 2 * m), pen)
                t = s.addText(f'contact keep-out {m:g} µm', QFont('Segoe UI', 1))
                self._place_text(t, x0 + m, y1 - m, 0.22 * pitch, QColor('#c62828'))
        # the template / loaded mask, one item per layer
        if self.drawing is not None:
            for name, layer in self.drawing.layers.items():
                fill = QColor(layer.fill)
                fill.setAlpha(150)
                item = s.addPath(self._paths[name], QPen(Qt.PenStyle.NoPen), QBrush(fill))
                item.setZValue(-2)
                self.layer_items[name] = item
            self._apply_layer_visibility()
        # edge column: a band half a step either side of its markers
        band = QPolygonF([QPointF(x, -y) for x, y in (
            placement_um(r, c, cfg) for r, c in ((-0.5, N - 1.5), (-0.5, N - 0.5), (N - 0.5, N - 0.5), (N - 0.5, N - 1.5)))])
        s.addPolygon(band, QPen(Qt.PenStyle.NoPen), QBrush(QColor(255, 152, 0, 60)))
        # grid lines through the markers
        line = QPen(QColor('#d0d7e2'), 0)
        for i in range(N):
            xa, ya = placement_um(0, i, cfg)
            xb, yb = placement_um(N - 1, i, cfg)
            s.addLine(xa, -ya, xb, -yb, line)
            xa, ya = placement_um(i, 0, cfg)
            xb, yb = placement_um(i, N - 1, cfg)
            s.addLine(xa, -ya, xb, -yb, line)
        # markers + IDs
        dot = DOT_UM * pitch / 200.0
        brush = QBrush(QColor('#e91e63'))
        for r in range(N):
            for c in range(N):
                x, y = placement_um(r, c, cfg)
                item = s.addRect(QRectF(x - dot / 2, -y - dot / 2, dot, dot), QPen(Qt.PenStyle.NoPen), brush)
                item.setToolTip(f'{grid_id(r, c)}: X = {x:g} µm, Y = {y:g} µm')
                if self.show_ids.isChecked():
                    t = s.addText(grid_id(r, c))
                    self._place_text(t, x + dot * 0.7, y - dot * 0.2, 0.2 * pitch, QColor('#455a64'))
        # row / column letters outside the grid: one step before row A / column A
        for i, L in enumerate(LETTERS):
            x, y = placement_um(-0.8, i, cfg)
            self._place_text(s.addText(L), x - 0.12 * pitch, y + 0.18 * pitch, 0.3 * pitch, QColor('#1a237e'))
            x, y = placement_um(i, -0.8, cfg)
            self._place_text(s.addText(L), x - 0.12 * pitch, y + 0.18 * pitch, 0.3 * pitch, QColor('#1a237e'))
        # origin (0, 0) and the offsets
        axis = QPen(QColor('#1565c0'), 0)
        s.addLine(-pitch, 0, pitch, 0, axis)
        s.addLine(0, -pitch, 0, pitch, axis)
        self._place_text(s.addText('(0, 0)'), 0.1 * pitch, 0.1 * pitch, 0.22 * pitch, QColor('#1565c0'))
        ax, ay = placement_um(0, 0, cfg)
        ring = QPen(QColor('#1565c0'), 0)
        s.addEllipse(QRectF(ax - dot * 1.4, -ay - dot * 1.4, dot * 2.8, dot * 2.8), ring)
        origin_from = ('grid_origin_um' if cfg.grid_origin_um is not None
                       else 'placement_x_offset_um, placement_y_offset_um')
        self._place_text(s.addText(f'AA = ({ax:g}, {ay:g}) µm\n= ({origin_from})'),
                         ax - 0.8 * pitch, ay + 2.9 * pitch, 0.3 * pitch, QColor('#1565c0'))
        # the two steps from AA: to AB (next column) and to BA (next row)
        dim = QPen(QColor('#1565c0'), 0)
        for (r, c), name in (((0, 1), 'column step'), ((1, 0), 'row step')):
            bx, by = placement_um(r, c, cfg)
            s.addLine(ax, -ay, bx, -by, dim)
            self._place_text(s.addText(f'{name} ({bx - ax:g}, {by - ay:g}) µm'), (ax + bx) / 2, (ay + by) / 2,
                             0.18 * pitch, QColor('#1565c0'))
        rect = s.itemsBoundingRect()
        s.setSceneRect(rect.adjusted(-pitch, -pitch, pitch, pitch))
        if fit:
            self.fit()

    @staticmethod
    def _place_text(item, x_um: float, y_um: float, height_um: float, color: QColor) -> None:
        """Text sized in µm, top-left at (x_um, y_um) in chip coordinates."""
        item.setDefaultTextColor(color)
        f = item.font()
        f.setPointSizeF(12)
        item.setFont(f)
        h = item.boundingRect().height() or 1
        item.setScale(height_um / h * 1.6)
        item.setPos(QPointF(x_um, -y_um))

    def fit(self) -> None:
        r = self.scene.sceneRect()
        if not r.isEmpty():
            self.view.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)

    # ------------------------------------------------------- compact / enlarged --

    def set_compact(self, compact: bool) -> None:
        """Compact: a small view with the details below it (beside the grid-prep
        form). Not compact: view and details side by side (own window)."""
        self.compact = compact
        if compact:
            self.split.setOrientation(Qt.Orientation.Vertical)
            self.split.setSizes([380, 420])
        else:
            self.split.setOrientation(Qt.Orientation.Horizontal)
            self.split.setSizes([950, 420])
        self.fit()

    @property
    def enlarged(self) -> bool:
        return self._window is not None

    def toggle_enlarged(self) -> None:
        if self.enlarged:
            self._window.close()       # finished -> _restore
            return
        parent = self.parentWidget()
        if not isinstance(parent, QSplitter):
            return
        placeholder = QWidget()
        pv = QVBoxLayout(placeholder)
        note = QLabel('The chip & grid view is open in its own window.')
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        back = QPushButton('Bring it back here')
        back.clicked.connect(self.toggle_enlarged)
        pv.addStretch(1)
        pv.addWidget(note)
        pv.addWidget(back, 0, Qt.AlignmentFlag.AlignCenter)
        pv.addStretch(1)
        top = parent.window()     # before replaceWidget, which leaves this widget without a parent
        sizes = parent.sizes()
        parent.replaceWidget(parent.indexOf(self), placeholder)
        parent.setSizes(sizes)
        self._home = (parent, placeholder, self.compact)
        dlg = QDialog(top)
        dlg.setWindowTitle('Chip & grid')
        dlg.setWindowFlags(dlg.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint
                           | Qt.WindowType.WindowMinimizeButtonHint)
        QVBoxLayout(dlg).addWidget(self)
        self.set_compact(False)
        screen = dlg.screen().availableGeometry() if dlg.screen() else None
        if screen is not None:
            dlg.resize(int(screen.width() * 0.85), int(screen.height() * 0.85))
        else:
            dlg.resize(1400, 900)
        dlg.finished.connect(self._restore)
        self._window = dlg
        self.enlarge_btn.setText('⤡ Back to the tab')
        self.show()
        dlg.show()
        self.fit()

    def _restore(self, *_) -> None:
        if self._home is None:
            return
        parent, placeholder, compact = self._home
        self._home = None
        dlg, self._window = self._window, None
        sizes = parent.sizes()
        parent.replaceWidget(parent.indexOf(placeholder), self)
        parent.setSizes(sizes)
        placeholder.deleteLater()
        self.show()
        self.set_compact(compact)
        self.enlarge_btn.setText('⤢ Enlarge')
        if dlg is not None:
            dlg.deleteLater()

    # ----------------------------------------------------------------- panel --

    def _fill_side(self) -> None:
        cfg = self.grid_cfg
        gx0, gy0, gx1, gy1 = grid_extent(cfg)
        (ox, oy), (cx, cy), (rx, ry) = cfg.grid_vectors()
        rows = [
            ('AA at', f'({ox:g}, {oy:g}) µm'),
            ('Column step (AA → AB)', f'({cx:g}, {cy:g}) µm'),
            ('Row step (AA → BA)', f'({rx:g}, {ry:g}) µm'),
            ('Grid extent', f'X {gx0:g} … {gx1:g}, Y {gy0:g} … {gy1:g} µm'),
        ]
        if self.bounds is not None:
            x0, y0, x1, y1 = self.bounds
            rows.append(('Chip bounds', f'X {x0:g} … {x1:g}, Y {y0:g} … {y1:g} µm ({self.bounds_source})'))
        else:
            rows.append(('Chip bounds', f"<span style='color:#c62828'>unknown — {self.bounds_source}</span>"))
        if self.margin_um is not None:
            rows.append(('Contact keep-out', f'{self.margin_um:g} µm from the chip edge'))
        self.info.setText('<table>' + ''.join(f"<tr><td style='padding-right:10px'><b>{a}</b></td><td>{b}</td></tr>"
                                              for a, b in rows) + '</table>')

        path, offset, err = template_info(cfg)
        if path is None or not path.exists():
            self.template_view.clear()
            self.template_info.setText(f"<span style='color:#c62828'>Template: {err or path}</span>")
        else:
            pm = QPixmap(str(path))
            w, h = pm.width(), pm.height()
            scale = min(380 / max(1, w), 260 / max(1, h), 3.0)
            shown = pm.scaled(int(w * scale), int(h * scale), Qt.AspectRatioMode.KeepAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)
            p = QPainter(shown)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            for (cx, cy), col in (((w / 2, h / 2), QColor('#9e9e9e')), (offset, QColor('#e53935'))):
                p.setPen(QPen(col, 2))
                x, y, a = cx * scale, cy * scale, 10
                p.drawLine(QPointF(x - a, y), QPointF(x + a, y))
                p.drawLine(QPointF(x, y - a), QPointF(x, y + a))
            p.end()
            self.template_view.setPixmap(shown)
            self.template_info.setText(
                f'<code>{path.name}</code>, {w} × {h} px. Core at ({offset[0]:.1f}, {offset[1]:.1f}) px, '
                f'({offset[0] - w / 2:+.1f}, {offset[1] - h / 2:+.1f}) px from the image centre.')
        self._fill_layers()
        warns = warnings_for(cfg, self.bounds, self.margin_um)
        self.warnings.setText(''.join(f"<p style='color:#b26a00'>⚠ {w}</p>" for w in warns))

    def _fill_layers(self) -> None:
        while self.layers_grid.count():
            w = self.layers_grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        old = {n: cb.isChecked() for n, cb in self.layer_checks.items()}
        self.layer_checks = {}
        tpl = self.template_path()
        shown = self.mask_path or tpl
        if self.drawing is None:
            self.mask_label.setText(f"<span style='color:#c62828'>Template CIF: {self.drawing_error}</span>")
        else:
            src = 'the profile\'s template' if self.mask_path is None else 'loaded CIF (not the profile\'s template)'
            b = self.drawing.bounds
            ext = f', extent X {b[0]:g} … {b[2]:g}, Y {b[1]:g} … {b[3]:g} µm' if b else ''
            self.mask_label.setText(f'<code>{shown.name}</code> — {src}{ext}')
            for i, (name, layer) in enumerate(self.drawing.layers.items()):
                cb = QCheckBox(name)
                cb.setChecked(old.get(name, True))
                cb.toggled.connect(self._apply_layer_visibility)
                sw = QLabel()
                sw.setFixedSize(28, 16)
                sw.setStyleSheet(f'background: {layer.fill}; border: 1px solid {layer.outline}')
                self.layers_grid.addWidget(sw, i, 0)
                self.layers_grid.addWidget(cb, i, 1)
                self.layers_grid.addWidget(QLabel(f'{len(layer.boxes)} boxes, {len(layer.polygons)} polygons'), i, 2)
                self.layer_checks[name] = cb
            self._apply_layer_visibility()
        same = self.mask_path is None or (tpl is not None and tpl.exists()
                                          and self.mask_path.resolve() == tpl.resolve())
        self.use_btn.setEnabled(not same and self.profile is not None)
        self.back_btn.setEnabled(self.mask_path is not None)

    def hover(self, x_um: float, y_um: float) -> None:
        cfg = self.grid_cfg
        if cfg is None:
            return
        try:
            r, c = cfg.grid_indices_at(x_um, y_um)
        except ValueError:
            return
        row, col = round(r), round(c)
        text = f'Cursor: X = {x_um:.0f} µm, Y = {y_um:.0f} µm'
        if 0 <= row < N and 0 <= col < N:
            gx, gy = placement_um(row, col, cfg)
            gid = grid_id(row, col)
            text = (f"<b>{gid}</b>: X = {gx:g} µm, Y = {gy:g} µm — where an image named <code>{gid}.png</code> "
                    f"is placed (its left marker)<br>{text}")
            if col == N - 1:
                text += "<br><span style='color:#b26a00'>⚠ rightmost column: no right-hand marker</span>"
        self._hover_text = text
        self.hover_label.setText(text)
