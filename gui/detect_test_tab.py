"""
Detection test: run flake detection on ONE image, in-process (no MATLAB,
no output folder), and re-run it a moment after every parameter change. The
form is the Flake detection tab's form (shown on its left); its Save writes the
values into the profile's detection file.

Colours in the annotated image (flake_detection.detector._annotate_image):
green passed, red size, blue border, grey shape, orange colour, yellow
texture, purple isolation; magenta box = dark spot.
"""

from __future__ import annotations

import copy
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)

from .config_tab import StageForm
from .image_view import ZoomView
from .services.profiles import Profile
from .services.settings import gui_settings
from .widgets import RangeEditor

IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
DEBOUNCE_MS = 350
LEGEND = ("<span style='color:#00a000'>■ passed</span> · <span style='color:#d00000'>■ size</span> · "
          "<span style='color:#0050ff'>■ border</span> · <span style='color:#888'>■ shape</span> · "
          "<span style='color:#ff8c00'>■ colour</span> · <span style='color:#c8b400'>■ texture</span> · "
          "<span style='color:#a000a0'>■ isolation</span> · <span style='color:#ff00ff'>□ dark spot</span>")
FLAKE_COLUMNS = ['#', 'Chosen', 'Score', 'Area px', 'Solidity', 'Colour frac.', 'Texture', 'Isolation']


def detect_one(image: Path, config) -> tuple[object, object]:
    """(ImageResult or None, annotated BGR array or None) for one image."""
    from flake_detection.detector import _process_image
    with tempfile.TemporaryDirectory(prefix='flakeforge_test_', ignore_cleanup_errors=True) as d:
        result = _process_image(Path(image), config, Path(d))
        ann = Path(d) / Path(image).name
        annotated = cv2.imread(str(ann)) if ann.exists() else None
    return result, annotated


class _Signals(QObject):
    done = Signal(int, object, object, float, str)   # token, result, annotated, seconds, error


class _Job(QRunnable):
    def __init__(self, token: int, image: Path, config, signals: _Signals):
        super().__init__()
        self.token, self.image, self.config, self.signals = token, image, config, signals

    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            res, ann = detect_one(self.image, self.config)
            err = '' if res is not None else f'could not read {self.image.name}'
        except Exception as e:  # noqa: BLE001 -- show it, don't kill the GUI
            res, ann, err = None, None, f'{type(e).__name__}: {e}'
        try:
            self.signals.done.emit(self.token, res, ann, time.perf_counter() - t0, err)
        except RuntimeError:
            pass  # tab closed meanwhile


class DetectTestTab(QWidget):
    """The detection test, shown beside the Flake detection form. `form` is
    that form: every edit re-runs detection on the shown image; saving is the
    form's own Save. Without a form (tests, stand-alone) it makes its own."""

    def __init__(self, parent=None, form: StageForm | None = None):
        super().__init__(parent)
        self.settings = gui_settings()
        self.profile: Profile | None = None
        self.image: Path | None = None
        self._token = 0
        self._running = False
        self._pending = False
        self._signals = _Signals(self)
        self._signals.done.connect(self._on_done)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._timer = QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self._timer.timeout.connect(self.run_now)
        self.form = form if form is not None else StageForm('detection', QTextBrowser())
        self.form.edited.connect(self.schedule)
        self.form.dirty_changed.connect(lambda _d: self.schedule())   # revert / reload
        # the colour picker's "Show markers" uses this form's current values
        RangeEditor.detection_config_source = lambda: (
            self.form.current_config() if self.form.loaded is not None else None)

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        head = QLabel('<b>Detection test</b> — runs the values on the left on one image, '
                      'a moment after every change (nothing is saved).')
        head.setWordWrap(True)
        v.addWidget(head)

        # right: image + result ----------------------------------------------
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        pick = QHBoxLayout()
        pick.addWidget(QLabel('Image'))
        self.image_combo = QComboBox()
        self.image_combo.setMinimumWidth(200)
        self.image_combo.currentIndexChanged.connect(self._on_combo)
        pick.addWidget(self.image_combo, 1)
        self.prev_btn = QPushButton('◀')
        self.prev_btn.setToolTip('Previous image (Page Up, or ← over the image)')
        self.prev_btn.clicked.connect(lambda: self.step_image(-1))
        self.next_btn = QPushButton('▶')
        self.next_btn.setToolTip('Next image (Page Down, or → over the image)')
        self.next_btn.clicked.connect(lambda: self.step_image(1))
        for b in (self.prev_btn, self.next_btn):
            b.setFixedWidth(36)
        pick.insertWidget(1, self.prev_btn)
        pick.addWidget(self.next_btn)
        browse = QPushButton('Browse…')
        browse.clicked.connect(self._browse)
        pick.addWidget(browse)
        self.original_check = QCheckBox('Show original')
        self.original_check.toggled.connect(self._show)
        pick.addWidget(self.original_check)
        self.markers_check = QCheckBox('Show markers (M)')
        self.markers_check.setToolTip('As the review window: marker pixels (marker colour + bright crosshair '
                                      'arms, never part of a flake) shaded magenta at alpha 0.5, and the '
                                      'marker_dilation_px ring around them (left out of isolation only) at '
                                      '0.25. Uses the values on the left.')
        self.markers_check.toggled.connect(lambda _c: self._show(keep_view=True))
        pick.addWidget(self.markers_check)
        rv.addLayout(pick)
        self.status = QLabel('Choose an image.')
        self.status.setWordWrap(True)
        rv.addWidget(self.status)
        self.view = ZoomView()
        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.addWidget(self.view)
        below = QWidget()
        bv = QVBoxLayout(below)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.addWidget(QLabel(LEGEND + "  ·  click a row to highlight that flake"))
        self.flakes = QTableWidget(0, len(FLAKE_COLUMNS))
        self.flakes.setHorizontalHeaderLabels(FLAKE_COLUMNS)
        self.flakes.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.flakes.verticalHeader().setVisible(False)
        self.flakes.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.flakes.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.flakes.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.flakes.itemSelectionChanged.connect(self._highlight)
        bv.addWidget(self.flakes, 1)
        vsplit.addWidget(below)
        vsplit.setStretchFactor(0, 4)
        vsplit.setStretchFactor(1, 1)
        vsplit.setSizes([620, 170])
        rv.addWidget(vsplit, 1)
        v.addWidget(right, 1)
        for key, d in ((Qt.Key.Key_PageUp, -1), (Qt.Key.Key_PageDown, 1)):
            QShortcut(QKeySequence(key), self, lambda d=d: self.step_image(d),
                      context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence(Qt.Key.Key_M), self.view, self.markers_check.toggle,
                  context=Qt.ShortcutContext.WidgetShortcut)
        for key, d in ((Qt.Key.Key_Left, -1), (Qt.Key.Key_Right, 1)):
            QShortcut(QKeySequence(key), self.view, lambda d=d: self.step_image(d),
                      context=Qt.ShortcutContext.WidgetShortcut)
        self._result = None
        self._annotated = None
        self._marker_cache: tuple | None = None   # (key, mask) for the shown image + marker values

    # -------------------------------------------------------------- profile --

    def set_profile(self, profile: Profile | None, input_folder: Path | None = None) -> None:
        """The form itself is loaded by its stage page; this picks the images."""
        self.profile = profile
        self.set_image_folder(input_folder)
        self.schedule()

    def set_image_folder(self, folder: Path | None) -> None:
        """Fill the image list from a folder and show one image: the current
        one if it is in the folder, else the last one used, else the first."""
        self.folder = Path(folder) if folder is not None and Path(folder).is_dir() else None
        self.image_combo.blockSignals(True)
        self.image_combo.clear()
        if self.folder is not None:
            for p in sorted(Path(folder).iterdir()):
                if p.suffix.lower() in IMAGE_EXT:
                    self.image_combo.addItem(p.name, str(p))
        self.image_combo.blockSignals(False)
        for cand in (self.image, self.settings.value('detect_test/last_image', '') or None):
            if cand is not None and self.image_combo.findData(str(cand)) >= 0:
                target = Path(cand)
                break
        else:
            target = Path(self.image_combo.itemData(0)) if self.image_combo.count() else self.image
        if target is not None:
            self.set_image(target)   # also re-selects it in the list
        self._update_step_buttons()

    def step_image(self, d: int) -> None:
        i = self.image_combo.currentIndex() + d
        if 0 <= i < self.image_combo.count():
            self.set_image(Path(self.image_combo.itemData(i)))

    def _update_step_buttons(self) -> None:
        i, n = self.image_combo.currentIndex(), self.image_combo.count()
        self.prev_btn.setEnabled(i > 0)
        self.next_btn.setEnabled(0 <= i < n - 1)

    # ---------------------------------------------------------------- image --

    def _browse(self) -> None:
        """Start in the profile's input folder (the Run tab's), not wherever the last image was."""
        folder = getattr(self, 'folder', None)
        start = str(folder if folder is not None else self.image.parent if self.image else '')
        p, _ = QFileDialog.getOpenFileName(self, 'Test image', start, 'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)')
        if p:
            self.set_image(Path(p))

    def _on_combo(self) -> None:
        data = self.image_combo.currentData()
        if data:
            self.set_image(Path(data))

    def set_image(self, path: Path) -> None:
        self.image = Path(path)
        if self.image_combo.findData(str(self.image)) < 0:
            self.image_combo.blockSignals(True)
            self.image_combo.addItem(self.image.name, str(self.image))
            self.image_combo.blockSignals(False)
        self.image_combo.blockSignals(True)
        self.image_combo.setCurrentIndex(self.image_combo.findData(str(self.image)))
        self.image_combo.blockSignals(False)
        self._update_step_buttons()
        self.settings.setValue('detect_test/last_image', str(self.image))
        RangeEditor.sample_image = self.image   # the eyedropper opens on this image
        self._annotated = None
        self._result = None
        self.flakes.setRowCount(0)
        self.view.set_image_file(self.image)
        self.run_now()

    # ------------------------------------------------------------ detection --

    def schedule(self) -> None:
        self._timer.start()

    def run_now(self) -> None:
        if self.image is None or self.form.loaded is None:
            return
        problems = self.form.problems()
        if problems:
            self.status.setText("<span style='color:#c62828'>Not run: " + '; '.join(problems) + '</span>')
            return
        if self._running:
            self._pending = True   # run again with the newest values when this one ends
            return
        self._running = True
        self._token += 1
        self.status.setText(f'Detecting on {self.image.name}…')
        self._pool.start(_Job(self._token, self.image, copy.deepcopy(self.form.current_config()), self._signals))

    def _on_done(self, token: int, result, annotated, seconds: float, error: str) -> None:
        self._running = False
        if self._pending:
            self._pending = False
            self.run_now()
            return
        if error:
            self.status.setText(f"<span style='color:#c62828'>{error}</span>")
            return
        self._annotated = annotated
        self._result = result
        if self.markers_check.isChecked():
            self._show(keep_view=True)   # the marker values may have changed too
        self.flakes.blockSignals(True)
        self.flakes.clearSelection()
        self.flakes.blockSignals(False)
        self._show(keep_view=True)
        flakes = result.flakes
        chosen = [f for f in flakes if f.chosen]
        dark = len(result.dark_spots)
        self.status.setText(
            f"<b>{len(chosen)} flake(s) chosen</b> of {result.num_candidates} size-passing candidate(s)"
            + (f", best score {result.best_score:.2f}" if chosen else '')
            + (f", <span style='color:#a000a0'>{dark} dark spot(s)</span>" if dark else '')
            + f" · {seconds:.1f}s")
        self.flakes.setRowCount(len(flakes))
        for r, f in enumerate(flakes):
            for c, text in enumerate([str(r + 1), 'yes' if f.chosen else '', f'{f.final_score:.2f}', f'{f.area_px:.0f}',
                                      f'{f.solidity:.2f}', f'{f.color_fraction:.2f}', f'{f.texture_score:.2f}',
                                      f'{f.isolation_score:.2f}']):
                self.flakes.setItem(r, c, QTableWidgetItem(text))

    def _marker_mask(self):
        """The marker mask of the shown image with the form's current values
        (cached), or None if marker removal is off or a value is invalid."""
        from flake_detection.detector import marker_masks
        try:
            cfg = self.form.current_config() if self.form.loaded is not None else None
        except Exception:  # noqa: BLE001 -- an invalid value on the form: no overlay
            cfg = None
        if cfg is None or not cfg.marker_removal_enabled:
            return None
        key = (str(self.image), cfg.marker_color_mode, repr(cfg.marker_range()), cfg.marker_bright_threshold,
               cfg.marker_dilation_px, cfg.blur_kernel_size)
        if self._marker_cache is None or self._marker_cache[0] != key:
            img = cv2.imdecode(np.fromfile(str(self.image), np.uint8), cv2.IMREAD_COLOR)
            self._marker_cache = (key, None if img is None else marker_masks(img, cfg))
        return self._marker_cache[1]

    def _show(self, keep_view: bool = False) -> None:
        if self.image is None:
            return
        shade = self.markers_check.isChecked()
        if self.original_check.isChecked() or self._annotated is None:
            if not shade:
                self.view.set_image_file(self.image)
                return
            arr = cv2.imdecode(np.fromfile(str(self.image), np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                self.view.set_image_file(self.image)
                return
        else:
            arr = self._annotated
        if shade:
            from flake_detection.detector import shade_markers
            arr = shade_markers(arr, self._marker_mask())
        row = self.flakes.currentRow() if self.flakes.selectedItems() else -1
        if self._result is not None and 0 <= row < len(self._result.flakes):
            x, y, w, h = (int(v) for v in self._result.flakes[row].bbox)
            arr = arr.copy()
            pad = max(6, int(0.15 * max(w, h)))
            th = max(2, arr.shape[1] // 400)
            cv2.rectangle(arr, (x - pad, y - pad), (x + w + pad, y + h + pad), (255, 255, 0), th)
            cv2.putText(arr, f'#{row + 1}', (x - pad, max(14, y - pad - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 + th * 0.2, (255, 255, 0), th)
        self.view.set_array(arr, keep_view=keep_view)

    def _highlight(self) -> None:
        self._show(keep_view=True)

    def wait_idle(self, timeout_ms: int = 60_000) -> bool:
        """For tests: let the pending debounce fire and the worker finish."""
        from PySide6.QtCore import QCoreApplication, QElapsedTimer
        t = QElapsedTimer()
        t.start()
        while (self._timer.isActive() or self._running or self._pending) and t.elapsed() < timeout_ms:
            QCoreApplication.processEvents()
            self._pool.waitForDone(20)
        QCoreApplication.processEvents()
        return not (self._timer.isActive() or self._running or self._pending)
