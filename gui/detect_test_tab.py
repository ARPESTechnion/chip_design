"""
Detection test tab: run flake detection on ONE image, in-process (no MATLAB,
no output folder), and re-run it a moment after every parameter change. The
form is the profile's detection config; "Apply to profile" saves the edited
values into that file (merge-save, like the Configuration tab).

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
from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)

from .config_tab import StageForm
from .image_view import ZoomView
from .services.profiles import Profile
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
    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings('FlakeForge', 'GUI')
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

        v = QVBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)

        # left: the detection config form -------------------------------------
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.title = QLabel('No profile')
        self.title.setStyleSheet('font-weight: bold')
        top.addWidget(self.title, 1)
        self.advanced_check = QCheckBox('Show advanced')
        top.addWidget(self.advanced_check)
        lv.addLayout(top)
        self.filter_edit = QLineEdit(placeholderText='Filter fields…')
        lv.addWidget(self.filter_edit)
        self.help_view = QTextBrowser()
        self.help_view.setMaximumHeight(110)
        self.form = StageForm('detection', self.help_view)
        self.form.edited.connect(self.schedule)
        self.form.dirty_changed.connect(self._on_dirty)
        lv.addWidget(self.form, 1)
        lv.addWidget(self.help_view)
        fb = QHBoxLayout()
        self.dirty_label = QLabel()
        fb.addWidget(self.dirty_label, 1)
        self.revert_btn = QPushButton('Revert')
        self.revert_btn.clicked.connect(self.form.revert)
        self.revert_btn.clicked.connect(self.schedule)
        self.apply_btn = QPushButton('Apply to profile')
        self.apply_btn.setStyleSheet('font-weight: bold')
        self.apply_btn.setToolTip("Save these values into the profile's detection config file.")
        self.apply_btn.clicked.connect(self.apply_to_profile)
        fb.addWidget(self.revert_btn)
        fb.addWidget(self.apply_btn)
        lv.addLayout(fb)
        split.addWidget(left)
        self.filter_edit.textChanged.connect(self._apply_filter)
        self.advanced_check.toggled.connect(self._apply_filter)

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
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([470, 1030])
        for key, d in ((Qt.Key.Key_PageUp, -1), (Qt.Key.Key_PageDown, 1)):
            QShortcut(QKeySequence(key), self, lambda d=d: self.step_image(d),
                      context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        for key, d in ((Qt.Key.Key_Left, -1), (Qt.Key.Key_Right, 1)):
            QShortcut(QKeySequence(key), self.view, lambda d=d: self.step_image(d),
                      context=Qt.ShortcutContext.WidgetShortcut)
        self.other_form = None   # the Configuration tab's detection form (set by the main window)
        self._result = None
        v.addWidget(split, 1)

        self._annotated = None
        self._apply_filter()
        self._on_dirty(False)

    # -------------------------------------------------------------- profile --

    def set_profile(self, profile: Profile | None, input_folder: Path | None = None) -> None:
        self.profile = profile
        if profile is None:
            self.title.setText('No profile')
            return
        self.title.setText(f'Detection config of {profile.name}')
        try:
            self.form.load(profile.stage_configs['detection'])
        except Exception as e:  # noqa: BLE001
            self.form.file_label.setText(f"<span style='color:#c62828'>Cannot load: {e}</span>")
        self.set_image_folder(input_folder)
        self._apply_filter()
        self.schedule()

    def reload_if_clean(self, path: Path) -> None:
        """The same file was saved elsewhere (Configuration tab)."""
        if self.form.path is not None and Path(path).resolve() == self.form.path.resolve() \
                and not self.form.changes():
            self.form.load(self.form.path)
            self.schedule()

    def set_image_folder(self, folder: Path | None) -> None:
        """Fill the image list from a folder and show one image: the current
        one if it is in the folder, else the last one used, else the first."""
        self.image_combo.blockSignals(True)
        self.image_combo.clear()
        if folder is not None and Path(folder).is_dir():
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

    def _apply_filter(self) -> None:
        self.form.apply_filter(self.advanced_check.isChecked(), self.filter_edit.text())

    def _on_dirty(self, dirty: bool) -> None:
        self.apply_btn.setEnabled(dirty)
        self.revert_btn.setEnabled(dirty)
        self.dirty_label.setText('Edited — not saved to the profile yet' if dirty else '')

    def apply_to_profile(self) -> int:
        """Save the edited values into the profile's detection file. If the
        Configuration tab has its own unsaved edits of the same file, ask
        first: they are discarded (that tab reloads the file)."""
        changes = self.form.changes()
        if not changes:
            return 0
        other = self.other_form
        if other is not None and other.path is not None and self.form.path is not None \
                and other.path.resolve() == self.form.path.resolve() and other.changes():
            names = ', '.join(sorted(other.changes()))
            ans = QMessageBox.question(
                self, 'Unsaved edits in the Configuration tab',
                f"The Configuration tab has unsaved edits of the same detection file ({names}).\n\n"
                "Apply these test values and discard those edits?")
            if ans != QMessageBox.StandardButton.Yes:
                return 0
            other.revert()
        try:
            n = self.form.save()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, 'Not saved', str(e))
            return 0
        shown = ', '.join(sorted(changes)[:6]) + (' …' if len(changes) > 6 else '')
        self.dirty_label.setText(f"<span style='color:#2e7d32'>Saved {n} value(s) to {self.form.path.name}: "
                                 f"{shown}</span>")
        self.dirty_label.setToolTip('\n'.join(f'{k} = {v}' for k, v in sorted(changes.items())))
        return n

    # ---------------------------------------------------------------- image --

    def _browse(self) -> None:
        start = str(self.image.parent if self.image else '')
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

    def _show(self, keep_view: bool = False) -> None:
        if self.image is None:
            return
        if self.original_check.isChecked() or self._annotated is None:
            self.view.set_image_file(self.image)
            return
        arr = self._annotated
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
