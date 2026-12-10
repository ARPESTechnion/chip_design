"""
"Test marker template…" (Chip & Grid tool): run grid prep's marker detection
with the profile's marker template and the grid-prep form's current values
(unsaved edits included) on the dataset's images -- one at a time, or all
of them in one go -- and show where the two markers land: the whole top of
the image, plus a close-up of each marker to judge the exact point.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QProgressDialog, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from .image_view import bgr_to_qimage
from .marker_template_dialog import IMAGES, _ImageView, marker_closeup, test_marker_template

IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
LEFT, RIGHT = (0, 0, 255), (0, 200, 0)   # BGR: red = left (the image's grid ID), green = right


def _short_reason(res: dict) -> str:
    if res['ok']:
        return f"{res['spacing_px']:.0f} px apart"
    text = res['text'].replace('Marker detection failed: ', '')
    return text.split(' Whole-template correlation')[0][:90]


class MarkerTestDialog(QDialog):
    def __init__(self, parent=None, grid_cfg=None, detection_cfg_path: Path | None = None,
                 image_folder: Path | None = None):
        super().__init__(parent)
        self.setWindowTitle('Test marker template')
        self.grid_cfg = grid_cfg
        self.detection_cfg_path = detection_cfg_path
        self.results: dict[str, dict] = {}     # image path -> result (without the big arrays)

        v = QVBoxLayout(self)
        tpl = getattr(grid_cfg, 'marker_template_path', None) or 'crosshair_template.png (default)'
        head = QLabel(f"Template: <b>{tpl}</b> — with the Grid preparation form's current values, unsaved "
                      'edits included. Red + = left marker (the image\'s grid ID), green + = right.')
        head.setWordWrap(True)
        v.addWidget(head)

        row = QHBoxLayout()
        self.folder_label = QLabel()
        row.addWidget(self.folder_label, 1)
        other = QPushButton('Other folder…')
        other.clicked.connect(self._choose_folder)
        row.addWidget(other)
        self.prev_btn = QPushButton('◀')
        self.prev_btn.setToolTip('Previous image (Page Up)')
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn = QPushButton('▶')
        self.next_btn.setToolTip('Next image (Page Down)')
        self.next_btn.clicked.connect(lambda: self.step(1))
        self.image_combo = QComboBox()
        self.image_combo.setMinimumWidth(160)
        self.image_combo.currentIndexChanged.connect(self._on_combo)
        row.addWidget(self.prev_btn)
        row.addWidget(self.image_combo)
        row.addWidget(self.next_btn)
        self.all_btn = QPushButton('Test all images')
        self.all_btn.setToolTip('Run the test on every image of the folder and list the results.')
        self.all_btn.clicked.connect(self.test_all)
        row.addWidget(self.all_btn)
        v.addLayout(row)

        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.result_label)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel('Test all images to list them here.')
        self.summary.setWordWrap(True)
        lv.addWidget(self.summary)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._on_list)
        lv.addWidget(self.list, 1)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        closeups = QHBoxLayout()
        self.left_close = QLabel()
        self.right_close = QLabel()
        for lab, name in ((self.left_close, 'Left marker'), (self.right_close, 'Right marker')):
            box = QVBoxLayout()
            box.addWidget(QLabel(f'<b>{name}</b> (×4)'))
            lab.setFixedSize(400, 400)
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lab.setStyleSheet('background: #333')
            box.addWidget(lab)
            closeups.addLayout(box)
        closeups.addStretch(1)
        rv.addLayout(closeups)
        self.view = _ImageView()
        rv.addWidget(self.view, 1)
        split.addWidget(right)
        split.setSizes([260, 1000])
        v.addWidget(split, 1)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.resize(1300, 900)
        self.set_folder(image_folder)

    # ------------------------------------------------------------- images --

    def set_folder(self, folder: Path | None) -> None:
        self.folder = Path(folder) if folder is not None and Path(folder).is_dir() else None
        self.folder_label.setText(f'Images: {self.folder}' if self.folder else 'No image folder: choose one.')
        self.results.clear()
        self.list.clear()
        self.summary.setText('Test all images to list them here.')
        self.image_combo.blockSignals(True)
        self.image_combo.clear()
        if self.folder is not None:
            for p in sorted(self.folder.iterdir()):
                if p.suffix.lower() in IMAGE_EXT:
                    self.image_combo.addItem(p.name, str(p))
        self.image_combo.blockSignals(False)
        self._update_steps()
        if self.image_combo.count():
            self.image_combo.setCurrentIndex(0)
            self._on_combo()

    def _choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, 'Image folder', str(self.folder or ''))
        if d:
            self.set_folder(Path(d))

    def step(self, d: int) -> None:
        i = self.image_combo.currentIndex() + d
        if 0 <= i < self.image_combo.count():
            self.image_combo.setCurrentIndex(i)

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_PageDown:
            self.step(1)
        elif e.key() == Qt.Key.Key_PageUp:
            self.step(-1)
        else:
            super().keyPressEvent(e)

    def _update_steps(self) -> None:
        i, n = self.image_combo.currentIndex(), self.image_combo.count()
        self.prev_btn.setEnabled(i > 0)
        self.next_btn.setEnabled(0 <= i < n - 1)
        self.all_btn.setEnabled(n > 0)

    def _on_combo(self) -> None:
        self._update_steps()
        data = self.image_combo.currentData()
        if data:
            self.show_image(Path(data))

    def _on_list(self, item) -> None:
        if item is None:
            return
        i = self.image_combo.findData(item.data(Qt.ItemDataRole.UserRole))
        if i >= 0 and i != self.image_combo.currentIndex():
            self.image_combo.setCurrentIndex(i)

    # ---------------------------------------------------------------- test --

    def run(self, path: Path) -> dict:
        return test_marker_template(path, self.grid_cfg, self.detection_cfg_path)

    def show_image(self, path: Path) -> dict:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = self.run(path)
        finally:
            QApplication.restoreOverrideCursor()
        self.results[str(path)] = {k: res[k] for k in ('ok', 'text', 'spacing_px')}
        colour = '#2e7d32' if res['ok'] else '#c62828'
        self.result_label.setText(f"<b>{path.name}</b>: <span style='color:{colour}'>{res['text']}</span>")
        for lab, key, col in ((self.left_close, 'left', LEFT), (self.right_close, 'right', RIGHT)):
            if res.get(key) is not None and res.get('bgr') is not None:
                big = marker_closeup(res['bgr'], res[key], col)
                lab.setPixmap(QPixmap.fromImage(bgr_to_qimage(np.ascontiguousarray(big))))
            else:
                lab.clear()
                lab.setText("<span style='color:#ccc'>not found</span>")
        if res.get('image') is not None:
            self.view.set_array(res['image'])
            QTimer.singleShot(0, self.view.fit)
        return res

    def test_all(self) -> None:
        paths = [Path(self.image_combo.itemData(i)) for i in range(self.image_combo.count())]
        prog = QProgressDialog('Testing marker detection…', 'Stop', 0, len(paths), self)
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        self.list.clear()
        n_ok = 0
        for k, p in enumerate(paths):
            prog.setValue(k)
            prog.setLabelText(f'Testing {p.name} ({k + 1}/{len(paths)})…')
            QApplication.processEvents()
            if prog.wasCanceled():
                break
            res = self.run(p)
            self.results[str(p)] = {key: res[key] for key in ('ok', 'text', 'spacing_px')}
            n_ok += res['ok']
            item = QListWidgetItem(f"{'✓' if res['ok'] else '✗'} {p.stem}: {_short_reason(res)}")
            item.setData(Qt.ItemDataRole.UserRole, str(p))
            item.setToolTip(res['text'])
            item.setForeground(QColor('#2e7d32' if res['ok'] else '#c62828'))
            self.list.addItem(item)
        prog.setValue(len(paths))
        done = self.list.count()
        spacings = [r['spacing_px'] for r in self.results.values() if r['ok']]
        extra = (f" Spacing {min(spacings):.0f}–{max(spacings):.0f} px (median {float(np.median(spacings)):.0f})."
                 if spacings else '')
        self.summary.setText(f'<b>Both markers found in {n_ok} of {done}</b> images'
                             f"{'' if done == len(paths) else f' (stopped; {len(paths)} in the folder)'}.{extra} "
                             'Click one to look at it. Found is not the same as right: check the close-ups.')
