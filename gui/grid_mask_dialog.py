"""
"Convert grid image to mask…": threshold an image of a grid (a photo,
screenshot or scan of the chip) into polygons and save them as a CIF mask
that the Chip & Grid view can show and the profile can use as its template.

White regions after thresholding become polygons (outer outlines only);
"Invert" makes dark features the mask instead. The image is placed on the
chip by its scale (µm per pixel) and where its centre goes.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from .image_view import ZoomView
from .services.cif_view import MaskSettings, image_mask, mask_cif_text, mask_polygons, px_to_um

IMAGES = 'Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)'


class GridImageToMaskDialog(QDialog):
    def __init__(self, parent=None, chip_bounds=None, grid_cfg=None, image: Path | None = None):
        super().__init__(parent)
        self.setWindowTitle('Convert a grid image to a CIF mask')
        self.chip_bounds = chip_bounds
        self.gray: np.ndarray | None = None
        self.image_path: Path | None = None
        self.polys: list[np.ndarray] = []
        self.saved_path: Path | None = None
        self._timer = QTimer(self, singleShot=True, interval=150)
        self._timer.timeout.connect(self.update_preview)

        h = QHBoxLayout(self)
        left = QWidget()
        left.setFixedWidth(360)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        intro = QLabel('Bright features (white after thresholding) become mask polygons. Tick <i>Invert</i> '
                       'if your features are dark. Only outer outlines are kept.')
        intro.setWordWrap(True)
        lv.addWidget(intro)
        f = QFormLayout()
        row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        row.addWidget(self.path_edit, 1)
        b = QPushButton('Browse…')
        b.clicked.connect(self._browse)
        row.addWidget(b)
        f.addRow('Image', row)
        self.otsu = QCheckBox('automatic (Otsu)')
        self.otsu.setChecked(True)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 255)
        self.slider.setValue(128)
        self.t_spin = QSpinBox()
        self.t_spin.setRange(0, 255)
        self.t_spin.setValue(128)
        self.slider.valueChanged.connect(self.t_spin.setValue)
        self.t_spin.valueChanged.connect(self.slider.setValue)
        trow = QHBoxLayout()
        trow.addWidget(self.slider, 1)
        trow.addWidget(self.t_spin)
        f.addRow('Threshold', self.otsu)
        f.addRow('', trow)
        self.invert = QCheckBox('dark features are the mask')
        f.addRow('Invert', self.invert)
        self.blur = self._spin(0, 20, 0, ' px', 'Gaussian blur radius before thresholding')
        f.addRow('Blur', self.blur)
        self.min_area = self._dspin(0, 1e7, 20, ' px²', 'Drop regions smaller than this (noise)')
        f.addRow('Min area', self.min_area)
        self.simplify = self._dspin(0, 50, 1.0, ' px', 'Max deviation when simplifying outlines (0 = keep every pixel step)')
        f.addRow('Simplify', self.simplify)
        self.scale = self._dspin(1e-4, 1e4, 1.0, ' µm/px', 'Size of one image pixel on the chip')
        self.scale.setDecimals(4)
        srow = QHBoxLayout()
        srow.addWidget(self.scale, 1)
        self.fit_btn = QPushButton('Fit to chip width')
        self.fit_btn.setToolTip("Scale so the image width equals the chip width from the profile's template.")
        self.fit_btn.clicked.connect(self.fit_to_chip)
        self.fit_btn.setEnabled(chip_bounds is not None)
        srow.addWidget(self.fit_btn)
        f.addRow('Scale', srow)
        self.cx = self._dspin(-1e6, 1e6, 0, ' µm', 'Chip X of the image centre')
        self.cy = self._dspin(-1e6, 1e6, 0, ' µm', 'Chip Y of the image centre')
        f.addRow('Centre X', self.cx)
        f.addRow('Centre Y', self.cy)
        self.layer = self._spin(0, 999, 108, '', 'CIF layer number for the mask')
        f.addRow('CIF layer', self.layer)
        lv.addLayout(f)
        self.status = QLabel('Choose an image.')
        self.status.setWordWrap(True)
        lv.addWidget(self.status)
        lv.addStretch(1)
        self.buttons = QDialogButtonBox()
        self.save_btn = self.buttons.addButton('Save CIF mask…', QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        self.save_btn.clicked.connect(self._save_dialog)
        self.buttons.rejected.connect(self.reject)
        self.save_btn.setEnabled(False)
        lv.addWidget(self.buttons)
        h.addWidget(left)
        self.view = ZoomView()
        h.addWidget(self.view, 1)
        self.resize(1300, 820)

        for w in (self.otsu, self.invert):
            w.toggled.connect(self.schedule)
        self.otsu.toggled.connect(lambda on: (self.slider.setEnabled(not on), self.t_spin.setEnabled(not on)))
        self.slider.setEnabled(False)
        self.t_spin.setEnabled(False)
        for w in (self.t_spin, self.blur, self.min_area, self.simplify):
            w.valueChanged.connect(self.schedule)
        if chip_bounds is not None:
            x0, y0, x1, y1 = chip_bounds
            self.cx.setValue((x0 + x1) / 2)
            self.cy.setValue((y0 + y1) / 2)
        if image is not None:
            self.load_image(Path(image))

    @staticmethod
    def _spin(lo, hi, val, suffix, tip) -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        return s

    @staticmethod
    def _dspin(lo, hi, val, suffix, tip) -> QDoubleSpinBox:
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        s.setSuffix(suffix)
        s.setToolTip(tip)
        s.setKeyboardTracking(False)
        return s

    def _browse(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, 'Image of the grid', str(self.image_path or ''), IMAGES)
        if p:
            self.load_image(Path(p))

    def load_image(self, path: Path) -> None:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            self.status.setText(f"<span style='color:#c62828'>Cannot read {path.name}</span>")
            return
        self.gray, self.image_path = gray, Path(path)
        self.path_edit.setText(str(path))
        if self.chip_bounds is not None:
            self.fit_to_chip()
        self.update_preview()
        self.view.fit()

    def fit_to_chip(self) -> None:
        if self.gray is not None and self.chip_bounds is not None:
            x0, _, x1, _ = self.chip_bounds
            self.scale.setValue((x1 - x0) / self.gray.shape[1])

    def settings(self) -> MaskSettings:
        return MaskSettings(threshold=None if self.otsu.isChecked() else self.t_spin.value(),
                            invert=self.invert.isChecked(), blur_px=self.blur.value(),
                            min_area_px=self.min_area.value(), simplify_px=self.simplify.value(),
                            um_per_px=self.scale.value(), centre_x_um=self.cx.value(), centre_y_um=self.cy.value(),
                            layer=self.layer.value())

    def schedule(self) -> None:
        self._timer.start()

    def update_preview(self) -> None:
        if self.gray is None:
            return
        s = self.settings()
        mask, t = image_mask(self.gray, s)
        if s.threshold is None:
            self.t_spin.blockSignals(True)
            self.slider.blockSignals(True)
            self.t_spin.setValue(t)
            self.slider.setValue(t)
            self.t_spin.blockSignals(False)
            self.slider.blockSignals(False)
        self.polys = mask_polygons(mask, s)
        shown = cv2.cvtColor(self.gray, cv2.COLOR_GRAY2BGR)
        tint = shown.copy()
        tint[mask > 0] = (60, 200, 60)
        shown = cv2.addWeighted(shown, 0.55, tint, 0.45, 0)
        th = max(1, self.gray.shape[1] // 800)
        cv2.polylines(shown, [p.astype(np.int32).reshape(-1, 1, 2) for p in self.polys], True, (0, 0, 255), th)
        self.view.set_array(shown, keep_view=True)
        n = len(self.polys)
        self.status.setText(f'<b>{n} polygon{"s" if n != 1 else ""}</b> (red outlines), threshold {t}. '
                            f'Image = {self.gray.shape[1] * s.um_per_px:.0f} × {self.gray.shape[0] * s.um_per_px:.0f} µm '
                            f'on the chip.')
        self.save_btn.setEnabled(n > 0)

    def save_to(self, out: Path) -> int:
        s = self.settings()
        polys = [px_to_um(p, self.gray.shape, s) for p in self.polys]
        Path(out).write_text(mask_cif_text(polys, s, self.image_path.name if self.image_path else ''))
        self.saved_path = Path(out)
        return len(polys)

    def _save_dialog(self) -> None:
        if self.gray is None or not self.polys:
            return
        start = str(self.image_path.with_name(self.image_path.stem + '_mask.cif'))
        p, _ = QFileDialog.getSaveFileName(self, 'Save CIF mask', start, 'CIF (*.cif)')
        if not p:
            return
        try:
            self.save_to(Path(p))
        except OSError as e:
            QMessageBox.warning(self, 'Not saved', str(e))
            return
        self.accept()
