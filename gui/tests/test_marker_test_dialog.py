"""Chip & Grid's "Test marker template…": steps through a folder and tests all images."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('FLAKEFORGE_GUI_SETTINGS', 'GUI_tests')   # never the real GUI's remembered state
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

APP = QApplication.instance() or QApplication([])


class TestMarkerTestDialog(unittest.TestCase):
    def test_folder_step_and_test_all(self):
        from grid_preperation.config import CifExportConfig
        from gui.marker_test_dialog import MarkerTestDialog
        d = Path(tempfile.mkdtemp())
        for name in ('AA.png', 'AB.png', 'AC.png'):
            cv2.imwrite(str(d / name), np.full((300, 400, 3), (180, 90, 160), np.uint8))
        (d / 'notes.txt').write_text('not an image')
        dlg = MarkerTestDialog(None, CifExportConfig(), None, d)
        self.assertEqual(dlg.image_combo.count(), 3)
        self.assertIn('AA.png', dlg.result_label.text())         # the first image is tested on opening
        self.assertFalse(dlg.prev_btn.isEnabled())
        dlg.step(1)
        self.assertEqual(dlg.image_combo.currentText(), 'AB.png')
        dlg.test_all()
        self.assertEqual(dlg.list.count(), 3)
        self.assertIn('0 of 3', dlg.summary.text())               # plain images: no markers
        self.assertTrue(all(dlg.list.item(i).text().startswith('✗') for i in range(3)))
        dlg.list.setCurrentRow(2)
        self.assertEqual(dlg.image_combo.currentText(), 'AC.png')
        dlg.close()


if __name__ == '__main__':
    unittest.main()
