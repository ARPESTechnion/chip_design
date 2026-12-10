"""Wheel zoom keeps the point under the mouse in place, in every zoomable view."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('FLAKEFORGE_GUI_SETTINGS', 'GUI_tests')   # never the real GUI's remembered state
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

APP = QApplication.instance() or QApplication([])


def wheel(view, pos: QPoint, up: bool = True) -> None:
    ev = QWheelEvent(QPointF(pos), QPointF(view.viewport().mapToGlobal(pos)), QPoint(0, 0),
                     QPoint(0, 120 if up else -120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                     Qt.ScrollPhase.NoScrollPhase, False)
    view.wheelEvent(ev)


class TestZoomAtMouse(unittest.TestCase):
    def check(self, view, n: int = 8) -> None:
        view.resize(600, 400)
        view.show()
        APP.processEvents()
        pos = QPoint(450, 300)   # bottom-right quarter: far from the top-left corner
        checked = 0
        for _ in range(n):
            before = view.mapToScene(pos)
            wheel(view, pos)
            after = view.mapToScene(pos)
            # per axis: the point stays put, unless the view is pinned at a scroll
            # limit (content still narrower than the window: Qt centres it)
            for bar, got, want, scale in ((view.horizontalScrollBar(), after.x(), before.x(), view.transform().m11()),
                                          (view.verticalScrollBar(), after.y(), before.y(), view.transform().m22())):
                if bar.minimum() < bar.value() < bar.maximum():
                    self.assertAlmostEqual(got, want, delta=2 / scale)
                    checked += 1
        self.assertGreater(checked, 0)
        view.close()

    def test_image_view(self):
        from gui.image_view import ZoomView
        v = ZoomView()
        v.set_array(np.random.default_rng(0).integers(0, 255, (800, 1200, 3), dtype=np.uint8))
        self.check(v)

    def test_colour_picker(self):
        import cv2
        import tempfile
        from gui.widgets import PickFromImageDialog
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'img.png'
            cv2.imwrite(str(p), np.random.default_rng(1).integers(0, 255, (800, 1200, 3), dtype=np.uint8))
            dlg = PickFromImageDialog(None, 'RGBRange', p)
            dlg.show()
            APP.processEvents()
            dlg.view.fit()
            self.check(dlg.view)
            dlg.close()

    def test_chip_view(self):
        from gui.chip_grid_tab import ChipGridTab
        from gui.services.profiles import load_profile
        tab = ChipGridTab()
        tab.set_profile(load_profile(REPO / 'config' / 'TS34001.json'))
        self.check(tab.view)


if __name__ == '__main__':
    unittest.main()
