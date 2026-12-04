"""Phase 4: the Chip & Grid view matches the pipeline's own placement math."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.environ.setdefault('FLAKEFORGE_GUI_HISTORY', str(Path(tempfile.gettempdir()) / 'flakeforge_test_history.jsonl'))

from PySide6.QtWidgets import QApplication  # noqa: E402

from grid_preperation.calibration import _placement_um  # noqa: E402
from grid_preperation.config import CifExportConfig  # noqa: E402
from gui.chip_grid_tab import LETTERS, ChipGridTab, grid_id, placement_um, warnings_for  # noqa: E402
from gui.services.profiles import load_profile  # noqa: E402

APP = QApplication.instance() or QApplication([])


class TestChipGrid(unittest.TestCase):
    def setUp(self):
        self.cfg = CifExportConfig.load(REPO / 'grid_preperation' / 'config' / 'TS34001.json')

    def test_same_positions_as_calibration(self):
        for r in range(len(LETTERS)):
            for c in range(len(LETTERS)):
                self.assertEqual(placement_um(r, c, self.cfg), _placement_um(grid_id(r, c), self.cfg))

    def test_warnings(self):
        bounds = (-3500.0, -3500.0, 3500.0, 3500.0)
        w = warnings_for(self.cfg, bounds, 400.0)
        self.assertEqual(len(w), 1)
        self.assertIn('rightmost column', w[0])
        self.cfg.placement_x_offset_um = -1000.0
        self.assertTrue(any('past the chip bounds' in x for x in warnings_for(self.cfg, bounds, 400.0)))

    def test_tab_draws_and_hovers(self):
        tab = ChipGridTab()
        tab.set_profile(load_profile(REPO / 'config' / 'TS34001.json'))
        self.assertIsNotNone(tab.bounds)
        self.assertGreater(len(tab.scene.items()), 625)
        self.assertIn('Core at', tab.template_info.text())
        x, y = _placement_um('QK', self.cfg)
        tab.hover(x + 30, y - 40)
        self.assertIn('<b>QK</b>', tab.hover_label.text())
        x, y = _placement_um('BY', self.cfg)
        tab.hover(x, y)
        self.assertIn('rightmost column', tab.hover_label.text())

    def test_follows_config_tab_edits(self):
        from gui.app import MainWindow
        win = MainWindow(REPO / 'config' / 'TS34001.json')
        try:
            form = win.config_tab.forms['grid']
            form.rows['grid_pitch_um'].editor.set_value(250.0)
            self.assertEqual(win.chip_tab.grid_cfg.grid_pitch_um, 250.0)
            self.assertIn('past the chip bounds', win.chip_tab.warnings.text())
            form.revert()
            self.assertEqual(win.chip_tab.grid_cfg.grid_pitch_um, self.cfg.grid_pitch_um)
            win.config_tab.forms['contacts'].rows['chip_border_margin_um'].editor.set_value(123.0)
            self.assertEqual(win.chip_tab.margin_um, 123.0)
            win.config_tab.forms['contacts'].revert()
        finally:
            win.deleteLater()


if __name__ == '__main__':
    unittest.main()
