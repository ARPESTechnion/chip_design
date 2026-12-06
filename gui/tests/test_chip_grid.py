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


class TestTemplateMask(unittest.TestCase):
    """The template CIF drawn under the grid, loading another mask, and
    converting an image of a grid to a CIF mask."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reads_template_like_the_pipeline(self):
        from contact_placement.cif_export import chip_bounds_from_cif
        from gui.services.cif_view import read_cif
        tpl = REPO / 'grid_preperation' / 'BaseGrid.cif'
        d = read_cif(tpl)
        self.assertEqual(d.bounds, chip_bounds_from_cif(tpl))
        self.assertGreater(sum(l.count for l in d.layers.values()), 13000)
        self.assertEqual(d.layers['L108'].fill, '#60e060')   # CleWin 0f60e060 -> BGR

    def test_tab_draws_layers_and_loads_a_mask(self):
        tab = ChipGridTab()
        tab.set_profile(load_profile(REPO / 'config' / 'TS34001.json'))
        self.assertEqual(set(tab.layer_items), {'L0', 'L108'})
        tab.layer_checks['L0'].setChecked(False)
        self.assertFalse(tab.layer_items['L0'].isVisible())
        self.assertTrue(tab.layer_items['L108'].isVisible())
        self.assertFalse(tab.use_btn.isEnabled())
        mask = self._mask_cif()
        tab.load_mask(mask)
        self.assertEqual(set(tab.layer_items), {'L7'})
        self.assertTrue(tab.use_btn.isEnabled())
        self.assertIn('loaded mask', tab.mask_label.text())
        tab.load_mask(None)
        self.assertIn('L0', tab.layer_items)

    def _mask_cif(self) -> Path:
        """A synthetic grid image (bright squares on dark) converted to CIF."""
        import cv2
        import numpy as np
        from gui.grid_mask_dialog import GridImageToMaskDialog
        img = np.full((300, 400), 30, np.uint8)
        for y in range(50, 300, 100):
            for x in range(50, 400, 100):
                img[y - 10:y + 10, x - 10:x + 10] = 220
        path = self.tmp / 'grid.png'
        cv2.imwrite(str(path), img)
        dlg = GridImageToMaskDialog(None, (-2000.0, -1500.0, 2000.0, 1500.0), None, path)
        self.assertEqual(len(dlg.polys), 12)
        self.assertAlmostEqual(dlg.scale.value(), 10.0)   # fit to chip width: 4000 um / 400 px
        dlg.layer.setValue(7)
        out = self.tmp / 'grid_mask.cif'
        self.assertEqual(dlg.save_to(out), 12)
        dlg.invert.setChecked(True)
        dlg.update_preview()
        self.assertEqual(len(dlg.polys), 1)               # inverted: one background region
        return out

    def test_mask_cif_geometry(self):
        from contact_placement.cif_export import chip_bounds_from_cif
        from gui.services.cif_view import read_cif
        out = self._mask_cif()
        # squares at px 40..60 (centre 200, 150) -> um (x - 200) * 10, -(y - 150) * 10
        # outlines run through boundary pixel centres: within one pixel (10 um) of the edges
        for got, want in zip(chip_bounds_from_cif(out), (-1600.0, -1100.0, 1600.0, 1100.0)):
            self.assertLessEqual(abs(got - want), 10.0)
        d = read_cif(out)
        self.assertEqual(len(d.layers['L7'].polygons), 12)

    def test_use_as_profile_template(self):
        import json
        import shutil
        from contact_placement.cif_export import chip_bounds_from_cif
        from gui.app import MainWindow
        prof = {}
        for key, sub in (('flake_detection', 'flake_detection'), ('grid_preperation', 'grid_preperation'),
                         ('contact_placement', 'contact_placement')):
            dst = self.tmp / f'{key}.json'
            shutil.copyfile(REPO / sub / 'config' / 'TS34001.json', dst)
            prof[f'{key}_config_path'] = str(dst)
        prof['input_folder'] = 'flakes/TS34001'
        prof_path = self.tmp / 'profile.json'
        prof_path.write_text(json.dumps(prof))
        mask = self._mask_cif()
        win = MainWindow(REPO / 'config' / 'TS34001.json')
        try:
            # switch the window to the temp copy (the Run tab lists only config/*.json)
            profile = load_profile(prof_path)
            win.config_tab.set_profile(profile)
            win.chip_tab.set_profile(profile)
            grid_file = self.tmp / 'grid_preperation.json'
            self.assertEqual(win.config_tab.forms['grid'].path.resolve(), grid_file.resolve())
            before = grid_file.read_text()
            self.assertTrue(win.use_template(mask, confirm=False))
            saved = json.loads(grid_file.read_text())
            self.assertEqual(Path(saved['template_cif_path']), mask.resolve())
            # merge-save: only that line changed
            diff = [a for a, b in zip(before.splitlines(), grid_file.read_text().splitlines()) if a != b]
            self.assertEqual(len(diff), 1)
            self.assertEqual(win.chip_tab.bounds, chip_bounds_from_cif(mask))
            self.assertIsNone(win.chip_tab.mask_path)
        finally:
            win.deleteLater()


if __name__ == '__main__':
    unittest.main()
