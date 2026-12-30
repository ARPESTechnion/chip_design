"""Device preview: the pipeline's own Hall / Ring placement on one flake, live from the Contacts form."""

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
os.environ.setdefault('FLAKEFORGE_GUI_HISTORY', str(Path(tempfile.gettempdir()) / 'flakeforge_test_history.jsonl'))

from PySide6.QtWidgets import QApplication  # noqa: E402
from shapely.geometry import GeometryCollection  # noqa: E402

from contact_placement.config import ContactPlacementConfig  # noqa: E402
from contact_placement.diagnostics import collect_failures, note  # noqa: E402
from contact_placement.hall import place_hall  # noqa: E402
from gui.services.device_preview import preview, rectangle_flake  # noqa: E402

APP = QApplication.instance() or QApplication([])
CFG = REPO / 'contact_placement' / 'config' / 'TS34001.json'


class TestDiagnostics(unittest.TestCase):
    def test_note_is_a_no_op_outside_collect(self):
        note('ignored')  # must not raise or leak into a later collection
        with collect_failures() as reasons:
            note('kept')
        self.assertEqual(reasons, ['kept'])

    def test_pipeline_result_unchanged_by_collecting(self):
        cfg = ContactPlacementConfig.load(CFG)
        verts = rectangle_flake(14, 6, 20)
        plain = place_hall(verts, cfg.hall, GeometryCollection())
        with collect_failures():
            collected = place_hall(verts, cfg.hall, GeometryCollection())
        self.assertEqual(plain.cut_mask.wkt, collected.cut_mask.wkt)
        self.assertEqual([p.pad.wkt for p in plain.external], [p.pad.wkt for p in collected.external])


class TestPreviewService(unittest.TestCase):
    def setUp(self):
        self.cfg = ContactPlacementConfig.load(CFG)

    def test_both_devices_place_on_a_typical_flake(self):
        for mode, n_internal, n_pads in (('hall', 8, 8), ('ring', 4, 4)):
            for angle in (0, 35):
                p = preview(self.cfg, mode, rectangle_flake(14, 6, angle))
                self.assertTrue(p.ok, (mode, angle, p.reasons))
                self.assertEqual(len(p.layers['internal']), n_internal)
                self.assertFalse(p.layers['cut'][0].is_empty)
                self.assertGreaterEqual(len(p.layers['external']), 2 * n_pads)

    def test_failures_name_the_field(self):
        self.cfg.hall.voltage_width = 2.5
        p = preview(self.cfg, 'hall', rectangle_flake(14, 6))
        self.assertFalse(p.ok)
        self.assertIn('voltage_width', p.reasons[0])
        p = preview(self.cfg, 'ring', rectangle_flake(6, 3))
        self.assertFalse(p.ok)
        self.assertIn('current_min_length_in_blocking_rect', p.reasons[0])
        self.assertEqual(len(p.reasons), 1)   # the per-ring-size repeats are merged

    def test_size_gate_is_reported(self):
        p = preview(self.cfg, 'hall', rectangle_flake(6, 3))
        self.assertTrue(any('size gate' in n for n in p.notes))


class TestPreviewInConfigTab(unittest.TestCase):
    def test_follows_form_edits(self):
        from gui.app import MainWindow
        win = MainWindow(REPO / 'config' / 'TS34001.json')
        try:
            dp = win.configs.device_preview
            self.assertTrue(dp.wait_idle())
            self.assertTrue(dp.result.ok)
            self.assertEqual(dp.result.mode, 'hall')
            form = win.configs.forms['contacts']
            self.assertFalse(form.rows['hall.voltage_width'].spec.meta.get('advanced'))
            form.rows['hall.voltage_width'].editor.set_value(2.5)
            self.assertTrue(dp.wait_idle())
            self.assertFalse(dp.result.ok)
            self.assertIn('voltage_width', dp.status.text())
            form.revert()
            self.assertTrue(dp.wait_idle())
            self.assertTrue(dp.result.ok)
            dp.mode_combo.setCurrentIndex(1)
            self.assertTrue(dp.wait_idle())
            self.assertEqual(dp.result.mode, 'ring')
            self.assertTrue(dp.result.ok)
        finally:
            win.deleteLater()


class TestJJPreview(unittest.TestCase):
    def test_service_draws_jj_layers_with_guides(self):
        cfg = ContactPlacementConfig()
        p = preview(cfg, 'jj', rectangle_flake(14, 6, 90))
        self.assertTrue(p.ok, p.reasons)
        self.assertEqual({k: len(v) for k, v in p.layers.items() if k.startswith('L')},
                         {'L040': 4, 'L041': 1, 'L043': 1, 'L044': 1, 'L046': 1})
        self.assertEqual(p.legend['L043'][0], 'L043 current contact')
        self.assertEqual(len({color for _, color in p.legend.values()}), len(p.legend))   # all told apart
        self.assertEqual(len(p.layers['guide']), 2)                 # inner + outer rectangle
        self.assertIn('Design 1', p.notes[0])
        self.assertTrue(any('num_jjs_to_try = 0' in n for n in p.notes))
        # the Device zoom fits the contacts on the flake, not the 600 um pads
        x0, y0, x1, y1 = GeometryCollection(p.focus).bounds
        self.assertLess(max(x1 - x0, y1 - y0), 100)

    def test_legend_follows_the_layers(self):
        from gui.device_preview import DevicePreview
        dp = DevicePreview()
        self.addCleanup(dp.deleteLater)
        cfg = ContactPlacementConfig()
        dp.set_config(cfg, first=True)
        self.assertTrue(dp.wait_idle())
        self.assertIn('L042 internal contacts', dp.legend.text())
        dp.mode_combo.setCurrentIndex(dp.mode_combo.findData('jj'))
        self.assertTrue(dp.wait_idle())
        for name in ('L040', 'L041 JJ contact', 'L043 current contact', 'L044 voltage contact', 'L046 JJ traces'):
            self.assertIn(name, dp.legend.text())
        for f in ('jj_contact', 'current_contact', 'voltage_contact', 'current_voltage', 'jj_traces', 'jj_pads'):
            setattr(cfg.jj, f'layer_{f}', 45)
        dp.set_config(cfg)
        self.assertTrue(dp.wait_idle())
        self.assertIn('L045 whole device', dp.legend.text())
        self.assertNotIn('L043', dp.legend.text())

    def test_nothing_resizes_with_layers_device_or_failures(self):
        from PySide6.QtWidgets import QApplication
        from gui.app import MainWindow
        win = MainWindow(REPO / 'config' / 'TS34001.json')
        self.addCleanup(win.deleteLater)
        win.tabs.setCurrentWidget(win.configs.pages['contacts'])
        win.show()
        dp, form = win.configs.device_preview, win.configs.forms['contacts']

        def sizes():
            self.assertTrue(dp.wait_idle())
            for _ in range(4):
                QApplication.processEvents()
            return dp.size(), dp.minimumSizeHint(), dp.view.geometry(), form.size()

        start = sizes()
        for mode in ('ring', 'jj', 'hall', 'jj'):
            dp.mode_combo.setCurrentIndex(dp.mode_combo.findData(mode))
            self.assertEqual(sizes(), start, mode)
        for n, f in enumerate(('jj_contact', 'current_contact', 'voltage_contact', 'current_voltage', 'jj_traces',
                               'jj_pads')):
            form.rows[f'jj.layer_{f}'].editor.set_value(70 + n)        # up to 6 different layers
            self.assertEqual(sizes(), start, f)
        dp.length.setValue(5)                                          # nothing fits: reasons listed
        self.assertEqual(sizes(), start)
        self.assertFalse(dp.result.ok)

    def test_failure_names_the_rule(self):
        p = preview(ContactPlacementConfig(), 'jj', rectangle_flake(10, 6))
        self.assertFalse(p.ok)
        self.assertTrue(any('min_jj_voltage_distance' in r for r in p.reasons), p.reasons)

    def test_widget_mode_and_rotation(self):
        from gui.device_preview import DevicePreview
        dp = DevicePreview()
        self.addCleanup(dp.deleteLater)
        dp.set_config(ContactPlacementConfig(), first=True)
        dp.mode_combo.setCurrentIndex(dp.mode_combo.findData('jj'))
        self.assertTrue(dp.wait_idle())
        self.assertTrue(dp.result.ok)
        self.assertIn('JJ device placed', dp.status.text())
        self.assertIn('Design 2', dp.status.text())                # 14 x 6 along x: along the JJ direction
        for _ in range(6):                                         # +90 degrees: across it -> Design 1
            dp.rotate_buttons[0].click()
        self.assertTrue(dp.wait_idle())
        self.assertIn('Design 1', dp.status.text())


class TestRotateTestRectangle(unittest.TestCase):
    def test_15_degree_steps_wrap_and_redraw(self):
        from gui.device_preview import DevicePreview
        dp = DevicePreview()
        self.addCleanup(dp.deleteLater)
        ccw, cw = dp.rotate_buttons
        self.assertEqual(dp.angle.singleStep(), 15.0)
        ccw.click()
        ccw.click()
        self.assertEqual(dp.angle.value(), 30.0)
        self.assertEqual(dp.flake_vertices(), rectangle_flake(dp.length.value(), dp.width.value(), 30.0))
        cw.click()
        self.assertEqual(dp.angle.value(), 15.0)
        dp.angle.setValue(175.0)
        ccw.click()                                  # past 180 wraps round to -170
        self.assertEqual(dp.angle.value(), -170.0)
        dp.angle.setValue(-170.0)
        cw.click()                                   # -185 wraps round to 175
        self.assertEqual(dp.angle.value(), 175.0)
        dp.angle.setValue(-165.0)
        cw.click()                                   # exactly -180 stays in range, shown as 180
        self.assertEqual(dp.angle.value(), 180.0)

    def test_buttons_only_for_the_test_rectangle(self):
        from gui.device_preview import DevicePreview
        dp = DevicePreview()
        self.addCleanup(dp.deleteLater)
        dp.flake_combo.addItem('a run flake', 0)
        dp.flake_combo.setCurrentIndex(1)
        self.assertFalse(any(b.isEnabled() for b in dp.rotate_buttons))
        dp.flake_combo.setCurrentIndex(0)
        self.assertTrue(all(b.isEnabled() for b in dp.rotate_buttons))


if __name__ == '__main__':
    unittest.main()
