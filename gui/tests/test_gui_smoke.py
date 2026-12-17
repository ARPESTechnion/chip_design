"""
GUI smoke tests, run offscreen (no window appears):

    set QT_QPA_PLATFORM=offscreen
    venv\\Scripts\\python.exe -m unittest discover -s gui/tests -v

FLAKEFORGE_GUI_TEST_OUTPUT=<an existing full-run output folder> additionally
drives a real contacts-only rerun through the Run tab.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('FLAKEFORGE_GUI_SETTINGS', 'GUI_tests')   # never the real GUI's remembered state
# runs made by these tests must not land in the user's own run history
import tempfile  # noqa: E402
os.environ.setdefault('FLAKEFORGE_GUI_HISTORY', str(Path(tempfile.gettempdir()) / 'flakeforge_test_history.jsonl'))
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.app import MainWindow  # noqa: E402

APP = QApplication.instance() or QApplication([])


def wait_until(cond, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        APP.processEvents()
        if cond():
            return True
        time.sleep(0.05)
    return False


class TestRunTab(unittest.TestCase):
    def setUp(self):
        self.win = MainWindow(REPO / 'config' / 'TS34001.json')
        self.tab = self.win.run_tab

    def tearDown(self):
        if self.tab.is_running():
            self.tab.runner.kill()
        self.win.deleteLater()

    def test_profiles_listed_and_selected(self):
        names = [self.tab.profile_combo.itemText(i) for i in range(self.tab.profile_combo.count())]
        self.assertIn('TS34001', names)
        self.assertEqual(self.tab.profile.name, 'TS34001')
        self.assertIn('TS34001.json', self.tab.stage_label.text())

    def test_preflight_runs(self):
        self.tab.input_edit.setText(str(REPO / 'does_not_exist'))
        self.tab.run_preflight()
        self.assertTrue(wait_until(lambda: self.tab._checks and
                                   any(c.name == 'Input folder' for c in self.tab._checks), 90))
        by_name = {c.name: c for c in self.tab._checks}
        self.assertEqual(by_name['Input folder'].level, 'fail')
        self.assertEqual(by_name['Python environment'].level, 'ok', by_name['Python environment'].detail)
        self.assertEqual(by_name['Stage configs'].level, 'ok', by_name['Stage configs'].detail)
        self.assertFalse(self.tab.run_btn.isEnabled())

    @unittest.skipUnless(os.environ.get('FLAKEFORGE_GUI_TEST_OUTPUT'), 'set FLAKEFORGE_GUI_TEST_OUTPUT')
    def test_contacts_rerun_through_gui(self):
        out = Path(os.environ['FLAKEFORGE_GUI_TEST_OUTPUT'])
        cif = out / 'cif_export_results' / 'BaseGrid.cif'
        before = hashlib.sha1(cif.read_bytes()).hexdigest()
        self.tab.input_edit.setText('')
        self.tab.output_edit.setText(str(out))
        self.tab.run_preflight()
        self.assertTrue(wait_until(lambda: self.tab._checks and self.tab.contacts_btn.isEnabled(), 90),
                        [f"{c.name}: {c.detail}" for c in self.tab._checks])
        self.tab.start('contacts')
        self.assertTrue(self.tab.is_running())
        self.assertTrue(wait_until(lambda: not self.tab.is_running(), 600))
        APP.processEvents()
        status = self.tab.status_label.text()
        self.assertIn('Finished', status)
        self.assertIn('flakes placed', status)
        self.assertEqual(self.tab.bars['contacts'].value(), self.tab.bars['contacts'].maximum())
        self.assertEqual(hashlib.sha1(cif.read_bytes()).hexdigest(), before)  # same layout, spliced once
        self.assertTrue(self.tab.clewin_btn.isEnabled())

    @unittest.skipUnless(os.environ.get('FLAKEFORGE_GUI_TEST_INPUT'), 'set FLAKEFORGE_GUI_TEST_INPUT (raw images)')
    def test_full_run_then_stop(self):
        import tempfile
        out = Path(tempfile.mkdtemp()) / 'run'
        self.tab.input_edit.setText(os.environ['FLAKEFORGE_GUI_TEST_INPUT'])
        self.tab.output_edit.setText(str(out))
        self.tab.run_preflight()
        self.assertTrue(wait_until(lambda: self.tab._checks and self.tab.run_btn.isEnabled(), 90),
                        [f"{c.name}: {c.detail}" for c in self.tab._checks])
        states = []
        self.tab.runner.finished.connect(lambda code, state: states.append(state))
        self.tab.start('detection')
        # wait until grid prep has done a few images, then press Stop
        self.assertTrue(wait_until(lambda: self.tab._progress_counts['grid_markers'] >= 2, 600))
        self.assertEqual(self.tab.bars['detection'].value(), self.tab.bars['detection'].maximum())
        self.assertGreater(self.tab.table.rowCount(), 0)
        self.tab.stop_btn.click()
        self.assertTrue(wait_until(lambda: not self.tab.is_running(), 120))
        APP.processEvents()
        self.assertEqual(states, ['stopped'])
        self.assertIn('Stopped', self.tab.status_label.text())
        self.assertFalse((out / '.stop').exists())


if __name__ == '__main__':
    unittest.main()


class TestRunUsesValuesOnScreen(unittest.TestCase):
    """Run uses the values on screen without saving them: unsaved edits go
    into a copy of the profile in <output>/run_config/; the profile's own
    files stay unchanged and the edits stay unsaved."""

    def setUp(self):
        import json
        import shutil
        self.tmp = Path(tempfile.mkdtemp())
        top = json.loads((REPO / 'config' / 'TS34001.json').read_text(encoding='utf-8'))
        for key in ('flake_detection_config_path', 'grid_preperation_config_path', 'contact_placement_config_path'):
            dst = self.tmp / Path(top[key]).name.replace('.json', f'_{key.split("_")[0]}.json')
            shutil.copyfile(REPO / top[key], dst)
            top[key] = str(dst)
        self.profile = self.tmp / 'run_test.json'
        self.profile.write_text(json.dumps(top, indent=2), encoding='utf-8')
        self.grid_path = Path(top['grid_preperation_config_path'])
        self.grid_before = self.grid_path.read_bytes()
        self.win = MainWindow(self.profile)
        self.started = []
        tab = self.win.run_tab
        tab.runner.start = self.started.append      # don't launch the pipeline
        tab._blocking = lambda stage: []             # skip pre-flight (no input folder here)
        tab.input_edit.setText('')
        tab.output_edit.setText(str(self.tmp / 'out'))

    def tearDown(self):
        import shutil
        self.win.deleteLater()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_unsaved_edit_runs_from_a_copy(self):
        import json
        self.win.configs.forms['grid'].rows['channels_max_patches'].editor.set_value(1234)
        self.win.run_tab.start('grid')
        self.assertEqual(len(self.started), 1)
        req = self.started[0]
        self.assertEqual(Path(req.profile_path).parent, self.tmp / 'out' / 'run_config')
        top = json.loads(Path(req.profile_path).read_text(encoding='utf-8'))
        grid = json.loads(Path(top['grid_preperation_config_path']).read_text(encoding='utf-8'))
        self.assertEqual(grid['channels_max_patches'], 1234)
        self.assertEqual(self.grid_path.read_bytes(), self.grid_before)    # profile untouched
        self.assertTrue(self.win.configs.is_dirty())                       # edit still unsaved
        rec = self.win.run_tab._record
        if rec is not None:
            self.assertTrue(rec['unsaved_edits_run'])
            self.assertEqual(rec['profile_path'], str(self.profile))

    def test_no_edits_runs_the_profile_itself(self):
        self.win.run_tab.start('grid')
        self.assertEqual(Path(self.started[0].profile_path), self.profile)
        self.assertFalse((self.tmp / 'out' / 'run_config').exists())

    def test_invalid_value_does_not_run(self):
        self.win.run_tab.run_profile_for = lambda out: (_ for _ in ()).throw(ValueError('bad'))
        from unittest import mock
        with mock.patch('gui.run_tab.QMessageBox.warning') as warn:
            self.win.run_tab.start('grid')
        self.assertEqual(self.started, [])
        warn.assert_called_once()
