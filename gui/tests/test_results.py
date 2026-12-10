"""
Phase 3: Results tab, run history + compare, single-image detection test.
Offscreen; the history file goes to a temp folder (FLAKEFORGE_GUI_HISTORY).

FLAKEFORGE_GUI_TEST_IMAGE=<a flake image> picks the detection-test image
(default: flakes/TS34001/Post Exfo/BB.png in this or the main checkout).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('FLAKEFORGE_GUI_SETTINGS', 'GUI_tests')   # never the real GUI's remembered state
_TMP = Path(tempfile.mkdtemp(prefix='flakeforge_gui_test_'))
os.environ['FLAKEFORGE_GUI_HISTORY'] = str(_TMP / 'history.jsonl')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.detect_test_tab import DetectTestTab, detect_one  # noqa: E402
from gui.history_tab import CompareDialog, HistoryTab  # noqa: E402
from gui.results_tab import ResultsTab  # noqa: E402
from gui.services import history  # noqa: E402
from gui.services.profiles import load_profile  # noqa: E402
from gui.services.results import load_output  # noqa: E402
from gui.services.runner import RunRequest  # noqa: E402

APP = QApplication.instance() or QApplication([])


def _test_image() -> Path | None:
    env = os.environ.get('FLAKEFORGE_GUI_TEST_IMAGE')
    if env:
        return Path(env)
    for root in (REPO, REPO.parent / 'chip_design'):
        p = root / 'flakes' / 'TS34001' / 'Post Exfo' / 'BB.png'
        if p.exists():
            return p
    return None


def make_output(root: Path) -> Path:
    """A small output folder in the same layout all_code.py writes."""
    out = root / 'out'
    fd, cx = out / 'flake_detection_results', out / 'cif_export_results'
    for d in (fd / 'annotated', fd / 'scores', cx / 'marker_centers', cx / 'otsu_mask', cx / 'flakes',
              cx / 'contact_placement_results', out / 'selected_for_grid_preperation'):
        d.mkdir(parents=True)
    img = np.full((40, 60, 3), 120, np.uint8)
    for stem in ('AB', 'CD', 'EF'):
        cv2.imwrite(str(out / 'selected_for_grid_preperation' / f'{stem}.png'), img)
    cv2.imwrite(str(fd / 'annotated' / 'AB.png'), img)
    cv2.imwrite(str(cx / 'marker_centers' / 'AB.png'), img)
    (fd / 'scores' / 'AB.txt').write_text('Flake 1\n  final_score: 0.91\n')
    flake = {'chosen': True, 'final_score': 0.91}
    (fd / 'results.json').write_text(json.dumps([
        {'image_path': str(out / 'selected_for_grid_preperation' / 'AB.png'), 'num_candidates': 3,
         'best_score': 0.91, 'flakes': [flake, {**flake, 'chosen': False}], 'dark_spots': []},
        {'image_path': str(out / 'selected_for_grid_preperation' / 'CD.png'), 'num_candidates': 1,
         'best_score': 0.8, 'flakes': [{**flake, 'final_score': 0.8}], 'dark_spots': [{}]},
    ]))
    (cx / 'cif_export_results.json').write_text(json.dumps([
        {'image': 'AB.png', 'status': 'ok', 'placed': True},
        {'image': 'CD.png', 'status': 'alert', 'reason': 'marker detection: found only 1 marker'},
    ]))
    (cx / 'flakes' / 'AB.json').write_text(json.dumps([{'vertices_um': [], 'final_score': 0.91}]))
    (cx / 'contact_placement_results' / 'results.json').write_text(json.dumps([
        {'image': 'AB', 'flake_index': 0, 'mode': 'hall'}]))
    (out / 'timing.json').write_text(json.dumps({'flake_detection_seconds': 1.0, 'grid_preperation_seconds': 2.0,
                                                 'contact_placement_seconds': 3.0, 'total_seconds': 6.0,
                                                 'n_images_input': 3}))
    return out


class TestResults(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=_TMP))
        self.out = make_output(self.tmp)

    def test_load_output_merges_rows(self):
        o = load_output(self.out)
        self.assertEqual(list(o.rows), ['AB', 'CD', 'EF'])
        ab, cd, ef = o.rows['AB'], o.rows['CD'], o.rows['EF']
        self.assertEqual((ab.chosen, ab.candidates, ab.grid_status, ab.contacts), (1, 2, 'ok', ['hall']))
        self.assertTrue(cd.alert)
        self.assertEqual(cd.dark_spots, 1)
        self.assertIsNone(ef.grid_status)
        self.assertEqual(o.summary['flakes_with_hall'], 1)
        v = o.views('AB')
        self.assertIsNotNone(v['Detection (annotated)'])
        self.assertIsNotNone(v['Marker centers'])
        self.assertIsNone(v['Otsu mask'])
        self.assertIn('0.91', o.scores_text('AB'))

    def test_results_tab(self):
        tab = ResultsTab()
        self.assertTrue(tab.load(self.out))
        self.assertEqual(tab.table.rowCount(), 3)
        self.assertIn('1 image(s) failed', tab.alert_label.text())
        tab.select_image('AB')
        self.assertEqual(tab.view_combo.currentText(), 'Detection (annotated)')
        self.assertTrue(tab.view.has_image())
        tab.view_combo.setCurrentText('Otsu mask (none)')
        self.assertFalse(tab.view.has_image())
        got = []
        tab.rerun_requested.connect(lambda *a: got.append(a))
        tab.rerun_btn.click()
        self.assertEqual(got[0][:3], (self.out, 'grid', True))
        self.assertFalse(tab.load(self.tmp / 'nothing_here'))


class TestHistory(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=_TMP))
        history_file = history.history_path()
        if history_file.exists():
            history_file.unlink()

    def test_record_and_compare(self):
        out = make_output(self.tmp)
        prof = load_profile(REPO / 'config' / 'TS34001.json')
        req = RunRequest(profile_path=prof.path, input_folder=None, output_folder=out)
        a = history.finish_record(history.start_record(prof, req), 0, 'done')
        self.assertTrue((out / 'run_info.json').exists())
        rec_b = history.start_record(prof, req)
        rec_b['configs']['contacts']['search']['strategy'] = 'search'   # as if edited between runs
        (out / 'cif_export_results' / 'contact_placement_results' / 'results.json').write_text('[]')
        b = history.finish_record(rec_b, 0, 'done')
        recs = history.load_history()
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]['started_at'], b['started_at'])
        self.assertEqual(history.config_diff(a, b), [('Contacts', 'search.strategy', 'greedy', 'search')])
        metrics = dict((m[0], m[1:]) for m in history.compare_metrics(a, b))
        self.assertEqual(metrics['Flakes with contacts'], (1, 0))
        # the run_info.json the Results tab reads is the latest run
        self.assertEqual(load_output(out).run_info['configs']['contacts']['search']['strategy'], 'search')

        tab = HistoryTab()
        self.assertEqual(tab.table.rowCount(), 2)
        tab.table.selectAll()
        dlg = tab.compare_selected()
        self.assertIsInstance(dlg, CompareDialog)
        self.assertEqual(dlg.diff.rowCount(), 1)
        dlg.close()


@unittest.skipIf(_test_image() is None, 'no test image (set FLAKEFORGE_GUI_TEST_IMAGE)')
class TestDetectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(dir=_TMP))
        self.image = _test_image()

    def test_matches_detector_and_reacts_to_edits(self):
        prof = load_profile(REPO / 'config' / 'TS34001.json')
        cfg_copy = self.tmp / 'det.json'
        shutil.copyfile(prof.stage_configs['detection'], cfg_copy)
        tab = DetectTestTab()
        tab.form.load(cfg_copy)
        tab.set_image(self.image)
        self.assertTrue(tab.wait_idle())
        # same answer as the detector run directly with the file's config
        expected, _ = detect_one(self.image, tab.form.cls.load(cfg_copy))
        n_chosen = sum(f.chosen for f in expected.flakes)
        self.assertGreater(n_chosen, 0)
        self.assertIn(f'{n_chosen} flake(s) chosen', tab.status.text())
        self.assertEqual(tab.flakes.rowCount(), len(expected.flakes))
        self.assertIsNotNone(tab._annotated)

        # an edit re-runs detection (debounced) without touching the file
        before = cfg_copy.read_bytes()
        tab.form.rows['min_flake_area'].editor.set_value(10 ** 8)
        tab.form.rows['max_flake_area'].editor.set_value(10 ** 9)
        self.assertTrue(tab.wait_idle())
        self.assertIn('0 flake(s) chosen', tab.status.text())
        self.assertEqual(cfg_copy.read_bytes(), before)

        # the form's Save writes exactly those two values
        self.assertEqual(tab.form.save(), 2)
        saved = json.loads(cfg_copy.read_text())
        self.assertEqual(saved['min_flake_area'], 10 ** 8)
        diff = sum(a != b for a, b in zip(before.splitlines(), cfg_copy.read_bytes().splitlines()))
        self.assertEqual(diff, 2)

    def test_folder_selection_steps_and_highlight(self):
        prof = load_profile(REPO / 'config' / 'TS34001.json')
        cfg_copy = self.tmp / 'det.json'
        shutil.copyfile(prof.stage_configs['detection'], cfg_copy)
        folder = self.tmp / 'imgs'
        folder.mkdir()
        for name in ('AB.png', 'AC.png'):
            shutil.copyfile(self.image, folder / name)
        tab = DetectTestTab()
        old_last = tab.settings.value('detect_test/last_image')
        self.addCleanup(lambda: tab.settings.setValue('detect_test/last_image', old_last)
                        if old_last is not None else tab.settings.remove('detect_test/last_image'))
        tab.settings.remove('detect_test/last_image')
        tab.form.load(cfg_copy)
        # filling the list always loads the selected image (it used to stay blank)
        tab.set_image_folder(folder)
        self.assertEqual(tab.image, folder / 'AB.png')
        self.assertEqual(tab.image_combo.currentData(), str(folder / 'AB.png'))
        self.assertTrue(tab.wait_idle())
        self.assertGreater(tab.flakes.rowCount(), 0)
        # refilling keeps the current image; stepping moves through the list
        tab.step_image(1)
        self.assertEqual(tab.image, folder / 'AC.png')
        self.assertFalse(tab.next_btn.isEnabled())
        tab.set_image_folder(folder)
        self.assertEqual(tab.image, folder / 'AC.png')
        self.assertTrue(tab.wait_idle())
        # selecting a flake row draws a highlight box on the shown image
        tab.flakes.selectRow(0)
        self.assertEqual(tab.flakes.currentRow(), 0)

    def test_colour_picker(self):
        from PySide6.QtCore import QRectF
        from flake_detection.config import HSVRange
        from gui.widgets import PickFromImageDialog
        d = PickFromImageDialog(None, 'HSVRange', self.image, HSVRange)
        self.assertFalse(d.use_btn.isEnabled())         # nothing selected yet
        d.select(QRectF(10, 10, 20, 20))
        self.assertTrue(d.use_btn.isEnabled())
        one = dict(d.result_range)
        d.select(QRectF(200, 200, 20, 20), add=True)   # Shift+drag: two regions together
        self.assertEqual(len(d.pixels), 2)
        self.assertEqual(sum(len(p) for p in d.pixels), 800)
        d.select(QRectF(10, 10, 20, 20))                # plain drag: replaces
        self.assertEqual(d.result_range, one)
        d.show_mask.setChecked(True)
        self.assertFalse(d.view.overlay.pixmap().isNull())
        d.use_btn.click()                               # the approve button accepts the dialog
        self.assertEqual(d.result(), d.DialogCode.Accepted)
        self.assertEqual(d.result_range, one)


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
