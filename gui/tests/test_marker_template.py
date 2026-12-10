""""Make marker template…": the template has the format of the shipped ones
(binary PNG, marker white) and works in the pipeline's marker detection."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('FLAKEFORGE_GUI_SETTINGS', 'GUI_tests')   # never the real GUI's remembered state
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.environ.setdefault('FLAKEFORGE_GUI_HISTORY', str(Path(tempfile.gettempdir()) / 'flakeforge_test_history.jsonl'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from grid_preperation import markers  # noqa: E402
from grid_preperation.config import CifExportConfig  # noqa: E402
from gui.marker_template_dialog import (  # noqa: E402
    TEMPLATE_DIR, MarkerTemplateDialog, config_value, make_template, v_channel,
)

APP = QApplication.instance() or QApplication([])
TS34001_IMAGES = REPO / 'flakes' / 'TS34001' / 'Post Exfo'


def synthetic() -> np.ndarray:
    """A bright cross at (200, 150) -- 30 px core, four 6 px arms separate
    from it, as on TS34001 -- and a 'letter' at (245..255, 60..115) that a
    crop starting at y = 90 cuts through, on a dark substrate."""
    img = np.full((300, 400, 3), 40, np.uint8)
    img[135:165, 185:215] = 230          # core
    img[147:153, 140:178] = 200          # arms, each with a gap to the core
    img[147:153, 222:260] = 200
    img[100:128, 197:203] = 200
    img[172:200, 197:203] = 200
    img[60:115, 245:255] = 220           # letter
    return img


class TestMakeTemplate(unittest.TestCase):
    def test_core_refactor_matches_pipeline(self):
        cfg = CifExportConfig()
        tpl = cv2.imread(str(TEMPLATE_DIR / 'crosshair_template.png'), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(markers.template_core_offset_of(tpl), markers._template_core_offset(cfg))

    def test_format_and_core(self):
        tpl = make_template(v_channel(synthetic()), (130, 90, 140, 120))
        self.assertEqual(tpl.dtype, np.uint8)
        self.assertEqual(tpl.shape, (120, 140))
        self.assertLessEqual(set(np.unique(tpl)), {0, 255})
        cx, cy = markers.template_core_offset_of(tpl)
        self.assertAlmostEqual(cx, 200 - 130 - 0.5, delta=1.5)    # core centre in crop px
        self.assertAlmostEqual(cy, 150 - 90 - 0.5, delta=1.5)

    def test_drop_edge_and_invert(self):
        v = v_channel(synthetic())
        crop = (130, 90, 140, 120)
        with_letter = make_template(v, crop)
        only_marker = make_template(v, crop, drop_edge=True)
        self.assertEqual(int(with_letter[0:25, 115:125].max()), 255)
        self.assertEqual(int(only_marker[0:25, 115:125].max()), 0)
        n, _ = cv2.connectedComponents(only_marker)
        self.assertEqual(n - 1, 5)                            # core + 4 separate arms all kept
        inverted = make_template(255 - v, crop, invert=True, t=128)
        self.assertTrue(np.array_equal(inverted, make_template(v, crop, t=127)))

    def test_rescale(self):
        v = v_channel(synthetic())
        big = cv2.resize(v, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        a = make_template(v, (130, 90, 140, 120))
        b = make_template(big, (260, 180, 280, 240), fx=0.5, fy=0.5)
        self.assertEqual(a.shape, b.shape)
        self.assertLessEqual(set(np.unique(b)), {0, 255})
        self.assertGreater((a == b).mean(), 0.97)
        ca, cb = markers.template_core_offset_of(a), markers.template_core_offset_of(b)
        self.assertLess(math.dist(ca, cb), 1.5)
        c = make_template(v, (130, 90, 140, 120), fx=1.0, fy=0.5)   # non-square pixels
        self.assertEqual(c.shape, (60, 140))

    def test_threshold_uses_the_selection_alone(self):
        """A bright region elsewhere in the image must not move the threshold:
        Otsu over the whole image would lose this dim marker."""
        img = synthetic()
        img[:, :] = 40
        img[135:165, 185:215] = 120          # dim core on a dark substrate
        img[147:153, 140:178] = 110
        img[147:153, 222:260] = 110
        img[100:128, 197:203] = 110
        img[172:200, 197:203] = 110
        img[:, 300:] = 250                   # a bright area outside the selection
        v = v_channel(img)
        tpl = make_template(v, (130, 90, 140, 120))
        self.assertEqual(cv2.connectedComponents(tpl)[0] - 1, 5)     # core + 4 arms
        whole, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        self.assertGreaterEqual(whole, 120)   # whole-image Otsu (> threshold is white) drops the marker

    def test_steps(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            path = tmp / 'grid.png'
            cv2.imwrite(str(path), synthetic())
            dlg = MarkerTemplateDialog(None, CifExportConfig())
            self.assertEqual(dlg.step, 0)
            self.assertFalse(dlg.next_btn.isEnabled())       # no image yet
            dlg.go_to(2)
            self.assertEqual(dlg.step, 0)                    # steps open in order
            dlg.load_image(path)
            self.assertEqual(dlg.step, 1)                    # loading goes on to the selection
            self.assertTrue(dlg.view.selecting)
            self.assertFalse(dlg.next_btn.isEnabled())       # nothing selected
            self.assertEqual(dlg.view.item.pixmap().width(), 400)   # the full image
            dlg.set_crop(130, 90, 140, 120)
            self.assertTrue(dlg.next_btn.isEnabled())
            dlg.go_to(2)
            self.assertFalse(dlg.view.selecting)
            self.assertTrue(dlg.template_box.isVisibleTo(dlg))
            self.assertEqual(dlg.view.item.pixmap().width(), 140)   # the selection alone
            dlg.go_to(3)
            self.assertFalse(dlg.next_btn.isVisibleTo(dlg))
            self.assertTrue(dlg.save_btn.isEnabled())
            self.assertEqual(dlg.view.item.pixmap().width(), 400)   # full image again, for measuring
            dlg.go_to(1)
            self.assertFalse(dlg.template_box.isVisibleTo(dlg))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_dialog_save_and_config_value(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            path = tmp / 'grid.png'
            cv2.imwrite(str(path), synthetic())
            dlg = MarkerTemplateDialog(None, CifExportConfig(), image=path)
            self.assertFalse(dlg.save_btn.isEnabled())       # no crop yet
            dlg.set_crop(130, 90, 140, 120)
            self.assertTrue(dlg.save_btn.isEnabled())
            dlg.other.setChecked(True)
            dlg.here_px.setValue(400)
            dlg.data_px.setValue(200)                        # dataset images at half the magnification
            dlg.update_preview()
            self.assertAlmostEqual(dlg.fx.value(), 0.5)
            self.assertEqual(dlg.template.shape, (60, 70))
            dlg.same.setChecked(True)
            dlg.update_preview()
            self.assertEqual(dlg.template.shape, (120, 140))
            out = tmp / 'new_marker.png'
            dlg.save_to(out)
            back = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
            self.assertEqual(back.ndim, 2)                   # single channel, like crosshair_template.png
            self.assertTrue(np.array_equal(back, dlg.template))
            self.assertEqual(config_value(out), str(out.resolve()))
            self.assertEqual(config_value(TEMPLATE_DIR / 'x_marker.png'), 'x_marker.png')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_marker_position_by_hand(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        tmp = Path(tempfile.mkdtemp())
        try:
            path = tmp / 'grid.png'
            cv2.imwrite(str(path), synthetic())
            dlg = MarkerTemplateDialog(None, CifExportConfig(), image=path)
            dlg.set_crop(130, 90, 140, 120)
            auto = dlg.core
            self.assertEqual(dlg.marker_point(), auto)
            self.assertEqual(dlg.config_changes(), {'marker_template_center_px': None})
            self.assertFalse(dlg.center_auto_btn.isEnabled())
            dlg.set_center(20, 30.04)
            self.assertEqual(dlg.marker_point(), (20.0, 30.0))
            self.assertEqual((dlg.center_x.value(), dlg.center_y.value()), (20.0, 30.0))
            self.assertEqual(dlg.config_changes(), {'marker_template_center_px': [20.0, 30.0],
                                                    'marker_refine_mode': 'marker_part'})
            self.assertTrue(dlg.save_btn.isEnabled())
            dlg.center_x.setValue(25.5)                                  # the boxes set it too
            self.assertEqual(dlg.marker_point(), (25.5, 30.0))
            # a click on the preview, in template px
            dlg.go_to(3)
            dlg.show()
            QApplication.processEvents()
            pm = dlg.preview.pixmap()
            ox, oy = (dlg.preview.width() - pm.width()) / 2, (dlg.preview.height() - pm.height()) / 2
            s = dlg.preview.scale
            QTest.mouseClick(dlg.preview, Qt.MouseButton.LeftButton, pos=QPoint(round(ox + 40 * s), round(oy + 50 * s)))
            x, y = dlg.marker_point()
            self.assertAlmostEqual(x, 40, delta=1)
            self.assertAlmostEqual(y, 50, delta=1)
            dlg.center_auto_btn.click()
            self.assertEqual(dlg.marker_point(), auto)
            dlg.set_center(10, 10)
            dlg.set_crop(130, 90, 140, 110)                              # a new selection: automatic again
            self.assertIsNone(dlg.center_manual)
            dlg.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _bridged() -> np.ndarray:
        """synthetic() with a letter INSIDE the crop that touches the right arm
        through a thin bridge -- one region, so a click can't remove it alone."""
        img = synthetic()
        img[60:115, 245:255] = 40                # no edge letter
        img[120:140, 240:250] = 220              # letter above the right arm, in the crop
        img[140:147, 243:246] = 220              # 3 px bridge down to the arm (y 147..153)
        return img

    def test_erase_function(self):
        from gui.marker_template_dialog import paint
        v = v_channel(self._bridged())
        crop = (130, 90, 140, 120)
        plain = make_template(v, crop)
        self.assertEqual(cv2.connectedComponents(plain)[0] - 1, 5)   # letter merged into the arm
        erased = np.zeros((120, 140), np.uint8)
        paint(erased, (114, 53), (114, 55), 3, True)                 # over the bridge (crop px)
        cut = make_template(v, crop, erased=erased)
        self.assertEqual(cv2.connectedComponents(cut)[0] - 1, 6)     # letter now separate
        gone = make_template(v, crop, erased=erased, removed=[(115, 40)])
        self.assertEqual(cv2.connectedComponents(gone)[0] - 1, 5)    # ... and clicked away
        self.assertEqual(int(gone[30:50, 110:120].max()), 0)
        paint(erased, (114, 53), (114, 55), 3, False)                # restore brush
        self.assertFalse(erased.any())

    def test_dialog_eraser(self):
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtTest import QTest
        tmp = Path(tempfile.mkdtemp())
        try:
            path = tmp / 'grid.png'
            cv2.imwrite(str(path), self._bridged())
            dlg = MarkerTemplateDialog(None, CifExportConfig(), image=path)
            dlg.set_crop(130, 90, 140, 120)
            dlg.go_to(2)
            self.assertEqual(dlg.view.brush, 0)                      # Click region is the default tool
            dlg.tool_erase.setChecked(True)
            dlg.brush_size.setValue(3)
            self.assertEqual(dlg.view.brush, 3)
            dlg.go_to(3)
            self.assertEqual(dlg.view.brush, 0)                      # brush only in step 3
            dlg.go_to(2)
            self.assertEqual(dlg.view.brush, 3)
            before = dlg.template.copy()
            # real mouse drag over the bridge, through the view
            dlg.resize(1400, 900)
            dlg.show()
            APP.processEvents()
            dlg.view.fit()
            vp = dlg.view.viewport()
            a = dlg.view.mapFromScene(QPointF(114.5, 52.5))
            b = dlg.view.mapFromScene(QPointF(114.5, 55.5))
            QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
            QTest.mouseMove(vp, b)
            QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b)
            self.assertTrue(dlg.erased[52:57, 113:117].all())
            self.assertEqual(cv2.connectedComponents(dlg.template)[0] - 1, 6)
            self.assertIn('Erased by hand', dlg.status.text())
            dlg.tool_click.setChecked(True)
            dlg.toggle_region(115, 40)                               # the letter, now separate
            self.assertEqual(cv2.connectedComponents(dlg.template)[0] - 1, 5)
            self.assertIsNotNone(dlg.core)
            dlg.toggle_region(115, 40)                               # bring it back
            dlg.undo_stroke()                                        # un-erase the bridge
            self.assertFalse(dlg.erased.any())
            self.assertTrue(np.array_equal(dlg.template, before))
            dlg.tool_erase.setChecked(True)
            dlg.start_stroke(10, 10)
            dlg.tool_restore.setChecked(True)
            dlg.start_stroke(10, 10)                                 # restore paints it back
            self.assertFalse(dlg.erased.any())
            dlg.tool_erase.setChecked(True)
            dlg.start_stroke(10, 10)
            dlg.clear_erasing()
            self.assertFalse(dlg.erased.any())
            dlg.set_crop(130, 90, 100, 100)                          # a new selection starts clean
            self.assertEqual(dlg.erased.shape, (100, 100))
            self.assertEqual(dlg._undo, [])
            dlg.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @unittest.skipUnless((TS34001_IMAGES / 'BB.png').exists(), 'TS34001 images not present')
    def test_real_template_finds_markers(self):
        """Cut from one TS34001 image, the template finds both markers on another."""
        cfg = CifExportConfig.load(REPO / 'grid_preperation' / 'config' / 'TS34001.json')
        det = REPO / 'flake_detection' / 'config' / 'TS34001.json'
        from flake_detection.config import DetectionConfig
        bgr = cv2.imread(str(TS34001_IMAGES / 'BB.png'))
        left = markers.find_top_markers(bgr, cfg, DetectionConfig.load(det)).left_px
        dlg = MarkerTemplateDialog(None, cfg, det, TS34001_IMAGES, image=TS34001_IMAGES / 'BB.png')
        dlg.set_crop(round(left[0]) - 105, round(left[1]) - 100, 210, 205)   # the whole cross, arms included
        self.assertIsNotNone(dlg.core)
        # thresholded on the selection alone, the letter B left of the vertical arm stays inside the
        # rectangle: click it away in step 3
        self.assertEqual(cv2.connectedComponents(dlg.template)[0] - 1, 6)
        dlg.go_to(2)
        ys, xs = np.nonzero(dlg.template[:60, :60])          # only the letter is up there
        dlg.toggle_region(int(xs[0]), int(ys[0]))
        self.assertEqual(cv2.connectedComponents(dlg.template)[0] - 1, 5)   # core + 4 arms
        dlg.toggle_region(int(xs[0]), int(ys[0]))
        self.assertEqual(cv2.connectedComponents(dlg.template)[0] - 1, 6)   # clicked back
        dlg.toggle_region(int(xs[0]), int(ys[0]))
        res = dlg.test_on(TS34001_IMAGES / 'CG.png')
        self.assertTrue(res['ok'], res['text'])
        self.assertAlmostEqual(res['spacing_px'], 1141, delta=20)    # 200 um at TS34001's scale
        self.assertGreaterEqual(res['best_corr'], cfg.crosshair_whole_match_threshold)


class TestUseMarkerTemplate(unittest.TestCase):
    def test_sets_marker_template_path(self):
        from gui.app import MainWindow
        from gui.services.profiles import load_profile
        tmp = Path(tempfile.mkdtemp())
        prof = {}
        for key, sub in (('flake_detection', 'flake_detection'), ('grid_preperation', 'grid_preperation'),
                         ('contact_placement', 'contact_placement')):
            dst = tmp / f'{key}.json'
            shutil.copyfile(REPO / sub / 'config' / 'TS34001.json', dst)
            prof[f'{key}_config_path'] = str(dst)
        prof['input_folder'] = 'flakes/TS34001'
        prof_path = tmp / 'profile.json'
        prof_path.write_text(json.dumps(prof))
        win = MainWindow(REPO / 'config' / 'TS34001.json')
        try:
            profile = load_profile(prof_path)
            win.configs.set_profile(profile)
            win.chip_tab.set_profile(profile)
            grid_file = tmp / 'grid_preperation.json'
            before = grid_file.read_text()
            # the shipped template, so the chip view can measure it after the save
            self.assertTrue(win.use_marker_template(TEMPLATE_DIR / 'crosshair_template.png', confirm=False))
            self.assertEqual(json.loads(grid_file.read_text())['marker_template_path'], 'crosshair_template.png')
            # merge-save: every other key (comments included) unchanged
            after = json.loads(grid_file.read_text())
            after.pop('marker_template_path')
            old = json.loads(before)
            old.pop('marker_template_path', None)
            self.assertEqual(after, old)
            editor = win.configs.forms['grid'].rows['marker_template_path'].editor
            self.assertEqual(editor.base, TEMPLATE_DIR)       # the form's "…" picks relative to grid_preperation/
            # with a marker position set by hand in the maker: saved with it, and the refine mode that keeps it
            self.assertTrue(win.use_marker_template(
                TEMPLATE_DIR / 'crosshair_template.png',
                {'marker_template_center_px': [12.5, 40.0], 'marker_refine_mode': 'marker_part'}, confirm=False))
            saved = json.loads(grid_file.read_text())
            self.assertEqual(saved['marker_template_center_px'], [12.5, 40.0])
            self.assertEqual(saved['marker_refine_mode'], 'marker_part')
            self.assertTrue(win.use_marker_template(TEMPLATE_DIR / 'crosshair_template.png',
                                                    {'marker_template_center_px': None}, confirm=False))
            self.assertIsNone(json.loads(grid_file.read_text())['marker_template_center_px'])
        finally:
            win.deleteLater()
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
