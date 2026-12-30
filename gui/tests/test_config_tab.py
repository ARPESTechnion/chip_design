"""
gui/field_meta.py matches the config classes, and the Configuration tab's
forms show every saved config exactly (no editor rounds or clips a value)
and save only what was edited.
"""

from __future__ import annotations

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

from PySide6.QtWidgets import QApplication, QTextBrowser  # noqa: E402

from gui.config_tab import StageForm  # noqa: E402
from gui.field_meta import FIELD_META  # noqa: E402
from gui.form_menus import FORM_MENUS, menus_for  # noqa: E402
from gui.services.config_schema import STAGES, fields_for  # noqa: E402

APP = QApplication.instance() or QApplication([])
CONFIG_DIRS = {'detection': 'flake_detection/config', 'grid': 'grid_preperation/config',
               'contacts': 'contact_placement/config'}


class TestFieldMeta(unittest.TestCase):
    def test_table_matches_classes(self):
        schema_keys = {f"{s}.{f.key}" for s in STAGES for f in fields_for(s, {})}
        table_keys = set(FIELD_META)
        self.assertEqual(sorted(schema_keys - table_keys), [], 'fields missing from gui/field_meta.py')
        self.assertEqual(sorted(table_keys - schema_keys), [], 'gui/field_meta.py entries with no field')

    def test_search_is_advanced_and_greedy_is_a_choice(self):
        for k, m in FIELD_META.items():
            if k.startswith('contacts.search.'):
                self.assertTrue(m.get('advanced'), k)
        self.assertEqual(FIELD_META['contacts.search.strategy']['choices'][0], 'greedy')

    def test_every_field_documented(self):
        for s in STAGES:
            for f in fields_for(s):
                self.assertTrue(f.doc, f"{s}.{f.key} has no docstring")


class TestMenus(unittest.TestCase):
    """Settings are in drop-down menus: menu -> category -> fields."""

    def test_every_field_is_in_exactly_one_menu(self):
        for s in STAGES:
            listed = [k for _, cats in FORM_MENUS[s] for _, keys in cats for k in keys]
            self.assertEqual(sorted(listed), sorted(f.key for f in fields_for(s, {})), s)

    def test_unlisted_field_goes_to_other(self):
        self.assertEqual(menus_for('contacts', ['layer_cut', 'brand_new'])[-1], ('Other', [(None, ['brand_new'])]))

    def test_click_opens_and_closes(self):
        form = StageForm('contacts', QTextBrowser())
        form.load(REPO / 'contact_placement' / 'config' / 'TS34001.json')
        form.apply_filter(False, '')
        form.show()
        menu, cat = form.menus['Hall bars'], form.categories['Hall bars', 'Contacts']
        field = form.rows['hall.voltage_width'].container
        self.assertFalse(any(s.is_open() for s in form._sections()))    # all closed at first
        menu.header.click()
        self.assertTrue(cat.header.isVisible())
        self.assertFalse(field.isVisible())
        cat.header.click()
        self.assertTrue(field.isVisible())
        self.assertFalse(form.menus['Little-Parks rings'].is_open())
        cat.header.click()
        self.assertFalse(field.isVisible())
        menu.header.click()
        self.assertFalse(cat.header.isVisible())
        # advanced-only menus appear only with Show advanced
        self.assertTrue(form.menus['Placement search'].isHidden())
        form.apply_filter(True, '')
        self.assertFalse(form.menus['Placement search'].isHidden())
        form.close()

    def test_open_all(self):
        form = StageForm('contacts', QTextBrowser())
        form.load(REPO / 'contact_placement' / 'config' / 'TS34001.json')
        form.apply_filter(False, '')
        form.show()
        menu = form.menus['Hall bars']
        self.assertEqual(menu.all_btn.text(), 'Open all')
        menu.all_btn.click()                                # from closed: the menu opens too
        self.assertTrue(all(form.rows[k].container.isVisible() for k in menu.keys))
        self.assertFalse(form.menus['General'].is_open())
        self.assertEqual(menu.all_btn.text(), 'Close all')
        menu.subs[0].header.click()                         # one closed by hand: back to Open all
        self.assertEqual(menu.all_btn.text(), 'Open all')
        menu.all_btn.click()
        menu.all_btn.click()                                # closes the menu and its categories
        self.assertFalse(menu.is_open())
        self.assertEqual(menu.all_btn.text(), 'Open all')
        self.assertFalse(any(s.is_open() for s in menu.subs))
        # hidden (advanced) categories don't count, until they are shown
        general = form.menus['General']
        for sub in general.subs:
            if not sub.isHidden():
                sub.header.click()
        general.header.click()
        self.assertEqual(general.all_btn.text(), 'Close all')
        form.apply_filter(True, '')
        self.assertEqual(general.all_btn.text(), 'Open all')
        form.close()
        # a menu without categories has nothing more to open
        det = StageForm('detection', QTextBrowser())
        self.assertTrue(det.menus['Dark spots'].all_btn.isHidden())

    def test_open_all_stays_in_view_beside_wide_fields(self):
        form = StageForm('contacts', QTextBrowser())
        form.load(REPO / 'contact_placement' / 'config' / 'TS34001.json')
        form.resize(420, 600)
        form.show()
        menu = form.menus['Josephson junctions (JJ)']
        menu.all_btn.click()
        for _ in range(3):
            APP.processEvents()
        view = form.scroll_area.viewport()
        self.assertGreater(form.scroll_area.widget().width(), view.width())      # the fields do overflow
        right = menu.all_btn.mapTo(form.scroll_area.widget(), menu.all_btn.rect().topRight()).x()
        self.assertLessEqual(right, view.width())
        form.close()

    def test_filter_opens_matches_then_restores(self):
        form = StageForm('contacts', QTextBrowser())
        form.load(REPO / 'contact_placement' / 'config' / 'TS34001.json')
        form.show()
        form.menus['General'].header.click()
        form.apply_filter(False, 'hall.voltage_width')
        self.assertTrue(form.rows['hall.voltage_width'].container.isVisible())
        self.assertTrue(form.menus['Little-Parks rings'].isHidden())
        form.menus['Hall bars'].header.click()              # can be closed while filtering
        self.assertFalse(form.rows['hall.voltage_width'].container.isVisible())
        form.apply_filter(False, '')
        self.assertEqual([m for m, s in form.menus.items() if s.is_open()], ['General'])
        form.close()

    def test_unsaved_change_marks_closed_menu(self):
        form = StageForm('contacts', QTextBrowser())
        form.load(REPO / 'contact_placement' / 'config' / 'TS34001.json')
        form.rows['hall.voltage_width'].editor.set_value(1.25)
        marked = [s.title for s in form._sections() if '•' in s.header.text()]
        self.assertEqual(marked, ['Hall bars', 'Contacts'])
        form.revert()
        self.assertFalse(any('•' in s.header.text() for s in form._sections()))


class TestStageForms(unittest.TestCase):
    def test_saved_configs_load_unchanged(self):
        for stage, d in CONFIG_DIRS.items():
            form = StageForm(stage, QTextBrowser())
            for path in sorted((REPO / d).glob('*.json')):
                with self.subTest(config=f"{d}/{path.name}"):
                    form.load(path)
                    self.assertEqual(form.changes(), {})

    def test_edit_and_save_changes_only_that_value(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            src = REPO / 'contact_placement' / 'config' / 'TS34001.json'
            dst = tmp / 'TS34001.json'
            shutil.copyfile(src, dst)
            form = StageForm('contacts', QTextBrowser())
            form.load(dst)
            # search fields are disabled until strategy is 'search'
            self.assertFalse(form.rows['search.max_steps'].container.isEnabled())
            form.rows['search.strategy'].editor.set_value('search')
            self.assertTrue(form.rows['search.max_steps'].container.isEnabled())
            form.rows['hall.voltage_width'].editor.set_value(1.25)
            self.assertEqual(form.changes(), {'search.strategy': 'search', 'hall.voltage_width': 1.25})
            self.assertEqual(form.save(), 2)
            old, new = src.read_bytes().splitlines(), dst.read_bytes().splitlines()
            self.assertEqual(len(old), len(new))
            self.assertEqual(sum(a != b for a, b in zip(old, new)), 2)
            self.assertEqual(form.changes(), {})  # reloaded from the saved file
        finally:
            shutil.rmtree(tmp)

    def test_range_fields_round_trip(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            src = REPO / 'flake_detection' / 'config' / 'TS34001.json'
            dst = tmp / 'd.json'
            shutil.copyfile(src, dst)
            form = StageForm('detection', QTextBrowser())
            form.load(dst)
            ed = form.rows['hsv_range'].editor
            ed.boxes['h_min'].setValue(ed.boxes['h_min'].value() + 5)
            changes = form.changes()
            self.assertEqual(list(changes), ['hsv_range'])
            self.assertIsInstance(changes['hsv_range'], dict)
            form.save()
            self.assertEqual(form.changes(), {})
        finally:
            shutil.rmtree(tmp)

    def test_extra_colour_ranges(self):
        from flake_detection.config import DetectionConfig, HSVRange
        tmp = Path(tempfile.mkdtemp())
        try:
            dst = tmp / 'd.json'
            shutil.copyfile(REPO / 'flake_detection' / 'config' / 'TS34001.json', dst)
            form = StageForm('detection', QTextBrowser())
            form.load(dst)
            ed = form.rows['extra_hsv_ranges'].editor
            self.assertEqual(ed.value(), [])
            # hidden unless color_mode is the matching one (rows and their labels)
            mode = form.rows['color_mode'].editor
            original = mode.value()
            hidden = lambda k: form.rows[k].container.isHidden() and form.rows[k].label.isHidden()
            mode.set_value('rgb')
            self.assertTrue(hidden('extra_hsv_ranges') and hidden('hsv_range'))
            self.assertFalse(hidden('extra_rgb_ranges') or hidden('rgb_range'))
            mode.set_value('hsv')
            self.assertFalse(hidden('extra_hsv_ranges') or hidden('hsv_range'))
            self.assertTrue(hidden('extra_rgb_ranges') and hidden('rgb_range'))
            form.apply_filter(True, '')                     # the filter keeps them hidden
            self.assertTrue(hidden('rgb_range'))
            form.apply_filter(True, 'rgb')                  # even when the search text matches them
            self.assertTrue(hidden('rgb_range'))
            mode.set_value('rgb')
            self.assertFalse(hidden('rgb_range'))
            form.apply_filter(False, '')
            mode.set_value(original)
            ed.add_range(HSVRange(100, 140, 50, 100, 50, 100))
            ed.add_range(HSVRange(10, 20, 30, 40, 50, 60))
            self.assertEqual(set(form.changes()), {'extra_hsv_ranges'})
            self.assertEqual(len(form.changes()['extra_hsv_ranges']), 2)
            ed._remove(ed.items[1][0])                      # the ✕ button
            ed.items[0][1].boxes['h_max'].setValue(150)     # edit a range in the list
            self.assertEqual(form.save(), 1)
            self.assertEqual(DetectionConfig.load(dst).extra_hsv_ranges, [HSVRange(100, 150, 50, 100, 50, 100)])
            self.assertEqual(form.changes(), {})
            form.load(dst)
            self.assertEqual(len(form.rows['extra_hsv_ranges'].editor.items), 1)
        finally:
            shutil.rmtree(tmp)


class TestImportExport(unittest.TestCase):
    """Import / export of stage configs and whole profiles; files only in a temp dir."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_import_is_unsaved_edits_and_export_round_trips(self):
        import json
        from flake_detection.config import DetectionConfig
        mine = self.tmp / 'mine.json'
        shutil.copyfile(REPO / 'flake_detection' / 'config' / 'TS34001.json', mine)
        before = mine.read_bytes()
        other = self.tmp / 'other.json'
        cfg = DetectionConfig.load(mine)
        cfg.min_flake_area, cfg.color_mode = 4321, 'hsv'
        cfg.save(other)
        form = StageForm('detection', QTextBrowser())
        form.load(mine)
        n = form.import_file(other)
        self.assertEqual(n, 2)
        self.assertEqual(set(form.changes()), {'min_flake_area', 'color_mode'})
        self.assertEqual(mine.read_bytes(), before)          # nothing written yet
        out = self.tmp / 'export.json'
        form.export_file(out)
        self.assertEqual(DetectionConfig.load(out), DetectionConfig.load(other))
        self.assertEqual(json.loads(out.read_text())['min_flake_area'], 4321)

    def test_export_profile_and_open_it(self):
        import json
        from gui.app import MainWindow
        from gui.services.profiles import load_profile
        from gui.services.settings import gui_settings
        settings = gui_settings()
        old_profile = settings.value('run/profile')
        win = MainWindow(REPO / 'config' / 'TS34001.json')
        try:
            ct = win.configs
            originals = {s: f.path.read_bytes() for s, f in ct.forms.items()}
            ct.forms['grid'].rows['grid_pitch_um'].editor.set_value(321.0)   # unsaved edit goes into the export
            path = ct.export_profile(self.tmp / 'exp', 'myprof')
            ct.revert()
            self.assertEqual({s: f.path.read_bytes() for s, f in ct.forms.items()}, originals)
            prof = load_profile(path)
            self.assertEqual(prof.grid_config, self.tmp / 'exp' / 'myprof_grid.json')
            self.assertEqual(json.loads(prof.grid_config.read_text())['grid_pitch_um'], 321.0)
            # the Run tab opens a profile outside config/ instead of falling back to another one
            win.run_tab.select_profile(path)
            self.assertEqual(win.run_tab.profile.path.resolve(), path.resolve())
            self.assertEqual(ct.forms['grid'].path.resolve(), prof.grid_config.resolve())
            self.assertEqual(ct.forms['grid'].rows['grid_pitch_um'].editor.value(), 321.0)
        finally:
            if old_profile is None:
                settings.remove('run/profile')
            else:
                settings.setValue('run/profile', old_profile)
            win.deleteLater()


class TestStageTabs(unittest.TestCase):
    """One tab per stage: its form beside its tool, and only one editor per file."""

    def test_layout_and_single_form_per_stage(self):
        from gui.app import MainWindow
        win = MainWindow(REPO / 'config' / 'TS34001.json')
        try:
            names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
            self.assertEqual(names, ['Run', 'Flake detection', 'Grid preparation', 'Contact placement',
                                     'Results', 'History'])
            pages = win.configs.pages
            self.assertIs(pages['detection'].tool, win.detect_tab)
            self.assertIs(pages['grid'].tool, win.chip_tab)
            self.assertIs(pages['contacts'].tool, win.configs.device_preview)
            # the detection test runs on the Flake detection form itself, not a copy
            self.assertIs(win.detect_tab.form, win.configs.forms['detection'])
            # an edit marks only its own stage tab, and Revert clears it
            form = win.configs.forms['grid']
            form.rows['grid_pitch_um'].editor.set_value(321.0)
            self.assertEqual(win.tabs.tabText(2), 'Grid preparation •')
            self.assertEqual(win.tabs.tabText(1), 'Flake detection')
            self.assertEqual(win._unsaved(), ['Grid preparation'])
            self.assertTrue(pages['grid'].save_btn.isEnabled())
            self.assertFalse(pages['detection'].save_btn.isEnabled())
            pages['grid'].revert_btn.click()
            self.assertEqual(win.tabs.tabText(2), 'Grid preparation')
            self.assertEqual(win._unsaved(), [])
            # the chip view is compact beside the form; Enlarge moves it to its own window and back
            chip = win.chip_tab
            self.assertTrue(chip.compact)
            chip.toggle_enlarged()
            self.assertTrue(chip.enlarged)
            self.assertIsNot(chip.window(), win)
            self.assertFalse(chip.compact)
            self.assertIsNot(pages['grid'].split.widget(1), chip)
            chip.toggle_enlarged()
            self.assertFalse(chip.enlarged)
            self.assertIs(pages['grid'].split.widget(1), chip)
            self.assertIs(chip.window(), win)
            self.assertTrue(chip.compact)
        finally:
            win.deleteLater()


if __name__ == '__main__':
    unittest.main()
