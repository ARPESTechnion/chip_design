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
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from PySide6.QtWidgets import QApplication, QTextBrowser  # noqa: E402

from gui.config_tab import StageForm  # noqa: E402
from gui.field_meta import FIELD_META  # noqa: E402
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


if __name__ == '__main__':
    unittest.main()
