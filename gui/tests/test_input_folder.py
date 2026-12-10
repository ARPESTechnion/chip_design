"""The Run tab's input folder is saved into the profile (input_folder) as soon
as it is set -- typed or browsed -- and the Flake detection tab follows it,
Browse included. Works on a throwaway copy of a profile, never a real one."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('FLAKEFORGE_GUI_SETTINGS', 'GUI_tests')   # never the real GUI's remembered state
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.environ.setdefault('FLAKEFORGE_GUI_HISTORY', str(Path(tempfile.gettempdir()) / 'flakeforge_test_history.jsonl'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

APP = QApplication.instance() or QApplication([])


def _image_folder(root: Path, name: str, n: int = 2) -> Path:
    d = root / name
    d.mkdir()
    for i in range(n):
        cv2.imwrite(str(d / f'A{chr(65 + i)}.png'), np.full((20, 30, 3), 100 + i, np.uint8))
    return d


class TestInputFolder(unittest.TestCase):
    def setUp(self):
        from gui.services.settings import gui_settings
        self.settings = gui_settings()
        self._last_profile = self.settings.value('run/profile')     # restored in tearDown
        self.tmp = Path(tempfile.mkdtemp())
        src = REPO / 'config' / 'pipeline_config.json'
        self.profile = self.tmp / f'zz_test_input_{os.getpid()}.json'
        shutil.copyfile(src, self.profile)
        self.before = json.loads(self.profile.read_text(encoding='utf-8'))

    def tearDown(self):
        key = f'run/{self.profile.stem}'
        self.settings.remove(key)
        if self._last_profile is None:
            self.settings.remove('run/profile')
        else:
            self.settings.setValue('run/profile', self._last_profile)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _saved(self) -> dict:
        return json.loads(self.profile.read_text(encoding='utf-8'))

    def test_typed_and_browsed_input_saved_into_profile(self):
        from gui.run_tab import RunTab
        tab = RunTab(profile=self.profile)
        self.assertEqual(tab.profile.path.resolve(), self.profile.resolve())
        seen = []
        tab.input_folder_changed.connect(seen.append)

        # typed (Enter / leaving the box): a folder inside the repo is saved relative, like shipped profiles
        tab.input_edit.setText(str(REPO / 'gui'))
        tab.commit_input()
        saved = self._saved()
        self.assertEqual(saved['input_folder'], 'gui')
        self.assertEqual({k: v for k, v in saved.items() if k != 'input_folder'},
                         {k: v for k, v in self.before.items() if k != 'input_folder'})   # nothing else touched
        self.assertEqual(tab.profile.input_folder.resolve(), (REPO / 'gui').resolve())
        self.assertEqual(Path(tab.output_edit.text()), REPO / 'gui' / 'pipeline_results')   # automatic output follows
        self.assertEqual(len(seen), 1)
        tab.commit_input()                       # unchanged: nothing saved or announced again
        self.assertEqual(len(seen), 1)

        # a chosen output folder is kept when the input changes, and remembered
        tab.output_edit.setText(str(self.tmp / 'my_out'))
        tab.commit_output()

        # browsed: outside the repo -> absolute
        other = _image_folder(self.tmp, 'imgs')
        with mock.patch('gui.run_tab.QFileDialog.getExistingDirectory', return_value=str(other)):
            tab._browse_input()
        self.assertEqual(Path(self._saved()['input_folder']), other)
        self.assertEqual(len(seen), 2)
        self.assertEqual(Path(tab.output_edit.text()), self.tmp / 'my_out')

        # reopening the profile shows what was saved
        again = RunTab(profile=self.profile)
        self.assertEqual(Path(again.input_edit.text()), other)
        self.assertEqual(Path(again.output_edit.text()), self.tmp / 'my_out')

    def test_detection_tab_follows_browse_and_browses_there(self):
        from gui.app import MainWindow
        first = _image_folder(self.tmp, 'first')
        data = json.loads(self.profile.read_text(encoding='utf-8'))
        data['input_folder'] = str(first)
        self.profile.write_text(json.dumps(data, indent=2), encoding='utf-8')
        win = MainWindow(self.profile)
        try:
            self.assertEqual(win.run_tab.profile.path.resolve(), self.profile.resolve())
            self.assertEqual(win.detect_tab.folder, first)
            second = _image_folder(self.tmp, 'second', 3)
            with mock.patch('gui.run_tab.QFileDialog.getExistingDirectory', return_value=str(second)):
                win.run_tab._browse_input()
            self.assertEqual(win.detect_tab.folder, second)
            self.assertEqual(win.detect_tab.image_combo.count(), 3)
            self.assertEqual(win.chip_tab.image_folder, second)
            with mock.patch('gui.detect_test_tab.QFileDialog.getOpenFileName', return_value=('', '')) as dlg:
                win.detect_tab._browse()
            self.assertEqual(Path(dlg.call_args[0][2]), second)       # Browse starts in the input folder
        finally:
            for form in win.configs.forms.values():   # no unsaved-changes prompt on close
                form.load(form.path) if form.path else None
            win.close()

    def test_command_line_folders(self):
        """python all_code.py --gui --config P --input_folder D --output O"""
        from gui.app import MainWindow
        folder = _image_folder(self.tmp, 'cli images', 2)
        out = self.tmp / 'cli out'
        win = MainWindow(self.profile, folder, out)
        try:
            self.assertEqual(Path(win.run_tab.input_edit.text()), folder)
            self.assertEqual(Path(win.run_tab.output_edit.text()), out)       # explicit --output kept
            self.assertEqual(Path(self._saved()['input_folder']), folder)     # saved into the profile
            self.assertEqual(win.detect_tab.folder, folder)
            self.assertEqual(win.detect_tab.image_combo.count(), 2)
        finally:
            win.close()
        again = MainWindow(self.profile)                                       # next start, no arguments
        try:
            self.assertEqual(Path(again.run_tab.input_edit.text()), folder)
            self.assertEqual(again.detect_tab.folder, folder)
        finally:
            again.close()

    def test_gui_command_line_options_exist(self):
        import subprocess
        for cmd in ([sys.executable, '-m', 'gui', '--help'], [sys.executable, 'all_code.py', '--help']):
            out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=120).stdout
            self.assertIn('--input_folder', out, cmd)


if __name__ == '__main__':
    unittest.main()
