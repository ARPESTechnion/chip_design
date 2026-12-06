"""
FlakeForge GUI: main window.

    python -m gui [--config config/<profile>.json]
    python all_code.py --gui [--config config/<profile>.json]

The GUI is a front end only: it runs all_code.py as a subprocess and edits
the same config files. The pipeline never imports this package, so it still
runs headless (and without PySide6) exactly as before.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QTabWidget  # noqa: E402

from config_io import merge_save  # noqa: E402

from .chip_grid_tab import ChipGridTab  # noqa: E402
from .config_tab import ConfigTab  # noqa: E402
from .detect_test_tab import DetectTestTab  # noqa: E402
from .history_tab import HistoryTab  # noqa: E402
from .results_tab import ResultsTab  # noqa: E402
from .run_tab import RunTab  # noqa: E402


class MainWindow(QMainWindow):
    def __init__(self, profile: Path | None = None):
        super().__init__()
        self.setWindowTitle('FlakeForge')
        self.resize(1400, 860)
        self.tabs = QTabWidget()
        self.run_tab = RunTab(self, profile)
        self.tabs.addTab(self.run_tab, 'Run')
        self.config_tab = ConfigTab(self)
        self.tabs.addTab(self.config_tab, 'Configuration')
        self.detect_tab = DetectTestTab(self)
        self.tabs.addTab(self.detect_tab, 'Detection test')
        self.results_tab = ResultsTab(self)
        self.tabs.addTab(self.results_tab, 'Results')
        self.history_tab = HistoryTab(self)
        self.tabs.addTab(self.history_tab, 'History')
        self.chip_tab = ChipGridTab(self)
        self.tabs.addTab(self.chip_tab, 'Chip && Grid')
        self.setCentralWidget(self.tabs)

        # The Configuration and Detection-test tabs edit the profile chosen in the Run tab.
        self.run_tab.profile_changed.connect(self._on_profile_changed)
        self.config_tab.profiles_changed.connect(self.run_tab.select_profile)
        self.run_tab.input_edit.editingFinished.connect(
            lambda: self.detect_tab.set_image_folder(self.run_tab._paths()[0]))
        # one detection file, two editors: a save in either reloads the other (if it has no edits)
        self.config_tab.forms['detection'].saved.connect(self.detect_tab.reload_if_clean)
        self.detect_tab.other_form = self.config_tab.forms["detection"]
        self.detect_tab.form.saved.connect(self._reload_config_form)
        # results and history
        self.run_tab.run_finished.connect(lambda out: self.results_tab.load(Path(out)))
        self.run_tab.history_changed.connect(self.history_tab.refresh)
        self.results_tab.rerun_requested.connect(self._rerun)
        self.history_tab.open_requested.connect(self._open_results)
        self.chip_tab.use_template_requested.connect(self.use_template)
        # the chip view follows the grid-prep / contacts forms live (unsaved edits included)
        for stage in ('grid', 'contacts'):
            form = self.config_tab.forms[stage]
            form.edited.connect(self._refresh_chip)
            form.dirty_changed.connect(self._refresh_chip)
        self._on_profile_changed(self.run_tab.profile)

    def _refresh_chip(self, *_):
        grid, contacts = self.config_tab.forms['grid'], self.config_tab.forms['contacts']
        if grid.loaded is None or contacts.loaded is None:
            return
        self.chip_tab.update_config(grid.current_config(),
                                    contacts.rows['chip_border_margin_um'].editor.value())

    def _unsaved(self) -> list[str]:
        out = []
        if self.config_tab.is_dirty():
            out.append('Configuration')
        if self.detect_tab.form.loaded is not None and self.detect_tab.form.changes():
            out.append('Detection test')
        return out

    def _save_all(self) -> bool:
        ok = True
        if self.config_tab.is_dirty():
            ok = self.config_tab.save() and ok
        if self.detect_tab.form.loaded is not None and self.detect_tab.form.changes():
            ok = bool(self.detect_tab.apply_to_profile()) and ok
        return ok

    def _on_profile_changed(self, profile) -> None:
        unsaved = self._unsaved()
        if unsaved:
            answer = QMessageBox.question(
                self, 'Unsaved configuration changes',
                f"Save the changes ({', '.join(unsaved)}) to {self.config_tab.profile.name} before switching?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard)
            if answer == QMessageBox.StandardButton.Save:
                self._save_all()
        self.config_tab.set_profile(profile)
        self.detect_tab.set_profile(profile, self.run_tab._paths()[0])
        self.chip_tab.set_profile(profile)

    def use_template(self, path, confirm: bool = True) -> bool:
        """Make a CIF the profile's template_cif_path (Chip & Grid's "Use as
        profile template"). Saved straight into the grid-prep config file
        (merge-save) unless that form has unsaved edits: then it becomes one
        more edit there, saved with the rest."""
        form = self.config_tab.forms['grid']
        if path is None or form.path is None:
            return False
        path = Path(path).resolve()
        try:
            value = path.relative_to(REPO).as_posix()
        except ValueError:
            value = str(path)
        editor = form.rows['template_cif_path'].editor
        if form.changes():
            editor.set_value(value)
            QMessageBox.information(self, 'Template set', f"template_cif_path = {value}\n\nSet in Configuration → "
                                    "Grid preparation, together with your other unsaved edits there: Save to keep it.")
            return True
        if confirm and QMessageBox.question(
                self, 'Use as profile template',
                f"Save template_cif_path = {value}\ninto {form.path.name}?\n\nThe grid prep stage splices "
                "every image's CIF into this template, and contacts read the chip bounds from it."
        ) != QMessageBox.StandardButton.Yes:
            return False
        merge_save(form.path, {'template_cif_path': value}, validate=form.cls.load)
        form.load(form.path)
        self.chip_tab.load_mask(None)
        self._refresh_chip()
        return True

    def _reload_config_form(self, path) -> None:
        form = self.config_tab.forms['detection']
        if form.path is not None and Path(path).resolve() == form.path.resolve() and not form.changes():
            form.load(form.path)

    def _rerun(self, output, from_stage: str, review_alignment: bool, profile_path) -> None:
        self.tabs.setCurrentWidget(self.run_tab)
        self.run_tab.rerun_from(Path(output), from_stage, review_alignment, profile_path)

    def _open_results(self, output) -> None:
        self.results_tab.load(Path(output))
        self.tabs.setCurrentWidget(self.results_tab)

    def closeEvent(self, event) -> None:
        unsaved = self._unsaved()
        if unsaved:
            answer = QMessageBox.question(
                self, 'Unsaved configuration changes',
                f"Save the configuration changes ({', '.join(unsaved)}) before quitting?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel)
            if answer == QMessageBox.StandardButton.Cancel or (
                    answer == QMessageBox.StandardButton.Save and not self._save_all()):
                event.ignore()
                return
        if self.run_tab.is_running():
            answer = QMessageBox.question(
                self, 'A run is in progress',
                'Stop the pipeline and quit? (It stops cleanly at the next image.)')
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.run_tab.runner.stop()
            self.run_tab.runner.proc.waitForFinished(60_000)
            self.run_tab.runner.kill()
        event.accept()


def main(profile: Path | str | None = None, argv: list[str] | None = None) -> int:
    if profile is None and argv is not None:
        ap = argparse.ArgumentParser(prog='python -m gui')
        ap.add_argument('--config', '-c', type=Path, default=None, help='Profile to preselect (config/<name>.json).')
        profile = ap.parse_args(argv).config
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName('FlakeForge')
    win = MainWindow(Path(profile) if profile else None)
    win.show()
    return app.exec()
