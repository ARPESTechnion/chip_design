"""
FlakeForge GUI: main window.

    python -m gui [--config config/<profile>.json] [--input_folder DIR] [--output DIR]
    python all_code.py --gui [--config config/<profile>.json] [--input_folder DIR] [--output DIR]

--input_folder / --output fill the Run tab as if chosen there: the input
folder is saved into the profile and the other tabs open it.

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
from .config_tab import StageConfigs  # noqa: E402
from .detect_test_tab import DetectTestTab  # noqa: E402
from .history_tab import HistoryTab  # noqa: E402
from .results_tab import ResultsTab  # noqa: E402
from .run_tab import RunTab  # noqa: E402


class MainWindow(QMainWindow):
    def __init__(self, profile: Path | None = None, input_folder: Path | None = None,
                 output_folder: Path | None = None):
        super().__init__()
        self.setWindowTitle('FlakeForge')
        self.resize(1400, 860)
        self.tabs = QTabWidget()
        self.run_tab = RunTab(self, profile)
        self.run_tab.run_profile_for = self._run_profile     # a run uses the values on screen
        self.tabs.addTab(self.run_tab, 'Run')
        # one tab per stage: its config form beside the tool that uses it
        self.configs = StageConfigs(self)
        pages = self.configs.pages
        self.detect_tab = DetectTestTab(form=self.configs.forms['detection'])
        pages['detection'].set_tool(self.detect_tab, (640, 860))
        self.chip_tab = ChipGridTab()
        self.chip_tab.set_compact(True)    # small beside the form; ⤢ Enlarge opens it in its own window
        pages['grid'].set_tool(self.chip_tab, (900, 500))
        for stage, page in pages.items():
            self.tabs.addTab(page, page.label)
            page.dirty_changed.connect(lambda d, s=stage: self._mark_tab(s, d))
        self.results_tab = ResultsTab(self)
        self.tabs.addTab(self.results_tab, 'Results')
        self.history_tab = HistoryTab(self)
        self.tabs.addTab(self.history_tab, 'History')
        self.setCentralWidget(self.tabs)

        # the stage tabs edit the profile chosen in the Run tab
        self.run_tab.profile_changed.connect(self._on_profile_changed)
        self.configs.profiles_changed.connect(self.run_tab.select_profile)
        self.run_tab.save_as_btn.clicked.connect(self.configs.save_as_new_profile)
        self.run_tab.export_profile_btn.clicked.connect(self.configs.export_profile_dialog)
        self.run_tab.input_folder_changed.connect(self._input_folder_changed)   # typed or browsed
        # results and history
        self.run_tab.run_finished.connect(lambda out: self.results_tab.load(Path(out)))
        self.run_tab.history_changed.connect(self.history_tab.refresh)
        self.results_tab.rerun_requested.connect(self._rerun)
        self.history_tab.open_requested.connect(self._open_results)
        self.chip_tab.use_template_requested.connect(self.use_template)
        self.chip_tab.marker_template_requested.connect(self.use_marker_template)
        # the chip view follows the grid-prep / contacts forms live (unsaved edits included)
        for stage in ('grid', 'contacts'):
            form = self.configs.forms[stage]
            form.edited.connect(self._refresh_chip)
            form.dirty_changed.connect(self._refresh_chip)
        self._on_profile_changed(self.run_tab.profile)
        # command-line folders: exactly as if chosen in the Run tab (output first, so an
        # explicit --output is not replaced by the automatic <input>/pipeline_results)
        if output_folder is not None:
            self.run_tab.output_edit.setText(str(output_folder))
            self.run_tab.commit_output()
        if input_folder is not None:
            self.run_tab.input_edit.setText(str(input_folder))
            self.run_tab.commit_input()

    def _mark_tab(self, stage: str, dirty: bool) -> None:
        page = self.configs.pages[stage]
        self.tabs.setTabText(self.tabs.indexOf(page), page.label + (' •' if dirty else ''))

    def _refresh_chip(self, *_):
        grid, contacts = self.configs.forms['grid'], self.configs.forms['contacts']
        if grid.loaded is None or contacts.loaded is None:
            return
        self.chip_tab.update_config(grid.current_config(),
                                    contacts.rows['chip_border_margin_um'].editor.value())

    def _unsaved(self) -> list[str]:
        return self.configs.dirty_stages()

    def _save_all(self) -> bool:
        return self.configs.save()

    def _run_profile(self, output_folder) -> Path | None:
        """With unsaved edits, the run uses a copy of the profile holding the
        values on screen, in <output>/run_config/ (kept with the results); the
        profile's own files stay as they are and the edits stay unsaved."""
        if not self._unsaved() or self.configs.profile is None:
            return None
        problems = [f'{s}: {p}' for s, f in self.configs.forms.items() for p in f.problems()]
        if problems:
            raise ValueError('; '.join(problems))
        return self.configs.export_profile(Path(output_folder) / 'run_config', self.configs.profile.name)

    def _on_profile_changed(self, profile) -> None:
        unsaved = self._unsaved()
        if unsaved:
            answer = QMessageBox.question(
                self, 'Unsaved configuration changes',
                f"Save the changes ({', '.join(unsaved)}) to {self.configs.profile.name} before switching?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard)
            if answer == QMessageBox.StandardButton.Save:
                self._save_all()
        self.configs.set_profile(profile)
        self.detect_tab.set_profile(profile, self.run_tab._paths()[0])
        self.chip_tab.set_profile(profile)
        self.chip_tab.image_folder = self.run_tab._paths()[0]

    def _input_folder_changed(self, *_) -> None:
        folder = self.run_tab._paths()[0]
        self.detect_tab.set_image_folder(folder)
        self.chip_tab.image_folder = folder

    def use_template(self, path, confirm: bool = True) -> bool:
        """Make a CIF the profile's template_cif_path (Chip & Grid's "Use as
        profile template")."""
        if path is None:
            return False
        path = Path(path).resolve()
        try:
            value = path.relative_to(REPO).as_posix()
        except ValueError:
            value = str(path)
        if not self._set_grid_value(
                'template_cif_path', value, 'Use as profile template',
                "The grid prep stage splices every image's CIF into this template, and contacts read the chip "
                "bounds from it.", confirm):
            return False
        self.chip_tab.load_mask(None)
        return True

    def use_marker_template(self, path, extra: dict | None = None, confirm: bool = True) -> bool:
        """Make a PNG made with "Make marker template…" the profile's
        marker_template_path (relative to grid_preperation/, where the
        pipeline looks for it), with the values that go with it (extra: the
        marker position set in the maker, and the refine mode that keeps it)."""
        from .marker_template_dialog import config_value
        if path is None:
            return False
        changes = {'marker_template_path': config_value(Path(path)), **(extra or {})}
        return self._set_grid_values(
            changes, 'Use the new marker template',
            'Marker detection in grid prep will match this template on every image of the profile.', confirm)

    def _set_grid_value(self, key: str, value, title: str, why: str, confirm: bool = True) -> bool:
        return self._set_grid_values({key: value}, title, why, confirm)

    def _set_grid_values(self, changes: dict, title: str, why: str, confirm: bool = True) -> bool:
        """Set grid-prep values. Saved straight into the config file
        (merge-save) unless that form has unsaved edits: then they become more
        edits there, saved with the rest."""
        form = self.configs.forms['grid']
        if form.path is None:
            return False
        listing = '\n'.join(f'{k} = {v}' for k, v in changes.items())
        if form.changes():
            for k, v in changes.items():
                form.rows[k].editor.set_value(v)
            QMessageBox.information(self, title, f"{listing}\n\nSet in the grid-prep form, together with "
                                    "your other unsaved edits there: Save to keep it.")
            return True
        if confirm and QMessageBox.question(
                self, title, f"Save into {form.path.name}:\n{listing}\n\n{why}"
        ) != QMessageBox.StandardButton.Yes:
            return False
        merge_save(form.path, changes, validate=form.cls.load)
        form.load(form.path)
        self._refresh_chip()
        return True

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


def main(profile: Path | str | None = None, argv: list[str] | None = None,
         input_folder: Path | str | None = None, output_folder: Path | str | None = None) -> int:
    if argv is not None:
        ap = argparse.ArgumentParser(prog='python -m gui')
        ap.add_argument('--config', '-c', type=Path, default=None, help='Profile to preselect (config/<name>.json).')
        ap.add_argument('--input_folder', type=Path, default=None,
                        help='Input images: shown in the Run tab and saved into the profile.')
        ap.add_argument('--output', '-o', type=Path, default=None, dest='output_folder',
                        help='Output folder: shown in the Run tab and remembered for the profile.')
        args = ap.parse_args(argv)
        profile = profile or args.config
        input_folder = input_folder or args.input_folder
        output_folder = output_folder or args.output_folder
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName('FlakeForge')
    win = MainWindow(Path(profile) if profile else None,
                     Path(input_folder) if input_folder else None,
                     Path(output_folder) if output_folder else None)
    win.show()
    return app.exec()
