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

from .config_tab import ConfigTab  # noqa: E402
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
        self.setCentralWidget(self.tabs)

        # The Configuration tab edits the profile chosen in the Run tab.
        self.run_tab.profile_changed.connect(self._on_profile_changed)
        self.config_tab.profiles_changed.connect(self.run_tab.select_profile)
        self._on_profile_changed(self.run_tab.profile)

    def _on_profile_changed(self, profile) -> None:
        if self.config_tab.is_dirty():
            answer = QMessageBox.question(
                self, 'Unsaved configuration changes',
                f'Save the changes to {self.config_tab.profile.name} before switching?',
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard)
            if answer == QMessageBox.StandardButton.Save:
                self.config_tab.save()
        self.config_tab.set_profile(profile)

    def closeEvent(self, event) -> None:
        if self.config_tab.is_dirty():
            answer = QMessageBox.question(
                self, 'Unsaved configuration changes', 'Save the configuration changes before quitting?',
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel)
            if answer == QMessageBox.StandardButton.Cancel or (
                    answer == QMessageBox.StandardButton.Save and not self.config_tab.save()):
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
