"""
Run tab: pick a profile and folders, see pre-flight checks, run / stop /
rerun later stages, and follow progress per stage and per image.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QTableWidget,
    QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from .services import history, preflight
from .services.profiles import REPO, Profile, list_profiles, load_profile
from .services.runner import PipelineRunner, RunRequest
from .services.settings import gui_settings

LEVEL_COLOR = {'ok': '#2e7d32', 'warn': '#b26a00', 'fail': '#c62828'}
LEVEL_MARK = {'ok': '✔', 'warn': '!', 'fail': '✖'}
STATUS_COLOR = {'ok': QColor('#e5f4e4'), 'none': QColor('#f0efec'), 'alert': QColor('#fbebeb')}
IMAGE_COLUMNS = {'detection': 1, 'grid_markers': 2, 'grid': 3}


class _PreflightSignals(QObject):
    done = Signal(int, list)


class _PreflightJob(QRunnable):
    """Runs the checks off the GUI thread; reports through the tab's own
    long-lived signals object (a per-job QObject can be collected first)."""

    def __init__(self, token: int, args: tuple, signals: _PreflightSignals):
        super().__init__()
        self.token, self.args, self.signals = token, args, signals

    def run(self) -> None:
        try:
            checks = preflight.run_all(*self.args)
        except Exception as e:  # noqa: BLE001 -- show, don't crash the GUI
            checks = [preflight.Check('Pre-flight', 'fail', f"{type(e).__name__}: {e}")]
        try:
            self.signals.done.emit(self.token, checks)
        except RuntimeError:
            pass  # the tab was closed while the checks ran


def _folder_row(edit: QLineEdit, on_browse) -> QWidget:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(edit, 1)
    b = QToolButton(text='…')
    b.clicked.connect(on_browse)
    h.addWidget(b)
    return w


class RunTab(QWidget):
    run_finished = Signal(str)   # output folder of the finished run
    history_changed = Signal()   # a run record was written (services/history.py)
    profile_changed = Signal(object)  # Profile | None
    input_folder_changed = Signal(object)  # Path | None: typed (Enter / leaving the box) or browsed

    def __init__(self, parent=None, profile: Path | None = None):
        super().__init__(parent)
        # (output_folder) -> Path | None, set by the main window: the profile to
        # run when the stage tabs have unsaved edits -- a copy with the values on
        # screen, written into the output folder -- or None to run the profile
        # itself. The profile's own files are never changed by a run.
        self.run_profile_for = None
        self.settings = gui_settings()
        self.runner = PipelineRunner(self)
        self.runner.event.connect(self._on_event)
        self.runner.text.connect(self._on_text)
        self.runner.finished.connect(self._on_finished)
        self.profile: Profile | None = None
        self._checks: list[preflight.Check] = []
        self._preflight_token = 0
        self._preflight_signals = _PreflightSignals(self)
        self._preflight_signals.done.connect(self._on_preflight)
        self._image_rows: dict[str, int] = {}
        self._log_lines: list[str] = []
        self._grid_n = 0
        self._progress_counts = {'grid_markers': 0, 'grid': 0}
        self._committed_input = ''   # the input folder last saved / loaded (what the other tabs show)

        self._build()
        self._load_profiles(profile)

        self._preflight_timer = QTimer(self, singleShot=True, interval=400)
        self._preflight_timer.timeout.connect(self.run_preflight)
        for edit in (self.input_edit, self.output_edit, self.python_edit):
            edit.textChanged.connect(self._schedule_preflight)
        self._schedule_preflight()

    # ------------------------------------------------------------------ UI --

    def _build(self) -> None:
        left = QWidget()
        lv = QVBoxLayout(left)

        setup = QGroupBox('Run setup')
        form = QFormLayout(setup)
        self.profile_combo = QComboBox()
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        prow = QHBoxLayout()
        prow.addWidget(self.profile_combo, 1)
        open_btn = QPushButton('Open…')
        open_btn.setToolTip('Use a profile file from anywhere (e.g. one made with Export profile…)')
        open_btn.clicked.connect(self._open_profile)
        prow.addWidget(open_btn)
        form.addRow('Profile', prow)
        # profile-wide actions (the main window connects them to the stage forms)
        arow = QHBoxLayout()
        self.save_as_btn = QPushButton('Save as new profile…')
        self.save_as_btn.setToolTip('Copy this profile and its three stage configs under a new name, with any '
                                    'unsaved edits in the stage tabs (the original files stay as they are).')
        self.export_profile_btn = QPushButton('Export profile…')
        self.export_profile_btn.setToolTip('Write the profile and its three stage configs (values on screen) '
                                           'into a folder of your choice.')
        arow.addWidget(self.save_as_btn)
        arow.addWidget(self.export_profile_btn)
        arow.addStretch(1)
        form.addRow('', arow)
        self.stage_label = QLabel()
        self.stage_label.setWordWrap(True)
        self.stage_label.setStyleSheet('color: #555')
        form.addRow('', self.stage_label)
        self.input_edit = QLineEdit()
        self.input_edit.setToolTip("Saved into the profile (its input_folder) as soon as you press Enter, leave the "
                                   "box or pick a folder with Browse…")
        self.input_edit.editingFinished.connect(self.commit_input)
        form.addRow('Input images', _folder_row(self.input_edit, self._browse_input))
        self.output_edit = QLineEdit()
        self.output_edit.setToolTip('Remembered for this profile as soon as you press Enter, leave the box or '
                                    'pick a folder with Browse…')
        self.output_edit.editingFinished.connect(self.commit_output)
        form.addRow('Output folder', _folder_row(self.output_edit, self._browse_output))
        self.python_edit = QLineEdit(sys.executable)
        self.python_edit.setToolTip('Interpreter that runs the pipeline (the project venv, with MATLAB engine).')
        form.addRow('Python', self.python_edit)
        lv.addWidget(setup)

        opts = QGroupBox('Options')
        ov = QVBoxLayout(opts)
        self.contacts_check = QCheckBox('Place contacts (stage 3)')
        self.contacts_check.setChecked(True)
        self.review_flakes_check = QCheckBox('Review flakes after detection (opens the review window)')
        self.review_align_check = QCheckBox('Review marker alignment (opens the alignment window)')
        for c in (self.contacts_check, self.review_flakes_check, self.review_align_check):
            ov.addWidget(c)
        lv.addWidget(opts)

        pf = QGroupBox('Pre-flight checks')
        pv = QVBoxLayout(pf)
        self.checks_label = QLabel('…')
        self.checks_label.setWordWrap(True)
        self.checks_label.setTextFormat(Qt.TextFormat.RichText)
        self.checks_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        pv.addWidget(self.checks_label)
        recheck = QPushButton('Check again')
        recheck.clicked.connect(self.run_preflight)
        pv.addWidget(recheck, 0, Qt.AlignmentFlag.AlignLeft)
        lv.addWidget(pf)

        buttons = QGridLayout()
        self.run_btn = QPushButton('Run full pipeline')
        self.run_btn.setStyleSheet('font-weight: bold; padding: 6px')
        self.run_btn.clicked.connect(lambda: self.start('detection'))
        self.grid_btn = QPushButton('Rerun from grid prep')
        self.grid_btn.setToolTip('Reuse this output folder\'s detection results (e.g. after fixing markers).')
        self.grid_btn.clicked.connect(lambda: self.start('grid'))
        self.contacts_btn = QPushButton('Rerun contacts only')
        self.contacts_btn.setToolTip('Reuse grid prep output; the template is restored first, '
                                     'so contacts are never spliced in twice.')
        self.contacts_btn.clicked.connect(lambda: self.start('contacts'))
        self.stop_btn = QPushButton('Stop')
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.runner.stop)
        self.clewin_btn = QPushButton('Open in CleWin')
        self.clewin_btn.clicked.connect(self._open_cif)
        self.folder_btn = QPushButton('Open output folder')
        self.folder_btn.clicked.connect(self._open_output)
        buttons.addWidget(self.run_btn, 0, 0, 1, 2)
        buttons.addWidget(self.grid_btn, 1, 0)
        buttons.addWidget(self.contacts_btn, 1, 1)
        buttons.addWidget(self.stop_btn, 2, 0, 1, 2)
        buttons.addWidget(self.clewin_btn, 3, 0)
        buttons.addWidget(self.folder_btn, 3, 1)
        lv.addLayout(buttons)
        lv.addStretch(1)

        right = QWidget()
        rv = QVBoxLayout(right)
        prog = QGroupBox('Progress')
        pg = QFormLayout(prog)
        self.bars = {}
        for key, label in (('detection', 'Flake detection'), ('grid', 'Grid prep'), ('contacts', 'Contacts')):
            bar = QProgressBar()
            bar.setRange(0, 1)
            bar.setValue(0)
            bar.setFormat('not run yet')
            self.bars[key] = bar
            pg.addRow(label, bar)
        self.status_label = QLabel('Idle')
        self.status_label.setWordWrap(True)
        pg.addRow('Status', self.status_label)
        rv.addWidget(prog)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Image', 'Detection', 'Markers', 'Calibration / CIF'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        logbox = QWidget()
        lb = QVBoxLayout(logbox)
        lb.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        top.addWidget(QLabel('Log'))
        top.addStretch(1)
        self.alerts_only = QCheckBox('Alerts only')
        self.alerts_only.toggled.connect(self._refilter_log)
        top.addWidget(self.alerts_only)
        lb.addLayout(top)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setFont(QFont('Consolas', 9))
        self.log.setMaximumBlockCount(20000)
        lb.addWidget(self.log)

        rsplit = QSplitter(Qt.Orientation.Vertical)
        rsplit.addWidget(self.table)
        rsplit.addWidget(logbox)
        rsplit.setSizes([300, 300])
        rv.addWidget(rsplit, 1)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([420, 800])
        outer = QHBoxLayout(self)
        outer.addWidget(split)

    # ------------------------------------------------------------- profile --

    def _load_profiles(self, preselect: Path | None) -> None:
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        for p in list_profiles():
            self.profile_combo.addItem(p.stem, str(p))
        wanted = str(preselect.resolve()) if preselect else self.settings.value('run/profile', '')
        # a profile outside config/ (opened, or exported elsewhere): list it too, never fall back silently
        if wanted and Path(wanted).is_file() and not any(
                Path(self.profile_combo.itemData(i)).resolve() == Path(wanted).resolve()
                for i in range(self.profile_combo.count())):
            self.profile_combo.addItem(f'{Path(wanted).stem}  ({Path(wanted).parent})', str(Path(wanted)))
        self.profile_combo.blockSignals(False)
        idx = next((i for i in range(self.profile_combo.count())
                    if Path(self.profile_combo.itemData(i)).resolve() == Path(wanted).resolve()), 0) \
            if wanted else 0
        self.profile_combo.setCurrentIndex(idx)
        self._on_profile_changed()

    def _on_profile_changed(self) -> None:
        path = self.profile_combo.currentData()
        if not path:
            return
        try:
            self.profile = load_profile(path)
        except Exception as e:  # noqa: BLE001
            self.profile = None
            self.stage_label.setText(f"<span style='color:#c62828'>Cannot load {path}: {e}</span>")
            return
        p = self.profile
        self.stage_label.setText(
            f"detection: {p.detection_config.name} · grid prep: {p.grid_config.name} · "
            f"contacts: {p.contacts_config.name}")
        key = f'run/{p.name}'
        # the profile's own input_folder is the truth (it is saved there on every change);
        # the remembered value only fills in for a profile that has none
        self.input_edit.setText(str(p.input_folder) if p.input_folder else self.settings.value(f'{key}/input', ''))
        self._committed_input = self.input_edit.text().strip()
        self.output_edit.setText(self.settings.value(f'{key}/output', self._default_output(self.input_edit.text())))
        self.settings.setValue('run/profile', str(p.path))
        self.profile_changed.emit(p)
        self._schedule_preflight()

    def select_profile(self, path: Path) -> None:
        self._load_profiles(path)

    def _open_profile(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, 'Open profile', str(REPO / 'config'), 'JSON (*.json)')
        if p:
            self.select_profile(Path(p))

    def _browse_input(self) -> None:
        d = QFileDialog.getExistingDirectory(self, 'Input images', self.input_edit.text())
        if d:
            self.input_edit.setText(d)
            self.commit_input()

    def _browse_output(self) -> None:
        d = QFileDialog.getExistingDirectory(self, 'Output folder', self.output_edit.text())
        if d:
            self.output_edit.setText(d)
            self.commit_output()

    @staticmethod
    def _default_output(inp: str) -> str:
        inp = inp.strip()
        return str(Path(inp) / 'pipeline_results') if inp else ''

    def commit_input(self) -> None:
        """The input folder was set (Enter, leaving the box, Browse…): save it
        into the profile's input_folder (merge-save: nothing else in the file
        changes), remember it, move an automatic output folder along with it,
        and tell the other tabs."""
        text = self.input_edit.text().strip()
        if text == self._committed_input:
            return
        old, self._committed_input = self._committed_input, text
        if self.output_edit.text().strip() in ('', self._default_output(old)):
            self.output_edit.setText(self._default_output(text))
        if self.profile is not None:
            key = f'run/{self.profile.name}'
            self.settings.setValue(f'{key}/input', text)
            self.settings.setValue(f'{key}/output', self.output_edit.text().strip())
            self._save_input_to_profile(text)
        self.input_folder_changed.emit(Path(text) if text else None)

    def _save_input_to_profile(self, text: str) -> None:
        from all_code import PipelineConfig
        from config_io import merge_save
        p = Path(text) if text else None
        if p is not None:
            try:   # inside the repo: relative, like the shipped profiles (the pipeline runs from the repo root)
                value = p.resolve().relative_to(REPO).as_posix()
            except ValueError:
                value = str(p)
        else:
            value = ''
        try:
            merge_save(self.profile.path, {'input_folder': value}, validate=PipelineConfig.load)
            self.profile = load_profile(self.profile.path)
        except Exception as e:  # noqa: BLE001 -- unwritable file etc.: keep working, say so
            QMessageBox.warning(self, 'Input folder not saved',
                                f'Could not save input_folder into {self.profile.path.name}:\n{e}')

    def commit_output(self) -> None:
        if self.profile is not None:
            self.settings.setValue(f'run/{self.profile.name}/output', self.output_edit.text().strip())

    def _paths(self) -> tuple[Path | None, Path | None]:
        i, o = self.input_edit.text().strip(), self.output_edit.text().strip()
        return (Path(i) if i else None), (Path(o) if o else None)

    # ----------------------------------------------------------- pre-flight --

    def _schedule_preflight(self) -> None:
        if hasattr(self, '_preflight_timer'):
            self._preflight_timer.start()

    def run_preflight(self) -> None:
        if self.profile is None:
            return
        self._preflight_token += 1
        self.checks_label.setText('Checking…')
        inp, out = self._paths()
        job = _PreflightJob(self._preflight_token,
                            (self.profile, self.python_edit.text().strip(), inp, out, 'detection'),
                            self._preflight_signals)
        QThreadPool.globalInstance().start(job)

    def _on_preflight(self, token: int, checks: list) -> None:
        if token != self._preflight_token:
            return  # a newer check is on its way
        self._checks = checks
        rows = [f"<span style='color:{LEVEL_COLOR[c.level]}'><b>{LEVEL_MARK[c.level]} {c.name}</b></span>"
                f" — {c.detail}" for c in checks]
        self.checks_label.setText('<br>'.join(rows))
        self._update_buttons()

    def _blocking(self, from_stage: str) -> list[preflight.Check]:
        inp, out = self._paths()
        if from_stage == 'detection':
            return [c for c in self._checks if c.level == 'fail']
        # reruns: re-check just what they need, synchronously (fast)
        c = preflight.check_output(out, from_stage)
        env = [x for x in self._checks if x.name in ('Python environment', 'Stage configs') and x.level == 'fail']
        return env + ([c] if c.level == 'fail' else [])

    def _update_buttons(self) -> None:
        running = self.runner.is_running()
        _, out = self._paths()
        self.run_btn.setEnabled(not running and not self._blocking('detection'))
        self.grid_btn.setEnabled(not running and not self._blocking('grid'))
        self.contacts_btn.setEnabled(not running and self.contacts_check.isChecked()
                                     and not self._blocking('contacts'))
        self.stop_btn.setEnabled(running)
        self.clewin_btn.setEnabled(self._working_cif() is not None)
        self.folder_btn.setEnabled(out is not None and out.exists())
        for w in (self.profile_combo, self.input_edit, self.output_edit, self.python_edit,
                  self.contacts_check, self.review_flakes_check, self.review_align_check):
            w.setEnabled(not running)

    # ------------------------------------------------------------------ run --

    def start(self, from_stage: str) -> None:
        self.commit_input()     # a typed folder that was never confirmed with Enter is still the one used
        self.commit_output()
        blocking = self._blocking(from_stage)
        if blocking:
            QMessageBox.warning(self, 'Cannot run', '\n'.join(f"{c.name}: {c.detail}" for c in blocking))
            return
        inp, out = self._paths()
        run_profile = None
        if self.run_profile_for is not None:
            try:
                run_profile = self.run_profile_for(out)
            except Exception as e:  # noqa: BLE001 -- e.g. an invalid value on screen
                QMessageBox.warning(self, 'Cannot run', f'The values on screen could not be used: {e}')
                return
        req = RunRequest(
            profile_path=run_profile or self.profile.path, input_folder=inp, output_folder=out,
            from_stage=from_stage,
            no_contacts=not self.contacts_check.isChecked(),
            review_flakes=self.review_flakes_check.isChecked() and from_stage == 'detection',
            review_alignment=self.review_align_check.isChecked() and from_stage in ('detection', 'grid'),
            python=self.python_edit.text().strip() or sys.executable,
        )
        key = f'run/{self.profile.name}'
        self.settings.setValue(f'{key}/input', str(inp or ''))
        self.settings.setValue(f'{key}/output', str(out))
        self._reset_progress(from_stage)
        self._append_log(f'$ {req.command_line()}')
        if run_profile is not None:
            self._append_log(f'(unsaved edits on screen: running with a copy of the profile, {run_profile.parent}; '
                             f'{self.profile.name} itself is unchanged)')
        try:
            self._record = history.start_record(self.profile, req, run_profile)
        except Exception as e:  # noqa: BLE001 -- history is a convenience, never block a run
            self._record = None
            self._append_log(f'(run history not recorded: {e})')
        self.runner.start(req)
        self.status_label.setText(f'Running ({from_stage} onward)…')
        self._update_buttons()

    def rerun_from(self, output: Path, from_stage: str, review_alignment: bool = False,
                   profile_path: Path | None = None) -> None:
        """Rerun an existing output folder from a later stage (e.g. from the
        Results tab), with the profile that produced it when that is known."""
        if self.is_running():
            QMessageBox.information(self, 'Busy', 'A run is already in progress.')
            return
        if profile_path is not None and Path(profile_path).exists() and (
                self.profile is None or Path(profile_path).resolve() != self.profile.path.resolve()):
            self.select_profile(Path(profile_path))
        self.output_edit.setText(str(output))
        self.review_align_check.setChecked(review_alignment)
        self.start(from_stage)

    def _reset_progress(self, from_stage: str) -> None:
        self.table.setRowCount(0)
        self._image_rows.clear()
        self._log_lines.clear()
        self.log.clear()
        self._progress_counts = {'grid_markers': 0, 'grid': 0}
        for key, bar in self.bars.items():
            bar.setRange(0, 1)
            skipped = (from_stage == 'grid' and key == 'detection') or (from_stage == 'contacts' and key != 'contacts')
            bar.setValue(1 if skipped else 0)
            bar.setFormat('reused' if skipped else '%v / %m')

    def _row(self, image: str) -> int:
        if image not in self._image_rows:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(image))
            self._image_rows[image] = r
        return self._image_rows[image]

    def _on_event(self, ev: dict) -> None:
        kind = ev.get('event')
        stage = ev.get('stage')
        if kind == 'stage' and ev.get('state') == 'start':
            n = ev.get('n')
            if stage == 'detection' and n:
                self.bars['detection'].setRange(0, n)
                self.bars['detection'].setValue(0)
            elif stage == 'grid_markers' and n:
                self._grid_n = n
                self.bars['grid'].setRange(0, 2 * n)
                self.bars['grid'].setValue(0)
                self.bars['grid'].setFormat('markers %v / %m')
            elif stage == 'grid':
                self.bars['grid'].setFormat('calibration %v / %m')
            elif stage == 'contacts':
                self.bars['contacts'].setRange(0, 0)  # busy until options/clusters report
            self.status_label.setText(f'{stage.replace("_", " ")}…')
        elif kind == 'stage' and ev.get('state') == 'end':
            if stage == 'contacts':
                self.bars['contacts'].setRange(0, 1)
                self.bars['contacts'].setValue(1)
        elif kind == 'image':
            i, n = ev.get('i', 0), ev.get('n', 0)
            if stage == 'detection':
                self.bars['detection'].setValue(i)
            elif stage in ('grid_markers', 'grid'):
                self._progress_counts[stage] = i
                self.bars['grid'].setValue(sum(self._progress_counts.values()))
            elif stage in ('contacts_options', 'contacts_search'):
                bar = self.bars['contacts']
                bar.setRange(0, n)
                bar.setValue(i)
                bar.setFormat(('options ' if stage == 'contacts_options' else 'search clusters ') + '%v / %m')
            if stage in IMAGE_COLUMNS:
                r = self._row(ev.get('image', '?'))
                status = ev.get('status', 'ok')
                item = QTableWidgetItem(ev.get('detail') or status)
                item.setBackground(STATUS_COLOR.get(status, QColor('white')))
                item.setToolTip(ev.get('detail') or '')
                self.table.setItem(r, IMAGE_COLUMNS[stage], item)
        elif kind == 'summary' and stage == 'contacts':
            self.status_label.setText(
                f"Contacts: {ev['placed']}/{ev['candidates']} flakes placed "
                f"({ev.get('jj', 0)} JJ, {ev['hall']} Hall, {ev['ring']} Ring; {ev.get('strategy', '')})")
        elif kind == 'run' and ev.get('state') == 'error':
            self.status_label.setText(f"<span style='color:#c62828'>Error: {ev.get('message')}</span>")

    def _on_text(self, line: str) -> None:
        self._append_log(line)

    @staticmethod
    def _is_alert(line: str) -> bool:
        low = line.lower()
        return any(k in low for k in ('alert', 'error', 'warning', 'traceback', 'stop'))

    def _append_log(self, line: str) -> None:
        self._log_lines.append(line)
        if not self.alerts_only.isChecked() or self._is_alert(line):
            self.log.appendPlainText(line)

    def _refilter_log(self) -> None:
        lines = [l for l in self._log_lines if not self.alerts_only.isChecked() or self._is_alert(l)]
        self.log.setPlainText('\n'.join(lines))
        self.log.moveCursor(QTextCursor.MoveOperation.End)

    def _on_finished(self, code: int, state: str) -> None:
        _, out = self._paths()
        msg = {'done': 'Finished', 'stopped': 'Stopped', 'killed': 'Killed', 'failed': f'Failed (exit {code})'}[state]
        timing = out / 'timing.json' if out else None
        if timing and timing.exists():
            t = json.loads(timing.read_text())
            parts = [f"{k.replace('_seconds', '').replace('_', ' ')} {t[k]:.0f}s"
                     for k in ('flake_detection_seconds', 'grid_preperation_seconds', 'contact_placement_seconds')
                     if k in t]
            msg += f" — {', '.join(parts)}; this run {t.get('total_seconds', 0):.0f}s"
        prev = self.status_label.text() if state == 'done' and self.status_label.text().startswith('Contacts') else ''
        self.status_label.setText(f"{msg}{'<br>' + prev if prev else ''}")
        self._update_buttons()
        if getattr(self, '_record', None) is not None:
            try:
                history.finish_record(self._record, code, state)
                self.history_changed.emit()
            except Exception as e:  # noqa: BLE001
                self._append_log(f'(run history not recorded: {e})')
            self._record = None
        if state == 'done' and out is not None:
            self.run_finished.emit(str(out))
        self.run_preflight()

    # --------------------------------------------------------------- output --

    def _working_cif(self) -> Path | None:
        _, out = self._paths()
        if out is None:
            return None
        cifs = list((out / 'cif_export_results').glob('*.cif')) if (out / 'cif_export_results').is_dir() else []
        return cifs[0] if len(cifs) == 1 else None

    def _open_cif(self) -> None:
        cif = self._working_cif()
        if cif is not None:
            os.startfile(str(cif))  # opens with the .cif file association (CleWin)

    def _open_output(self) -> None:
        _, out = self._paths()
        if out is not None and out.exists():
            os.startfile(str(out))

    def is_running(self) -> bool:
        return self.runner.is_running()
