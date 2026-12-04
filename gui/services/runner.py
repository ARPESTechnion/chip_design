"""
Runs all_code.py as a subprocess and turns its output into Qt signals.

- cwd = repo root (the pipeline resolves config paths against the cwd);
- FLAKEFORGE_PROGRESS=1 so it prints @@PROGRESS event lines;
- FLAKEFORGE_STOP_FILE=<output>/.stop: stop() creates it and the pipeline
  exits cleanly at the next image (MATLAB's engine then quits normally);
  if it hasn't exited after STOP_GRACE_MS, the whole process tree is killed.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from pipeline_progress import split_line

from .profiles import REPO

STOP_GRACE_MS = 60_000
EXIT_STOPPED = 3


@dataclass
class RunRequest:
    profile_path: Path
    input_folder: Path | None
    output_folder: Path
    from_stage: str = 'detection'
    no_contacts: bool = False
    review_flakes: bool = False
    review_alignment: bool = False
    python: str = sys.executable
    extra_args: list[str] = field(default_factory=list)

    def args(self) -> list[str]:
        a = ['-u', str(REPO / 'all_code.py'), '--config', str(self.profile_path),
             '--output', str(self.output_folder), '--from-stage', self.from_stage]
        if self.input_folder is not None:
            a += ['--input_folder', str(self.input_folder)]
        if self.no_contacts:
            a.append('--no-contacts')
        if self.review_flakes or self.review_alignment:
            a.append('--interactive')
        if self.review_flakes:
            a.append('--detection_interactive')
        if self.review_alignment:
            a.append('--grid_interactive')
        return a + self.extra_args

    def command_line(self) -> str:
        return subprocess.list2cmdline([self.python, *self.args()])


class PipelineRunner(QObject):
    event = Signal(dict)          # one @@PROGRESS event
    text = Signal(str)            # one line of ordinary output
    finished = Signal(int, str)   # exit code, 'done' | 'stopped' | 'failed' | 'killed'
    started = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc: QProcess | None = None
        self.request: RunRequest | None = None
        self._buffer = ''
        self._stop_requested = False
        self._killed = False
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._kill_tree)

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.ProcessState.NotRunning

    def stop_file(self) -> Path | None:
        return self.request.output_folder / '.stop' if self.request else None

    def start(self, request: RunRequest) -> None:
        if self.is_running():
            raise RuntimeError('a run is already in progress')
        self.request = request
        self._buffer = ''
        self._stop_requested = self._killed = False
        request.output_folder.mkdir(parents=True, exist_ok=True)
        self.stop_file().unlink(missing_ok=True)

        env = QProcessEnvironment.systemEnvironment()
        env.insert('FLAKEFORGE_PROGRESS', '1')
        env.insert('FLAKEFORGE_STOP_FILE', str(self.stop_file()))
        env.insert('PYTHONUNBUFFERED', '1')
        env.insert('PYTHONIOENCODING', 'utf-8')

        p = QProcess(self)
        p.setProgram(request.python)
        p.setArguments(request.args())
        p.setWorkingDirectory(str(REPO))
        p.setProcessEnvironment(env)
        p.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        p.readyReadStandardOutput.connect(self._read)
        p.finished.connect(self._finished)
        p.errorOccurred.connect(self._error)
        self.proc = p
        p.start()
        self.started.emit()

    def stop(self) -> None:
        """Ask for a clean stop at the next image; kill after a grace period."""
        if not self.is_running() or self._stop_requested:
            return
        self._stop_requested = True
        self.stop_file().touch()
        self.text.emit('--- Stop requested: finishing the current image ---')
        self._kill_timer.start(STOP_GRACE_MS)

    def kill(self) -> None:
        self._kill_tree()

    def _kill_tree(self) -> None:
        if not self.is_running():
            return
        self._killed = True
        pid = self.proc.processId()
        self.text.emit(f'--- Killing the pipeline process tree (pid {pid}) ---')
        if sys.platform == 'win32':
            subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        else:
            self.proc.kill()

    def _read(self) -> None:
        data = bytes(self.proc.readAllStandardOutput()).decode('utf-8', errors='replace')
        self._buffer += data.replace('\r\n', '\n')
        *lines, self._buffer = self._buffer.split('\n')
        for line in lines:
            self._handle_line(line)

    def _handle_line(self, line: str) -> None:
        text, ev = split_line(line)
        if text.strip() or ev is None:
            self.text.emit(text)
        if ev is not None:
            self.event.emit(ev)

    def _finished(self, code: int, _status) -> None:
        if self._buffer:
            self._handle_line(self._buffer)
            self._buffer = ''
        self._kill_timer.stop()
        if self.stop_file() is not None:
            self.stop_file().unlink(missing_ok=True)
        if self._killed:
            state = 'killed'
        elif code == EXIT_STOPPED:
            state = 'stopped'
        elif code == 0:
            state = 'done'
        else:
            state = 'failed'
        self.finished.emit(code, state)

    def _error(self, err) -> None:
        if err == QProcess.ProcessError.FailedToStart:
            self.text.emit(f'--- Could not start {self.request.python}: {self.proc.errorString()} ---')
            self.finished.emit(-1, 'failed')
