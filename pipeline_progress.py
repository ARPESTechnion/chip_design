"""
Machine-readable progress events and a cooperative stop request, for a front
end (the GUI) that runs the pipeline as a subprocess.

Both are OFF unless the caller opts in through environment variables, so a
plain headless run (`python all_code.py ...`) prints and behaves exactly as
before:

  FLAKEFORGE_PROGRESS=1        emit() prints one line per event:
                               @@PROGRESS {"event": "...", ...}
  FLAKEFORGE_STOP_FILE=<path>  check_stop() raises PipelineStopped once that
                               file exists (the GUI creates it to ask for a
                               clean stop between images).

Events (all carry "event"):
  run    state=start|done|stopped|error  (from_stage, output, message)
  stage  stage=detection|grid_markers|grid|contacts, state=start|end, n, seconds
  image  stage=..., i (1-based), n, image, status=ok|none|alert, detail
  summary stage=..., free-form counts (e.g. placed, hall, ring)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PREFIX = '@@PROGRESS '


class PipelineStopped(Exception):
    """Raised by check_stop() when the front end asked the run to stop."""


def enabled() -> bool:
    return os.environ.get('FLAKEFORGE_PROGRESS') == '1'


def emit(event: str, **fields) -> None:
    if not enabled():
        return
    line = PREFIX + json.dumps({'event': event, **fields}, default=str)
    print(line, flush=True)
    sys.stdout.flush()


def stop_file() -> Path | None:
    p = os.environ.get('FLAKEFORGE_STOP_FILE')
    return Path(p) if p else None


def check_stop() -> None:
    p = stop_file()
    if p is not None and p.exists():
        raise PipelineStopped(f"stop requested ({p})")


def split_line(line: str) -> tuple[str, dict | None]:
    """The front end's side: (ordinary text, progress event or None).

    The marker is looked for anywhere in the line, not only at its start:
    output that ends without a newline (e.g. from the MATLAB engine) can run
    straight into the next event line."""
    k = line.find(PREFIX)
    if k < 0:
        return line, None
    try:
        data = json.loads(line[k + len(PREFIX):])
    except json.JSONDecodeError:
        return line, None
    if not (isinstance(data, dict) and 'event' in data):
        return line, None
    return line[:k], data


def parse_line(line: str) -> dict | None:
    """Just the progress event in `line`, or None (see split_line)."""
    return split_line(line)[1]
