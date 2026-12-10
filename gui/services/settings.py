"""The GUI's remembered state (last profile, folders, last image...).

One place to open it, so tests can use their own store: set
FLAKEFORGE_GUI_SETTINGS to another name (gui/tests do) and the real GUI's
remembered profile and folders are never touched by a test run."""

from __future__ import annotations

import os

from PySide6.QtCore import QSettings


def gui_settings() -> QSettings:
    return QSettings('FlakeForge', os.environ.get('FLAKEFORGE_GUI_SETTINGS', 'GUI'))
