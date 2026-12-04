"""
History tab: every run started from the GUI (services/history.py), newest
first. Open a run's folder in the Results tab, or select two runs and compare
their metrics side by side with the config values that differ between them.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .services import history

COLUMNS = ['Finished', 'Profile', 'State', 'From', 'Flakes chosen', 'Calibrated', 'Contacts placed',
           'Time (s)', 'Output folder']


def _cell(v) -> str:
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.1f}'
    return str(v)


def _table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    return t


class CompareDialog(QDialog):
    def __init__(self, parent, a: dict, b: dict):
        super().__init__(parent)
        self.setWindowTitle('Compare runs')
        self.resize(1000, 760)
        v = QVBoxLayout(self)
        v.addWidget(QLabel(f"<b>A</b> {history.label(a)}<br><b>B</b> {history.label(b)}"))
        split = QSplitter(Qt.Orientation.Vertical)

        self.metrics = _table(['Metric', 'A', 'B', 'B − A'])
        rows = history.compare_metrics(a, b)
        self.metrics.setRowCount(len(rows))
        for r, (lbl, va, vb) in enumerate(rows):
            delta = vb - va if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            for c, text in enumerate([lbl, _cell(va), _cell(vb),
                                      '' if not delta else f'{delta:+.1f}' if isinstance(delta, float)
                                      else f'{delta:+d}']):
                item = QTableWidgetItem(text)
                if c == 3 and delta and not lbl.endswith('(s)'):
                    item.setForeground(QColor('#2e7d32' if delta > 0 else '#c62828'))
                if va != vb and not lbl.endswith('(s)'):
                    f = item.font()
                    f.setBold(True)   # the counts that changed stand out
                    item.setFont(f)
                self.metrics.setItem(r, c, item)
        self.metrics.verticalHeader().setDefaultSectionSize(22)
        split.addWidget(self.metrics)

        diff = history.config_diff(a, b)
        box = QWidget()
        bv = QVBoxLayout(box)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.addWidget(QLabel(f"<b>{len(diff)} config value(s) differ</b>" if diff
                            else '<b>Same configuration in both runs</b>'))
        self.diff = _table(['File', 'Field', 'A', 'B'])
        self.diff.setRowCount(len(diff))
        for r, row in enumerate(diff):
            for c, val in enumerate(row):
                self.diff.setItem(r, c, QTableWidgetItem(val if isinstance(val, str) else repr(val)))
        bv.addWidget(self.diff)
        split.addWidget(box)
        split.setStretchFactor(0, 3)   # the metrics need the room; the diff is usually short
        split.setStretchFactor(1, 1)
        v.addWidget(split, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)


class HistoryTab(QWidget):
    open_requested = Signal(object)   # output folder to show in the Results tab

    def __init__(self, parent=None):
        super().__init__(parent)
        self.records: list[dict] = []
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.info = QLabel()
        top.addWidget(self.info, 1)
        refresh = QPushButton('Refresh')
        refresh.clicked.connect(self.refresh)
        top.addWidget(refresh)
        v.addLayout(top)

        self.table = _table(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.cellDoubleClicked.connect(lambda r, _c: self._open(r))
        v.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        buttons.addWidget(QLabel('Select one run to open it, or two to compare them (Ctrl+click).'), 1)
        self.open_btn = QPushButton('Open in Results')
        self.open_btn.clicked.connect(lambda: self._open(self._selected_rows()[0]))
        self.compare_btn = QPushButton('Compare…')
        self.compare_btn.clicked.connect(self.compare_selected)
        buttons.addWidget(self.open_btn)
        buttons.addWidget(self.compare_btn)
        v.addLayout(buttons)
        self.refresh()

    def refresh(self) -> None:
        self.records = history.load_history()
        self.info.setText(f"{len(self.records)} run(s) recorded in <code>{history.history_path()}</code>")
        self.table.setRowCount(len(self.records))
        for r, rec in enumerate(self.records):
            s = rec.get('summary') or {}
            t = rec.get('timing') or {}
            cells = [rec.get('finished_at', '?'), rec.get('profile', '?'), rec.get('state', '?'),
                     rec.get('from_stage', '?'),
                     _cell(s.get('flakes_detected_chosen')),
                     f"{_cell(s.get('images_ok_grid_prep'))} / {_cell(s.get('images_staged_for_grid_prep'))}",
                     f"{_cell(s.get('flakes_with_contacts'))} / {_cell(s.get('flakes_considered_for_contacts'))}",
                     _cell(t.get('total_seconds')), rec.get('output_folder', '')]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 2 and rec.get('state') != 'done':
                    item.setForeground(QColor('#c62828'))
                self.table.setItem(r, c, item)
        self._update_buttons()

    def _selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectedItems()})

    def _update_buttons(self) -> None:
        n = len(self._selected_rows())
        self.open_btn.setEnabled(n == 1)
        self.compare_btn.setEnabled(n == 2)

    def _open(self, row: int) -> None:
        self.open_requested.emit(Path(self.records[row]['output_folder']))

    def compare_selected(self) -> CompareDialog | None:
        rows = self._selected_rows()
        if len(rows) != 2:
            return None
        # older run = A, newer = B (the list is newest first)
        dlg = CompareDialog(self, self.records[rows[1]], self.records[rows[0]])
        dlg.show()
        return dlg
