"""
config_io.merge_save keeps everything but the changed values, and
pipeline_progress round-trips its events.

    venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pipeline_progress  # noqa: E402
from config_io import apply_changes, flatten, merge_save  # noqa: E402
from contact_placement.config import ContactPlacementConfig  # noqa: E402
from flake_detection.config import DetectionConfig  # noqa: E402
from grid_preperation.config import CifExportConfig  # noqa: E402

STAGE_CONFIGS = [
    (REPO / 'contact_placement' / 'config' / 'TS34001.json', ContactPlacementConfig),
    (REPO / 'flake_detection' / 'config' / 'TS34001.json', DetectionConfig),
    (REPO / 'grid_preperation' / 'config' / 'TS34001.json', CifExportConfig),
]


class TestMergeSave(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _copy(self, src: Path) -> Path:
        dst = self.tmp / src.name
        shutil.copyfile(src, dst)
        return dst

    def test_no_changes_is_byte_identical(self):
        for src, _ in STAGE_CONFIGS:
            with self.subTest(src=src.parent.parent.name):
                dst = self._copy(src)
                merge_save(dst, {})
                self.assertEqual(dst.read_bytes(), src.read_bytes())

    def test_only_changed_values_differ(self):
        src = REPO / 'contact_placement' / 'config' / 'TS34001.json'
        dst = self._copy(src)
        merge_save(dst, {'search.strategy': 'search', 'hall.voltage_width': 1.25},
                   validate=ContactPlacementConfig.load)
        old_lines = src.read_bytes().splitlines()
        new_lines = dst.read_bytes().splitlines()
        self.assertEqual(len(old_lines), len(new_lines))
        changed = [(a, b) for a, b in zip(old_lines, new_lines) if a != b]
        self.assertEqual(len(changed), 2)
        cfg = ContactPlacementConfig.load(dst)
        self.assertEqual(cfg.search.strategy, 'search')
        self.assertEqual(cfg.hall.voltage_width, 1.25)
        # comments survive
        self.assertIn('_comment_strategy', json.loads(dst.read_text())['search'])

    def test_every_field_round_trips(self):
        """Writing each config's current values back changes nothing it loads to."""
        for src, cls in STAGE_CONFIGS:
            with self.subTest(src=src.parent.parent.name):
                dst = self._copy(src)
                values = flatten(json.loads(src.read_text()))
                merge_save(dst, values, validate=cls.load)
                self.assertEqual(flatten(json.loads(dst.read_text())), values)

    def test_new_keys_are_added(self):
        text = '{\n  "_comment": "x",\n  "a": 1,\n  "sub": {\n    "b": 2\n  },\n  "empty": {}\n}\n'
        out = apply_changes(text, {'sub.c': 3, 'empty.d': [1, 2], 'new.e': 'f', 'a': 5})
        self.assertEqual(json.loads(out), {'_comment': 'x', 'a': 5, 'sub': {'b': 2, 'c': 3},
                                           'empty': {'d': [1, 2]}, 'new': {'e': 'f'}})
        self.assertIn('    "c": 3', out)  # sibling indentation

    def test_crlf_kept(self):
        dst = self.tmp / 'c.json'
        dst.write_bytes(b'{\r\n  "a": 1,\r\n  "b": 2\r\n}\r\n')
        merge_save(dst, {'b': 3, 'c': 4})
        raw = dst.read_bytes()
        self.assertNotIn(b'\n', raw.replace(b'\r\n', b''))
        self.assertEqual(json.loads(raw), {'a': 1, 'b': 3, 'c': 4})

    def test_invalid_result_is_not_written(self):
        src = REPO / 'contact_placement' / 'config' / 'TS34001.json'
        dst = self._copy(src)
        with self.assertRaises(Exception):
            merge_save(dst, {'not_a_field': 1}, validate=ContactPlacementConfig.load)
        self.assertEqual(dst.read_bytes(), src.read_bytes())


class TestProgress(unittest.TestCase):
    def test_disabled_by_default(self):
        os.environ.pop('FLAKEFORGE_PROGRESS', None)
        buf = StringIO()
        with redirect_stdout(buf):
            pipeline_progress.emit('image', stage='detection', i=1, n=2)
        self.assertEqual(buf.getvalue(), '')

    def test_round_trip(self):
        os.environ['FLAKEFORGE_PROGRESS'] = '1'
        try:
            buf = StringIO()
            with redirect_stdout(buf):
                pipeline_progress.emit('image', stage='grid', i=3, n=9, image='AB.png', status='alert',
                                       detail='calibration: x')
            line = buf.getvalue().strip()
            ev = pipeline_progress.parse_line(line)
            self.assertEqual(ev, {'event': 'image', 'stage': 'grid', 'i': 3, 'n': 9, 'image': 'AB.png',
                                  'status': 'alert', 'detail': 'calibration: x'})
            self.assertIsNone(pipeline_progress.parse_line('  AB.png: 3 polygon(s)'))
            # output without a trailing newline can run into an event line
            text, ev2 = pipeline_progress.split_line(' ' + line)
            self.assertEqual((text, ev2), (' ', ev))
        finally:
            os.environ.pop('FLAKEFORGE_PROGRESS', None)

    def test_stop_file(self):
        stop = Path(tempfile.mkdtemp()) / '.stop'
        os.environ['FLAKEFORGE_STOP_FILE'] = str(stop)
        try:
            pipeline_progress.check_stop()  # no file: nothing happens
            stop.touch()
            with self.assertRaises(pipeline_progress.PipelineStopped):
                pipeline_progress.check_stop()
        finally:
            os.environ.pop('FLAKEFORGE_STOP_FILE', None)
            shutil.rmtree(stop.parent)


if __name__ == '__main__':
    unittest.main()
