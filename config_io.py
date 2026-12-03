"""
Comment-preserving saves for the pipeline's JSON config files.

The stage configs (flake_detection/, grid_preperation/, contact_placement/,
config/) are hand-edited JSON that carry "_comment*" / "_readme" keys and a
deliberate layout. Each config class's own save() rewrites the whole file
from the dataclass (json.dump(asdict(...))) and loses all of that, so the GUI
must never use it on a user's file.

merge_save(path, changes) instead patches the original TEXT: each changed
value is replaced in place (everything else, comments, key order, spacing,
stays byte-for-byte), and a key the file doesn't have yet is added at the end
of its object. The result must still parse, or nothing is written.

Keys are dotted paths into nested objects, e.g. "search.strategy",
"hall.voltage_width", "hsv_range.h_min".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class _Obj:
    """A JSON object's location in the text, with its members' value spans."""
    start: int                       # index of '{'
    end: int                         # index of the matching '}'
    members: dict[str, tuple[int, int]] = field(default_factory=dict)   # key -> (value start, value end)
    children: dict[str, '_Obj'] = field(default_factory=dict)           # key -> nested object
    last_member_end: int | None = None


class _Scanner:
    def __init__(self, text: str):
        self.t = text
        self.i = 0

    def ws(self) -> None:
        t = self.t
        while self.i < len(t) and t[self.i] in ' \t\r\n':
            self.i += 1

    def string(self) -> str:
        t = self.t
        assert t[self.i] == '"', f"expected string at {self.i}"
        j = self.i + 1
        while True:
            c = t[j]
            if c == '\\':
                j += 2
                continue
            if c == '"':
                break
            j += 1
        s = json.loads(t[self.i:j + 1])
        self.i = j + 1
        return s

    def value(self) -> _Obj | None:
        """Skip one value; returns its _Obj if it is an object."""
        self.ws()
        c = self.t[self.i]
        if c == '{':
            return self.obj()
        if c == '[':
            self.i += 1
            self.ws()
            if self.t[self.i] == ']':
                self.i += 1
                return None
            while True:
                self.value()
                self.ws()
                if self.t[self.i] == ',':
                    self.i += 1
                    continue
                assert self.t[self.i] == ']', f"expected ] at {self.i}"
                self.i += 1
                return None
        if c == '"':
            self.string()
            return None
        j = self.i
        while j < len(self.t) and self.t[j] not in ',}] \t\r\n':
            j += 1
        self.i = j
        return None

    def obj(self) -> _Obj:
        o = _Obj(start=self.i, end=-1)
        self.i += 1
        self.ws()
        if self.t[self.i] == '}':
            o.end = self.i
            self.i += 1
            return o
        while True:
            self.ws()
            key = self.string()
            self.ws()
            assert self.t[self.i] == ':', f"expected : at {self.i}"
            self.i += 1
            self.ws()
            vstart = self.i
            child = self.value()
            o.members[key] = (vstart, self.i)
            o.last_member_end = self.i
            if child is not None:
                o.children[key] = child
            self.ws()
            if self.t[self.i] == ',':
                self.i += 1
                continue
            assert self.t[self.i] == '}', f"expected }} at {self.i}"
            o.end = self.i
            self.i += 1
            return o


def _scan(text: str) -> _Obj:
    sc = _Scanner(text)
    sc.ws()
    return sc.obj()


def _dump(value: Any) -> str:
    return json.dumps(value)


def _indent_of_member(text: str, value_start: int) -> str:
    line_start = text.rfind('\n', 0, value_start) + 1
    line = text[line_start:value_start]
    return line[:len(line) - len(line.lstrip())]


def _insert_member(text: str, o: _Obj, key: str, value: Any) -> str:
    """Add "key": value as the last member of object `o`, indented like its siblings."""
    if o.last_member_end is None:  # empty object
        outer = _indent_of_member(text, o.start)
        insert = '\n' + f'{outer}  "{key}": {_dump(value)}' + '\n' + outer
        return text[:o.start + 1] + insert + text[o.end:]
    last_value_start = max(span[0] for span in o.members.values())
    indent = _indent_of_member(text, last_value_start)
    pos = o.last_member_end
    return text[:pos] + ',\n' + f'{indent}"{key}": {_dump(value)}' + text[pos:]


def _apply_one(text: str, parts: list[str], value: Any) -> str:
    o = _scan(text)
    for depth, p in enumerate(parts[:-1]):
        if p not in o.children:
            if p in o.members:
                raise ValueError(f"{'.'.join(parts[:depth + 1])} is not an object in this file")
            nested = value
            for q in reversed(parts[depth + 1:]):
                nested = {q: nested}
            return _insert_member(text, o, p, nested)
        o = o.children[p]
    key = parts[-1]
    if key in o.members:
        if isinstance(value, dict) and key in o.children:
            # Patch an object member by member, keeping its own comments.
            for k, v in value.items():
                text = _apply_one(text, parts + [k], v)
            return text
        s, e = o.members[key]
        return text[:s] + _dump(value) + text[e:]
    return _insert_member(text, o, key, value)


def apply_changes(text: str, changes: dict[str, Any]) -> str:
    """The text with every dotted-key change applied (see module docstring).
    Rescans between changes -- simple, and config files are small."""
    for dotted, value in changes.items():
        text = _apply_one(text, dotted.split('.'), value)
    return text


def merge_save(path: str | Path, changes: dict[str, Any], validate=None) -> None:
    """Apply `changes` to the JSON file at `path` in place (see module
    docstring). `validate`, if given (e.g. a config class's load), is called
    on a temporary copy of the new text before the real file is replaced;
    any exception it raises aborts the save."""
    path = Path(path)
    with open(path, encoding='utf-8', newline='') as f:
        raw = f.read()
    crlf = '\r\n' in raw  # keep the file's own line endings
    new_text = apply_changes(raw.replace('\r\n', '\n'), changes)
    if crlf:
        new_text = new_text.replace('\n', '\r\n')
    json.loads(new_text)  # must still be valid JSON
    if validate is not None:
        tmp = path.with_name(path.name + '.tmp')
        with open(tmp, 'w', encoding='utf-8', newline='') as f:
            f.write(new_text)
        try:
            validate(tmp)
        finally:
            tmp.unlink(missing_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(new_text)


def flatten(data: dict, prefix: str = '') -> dict[str, Any]:
    """Dotted-key view of a parsed config, skipping "_" comment keys --
    handy for diffing a dataclass (asdict) against what a file holds."""
    out: dict[str, Any] = {}
    for k, v in data.items():
        if k.startswith('_'):
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + '.'))
        else:
            out[key] = v
    return out
