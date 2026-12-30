# node_editor/project_paths.py
"""
File paths inside a project file.

A project must keep working when the folder that holds it (and its photos)
is moved or copied to another place or drive. So the .xlsx stores every path
RELATIVE to the folder of the project file; only a path on another drive,
which has no relative form, stays absolute.

Saving / loading (project_io.py) does this for every node, so a node may
simply keep absolute paths in its params:

    save:  params, marks = relativize(params, project_folder)
    load:  params = resolve(params, marks, project_folder)

`marks` tells which strings were converted. It is stored in the node's params
under MARK_KEY, and only those strings are made absolute again. A relative
path that a node wrote itself has no mark and is left to the node.
String arrays of the Data sheet: relativize_array / resolve_array, used by
project_data.py.

Finding and replacing paths that no longer exist (missing_paths_ui.py):

    refs = collect(nodes, data, base)     every path the nodes hold
    check(refs)                           sets ref.exists
    plan = plan_replace(refs, old, new)   what a replacement would give
    apply_plan(nodes, data, plan, base)   -> new nodes, new data
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

MARK_KEY = "$relative_paths"

_ABS = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\/]+[\\/][^\\/]+)")


def is_absolute(text) -> bool:
    """'D:\\x', 'D:/x' or '\\\\server\\share\\x' (on other systems also '/x')."""
    return isinstance(text, str) and (bool(_ABS.match(text)) or (os.name != "nt" and text.startswith("/")))


# ── one path ──────────────────────────────────────────────────────────────────

def _forward(path: str) -> bool:
    return "/" in path and "\\" not in path


@lru_cache(maxsize=4096)
def _real_drive(drive: str) -> str:
    """A mapped / substituted drive under its real name (the project path is
    resolved, so 'Z:' may have to be compared with '\\\\server\\share')."""
    try:
        return os.path.realpath(drive + os.sep)
    except OSError:
        return drive + os.sep


@lru_cache(maxsize=4096)
def _rel_folder(folder: str, base: str) -> str | None:
    try:
        return os.path.relpath(folder, base)
    except ValueError:                                     # another drive
        pass
    drive, rest = os.path.splitdrive(folder)
    real = _real_drive(drive)
    if os.path.normcase(real).rstrip("\\/") == os.path.normcase(drive):
        return None
    try:
        return os.path.relpath(os.path.join(real, rest.lstrip("\\/")), base)
    except ValueError:
        return None


def holds(folder: str, path: str) -> bool:
    """True if `folder` is `path` or one of its parents."""
    a = os.path.normcase(os.path.normpath(folder)).rstrip("\\/")
    b = os.path.normcase(os.path.normpath(path)).rstrip("\\/")
    return a == b or b.startswith(a + os.sep)


def to_relative(path: str, base: str) -> str | None:
    """`path` relative to `base`, or None when it has no relative form
    (another drive). Keeps '/' separators and a final separator."""
    base = str(base)
    tail = path[-1] if path[-1:] in ("\\", "/") else ""
    body = path.rstrip("\\/")
    if len(body) < 3:                                      # the root of a drive
        body = body + os.sep
    if holds(body, base):
        # The project folder or a parent of it: '.', '..' ... -- never by
        # name, the name may change when the folder is moved.
        rel = _rel_folder(body, base)
    else:
        folder, name = os.path.split(body)                 # one relpath per folder: thousands of files share it
        rel = _rel_folder(folder, base)
        if rel is not None:
            rel = name if rel == "." else os.path.join(rel, name)
    if rel is None:
        return None
    if _forward(path):
        rel = rel.replace("\\", "/")
        if "/" not in rel and not tail:
            rel = "./" + rel
    rel += tail
    back = os.path.normcase(os.path.normpath(to_absolute(rel, base)))
    drive = os.path.splitdrive(body)[0]
    same = os.path.normcase(os.path.normpath(body))
    if back != same and os.path.normcase(_real_drive(drive)).rstrip("\\/") == os.path.normcase(drive):
        return None                                        # cannot be given back exactly: keep it absolute
    return rel


def to_absolute(path: str, base: str) -> str:
    """The absolute form of a path relative to `base`. Text work only, no
    disk access."""
    if is_absolute(path):
        return path
    tail = path[-1] if len(path) > 1 and path[-1] in "\\/" else ""
    out = os.path.normpath(os.path.join(str(base), path))
    if tail and not out.endswith(("\\", "/")):
        out += tail
    return out.replace("\\", "/") if _forward(path) else out


# ── params: relative in the file, absolute in the program ─────────────────────

def _lines(text: str, fn, which=None) -> tuple[str, list[int]]:
    """fn on the lines of a text (all, or the given line numbers); returns
    the new text and the numbers of the changed lines."""
    lines, changed = text.split("\n"), []
    for i, line in enumerate(lines):
        if which is not None and i not in which:
            continue
        core = line[:-1] if line.endswith("\r") else line
        new = fn(core) if core.strip() else None
        if new is not None and new != core:
            lines[i] = new + line[len(core):]
            changed.append(i)
    return "\n".join(lines), changed


def relativize(value, base: str):
    """(value with relative paths, marks). `marks` is None if nothing was
    converted, else a tree shaped like the value: True at a converted
    string ({"lines": [...]} if only some of its lines are paths), a dict
    {key: marks} for a dict, {index or "*": marks} for a list ("*" = every
    item alike). The given value is not changed."""
    if isinstance(value, str):
        if "\n" not in value:
            rel = to_relative(value, base) if is_absolute(value) else None
            return (value, None) if rel is None else (rel, True)
        if not any(is_absolute(ln) for ln in value.split("\n")):
            return value, None
        text, changed = _lines(value, lambda s: to_relative(s, base) if is_absolute(s) else None)
        if not changed:
            return value, None
        pure = all(is_absolute(ln) for ln in value.split("\n") if ln.strip())
        return text, True if pure else {"lines": changed}
    if isinstance(value, dict):
        out, marks = {}, {}
        for k, v in value.items():
            out[k], m = relativize(v, base)
            if m is not None:
                marks[str(k)] = m
        return (out, marks) if marks else (value, None)
    if isinstance(value, (list, tuple)):
        out, each = [], []
        for v in value:
            new, m = relativize(v, base)
            out.append(new)
            each.append(m)
        if all(m is None for m in each):
            return value, None
        if all(m == each[0] for m in each):
            return out, {"*": each[0]}
        return out, {str(i): m for i, m in enumerate(each) if m is not None}
    return value, None


def resolve(value, marks, base: str):
    """Undo relativize(): the marked strings become absolute paths under
    `base` (the folder the project is in now). Tolerates a file edited by
    hand: marks that no longer fit are ignored."""
    if not marks:
        return value
    if isinstance(value, str):
        which = marks.get("lines") if isinstance(marks, dict) else None
        if marks is not True and which is None:
            return value
        return _lines(value, lambda s: to_absolute(s, base), which)[0]
    if not isinstance(marks, dict):
        return value
    if isinstance(value, dict):
        return {k: resolve(v, marks.get(str(k)), base) for k, v in value.items()}
    if isinstance(value, list):
        every = marks.get("*")
        return [resolve(v, every if every is not None else marks.get(str(i)), base) for i, v in enumerate(value)]
    return value


def params_to_file(params: dict, base: str) -> dict:
    """A node's params as written to the project file."""
    new, marks = relativize(params, base)
    return {**new, MARK_KEY: marks} if marks else params


def params_from_file(params: dict, base: str) -> dict:
    """A node's params as read from the project file, paths made absolute."""
    if not isinstance(params, dict) or MARK_KEY not in params:
        return params
    marks = params[MARK_KEY]
    return resolve({k: v for k, v in params.items() if k != MARK_KEY}, marks, base)


def relativize_array(arr: np.ndarray, base: str) -> np.ndarray | None:
    """A string array whose items are paths with relative paths, or None if
    it holds no path to convert or also other text."""
    if arr.dtype.kind != "U" or not arr.size:
        return None
    items = [str(s) for s in arr.ravel()]
    if not all(is_absolute(s) for s in items if s):
        return None
    new = [(to_relative(s, base) or s) if s else s for s in items]
    return None if new == items else np.array(new, dtype=str).reshape(arr.shape)


def resolve_array(arr: np.ndarray, base: str) -> np.ndarray:
    if arr.dtype.kind != "U" or not arr.size:
        return arr
    return np.array([to_absolute(str(s), base) if str(s) else "" for s in arr.ravel()], dtype=str).reshape(arr.shape)


# ── finding the paths of a project ────────────────────────────────────────────

# Names of params that hold paths (needed only to recognize RELATIVE paths;
# an absolute path is recognized by itself).
_PATH_NAME = re.compile(r"(?i)(files?|folders?|paths?|photos|csv|dir)$")
_EXTENSION = re.compile(r"\.[A-Za-z0-9]{2,5}$")
# Files a node writes: they need not exist yet, only their folder must.
_OUTPUT_NAME = re.compile(r"(?i)(result_file|fixed_file|save_path)$|^(output|copy_frames)\b")
_RECENT = "_recent_dirs"                                   # folders of file dialogs: replaced, never "missing"
_FRAME = "::frame="                                        # one frame of a video: 'video.mp4::frame=12'


@dataclass
class PathRef:
    """One path held by a node."""
    node_id: str
    node_name: str
    key: tuple                  # place in the params, or ("$data", data key, array name, index)
    line: int                   # line number in a text with several lines
    text: str                   # as stored
    path: str                   # absolute
    kind: str                   # "input" | "output" | "dialog"
    exists: bool | None = None

    @property
    def where(self) -> str:
        """The setting the path belongs to, without list positions."""
        names = [str(k) for k in self.key if not isinstance(k, int)]
        return "stored data: " + names[-1] if names[:1] == ["$data"] else ".".join(names)


def _walk(value, key=()):
    if isinstance(value, str):
        yield key, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _walk(v, key + (k,))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _walk(v, key + (i,))


def _is_relative_path(name: str, text: str) -> bool:
    return bool(_PATH_NAME.search(name)) and ("\\" in text or "/" in text or bool(_EXTENSION.search(text)))


def _data_keys(value):
    if isinstance(value, dict):
        if "$data" in value:
            yield str(value["$data"]), set(value.get("rel") or ())
        else:
            for v in value.values():
                yield from _data_keys(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _data_keys(v)


def collect(nodes: list[dict], data: dict[str, str] | None, base: str | None) -> list[PathRef]:
    """Every path in the params of the (serialized) nodes and in the string
    arrays of their stored data."""
    from node_editor import project_data
    refs: list[PathRef] = []
    for n in nodes:
        nid = str(n.get("node_id", ""))
        title = str(n.get("node_name") or n.get("node_type") or nid)
        params = n.get("params") or {}
        for key, text in _walk(params):
            names = [str(k) for k in key if not isinstance(k, int)]
            name = names[-1] if names else ""
            if name.startswith("$"):
                continue
            dotted = ".".join(names)
            kind = ("dialog" if names[:1] == [_RECENT] else "output" if _OUTPUT_NAME.search(dotted) else "input")
            for i, line in enumerate(text.split("\n")):
                line = line.strip()
                if is_absolute(line):
                    refs.append(PathRef(nid, title, key, i, line, os.path.normpath(line), kind))
                elif line and base and (kind == "dialog" or _is_relative_path(name, line)):
                    refs.append(PathRef(nid, title, key, i, line, os.path.normpath(os.path.join(base, line)), kind))
        for dkey, rel in _data_keys(params):
            for aname, arr in project_data.string_arrays((data or {}).get(dkey)).items():
                for i, s in enumerate(arr.ravel()):
                    s = str(s)
                    if is_absolute(s):
                        p = os.path.normpath(s)
                    elif s and base and (aname in rel or _is_relative_path(aname, s)):
                        p = os.path.normpath(os.path.join(base, s))
                    else:
                        continue
                    refs.append(PathRef(nid, title, ("$data", dkey, aname, i), 0, s, p, "input"))
    return refs


class ExistCheck:
    """os.path.exists for thousands of files: every folder is listed once."""

    def __init__(self):
        self._folders: dict[str, set | None] = {}
        self._closed: dict[str, bool] = {}

    def _names(self, folder: str) -> set | None:
        key = os.path.normcase(folder)
        if key not in self._folders:
            parent = os.path.dirname(folder)
            # A folder in a missing folder: no need to ask the disk again.
            if parent != folder and self._names(parent) is None and not os.path.isdir(folder):
                self._folders[key] = None
            else:
                try:
                    self._folders[key] = {os.path.normcase(e) for e in os.listdir(folder)}
                except OSError:
                    self._folders[key] = None
        return self._folders[key]

    def exists(self, path: str) -> bool:
        path = path.split(_FRAME)[0].rstrip("\\/")
        folder, name = os.path.split(path)
        if not name or len(path) < 3:
            return os.path.isdir(path + os.sep)
        if re.search(r"[*?%{]", name):                     # a pattern: its folder counts
            return self._names(folder) is not None
        names = self._names(folder)
        if names is None:
            # Missing, or a folder that exists but may not be listed (asked once).
            key = os.path.normcase(folder)
            if key not in self._closed:
                self._closed[key] = os.path.isdir(folder)
            return self._closed[key] and os.path.exists(path)
        return os.path.normcase(name) in names

    def ok(self, path: str, kind: str) -> bool:
        return self.exists(path) or (kind == "output" and self.exists(os.path.dirname(path)))


def check(refs: list[PathRef], checker: ExistCheck | None = None) -> None:
    checker = checker or ExistCheck()
    for r in refs:
        r.exists = checker.ok(r.path, r.kind)


def missing(refs: list[PathRef]) -> list[PathRef]:
    """The paths to tell the user about (checked refs)."""
    return [r for r in refs if r.exists is False and r.kind != "dialog"]


def missing_summary(nodes: list[dict], base: str) -> str | None:
    """One line for the load report, or None. The stored arrays and network
    paths are left out (reading them could take long)."""
    refs = [r for r in collect(nodes, None, base) if not r.path.startswith("\\\\")]
    check(refs)
    miss = missing(refs)
    if not miss:
        return None
    n = len({os.path.normcase(r.path) for r in miss})
    folder, _k = Counter(os.path.dirname(r.path) for r in miss).most_common(1)[0]
    return (f"{n} file(s) or folder(s) used by the nodes were not found, e.g. in {folder}. "
            f"To list and replace them: File > Find Missing Files...")


def other_drive_summary(nodes: list[dict], base: str) -> str | None:
    """One line for the save log: the paths that must stay absolute, or None."""
    paths = {os.path.normcase(r.path): r.path for r in collect(nodes, None, base)
             if r.kind != "dialog" and to_relative(r.path, base) is None}
    if not paths:
        return None
    drives = ", ".join(sorted({os.path.splitdrive(p)[0] for p in paths.values()}))
    return (f"{len(paths)} path(s) on another drive ({drives}) were stored as absolute paths. To replace them: "
            f"File > Find Missing Files..., show 'paths on another drive'.")


# ── replacing ─────────────────────────────────────────────────────────────────

def clean_folder(text: str, base: str | None = None) -> str:
    """A folder typed by the user: quotes and spaces removed, normalized; a
    relative one is taken from `base`."""
    text = str(text).strip().strip('"').strip()
    if not text:
        return ""
    if re.fullmatch(r"[A-Za-z]:", text):
        text += os.sep
    if not is_absolute(text) and base:
        text = os.path.join(base, text)
    return os.path.normpath(text)


def swap(path: str, old: str, new: str) -> str | None:
    """`path` with the folder `old` at its start replaced by `new`; None if
    it is not in `old`. Whole folder names only, upper / lower case alike."""
    head = old.rstrip("\\/")
    if os.path.normcase(path).rstrip("\\/") == os.path.normcase(head):
        return new
    if not os.path.normcase(path).startswith(os.path.normcase(head) + os.sep):
        return None
    return os.path.join(new, path[len(head) + 1:])


@dataclass
class Change:
    ref: PathRef
    new_path: str
    exists: bool                # the new path exists


def plan_replace(refs: list[PathRef], old: str, new: str, checker: ExistCheck | None = None) -> list[Change]:
    """What replacing the folder `old` by `new` gives; nothing is changed."""
    checker = checker or ExistCheck()
    out = []
    for r in refs:
        p = swap(r.path, old, new)
        if p is not None and p != r.path:
            out.append(Change(r, p, checker.ok(p, r.kind)))
    return out


def _tree(changes):
    """{first key: ...} so that every container is copied only once."""
    root: dict = {}
    for key, line, text in changes:
        d = root
        for k in key:
            d = d.setdefault(k, {})
        d[("line", line)] = text
    return root


def _put(value, tree: dict):
    if isinstance(value, str):
        lines = value.split("\n")
        for (_t, i), text in tree.items():
            lines[i] = text + ("\r" if lines[i].endswith("\r") else "")
        return "\n".join(lines)
    out = dict(value) if isinstance(value, dict) else list(value)
    for k, sub in tree.items():
        out[k] = _put(out[k], sub)
    return out


def apply_plan(nodes: list[dict], data: dict[str, str] | None, plan: list[Change],
               base: str | None) -> tuple[list[dict], dict[str, str]]:
    """(nodes, data) with the planned changes; the given ones stay as they
    are. A path stored relative is stored relative again if possible."""
    from node_editor import project_data
    by_node: dict[str, list] = {}
    by_data: dict[str, dict] = {}
    for c in plan:
        r, text = c.ref, c.new_path
        if not is_absolute(r.text) and base:
            text = to_relative(text, base) or text
        elif _forward(r.text):
            text = text.replace("\\", "/")
        if r.key[:1] == ("$data",):
            _d, dkey, aname, i = r.key
            by_data.setdefault(dkey, {}).setdefault(aname, {})[i] = text
        else:
            by_node.setdefault(r.node_id, []).append((r.key, r.line, text))
    new_nodes = [{**n, "params": _put(n["params"], _tree(by_node[str(n.get("node_id", ""))]))}
                 if str(n.get("node_id", "")) in by_node else n for n in nodes]
    new_data = dict(data or {})
    for dkey, arrays in by_data.items():
        full = project_data.decode_arrays(new_data[dkey])
        for aname, items in arrays.items():
            flat = [str(s) for s in full[aname].ravel()]
            for i, text in items.items():
                flat[i] = text
            full[aname] = np.array(flat, dtype=str).reshape(full[aname].shape)
        new_data[dkey] = project_data.encode_arrays(full)
    return new_nodes, new_data


def suggest(path: str, base: str) -> tuple[str, str] | None:
    """(old folder, new folder) for a missing path: the same sub-folders are
    looked for in the project's folder and its parents. E.g. for the
    project D:\\tests\\wall\\a.xlsx and the missing E:\\old\\wall\\photos\\1.jpg:
    ('E:\\old', 'D:\\tests') if D:\\tests\\wall\\photos\\1.jpg exists."""
    drive, rest = os.path.splitdrive(os.path.normpath(path.split(_FRAME)[0]))
    parts = [p for p in rest.split(os.sep) if p]
    parents, p = [], os.path.normpath(base)
    while True:
        parents.append(p)
        if os.path.dirname(p) == p:
            break
        p = os.path.dirname(p)
    for k in range(len(parts)):                            # the longest common ending first
        for parent in parents:
            new = os.path.join(parent, *parts[k:])
            if os.path.normcase(new) != os.path.normcase(path) and os.path.exists(new):
                old = os.path.join(drive + os.sep, *parts[:k])
                return old, parent
    return None
