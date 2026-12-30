"""Paths in a project file: relative to the project folder (absolute only on
another drive), absolute again after loading -- also when the whole folder was
moved -- and File > Find Missing Files... (project_paths.py)."""

import gc
import json
import os
import shutil
import tkinter as tk
from pathlib import Path

import numpy as np
import pytest
from openpyxl import load_workbook

from node_editor import missing_paths_ui, project_data, project_paths as pp
from node_editor.node_editor_app import NodeEditorApp
from node_editor.node_registry import discover_nodes
from node_editor.project_context import set_project_file_path
from node_editor.project_io import load_project, save_project

ROOT = Path(__file__).resolve().parents[1]
BASE = r"d:\my_data\my_tests"
windows_only = pytest.mark.skipif(os.name != "nt", reason="drive letters")


def node(params, nid="n0", kind="npy_file_input"):
    return {"node_id": nid, "node_type": kind, "node_name": nid, "x": 1, "y": 2, "width": 200, "height": 150,
            "params": params}


def stored(path, row=2):
    wb = load_workbook(path, read_only=True)
    text = [r for r in wb["Nodes"].iter_rows(min_row=row, max_row=row, values_only=True)][0][7]
    wb.close()
    return json.loads(text)


@windows_only
@pytest.mark.parametrize("path, rel", [
    (r"d:\my_data\my_pics\DCIM0123.JPG", r"..\my_pics\DCIM0123.JPG"),
    (r"D:\My_Data\my_tests\a.npz", "a.npz"),
    (r"d:\my_data\my_tests", "."),                      # the project folder itself: not by name
    (r"d:\my_data", ".."),
    ("d:\\my_data\\my_pics\\", "..\\my_pics\\"),
    ("d:/my_data/my_pics/1.jpg", "../my_pics/1.jpg"),
    ("d:/my_data/my_tests/1.jpg", "./1.jpg"),
    (r"d:\my_data\my_pics\*.jpg", r"..\my_pics\*.jpg"),
    (r"d:\v\a.mp4::frame=12", r"..\..\v\a.mp4::frame=12"),
    ("d:\\", r"..\.." + "\\"),
    (r"h:\aa\bb\DCIM0123.JPG", None),
    (r"\\server\share\x.jpg", None),
])
def test_one_path(path, rel):
    assert pp.to_relative(path, BASE) == rel
    if rel is not None:
        assert os.path.normcase(os.path.normpath(pp.to_absolute(rel, BASE))) == os.path.normcase(os.path.normpath(path))


@windows_only
def test_params_round_trip_and_marks():
    p = {"folder": r"d:\my_data\pics", "own_relative": r"..\x\1.jpg", "n": 3, "none": None, "arr": [1.5, 2],
         "rows": [[rf"d:\my_data\pics\{k}.jpg", 12, "2026:09:24"] for k in range(50)],
         "mixed": [r"h:\a.jpg", r"d:\my_data\b.jpg", ""],
         "text": "d:\\my_data\\1.jpg\nh:\\2.jpg\n\nd:\\my_data\\3.jpg",
         "notes": "see below\nd:\\my_data\\1.jpg\nratio 1:2 / c: none",
         "cams": [{"files": [r"d:\my_data\c\1.jpg"]}, {"files": [r"d:\my_data\c\2.jpg", r"d:\my_data\c\3.jpg"]}]}
    before = json.dumps(p)
    out = pp.params_to_file(p, BASE)
    assert json.dumps(p) == before                      # the caller's params are not touched
    text = json.dumps(out)
    assert "d:\\\\" not in text and text.count("h:\\\\") == 2
    marks = out[pp.MARK_KEY]
    assert marks["rows"] == {"*": {"0": True}} and marks["cams"] == {"*": {"files": {"*": True}}}
    assert marks["notes"] == {"lines": [1]} and "own_relative" not in marks
    assert pp.params_from_file(json.loads(text), BASE) == p
    moved = pp.params_from_file(json.loads(text), r"x:\other\my_tests")
    assert moved["folder"] == r"x:\other\pics" and moved["own_relative"] == r"..\x\1.jpg"
    assert moved["mixed"] == [r"h:\a.jpg", r"x:\other\b.jpg", ""]


def test_a_project_folder_can_be_moved(tmp_path):
    old = tmp_path / "old"
    (old / "tests").mkdir(parents=True)
    (old / "pics").mkdir()
    pic = old / "pics" / "DCIM0123.JPG"
    pic.write_bytes(b"x")
    names = np.array([str(pic), ""])
    prj = old / "tests" / "demo.xlsx"
    set_project_file_path(str(prj))
    try:
        project_data.begin_save()
        ref = project_data.put_array("n0", "paths", names)
        many = [str(old / "pics" / f"{k}.jpg") for k in range(3000)]         # long: goes to the Data sheet
        save_project(prj, [node({"filepath": str(pic), "arr": ref}), node({"files": many}, "n1")], [], {},
                     data=project_data.end_save())
        assert stored(prj)["filepath"] == os.path.join("..", "pics", "DCIM0123.JPG")
        new = tmp_path / "new" / "place"
        new.parent.mkdir()
        shutil.move(str(old), str(new))
        prj = new / "tests" / "demo.xlsx"
        nodes, _l, meta = load_project(prj)
        assert str(old) not in json.dumps(nodes).replace("\\\\", "\\")
        assert nodes[0]["params"]["filepath"] == str(new / "pics" / "DCIM0123.JPG")
        assert pp.MARK_KEY not in nodes[0]["params"]
        assert nodes[1]["params"]["files"][2999] == str(new / "pics" / "2999.jpg")
        set_project_file_path(str(prj))
        project_data.begin_load(meta["data"])
        back = project_data.get_array(nodes[0]["params"]["arr"])
        assert list(back) == [str(new / "pics" / "DCIM0123.JPG"), ""]
    finally:
        project_data.end_load()
        set_project_file_path(None)


@windows_only
def test_swap_takes_whole_folder_names():
    assert pp.swap(r"H:\aa\pics\1.jpg", "h:\\aa\\pics\\", r"d:\p") == r"d:\p\1.jpg"
    assert pp.swap(r"h:\aa\pics2\1.jpg", r"h:\aa\pics", r"d:\p") is None
    assert pp.swap(r"h:\aa\pics", r"h:\aa\pics", r"d:\p") == r"d:\p"
    assert pp.swap(r"h:\aa\1.jpg", "h:\\", "d:\\") == r"d:\aa\1.jpg"


def test_collect_check_replace_and_suggest(tmp_path):
    gone = tmp_path / "gone" / "wall" / "pics"
    here = tmp_path / "data" / "wall" / "pics"
    here.mkdir(parents=True)
    base = str(tmp_path / "data" / "wall")
    for k in range(3):
        (here / f"{k}.jpg").write_bytes(b"x")
    set_project_file_path(None)
    project_data.begin_save()
    ref = project_data.put_arrays("n0", "cb", {"paths": np.array([str(gone / "1.jpg")]), "v": np.arange(5.0)})
    nodes = [node({"files": [str(gone / f"{k}.jpg") for k in range(4)], "cb": ref,
                   "folder": os.path.join("..", "..", "gone", "wall", "pics"), "title": "a/b",
                   "result_file": os.path.join("pics", "new.npz"), "photos": os.path.join("pics", "0.jpg"),
                   "_recent_dirs": {"load": str(gone)}})]
    data = project_data.end_save()
    refs = pp.collect(nodes, data, base)
    pp.check(refs)
    miss = pp.missing(refs)
    assert len(miss) == 6                               # 4 files + the folder + the stored array; not the dialog
    assert "not found" in pp.missing_summary(nodes, base)
    old, new = pp.suggest(miss[0].path, base)
    assert (old, new) == (str(tmp_path / "gone"), str(tmp_path / "data"))
    plan = pp.plan_replace(refs, old, new)
    assert len(plan) == 7 and sum(not c.exists for c in plan) == 1               # 3.jpg
    nodes2, data2 = pp.apply_plan(nodes, data, plan, base)
    p = nodes2[0]["params"]
    assert p["files"][2] == str(here / "2.jpg") and p["folder"] == "pics" and p["title"] == "a/b"
    assert p["_recent_dirs"]["load"] == str(here)
    assert nodes[0]["params"]["files"][2] == str(gone / "2.jpg")                 # the given graph is unchanged
    d = project_data.decode_arrays(data2["n0/cb"])
    assert list(d["paths"]) == [str(here / "1.jpg")] and np.array_equal(d["v"], np.arange(5.0))


@pytest.fixture(scope="module")
def app():
    gc.collect()
    root = tk.Tk()
    root.withdraw()
    a = NodeEditorApp(root)
    a.set_node_registry(discover_nodes(ROOT / "node_editor" / "nodes"))
    yield a
    for n in list(a.canvas_nodes.values()):
        n.on_destroy()
    a._set_project_path(None)
    root.destroy()


def test_find_missing_files_window(app, tmp_path, monkeypatch, dialogs):
    gone, here = tmp_path / "gone", tmp_path / "data" / "pics"
    here.mkdir(parents=True)
    for k in range(3):
        np.save(here / f"{k}.npy", np.arange(k + 1))
    prj = tmp_path / "data" / "p.xlsx"
    save_project(prj, [node({"filepath": str(gone / f"{k}.npy"), "key": ""}, f"node_{k}") for k in range(4)], [], {})
    app._file_load(str(prj))
    assert any("not found" in str(c) for c in dialogs)                           # the load report tells it
    dlg = missing_paths_ui.MissingPathsDialog(app)
    try:
        assert len(dlg.shown()) == 4 and len(dlg.tree.get_children()) == 1
        dlg.old_var.set(str(gone) + os.sep)
        dlg.new_var.set(str(here) + os.sep)
        assert dlg.check()
        assert "3 of the new paths exist, 1 do not" in dlg.result_var.get()
        assert app.canvas_nodes["node_0"].get_params()["filepath"] == str(gone / "0.npy")    # only checked
        monkeypatch.setattr(missing_paths_ui.messagebox, "askyesnocancel", lambda *a, **k: None)
        dlg.replace()                                                            # Cancel
        assert len(dlg.shown()) == 4 and not app._dirty
        monkeypatch.setattr(missing_paths_ui.messagebox, "askyesnocancel", lambda *a, **k: False)
        dlg.replace()                                                            # only the existing ones
        assert app._dirty and len(dlg.shown()) == 1
        assert app.canvas_nodes["node_2"].get_params()["filepath"] == str(here / "2.npy")
        assert np.array_equal(app.canvas_nodes["node_2"].compute({})["array"], np.arange(3))
        dlg.undo()
        assert len(dlg.shown()) == 4
        dlg.replace()
        assert app._file_save()
        assert stored(prj, 4)["filepath"] == os.path.join("pics", "2.npy")
    finally:
        dlg.window.destroy()
