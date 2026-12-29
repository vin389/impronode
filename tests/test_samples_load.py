"""Every sample project (samples/**/*.xlsx) must open completely: no unknown
node type, every link restored -- except links to pins of a retired node
that no longer exist, which are reported as dropped. Projects with the
retired camera_calib / chessboard_calibration nodes are converted to Camera
Calibration on load (node_editor/legacy_calib.py); a converted camera_calib
solves once and gives the same camera as OpenCV with the old flags.
Reads the projects only (nothing is written)."""

import gc
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
import pytest

from node_editor import legacy_calib, project_data, project_io
from node_editor.node_editor_app import NodeEditorApp
from node_editor.node_registry import discover_nodes

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted(p for p in (ROOT / "samples").rglob("*.xlsx"))


def _projects():
    out = []
    for p in SAMPLES:
        try:
            out.append((p, *project_io.load_project(str(p))))
        except project_io.ProjectFormatError:          # a data sheet, not a project
            continue
    return out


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
    root.destroy()


def _load(app, path, nodes, links, meta):
    project_data.begin_load(meta.pop("data", None) if isinstance(meta, dict) else None)
    try:
        app._set_project_path(str(path))
        return app._load_graph(nodes, links)
    finally:
        project_data.end_load()


@pytest.mark.skipif(not SAMPLES, reason="no samples folder")
def test_every_sample_project_opens_completely(app):
    projects = _projects()
    assert projects
    converted = 0
    for path, nodes, links, meta in projects:
        issues = _load(app, path, nodes, links, dict(meta))
        bad = [i for i in issues if i.startswith(("Unknown node type", "Could not restore link"))]
        assert not bad, f"{path.name}: {bad}"
        dropped = [i for i in issues if " dropped: pin " in i]
        assert len(app.engine.links) + len(dropped) == len(links), path.name
        assert len(app.canvas_nodes) == len(nodes), path.name
        for nid, node in app.canvas_nodes.items():
            if getattr(node, "legacy_from", None) == "camera_calib":
                converted += 1
                assert node._res is not None, f"{path.name} {nid}: the converted node did not solve"
    assert converted >= 2 or not any("camera_calib" in str(n) for _p, n, _l, _m in projects)


def test_converted_camera_calib_matches_opencv_with_the_old_flags(app):
    path = ROOT / "samples" / "calibration01" / "stereo_calib3.xlsx"
    if not path.exists():
        pytest.skip("sample missing")
    nodes, links, meta = project_io.load_project(str(path))
    _load(app, path, nodes, links, dict(meta))
    for n in nodes:
        if n["node_type"] != "camera_calib":
            continue
        p = n["params"]
        bits = 0
        for name in legacy_calib._flags(p["flag_values"]):
            bits |= getattr(cv2, "CALIB_" + name)
        p3, p2 = legacy_calib._matrix(p["pts3d"], 3), legacy_calib._matrix(p["pts2d"], 2)
        ok = np.all(np.isfinite(p3), axis=1) & np.all(np.isfinite(p2), axis=1)
        K0 = legacy_calib._matrix(p["cmat_guess"], 3)
        _rms, K, _D, _r, _t = cv2.calibrateCamera([p3[ok].astype(np.float32)], [p2[ok].astype(np.float32)],
                                                  (int(p["img_w"]), int(p["img_h"])), K0.copy(), None, flags=bits)
        out = app.canvas_nodes[n["node_id"]]._outputs()
        assert np.allclose(out["cmat"], K, rtol=2e-3), (n["node_id"], out["cmat"], K)


def test_legacy_conversion_rules_and_vis_image(app):
    params = {"mode": "single", "img_w": 640, "img_h": 480,
              "pts3d": "0 0 0\n100 0 0\n0 100 0\nnan nan nan", "pts2d": "10, 20,\n110, 20,\n10, 120,\n5 5",
              "cmat_guess": "500 0 320\n0 500 240\n0 0 1", "dvec_guess": "0 0 0 0",
              "flag_values": [1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],      # 15 flags (oldest projects)
              "grid_xs": "0:50:100", "grid_ys": "0 100", "grid_zs": "0"}
    out, _notes = legacy_calib.convert(params)
    assert out["model"] == "rational" and out["fix_aspect"]
    assert {"cx", "cy", "p1", "p2", "k3"} <= set(out["fixed"]) and "k1" not in out["fixed"]
    assert out["initial"]["fx"] == "500" and out["initial"]["p1"] == "0"
    assert out["rows"][3][1:4] == ["", "", ""] and out["rows"][3][4] == 5.0   # NaN 3D point: X Y Z empty
    assert out["grids"][0]["xs"] == "0:50:100"
    cb, notes = legacy_calib.convert({"settings": {"detection": {"ncol": "9", "nrow": "9", "square_size": "100"},
                                                   "calibration": {"rational_model": True}}, "result_file": ""})
    assert cb["cb_settings"]["det"]["square"] == "100" and cb["model"] == "rational" and notes
    assert legacy_calib.convert({"rows": [], "model": "simple"})[1] == []      # current format: untouched
    # vis_image: the points image with the points, projections and grids drawn
    path = ROOT / "samples" / "calibration01" / "stereo_calib3.xlsx"
    if not path.exists():
        pytest.skip("sample missing")
    nodes, links, meta = project_io.load_project(str(path))
    _load(app, path, nodes, links, dict(meta))
    node = app.canvas_nodes["node_0"]
    img = np.full((4872, 5568, 3), 90, np.uint8)
    out = node.compute({"image": img})
    vis = out["vis_image"]
    assert vis.shape == img.shape and (vis != 90).any() and (img == 90).all()    # drawn on a copy
    assert node.compute({"image": img})["vis_image"] is vis                     # cached
