"""cam_params (CONVENTIONS.md, "Camera parameters"): one vector per camera,
size / rvec / tvec / cmat / dvec; the distortion is never cut before its
last non-zero coefficient (k4 ... tau_y); nodes take cam_params, separate
pins win; retired nodes load as their replacements."""

import gc
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
import pytest

from node_editor import cam_params as cp
from node_editor.node_editor_app import NodeEditorApp
from node_editor.node_registry import discover_nodes
from node_editor.nodes.camera_calibration_node import CameraCalibrationNode
from node_editor.nodes.image_data_simulator_node import _dist_list
from node_editor.nodes.project_points_node import ProjectPointsNode
from node_editor.nodes.stereo_triangulation_node import StereoTriangulationNode
from node_editor.nodes.undistort_node2 import UndistortNode as UndistortNode2

ROOT = Path(__file__).resolve().parents[1]
K = np.array([[900.0, 0, 500], [0, 900, 400], [0, 0, 1]])
D14 = np.zeros(14)
D14[[0, 1, 13]] = (-0.1, 0.02, 2e-3)                 # tau_y set, everything between zero


@pytest.fixture(scope="module")
def canvas():
    gc.collect()
    root = tk.Tk()
    root.withdraw()
    yield tk.Canvas(root)
    root.destroy()


def test_trailing_nonzero_distortion_is_never_lost():
    for last in range(14):                            # only coefficient `last` non-zero
        D = np.zeros(14)
        D[last] = 1e-3
        v = cp.pack((640, 480), [0, 0, 0], [0, 0, 0], K, D)
        s = cp.stack([cp.pack((10, 10), None, None, K, [0.1, 0, 0, 0, 0]), v])   # padded with a shorter camera
        back = cp.unpack(cp.split(s)[1])["D"].ravel()
        assert len(back) > last and back[last] == 1e-3 and len(back) in cp.DIST_LENGTHS
        filled = cp.fill_inputs({"cam_params": s}, row=1)
        assert np.asarray(filled["dvec"]).ravel()[last] == 1e-3
    assert len(cp.unpack(cp.pack((1, 1), None, None, K, np.zeros(14)))["D"].ravel()) == 5   # zeros: trimmed to 5
    d = _dist_list(list(D14))                         # Image/Data Simulator keeps all 14
    assert len(d) == 14 and d[13] == 2e-3 and len(_dist_list([0.1, 0, 0, 0, 0])) == 8


def test_project_points_and_undistortion_take_cam_params(canvas):
    rv, tv = np.array([0.1, -0.2, 0.05]), np.array([10.0, -5, 900])
    obj = np.random.default_rng(0).uniform(-100, 100, (20, 3))
    cams = cp.pack((1000, 800), rv, tv, K, D14)
    ref, _ = cv2.projectPoints(obj, rv, tv, K, D14)
    pp = ProjectPointsNode("p", canvas)
    pp.build_body()
    out = pp.compute({"obj_pts": obj, "cam_params": cams})
    assert np.allclose(out["img_pts"].reshape(-1, 2), ref.reshape(-1, 2), atol=1e-9)   # tau_y used
    out2 = pp.compute({"obj_pts": obj, "rvec": rv, "tvec": tv, "cmat": K, "dvec": D14})
    assert np.allclose(out2["img_pts"], out["img_pts"])
    moved = pp.compute({"obj_pts": obj, "cam_params": cams, "tvec": tv + [5, 0, 0]})   # a separate pin wins
    assert not np.allclose(moved["img_pts"], out["img_pts"])
    un = UndistortNode2("u", canvas)
    un.build_body()
    pts = ref.reshape(-1, 2)
    a = un.compute({"cam_params": cams, "points": pts})
    b = un.compute({"cmat": K, "dvec": D14, "points": pts})
    assert np.allclose(a["points_out"], b["points_out"])


def test_triangulation_of_several_cameras_with_nan_and_two_camera_mode(canvas):
    X = np.random.default_rng(1).uniform([-100, -100, 800], [100, 100, 1200], (30, 3))
    rows, pts = [], []
    for k in range(3):
        rv, tv = np.array([0, 0.3 * (k - 1), 0]), np.array([-300.0 * (k - 1), 0, 0])
        rows.append(cp.pack((1000, 800), rv, tv, K, D14))
        p, _ = cv2.projectPoints(X, rv, tv, K, D14)
        pts.append(p.reshape(-1, 2))
    pts = np.array(pts)
    pts[2, :5] = np.nan
    node = StereoTriangulationNode("t", canvas)
    node.build_body()
    out = node.compute({"cam_params": cp.stack(rows), "img_pts": pts})
    assert np.allclose(out["xw"], X, atol=1e-6) and out["reproj"].shape == (3, 30, 2)
    two = node.compute({"cam_params": cp.stack(rows[:2]), "img_pts1": pts[0], "img_pts2": pts[1]})
    assert np.allclose(two["xw"], X, atol=1e-3)


def test_camera_calibration_gives_cam_params_and_hidden_and_model_from_last_nonzero(canvas):
    node = CameraCalibrationNode("c", canvas)
    node.build_body()
    out = node.compute({"cam_params_in": cp.pack((1000, 800), None, None, K, D14)})
    assert np.allclose(node._pin_K, K) and np.asarray(node._pin_D).ravel()[13] == 2e-3
    assert CameraCalibrationNode.HIDDEN_IN_TOOLBOX and "cam_params" in [p.name for p in node.get_pin_schema().outputs]
    D = np.zeros(14)
    D[5] = 1e-3                                     # only k4 -> the rational model (8), not tilted (14)
    node.open_inspector()
    node._pin_K, node._pin_D = K, D
    node._model_var.set("simple")
    node._on_pins_to_initial()
    assert node._model_var.get() == "rational" and float(node._init_vars["k4"].get()) == 1e-3
    node.close_inspector()
    assert out == {} or "cam_params" in out


def test_retired_nodes_load_as_their_replacements(canvas):
    app = NodeEditorApp(canvas.winfo_toplevel())
    app.set_node_registry(discover_nodes(ROOT / "node_editor" / "nodes"))
    nodes = [{"node_id": nid, "node_type": t, "node_name": "", "x": 10, "y": 10, "width": 200, "height": 100,
              "params": p}
             for nid, t, p in (("n1", "inv", {}), ("n2", "matmul", {}), ("n3", "get_optimal_new_camera_matrix", {}),
                               ("n4", "counter", {"count": 7}), ("n5", "demo_3d_cube", {}),
                               ("n6", "array_input", {}))]
    links = [{"src_node": "n6", "src_pin": "array", "dst_node": "n1", "dst_pin": "a"},
             {"src_node": "n6", "src_pin": "array", "dst_node": "n3", "dst_pin": "cameraMatrix"},
             {"src_node": "n6", "src_pin": "array", "dst_node": "n3", "dst_pin": "alpha"}]
    issues = app._load_graph(nodes, links)
    t = {nid: n.NODE_TYPE for nid, n in app.canvas_nodes.items()}
    assert t == {"n1": "array_algebra", "n2": "array_algebra", "n3": "undistort", "n4": "scalar_accumulator",
                 "n6": "array_input"}
    assert app.canvas_nodes["n1"].get_params()["op"].endswith("(inv)")
    assert app.canvas_nodes["n4"].get_params()["count"] == 7
    assert any("demo_3d_cube" in i for i in issues)                       # demos: dropped
    assert any("'alpha' no longer exists" in i for i in issues)          # a removed pin: reported
    assert len(app.engine.links) == 2
    assert any("converted from the retired 'counter'" in i for i in issues)
    for n in list(app.canvas_nodes.values()):
        n.on_destroy()
