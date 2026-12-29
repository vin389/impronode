"""Metric Rectification node (plane): outputs, inspector, batch output."""

import gc
import math
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
import pytest

from node_editor import cam_params as cp
from node_editor.nodes.metric_rectification_node import MetricRectificationNode

K = np.array([[2000.0, 0, 960], [0, 2000, 540], [0, 0, 1]])
CAMS = cp.stack([cp.pack((1920, 1080), [np.pi, 0, 0], [-500.0, 400, 3000], K, [-0.05, 0.01, 0, 0, 0]),
                 cp.pack((1920, 1080), [np.pi, 0.2, 0], [-300.0, 400, 3100], K, [0, 0, 0, 0, 0])])
PTS = np.array([[0, 0, 0], [0, 800, 0], [1000, 0, 0], [1000, 800, 0.0]])


@pytest.fixture(scope="module")
def root():
    gc.collect()
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def _node(root):
    n = MetricRectificationNode("m", tk.Canvas(root))
    n.build_body()
    return n


def test_outputs_follow_the_points_of_every_photo(root, tmp_path):
    n = _node(root)
    series = np.array([PTS, PTS + [20.0, -10, 5]])                 # photo 2: the surface moved
    img = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    out = n.compute({"cam_params": CAMS, "points": series, "frame": 2, "image": img})
    rp, pose = out["rect_params"], out["pose"]
    assert pose.shape == (2, 4, 4) and np.allclose(pose[1][:3, 3], [20, -10, 5])
    assert np.allclose(pose[0][:3, :3], np.eye(3), atol=1e-9)    # x = P1 -> P3, y = P1 -> P2
    W, H, col0, row0 = (int(v) for v in rp[2:6])
    assert out["image_out"].shape[:2] == (H, W) and out["map1"].shape == (H, W)
    # the anchor's pixel shows the anchor of photo 2
    p, _ = cv2.projectPoints(series[1][:1], np.array([np.pi, 0, 0]), np.array([-500.0, 400, 3000]), K,
                             np.array([-0.05, 0.01, 0, 0, 0]))
    assert np.allclose([out["map1"][row0, col0], out["map2"][row0, col0]], p.ravel(), atol=1e-3)
    assert "MIRRORED" not in n._report and out["flags"].sum() == 0
    # a mistracked point: left out with a threshold, the axis point -> flagged
    bad = series.copy()
    bad[1, 2] += [0, 0, 60]
    n._v["threshold"].set("5")
    out = n.compute({"cam_params": CAMS, "points": bad, "frame": 2})
    assert out["flags"][1] == 1 and "P3" in n._report
    n._fallback.set(True)
    out = n.compute({"cam_params": CAMS, "points": bad, "frame": 2})
    assert np.allclose(out["pose"][1][:3, :3], np.eye(3), atol=1e-9)    # P1, P2, P4: no rotation
    p2 = MetricRectificationNode("m2", tk.Canvas(root))
    p2.set_params(n.get_params())
    assert p2._v["threshold"].get() == "5" and p2._fallback.get()


def test_inspector_and_batch_output(root, tmp_path):
    n = _node(root)
    files = []
    for k in range(2):
        f = tmp_path / f"c{k}.png"
        cv2.imwrite(str(f), np.full((1080, 1920, 3), 120, np.uint8))
        files.append([str(f)])
    n.compute({"cam_params": CAMS, "points": PTS, "files": files})
    n.open_inspector()
    root.update()
    for tab in n._insp["nb"].tabs():
        n._insp["nb"].select(tab)
        root.update()
    assert n._v3.scene
    n._cam_on[1].set(True)
    n._v["folder"].set(str(tmp_path / "out"))
    n._on_rectify_all()
    t0 = time.time()
    while not n._out_files and time.time() - t0 < 60:
        root.update()
        time.sleep(0.02)
    assert len(n._out_files) == 2 and all(Path(p[0]).exists() for p in n._out_files)
    n.close_inspector()


WALL = Path(r"D:/yuansen/ImPro/improMeasure/examples/2022rcwall")


@pytest.mark.skipif(not WALL.exists(), reason="wall example data not on this computer")
def test_wall_photos_both_cameras(root, tmp_path):
    from node_editor.nodes.stereo_triangulation_node import triangulate_views
    rows, pts, cams = [], [], []
    for side in ("L", "R"):
        c = np.loadtxt(WALL / "calib" / f"Specimen03_Sony_{side}_20220321_101202_camera.txt")
        rows.append(c)
        cams.append((c[8:17].reshape(3, 3), c[17:], c[2:5], c[5:8]))
        with open(WALL / f"Sony_{side}_ctrlp.txt") as f:
            pts.append(np.loadtxt((x.replace(",", " ") for x in f))[:, :2])
    X, _r, _e = triangulate_views(cams, np.array(pts))
    files = [[str(p) for p in sorted((WALL / d).glob("*.JPG"))][:2] for d in ("leftPause", "rightPause")]
    n = _node(root)
    out = n.compute({"cam_params": cp.stack(list(rows)), "points": X, "files": files})
    assert out["rect_params"][1] == pytest.approx(0.992, abs=0.01) and "MIRRORED" not in n._report


def test_cylinder_shape_in_the_node(root):
    th = np.array([0.0, 0.0, 0.5, -0.4, 0.3])
    h = np.array([0.0, 900.0, 0.0, 400.0, 700.0])
    pts = np.column_stack([300 * np.sin(th), h, -300 * (1 - np.cos(th))])     # axis at z = -300
    n = _node(root)
    n._v["shape"].set("cylinder")
    n._v["primary"].set("y")
    n._v["p_from"].set("P1"), n._v["p_to"].set("P2"), n._v["s_from"].set("P1"), n._v["s_to"].set("P3")
    out = n.compute({"cam_params": CAMS, "points": pts})
    rp = out["rect_params"]
    assert rp[0] == 1 and rp[6] == pytest.approx(300.0, rel=1e-5), n._report
    n._v["radius_mode"].set("given")
    n._v["radius"].set("300")
    n._fit_tilt.set(False)
    n._v["range_mode"].set("manual")
    for k, val in (("r1a", "-30"), ("r1b", "40"), ("r2a", "-100"), ("r2b", "1000")):
        n._v[k].set(val)
    out = n.compute({"cam_params": CAMS, "points": pts[:3]})
    W = int(out["rect_params"][2])
    assert W == pytest.approx(math.radians(70) * 300 * out["rect_params"][1], abs=2)   # 70 deg of arc
    assert "cylinder, radius 300" in n._report
