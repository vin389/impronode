"""Surface Mesh Matcher: synthetic speckle plane seen by 3 cameras."""

import gc
import tkinter as tk

import cv2
import numpy as np
import pytest

from node_editor import cam_params as cp
from node_editor import surface_mesh_engine as se
from node_editor import tooltip
from node_editor.nodes.stereo_triangulation_node import StereoTriangulationNode
from node_editor.nodes.surface_mesh_matcher_node import SurfaceMeshMatcherNode

SIZE = (1400, 2200)                       # w, h
K = np.array([[2000.0, 0, 700], [0, 2000, 1100], [0, 0, 1]])
D = np.array([-0.05, 0.02, 0, 0, 0])
Y_TRUE = 6.0                              # the real surface: y = 6 (nominal plane y = 0)
CENTRES = [np.array([-600.0, -2100, 1000]), np.array([900.0, -2000, 950]), np.array([1300.0, -2050, 980])]


def _pose(C, target=np.array([150.0, 0, 1000])):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    rv, _ = cv2.Rodrigues(R)
    return rv.ravel(), -R @ C


def _texture():
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 255, (230, 60)).astype(np.float32)          # 10 mm cells over 600 x 2300 mm
    t = cv2.resize(t, (600, 2300), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(t, (0, 0), 2).clip(0, 255)               # texture(x + 150, z + 150)


def _render(rv, tv, tex):
    """Ray-cast the plane y = Y_TRUE into a camera image."""
    u, v = np.meshgrid(np.arange(SIZE[0], dtype=np.float64), np.arange(SIZE[1], dtype=np.float64))
    n = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    R, _ = cv2.Rodrigues(rv)
    C = -R.T @ tv
    d = (R.T @ np.c_[n, np.ones(len(n))].T).T
    s = (Y_TRUE - C[1]) / d[:, 1]
    P = C + s[:, None] * d
    mx = (P[:, 0] + 150).reshape(u.shape).astype(np.float32)
    my = (2300 - (P[:, 2] + 150)).reshape(u.shape).astype(np.float32)
    return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderValue=0).astype(np.uint8)


@pytest.fixture(scope="module")
def scene():
    tex = _texture()
    poses = [_pose(C) for C in CENTRES]
    imgs = [_render(rv, tv, tex) for rv, tv in poses]
    cams = cp.stack([cp.pack(SIZE, rv, tv, K, D) for rv, tv in poses])
    return imgs, cams, poses


def test_engine_finds_the_offset_surface(scene):
    imgs, _cams, poses = scene
    cams = [se.Camera(K, D, rv, tv, SIZE) for rv, tv in poses]
    s = se.MatchSettings(u_range=(0, 300), v_range=(200, 1800), step=50, template=41, search=20,
                         surface_masks=se.parse_surface_masks("circle 150 1000 40"))
    out = se.match_mesh(imgs, cams, se.Plane(), s)
    ok = np.all(np.isfinite(out["xw"]), axis=1)
    assert ok.sum() >= 0.9 * (len(ok) - (out["status"] == se.STATUS_SURFACE_MASK).sum())
    assert np.all(out["status"][out["status"] >= 0] >= 3)
    assert np.allclose(out["xw"][ok, 1], Y_TRUE, atol=0.3)               # out-of-plane offset found
    assert (out["status"] == se.STATUS_SURFACE_MASK).sum() >= 1
    assert np.nanmedian(out["reproj_err"]) < 0.2
    assert tuple(out["grid_shape"]) == (33, 7)


def test_static_mask_removes_a_camera(scene):
    imgs, _cams, poses = scene
    cams = [se.Camera(K, D, rv, tv, SIZE) for rv, tv in poses]
    poly = np.array([[0, 0], [SIZE[0], 0], [SIZE[0], SIZE[1]], [0, SIZE[1]]], float)
    s = se.MatchSettings(u_range=(0, 300), v_range=(800, 1200), step=100, static_masks={1: [poly]})
    out = se.match_mesh(imgs, cams, se.Plane(), s)
    assert np.all(np.isnan(out["img_pts"][1]))
    assert np.all(out["status"] == 2)


def test_parse_masks():
    assert se.parse_surface_masks("circle 1 2 3\nrect 0 1 2 3 # c") == [("circle", 1, 2, 3), ("rect", 0, 1, 2, 3)]
    m = se.parse_static_masks("2: 0 0 10 0 10 10")
    assert list(m) == [1] and m[1][0].shape == (3, 2)
    assert se.parse_static_masks(se.format_static_masks(m))[1][0].tolist() == m[1][0].tolist()
    with pytest.raises(ValueError):
        se.parse_surface_masks("box 1 2")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    old = tooltip._SETTINGS
    tooltip._SETTINGS = tmp_path_factory.mktemp("tips") / "settings.json"
    gc.collect()
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()
    tooltip._SETTINGS = old


def test_node_to_triangulation_grid(scene, root):
    imgs, cams, _poses = scene
    node = SurfaceMeshMatcherNode("n1", tk.Canvas(root))
    node.build_body()
    node.set_params({"u_range": "0 300", "v_range": "400 1600", "step": "100", "search": "20"})
    out = node.compute({"cam_params": cams, "images": [cv2.cvtColor(i, cv2.COLOR_GRAY2RGB) for i in imgs]})
    assert out["img_pts"].shape == (3, 13 * 4, 2)
    params = node.get_params()
    node2 = SurfaceMeshMatcherNode("n2", tk.Canvas(root))
    node2.set_params(params)
    assert node2.get_params()["u_range"] == "0 300"
    tri = StereoTriangulationNode("n3", tk.Canvas(root))
    tri.build_body()
    t = tri.compute({"cam_params": cams, "img_pts": out["img_pts"], "grid_shape": out["grid_shape"]})
    assert t["xw_grid"].shape == (1, 13, 4, 3)
    assert np.allclose(np.nanmean(t["xw_grid"][..., 1]), Y_TRUE, atol=0.3)
    assert np.allclose(t["xw"], out["xw"], equal_nan=True)


def test_keep_start_points_when_the_calibration_changes(scene, root, dialogs):
    imgs, cams, _poses = scene
    new = np.array(cams, float)
    new[:, 5:8] += [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 4.0]]              # another calibration (pose)
    params = {"u_range": "0 300", "v_range": "400 1600", "step": "100", "search": "20"}

    def run(node, c):
        return node.compute({"cam_params": c, "images": imgs})

    node = SurfaceMeshMatcherNode("k1", tk.Canvas(root))
    node.set_params(params)
    first = run(node, cams)
    moved = run(node, new)
    assert np.nanmax(np.abs(moved["img_pts"] - first["img_pts"])) > 0.5

    run(node, cams)
    win = tk.Toplevel(root)
    node.build_inspector(win)
    node._keep_box.invoke()                                              # remembers `cams`
    again = SurfaceMeshMatcherNode("k2", tk.Canvas(root))                # saved with the project
    again.set_params(node.get_params())
    for n in (node, again):
        kept = run(n, new)
        assert np.array_equal(kept["img_pts"], first["img_pts"], equal_nan=True)
        assert np.nanmax(np.abs(kept["xw"] - first["xw"])) > 0.5         # xw: the present calibration
        assert "start points kept" in n._face_var.get()

    node._keep_box.invoke()                                              # asked; the answer is no
    assert dialogs[-1][0] == "askyesno" and node.get_params()["keep_points"]
    assert np.array_equal(run(node, new)["img_pts"], first["img_pts"], equal_nan=True)
    assert run(node, new[:2]) == {} and "remembers 3 cameras" in node._face_var.get()
    win.destroy()

    again.set_params({"keep_points": False, "kept_cam_params": ""})
    assert np.array_equal(run(again, new)["img_pts"], moved["img_pts"], equal_nan=True)
