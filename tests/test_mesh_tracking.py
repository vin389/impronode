"""Mesh tracking engine: tracker, camera-motion models, time resampling, track-set files."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from node_editor import mesh_tracking_engine as mt      # noqa: E402


def _speckle(h=900, w=1100, seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 200, np.uint8)
    for _ in range(9000):
        x, y = rng.integers(0, w), rng.integers(0, h)
        cv2.circle(img, (int(x), int(y)), int(rng.integers(2, 5)), int(rng.integers(0, 80)), -1)
    return cv2.GaussianBlur(img, (3, 3), 0.8)


def _warp(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


@pytest.fixture()
def sequence(tmp_path):
    base = _speckle()
    shifts = [(0, 0), (3.3, -1.7), (6.6, -3.2), (9.1, -2.4), (11.8, 0.6), (8.2, 2.9)]
    files = []
    for k, (dx, dy) in enumerate(shifts):
        p = tmp_path / f"img_{k + 1:03d}.png"
        cv2.imwrite(str(p), _warp(base, dx, dy))
        files.append(str(p))
    return files, shifts


def test_list_and_frames(sequence):
    files, _ = sequence
    folder = os.path.dirname(files[0])
    got = mt.list_photos(folder, "*.png")
    assert got == files
    assert mt.parse_frames("all", 6) == list(range(6))
    assert mt.parse_frames("2:4", 6) == [1, 2, 3]
    assert mt.parse_frames("1:6:2", 6) == [0, 2, 4]
    with pytest.raises(ValueError):
        mt.parse_frames("9:12", 6)


def test_photo_list_file(sequence):
    """A .txt list instead of a folder: its own order, relative paths, comments, no pattern."""
    files, _ = sequence
    folder = Path(files[0]).parent
    (folder / "lists").mkdir()
    lst = folder / "lists" / "GoPro1_Left__moving.txt"
    lst.write_text("# comment\n" + "\n".join(rf"..\{Path(files[i]).name}" for i in (4, 0, 2)) + "\n\n",
                   encoding="utf-8")
    assert mt.list_photos(str(lst), "*.jpg") == [files[4], files[0], files[2]]
    assert mt.camera_name(str(lst)) == "GoPro1_Left"
    jobs = mt.build_jobs([str(lst)], "*.jpg", "2:3", "1", np.array([[[300.0, 300.0]]]))
    assert jobs[0]["frames"] == [1, 2] and jobs[0]["ref_file"] == files[4]


def test_tracker_recovers_shift(sequence):
    files, shifts = sequence
    ys, xs = np.mgrid[250:650:50, 250:850:50]
    p0 = np.c_[xs.ravel(), ys.ravel()].astype(float)
    nb = mt.mesh_neighbors([len(p0)], [list(xs.shape)])
    s = mt.TrackSettings(template=41, search=8, first_search=20, levels=2, first_levels=3, neighbor_tol=2.0)
    r = mt.track_camera(files, list(range(1, 6)), p0, files[0], s, nb)
    for k, (dx, dy) in enumerate(shifts[1:]):
        err = r["pts"][k] - (p0 + [dx, dy])
        assert np.nanmax(np.abs(err)) < 0.1, (k, np.nanmax(np.abs(err)))
    assert (r["status"] > 0).mean() > 0.99


def test_camera_motion_model_roundtrip():
    rng = np.random.default_rng(3)
    K = np.array([[2600.0, 0, 2400], [0, 2600, 2800], [0, 0, 1]])
    D = np.array([0.01, -0.005, 0, 0, 0.0])
    px0 = np.c_[rng.uniform(200, 4600, 40), rng.uniform(200, 5400, 40)]
    true = np.array([1.5e-4, -2.0e-4, 0.8e-4, np.log(1 + 6e-4)])
    n0 = mt.undistort(K, D, px0)
    pxk = mt.distort(K, D, mt.apply_model(true, n0))
    pxk[5] += [6.0, -4.0]                               # one outlier
    fit = mt.fit_motion(K, D, px0, pxk[None], "dR+s")
    assert np.allclose(fit["params"][0], true, atol=2e-6)
    assert not fit["inlier"][0, 5]
    assert fit["rms"][0] < 1e-3
    pts = pxk[None, :10]
    back = mt.correct_points(K, D, fit["params"], pts)
    assert np.nanmax(np.abs(back[0, np.arange(10) != 5] - px0[:10][np.arange(10) != 5])) < 1e-3
    only_r = mt.fit_motion(K, D, px0, pxk[None], "dR")
    assert only_r["rms"][0] > fit["rms"][0] * 10        # the scale is needed here


def test_resample_edge_hold():
    t = np.array([0.0, 2, 4, 100, 102, 104])
    x = np.stack([10 * t, t], 1)
    x[3, 1] = np.nan                                                 # a lost point stays lost
    td = np.array([-5.0, -1, 3, 5, 6.9, 50, 98.5, 99, 101, 105])
    off, on = mt.resample(t, x, td), mt.resample(t, x, td, "pchip", 3.0, 2.0)
    assert np.isnan(off[[0, 1, 3, 4, 5, 6, 7, 9], 0]).all()
    np.testing.assert_allclose(on[:, 0], [np.nan, 0, 30, 40, np.nan, np.nan, 1000, 1000, 1010, 1040], atol=1e-9)
    assert np.isnan(on[[6, 7, 8], 1]).all() and on[9, 1] == 104
    ok = np.isfinite(off)
    np.testing.assert_array_equal(off[ok], on[ok])                   # interpolated values do not change


def test_resample_and_gaps():
    t = np.array([0.0, 2.0, 4.0, 6.0, 12.0, 14.0])
    x = np.stack([t * 1.5, -t], 1)[:, None, :]           # (S, 1, 2)
    td = np.array([1.0, 3.0, 5.0, 9.0, 13.0, 20.0])
    for m in ("linear", "pchip"):
        r = mt.resample(t, x, td, m, max_gap=3.0)
        assert np.allclose(r[:3, 0, 0], td[:3] * 1.5)
        assert np.isnan(r[3]).all() and np.isnan(r[5]).all()      # gap 6..12 and outside
        assert np.allclose(r[4, 0], [13 * 1.5, -13])
    x2 = x.copy()
    x2[2] = np.nan
    r = mt.resample(t, x2, td, "pchip")
    assert np.isnan(r[1]).all() and np.isnan(r[2]).all() and np.isfinite(r[0]).all()


def test_trackset_roundtrip(tmp_path):
    ts = {"names": ["a", "b"], "set_sizes": [4, 2], "grid_shapes": [[2, 2], None],
          "p0": np.arange(24, dtype=float).reshape(2, 6, 2), "corrected": True,
          "cams": [{"pts": np.ones((3, 6, 2)), "cc": np.ones((3, 6)), "status": np.ones((3, 6), np.int8),
                    "frames": np.arange(3), "files": ["x1", "x2", "x3"], "ref_file": "x0", "done": 3}, None],
          "motion": [np.zeros((3, 5)), None]}
    p = str(tmp_path / "t.npz")
    mt.save_trackset(p, ts)
    back = mt.load_trackset(p)
    assert back["names"] == ["a", "b"] and back["grid_shapes"] == [[2, 2], None] and back["cams"][1] is None
    assert back["cams"][0]["files"] == ["x1", "x2", "x3"] and back["corrected"]
    assert np.allclose(back["motion"][0], 0)
    a, b = mt.split_sets(np.arange(6), [4, 2], 0)
    assert list(a) == [0, 1, 2, 3] and list(b) == [4, 5]


def test_trackset_photo_paths_move_with_the_folder(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    photos = [str(old / "photos" / f"{k}.jpg") for k in range(3)]
    ts = {"names": ["a"], "set_sizes": [1], "grid_shapes": [None], "p0": np.zeros((1, 1, 2)),
          "cams": [{"pts": np.ones((3, 1, 2)), "cc": np.ones((3, 1)), "status": np.ones((3, 1), np.int8),
                    "frames": np.arange(3), "files": photos, "ref_file": photos[0]}]}
    p = old / "results" / "t__tracks.npz"
    mt.save_trackset(str(p), ts)
    with np.load(p) as z:
        assert str(z["c0_files"][1]) == os.path.join("..", "photos", "1.jpg")
    assert ts["cams"][0]["files"] == photos                        # the track set in memory is unchanged
    assert mt.load_trackset(str(p))["cams"][0]["files"] == photos
    shutil.move(str(old), str(new))
    cam = mt.load_trackset(str(new / "results" / "t__tracks.npz"))["cams"][0]
    assert cam["files"][2] == str(new / "photos" / "2.jpg") and cam["ref_file"] == str(new / "photos" / "0.jpg")


# ── nodes (headless) ─────────────────────────────────────────────────────────
import gc
import shutil
import tkinter as tk

from node_editor import cam_params as cp
from node_editor import project_context, tooltip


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


def test_nodes_chain(sequence, root, tmp_path):
    from node_editor.nodes.camera_motion_correction_node import CameraMotionCorrectionNode
    from node_editor.nodes.surface_mesh_tracker_node import SurfaceMeshTrackerNode
    from node_editor.nodes.time_resample_node import TimeResampleNode
    files, shifts = sequence
    proj = tmp_path / "proj"
    folders = []
    for name in ("camA__photos", "camB__photos"):
        d = proj / name
        d.mkdir(parents=True)
        for f in files:
            shutil.copy(f, d)
        folders.append(name)
    project_context.set_project_file_path(str(proj / "p.xlsx"))
    try:
        ys, xs = np.mgrid[300:600:60, 300:800:60]
        mesh = np.c_[xs.ravel(), ys.ravel()].astype(float)
        p0 = np.stack([mesh, mesh])
        tr = SurfaceMeshTrackerNode("t1", tk.Canvas(root))
        tr.build_body()
        tr.set_params({"folders": "\n".join(folders), "pattern": "*.png", "frames": "2:6", "search": "8",
                       "first_search": "20", "first_levels": "3", "neighbor_tol": "2"})
        inputs = {"img_pts_1": p0, "grid_shape_1": np.array(xs.shape, float)}
        assert tr.compute(inputs) == {}
        tr.run(headless=True)
        out = tr.compute(inputs)["tracks"]
        assert out["names"] == ["camA", "camB"] and out["cams"][0]["pts"].shape == (5, len(mesh), 2)
        assert np.nanmax(np.abs(out["cams"][1]["pts"][2] - (mesh + shifts[3]))) < 0.1
        assert os.path.isfile(tr.result_path())
        tr2 = SurfaceMeshTrackerNode("t2", tk.Canvas(root))         # reloads the saved result
        tr2.set_params(tr.get_params())
        assert tr2.compute(inputs)["tracks"]["cams"][0]["done"] == 5
        K = [[20000.0, 0, 550], [0, 20000, 450], [0, 0, 1]]
        cams = cp.stack([cp.pack((1100, 900), [0, 0, 0], [0, 0, 1000], K, np.zeros(5)),
                         cp.pack((1100, 900), [0, 0.3, 0], [-300, 0, 1000], K, np.zeros(5))])
        cmc = CameraMotionCorrectionNode("c1", tk.Canvas(root))
        cmc.build_body()
        fixed = [{"x": float(x), "y": float(y), "kind": "pick", "use": True, "flag": ""}
                 for x, y in ((150, 150), (950, 150), (150, 760), (950, 760), (550, 120), (550, 800))]
        cmc.set_params({"points": {"0": fixed, "1": fixed}, "template": "61", "search": "8", "first_search": "20",
                        "first_levels": "3"})
        cmc.compute({"tracks": out, "cam_params": cams})
        cmc.track_fixed(headless=True)
        res = cmc.compute({"tracks": out, "cam_params": cams})
        corr = res["tracks_out"]["cams"][0]["pts"]
        assert res["tracks_out"]["corrected"]
        assert np.nanmax(np.abs(corr - mesh)) < 0.15                # the image shift is removed
        assert res["motion"][0].shape == (5, 5)
        csv_path = proj / "timeline.csv"
        with open(csv_path, "w") as fh:
            fh.write("camera,photo,t,t_lo,t_hi,clock,source\n")
            for k in range(6):
                fh.write(f"camA,{k},{2.0 * k},,,,clock\ncamB,{k},{2.0 * k - 1.0},,,,clock\n")
        rs = TimeResampleNode("r1", tk.Canvas(root))
        rs.build_body()
        rs.set_params({"timeline_csv": "timeline.csv", "method": "linear"})
        o = rs.compute({"tracks": out})
        assert o["img_pts_1"].shape == (5, 2, len(mesh), 2) and np.allclose(o["t"], [2, 4, 6, 8, 10])
        x_b = out["cams"][1]["pts"][:, 0, 0]                        # camB at t = 3, 5, 7, 9 (photos 2..5)
        assert np.allclose(o["img_pts_1"][:3, 1, 0, 0], (x_b[:3] + x_b[1:4]) / 2)
        assert np.isnan(o["img_pts_1"][4, 1, 0, 0])                 # t = 10 after camB's last photo (9)
        assert np.allclose(o["grid_shape_1"], xs.shape)
        for node, ins in ((tr, inputs), (cmc, {"tracks": out, "cam_params": cams}), (rs, {"tracks": out})):
            win = tk.Toplevel(root)
            node.build_inspector(tk.Frame(win))
            root.update()
            win.destroy()
    finally:
        project_context.set_project_file_path(None)
