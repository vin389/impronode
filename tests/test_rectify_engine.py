"""Metric rectification engine (node_editor/rectify_engine.py), plane."""

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from node_editor import rectify_engine as re_

K = np.array([[2000.0, 0, 960], [0, 2000, 540], [0, 0, 1]])
D = np.array([-0.05, 0.01, 0, 0, 0])
RV, TV = np.array([0.05, -0.1, 0.02]), np.array([-400.0, -300, 3000])
CAM = (K, D, RV, TV, (1920, 1080))
SET = {"anchor": 0, "primary": "x", "ppair": (0, 2), "spair": (0, 1), "correction": "primary"}


def _rot(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, float) * math.radians(deg))[0]


def _wall(R=np.eye(3), t=np.zeros(3)):
    """P1 origin, P2 up (y), P3 right (x), P4 / P5 more points; plane z = 0."""
    q = np.array([[0, 0, 0], [0, 800, 0], [1000, 0, 0], [1000, 800, 0], [500, 400, 0]], float)
    return q @ R.T + t


def test_axes_frame_keeps_the_chosen_axis_and_is_right_handed():
    X = _wall()
    X[1] += [60, 0, 0]                                   # P1 -> P2 leans 4.3 deg: not perpendicular to x
    for primary, corr in (("x", "primary"), ("x", "secondary"), ("y", "primary"), ("x", "split")):
        R = re_.axes_frame(X, primary, (0, 2) if primary == "x" else (0, 1),
                           (0, 1) if primary == "x" else (0, 2), corr)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.linalg.det(R) > 0.999
        px, py = (X[2] - X[0]) / np.linalg.norm(X[2] - X[0]), (X[1] - X[0]) / np.linalg.norm(X[1] - X[0])
        if corr == "split":
            assert abs(math.acos(R[:, 0] @ px) - math.acos(R[:, 1] @ py)) < 1e-9   # half each
        elif (corr == "primary") == (primary == "x"):
            assert np.allclose(R[:, 0], px)               # x exactly on P1 -> P3
        else:
            assert np.allclose(R[:, 1], py)               # y exactly on P1 -> P2
    with pytest.raises(ValueError):
        re_.axes_frame(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]]), "x", (0, 2), (0, 1))


def test_pose_follows_the_points_and_the_anchor_stays_on_its_pixel():
    ref = re_.setup_reference(_wall(), SET)
    roi = re_.roi_from_points(ref["q"], 0.1)
    g = re_.grid(roi, 0.5)
    assert g["roi"][0] <= -100 + 1 and g["roi"][1] >= 1100 - 1
    Rm, tm = _rot([0.2, 1, 0.1], 7.0), np.array([30.0, -12, 45])      # the specimen moves (rigidly)
    for X, rot in ((_wall(), np.eye(3)), (_wall(Rm, tm), Rm)):
        pose = re_.pose_for_photo(X, ref)
        assert np.allclose(pose["O"], X[0]) and np.allclose(pose["R"], rot, atol=1e-9)
        mx, my = re_.remap_maps(pose["O"], pose["R"], g, CAM)
        # the pixel of surface point (a1, a2) shows that point's projection
        for a1, a2 in ((0, 0), (1000, 0), (250, 600)):
            j, i = g["col0"] + round(a1 * g["ppx"]), g["row0"] - round(a2 * g["ppx"])
            P = X[0] + a1 * pose["R"][:, 0] + a2 * pose["R"][:, 1]
            p, _ = cv2.projectPoints(P[None], RV, TV, K, D)
            assert np.allclose([mx[i, j], my[i, j]], p.ravel(), atol=1e-3)
    # the camera is on the -z side (x right, y up as seen from +z): the image would be mirrored
    assert not re_.faces_camera(pose["O"], pose["R"], CAM)
    assert re_.faces_camera(pose["O"], pose["R"] * [1, -1, -1], CAM)


def test_outliers_are_left_out_and_axis_point_failure_is_flagged_or_falls_back():
    ref = re_.setup_reference(_wall(), SET)
    X = _wall()
    X[4] += [0, 0, 80]                                    # P5: a tracking failure
    pose = re_.pose_for_photo(X, ref, threshold=5.0)
    assert pose["excluded"] == [4] and not pose["flagged"] and pose["residual"][4] > 50
    X = _wall(_rot([0, 0, 1], 3.0))
    X[2] += [0, 90, 0]                                    # P3 (defines x) failed
    warn = re_.pose_for_photo(X, ref, threshold=5.0)
    assert warn["flagged"] and 2 in warn["excluded"] and "P3" in warn["warnings"][0]
    assert not np.allclose(warn["R"], _rot([0, 0, 1], 3.0), atol=1e-3)           # axes from the bad P3
    fb = re_.pose_for_photo(X, ref, threshold=5.0, fallback=True)
    assert fb["method"] == "rigid (fallback)" and np.allclose(fb["R"], _rot([0, 0, 1], 3.0), atol=1e-9)
    rig = re_.pose_for_photo(_wall(_rot([1, 0, 0], 4.0)), ref, mode="rigid")
    assert np.allclose(rig["R"], _rot([1, 0, 0], 4.0), atol=1e-9)
    no_anchor = _wall()
    no_anchor[0] = np.nan
    assert re_.pose_for_photo(no_anchor, ref)["O"] is None


def test_ppx_estimate_and_rect_params():
    ref = re_.setup_reference(_wall(), SET)
    roi = re_.roi_from_points(ref["q"], 0.0)
    est = re_.estimate_ppx(np.zeros(3), ref["R0"], roi, [CAM[:4]])
    assert 0.5 < est < 0.8                                # ~2000 px focal / 3000 mm distance
    g = re_.grid(roi, est)
    rp = re_.rect_params(g)
    assert np.allclose(re_.pixel_to_surface([[g["col0"], g["row0"]]], rp), 0)


WALL = Path(r"D:/yuansen/ImPro/improMeasure/examples/2022rcwall")


@pytest.mark.skipif(not WALL.exists(), reason="wall example data not on this computer")
def test_same_maps_as_the_wall_monitor_v4_formula():
    from node_editor.nodes.stereo_triangulation_node import triangulate_views
    cams, pts = [], []
    for side in ("L", "R"):
        c = np.loadtxt(WALL / "calib" / f"Specimen03_Sony_{side}_20220321_101202_camera.txt")
        cams.append((c[8:17].reshape(3, 3), c[17:], c[2:5], c[5:8], (int(c[0]), int(c[1]))))
        with open(WALL / f"Sony_{side}_ctrlp.txt") as f:
            pts.append(np.loadtxt((x.replace(",", " ") for x in f))[:, :2])
    X, _rep, err = triangulate_views([c[:4] for c in cams], np.array(pts))
    assert np.nanmax(np.abs(err)) < 5
    ref = re_.setup_reference(X, SET)                     # v4: x = P1 -> P3, z(up) = P1 -> P2, keep x
    pose = re_.pose_for_photo(X, ref)
    g = re_.grid(re_.roi_from_points(ref["q"], 0.1), 1.0)
    mx, my = re_.remap_maps(pose["O"], pose["R"], g, cams[0])
    # v4 (icf_wallMonitor_v4.py lines 642-742), with its P1 pixel = our anchor pixel
    vecx = (X[2] - X[0]) / np.linalg.norm(X[2] - X[0])
    vecz = (X[1] - X[0]) / np.linalg.norm(X[1] - X[0])
    vecy = np.cross(vecz, vecx)
    vecy /= np.linalg.norm(vecy)
    vecz = np.cross(vecx, vecy)
    ppx, ix, iy = g["ppx"], g["col0"], g["row0"]
    roi2_3 = X[0] - ix / ppx * vecx + iy / ppx * vecz
    m0, m1 = np.meshgrid(range(g["W"]), range(g["H"]))
    grid3d = np.stack([m0.ravel(), m1.ravel()]).T @ np.array([vecx / ppx, -vecz / ppx]) + roi2_3
    K, Dd, rv, tv, _s = cams[0]
    p, _ = cv2.projectPoints(grid3d, rv, tv, K, Dd)
    p = p.reshape(g["H"], g["W"], 2)
    ok = mx >= 0
    assert ok.mean() > 0.9
    assert np.abs(mx[ok] - p[..., 0][ok]).max() < 1e-2 and np.abs(my[ok] - p[..., 1][ok]).max() < 1e-2


def _column(rho=300.0, n=8, tilt_deg=0.0):
    """Points on a vertical (world y) cylinder of radius rho, axis at z = -rho
    (the -z side of the frame y up, x right: 'convex'); the anchor P1 at the
    origin."""
    rng = np.random.default_rng(3)
    th = np.concatenate([[0.0, 0.0, 0.6], rng.uniform(-0.8, 0.8, n - 3)])
    h = np.concatenate([[0.0, 900.0, 0.0], rng.uniform(0, 900, n - 3)])
    P = np.column_stack([rho * np.sin(th), h, -rho * (1 - np.cos(th))])     # bulging towards -z (the camera)
    return P @ _rot([0, 0, 1], tilt_deg).T


CSET = {"anchor": 0, "primary": "y", "ppair": (0, 1), "spair": (0, 2), "correction": "primary"}


def test_cylinder_fit_and_maps_unroll_by_arc_length():
    P = _column()
    ref = re_.setup_reference(P, CSET)
    m, rms = re_.fit_cylinder(ref["q"], "y")
    assert rms < 1e-6 and m.radius == pytest.approx(300.0, rel=1e-6)
    assert abs(abs(m.u @ [0, 1, 0]) - 1) < 1e-9
    a = m.params(ref["q"])
    assert np.allclose(a[0], 0) and a[2][0] == pytest.approx(300 * 0.6, rel=1e-6)    # arc length
    assert np.allclose(m.distance(ref["q"]), 0, atol=1e-6)
    # given radius, axis not tilted: 3 points are enough
    m3, _ = re_.fit_cylinder(ref["q"][:3], "y", radius=300.0, fit_tilt=False)
    assert np.allclose(m3.c, m.c, atol=1e-6)
    with pytest.raises(ValueError):
        re_.fit_cylinder(ref["q"][:3], "y")                        # 5 unknowns, 3 points
    # the map: pixel (s, h) -> that point of the (moved) column
    Rm, tm = _rot([0.1, 1, 0], 5.0), np.array([15.0, 4, -8])
    X = P @ Rm.T + tm
    pose = re_.pose_for_photo(X, ref)
    roi = re_.roi_from_points(ref["q"], 0.1, m)
    g = re_.grid(roi, 0.4)
    cam = (K, D, np.array([0.0, 0, 0]), np.array([-80.0, -450, 2500]), (1920, 1080))
    mx, my = re_.remap_maps(pose["O"], pose["R"], g, cam, model=m)
    for i_pt in (0, 2, 4):
        j, i = (np.round(np.array([g["col0"], g["row0"]]) + np.array([1, -1]) * a[i_pt] * g["ppx"])).astype(int)
        s_h = np.array([(j - g["col0"]) / g["ppx"], (g["row0"] - i) / g["ppx"]])
        Pw = re_.to_world(pose["O"], pose["R"], m.local(*s_h))
        p, _ = cv2.projectPoints(Pw[None], cam[2], cam[3], K, D)
        assert np.allclose([mx[i, j], my[i, j]], p.ravel(), atol=1e-3)
    assert not re_.faces_camera(pose["O"], pose["R"], cam, m)      # camera on the -z side: mirrored (as in the plane test)
    assert 0.6 < re_.estimate_ppx(pose["O"], pose["R"], roi, [cam[:4]], m) < 0.9


def test_cylinder_with_tilted_axis_and_worker_task(tmp_path):
    P = _column(tilt_deg=4.0)
    ref = re_.setup_reference(P, CSET)                             # y from P1 -> P2: along the tilted axis
    m, rms = re_.fit_cylinder(ref["q"], "y")
    assert m.radius == pytest.approx(300.0, rel=1e-5) and "cylinder" in m.describe()
    pose = re_.pose_for_photo(P, ref)
    g = re_.grid(re_.roi_from_points(ref["q"], 0.0, m), 0.3)
    cam = (K, D, np.array([0.0, 0, 0]), np.array([-80.0, -450, 2500]), (1920, 1080))
    src = tmp_path / "in.png"
    cv2.imwrite(str(src), np.full((1080, 1920, 3), 77, np.uint8))
    out = re_.rectify_task({"O": pose["O"], "R": pose["R"], "g": g, "cam": cam, "model": m,
                            "interp": cv2.INTER_LINEAR, "pairs": [(str(src), str(tmp_path / "o" / "r.png"))]})
    assert out[0][1] == "" and cv2.imread(out[0][0]).shape[:2] == (g["H"], g["W"])
