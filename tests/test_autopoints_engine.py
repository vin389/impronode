"""Automatic common points: ArUco markers and SIFT feature tracks."""

import cv2
import numpy as np

from node_editor import autopoints_engine as ap

W, H = 900, 700


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 255, (H // 6, W // 6)).astype(np.uint8)
    t = cv2.resize(t, (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(t, (0, 0), 1.2)


def _with_markers(img, dict_name="DICT_4X4_50"):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    out = img.copy()
    placed = {}
    for mid, (x, y) in enumerate([(100, 100), (650, 120), (380, 480)]):
        m = cv2.aruco.generateImageMarker(d, mid, 120)
        m = cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        out[y:y + 160, x:x + 160] = m
        placed[mid] = (x + 80.0 - 0.5, y + 80.0 - 0.5)       # marker centre (pixel centres)
    return out, placed


HOMS = [np.eye(3),
        np.array([[0.92, 0.08, 30.0], [-0.05, 0.95, 20.0], [0.00004, 0.00002, 1.0]]),
        np.array([[1.05, -0.06, -25.0], [0.04, 1.02, -15.0], [-0.00003, 0.00005, 1.0]])]


def _views(img):
    return [cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=128) for Hm in HOMS]


def _map(Hm, uv):
    p = cv2.perspectiveTransform(np.array([[uv]], np.float64), Hm)
    return p[0, 0]


def test_aruco_centres_and_corners_in_every_view():
    base, placed = _with_markers(_texture())
    for Hm, view in zip(HOMS, _views(base)):
        pts = ap.aruco_points(view, "DICT_4X4_50", "center")
        assert set(pts) == {ap.aruco_name("DICT_4X4_50", i) for i in range(3)}
        for mid, c in placed.items():
            assert np.linalg.norm(np.array(pts[ap.aruco_name("DICT_4X4_50", mid)]) - _map(Hm, c)) < 1.0
        corners = ap.aruco_points(view, "DICT_4X4_50", "corners")
        assert len(corners) == 12 and "ARUCO_4X4_50_ID2_C4" in corners


def test_feature_tracks_are_correct_and_spread():
    views = _views(_texture(1))
    res = ap.find_common_features(views, n_max=150, ratio=0.75, thr_px=2.0)
    tracks = res["tracks"]
    assert 50 <= len(tracks) <= 150 and all(n > 100 for n in res["keypoints"])
    bad = 0
    for t in tracks:
        cams = sorted(t)
        ref = np.linalg.solve(HOMS[cams[0]], np.append(t[cams[0]], 1.0))
        for c in cams[1:]:
            q = HOMS[c] @ ref
            if np.linalg.norm(q[:2] / q[2] - np.array(t[c])) > 3.0:
                bad += 1
    assert bad <= 0.02 * len(tracks), bad
    assert sum(len(t) == 3 for t in tracks) > 0.5 * len(tracks)       # most seen by all three
    u = np.array([t[min(t)][0] for t in tracks])
    assert u.min() < 0.2 * W and u.max() > 0.8 * W                      # spread over the image


def test_box_limits_the_features_and_contradictions_are_dropped():
    views = _views(_texture(2))
    pts, _d = ap.detect_features(views[0], box=(100, 100, 400, 300))
    assert len(pts) and pts[:, 0].min() >= 99 and pts[:, 0].max() <= 401 and pts[:, 1].max() <= 301
    tracks = ap.build_tracks(3, {(0, 1): np.array([[0, 5], [1, 6]]), (1, 2): np.array([[5, 9], [6, 9]])})
    assert tracks == []                                                 # camera 2 kp 9 joins two tracks
