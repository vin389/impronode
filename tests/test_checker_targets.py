"""Checker targets (2 x 2 X-corners): detection and mapping between cameras."""

import cv2
import numpy as np

from node_editor import autopoints_engine as ap
from node_editor import checker_targets as ct

W, H = 1000, 800
SQ = 14                                   # square side of a target in the reference image (px)


def _scene(seed=0, markers=False):
    """A textured wall with a 6 x 5 grid of identical checker targets."""
    rng = np.random.default_rng(seed)
    t = rng.integers(60, 200, (H // 8, W // 8)).astype(np.uint8)
    img = cv2.GaussianBlur(cv2.resize(t, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 2.0)
    centres = []
    for gy in range(5):
        for gx in range(6):
            cx, cy = 120 + gx * 150, 110 + gy * 140
            img[cy - SQ:cy, cx - SQ:cx] = 20
            img[cy:cy + SQ, cx:cx + SQ] = 20
            img[cy - SQ:cy, cx:cx + SQ] = 235
            img[cy:cy + SQ, cx - SQ:cx] = 235
            centres.append((cx - 0.5, cy - 0.5))                 # where the four squares meet
    quads = []
    if markers:
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for mid, (x, y) in enumerate([(165, 155), (465, 435)]):     # between targets; modules ~ target squares
            m = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(d, mid, 60), 10, 10, 10, 10,
                                   cv2.BORDER_CONSTANT, value=255)
            img[y:y + 80, x:x + 80] = m
    return img, np.array(centres)


HOMS = [np.eye(3),
        np.array([[0.93, 0.06, 25.0], [-0.04, 0.96, 18.0], [0.00003, 0.00002, 1.0]]),
        np.array([[1.04, -0.05, -20.0], [0.03, 1.01, -12.0], [-0.00002, 0.00004, 1.0]])]


def _views(img):
    return [cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=128) for Hm in HOMS]


def _map(Hm, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), Hm).reshape(-1, 2)


def test_every_target_is_found_with_subpixel_accuracy_and_markers_are_excluded():
    img, centres = _scene(markers=True)
    for Hm, view in zip(HOMS, _views(img)):
        truth = _map(Hm, centres)
        raw = ct.detect_checker_targets(view, size=SQ)
        quads = [q for _i, q in ap.detect_aruco(view, "DICT_4X4_50")]
        assert len(quads) == 2
        pts = ct.drop_inside(raw, quads, 0.5 * SQ)
        d = np.min(np.linalg.norm(pts[:, None] - truth[None], axis=2), axis=1)
        assert len(pts) == len(truth) and d.max() < 0.3, (len(pts), d.max())


def _check_tracks(tracks, centres, min_n):
    good = 0
    for t in tracks:
        ids = []
        for c, p in t.items():
            truth = _map(HOMS[c], centres)
            ids.append(int(np.argmin(np.linalg.norm(truth - np.array(p), axis=1))))
        good += len(set(ids)) == 1
    assert good == len(tracks) and len(tracks) >= min_n, (good, len(tracks))


def test_identical_targets_are_mapped_by_their_context():
    img, centres = _scene(1)
    res = ct.find_common_targets(_views(img), size=SQ, context=6.0)
    _check_tracks(res["tracks"], centres, 25)


def test_mapped_points_predict_where_a_target_is():
    img, centres = _scene(2)
    views = _views(img)
    rng = np.random.default_rng(5)                         # a few points already mapped (e.g. ArUco / features)
    known = rng.uniform([50, 50], [W - 50, H - 50], size=(10, 2))
    mapped = {(a, b): (_map(HOMS[a], known), _map(HOMS[b], known)) for a in range(3) for b in range(a + 1, 3)}
    res = ct.find_common_targets(views, size=SQ, mapped=mapped, radius=40)
    _check_tracks(res["tracks"], centres, 29)
    assert sum(len(t) == 3 for t in res["tracks"]) >= 28
