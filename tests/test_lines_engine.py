"""Lines / edges: detection, merging, and points ON the real (distorted) edge."""

import cv2
import numpy as np

from node_editor import lines_engine as le

W, H = 900, 700
K = np.array([[700.0, 0, W / 2], [0, 700.0, H / 2], [0, 0, 1]])
D = np.array([-0.25, 0.05, 0, 0, 0])


def _ideal():
    """Straight lines in an undistorted image: a step edge (y = 160), a thin
    dark line (x = 200) and a bright band edge (y = 560)."""
    img = np.full((H, W), 200, np.uint8)
    img[:160, :] = 60                                      # step edge at y = 159.5
    img[:, 199:202] = 20                                   # thin dark line, centre x = 200
    img[560:, 300:] = 90
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def _distorted(ideal):
    """The image a camera with K, D sees (barrel distortion)."""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).reshape(-1, 1, 2)
    und = cv2.undistortPointsIter(pts, K, D, None, K, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-6))
    m = und.reshape(H, W, 2)
    return cv2.remap(ideal, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=200)


def _true_curve(p0, p1, n=2000):
    """The distorted image of the straight ideal line p0 - p1 (px)."""
    t = np.linspace(0, 1, n)[:, None]
    ideal = np.asarray(p0, float) * (1 - t) + np.asarray(p1, float) * t
    norm = cv2.undistortPoints(ideal.reshape(-1, 1, 2), K, None).reshape(-1, 2)        # ideal px -> normalized
    obj = np.column_stack([norm, np.ones(len(norm))])
    px, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), K, D)
    return px.reshape(-1, 2)


def _dist_to_curve(pts, curve):
    return np.min(np.linalg.norm(pts[:, None] - curve[None], axis=2), axis=1)


def _pick(segs, x, y):
    return segs[int(np.argmin([le.segment_distance(s, x, y) for s in segs]))]


def test_points_follow_the_bent_edge_not_the_straight_segment():
    img = _distorted(_ideal())
    for method in ("lsd", "hough"):
        segs = le.merge_segments(le.detect_segments(img, method, min_length=60), min_length=60)
        assert len(segs)
        curve = _true_curve((0, 159.5), (899, 159.5))       # the step edge (whole width)
        mid = curve[len(curve) // 2]
        seg = _pick(segs, *mid)
        assert le.segment_distance(seg, *mid) < 10, method          # the chord of a bent edge: off by its sagitta
        pts = le.sample_segment(img, seg, n=15, kind="edge", search=12)
        assert len(pts) >= 13
        assert _dist_to_curve(pts, curve).max() < 0.3, (method, _dist_to_curve(pts, curve).max())
        chord = pts[-1] - pts[0]
        dev = np.abs(np.cross(chord / np.linalg.norm(chord), pts - pts[0]))
        assert dev.max() > 1.0                                 # really bent: the distortion is kept


def test_thin_dark_line_centre():
    img = _distorted(_ideal())
    segs = le.merge_segments(le.detect_segments(img, "lsd", min_length=60), min_length=60)
    curve = _true_curve((200, 140), (200, 699))
    mid = curve[len(curve) // 2]
    seg = _pick(segs, *mid)
    pts = le.sample_segment(img, seg, n=12, kind="dark", search=8)
    assert len(pts) >= 10 and _dist_to_curve(pts, curve).max() < 0.35


def test_merge_joins_pieces_of_one_edge():
    pieces = np.array([[0, 100, 200, 101], [220, 101.2, 400, 102], [0, 300, 380, 300]])
    m = le.merge_segments(pieces, angle_deg=3, dist=3, gap=30, min_length=50)
    assert len(m) == 2 and np.hypot(m[0, 2] - m[0, 0], m[0, 3] - m[0, 1]) > 390
