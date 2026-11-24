# node_editor/autopoints_engine.py
"""
Common points found automatically in the images of several cameras (no Tk;
used by Camera Calibration 2, Detect tab and Matches view).

ArUco markers
    Printed square markers with an ID: the same ID is the same physical
    marker in every camera, so they never mismatch. A marker gives its
    CENTRE (intersection of the diagonals = the true centre of the square
    under perspective) or its 4 CORNERS (sub-pixel refined).

Natural features (SIFT)
    1. SIFT keypoints per camera, inside an optional box, on a copy shrunk
       to 'max width' (coordinates scaled back).
    2. Every camera pair: nearest neighbours with Lowe's ratio test, kept
       only when mutual (A's best in B is B's best in A).
    3. Geometric check per pair: fundamental matrix by RANSAC (on
       undistorted pixel coordinates when the cameras' K, D are known);
       matches off their epipolar line by more than 'epipolar px' are
       dropped.
    4. Tracks: pair matches are joined across cameras (union-find); a track
       with two different keypoints of the same camera is contradictory
       and dropped.
    5. Selection: tracks seen by more cameras first, spread over the image
       (a grid, round robin), at most 'n' of them.
    The tracks are SUGGESTIONS: wide angles between the cameras and
    repeated texture give wrong matches -- they are checked by the user.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

ARUCO_DICTS = ("DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
               "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_5X5_1000",
               "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000",
               "DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000",
               "DICT_ARUCO_ORIGINAL", "DICT_APRILTAG_16h5", "DICT_APRILTAG_25h9",
               "DICT_APRILTAG_36h10", "DICT_APRILTAG_36h11")


def to_gray(img) -> np.ndarray | None:
    if img is None:
        return None
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = cv2.normalize(a.astype(np.float64), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return a if a.ndim == 2 else cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2GRAY)


# ── ArUco ──────────────────────────────────────────────────────────────────

def marker_center(quad) -> np.ndarray:
    """Intersection of the diagonals (corner 0-2 with corner 1-3)."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    h = lambda a: np.array([a[0], a[1], 1.0])                     # noqa: E731
    pt = np.cross(np.cross(h(q[0]), h(q[2])), np.cross(h(q[1]), h(q[3])))
    return q.mean(axis=0) if abs(pt[2]) < 1e-12 else pt[:2] / pt[2]


def detect_aruco(img, dict_name: str) -> list:
    """[(marker id, (4, 2) corners)] found in the image."""
    gray = to_gray(img)
    if gray is None:
        return []
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _rej = cv2.aruco.ArucoDetector(dictionary, params).detectMarkers(gray)
    if ids is None:
        return []
    return [(int(i), np.asarray(c, np.float64).reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]


def aruco_name(dict_name: str, marker_id: int, corner: int | None = None) -> str:
    short = dict_name.replace("DICT_", "")
    return f"ARUCO_{short}_ID{marker_id}" + ("" if corner is None else f"_C{corner + 1}")


def aruco_points(img, dict_name: str, mode: str = "center") -> dict:
    """{point name: (u, v)}: one per marker (centre) or four (corners)."""
    out = {}
    for mid, q in detect_aruco(img, dict_name):
        if mode == "corners":
            for k in range(4):
                out[aruco_name(dict_name, mid, k)] = (float(q[k, 0]), float(q[k, 1]))
        else:
            c = marker_center(q)
            out[aruco_name(dict_name, mid)] = (float(c[0]), float(c[1]))
    return out


# ── natural features ───────────────────────────────────────────────────────

def detect_features(img, box=None, max_width: int = 2000, max_kp: int = 4000) -> tuple:
    """(points (N, 2) full-image px, SIFT descriptors (N, 128) float32)."""
    gray = to_gray(img)
    if gray is None:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    h, w = gray.shape
    s = min(1.0, max_width / float(w)) if max_width > 0 else 1.0
    small = cv2.resize(gray, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                       interpolation=cv2.INTER_AREA) if s < 1.0 else gray
    mask = None
    if box is not None:
        u0, v0, u1, v1 = (float(x) * s for x in box)
        mask = np.zeros(small.shape, np.uint8)
        mask[max(0, int(v0)):max(0, int(math.ceil(v1))), max(0, int(u0)):max(0, int(math.ceil(u1)))] = 255
    sift = cv2.SIFT_create(nfeatures=int(max_kp))
    kps, desc = sift.detectAndCompute(small, mask)
    if desc is None or not kps:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    pts = np.array([kp.pt for kp in kps], np.float64) / s
    return pts, desc.astype(np.float32)


def match_pair(da: np.ndarray, db: np.ndarray, ratio: float = 0.75) -> np.ndarray:
    """(M, 2) index pairs (i in a, j in b): ratio test, mutual."""
    if len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), np.int64)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def best(x, y):
        out = {}
        for m in bf.knnMatch(x, y, k=2):
            if len(m) == 2 and m[0].distance < ratio * m[1].distance:
                out[m[0].queryIdx] = m[0].trainIdx
        return out
    ab, ba = best(da, db), best(db, da)
    pairs = [(i, j) for i, j in ab.items() if ba.get(j) == i]
    return np.array(pairs, np.int64).reshape(-1, 2)


def _undistorted(pts, K, D):
    if K is None or len(pts) == 0:
        return np.asarray(pts, np.float64)
    K = np.asarray(K, np.float64)
    return cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), K,
                               np.asarray(D, np.float64), P=K).reshape(-1, 2)


def verify_pair(pa, pb, thr_px: float = 2.0, Ka=None, Da=None, Kb=None, Db=None) -> np.ndarray:
    """Inlier mask of the matched points by a RANSAC fundamental matrix."""
    pa, pb = np.asarray(pa, np.float64), np.asarray(pb, np.float64)
    if len(pa) < 8:
        return np.zeros(len(pa), bool)
    ua, ub = _undistorted(pa, Ka, Da), _undistorted(pb, Kb, Db)
    F, mask = cv2.findFundamentalMat(ua, ub, cv2.FM_RANSAC, float(thr_px), 0.999)
    if F is None or mask is None:
        return np.zeros(len(pa), bool)
    return mask.ravel().astype(bool)


def build_tracks(n_cams: int, pair_matches: dict) -> list:
    """pair_matches {(a, b): (M, 2) keypoint index pairs} -> tracks
    [{camera: keypoint index}] seen by 2+ cameras, without contradictions."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (a, b), m in pair_matches.items():
        for i, j in m:
            ra, rb = find((a, int(i))), find((b, int(j)))
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    tracks = []
    for nodes in groups.values():
        cams = [c for c, _k in nodes]
        if len(set(cams)) != len(cams) or len(cams) < 2:
            continue                                    # two keypoints of one camera: contradictory
        tracks.append({c: k for c, k in nodes})
    return tracks


def select_tracks(tracks: list, pts: list, sizes: list, n_max: int, grid: int = 8) -> list:
    """At most n_max tracks: more cameras first, spread over the image of
    their first camera (grid cells taken in turns)."""
    if len(tracks) <= n_max:
        return list(tracks)
    by_n = {}
    for t in tracks:
        by_n.setdefault(len(t), []).append(t)
    out = []
    for n in sorted(by_n, reverse=True):
        cells = {}
        for t in by_n[n]:
            c0 = min(t)
            u, v = pts[c0][t[c0]]
            w, h = sizes[c0]
            cells.setdefault((min(grid - 1, int(grid * u / max(w, 1))), min(grid - 1, int(grid * v / max(h, 1)))),
                             []).append(t)
        queues = list(cells.values())
        while queues and len(out) < n_max:
            for q in list(queues):
                if not q:
                    queues.remove(q)
                    continue
                out.append(q.pop(0))
                if len(out) >= n_max:
                    break
        if len(out) >= n_max:
            break
    return out


def find_common_features(images: list, boxes: list | None = None, cams_K: list | None = None,
                         n_max: int = 200, ratio: float = 0.75, thr_px: float = 2.0, max_width: int = 2000,
                         max_kp: int = 4000, progress=None, cancelled=None) -> dict:
    """Common feature points of several cameras' images (None = no image).
    Returns {"tracks": [{camera: (u, v)}], "pairs": {(a, b): inliers},
    "keypoints": [count per camera]}."""
    n = len(images)
    boxes = boxes or [None] * n
    cams_K = cams_K or [(None, None)] * n
    pts, desc, sizes = [], [], []
    steps = n + n * (n - 1) // 2
    done = 0
    for c, img in enumerate(images):
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")
        if progress is not None:
            progress(done, steps, f"SIFT features of camera {c + 1} ...", None)
        t0 = time.perf_counter()
        p, d = detect_features(img, boxes[c], max_width, max_kp) if img is not None else (np.zeros((0, 2)), None)
        dt = max(time.perf_counter() - t0, 1e-6)
        pts.append(p)
        desc.append(d)
        a = np.asarray(img) if img is not None else None
        sizes.append((a.shape[1], a.shape[0]) if a is not None else (1, 1))
        done += 1
        if progress is not None:
            mpx = sizes[-1][0] * sizes[-1][1] / 1e6
            progress(done, steps, f"features of camera {c + 1}: {len(p)}",
                     f"SIFT: {mpx / dt:.1f} Mpx/s, {len(p) / dt:.0f} keypoints/s")
    pair_matches, pair_info = {}, {}
    for a in range(n):
        for b in range(a + 1, n):
            if cancelled is not None and cancelled():
                raise InterruptedError("cancelled")
            m = np.zeros((0, 2), np.int64)
            if progress is not None:
                progress(done, steps, f"matching cameras {a + 1} - {b + 1} ...", None)
            t0 = time.perf_counter()
            if desc[a] is not None and desc[b] is not None and len(pts[a]) and len(pts[b]):
                m = match_pair(desc[a], desc[b], ratio)
                if len(m):
                    ok = verify_pair(pts[a][m[:, 0]], pts[b][m[:, 1]], thr_px, cams_K[a][0], cams_K[a][1],
                                     cams_K[b][0], cams_K[b][1])
                    m = m[ok]
            pair_matches[(a, b)] = m
            pair_info[(a, b)] = int(len(m))
            done += 1
            if progress is not None:
                dt = max(time.perf_counter() - t0, 1e-6)
                cmp_ = len(pts[a]) * len(pts[b]) * 2                    # both directions (mutual check)
                progress(done, steps, f"cameras {a + 1} - {b + 1}: {len(m)} verified matches",
                         f"matching: {cmp_ / dt / 1e6:.1f} M descriptor comparisons/s")
    tracks = build_tracks(n, pair_matches)
    tracks = select_tracks(tracks, pts, sizes, int(n_max))
    return {"tracks": [{c: (float(pts[c][k][0]), float(pts[c][k][1])) for c, k in t.items()} for t in tracks],
            "pairs": pair_info, "keypoints": [int(len(p)) for p in pts]}
