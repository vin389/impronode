# node_editor/checker_targets.py
"""
Checker targets: printed / painted squares of 2 x 2 black and white squares
whose point is the CENTRE, where the four squares meet -- an X-corner (a
saddle point of the grey levels, the same kind of corner as the inner
corners of a calibration chessboard). In photogrammetry they are also called
checkerboard, quadrant or X-corner targets. No Tk; used by Camera
Calibration 2 (Detect tab).

Detection (detect_checker_targets)
    1. Saddle response -det(Hessian) of the image smoothed by size / 4;
       its local maxima are candidates.
    2. Ring test at radii 0.5 and 0.8 x size: enough contrast, exactly 4
       dark / bright changes around the circle, each part at least 45
       degrees (a square seen from its corner, not a thin line), two flat
       colours, point symmetry (the opposite side looks the same), and
       STRAIGHT boundaries: the crossings are at the same angles on both
       circles and opposite ones 180 degrees apart, and SOLID squares: along
       each square's diagonal the grey level keeps its side out to 1.05 x
       size (16 samples, 1 may disagree) --
       straight edges, blobs, painted lines and texture fail it. Scales
       0.7, 1 and 1.4 x size are tried.
    3. Sub-pixel refinement (cv2.cornerSubPix), duplicates merged.

Mapping between cameras (match_targets)
    All targets look alike (no ID), so they are told apart by
      * CONTEXT: a SIFT descriptor of a window 'context' x size around the
        target (wall texture, cracks, bolts near it), and
      * GEOMETRY from points already mapped in both cameras (ArUco markers,
        accepted features, points clicked by hand): the epipolar line
        (fundamental matrix, >= 8 points) and a PREDICTED position from a
        local homography of the mapped points around the target (>= 3):
        a target may only match within 'radius' px of the prediction.
    The best candidate must be clearly better than the second (ratio) and
    the choice mutual. Without mapped points the descriptors alone decide,
    checked by a RANSAC fundamental matrix of the matches.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from node_editor.autopoints_engine import build_tracks, to_gray

RING_N = 32


def _ring_samples(gray_f: np.ndarray, pts: np.ndarray, r: float) -> np.ndarray:
    """(N, RING_N) grey values on a circle of radius r around each point."""
    a = np.linspace(0, 2 * np.pi, RING_N, endpoint=False)
    mx = (pts[:, 0:1] + r * np.cos(a)[None]).astype(np.float32)
    my = (pts[:, 1:2] + r * np.sin(a)[None]).astype(np.float32)
    return cv2.remap(gray_f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _is_x_corner(v: np.ndarray, min_contrast: float) -> np.ndarray:
    lo, hi = v.min(axis=1), v.max(axis=1)
    ok = (hi - lo) >= min_contrast
    s = v > ((lo + hi) / 2.0)[:, None]
    ok &= np.sum(s != np.roll(s, 1, axis=1), axis=1) == 4
    c = v - v.mean(axis=1, keepdims=True)
    den = np.sum(c * c, axis=1) + 1e-9
    half = np.sum(c * np.roll(c, RING_N // 2, axis=1), axis=1) / den
    quarter = np.sum(c * np.roll(c, RING_N // 4, axis=1), axis=1) / den
    ok &= (half > 0.7) & (quarter < -0.3)
    # Two flat colours with sharp changes (printed squares), not a smooth
    # saddle of texture: most samples are near the darkest or the brightest.
    rng = np.maximum(hi - lo, 1e-9)[:, None]
    near = (np.abs(v - lo[:, None]) < 0.25 * rng) | (np.abs(v - hi[:, None]) < 0.25 * rng)
    ok &= near.mean(axis=1) >= 0.75
    # Each of the 4 parts is a SQUARE seen from its corner: about 90 degrees
    # of the circle (45 .. 135 under perspective). A thin painted line or a
    # crack crossing the circle covers only a narrow arc.
    min_run = int(round(RING_N * 45.0 / 360.0))
    for i in np.flatnonzero(ok):
        row = s[i]
        start = int(np.flatnonzero(row != np.roll(row, 1))[0])
        r = np.roll(row, -start)
        edges = np.flatnonzero(r != np.roll(r, 1)).tolist() + [RING_N]
        if min(b - a for a, b in zip(edges[:-1], edges[1:])) < min_run:
            ok[i] = False
    return ok


def _crossings(v: np.ndarray) -> np.ndarray:
    """Angles (deg, sorted) where the ring crosses the mid grey level."""
    mid = (v.min() + v.max()) / 2.0
    d = v - mid
    out = []
    for j in range(RING_N):
        a, b = d[j - 1], d[j]
        if (a > 0) != (b > 0):
            frac = a / (a - b) if a != b else 0.5
            out.append(((j - 1 + frac) % RING_N) * 360.0 / RING_N)
    return np.sort(np.array(out))


def _straight_boundaries(v_small: np.ndarray, v_large: np.ndarray, tol: float = 25.0) -> bool:
    """A checker target's black / white boundaries are two straight lines
    through its centre: on a small and a large circle the 4 crossings are at
    the SAME angles, and opposite crossings are 180 degrees apart. Bends,
    ends and junctions of painted lines are not."""
    a, b = _crossings(v_small), _crossings(v_large)
    if len(a) != 4 or len(b) != 4:
        return False

    def circ(x):
        return np.abs((x + 180.0) % 360.0 - 180.0)
    if max(circ(a[2] - a[0] - 180.0), circ(a[3] - a[1] - 180.0)) > tol:
        return False
    return min(np.max(circ(a - np.roll(b, k))) for k in range(4)) <= tol


SCALES = (0.7, 1.0, 1.4)             # targets of about 0.5 .. 2 x the given size are found


SOLID_RADII = (0.3, 0.55, 0.8, 1.05)  # x size: where the solidity test samples along each square's diagonal
SOLID_MISSES = 1                       # samples of the 16 that may disagree (noise, a blurred print)


def _solid_squares(g_smooth: np.ndarray, pts: np.ndarray, size: float, allow: int = SOLID_MISSES) -> np.ndarray:
    """Solidity test: a checker target's four parts are SOLID squares, so
    along the diagonal of each (the bisector between two crossings of the
    0.8 x size ring) the grey level keeps its side -- dark stays dark, bright
    stays bright -- out to about 1.4 x size (the square's corner). Sampled at
    0.3, 0.55, 0.8 and 1.05 x size on each of the 4 diagonals (16 samples);
    at most `allow` may disagree. Junctions and bends of painted lines,
    cracks or texture (lines a few px wide) fail it: their 'dark parts' end
    after the line's width."""
    out = np.zeros(len(pts), bool)
    for n, (x, y) in enumerate(pts):
        v = _ring_samples(g_smooth, np.array([[x, y]], np.float64), 0.8 * size)[0]
        cr = _crossings(v)
        if len(cr) != 4:
            continue
        mid = (v.min() + v.max()) / 2.0
        miss = 0
        for i in range(4):
            a0, a1 = cr[i], cr[(i + 1) % 4] + (360.0 if i == 3 else 0.0)
            ang = (a0 + a1) / 2.0
            dark = v[int(round(ang % 360.0 / 360.0 * RING_N)) % RING_N] < mid
            t = np.radians(ang)
            for r in SOLID_RADII:
                s = cv2.getRectSubPix(g_smooth, (1, 1), (float(x + r * size * np.cos(t)),
                                                          float(y + r * size * np.sin(t))))[0, 0]
                miss += (s < mid) != dark
        out[n] = miss <= allow
    return out


def detect_checker_targets(img, size: float = 20.0, box=None, min_contrast: float = 40.0,
                           max_candidates: int = 20000, solid: bool = True) -> np.ndarray:
    """(N, 2) sub-pixel centres of 2 x 2 checker targets; size = side of ONE
    square of the target in the image (px). Several scales around size are
    tried (targets nearer / farther, different prints); duplicates merged.
    solid: also require solid squares (see _solid_squares)."""
    found = []
    for f in SCALES:
        p = _detect_one_scale(img, size * f, box, min_contrast, max_candidates)
        found += [q for q in p if all(np.hypot(*(q - r)) > 0.4 * size for r in found)]
    pts = np.array(found, np.float64).reshape(-1, 2)
    if solid and len(pts):
        # tested at the GIVEN size (not the smaller trial scales, where the
        # samples would stay inside a painted line's width)
        g = to_gray(img).astype(np.float32)
        pts = pts[_solid_squares(cv2.GaussianBlur(g, (0, 0), 1.0), pts, float(size))]
    return pts


def _detect_one_scale(img, size: float, box, min_contrast: float, max_candidates: int) -> np.ndarray:
    gray = to_gray(img)
    if gray is None:
        return np.zeros((0, 2))
    size = max(4.0, float(size))
    x0 = y0 = 0
    if box is not None:
        u0, v0, u1, v1 = (int(round(float(b))) for b in box)
        x0, y0 = max(0, u0), max(0, v0)
        gray = gray[y0:max(y0 + 1, v1), x0:max(x0 + 1, u1)]
    g = gray.astype(np.float32)
    sm = cv2.GaussianBlur(g, (0, 0), 0.25 * size)
    gxx = cv2.Sobel(sm, cv2.CV_32F, 2, 0, ksize=3)
    gyy = cv2.Sobel(sm, cv2.CV_32F, 0, 2, ksize=3)
    gxy = cv2.Sobel(sm, cv2.CV_32F, 1, 1, ksize=3)
    resp = -(gxx * gyy - gxy * gxy)                         # saddle: det(Hessian) < 0
    k = max(3, int(round(size)) | 1)
    peaks = (resp == cv2.dilate(resp, np.ones((k, k), np.uint8))) & (resp > 0)
    ys, xs = np.nonzero(peaks)
    if len(xs) == 0:
        return np.zeros((0, 2))
    order = np.argsort(-resp[ys, xs])[:max_candidates]
    cand = np.column_stack([xs[order], ys[order]]).astype(np.float64)
    v1, v2 = _ring_samples(g, cand, 0.5 * size), _ring_samples(g, cand, 0.8 * size)
    ok = _is_x_corner(v1, min_contrast) & _is_x_corner(v2, min_contrast)
    for i in np.flatnonzero(ok):
        ok[i] = _straight_boundaries(v1[i], v2[i])
    cand = cand[ok]
    if len(cand) == 0:
        return np.zeros((0, 2))
    win = max(2, int(round(0.4 * size)))
    sub = np.ascontiguousarray(cand.astype(np.float32).reshape(-1, 1, 2))
    cv2.cornerSubPix(gray, sub, (win, win), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
    sub = sub.reshape(-1, 2).astype(np.float64)
    keep = []                                               # one point per target (refinement can merge)
    for p in sub:
        if all(np.hypot(*(p - q)) > 0.5 * size for q in keep):
            keep.append(p)
    return np.array(keep).reshape(-1, 2) + [x0, y0]


def context_descriptors(img, pts: np.ndarray, size: float, context: float = 6.0) -> np.ndarray:
    """SIFT descriptors of a window context x size around each point
    (upright: the cameras are assumed not to be rolled much)."""
    gray = to_gray(img)
    if gray is None or len(pts) == 0:
        return np.zeros((0, 128), np.float32)
    kps = [cv2.KeyPoint(float(u), float(v), float(context * size), 0.0) for u, v in pts]
    kps2, desc = cv2.SIFT_create().compute(gray, kps)
    if desc is None or len(kps2) != len(kps):              # SIFT drops keypoints too close to the border
        out = np.zeros((len(kps), 128), np.float32)
        if desc is not None:
            where = {(round(k.pt[0], 3), round(k.pt[1], 3)): i for i, k in enumerate(kps2)}
            for i, k in enumerate(kps):
                j = where.get((round(k.pt[0], 3), round(k.pt[1], 3)))
                out[i] = desc[j] if j is not None else 1e3            # far from everything
        return out
    return desc.astype(np.float32)


def predictor(pa, pb, k: int = 8):
    """f(points of A) -> predicted points in B from the k nearest mapped
    points (local homography with >= 4, affine with 3); None with < 3."""
    pa, pb = np.asarray(pa, float).reshape(-1, 2), np.asarray(pb, float).reshape(-1, 2)
    if len(pa) < 3:
        return None

    def f(q):
        q = np.asarray(q, float).reshape(-1, 2)
        out = np.full((len(q), 2), np.nan)
        for i, p in enumerate(q):
            idx = np.argsort(np.hypot(*(pa - p).T))[:max(k, 4)]
            if len(idx) >= 4:
                H, _m = cv2.findHomography(pa[idx], pb[idx], 0)
                if H is not None:
                    out[i] = cv2.perspectiveTransform(p.reshape(1, 1, 2), H).reshape(2)
                    continue
            A, _m = cv2.estimateAffine2D(pa[idx], pb[idx])
            if A is not None:
                out[i] = A[:, :2] @ p + A[:, 2]
        return out
    return f


def epipolar_distance(F, pa, pb) -> np.ndarray:
    """max of the distances of pb to the epipolar lines of pa and back (px)."""
    ha = np.column_stack([pa, np.ones(len(pa))])
    hb = np.column_stack([pb, np.ones(len(pb))])
    la, lb = ha @ F.T, hb @ F
    da = np.abs(np.sum(la * hb, axis=1)) / np.hypot(la[:, 0], la[:, 1])
    db = np.abs(np.sum(lb * ha, axis=1)) / np.hypot(lb[:, 0], lb[:, 1])
    return np.maximum(da, db)


def match_targets(pa, da, pb, db, mapped=None, radius: float = 100.0, epi_px: float = 4.0,
                  ratio: float = 0.85) -> np.ndarray:
    """(M, 2) index pairs (target of A, target of B)."""
    pa, pb = np.asarray(pa, float).reshape(-1, 2), np.asarray(pb, float).reshape(-1, 2)
    if len(pa) == 0 or len(pb) == 0:
        return np.zeros((0, 2), np.int64)
    F, pred = None, None
    if mapped is not None and len(mapped[0]) >= 3:
        ma, mb = np.asarray(mapped[0], float).reshape(-1, 2), np.asarray(mapped[1], float).reshape(-1, 2)
        pred = predictor(ma, mb)
        if len(ma) >= 8:
            F, _m = cv2.findFundamentalMat(ma, mb, cv2.FM_RANSAC, 3.0, 0.999)
            F = F if F is not None and F.shape == (3, 3) else None
    D = np.linalg.norm(da[:, None, :] - db[None, :, :], axis=2)
    allowed = np.ones(D.shape, bool)
    if pred is not None:
        q = pred(pa)
        dist = np.linalg.norm(q[:, None, :] - pb[None, :, :], axis=2)
        allowed &= np.nan_to_num(dist, nan=np.inf) <= radius
    if F is not None:
        ii, jj = np.meshgrid(np.arange(len(pa)), np.arange(len(pb)), indexing="ij")
        allowed &= epipolar_distance(F, pa[ii.ravel()], pb[jj.ravel()]).reshape(D.shape) <= epi_px
    Dm = np.where(allowed, D, np.inf)

    def best(M):
        out = {}
        for i in range(M.shape[0]):
            row = M[i]
            o = np.argsort(row)
            if not np.isfinite(row[o[0]]):
                continue
            if len(o) > 1 and np.isfinite(row[o[1]]) and row[o[0]] >= ratio * row[o[1]]:
                continue                                      # two similar candidates: ambiguous
            out[i] = int(o[0])
        return out
    ab, ba = best(Dm), best(Dm.T)
    pairs = np.array([(i, j) for i, j in ab.items() if ba.get(j) == i], np.int64).reshape(-1, 2)
    if F is None and len(pairs) >= 8:                         # no prior geometry: check the matches themselves
        Fm, m = cv2.findFundamentalMat(pa[pairs[:, 0]], pb[pairs[:, 1]], cv2.FM_RANSAC, epi_px, 0.999)
        if Fm is not None and m is not None:
            pairs = pairs[m.ravel().astype(bool)]
    return pairs


def drop_inside(pts: np.ndarray, quads: list, margin: float) -> np.ndarray:
    """The points NOT inside any quad (e.g. ArUco markers, whose black and
    white modules form X-corners too), with a margin (px)."""
    if not len(pts) or not quads:
        return pts
    keep = np.ones(len(pts), bool)
    for q in quads:
        poly = np.asarray(q, np.float32).reshape(-1, 1, 2)
        for i, p in enumerate(pts):
            if keep[i] and cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True) >= -margin:
                keep[i] = False
    return pts[keep]


def find_common_targets(images: list, size: float = 20.0, boxes: list | None = None, mapped: dict | None = None,
                        min_contrast: float = 40.0, context: float = 6.0, radius: float | None = None,
                        epi_px: float = 4.0, ratio: float = 0.85, exclude: list | None = None,
                        progress=None, cancelled=None, solid: bool = True) -> dict:
    """Checker targets of every camera, matched across cameras. mapped
    {(a, b): (points in a, the same points in b)}; exclude: per camera a list
    of quads (ArUco markers) whose inside is ignored. Returns {"targets":
    [(N, 2) per camera], "tracks": [{camera: (u, v)}], "pairs": {(a, b): n}}."""
    n = len(images)
    boxes = boxes or [None] * n
    radius = float(radius) if radius else 5.0 * float(size)
    steps = 2 * n + n * (n - 1) // 2
    state = {"done": 0, "t": time.perf_counter()}

    def tick(text, metric=None):
        state["done"] += 1
        if progress is not None:
            progress(state["done"], steps, text, metric)
        state["t"] = time.perf_counter()
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")

    def started(text):
        if progress is not None:
            progress(state["done"], steps, text, None)
        state["t"] = time.perf_counter()
    pts, desc = [], []
    for c, img in enumerate(images):
        started(f"looking for checker targets in camera {c + 1} (3 scales, ring tests) ...")
        p = (detect_checker_targets(img, size, boxes[c], min_contrast, solid=solid) if img is not None
             else np.zeros((0, 2)))
        dt = max(time.perf_counter() - state["t"], 1e-6)
        mpx = (np.asarray(img).shape[0] * np.asarray(img).shape[1] / 1e6) if img is not None else 0.0
        if exclude is not None and c < len(exclude):
            p = drop_inside(p, exclude[c], 0.5 * size)
        pts.append(p)
        tick(f"checker targets of camera {c + 1}: {len(p)}", f"detection: {mpx / dt:.1f} Mpx/s")
        started(f"context descriptors of camera {c + 1} ...")
        desc.append(context_descriptors(img, p, size, context) if img is not None
                    else np.zeros((0, 128), np.float32))
        dt = max(time.perf_counter() - state["t"], 1e-6)
        tick(f"context of camera {c + 1}", f"context: {len(p) / dt:.0f} descriptors/s")
    pair_matches, info = {}, {}
    for a in range(n):
        for b in range(a + 1, n):
            started(f"matching the targets of cameras {a + 1} - {b + 1} (context + predicted position) ...")
            m = (match_targets(pts[a], desc[a], pts[b], desc[b], (mapped or {}).get((a, b)), radius, epi_px, ratio)
                 if len(pts[a]) and len(pts[b]) else np.zeros((0, 2), np.int64))
            pair_matches[(a, b)] = m
            info[(a, b)] = int(len(m))
            dt = max(time.perf_counter() - state["t"], 1e-6)
            tick(f"cameras {a + 1} - {b + 1}: {len(m)} matches",
                 f"matching: {len(pts[a]) * len(pts[b]) / dt:.0f} candidate pairs/s")
    tracks = [{c: (float(pts[c][k][0]), float(pts[c][k][1])) for c, k in t.items()}
              for t in build_tracks(n, pair_matches)]
    Fs = {}
    for (a, b), m in pair_matches.items():                  # epipolar geometry per pair
        src = (mapped or {}).get((a, b))
        pa_, pb_ = ((np.asarray(src[0], float), np.asarray(src[1], float)) if src is not None and len(src[0]) >= 8
                    else (pts[a][m[:, 0]], pts[b][m[:, 1]]) if len(m) >= 8 else (None, None))
        if pa_ is not None:
            F, _mask = cv2.findFundamentalMat(pa_, pb_, cv2.FM_RANSAC, 3.0, 0.999)
            if F is not None and F.shape == (3, 3):
                Fs[(a, b)] = F
    tracks, dropped = transfer_check(tracks, Fs, max(3.0 * epi_px, 0.5 * size))
    return {"targets": pts, "pairs": info, "tracks": tracks, "dropped": dropped}


def _line_in(Fs: dict, a: int, c: int, x) -> np.ndarray | None:
    """Epipolar line in camera c of point x of camera a."""
    h = np.array([x[0], x[1], 1.0])
    if (a, c) in Fs:
        return Fs[(a, c)] @ h
    if (c, a) in Fs:
        return Fs[(c, a)].T @ h
    return None


def transfer_check(tracks: list, Fs: dict, tol: float) -> tuple:
    """Third-camera check of tracks seen by 3+ cameras: the point in camera c
    must lie where the epipolar lines from two other cameras cross. A
    camera whose point is farther than tol (px) from it is removed from the
    track (a wrong pair match); tracks left with < 2 cameras are dropped.
    Returns (tracks, number of removed observations)."""
    out, removed = [], 0
    for t in tracks:
        bad = set()
        if len(t) >= 3:
            for c in t:
                others = [a for a in t if a != c]
                worst = None
                for i in range(len(others)):
                    for j in range(i + 1, len(others)):
                        la, lb = _line_in(Fs, others[i], c, t[others[i]]), _line_in(Fs, others[j], c, t[others[j]])
                        if la is None or lb is None:
                            continue
                        p = np.cross(la, lb)
                        na, nb = la[:2] / np.linalg.norm(la[:2]), lb[:2] / np.linalg.norm(lb[:2])
                        if abs(p[2]) < 1e-12 or abs(na[0] * nb[1] - na[1] * nb[0]) < 0.17:   # < ~10 deg: unreliable
                            continue
                        d = float(np.hypot(p[0] / p[2] - t[c][0], p[1] / p[2] - t[c][1]))
                        worst = d if worst is None else min(worst, d)
                if worst is not None and worst > tol:
                    bad.add(c)
        if len(bad) == 1:                                   # one wrong camera: keep the others
            removed += 1
            t = {c: p for c, p in t.items() if c not in bad}
        elif bad:                                           # several disagree: nothing to trust
            removed += len(t)
            continue
        if len(t) >= 2:
            out.append(t)
    return out, removed
