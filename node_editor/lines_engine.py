# node_editor/lines_engine.py
"""
Lines / edges for camera calibration (no Tk; used by Camera Calibration 2,
Detect tab). A straight 3D edge or line (a wall edge, a beam, a painted line)
is imaged as a straight line by a camera WITHOUT distortion; lens
distortion bends it. Points along it (the table's 'line' rows) let the
calibration find the distortion.

Detection (detect_segments)
    LSD           OpenCV's Line Segment Detector (von Gioi et al.): groups
                  pixels of similar gradient direction into line-support
                  regions; no thresholds to tune for most images.
    Canny+Hough   Canny edges, then the probabilistic Hough transform
                  (cv2.HoughLinesP): classic, tunable.
    Segments shorter than 'min length' are dropped; with 'merge', pieces of
    one edge (broken by noise, or bent by the distortion) are joined when
    their directions differ by less than 'angle' and their ends are close.

Points along a segment (sample_segment) -- the key idea
    Problem. A line detector returns a mathematically STRAIGHT segment (a
    chord). The image of a straight 3D edge is straight only without lens
    distortion; with distortion it is a curve, and the detected chord cuts
    across that curve. Points placed ON the chord are collinear in the
    distorted image by construction: fed to a plumb-line cost they say
    'this edge is straight as imaged', i.e. they pull the solution towards
    ZERO distortion -- the opposite of what they are for.

    Method. Every point is placed on the REAL, bent edge instead, found
    ACROSS the chord:
      1. The image is smoothed with a Gaussian, sigma = 0.8 px.
      2. Positions along the chord p0 -> p1 (length L, unit direction d,
         unit normal n): c_i = p0 + t_i L d, with n points t_i spread evenly
         over [inset, 1 - inset], inset = 0.04 (the detected ends are
         uncertain).
      3. At each c_i a grey-level profile across the chord is sampled:
         g_i(s) for s = -S .. +S (S = 'search', px) in steps of 0.25 px,
         by bilinear interpolation at c_i + s n, averaged over three
         parallel profiles 1 px apart along d (noise reduction).
      4. Edge (a dark | bright step): the derivative g_i'(s) (central
         differences); its sign (the step's polarity) is fixed for the whole
         segment from the middle profile's strongest step, so a different
         edge of opposite polarity nearby is not taken. Position s_i = the
         centroid of g_i' * polarity above half its peak, within +- 2 px of
         the peak (robust where a parabola through 3 samples is not: the
         profile of an interpolated sharp edge is piecewise linear and its
         derivative flat over a pixel).
         Thin dark / bright line: the profile minus its median (the
         background), sign so that the line is positive; s_i = the centroid
         above half its peak, within +- 3 px of the peak (the line's
         centre, not one of its two edges).
      5. A position without a clear step (peak of the derivative below
         min_step / 2 grey levels per px, or a line contrast below min_step
         = 10 grey levels) is left out.
      6. The point is x_i = c_i + s_i n.
    'search' must cover how far the bent edge leaves the chord (its sagitta;
    about 7 px for an 800 px edge with k1 = -0.25 in the test images).

    How the points are used. In the calibration each line's points are
    undistorted with the current camera matrix K and distortion D into
    normalised image coordinates, a straight line is fitted to them (total
    least squares), and each point's residual is its distance to that line
    times the mean focal length (px) -- the plumb-line constraint. With the
    points on the real curve, this residual is zero exactly when D removes
    the bend.

    Accuracy (tests/test_lines_engine.py): a synthetic image with straight
    step edges and a thin line, bent by k1 = -0.25, k2 = 0.05 (K: f = 700
    px): the merged 798 px edge gives 15 points at most 0.17 px (median
    0.05 px) from the true distorted curve (LSD), 0.21 px (Canny + Hough).

References
    Brown, D. C. (1971). Close-range camera calibration. Photogrammetric
      Engineering 37(8), 855-866 (plumb-line method).
    Devernay, F., Faugeras, O. (2001). Straight lines have to be straight.
      Machine Vision and Applications 13(1), 14-24.
    von Gioi, R. G., Jakubowicz, J., Morel, J.-M., Randall, G. (2010). LSD:
      a fast line segment detector with a false detection control. IEEE
      Trans. PAMI 32(4), 722-732.
    Canny, J. (1986). A computational approach to edge detection. IEEE
      Trans. PAMI 8(6), 679-698.
    Matas, J., Galambos, C., Kittler, J. (2000). Robust detection of lines
      using the progressive probabilistic Hough transform. CVIU 78(1),
      119-137.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

METHODS = {"lsd": "LSD (line segment detector)", "hough": "Canny + Hough (probabilistic)"}
KINDS = {"edge": "edge (dark | bright step)", "dark": "dark line (thin)", "bright": "bright line (thin)"}


def to_gray(img):
    if img is None:
        return None
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = cv2.normalize(a.astype(np.float64), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return a if a.ndim == 2 else cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2GRAY)


def detect_segments(img, method: str = "lsd", box=None, min_length: float = 80.0, lsd_scale: float = 0.8,
                    lsd_sigma: float = 0.6, lsd_angle: float = 22.5, lsd_density: float = 0.7,
                    canny_low: float = 50.0, canny_high: float = 150.0, hough_threshold: int = 50,
                    hough_gap: float = 5.0) -> np.ndarray:
    """(N, 4) segments x0 y0 x1 y1 (full-image px), longest first."""
    gray = to_gray(img)
    if gray is None:
        return np.zeros((0, 4))
    x0 = y0 = 0
    if box is not None:
        u0, v0, u1, v1 = (int(round(float(b))) for b in box)
        x0, y0 = max(0, u0), max(0, v0)
        gray = gray[y0:max(y0 + 1, v1), x0:max(x0 + 1, u1)]
    if method == "hough":
        edges = cv2.Canny(gray, float(canny_low), float(canny_high), apertureSize=3, L2gradient=True)
        segs = cv2.HoughLinesP(edges, 1, np.pi / 720, int(hough_threshold), minLineLength=float(min_length),
                               maxLineGap=float(hough_gap))
    else:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, float(lsd_scale), float(lsd_sigma), 2.0,
                                            float(lsd_angle), 0.0, float(lsd_density), 1024)
        segs = lsd.detect(gray)[0]
    if segs is None or len(segs) == 0:
        return np.zeros((0, 4))
    s = np.asarray(segs, np.float64).reshape(-1, 4) + [x0, y0, x0, y0]
    length = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    s = s[length >= 0.25 * min_length]                    # short pieces may still be merged
    return s[np.argsort(-np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]))]


def merge_segments(segs: np.ndarray, angle_deg: float = 5.0, dist: float = 3.0, gap: float = 30.0,
                   min_length: float = 80.0) -> np.ndarray:
    """Join pieces of one edge (broken, or bent by the distortion): directions
    within angle_deg, and the other piece's NEAR end within dist px of this
    one's line and within gap px of its end -- the far ends of a bent edge's
    pieces may leave the line, so they are not tested. The joined segment is
    the chord between the outer ends (sample_segment then finds the real,
    bent edge across it). Then keep segments of at least min_length."""
    B = np.asarray(segs, np.float64).reshape(-1, 4)
    B = B[np.hypot(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]) > 1e-9]
    cos_tol = math.cos(math.radians(angle_deg))
    changed = True
    while changed and len(B) > 1:
        changed = False
        B = B[np.argsort(-np.hypot(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]))]
        out = []
        while len(B):
            p, q = B[0, :2].copy(), B[0, 2:].copy()
            B = B[1:]
            while len(B):                                   # all pieces that join this one, at once (numpy)
                L = float(np.linalg.norm(q - p))
                d = (q - p) / L
                n = np.array([-d[1], d[0]])
                e0, e1 = B[:, :2], B[:, 2:]
                e = e1 - e0
                cosang = np.abs(e @ d) / np.linalg.norm(e, axis=1)
                g0 = np.minimum(np.linalg.norm(e0 - p, axis=1), np.linalg.norm(e0 - q, axis=1))
                g1 = np.minimum(np.linalg.norm(e1 - p, axis=1), np.linalg.norm(e1 - q, axis=1))
                near = np.where((g0 <= g1)[:, None], e0, e1)
                t0, t1 = (e0 - p) @ d, (e1 - p) @ d
                overlapping = (np.maximum(t0, t1) >= 0) & (np.minimum(t0, t1) <= L)
                ok = ((cosang >= cos_tol) & (np.abs((near - p) @ n) <= dist)
                      & ((np.minimum(g0, g1) <= gap) | overlapping))
                if not ok.any():
                    break
                pts = np.vstack([[p, q], e0[ok], e1[ok]])  # merged: the chord between the outer ends
                c, dd = _fit_line(pts)
                tt = (pts - c) @ dd
                p, q = c + tt.min() * dd, c + tt.max() * dd
                B = B[~ok]
                changed = True
            out.append(np.concatenate([p, q]))
        B = np.array(out).reshape(-1, 4)
    res = B[np.hypot(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]) >= min_length]
    return res[np.argsort(-np.hypot(res[:, 2] - res[:, 0], res[:, 3] - res[:, 1]))] if len(res) else res


def _fit_line(pts: np.ndarray):
    c = pts.mean(axis=0)
    _u, _s, vt = np.linalg.svd(pts - c)
    return c, vt[0]


def segment_distance(seg, x: float, y: float) -> float:
    """Distance (px) of (x, y) to the segment."""
    p, q = np.asarray(seg[:2], float), np.asarray(seg[2:], float)
    d = q - p
    L2 = float(d @ d)
    t = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, float((np.array([x, y]) - p) @ d) / L2))
    return float(np.linalg.norm(p + t * d - [x, y]))


def _centroid(w: np.ndarray, i: int, half: int) -> float:
    """Sub-sample position of the peak of w at index i: the centroid of w
    above half the peak within +- half samples (robust where a parabola
    through 3 samples is not: the profile of an interpolated sharp edge is
    piecewise linear, its gradient flat over a pixel)."""
    a, b = max(0, i - half), min(len(w), i + half + 1)
    seg = w[a:b] - 0.5 * w[i]
    seg = np.where(seg > 0, seg, 0.0)
    tot = float(seg.sum())
    return i if tot <= 0 else a + float((seg * np.arange(len(seg))).sum()) / tot


def sample_segment(img, seg, n: int = 15, kind: str = "edge", search: float = 12.0, inset: float = 0.04,
                   min_step: float = 10.0) -> np.ndarray:
    """(M, 2) points on the REAL edge / line along a detected segment (see the
    module notes): n positions between the ends (inset a little), each found
    across the segment within +- search px. Points without a clear edge
    there (step below min_step grey levels) are left out."""
    gray = to_gray(img)
    if gray is None or n < 1:
        return np.zeros((0, 2))
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.8)
    p, q = np.asarray(seg[:2], float), np.asarray(seg[2:], float)
    L = float(np.linalg.norm(q - p))
    if L < 2:
        return np.zeros((0, 2))
    d = (q - p) / L
    nrm = np.array([-d[1], d[0]])
    ts = np.linspace(inset, 1.0 - inset, int(n)) if n > 1 else np.array([0.5])
    step = 0.25
    offs = np.arange(-search, search + step / 2, step)
    along = np.array([-1.0, 0.0, 1.0])                        # average 3 profiles 1 px apart along the edge
    centers = p[None] + (ts * L)[:, None] * d[None]
    mx = (centers[:, None, None, 0] + offs[None, :, None] * nrm[0] + along[None, None, :] * d[0]).astype(np.float32)
    my = (centers[:, None, None, 1] + offs[None, :, None] * nrm[1] + along[None, None, :] * d[1]).astype(np.float32)
    prof = cv2.remap(g, mx.reshape(len(ts), -1), my.reshape(len(ts), -1), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).reshape(len(ts), len(offs), 3).mean(axis=2)
    out = []
    if kind == "edge":
        grad = np.gradient(prof, step, axis=1)
        mid = len(ts) // 2
        polarity = 1.0 if grad[mid, np.argmax(np.abs(grad[mid]))] > 0 else -1.0   # the same step all along
        for k in range(len(ts)):
            gk = grad[k] * polarity
            i = int(np.argmax(gk))
            if gk[i] < min_step / 2.0:                            # step over ~2 px below min_step: no edge here
                continue
            out.append(centers[k] + (offs[0] + _centroid(gk, i, int(2.0 / step)) * step) * nrm)
    else:
        for k in range(len(ts)):
            pr = prof[k] if kind == "bright" else -prof[k]
            pr = pr - np.median(pr)                                # the background around the line = 0
            i = int(np.argmax(pr))
            if pr[i] < min_step:
                continue
            out.append(centers[k] + (offs[0] + _centroid(pr, i, int(3.0 / step)) * step) * nrm)
    return np.array(out, np.float64).reshape(-1, 2)
