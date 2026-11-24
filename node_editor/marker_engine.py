# node_editor/marker_engine.py
"""
Sync markers: time series of small image regions, for checking (and later
doing) the synchronization of several cameras with a SYNC SIGNAL every
camera sees -- a flashing lamp (shake-table tests, 30 .. 60 fps) or a
seven-segment clock (slow static tests, 0.2 .. 2 fps). No Tk; used by the
Multi-Camera Sync node's Markers tab (node_editor/multicam_markers_ui.py).

Signal of one region (one value per frame k):
  change        mean |R_k - R_{k-1}| over the region (grey levels); 0 for
                the first frame. A peak = the region changed a lot since
                the previous frame (a flash switched, a digit changed).
  brightness    mean grey level of the region (a lamp's on / off state).
  change_rel    change divided by the change of the whole frame (shrunk to
                160 px wide): cancels changes of the whole image (auto
                exposure, room light) -- but also a flash that lights the
                whole scene.
Frames are read ONE AT A TIME, in order (a video is decoded once, never
sought); only the small region patches of the current and the previous
frame are kept, so recordings of any length need little memory.

Moving markers: a region can follow an ANCHOR -- a textured patch near the
marker whose look does not change (lamp housing, clock frame, a bolt). The
marker itself cannot be tracked: its look changes on purpose. The anchor's
template is cut from the frame it was drawn on and found in every frame by
normalized cross-correlation (cv2.matchTemplate, TM_CCOEFF_NORMED,
sub-pixel peak) within +- 'search' px of its previous position; the region
moves by the anchor's displacement and is cut with sub-pixel accuracy.

Events: frames where the change is far above its baseline:
  d[k] > median(d) + k_sigma * 1.4826 * MAD(d)
(for brightness, d = |b[k] - b[k-1]|, optionally only rises or falls).
Neighbouring frames above the threshold, closer than 'min_gap' frames,
form one event at their largest d. An event at frame k means the change
happened between the exposures of frames k-1 and k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

MEASURES = {"change": "change |R(k) - R(k-1)|", "brightness": "brightness (mean grey)",
            "change_rel": "change / whole-frame change"}
EDGES = {"both": "rise and fall", "rise": "rise only (on)", "fall": "fall only (off)"}
FRAME_SMALL_W = 160          # width of the shrunk whole frame for change_rel
MIN_TRACK_CORR = 0.5         # an anchor match below this is 'lost' (the region keeps its last shift)


@dataclass
class MarkerRegion:
    box: tuple                              # (u0, v0, u1, v1), image px, on the anchor's frame
    measure: str = "change"
    anchor: tuple | None = None             # (u0, v0, u1, v1) of the anchor, or None (region fixed)
    template: np.ndarray | None = None      # grey patch of the anchor box (float32), cut by the caller


@dataclass
class MarkerSignals:
    values: np.ndarray                      # (n, R) signal per frame and region (NaN = unreadable)
    shift: np.ndarray                       # (n, R, 2) region shift (du, dv) by its anchor
    corr: np.ndarray                        # (n, R) anchor match score (NaN = not tracked / lost)
    n_frames: int = 0
    unreadable: list = field(default_factory=list)


class Cancelled(Exception):
    pass


# ── reading ────────────────────────────────────────────────────────────────

def iter_gray(kind: str, paths: list):
    """(k, grey uint8 frame or None) for every frame, in order. A video is
    decoded once with its own VideoCapture (exact in-order frames)."""
    if kind == "video":
        cap = cv2.VideoCapture(str(paths[0]))
        if not cap.isOpened():
            raise IOError(f"OpenCV cannot open the video: {paths[0]}")
        k = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield k, (frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                k += 1
        finally:
            cap.release()
    else:
        for k, p in enumerate(paths):
            try:
                buf = np.fromfile(str(p), dtype=np.uint8)
                g = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if buf.size else None
            except Exception:
                g = None
            yield k, g


def cut_template(gray: np.ndarray, box) -> np.ndarray | None:
    """The grey patch of box (u0, v0, u1, v1) as float32, or None."""
    u0, v0, u1, v1 = (float(x) for x in box)
    w, h = int(round(u1 - u0)), int(round(v1 - v0))
    if w < 4 or h < 4 or gray is None:
        return None
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    return cv2.getRectSubPix(g.astype(np.float32), (w, h), _patch_center(u0, v0, w, h))


def _patch_center(u0: float, v0: float, w: int, h: int) -> tuple:
    """getRectSubPix centre of the w x h patch whose top-left pixel is
    (u0, v0): OpenCV puts the centre at (w - 1) / 2, so a box on whole
    pixels is cut without interpolation."""
    return u0 + (w - 1) / 2.0, v0 + (h - 1) / 2.0


# ── tracking an anchor ─────────────────────────────────────────────────────

def _subpixel_peak(res: np.ndarray, x: int, y: int) -> tuple:
    def para(a, b, c):
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-12 else 0.5 * (a - c) / den
    dx = para(res[y, x - 1], res[y, x], res[y, x + 1]) if 0 < x < res.shape[1] - 1 else 0.0
    dy = para(res[y - 1, x], res[y, x], res[y + 1, x]) if 0 < y < res.shape[0] - 1 else 0.0
    return x + float(np.clip(dx, -1, 1)), y + float(np.clip(dy, -1, 1))


def match_template(gray: np.ndarray, template: np.ndarray, center: tuple, search: float) -> tuple:
    """((cx, cy), score) of the template's best match whose centre lies
    within +- search px of `center`; score NaN when the window leaves the
    image."""
    th, tw = template.shape[:2]
    H, W = gray.shape[:2]
    s = max(1, int(math.ceil(search)))
    x0 = int(round(center[0] - tw / 2.0)) - s
    y0 = int(round(center[1] - th / 2.0)) - s
    x1, y1 = x0 + tw + 2 * s, y0 + th + 2 * s
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 - cx0 < tw + 2 or cy1 - cy0 < th + 2:
        return center, math.nan
    win = gray[cy0:cy1, cx0:cx1].astype(np.float32)
    res = cv2.matchTemplate(win, template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _mn, score, _ml, (bx, by) = cv2.minMaxLoc(res)
    px, py = _subpixel_peak(res, bx, by)
    return (cx0 + px + tw / 2.0, cy0 + py + th / 2.0), float(score)


# ── signals ────────────────────────────────────────────────────────────────

def compute_signals(kind: str, paths: list, regions: list, blur: float = 1.0, search: float = 40.0,
                    n_hint: int = 0, progress=None, cancelled=None) -> MarkerSignals:
    """Signals of all regions of one camera, in one in-order pass over its
    frames. progress(done, total) / cancelled() are called per frame
    (cancelled() -> True raises Cancelled)."""
    R = len(regions)
    vals, shifts, corrs = [], [], []
    prev = [None] * R
    prev_small = None
    anchors = []                                    # per region: [ref centre, current centre] or None
    for rg in regions:
        if rg.anchor is not None and rg.template is not None:
            u0, v0, u1, v1 = rg.anchor
            c0 = ((u0 + u1) / 2.0, (v0 + v1) / 2.0)
            anchors.append([c0, c0])
        else:
            anchors.append(None)
    unreadable = []
    total = max(int(n_hint), 1)
    for k, gray in iter_gray(kind, paths):
        if cancelled is not None and cancelled():
            raise Cancelled()
        row_v, row_s, row_c = np.full(R, np.nan), np.zeros((R, 2)), np.full(R, np.nan)
        if gray is None:
            unreadable.append(k)
            prev = [None] * R
            prev_small = None
        else:
            gf = gray.astype(np.float32)
            frame_change = math.nan
            if any(rg.measure == "change_rel" for rg in regions):
                h = max(1, int(round(gray.shape[0] * FRAME_SMALL_W / gray.shape[1])))
                small = cv2.resize(gf, (FRAME_SMALL_W, h), interpolation=cv2.INTER_AREA)
                if prev_small is not None and prev_small.shape == small.shape:
                    frame_change = float(np.mean(np.abs(small - prev_small)))
                prev_small = small
            for r, rg in enumerate(regions):
                u0, v0, u1, v1 = rg.box
                du = dv = 0.0
                an = anchors[r]
                if an is not None:
                    pos, score = match_template(gray, rg.template, an[1], search)
                    row_c[r] = score
                    if np.isfinite(score) and score >= MIN_TRACK_CORR:
                        an[1] = pos
                    du, dv = an[1][0] - an[0][0], an[1][1] - an[0][1]
                row_s[r] = (du, dv)
                w, h = max(2, int(round(u1 - u0))), max(2, int(round(v1 - v0)))
                cx, cy = _patch_center(u0 + du, v0 + dv, w, h)
                patch = cv2.getRectSubPix(gf, (w, h), (cx, cy))
                if blur > 0:
                    patch = cv2.GaussianBlur(patch, (0, 0), float(blur))
                if rg.measure == "brightness":
                    row_v[r] = float(patch.mean())
                else:
                    p = prev[r]
                    if k == 0:
                        ch = 0.0
                    elif p is None or p.shape != patch.shape:
                        ch = math.nan
                    else:
                        ch = float(np.mean(np.abs(patch - p)))
                    if rg.measure == "change_rel" and k > 0:
                        ch = ch / max(frame_change, 0.5) if np.isfinite(frame_change) else math.nan
                    row_v[r] = ch
                prev[r] = patch
        vals.append(row_v)
        shifts.append(row_s)
        corrs.append(row_c)
        if progress is not None:
            total = max(total, k + 1)
            progress(k + 1, total)
    n = len(vals)
    return MarkerSignals(values=np.array(vals, np.float64).reshape(n, R),
                         shift=np.array(shifts, np.float64).reshape(n, R, 2),
                         corr=np.array(corrs, np.float64).reshape(n, R), n_frames=n, unreadable=unreadable)


# ── events ─────────────────────────────────────────────────────────────────

def event_strength(values: np.ndarray, measure: str, edges: str = "both") -> np.ndarray:
    """The series events are found in: the change itself, or for brightness
    |b[k] - b[k-1]| (only rises / falls when asked); 0 for frame 0, NaN -> 0."""
    v = np.asarray(values, np.float64).ravel()
    if measure == "brightness":
        d = np.zeros_like(v)
        if len(v) > 1:
            diff = np.diff(v)
            if edges == "rise":
                diff = np.where(diff > 0, diff, 0.0)
            elif edges == "fall":
                diff = np.where(diff < 0, diff, 0.0)
            d[1:] = np.abs(diff)
    else:
        d = v.copy()
    return np.nan_to_num(d, nan=0.0)


def event_threshold(d: np.ndarray, k_sigma: float) -> float:
    """median + k_sigma * robust sigma of d[1:] (inf when d has no spread)."""
    base = np.asarray(d, np.float64)[1:]
    if len(base) < 3:
        return math.inf
    med = float(np.median(base))
    sigma = 1.4826 * float(np.median(np.abs(base - med)))
    if sigma <= 1e-12:
        sigma = float(np.std(base))
    if sigma <= 1e-12:
        return math.inf
    return med + float(k_sigma) * sigma


def detect_events(values: np.ndarray, measure: str, k_sigma: float = 6.0, min_gap: int = 3,
                  edges: str = "both") -> tuple:
    """(event frames (int, 0-based), their strength, threshold). The
    baseline comes from all changes (both edges); `edges` only decides which
    frames may be events."""
    thr = event_threshold(event_strength(values, measure, "both"), k_sigma)
    d = event_strength(values, measure, edges)
    if not np.isfinite(thr):
        return np.zeros(0, np.int64), np.zeros(0), thr
    above = np.flatnonzero(d > thr)
    if len(above) == 0:
        return np.zeros(0, np.int64), np.zeros(0), thr
    groups, start = [], 0
    gap = max(1, int(min_gap))
    for i in range(1, len(above) + 1):
        if i == len(above) or above[i] - above[i - 1] >= gap:
            run = above[start:i]
            groups.append(int(run[np.argmax(d[run])]))
            start = i
    frames = np.array(groups, np.int64)
    return frames, d[frames], thr


# ── checking the sync with events ──────────────────────────────────────────

def match_events(t_ref: np.ndarray, t_cam: np.ndarray, tol: float | None = None) -> list:
    """Pairs (i_ref, j_cam, t_cam - t_ref) of mutually nearest events within
    tol (s). tol None = half the median spacing of the reference events
    (inf with fewer than 2)."""
    t_ref, t_cam = np.asarray(t_ref, float), np.asarray(t_cam, float)
    ok_r, ok_c = np.flatnonzero(np.isfinite(t_ref)), np.flatnonzero(np.isfinite(t_cam))
    if len(ok_r) == 0 or len(ok_c) == 0:
        return []
    if tol is None:
        tr = np.sort(t_ref[ok_r])
        tol = 0.5 * float(np.median(np.diff(tr))) if len(tr) >= 2 else math.inf
    pairs = []
    for j in ok_c:
        i = ok_r[int(np.argmin(np.abs(t_ref[ok_r] - t_cam[j])))]
        jj = ok_c[int(np.argmin(np.abs(t_cam[ok_c] - t_ref[i])))]
        dt = float(t_cam[j] - t_ref[i])
        if jj == j and abs(dt) <= tol:
            pairs.append((int(i), int(j), dt))
    return pairs


def pair_stats(dts: list) -> dict:
    a = np.asarray(dts, float)
    if len(a) == 0:
        return {"n": 0, "mean": math.nan, "rms": math.nan, "max": math.nan}
    return {"n": int(len(a)), "mean": float(a.mean()), "rms": float(np.sqrt(np.mean(a * a))),
            "max": float(np.max(np.abs(a)))}
