# node_editor/periodic_roi_sync_engine.py
"""
Periodic ROI Sync -- capture times from a region that changes every P seconds.

Pure functions (no Tk), used by nodes/periodic_roi_sync_node.py and testable
on their own (tests/test_periodic_roi_sync_engine.py).

Idea (Method 1 of lectures/photo-sync-methods.html): a region of interest
(ROI) in every photo changes once per known period P -- e.g. the minute
digit of a desk clock (P = 60 s), a blinking LED, a counter. Digits are
never read, so a heavily occluded clock still works. Only "did the ROI
change between photo i-1 and photo i?" is used:

  1. region    read a region around the ROI from every photo once (reduced
               JPEG decoding, threads), cache it in an .npz.
  2. track     optional: the clock may move (0924: it sits on the moving
               part). A track box (a part of the clock that does not change,
               e.g. its frame or the hour digits) is found in every photo by
               template matching; the ROI moves with it.
  3. signal    d_step(i): median of w ROI crops before vs. after the
               boundary i-1 | i (ignores disturbances shorter than w photos),
               minus its running median over one period (removes plateaus
               while the clock moves). d_pair(i): plain neighbour difference,
               used to put each detection on the exact photo pair.
  4. detect    peaks of d above a threshold, at least min_gap photos apart.
  5. scan      photo times t(i) = phi + T*x(i) (x = slot, normally the
               index). Change k is explained when a multiple of P lies in
               (t(k-1) - eps, t(k) + eps]. Scan (phi, T) coarse -> fine and
               keep the pair that explains most changes (max consensus).
               Missed changes cost nothing; false changes stay unexplained.
  6. refine    each explained change k with period number m(k) is a strip
               t(k-1) - eps <= m(k)*P <= t(k) + eps. For one straight line
               the exact feasible polygon in (t0, T) is computed: its
               centroid is the estimate, its extremes the hard limits
               t_lo / t_hi. Drift (pieces > 1) or several segments (camera
               restarted): largest-margin LP.
  7. minute    changes fix the time only modulo P. Anchors (clock time of a
               photo) or a reference series t_ref (e.g. EXIF times) pick the
               whole number of periods, per segment.

Times are seconds.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

CACHE_VERSION = 2


# ══ Settings ════════════════════════════════════════════════════════════════

@dataclass
class SyncParams:
    period: float = 60.0            # P, seconds
    t_nominal: float = 2.0          # nominal photo interval, seconds
    t_tol: float = 0.02             # scanned interval range: t_nominal +- t_tol
    # change signal
    blur: float = 1.0               # Gaussian sigma (crop pixels) before differencing, 0 = none
    normalize: bool = True          # remove brightness / contrast of each crop first
    step_window: int = 3            # w: median of w crops before vs. after; 1 = plain neighbour difference
    baseline: bool = True           # subtract the running median over one period
    threshold: float = 0.0          # 0 = automatic
    thr_k: float = 6.0              # automatic threshold = median + thr_k * MAD of d
    min_gap_frac: float = 0.5       # detections at least min_gap_frac * P / T photos apart
    # tracking
    min_track_score: float = 0.5    # photos whose track box matches worse are not used
    # scan / refine
    phi_step: float = 0.25          # coarse scan step of phi (s)
    T_step: float = 0.0             # coarse scan step of T (s); 0 = automatic from the span
    eps: float = 0.25               # tolerance of each strip (s): LCD switching time, camera jitter
    n_pieces: int = 1               # 1 = straight line; >1 = continuous piecewise line (drift)
    max_iter: int = 5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "SyncParams":
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                cur = getattr(p, k)
                try:
                    setattr(p, k, bool(v) if isinstance(cur, bool) else type(cur)(v))
                except (TypeError, ValueError):
                    pass
        return p


@dataclass
class Edits:
    """Manual corrections, saved with the project."""
    false_changes: list = field(default_factory=list)    # photo indices k: not a real change
    added_changes: list = field(default_factory=list)    # photo indices k: a change the detector missed
    anchors: list = field(default_factory=list)          # [k, clock time in seconds] (e.g. HH:MM:SS of photo k)

    def to_dict(self) -> dict:
        return {"false_changes": sorted({int(k) for k in self.false_changes}),
                "added_changes": sorted({int(k) for k in self.added_changes}),
                "anchors": [[int(k), float(s)] for k, s in self.anchors]}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Edits":
        d = d or {}
        e = cls()
        e.false_changes = [int(k) for k in d.get("false_changes", []) or []]
        e.added_changes = [int(k) for k in d.get("added_changes", []) or []]
        e.anchors = [[int(a[0]), float(a[1])] for a in d.get("anchors", []) or [] if len(a) >= 2]
        return e


# ══ 1. Region crops ═════════════════════════════════════════════════════════

_REDUCED = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
            4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8}


def rect_valid(r) -> bool:
    return r is not None and len(r) >= 4 and abs(float(r[2]) - float(r[0])) >= 2 and abs(float(r[3]) - float(r[1])) >= 2


def norm_rect(r) -> list[float]:
    x0, y0, x1, y1 = [float(v) for v in r[:4]]
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def read_region(roi, track=None, margin: float = 0.0) -> list[float]:
    """The region read from every photo: the ROI and the track box, plus
    `margin` pixels (how far the clock may move) when tracking."""
    rs = [norm_rect(roi)]
    if rect_valid(track):
        rs.append(norm_rect(track))
    else:
        margin = 0.0
    x0 = min(r[0] for r in rs) - margin
    y0 = min(r[1] for r in rs) - margin
    x1 = max(r[2] for r in rs) + margin
    y1 = max(r[3] for r in rs) + margin
    return [max(0.0, x0), max(0.0, y0), x1, y1]


def rect_in_reduced(rect, reduce: int) -> tuple[int, int, int, int]:
    """Rectangle (x0, y0, x1, y1) in full-resolution pixels of the image AS
    SHOWN (EXIF orientation applied) -> pixel slice bounds in the image
    decoded at 1/reduce."""
    x0, y0, x1, y1 = norm_rect(rect)
    r = max(1, int(reduce))
    a, b = int(np.floor(x0 / r)), int(np.ceil(x1 / r))
    c, d = int(np.floor(y0 / r)), int(np.ceil(y1 / r))
    return a, c, max(b, a + 1), max(d, c + 1)


roi_in_reduced = rect_in_reduced          # older name


def rect_in_region(rect, region, reduce: int) -> tuple[int, int, int, int]:
    """Bounds of `rect` inside the region crop (reduced pixels)."""
    a, c, b, d = rect_in_reduced(rect, reduce)
    a0, c0, _, _ = rect_in_reduced(region, reduce)
    return a - a0, c - c0, b - a0, d - c0


def read_crop(path: str, rect, reduce: int = 4) -> np.ndarray | None:
    """Grey crop of one photo (uint8), or None when it cannot be read. JPEG
    decoding at 1/2, 1/4 or 1/8 size is several times faster (the time is
    mostly spent reading the file)."""
    try:
        buf = np.fromfile(path, np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    img = cv2.imdecode(buf, _REDUCED.get(int(reduce), cv2.IMREAD_REDUCED_GRAYSCALE_4))
    if img is None:
        return None
    x0, y0, x1, y1 = rect_in_reduced(rect, reduce)
    h, w = img.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return out


def read_crops(files: list[str], rect, reduce: int = 4, workers: int = 0, progress=None,
               done: np.ndarray | None = None, crops: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crops of all photos -> (crops (N, h, w) uint8, ok (N,), done (N,)).
    Fills the arrays passed in (so a cancelled read keeps what it read and
    can continue). progress(done, total, text) may raise InterruptedError."""
    n = len(files)
    x0, y0, x1, y1 = rect_in_reduced(rect, reduce)
    shape = (n, y1 - y0, x1 - x0)
    if crops is None or crops.shape != shape:
        crops = np.zeros(shape, np.uint8)
        done = np.zeros(n, bool)
    if done is None:
        done = np.zeros(n, bool)
    ok = done & (crops.reshape(n, -1).max(1) > 0) if n else np.zeros(0, bool)
    todo = np.flatnonzero(~done)
    workers = workers or min(8, (os.cpu_count() or 4))
    t0 = time.perf_counter()
    count = int(done.sum())
    with ThreadPoolExecutor(max_workers=workers) as ex:
        chunk = max(workers * 4, 16)
        for s in range(0, len(todo), chunk):
            idx = todo[s:s + chunk]
            for k, c in zip(idx, ex.map(lambda i: read_crop(files[i], rect, reduce), idx)):
                if c is not None and c.shape == shape[1:]:
                    crops[k] = c
                    ok[k] = True
                done[k] = True
            count += len(idx)
            if progress is not None:
                dt = time.perf_counter() - t0
                rate = (s + len(idx)) / dt if dt > 0 else 0.0
                progress(count, n, f"Reading the region of photo {count} / {n}  ({rate:.1f} photos/s)")
    return crops, ok, done


def crop_cache_key(files: list[str], rect, reduce: int) -> dict:
    """What a crop cache depends on (file count, names + sizes + mtimes of
    the first / last file, region, reduction)."""
    def sig(p):
        try:
            st = os.stat(p)
            return [os.path.basename(p), int(st.st_size), int(st.st_mtime)]
        except OSError:
            return [os.path.basename(p), 0, 0]
    return {"v": CACHE_VERSION, "n": len(files), "first": sig(files[0]) if files else None,
            "last": sig(files[-1]) if files else None, "rect": [int(round(float(v))) for v in rect],
            "reduce": int(reduce)}


def save_crops(path: str, crops: np.ndarray, ok: np.ndarray, done: np.ndarray, key: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as fh:                         # a file object: np.savez does not append ".npz"
        np.savez_compressed(fh, crops=crops, ok=ok, done=done, key_json=np.array(json.dumps(key)))
    os.replace(tmp, path)


def load_crops(path: str, key: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(crops, ok, done) from a cache file made with the same key, else None."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if json.loads(str(z["key_json"])) != json.loads(json.dumps(key)):
                return None
            return np.array(z["crops"]), np.array(z["ok"]), np.array(z["done"])
    except Exception:
        return None


# ══ 2. Tracking ═════════════════════════════════════════════════════════════

def track_shifts(crops: np.ndarray, ok: np.ndarray, track_r: tuple, ref: int = -1,
                 search: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Where the track box (bounds in region-crop pixels) of photo `ref` is in
    every photo: shifts (N, 2) = (dx, dy) in region-crop pixels, and the
    match score (N,) (normalized correlation, 1 = identical; 0 for photos
    that could not be read). ref < 0: a readable photo in the middle.
    search > 0 limits the shift to +-search pixels."""
    n = len(crops)
    shifts = np.zeros((n, 2), int)
    score = np.zeros(n)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return shifts, score
    if ref < 0 or not ok[ref]:
        ref = int(idx[len(idx) // 2])
    a, c, b, d = track_r
    tpl = crops[ref, c:d, a:b].astype(np.float32)
    if tpl.size == 0 or tpl.std() < 1e-3:
        return shifts, score
    H, W = crops.shape[1:]
    if search > 0:
        sa, sc_, sb, sd = max(0, a - search), max(0, c - search), min(W, b + search), min(H, d + search)
    else:
        sa, sc_, sb, sd = 0, 0, W, H
    for i in idx:
        win = crops[i, sc_:sd, sa:sb].astype(np.float32)
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
            continue
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        shifts[i] = (loc[0] + sa - a, loc[1] + sc_ - c)
        score[i] = mx
    return shifts, score


def cut_roi(crops: np.ndarray, ok: np.ndarray, roi_r: tuple, shifts: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
    """The ROI (bounds in region-crop pixels) of every photo, moved by
    `shifts`. A photo whose moved ROI leaves the region is not ok."""
    a, c, b, d = roi_r
    n, H, W = crops.shape
    out = np.zeros((n, d - c, b - a), np.uint8)
    ok2 = np.asarray(ok, bool).copy()
    for i in np.flatnonzero(ok2):
        dx, dy = (0, 0) if shifts is None else (int(shifts[i, 0]), int(shifts[i, 1]))
        x0, y0 = a + dx, c + dy
        if x0 < 0 or y0 < 0 or x0 + (b - a) > W or y0 + (d - c) > H:
            ok2[i] = False
            continue
        out[i] = crops[i, y0:y0 + d - c, x0:x0 + b - a]
    return out, ok2


# ══ 3. Change signal ════════════════════════════════════════════════════════

def _prep(crops: np.ndarray, blur: float, normalize: bool) -> np.ndarray:
    a = crops.astype(np.float32)
    if blur > 0:
        a = np.stack([cv2.GaussianBlur(c, (0, 0), blur) for c in a])
    if normalize:
        m = a.reshape(len(a), -1).mean(1)[:, None, None]
        s = a.reshape(len(a), -1).std(1)[:, None, None]
        a = (a - m) / np.maximum(s, 1e-3)
    else:
        a = a / 255.0 * 4.0          # roughly the scale of normalized crops
    return a


def change_signals(crops: np.ndarray, ok: np.ndarray | None = None, blur: float = 1.0,
                   normalize: bool = True, step_window: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(d_step, d_pair), each (N,) >= 0, value i = change between photo i-1
    and photo i (index 0 = 0). d_pair compares the two photos; d_step the
    median of w photos before with the median of w photos after (w =
    step_window), so a lasting change (a new digit) gives a peak and a
    disturbance shorter than w photos does not. Unreadable photos (ok
    False) are skipped: the next readable photo carries the change."""
    n = len(crops)
    d_step, d_pair = np.zeros(n), np.zeros(n)
    ok = np.ones(n, bool) if ok is None else np.asarray(ok, bool)
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        return d_step, d_pair
    m = len(idx)
    flat = _prep(crops[idx], blur, normalize).reshape(m, -1)
    d_pair[idx[1:]] = np.abs(np.diff(flat, axis=0)).mean(1)
    w = max(1, int(step_window))
    if w == 1:
        d_step[:] = d_pair
        return d_step, d_pair
    for j in range(1, m):
        b0, a1 = max(0, j - w), min(m, j + w)
        before = np.median(flat[b0:j], axis=0) if j - b0 > 1 else flat[b0]
        after = np.median(flat[j:a1], axis=0) if a1 - j > 1 else flat[j]
        d_step[idx[j]] = np.abs(after - before).mean()
    return d_step, d_pair


def change_signal(crops, ok=None, blur: float = 1.0, normalize: bool = True, step_window: int = 3) -> np.ndarray:
    """d_step of change_signals (kept for simple uses)."""
    return change_signals(crops, ok, blur, normalize, step_window)[0]


def running_median(x: np.ndarray, win: int) -> np.ndarray:
    from scipy.ndimage import median_filter
    win = max(1, int(win) | 1)
    return median_filter(np.asarray(x, float), size=win, mode="nearest")


def auto_threshold(d: np.ndarray, k: float = 6.0) -> float:
    v = d[1:] if len(d) > 1 else d
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.inf
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return med + k * max(mad, 1e-6)


def detect_changes(d: np.ndarray, thr: float, min_gap: int) -> np.ndarray:
    """Indices k with d(k) > thr that are the largest within +-min_gap."""
    cand = np.flatnonzero(d > thr)
    if cand.size == 0:
        return cand
    order = cand[np.argsort(-d[cand], kind="stable")]
    taken = np.zeros(len(d), bool)
    keep = []
    g = max(1, int(min_gap))
    for k in order:
        if taken[max(0, k - g):k + g + 1].any():
            continue
        keep.append(k)
        taken[k] = True
    return np.array(sorted(keep), int)


def localize(det: np.ndarray, d_pair: np.ndarray | None, w: int) -> np.ndarray:
    """Move each detection to the photo pair with the largest neighbour
    difference within +-(w-1): the step detector has a plateau of w-ish
    photos, the real switch is the pair that differs most."""
    if d_pair is None or w <= 1 or not len(det):
        return det
    n = len(d_pair)
    out = []
    for k in det:
        a, b = max(1, k - (w - 1)), min(n, k + w)
        out.append(a + int(np.argmax(d_pair[a:b])))
    return np.array(sorted(set(out)), int)


# ══ 5. Scan ═════════════════════════════════════════════════════════════════

def explained(phi, T, x_prev, x_k, P: float, eps: float = 0.0) -> np.ndarray:
    """Boolean (..., K): a multiple of P lies in (t(k-1) - eps, t(k) + eps] for
    t = phi + T*x."""
    phi = np.asarray(phi, float)
    T = np.asarray(T, float)
    t1 = phi[..., None] + T[..., None] * x_k + eps
    return np.mod(t1, P) < T[..., None] * (x_k - x_prev) + 2 * eps


def _grid_best(phis, Ts, xp, xk, P, eps):
    FP, FT = np.meshgrid(phis, Ts)
    FS = explained(FP.ravel(), FT.ravel(), xp, xk, P, eps).sum(-1).reshape(FP.shape)
    best = FS.max()
    ii, jj = np.nonzero(FS == best)
    # the middle of the best cells (they form a patch)
    j = len(ii) // 2
    order = np.lexsort((FP[ii, jj], FT[ii, jj]))
    i_m, j_m = ii[order[j]], jj[order[j]]
    return float(FP[i_m, j_m]), float(FT[i_m, j_m]), int(best)


def scan(x_prev: np.ndarray, x_k: np.ndarray, P: float, T_lo: float, T_hi: float,
         phi_step: float = 0.25, T_step: float = 0.0, eps: float = 0.0, progress=None) -> dict:
    """Score S(phi, T) = number of explained changes on a coarse grid, then
    two finer grids around the best cell. Returns the grids, the coarse
    score map and the best (phi, T, score)."""
    x_prev = np.asarray(x_prev, float)
    x_k = np.asarray(x_k, float)
    K = len(x_k)
    span = float(x_k.max() - x_prev.min()) if K else 1.0
    if T_step <= 0:
        # moving T by T_step shifts the far end by span*T_step: keep that < ~P/8
        T_step = max(1e-7, min((T_hi - T_lo) / 20.0, P / 8.0 / max(span, 1.0)))
    phis = np.arange(0.0, P, phi_step)
    Ts = np.arange(T_lo, T_hi + T_step * 0.5, T_step)
    S = np.zeros((len(Ts), len(phis)), np.int32)
    for i, T in enumerate(Ts):
        if K:
            S[i] = explained(phis, np.full_like(phis, T), x_prev, x_k, P, eps).sum(-1)
        if progress is not None and i % 32 == 0:
            progress(i, len(Ts), "Scanning (phase, T)")
    i, j = np.unravel_index(int(np.argmax(S)), S.shape)
    phi_b, T_b = float(phis[j]), float(Ts[i])
    ps, ts = phi_step, T_step
    best = int(S[i, j])
    for _ in range(2):
        phi_b, T_b, best = _grid_best(phi_b + np.linspace(-ps, ps, 41), T_b + np.linspace(-ts, ts, 41),
                                      x_prev, x_k, P, eps)
        ps, ts = ps / 10.0, ts / 10.0
    return {"phis": phis, "Ts": Ts, "S": S, "phi": float(np.mod(phi_b, P)), "T": T_b, "score": best, "K": K,
            "T_step": T_step, "phi_step": phi_step}


def scan_phase(x_prev, x_k, P: float, T: float, eps: float = 0.0, step: float = 0.05) -> tuple[float, int]:
    """Best phase for a fixed T (another segment of the same camera)."""
    phis = np.arange(0.0, P, step)
    if not len(x_k):
        return 0.0, 0
    S = explained(phis, np.full_like(phis, T), np.asarray(x_prev, float), np.asarray(x_k, float), P, eps).sum(-1)
    best = S.max()
    j = np.flatnonzero(S == best)
    return float(phis[j[len(j) // 2]]), int(best)


# ══ 6. Refine ═══════════════════════════════════════════════════════════════

def model_basis(x: np.ndarray, seg: np.ndarray, n_seg: int, knots: np.ndarray) -> np.ndarray:
    """t = B @ theta: one offset per segment, a common slope, and for drift
    the slope changes at the interior knots (a continuous piecewise line)."""
    x = np.asarray(x, float)
    cols = [(np.asarray(seg) == s).astype(float) for s in range(n_seg)]
    cols.append(x)
    for kn in knots[1:-1]:
        cols.append(np.maximum(x - kn, 0.0))
    return np.stack(cols, -1)


def fit_strips(Bp: np.ndarray, Bk: np.ndarray, m: np.ndarray, P: float, eps: float,
               slope_rows: np.ndarray, T_lo: float, T_hi: float):
    """Largest-margin model: maximize delta subject to, for every change,
        t(k-1) + delta <= m*P + eps   and   t(k) - delta >= m*P - eps,
    every slope (slope_rows @ theta) within [T_lo, T_hi]. Returns
    (theta, delta, slack per change). delta >= 0: all strips satisfied."""
    from scipy.optimize import linprog
    nth = Bp.shape[1]
    A = np.vstack([np.c_[Bp, np.ones(len(m))], np.c_[-Bk, np.ones(len(m))],
                   np.c_[slope_rows, np.zeros(len(slope_rows))], np.c_[-slope_rows, np.zeros(len(slope_rows))]])
    b = np.r_[m * P + eps, -m * P + eps, np.full(len(slope_rows), T_hi), np.full(len(slope_rows), -T_lo)]
    c = np.zeros(nth + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * nth + [(None, P)], method="highs")
    if not res.success:
        raise RuntimeError(f"strip fit failed: {res.message}")
    theta, delta = res.x[:nth], float(res.x[-1])
    slack = np.minimum(m * P + eps - Bp @ theta, Bk @ theta - (m * P - eps))
    return theta, delta, slack


def slope_range(Bp, Bk, m, P, eps, slope_rows, T_lo, T_hi) -> tuple[float, float]:
    """Smallest and largest common slope (column n_seg) with every strip satisfied."""
    from scipy.optimize import linprog
    nth = Bp.shape[1]
    A = np.vstack([Bp, -Bk, slope_rows, -slope_rows])
    b = np.r_[m * P + eps, -m * P + eps, np.full(len(slope_rows), T_hi), np.full(len(slope_rows), -T_lo)]
    out = []
    for sgn in (1.0, -1.0):
        c = sgn * slope_rows[0]
        res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * nth, method="highs")
        out.append(float(slope_rows[0] @ res.x) if res.success else (T_lo if sgn > 0 else T_hi))
    return out[0], out[1]


def clip_polygon(poly: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Keep the part of a convex polygon (V, 2) with a*u + b*v <= c."""
    if len(poly) == 0:
        return poly
    out = []
    n = len(poly)
    for i in range(n):
        P1, P2 = poly[i], poly[(i + 1) % n]
        f1, f2 = a * P1[0] + b * P1[1] - c, a * P2[0] + b * P2[1] - c
        if f1 <= 0:
            out.append(P1)
        if (f1 < 0 < f2) or (f2 < 0 < f1):
            s = f1 / (f1 - f2)
            out.append(P1 + s * (P2 - P1))
    return np.array(out) if out else np.zeros((0, 2))


def feasible_polygon(x_prev, x_k, m, P: float, eps: float, a_c: float, T_lo: float, T_hi: float,
                     xc: float) -> np.ndarray:
    """Exact feasible region of a straight line t = a + T*(x - xc) as a polygon
    of vertices (a, T): every strip  a + T*(x_prev-xc) <= mP + eps  and
    a + T*(x_k-xc) >= mP - eps, T in [T_lo, T_hi]."""
    box = np.array([[a_c - P, T_lo], [a_c + P, T_lo], [a_c + P, T_hi], [a_c - P, T_hi]], float)
    poly = box
    for xp, xk, mm in zip(np.asarray(x_prev, float), np.asarray(x_k, float), np.asarray(m, float)):
        poly = clip_polygon(poly, 1.0, xp - xc, mm * P + eps)
        poly = clip_polygon(poly, -1.0, -(xk - xc), -(mm * P - eps))
        if len(poly) == 0:
            break
    return poly


def _poly_centroid(poly: np.ndarray) -> tuple[float, float]:
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2
    if abs(A) < 1e-15:
        return float(x.mean()), float(y.mean())
    return float(((x + x1) * cr).sum() / (6 * A)), float(((y + y1) * cr).sum() / (6 * A))


@dataclass
class SyncResult:
    n: int
    d: np.ndarray                      # change signal used for detection (N,)
    d_pair: np.ndarray                 # neighbour difference (N,)
    thr: float
    detected: np.ndarray               # all candidate changes k (after manual edits)
    inlier: np.ndarray                 # bool per detected change: explained by the final model
    minute: np.ndarray                 # period number m(k) per detected change (-1 = outlier), model frame
    t: np.ndarray                      # time of every photo (N,)
    t_lo: np.ndarray                   # hard limits (approximate for pieces > 1, see notes)
    t_hi: np.ndarray
    T: float                           # mean interval
    delta: float                       # margin (s): >= 0 all strips fit
    width: float                       # max of t_hi - t_lo (s)
    seg: np.ndarray                    # segment of every photo
    scan: dict
    polygon: np.ndarray                # (V, 2) in (a, T), a = t at x = xc (one segment, one piece)
    xc: float
    a_c: float                         # estimate at xc (for the polygon plot)
    slack: np.ndarray                  # per detected change (NaN for outliers)
    offset_periods: np.ndarray         # whole periods added, per segment
    offset_source: list                # per segment: "none", "t_ref", "anchors", "slot gap"
    ref_residual: np.ndarray | None    # t_ref - t (s) when a reference was given
    anchor_residual: list              # per anchor: clock time - t
    notes: list
    timings: dict

    @property
    def minute_decided(self) -> bool:
        return all(s in ("t_ref", "anchors") for s in self.offset_source)

    def minute_text(self) -> str:
        srcs = sorted(set(self.offset_source))
        if srcs == ["none"]:
            return "not decided"
        return "by " + " / ".join(srcs)

    def status(self) -> str:
        return (f"inliers {int(self.inlier.sum())}/{len(self.detected)}, T = {self.T:.5f} s, "
                f"width {self.width:.2f} s, minute: {self.minute_text()}")


def segments_from_slot(x: np.ndarray, seg: np.ndarray | None, min_gap_slots: float = 2.0) -> np.ndarray:
    """Segment ids 0..S-1 in order (one segment when seg is not given).

    A new segment (own offset) starts only where seg changes AND the slot
    jumps by at least min_gap_slots: Photo Timestamp Refine also changes
    seg_id between stable runs of the same camera clock (slot jump 1),
    which must not cut the line."""
    n = len(x)
    if seg is None or len(seg) != n or n == 0:
        return np.zeros(n, int)
    seg = np.asarray(seg)
    x = np.asarray(x, float)
    cut = np.zeros(n, bool)
    cut[1:] = (seg[1:] != seg[:-1]) & (np.diff(x) >= float(min_gap_slots))
    return np.cumsum(cut).astype(int)


def detect(d_step: np.ndarray, d_pair: np.ndarray, p: SyncParams, edits: Edits | None = None
           ) -> tuple[np.ndarray, np.ndarray, float]:
    """(signal d, detected changes, threshold)."""
    n = len(d_step)
    P, Tn = float(p.period), float(p.t_nominal)
    per = max(3, int(round(P / max(Tn, 1e-6))))
    d = d_step - running_median(d_step, per) if p.baseline else d_step.copy()
    d[0] = 0.0
    thr = float(p.threshold) if p.threshold > 0 else auto_threshold(d, p.thr_k)
    min_gap = max(1, int(round(p.min_gap_frac * per)))
    det = localize(detect_changes(d, thr, min_gap), d_pair, int(p.step_window))
    edits = edits or Edits()
    false = {int(k) for k in edits.false_changes}
    det = np.array(sorted((set(det.tolist()) - false) | {int(k) for k in edits.added_changes if 0 < k < n}), int)
    return d, det, thr


def solve(d_step: np.ndarray, p: SyncParams, x: np.ndarray | None = None, edits: Edits | None = None,
          t_ref: np.ndarray | None = None, seg: np.ndarray | None = None, d_pair: np.ndarray | None = None,
          ok: np.ndarray | None = None, progress=None) -> SyncResult:
    """Steps 4 to 7 on a change signal (N,). x = slot of every photo (default:
    the index; from Photo Timestamp Refine when shots were missed); seg =
    segment of every photo (the camera was restarted: independent offsets,
    common interval)."""
    timings = {}
    t0 = time.perf_counter()
    n = len(d_step)
    x = np.arange(n, dtype=float) if x is None else np.asarray(x, float)
    d_pair = d_step if d_pair is None else d_pair
    edits = edits or Edits()
    notes: list[str] = []
    P, Tn, eps = float(p.period), float(p.t_nominal), max(0.0, float(p.eps))
    T_lo, T_hi = Tn - abs(p.t_tol), Tn + abs(p.t_tol)
    # a gap is a new offset when its slot count may be off by one: ~P/2
    segs = segments_from_slot(x, seg, max(2.0, 0.5 * P / max(Tn, 1e-6)))
    n_seg = int(segs.max()) + 1 if n else 1
    d, det, thr = detect(d_step, d_pair, p, edits)
    det = det[(det > 0) & (det < n)]
    if ok is not None:
        okb = np.asarray(ok, bool)
        # a change at k is between the last readable photo before k and k
        det = det[okb[det]]
    else:
        okb = np.ones(n, bool)
    readable = np.flatnonzero(okb)
    prev = np.full(n, -1, int)
    if len(readable):
        pos = np.searchsorted(readable, np.arange(n)) - 1
        prev = np.where(pos >= 0, readable[np.clip(pos, 0, None)], -1)
    det = det[prev[det] >= 0]
    det = det[segs[prev[det]] == segs[det]]                     # never across a segment boundary
    timings["detect"] = time.perf_counter() - t0
    if len(det) < 2:
        raise ValueError(f"only {len(det)} change(s) detected (threshold {thr:.3g}); lower the threshold "
                         "or check the ROI")
    kp = prev[det]
    xp, xk = x[kp], x[det]
    sk = segs[det]

    # 5. scan: the segment with most changes gives (phase, T); the others their phase
    t1 = time.perf_counter()
    main = int(np.bincount(sk, minlength=n_seg).argmax())
    mm = sk == main
    sc = scan(xp[mm], xk[mm], P, T_lo, T_hi, p.phi_step, p.T_step, eps, progress)
    T = sc["T"]
    phis = np.zeros(n_seg)
    for s in range(n_seg):
        if s == main:
            phis[s] = sc["phi"]
        else:
            ms = sk == s
            phis[s] = scan_phase(xp[ms], xk[ms], P, T, eps)[0]
    inl = np.mod(phis[sk] + T * xk + eps, P) < T * (xk - xp) + 2 * eps
    # a segment with fewer than 2 explained changes has no phase of its own:
    # it continues the main segment's line over the slot gap
    weak = [s for s in range(n_seg) if s != main and int(inl[sk == s].sum()) < 2]
    for s in weak:
        phis[s] = phis[main]
        ms = sk == s
        inl[ms] = np.mod(phis[s] + T * xk[ms] + eps, P) < T * (xk[ms] - xp[ms]) + 2 * eps
    timings["scan"] = time.perf_counter() - t1

    # 6. refine
    t1 = time.perf_counter()
    n_pieces = max(1, int(p.n_pieces))
    knots = np.linspace(x.min(), x.max(), n_pieces + 1)
    B = model_basis(x, segs, n_seg, knots)
    Bp, Bk = B[kp], B[det]
    # slope of every piece = slope column + the ramp columns of earlier knots
    nramp = len(knots) - 2
    slope_rows = np.zeros((nramp + 1, B.shape[1]))
    for j in range(nramp + 1):
        slope_rows[j, n_seg:n_seg + 1 + j] = 1.0
    theta = np.r_[phis, T, np.zeros(nramp)]
    poly = np.zeros((0, 2))
    xc = float(np.mean(xk)) if len(xk) else 0.0
    a_c = 0.0
    delta = 0.0
    if n_seg == 1 and n_pieces == 1:
        # exact: inliers of the max-consensus point, then their feasible polygon
        tt_k = phis[sk] + T * xk
        mk = np.floor((tt_k + eps) / P)
        for _it in range(max(1, int(p.max_iter))):
            poly = feasible_polygon(xp[inl], xk[inl], mk[inl], P, eps, phis[0] + T * xc, T_lo, T_hi, xc)
            if len(poly) < 3:
                break
            a_m, T_m = _poly_centroid(poly)
            # strips that the polygon's centre also explains (adds changes the grid point just missed)
            t_p, t_k = a_m + T_m * (xp - xc), a_m + T_m * (xk - xc)
            mk_new = np.floor((t_k + eps) / P)
            inl_new = mk_new * P >= t_p - eps
            if np.array_equal(inl_new, inl) or inl_new.sum() < inl.sum():
                break
            trial = feasible_polygon(xp[inl_new], xk[inl_new], mk_new[inl_new], P, eps, a_m, T_lo, T_hi, xc)
            if len(trial) < 3:
                break
            inl, mk, poly = inl_new, mk_new, trial
        if len(poly) >= 3:
            a_c, T_m = _poly_centroid(poly)
            theta = np.r_[a_c - T_m * xc, T_m]
            vals = poly[:, 0][None, :] + poly[:, 1][None, :] * (x - xc)[:, None]
            t_lo, t_hi = vals.min(1), vals.max(1)
            t = B @ theta
            tk_ = B[det] @ theta
            delta = float(np.min(np.minimum(mk[inl] * P + eps - Bp[inl] @ theta, Bk[inl] @ theta - (mk[inl] * P - eps))))
        else:
            notes.append("no line passes through all explained changes; using the largest-margin fit")
    if len(poly) < 3:
        for _it in range(max(1, int(p.max_iter))):
            tt_p, tt_k = Bp @ theta, Bk @ theta
            mk = np.floor((tt_k + eps) / P)
            inl = mk * P >= tt_p - eps - 0.5 * Tn
            if inl.sum() < 2:
                raise ValueError("fewer than 2 changes are explained; check the ROI, period and interval")
            theta_new, delta, sl = fit_strips(Bp[inl], Bk[inl], mk[inl], P, eps, slope_rows, T_lo, T_hi)
            while delta < -1e-9 and inl.sum() > 2:
                keep = np.flatnonzero(inl)
                inl[keep[int(np.argmin(sl))]] = False
                theta_new, delta, sl = fit_strips(Bp[inl], Bk[inl], mk[inl], P, eps, slope_rows, T_lo, T_hi)
            done = np.allclose(theta_new, theta, atol=1e-6)
            theta = theta_new
            if done:
                break
        weak = sorted(set(weak) | {s for s in range(n_seg) if s != main and int(inl[sk == s].sum()) < 2})
        for s in weak:
            theta[s] = theta[main]
            inl[sk == s] = False
        t = B @ theta
        tk_ = Bk @ theta
        # limits: per segment, the polygon of that segment's strips with the slope range of all of them
        t_lo, t_hi = t - Tn / 2, t + Tn / 2
        if n_pieces == 1:
            s_lo, s_hi = slope_range(Bp[inl], Bk[inl], mk[inl], P, eps, slope_rows, T_lo, T_hi)
            for s in range(n_seg):
                ms = inl & (sk == s)
                rows = segs == s
                if ms.sum() < 1:
                    continue
                xs = float(np.mean(xk[ms]))
                pg = feasible_polygon(xp[ms], xk[ms], mk[ms], P, eps, theta[s] + theta[n_seg] * xs,
                                      s_lo - 1e-9, s_hi + 1e-9, xs)
                if len(pg) >= 3:
                    vals = pg[:, 0][None, :] + pg[:, 1][None, :] * (x[rows] - xs)[:, None]
                    t_lo[rows], t_hi[rows] = vals.min(1), vals.max(1)
                    a_s, T_s = _poly_centroid(pg)           # the middle of what is possible
                    t[rows] = a_s + T_s * (x[rows] - xs)
        else:
            notes.append("pieces > 1: t_lo / t_hi are approximate (t -+ T/2)")
        for s in weak:
            rows = segs == s
            t_lo[rows], t_hi[rows] = t[rows] - P / 2, t[rows] + P / 2
            notes.append(f"segment {s} has fewer than 2 explained changes: its times continue the main segment "
                         "over the slot gap (limits +-P/2)")
    timings["refine"] = time.perf_counter() - t1

    slack = np.full(len(det), np.nan)
    slack[inl] = np.minimum(mk[inl] * P + eps - Bp[inl] @ theta, Bk[inl] @ theta - (mk[inl] * P - eps))
    minute = np.where(inl, mk, -1).astype(int)
    Tm = float(theta[n_seg]) if nramp == 0 else float((t[-1] - t[0]) / (x[-1] - x[0])) if x[-1] != x[0] else T

    # 7. whole periods, per segment
    shift = np.zeros(n_seg, int)
    src = ["none"] * n_seg
    ref_ok = t_ref is not None and len(t_ref) == n
    for s in range(n_seg):
        rows = segs == s
        base = -int(np.floor(t[rows][0] / P))            # default: first photo of the segment in [0, P)
        ans = [anchor_shift(t[k], sv, P) for k, sv in edits.anchors if 0 <= k < n and segs[k] == s]
        if ans:
            shift[s] = int(np.round(np.median(ans)))
            src[s] = "anchors"
        elif ref_ok and np.isfinite(np.asarray(t_ref, float)[rows]).any():
            shift[s] = int(np.round(np.nanmedian(np.asarray(t_ref, float)[rows] - t[rows]) / P))
            src[s] = "t_ref"
        elif s > 0:
            # continue from the previous segment over the slot gap
            prev_rows = np.flatnonzero(segs == s - 1)
            i0, i1 = prev_rows[-1], np.flatnonzero(rows)[0]
            guess = t[i0] + shift[s - 1] * P + Tm * (x[i1] - x[i0])
            shift[s] = int(np.round((guess - t[i1]) / P))
            src[s] = "slot gap"
        else:
            shift[s] = base
    add = shift[segs] * P
    t, t_lo, t_hi = t + add, t_lo + add, t_hi + add
    ref_res = None
    if ref_ok:
        ref_res = np.asarray(t_ref, float) - t
        if np.nanmax(np.abs(ref_res - np.nanmedian(ref_res))) > P / 2:
            notes.append("t_ref and the clock disagree by more than P/2 somewhere: the minute may be wrong there "
                         "(see the Minute tab)")
    elif t_ref is not None:
        notes.append(f"t_ref has {len(t_ref)} values for {n} photos: ignored")
    anchor_res = [float(sv - t[k]) for k, sv in edits.anchors if 0 <= k < n]
    if anchor_res and np.ptp(anchor_res) > P / 2:
        notes.append("anchors disagree by more than P/2: check them")
    if "slot gap" in src:
        notes.append("the minute of a later segment is guessed from the slot gap; add an anchor there to be sure")
    if not ok_all(okb):
        notes.append(f"{int((~okb).sum())} photos unreadable or the tracked ROI left the region: their times come "
                     "from the model only")
    width = float(np.max(t_hi - t_lo)) if n else 0.0
    timings["total"] = time.perf_counter() - t0
    return SyncResult(n=n, d=d, d_pair=d_pair, thr=thr, detected=det, inlier=inl, minute=minute, t=t, t_lo=t_lo,
                      t_hi=t_hi, T=Tm, delta=float(delta), width=width, seg=segs, scan=sc, polygon=poly, xc=xc,
                      a_c=a_c, slack=slack, offset_periods=shift, offset_source=src, ref_residual=ref_res,
                      anchor_residual=anchor_res, notes=notes, timings=timings)


def anchor_shift(t_k: float, clock: float, P: float) -> int:
    """Whole periods to add to t_k for an anchor. A clock value that is a
    multiple of P (typed as HH:MM) means "the photo shows this period":
    t_k is put inside [clock, clock + P). Any other value (HH:MM:SS) is a
    time: t_k is put nearest to it (it must be right within +-P/2)."""
    if abs(clock / P - round(clock / P)) < 1e-9:
        return int(np.floor(clock / P) - np.floor(t_k / P))
    return int(np.round((clock - t_k) / P))


def ok_all(ok) -> bool:
    return bool(np.all(ok))


def residuals(r: SyncResult, P: float) -> dict:
    """Per explained change k: t(prev) and t(k) minus the period boundary
    between them. Every bar should contain 0 (within eps)."""
    k = r.detected[r.inlier]
    if not len(k):
        return {"k": k, "lo": np.zeros(0), "hi": np.zeros(0)}
    prev = k - 1
    mid = 0.5 * (r.t[prev] + r.t[k])
    b = np.round(mid / P) * P
    return {"k": k, "lo": r.t[prev] - b, "hi": r.t[k] - b}


def parse_clock(text: str) -> float:
    """'HH:MM', 'HH:MM:SS(.f)' or seconds -> seconds."""
    s = str(text).strip()
    if not s:
        raise ValueError("empty time")
    if ":" not in s:
        return float(s)
    parts = [float(v) for v in s.split(":")]
    while len(parts) < 3:
        parts.append(0.0)
    h, m, sec = parts[:3]
    return h * 3600 + m * 60 + sec


def format_clock(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "nan"
    neg = seconds < 0
    s = abs(seconds)
    h = int(s // 3600)
    m = int(s // 60 % 60)
    sec = s - h * 3600 - m * 60
    return f"{'-' if neg else ''}{h:02d}:{m:02d}:{sec:06.3f}"
