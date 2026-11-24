"""
Multi-camera time synchronization engine (pure numpy / scipy / cv2, no Tk).

Used by the Multi-Camera Sync node (node_editor/nodes/multicam_sync_node.py,
whose module docstring explains the PROBLEM in detail). This module holds
the algorithms only, so they can be tested without a GUI.

Pipeline (names as in the node's glossary)

  1. sync_signal()       mesh-tracking result of one camera -> one scalar
                         SYNC SIGNAL per tracked frame (median u, v or
                         |(u, v)| displacement of the valid points).
  2. analyze_signal()    spike removal (Hampel filter) and segmentation of
                         the signal into ACTIVE SEGMENTS (= loading blocks)
                         and HOLDS.
  3. coarse_sync()       Stage 1. For every camera, against the REFERENCE
                         CAMERA (the camera of the time-zero frame):
                           a. global offset: cross-correlation of the
                              standardized signals + activity masks;
                           b. BLOCK CORRESPONDENCE: order-preserving
                              matching of the loading blocks (DP);
                           c. ANCHORS: local cross-correlation inside every
                              matched block (long blocks are split into
                              several windows -> several anchors);
                           d. TIME MAP: piecewise-linear interpolation of
                              the anchors (default) or, optionally, a
                              per-frame refinement on top of it.
  4. fine_sync_*()       Stage 2. A small extra shift (within +- a few frame
                         intervals) per camera, found by correlation of the
                         sync signals or by minimizing the reprojection
                         error of triangulated points (constant, rolling-
                         shutter-linear or per-point shift).

Times
  prior      a camera's own clock for every frame of its sequence, seconds
             (k * nominal interval, or EXIF-refined date taken). Only
             DIFFERENCES of prior times are trusted.
  common     the common timeline: seconds after the time-zero frame.
All arrays of one camera are indexed by TRACKED-frame position i (0..S-1);
cam.frames[i] is the sequence frame index (0-based) of row i.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    from scipy.ndimage import median_filter as _median_filter
except Exception:                       # pragma: no cover - scipy is a dependency of the app
    _median_filter = None


# ══ Data ═══════════════════════════════════════════════════════════════════

@dataclass
class CameraSeries:
    """Everything the engine needs to know about one camera."""
    name: str
    n_frames: int                       # frames in the whole sequence
    dt_nom: float                       # nominal frame interval (s)
    frames: np.ndarray                  # (S,) tracked frame indices, 0-based, increasing
    points: np.ndarray                  # (S, P, 2) tracked image points (px), NaN = lost
    status: np.ndarray | None = None    # (S, P) nonzero = valid; None = finite points are valid
    prior: np.ndarray | None = None     # (n_frames,) own clock (s); None = k * dt_nom
    image_size: tuple | None = None     # (width, height) px
    signal_points: np.ndarray | None = None   # indices of the points the sync signal uses; None = all
    manual_blocks: list | None = None   # [(first, last)] 0-based frames, inclusive: replace the automatic blocks

    def prior_times(self) -> np.ndarray:
        if self.prior is not None and len(self.prior) == self.n_frames:
            return np.asarray(self.prior, dtype=np.float64)
        return np.arange(self.n_frames, dtype=np.float64) * self.dt_nom

    def valid_mask(self) -> np.ndarray:
        ok = np.isfinite(self.points).all(axis=-1)
        if self.status is not None:
            ok &= np.asarray(self.status) != 0
        return ok


@dataclass
class SignalParams:
    component: str = "mag"              # "u" | "v" | "mag" = sqrt(u^2 + v^2) | "principal"
    spike_window: int = 7               # frames of the Hampel filter window (odd)
    spike_k: float = 6.0                # spike = more than k robust sigmas from the local median
    activity_window_s: float | None = None   # None = max(8 intervals, recording span / 300)
    sensitivity: float = 1.0            # larger = more frames count as active
    min_hold_s: float | None = None     # shorter holds are merged into the block; None = 1.5 windows
    min_block_s: float | None = None    # shorter blocks are dropped; None = 1 window

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "SignalParams":
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p


@dataclass
class SignalResult:
    t_prior: np.ndarray                 # (S,) prior time of every tracked frame
    raw: np.ndarray                     # (S,) sync signal before spike removal (NaN = no valid point)
    x: np.ndarray                       # (S,) cleaned signal (spikes replaced, gaps interpolated)
    spike: np.ndarray                   # (S,) bool
    active: np.ndarray                  # (S,) bool
    blocks: list                        # [(i0, i1)] inclusive tracked-row ranges of loading blocks
    activity: np.ndarray                # (S,) moving range of x
    threshold: float                    # activity threshold used
    noise: float                        # baseline noise (robust sigma of frame-to-frame changes)
    auto_blocks: list | None = None     # the automatic blocks (also when manual ones are used)


@dataclass
class CoarseParams:
    zero_cam: int = 0                   # camera of the time-zero frame (= reference camera)
    zero_frame: int = 0                 # its sequence frame index (0-based)
    map_mode: str = "piecewise"         # "piecewise" | "per_frame"
    max_offset_s: float | None = None   # |global offset| limit; None = no limit
    anchor_window_s: float | None = None    # None = max(40 intervals, recording span / 30)
    min_corr: float = 0.5               # anchors with a weaker correlation are dropped
    per_frame_jitter: float = 0.1       # per-frame mode: expected frame-to-frame jitter (fraction of an interval)
    manual_offset: dict = field(default_factory=dict)   # cam -> offset (s), replaces the global estimate
    manual_links: dict = field(default_factory=dict)    # cam -> [(block_c, block_ref)] 0-based
    sign: dict = field(default_factory=dict)            # cam -> +1 / -1 (missing = auto)
    # Anchors, see "Anchors" in coarse_sync():
    anchor_sources: tuple = ("windows", "peaks")         # any of "windows", "peaks", "edges"
    peak_prominence: float = 0.2        # a peak must rise this fraction of its block's range above its surroundings
    peak_tol: float = 0.25              # peaks are paired within this fraction of the peak spacing
    manual_peak_links: dict = field(default_factory=dict)   # cam -> [((block_c, peak_c), (block_ref, peak_ref))]
    anchors_off: dict = field(default_factory=dict)         # cam -> {anchor id} switched off by the user

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["manual_offset"] = {str(k): float(v) for k, v in self.manual_offset.items()}
        d["manual_links"] = {str(k): [list(map(int, p)) for p in v] for k, v in self.manual_links.items()}
        d["sign"] = {str(k): int(v) for k, v in self.sign.items()}
        d["anchor_sources"] = list(self.anchor_sources)
        d["manual_peak_links"] = {str(k): [[list(map(int, a)), list(map(int, b))] for a, b in v]
                                  for k, v in self.manual_peak_links.items()}
        d["anchors_off"] = {str(k): sorted(v) for k, v in self.anchors_off.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "CoarseParams":
        p = cls()
        for k, v in (d or {}).items():
            if not hasattr(p, k):
                continue
            if k == "manual_offset":
                v = {int(a): float(b) for a, b in (v or {}).items()}
            elif k == "manual_links":
                v = {int(a): [tuple(int(x) for x in pair) for pair in b] for a, b in (v or {}).items()}
            elif k == "sign":
                v = {int(a): int(b) for a, b in (v or {}).items()}
            elif k == "anchor_sources":
                v = tuple(v or ())
            elif k == "manual_peak_links":
                v = {int(a): [(tuple(map(int, x)), tuple(map(int, y))) for x, y in b] for a, b in (v or {}).items()}
            elif k == "anchors_off":
                v = {int(a): set(b) for a, b in (v or {}).items()}
            setattr(p, k, v)
        return p


@dataclass
class CameraSync:
    """Stage-1 result of one camera."""
    offset: float                       # global offset: common ~ prior + offset
    sign: int                           # +1, or -1 when this camera sees the motion mirrored
    links: list                         # [(block_c, block_ref)] 0-based
    anchor_tau: np.ndarray              # anchors: prior time ...
    anchor_t: np.ndarray                # ... and common time
    anchor_corr: np.ndarray
    anchor_block: np.ndarray            # block (of this camera) the anchor belongs to
    anchor_used: np.ndarray             # bool: kept for the time map
    t_all: np.ndarray                   # (n_frames,) common time of every frame
    slope: float                        # mean rate: d common / d prior
    per_frame_shift: np.ndarray | None  # (S,) per-frame correction added on top of the map
    global_score: float
    warnings: list
    anchor_src: list = field(default_factory=list)  # per anchor: "window" | "peak" | "start" | "end" | "manual"
    anchor_id: list = field(default_factory=list)   # per anchor: stable id, e.g. "w2.1", "p2.3", "s2", "m2.3"
    anchor_ref: list = field(default_factory=list)  # per anchor: reference block (0-based) or -1
    anchor_off: np.ndarray | None = None            # bool: switched off by the user
    peaks: dict = field(default_factory=dict)       # block -> [peak dict] of this camera (see find_block_peaks)


@dataclass
class CoarseResult:
    ref: int
    cams: list                          # CameraSync per camera (the reference camera too)
    warnings: list
    ref_peaks: dict = field(default_factory=dict)   # reference block -> [peak dict] (tau = common time)


# ══ 1. Sync signal ═════════════════════════════════════════════════════════

def sync_signal(cam: CameraSeries, component: str = "mag") -> np.ndarray:
    """(S,) median displacement of the valid points from their position in
    the first tracked frame where each point is valid (only the points in
    cam.signal_points when given). Lost points (status 0 / NaN) are left out
    of each frame's median; a spike of the resulting signal is removed later
    (remove_spikes). NaN where no point is valid. component:
      "u", "v"     horizontal / vertical image displacement (signed);
      "mag"        sqrt(u^2 + v^2) of the median (u, v) vector: independent
                   of the camera's view direction and never mirrored, but it
                   depends on the zero position -- the first tracked frame
                   should show the specimen AT REST (before the test), in the
                   same state for every camera;
      "principal"  (u, v) projected on the direction of largest motion
                   (PCA): signed, independent of the zero position; its sign
                   is arbitrary (mirroring is detected automatically)."""
    pts = np.asarray(cam.points, dtype=np.float64)
    S = pts.shape[0]
    if S == 0:
        return np.zeros(0)
    pts = pts.reshape(S, -1, 2)
    ok = cam.valid_mask().reshape(S, -1)
    if cam.signal_points is not None and len(cam.signal_points):      # the user's choice of points
        idx = np.asarray(cam.signal_points, dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < pts.shape[1])]
        if len(idx):
            pts, ok = pts[:, idx], ok[:, idx]
    first = np.argmax(ok, axis=0)                       # first valid row of every point
    has = ok.any(axis=0)
    base = pts[first, np.arange(pts.shape[1])]           # (P, 2)
    d = np.where(ok[..., None], pts - base[None], np.nan)
    d[:, ~has] = np.nan
    with np.errstate(all="ignore"):
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", RuntimeWarning)
            u = np.nanmedian(d[..., 0], axis=1)
            v = np.nanmedian(d[..., 1], axis=1)
    if component == "u":
        return u
    if component == "v":
        return v
    if component == "principal":
        uv = np.stack([u, v], 1)
        ok = np.isfinite(uv).all(1)
        if ok.sum() < 2:
            return u
        c = uv[ok] - uv[ok].mean(0)
        _w, vec = np.linalg.eigh(c.T @ c)
        return uv @ vec[:, -1]
    return np.sqrt(u * u + v * v)


def _fill_nan(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _rolling_median(x: np.ndarray, w: int) -> np.ndarray:
    w = max(1, int(w) | 1)
    if _median_filter is not None:
        return _median_filter(x, size=w, mode="nearest")
    pad = w // 2
    xp = np.pad(x, pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(xp, w)
    return np.median(win, axis=1)


def _rolling_range(x: np.ndarray, w: int) -> np.ndarray:
    w = max(1, int(w))
    if w <= 1 or len(x) == 0:
        return np.zeros_like(x)
    try:
        from scipy.ndimage import maximum_filter1d, minimum_filter1d
        return maximum_filter1d(x, w, mode="nearest") - minimum_filter1d(x, w, mode="nearest")
    except Exception:                    # pragma: no cover
        pad = w // 2
        xp = np.pad(x, (pad, w - 1 - pad), mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(xp, w)
        return win.max(axis=1) - win.min(axis=1)


def remove_spikes(x: np.ndarray, window: int = 7, k: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Hampel filter. A sample is a SPIKE when it is more than k robust
    sigmas away from the median of its window, where sigma is the larger of
    the local MAD and the global baseline noise (so a quiet hold does not make
    every tiny wiggle a spike). Spikes are replaced by the local median.
    Returns (cleaned x, spike mask)."""
    x = _fill_nan(x)
    if len(x) < 3:
        return x, np.zeros(len(x), bool)
    med = _rolling_median(x, window)
    dev = np.abs(x - med)
    local = 1.4826 * _rolling_median(dev, window)
    noise = _noise_level(x)
    sigma = np.maximum(local, max(noise, 1e-12))
    spike = dev > k * sigma
    out = np.where(spike, med, x)
    return out, spike


def _noise_level(x: np.ndarray) -> float:
    """Robust sigma of the frame-to-frame changes (dominated by holds and
    smooth motion, not by the few big steps)."""
    d = np.diff(x[np.isfinite(x)])
    if len(d) == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) of every run of True."""
    if len(mask) == 0:
        return []
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def analyze_signal(cam: CameraSeries, p: SignalParams | None = None) -> SignalResult:
    """Sync signal + spikes + active segments (loading blocks) of one camera."""
    p = p or SignalParams()
    raw = sync_signal(cam, p.component)
    t = cam.prior_times()[np.asarray(cam.frames, dtype=np.int64)] if len(cam.frames) else np.zeros(0)
    x, spike = remove_spikes(raw, p.spike_window, p.spike_k)
    S = len(x)
    if S == 0:
        return SignalResult(t, raw, x, spike, np.zeros(0, bool), [], np.zeros(0), 0.0, 0.0)
    dt = float(np.median(np.diff(t))) if S > 1 else cam.dt_nom
    dt = dt if dt > 0 else cam.dt_nom
    span = float(t[-1] - t[0]) if S > 1 else dt
    win_s = p.activity_window_s if p.activity_window_s else max(8.0 * dt, span / 300.0)
    w = max(3, int(round(win_s / dt)))
    activity = _rolling_range(x, w)
    # Baseline noise from the QUIETEST frames (lowest fifth of the activity):
    # a test with mostly motion would otherwise inflate it. The threshold is
    # a margin above the moving range that noise alone produces; it must not
    # depend on the largest motion, or small cycles (^v next to ^V) would
    # fall below it near their peaks. sensitivity > 1 lowers it.
    quiet = activity <= np.percentile(activity, 20)
    d = np.diff(x)
    dq = d[quiet[1:] & quiet[:-1]]
    noise = (float(1.4826 * np.median(np.abs(dq - np.median(dq))) / np.sqrt(2.0)) if len(dq) >= 5
             else _noise_level(x))
    amp = float(np.percentile(activity, 95)) if S else 0.0
    noise_range = 6.0 * noise * np.sqrt(max(1.0, np.log(w)))
    thr = max(noise_range, 0.01 * amp, 1e-9) / max(p.sensitivity, 1e-6)
    active = activity > thr if amp > thr else np.zeros(S, bool)
    min_hold = p.min_hold_s if p.min_hold_s else 1.5 * win_s
    min_block = p.min_block_s if p.min_block_s else 1.0 * win_s
    # The moving range widens a block by half a window on each side, so a
    # hold looks one window shorter than it is. Merge holds that are really
    # shorter than min_hold (a cycle's peaks may dip below the threshold),
    # then shrink the final blocks back (not the pieces before merging).
    half = w // 2
    runs = _runs(active)
    for (a0, a1), (b0, b1) in zip(runs[:-1], runs[1:]):
        if t[b0] - t[a1] + 2 * half * dt < min_hold:
            active[a1:b0 + 1] = True
    blocks = []
    for a0, a1 in _runs(active):
        if a1 - a0 + 1 > 2 * half + 1:
            a0, a1 = a0 + half, a1 - half
        if t[a1] - t[a0] >= min_block:
            blocks.append((a0, a1))
    auto_blocks = list(blocks)
    if cam.manual_blocks is not None:
        blocks = manual_block_rows(cam.frames, cam.manual_blocks)
    active[:] = False
    for a0, a1 in blocks:
        active[a0:a1 + 1] = True
    return SignalResult(t, raw, x, spike, active, blocks, activity, float(thr), noise, auto_blocks)


def manual_block_rows(frames: np.ndarray, ranges: list) -> list[tuple[int, int]]:
    """Frame ranges [(first, last)] (0-based, inclusive) -> tracked-row
    ranges [(i0, i1)] over `frames` (sorted tracked frame indices): the rows
    whose frames lie inside each range. Sorted; overlapping ranges merged;
    ranges without a tracked frame dropped."""
    frames = np.asarray(frames, dtype=np.int64)
    rows = []
    for f0, f1 in sorted((min(a, b), max(a, b)) for a, b in ranges):
        i0 = int(np.searchsorted(frames, f0, "left"))
        i1 = int(np.searchsorted(frames, f1, "right")) - 1
        if i0 > i1:
            continue
        if rows and i0 <= rows[-1][1]:
            rows[-1] = (rows[-1][0], max(rows[-1][1], i1))
        else:
            rows.append((i0, i1))
    return rows


# ══ Helpers: correlation on a uniform grid ═════════════════════════════════

def _standardize(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sel = x[mask] if mask is not None and mask.any() else x
    sel = sel[np.isfinite(sel)]
    if len(sel) == 0:
        return np.zeros_like(x)
    mu = float(np.median(sel))
    sd = float(np.std(sel))
    return (x - mu) / (sd if sd > 0 else 1.0)


def _resample(t: np.ndarray, x: np.ndarray, t0: float, h: float, n: int) -> np.ndarray:
    g = t0 + h * np.arange(n)
    out = np.interp(g, t, x)
    out[(g < t[0]) | (g > t[-1])] = np.nan
    return out


def _parabolic(cands: np.ndarray, score: np.ndarray, k: int) -> float:
    """Sub-step peak of score at index k (maximum)."""
    if 0 < k < len(score) - 1 and np.all(np.isfinite(score[k - 1:k + 2])):
        y0, y1, y2 = score[k - 1], score[k], score[k + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            off = 0.5 * (y0 - y2) / den
            if abs(off) <= 1:
                return float(cands[k] + off * (cands[k + 1] - cands[k]))
    return float(cands[k])


def global_offset(sc: SignalResult, sr: SignalResult, t_ref_common: np.ndarray, h: float,
                  max_offset: float | None, sign: int | None, use_sign: bool
                  ) -> tuple[float, int, float]:
    """Offset delta (common = prior_c + delta) of camera c against the
    reference, by FFT cross-correlation on a uniform grid of step h:
    standardized signals (sign-free when use_sign is False: the sign giving
    the higher peak wins) plus the activity masks. Returns (delta, sign,
    score)."""
    from scipy.signal import correlate, correlation_lags
    tc, tr = sc.t_prior, t_ref_common
    if len(tc) < 2 or len(tr) < 2:
        return (float(tr[0] - tc[0]) if len(tc) and len(tr) else 0.0), 1, 0.0
    nc = int(np.floor((tc[-1] - tc[0]) / h)) + 1
    nr = int(np.floor((tr[-1] - tr[0]) / h)) + 1
    limit = 4_000_000
    if nc + nr > limit:                  # very long, very fine: coarsen the grid
        f = (nc + nr) / limit
        h *= f
        nc, nr = int(nc / f) + 1, int(nr / f) + 1
    zc = np.nan_to_num(_resample(tc, _standardize(sc.x, sc.active), tc[0], h, nc))
    zr = np.nan_to_num(_resample(tr, _standardize(sr.x, sr.active), tr[0], h, nr))
    ac = _resample(tc, sc.active.astype(float), tc[0], h, nc)
    ar = _resample(tr, sr.active.astype(float), tr[0], h, nr)
    ac = np.nan_to_num(ac - np.nanmean(ac))
    ar = np.nan_to_num(ar - np.nanmean(ar))
    lags = correlation_lags(nr, nc)
    norm = np.sqrt(np.sum(zr ** 2) * np.sum(zc ** 2)) or 1.0
    cs = correlate(zr, zc, mode="full", method="fft") / norm
    na = np.sqrt(np.sum(ar ** 2) * np.sum(ac ** 2)) or 1.0
    ca = correlate(ar, ac, mode="full", method="fft") / na
    delta = tr[0] + lags * h - tc[0]
    allowed = np.ones(len(delta), bool) if not max_offset else np.abs(delta) <= max_offset
    if not allowed.any():
        allowed[:] = True
    signs = [sign] if (sign in (1, -1)) else ([1] if not use_sign else [1, -1])
    best = (-np.inf, 0.0, 1)
    for s in signs:
        score = np.where(allowed, s * cs + ca, -np.inf)
        k = int(np.argmax(score))
        if score[k] > best[0]:
            best = (float(score[k]), _parabolic(delta, score, k), s)
    return best[1], best[2], best[0]


def _pearson_shift(tc: np.ndarray, xc: np.ndarray, tr: np.ndarray, xr: np.ndarray,
                   cands: np.ndarray, sign: int, min_overlap: float = 0.6,
                   max_cells: int = 4_000_000) -> np.ndarray:
    """Pearson correlation (times sign) of xc against xr sampled at tc + d,
    for every candidate shift d. NaN where too little overlaps."""
    n = len(tc)
    out = np.full(len(cands), np.nan)
    if n < 4:
        return out
    step = max(1, len(cands) * n // max_cells + 1)
    if step > 1:                         # subsample the window, not the candidates
        tc, xc = tc[::step], xc[::step]
        n = len(tc)
    xc0 = xc - xc.mean()
    sc = np.sqrt(np.sum(xc0 ** 2))
    if sc <= 0:
        return out
    chunk = max(1, max_cells // max(n, 1))
    for a in range(0, len(cands), chunk):
        d = cands[a:a + chunk]
        q = tc[None, :] + d[:, None]
        y = np.interp(q, tr, xr)
        inside = (q >= tr[0]) & (q <= tr[-1])
        cnt = inside.sum(axis=1)
        good = cnt >= max(4, min_overlap * n)
        if not good.any():
            continue
        w = inside.astype(np.float64)
        xm = (w * xc[None, :]).sum(1) / np.maximum(cnt, 1)
        ym = (w * y).sum(1) / np.maximum(cnt, 1)
        xa = (xc[None, :] - xm[:, None]) * w
        ya = (y - ym[:, None]) * w
        num = (xa * ya).sum(1)
        den = np.sqrt((xa ** 2).sum(1) * (ya ** 2).sum(1))
        with np.errstate(all="ignore"):
            r = sign * num / den
        r[~good | ~np.isfinite(r)] = np.nan
        out[a:a + chunk] = r
    return out


def best_shift(tc, xc, tr, xr, center: float, search: float, step: float, sign: int
               ) -> tuple[float, float]:
    """Shift d in center +- search maximizing the signed Pearson correlation.
    Returns (d, corr) -- (center, nan) if nothing overlaps, and corr = nan
    when the peak is not distinct: a window holding only a nearly straight
    piece of motion correlates almost equally well at every shift (the
    peak must stand min_prominence above the median over the search)."""
    n = int(np.ceil(search / step))
    n = min(n, 20000)
    cands = center + np.linspace(-search, search, 2 * n + 1) if n > 0 else np.array([center])
    r = _pearson_shift(tc, xc, tr, xr, cands, sign)
    if not np.isfinite(r).any():
        return center, float("nan")
    k = int(np.nanargmax(r))
    d = _parabolic(cands, np.nan_to_num(r, nan=-np.inf), k)
    if len(cands) >= 5 and r[k] - np.nanmedian(r) < MIN_PROMINENCE:
        return d, float("nan")
    return d, float(r[k])


MIN_PROMINENCE = 0.05


# ══ 3. Stage 1: coarse sync ════════════════════════════════════════════════

def match_blocks(bc: list, br: list, tol: float) -> list[tuple[int, int]]:
    """Order-preserving matching of blocks (start, end times) of camera c
    (already shifted to the common timeline) to the reference blocks. Cost
    of a match = (|d start| + |d end|) / tol, allowed when < 2; skipping a
    block costs 1. Dynamic programming (edit distance)."""
    n, m = len(bc), len(br)
    if n == 0 or m == 0:
        return []
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    move = np.zeros((n + 1, m + 1), np.int8)       # 0 diag, 1 skip c, 2 skip r
    move[1:, 0], move[0, 1:] = 1, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = (abs(bc[i - 1][0] - br[j - 1][0]) + abs(bc[i - 1][1] - br[j - 1][1])) / tol
            opts = (D[i - 1, j - 1] + c if c < 2 else np.inf, D[i - 1, j] + 1, D[i, j - 1] + 1)
            k = int(np.argmin(opts))
            D[i, j], move[i, j] = opts[k], k
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        k = move[i, j]
        if k == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


PEAK_TOP = 0.1                 # the frames within this fraction of a peak's prominence below it time the peak


def _peak_time(t: np.ndarray, x: np.ndarray, r: int, i0: int, i1: int, sgn: int, depth: float) -> float:
    """Sub-frame time of the peak at row r: the top of a parabola fitted
    (least squares) to the contiguous frames around r that lie within
    `depth` of the peak value -- many frames on a broad peak (a slow cycle
    filmed at a high frame rate, where one frame's noise would decide),
    about three on a sharp one (a fast cycle or few photos). The frame time
    itself when no parabola fits."""
    y = sgn * np.asarray(x, dtype=np.float64)
    top = y[r] - depth
    lo = r
    while lo - 1 >= i0 and y[lo - 1] >= top:
        lo -= 1
    hi = r
    while hi + 1 <= i1 and y[hi + 1] >= top:
        hi += 1
    if hi - lo < 2:                                    # at least the peak and its neighbours
        lo, hi = max(i0, r - 1), min(i1, r + 1)
    if hi - lo < 2:
        return float(t[r])
    tt = np.asarray(t[lo:hi + 1], dtype=np.float64)
    yy = y[lo:hi + 1]
    ok = np.isfinite(tt) & np.isfinite(yy)
    if ok.sum() < 3:
        return float(t[r])
    tm = float(t[r])
    try:
        a, b, _c = np.polyfit(tt[ok] - tm, yy[ok], 2)
    except (np.linalg.LinAlgError, ValueError):
        return tm
    if not np.isfinite(a) or a >= -1e-15:              # not a top (flat or bowl): the frame itself
        return tm
    return float(np.clip(tm - b / (2.0 * a), tt[0], tt[-1]))


def find_block_peaks(t: np.ndarray, x: np.ndarray, i0: int, i1: int, prominence: float,
                     signed: bool) -> list[dict]:
    """Peaks of x between tracked rows i0 .. i1 (a loading block), sorted by
    time. A peak must rise `prominence` x (the block's range) above its
    surroundings (scipy's prominence). signed: also valleys (sign -1; for u /
    v / principal signals). Each peak: {"row", "tau" (sub-frame time, see
    _peak_time, in the time base of t), "value", "sign", "prom" (prominence
    / range)}."""
    from scipy.signal import find_peaks
    seg = np.asarray(x[i0:i1 + 1], dtype=np.float64)
    if len(seg) < 3 or not np.isfinite(seg).all():
        seg = _fill_nan(seg) if len(seg) else seg
    if len(seg) < 3:
        return []
    rng = float(np.max(seg) - np.min(seg))
    if not rng > 0:
        return []
    out = []
    for sgn in ((1, -1) if signed else (1,)):
        idx, props = find_peaks(sgn * seg, prominence=max(prominence, 1e-6) * rng)
        for j, prom in zip(idx, props["prominences"]):
            r = i0 + int(j)
            tau = _peak_time(t, x, r, i0, i1, sgn, PEAK_TOP * float(prom))
            out.append({"row": r, "tau": tau, "value": float(x[r]), "sign": sgn, "prom": float(prom) / rng})
    out.sort(key=lambda d: d["tau"])
    return out


def match_peaks(pc: list[dict], pr: list[dict], shift: float, tol: float, use_sign: bool,
                sgn: int = 1) -> list[tuple[int, int, float]]:
    """Pair the camera's peaks pc (tau in camera time; + shift = expected
    common time) with the reference peaks pr (tau in common time), one to
    one and in order (dynamic programming). A pair must be closer than tol
    (s), of the same kind (peak / valley, after the camera's sign) when
    use_sign, and of similar prominence (within x3). Peaks without a partner
    are left out. Returns [(i_cam, i_ref, score)], score = 1 - |error| / tol
    (error = distance from the expected time)."""
    n, m = len(pc), len(pr)
    if n == 0 or m == 0 or not tol > 0:
        return []
    gain = np.full((n, m), -np.inf)
    for i, a in enumerate(pc):
        for j, b in enumerate(pr):
            err = abs(a["tau"] + shift - b["tau"])
            if err >= tol:
                continue
            if use_sign and a["sign"] * sgn != b["sign"]:
                continue
            ra, rb = max(a["prom"], 1e-9), max(b["prom"], 1e-9)
            if max(ra / rb, rb / ra) > 3.0:
                continue
            gain[i, j] = 1.0 - err / tol
    dp = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(dp[i - 1, j], dp[i, j - 1])
            if np.isfinite(gain[i - 1, j - 1]):
                best = max(best, dp[i - 1, j - 1] + 1.0 + gain[i - 1, j - 1])   # more pairs first, then closer
            dp[i, j] = best
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        g = gain[i - 1, j - 1]
        if np.isfinite(g) and np.isclose(dp[i, j], dp[i - 1, j - 1] + 1.0 + g):
            pairs.append((i - 1, j - 1, float(g)))
            i, j = i - 1, j - 1
        elif np.isclose(dp[i, j], dp[i - 1, j]):
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _peak_tol(pr: list[dict], frac: float, dur: float, h: float) -> float:
    """Pairing tolerance (s): frac x the typical spacing of the reference
    peaks (a quarter of the block when there are fewer than two), at least
    one frame interval."""
    if len(pr) >= 2:
        spacing = float(np.median(np.diff([p["tau"] for p in pr])))
    else:
        spacing = dur
    return max(frac * spacing, h)


def _anchor_windows(a: float, b: float, win: float) -> list[tuple[float, float]]:
    """Split [a, b] into windows of about `win` (the whole range when short)."""
    L = b - a
    if win is None or L <= 1.5 * win:
        return [(a, b)]
    k = int(round(L / win))
    edges = np.linspace(a, b, k + 1)
    return list(zip(edges[:-1], edges[1:]))


def _fit_map(tau_a: np.ndarray, t_a: np.ndarray, tau: np.ndarray, offset: float) -> tuple[np.ndarray, float]:
    """Piecewise-linear time map through the anchors; outside them a
    straight continuation with the least-squares mean rate."""
    if len(tau_a) == 0:
        return tau + offset, 1.0
    if len(tau_a) == 1:
        return tau + (t_a[0] - tau_a[0]), 1.0
    slope = float(np.polyfit(tau_a, t_a, 1)[0])
    if not (0.5 < slope < 2.0):
        slope = 1.0
    out = np.interp(tau, tau_a, t_a)
    lo, hi = tau < tau_a[0], tau > tau_a[-1]
    out[lo] = t_a[0] + slope * (tau[lo] - tau_a[0])
    out[hi] = t_a[-1] + slope * (tau[hi] - tau_a[-1])
    return out, slope


def _clean_anchors(tau: np.ndarray, t: np.ndarray, corr: np.ndarray, min_corr: float,
                   is_window: np.ndarray | None = None, forced: np.ndarray | None = None,
                   off: np.ndarray | None = None) -> np.ndarray:
    """Keep anchors whose sequence is plausible: the local rate between
    neighbours must stay within 0.5 .. 2 (else the weaker of the two is
    dropped, repeatedly). Correlation-window anchors (is_window) also need
    corr >= min_corr; other anchors carry a score in corr. `forced` anchors
    (typed by the user) are never dropped; `off` ones are never used."""
    n = len(tau)
    is_window = np.ones(n, bool) if is_window is None else np.asarray(is_window, bool)
    forced = np.zeros(n, bool) if forced is None else np.asarray(forced, bool)
    off = np.zeros(n, bool) if off is None else np.asarray(off, bool)
    keep = np.isfinite(t) & np.isfinite(corr) & ~off & (~is_window | (corr >= min_corr))
    keep |= forced & np.isfinite(t) & ~off
    order = np.argsort(tau)
    while True:
        idx = order[keep[order]]
        if len(idx) < 2:
            return keep
        dtau = np.diff(tau[idx])
        dt = np.diff(t[idx])
        with np.errstate(all="ignore"):
            rate = np.where(dtau > 0, dt / dtau, np.nan)
        bad = np.flatnonzero(~((rate > 0.5) & (rate < 2.0)))
        if len(bad) == 0:
            return keep
        drop = None
        for j in bad:                                    # the first pair where one may go
            a, b = idx[j], idx[j + 1]
            if forced[a] and forced[b]:
                continue
            drop = b if forced[a] else a if forced[b] else (a if corr[a] < corr[b] else b)
            break
        if drop is None:
            return keep
        keep[drop] = False


def _per_frame_refine(sc: SignalResult, sr: SignalResult, tr: np.ndarray, t_map: np.ndarray,
                      links: list, dt_c: float, jitter: float, iterations: int = 3) -> np.ndarray:
    """Per-frame correction r[i] (s) added to the piecewise map of the
    tracked frames.

    Windowed correlation does not work frame by frame: a short window of
    slow motion is almost a straight line and correlates equally well at
    every shift. Instead every frame is placed on the reference signal
    itself ("inverse interpolation"):
        a * x_c[i] + b = x_ref(t_map[i] + r[i])
        =>  r[i] ~ (a * x_c[i] + b - x_ref(t_map[i])) / v_ref(t_map[i])
    with (a, b) = least-squares scale / offset of the linked block (the sign
    included) and v_ref the reference velocity. That single-frame estimate
    has the variance sigma^2 / v^2 (sigma = signal noise), so it is useless
    at a peak or in a hold and good where the motion is fast. All frames are
    combined by a smoother with a random-walk prior (the frame times of a
    jittery camera wander from frame to frame, by about jitter * interval):
        minimize  sum_i w_i (r_i - r~_i)^2 + sum_i (r_{i+1} - r_i)^2 / q
        w_i = v_i^2 / sigma^2,   q = (jitter * dt_c)^2
    -- a tridiagonal linear system (the same solution a Kalman / RTS
    smoother gives). Frames outside linked blocks get no measurement and
    follow their neighbours. Repeated a few times (the linearization moves
    with r)."""
    from scipy.linalg import solve_banded
    S = len(sc.x)
    if S < 3 or not links:
        return np.zeros(S)
    xs = sr.x
    if len(xs) >= 5:
        k = np.ones(5) / 5.0
        xs = np.convolve(np.pad(xs, 2, mode="edge"), k, mode="valid")
    vel = np.gradient(xs, tr) if len(tr) > 1 else np.zeros_like(xs)
    a_of = np.full(S, np.nan)
    b_of = np.full(S, np.nan)
    for i, j in links:
        i0, i1 = sc.blocks[i]
        m = np.zeros(S, bool)
        m[i0:i1 + 1] = True
        m &= ~sc.spike
        y = np.interp(t_map[m], tr, sr.x)
        xc = sc.x[m]
        if len(xc) < 3 or np.ptp(xc) <= 0:
            continue
        A = np.stack([xc, np.ones_like(xc)], 1)
        (aa, bb), *_ = np.linalg.lstsq(A, y, rcond=None)
        a_of[m], b_of[m] = aa, bb
    meas = np.isfinite(a_of)
    if not meas.any():
        return np.zeros(S)
    a_med = float(np.nanmedian(np.abs(a_of)))
    sigma2 = (a_med * max(sc.noise, 1e-9)) ** 2 + max(sr.noise, 1e-9) ** 2
    q = (max(jitter, 1e-4) * dt_c) ** 2
    lam = 1.0 / q
    eps = 1e-6 / (dt_c ** 2)                  # very weak pull to 0 (only matters where nothing is known)
    r = np.zeros(S)
    for it in range(iterations):
        t0 = t_map + r
        inside = (t0 >= tr[0]) & (t0 <= tr[-1])
        y0 = np.interp(t0, tr, sr.x)
        v = np.interp(t0, tr, vel)
        e = np.where(meas, a_of * sc.x + b_of - y0, 0.0)
        if it == 0:
            # The signal noise as it shows in the residual: where the reference
            # hardly moves, a timing error adds nothing, so e there is noise.
            slow = meas & inside & (np.abs(v) <= np.percentile(np.abs(v[meas & inside]), 30)
                                    if (meas & inside).any() else False)
            if slow.sum() >= 10:
                es = e[slow]
                sigma2 = max(sigma2, (1.4826 * float(np.median(np.abs(es - np.median(es))))) ** 2)
        with np.errstate(all="ignore"):
            d = np.where(np.abs(v) > 0, e / v, 0.0)
        ok = meas & inside & np.isfinite(d) & (np.abs(d) < 3 * dt_c)
        w = np.where(ok, v * v / sigma2, 0.0) + eps
        target = r + np.where(ok, d, 0.0)
        ab = np.zeros((3, S))
        ab[1] = w + 2 * lam
        ab[1, 0] -= lam
        ab[1, -1] -= lam
        ab[0, 1:] = -lam
        ab[2, :-1] = -lam
        r = solve_banded((1, 1), ab, w * target)
        r = np.clip(r, -3 * dt_c, 3 * dt_c)
    return r


def coarse_sync(cams: list[CameraSeries], sigs: list[SignalResult], p: CoarseParams | None = None,
                use_sign: bool = False) -> CoarseResult:
    """Stage 1 for all cameras (see module docstring). use_sign: the sync
    signal can be mirrored between cameras (component u or v)."""
    p = p or CoarseParams()
    C = len(cams)
    ref = int(min(max(p.zero_cam, 0), C - 1)) if C else 0
    warnings: list[str] = []
    out: list[CameraSync | None] = [None] * C
    if C == 0:
        return CoarseResult(ref, [], warnings)
    cr, sr = cams[ref], sigs[ref]
    prior_r = cr.prior_times()
    k0 = int(min(max(p.zero_frame, 0), cr.n_frames - 1))
    zero = prior_r[k0]
    t_r_all = prior_r - zero
    tr = sr.t_prior - zero                       # common time of the reference's tracked frames
    xr = sr.x
    out[ref] = CameraSync(-zero, 1, [], np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int),
                          np.zeros(0, bool), t_r_all, 1.0, None, 1.0, [])
    br_t = [(tr[a], tr[b]) for a, b in sr.blocks]
    signed = use_sign
    sources = set(p.anchor_sources or ())
    # Reference peaks (tau = common time), per reference block.
    ref_peaks = {j: find_block_peaks(tr, xr, a, b, p.peak_prominence, signed) for j, (a, b) in enumerate(sr.blocks)}
    for c in range(C):
        if c == ref:
            continue
        cc, sc = cams[c], sigs[c]
        w: list[str] = []
        prior_c = cc.prior_times()
        if len(sc.x) < 4 or len(xr) < 4:
            w.append("too few tracked frames; only the manual / zero offset is used")
            off = p.manual_offset.get(c, 0.0)
            out[c] = CameraSync(off, 1, [], np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int),
                                np.zeros(0, bool), prior_c + off, 1.0, None, float("nan"), w)
            continue
        h = max(cc.dt_nom, cr.dt_nom)
        sgn_fixed = p.sign.get(c)
        off, sgn, score = global_offset(sc, sr, tr, h, p.max_offset_s, sgn_fixed, use_sign)
        if c in p.manual_offset:
            off = float(p.manual_offset[c])
        tc = sc.t_prior
        # b. block correspondence
        bc_t = [(tc[a] + off, tc[b] + off) for a, b in sc.blocks]
        durs = [b - a for a, b in br_t] or [h * 20]
        tol = max(0.25 * float(np.median(durs)), 3.0 * h)
        manual = p.manual_links.get(c)
        if manual:
            links = [(i, j) for i, j in manual if 0 <= i < len(sc.blocks) and 0 <= j < len(sr.blocks)]
        else:
            links = match_blocks(bc_t, br_t, tol)
        if not links and sc.blocks and sr.blocks:
            w.append("no loading block could be matched to the reference; the global offset is used")
        # c. anchors
        span = max(float(tc[-1] - tc[0]), h)
        win = p.anchor_window_s if p.anchor_window_s else max(40.0 * h, span / 30.0)
        a_tau, a_t, a_corr, a_blk = [], [], [], []
        a_src, a_id, a_ref = [], [], []
        step = min(cc.dt_nom, cr.dt_nom)
        cam_peaks = {i: find_block_peaks(tc, sc.x, a, b, p.peak_prominence, signed)
                     for i, (a, b) in enumerate(sc.blocks)}
        typed = [((bc, kc), (bj, kj)) for (bc, kc), (bj, kj) in p.manual_peak_links.get(c, [])
                  if bc in cam_peaks and 0 <= kc < len(cam_peaks[bc]) and bj in ref_peaks
                  and 0 <= kj < len(ref_peaks[bj])]
        taken_c = {(bc, kc) for (bc, kc), _r in typed}
        taken_r = {(bj, kj) for _c, (bj, kj) in typed}
        for pk in (pk for pks in cam_peaks.values() for pk in pks):
            pk["link"] = None                         # (ref block, ref peak) once paired

        def add(tau_, t_, score, blk, src, aid, rblk):
            a_tau.append(tau_)
            a_t.append(t_)
            a_corr.append(score)
            a_blk.append(blk)
            a_src.append(src)
            a_id.append(aid)
            a_ref.append(rblk)
        for i, j in links:
            (a0, a1), (b0, b1) = sc.blocks[i], sr.blocks[j]
            d_blk = 0.5 * ((tr[b0] - tc[a0]) + (tr[b1] - tc[a1]))
            dur = max(tc[a1] - tc[a0], h)
            search = max(0.25 * dur, 4.0 * h)
            # whole block first (robust), then the windows around it
            margin = 2.0 * h
            m = (tc >= tc[a0] - margin) & (tc <= tc[a1] + margin)
            d_b, r_b = best_shift(tc[m], sc.x[m], tr, xr, d_blk, search, step, sgn)
            if not np.isfinite(r_b):
                d_b = d_blk                              # flat block: the block positions still give a shift
            if "windows" in sources and np.isfinite(r_b):
                for n_w, (wa, wb) in enumerate(_anchor_windows(tc[a0], tc[a1], win)):
                    mw = (tc >= wa - margin) & (tc <= wb + margin)
                    if mw.sum() < 4:
                        continue
                    sub = max(0.25 * (wb - wa), 3.0 * h) if (wa, wb) != (tc[a0], tc[a1]) else 3.0 * h
                    d_w, r_w = best_shift(tc[mw], sc.x[mw], tr, xr, d_b, min(sub, search), step, sgn)
                    mid = 0.5 * (wa + wb)
                    add(mid, mid + d_w, r_w, i, "window", f"w{i + 1}.{n_w + 1}", j)
            if "peaks" in sources:
                pc, pr = cam_peaks[i], ref_peaks.get(j, [])
                tol = _peak_tol(pr, p.peak_tol, tr[b1] - tr[b0], h)
                free_c = [k for k in range(len(pc)) if (i, k) not in taken_c]
                free_r = [k for k in range(len(pr)) if (j, k) not in taken_r]
                for ic, ir, score in match_peaks([pc[k] for k in free_c], [pr[k] for k in free_r], d_b, tol,
                                                 signed, sgn):
                    kc, kr = free_c[ic], free_r[ir]
                    pc[kc]["link"] = (j, kr)
                    add(pc[kc]["tau"], pr[kr]["tau"], 0.5 + 0.5 * score, i, "peak", f"p{i + 1}.{kc + 1}", j)
            if "edges" in sources:
                add(tc[a0], tr[b0], 0.5, i, "start", f"s{i + 1}", j)
                add(tc[a1], tr[b1], 0.5, i, "end", f"e{i + 1}", j)
        for (bc, kc), (bj, kj) in typed:                  # typed by the user: always used (unless off)
            pk = cam_peaks[bc][kc]
            pk["link"] = (bj, kj)
            add(pk["tau"], ref_peaks[bj][kj]["tau"], 1.0, bc, "manual", f"m{bc + 1}.{kc + 1}", bj)
        a_tau = np.asarray(a_tau, float)
        a_t = np.asarray(a_t, float)
        a_corr = np.asarray(a_corr, float)
        a_blk = np.asarray(a_blk, int)
        off_ids = set(p.anchors_off.get(c, ()))
        a_off = np.array([aid in off_ids for aid in a_id], bool)
        used = (_clean_anchors(a_tau, a_t, a_corr, p.min_corr, np.array([s == "window" for s in a_src], bool),
                               np.array([s == "manual" for s in a_src], bool), a_off)
                if len(a_tau) else np.zeros(0, bool))
        if len(a_tau) and not used.any():
            w.append(f"all anchors are weaker than min. correlation {p.min_corr:g}; the global offset is used")
        order = np.argsort(a_tau[used]) if used.any() else np.zeros(0, int)
        ua_tau, ua_t = a_tau[used][order], a_t[used][order]
        t_all, slope = _fit_map(ua_tau, ua_t, prior_c, off)
        pf = None
        if p.map_mode == "per_frame" and len(sc.x) >= 4:
            fr = np.asarray(cc.frames, dtype=np.int64)
            pf = _per_frame_refine(sc, sr, tr, t_all[fr], links, cc.dt_nom, p.per_frame_jitter)
            # every frame of the sequence: interpolate the correction over frame index
            corr_all = np.interp(np.arange(cc.n_frames), fr, pf, left=0.0, right=0.0)
            t_all = t_all + corr_all
            t_all = _monotone(t_all, 0.25 * cc.dt_nom)
        out[c] = CameraSync(off, sgn, links, a_tau, a_t, a_corr, a_blk, used, t_all, slope, pf, score, w,
                            a_src, a_id, a_ref, a_off, cam_peaks)
    for c, cs in enumerate(out):
        for msg in cs.warnings:
            warnings.append(f"{cams[c].name}: {msg}")
    return CoarseResult(ref, out, warnings, ref_peaks)


def _monotone(t: np.ndarray, min_step: float) -> np.ndarray:
    """Force t to increase by at least min_step per frame (keeps the start)."""
    if len(t) < 2:
        return t
    k = np.arange(len(t)) * min_step
    return np.maximum.accumulate(t - k) + k


# ══ 4. Stage 2: fine sync ══════════════════════════════════════════════════

@dataclass
class FineResult:
    shift: float                        # constant part (s) added to the camera's coarse times
    point_shift: np.ndarray             # (Q,) per point (= shift for a constant model)
    model: str                          # "none" | "constant" | "vertical" | "horizontal" | "per_point"
    slope: float                        # s1 of a rolling-shutter model (s per image height / width)
    cands: np.ndarray                   # candidate shifts of the cost curve
    cost: np.ndarray                    # constant-model cost curve (corr: 1 - r; tri: RMS px)
    cost_before: float                  # at shift 0
    cost_after: float
    unit: str                           # "1 - corr" or "px"
    message: str = ""


def fine_sync_correlation(t_ref: np.ndarray, x_ref: np.ndarray, act_ref: np.ndarray,
                          t_c: np.ndarray, x_c: np.ndarray, sign: int, search: float,
                          n_steps: int = 201) -> FineResult:
    """Constant shift s of camera c (its times + s) maximizing the Pearson
    correlation with the reference over the reference's active frames."""
    cands = np.linspace(-search, search, max(3, n_steps | 1))
    m = act_ref if act_ref is not None and act_ref.sum() >= 8 else np.ones(len(t_ref), bool)
    # correlate the REFERENCE frames against camera c moved by +s:
    # x_c(t - s) at the reference times
    r = _pearson_shift(t_ref[m], x_ref[m], t_c, x_c, -cands, sign, min_overlap=0.5)
    cost = 1.0 - r
    if not np.isfinite(cost).any():
        return FineResult(0.0, np.zeros(0), "constant", 0.0, cands, cost, np.nan, np.nan, "1 - corr",
                          "no overlap between the camera and the reference")
    k = int(np.nanargmin(cost))
    s = _parabolic(cands, np.nan_to_num(-cost, nan=-np.inf), k)
    c0 = float(np.interp(0.0, cands, np.nan_to_num(cost, nan=np.nanmax(cost))))
    c1 = float(np.nanmin(cost))
    return FineResult(s, np.zeros(0), "constant", 0.0, cands, cost, c0, c1, "1 - corr")


@dataclass
class CameraModel:
    K: np.ndarray                       # (3, 3)
    dist: np.ndarray                    # (n,)
    rvec: np.ndarray                    # (3,)
    tvec: np.ndarray                    # (3,)

    def P(self) -> np.ndarray:
        import cv2
        R, _ = cv2.Rodrigues(np.asarray(self.rvec, np.float64).reshape(3, 1))
        return np.hstack([R, np.asarray(self.tvec, np.float64).reshape(3, 1)])

    def focal(self) -> float:
        return float(0.5 * (self.K[0, 0] + self.K[1, 1]))

    def undistort(self, pts: np.ndarray) -> np.ndarray:
        """(..., 2) pixel points -> normalized image coordinates (NaN kept)."""
        import cv2
        shp = pts.shape
        flat = pts.reshape(-1, 2).astype(np.float64)
        out = np.full_like(flat, np.nan)
        ok = np.isfinite(flat).all(axis=1)
        if ok.any():
            u = cv2.undistortPoints(flat[ok].reshape(-1, 1, 2), self.K.astype(np.float64),
                                    np.asarray(self.dist, np.float64).reshape(-1))
            out[ok] = u.reshape(-1, 2)
        return out.reshape(shp)


def triangulate_normalized(x1: np.ndarray, x2: np.ndarray, P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
    """Linear (DLT, inhomogeneous least squares) triangulation of many
    normalized point pairs at once. x1, x2: (n, 2). Returns (n, 3)."""
    rows = [x1[:, :1] * P1[2] - P1[0], x1[:, 1:2] * P1[2] - P1[1],
            x2[:, :1] * P2[2] - P2[0], x2[:, 1:2] * P2[2] - P2[1]]
    A = np.stack(rows, axis=1)                      # (n, 4, 4)
    M, b = A[:, :, :3], -A[:, :, 3]
    MtM = np.einsum("nki,nkj->nij", M, M)
    Mtb = np.einsum("nki,nk->ni", M, b)
    det = np.linalg.det(MtM)
    ok = np.abs(det) > 1e-18
    X = np.full((len(x1), 3), np.nan)
    if ok.any():
        X[ok] = np.linalg.solve(MtM[ok], Mtb[ok][..., None])[..., 0]
    return X


def _project_normalized(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    Xc = X @ P[:, :3].T + P[:, 3]
    with np.errstate(all="ignore"):
        return Xc[:, :2] / Xc[:, 2:3]


def _interp_points(t_src: np.ndarray, pts: np.ndarray, t_q: np.ndarray) -> np.ndarray:
    """pts (S, 2) at times t_src -> (len(t_q), 2) at t_q, linear; NaN outside
    the range or across a lost sample."""
    out = np.full((len(t_q), 2), np.nan)
    ok = np.isfinite(pts).all(axis=1)
    if ok.sum() < 2:
        return out
    ts = t_src[ok]
    for d in range(2):
        out[:, d] = np.interp(t_q, ts, pts[ok, d])
    # lost when the neighbouring source samples are not consecutive valid rows
    j = np.searchsorted(t_src, t_q)
    j = np.clip(j, 1, len(t_src) - 1)
    bad = ~(ok[j] & ok[j - 1]) | (t_q < t_src[0]) | (t_q > t_src[-1])
    out[bad] = np.nan
    return out


def triangulation_cost_table(t_ref: np.ndarray, pts_ref: np.ndarray, cam_ref: CameraModel,
                             t_c: np.ndarray, pts_c: np.ndarray, cam_c: CameraModel,
                             cands: np.ndarray, eval_mask: np.ndarray | None = None,
                             max_eval: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """For every corresponding point q and candidate shift s: the sum of
    squared reprojection errors (px^2, both cameras) and the number of
    frames used, when camera c's times are moved by +s.
      pts_ref (S_r, Q, 2), pts_c (S_c, Q, 2): pixel points, NaN = lost.
    Camera c's points are interpolated (in its normalized image coordinates)
    to the reference frame times.  Returns (sse (Q, n), count (Q, n))."""
    Q = pts_ref.shape[1]
    sel = np.arange(len(t_ref)) if eval_mask is None else np.flatnonzero(eval_mask)
    if len(sel) > max_eval:
        sel = sel[np.linspace(0, len(sel) - 1, max_eval).astype(int)]
    nr = cam_ref.undistort(pts_ref[sel])            # (n, Q, 2)
    nc = cam_c.undistort(pts_c)                     # (S_c, Q, 2)
    P1, P2 = cam_ref.P(), cam_c.P()
    f1, f2 = cam_ref.focal(), cam_c.focal()
    tq = t_ref[sel]
    sse = np.zeros((Q, len(cands)))
    cnt = np.zeros((Q, len(cands)))
    for q in range(Q):
        for k, s in enumerate(cands):
            x2 = _interp_points(t_c + s, nc[:, q], tq)
            x1 = nr[:, q]
            ok = np.isfinite(x1).all(1) & np.isfinite(x2).all(1)
            if ok.sum() < 3:
                continue
            X = triangulate_normalized(x1[ok], x2[ok], P1, P2)
            e1 = _project_normalized(X, P1) - x1[ok]
            e2 = _project_normalized(X, P2) - x2[ok]
            err = (f1 ** 2) * (e1 ** 2).sum(1) + (f2 ** 2) * (e2 ** 2).sum(1)
            err = err[np.isfinite(err)]
            sse[q, k] = err.sum()
            cnt[q, k] = len(err)
    return sse, cnt


def fine_sync_triangulation(t_ref, pts_ref, cam_ref: CameraModel, t_c, pts_c, cam_c: CameraModel,
                            search: float, model: str, coord: np.ndarray | None = None,
                            n_steps: int = 81, eval_mask=None) -> FineResult:
    """Stage-2 shift by minimizing the reprojection error.
      model: "constant"; "vertical" / "horizontal" = rolling shutter,
             s_q = s0 + s1 * a_q with a_q = the point's mean image row (or
             column) / image height (or width) - 0.5, so s0 is the shift at
             the image centre and s1 the scan time across the image;
             "per_point" = an independent shift for every point.
      coord: (Q,) a_q for the rolling-shutter models."""
    cands = np.linspace(-search, search, max(3, n_steps | 1))
    sse, cnt = triangulation_cost_table(t_ref, pts_ref, cam_ref, t_c, pts_c, cam_c, cands, eval_mask)
    Q = sse.shape[0]
    tot_sse, tot_cnt = sse.sum(0), cnt.sum(0)
    with np.errstate(all="ignore"):
        rms = np.sqrt(tot_sse / tot_cnt)
    rms[tot_cnt == 0] = np.nan
    if not np.isfinite(rms).any():
        return FineResult(0.0, np.zeros(Q), model, 0.0, cands, rms, np.nan, np.nan, "px",
                          "no frame has all corresponding points in both cameras")
    k = int(np.nanargmin(rms))
    s_const = _parabolic(cands, np.nan_to_num(-rms, nan=-np.inf), k)
    i0 = int(np.argmin(np.abs(cands)))
    before = float(rms[i0])
    if model == "per_point":
        ps = np.zeros(Q)
        for q in range(Q):
            with np.errstate(all="ignore"):
                rq = np.sqrt(sse[q] / cnt[q])
            rq[cnt[q] == 0] = np.nan
            if np.isfinite(rq).any():
                kq = int(np.nanargmin(rq))
                ps[q] = _parabolic(cands, np.nan_to_num(-rq, nan=-np.inf), kq)
            else:
                ps[q] = s_const
        after = _table_rms(sse, cnt, cands, ps)
        return FineResult(float(np.median(ps)), ps, model, 0.0, cands, rms, before, after, "px")
    if model in ("vertical", "horizontal") and coord is not None and Q >= 2 and np.ptp(coord) > 0.05:
        s0s = np.linspace(-search, search, 2 * len(cands) - 1)
        s1s = np.linspace(-2 * search, 2 * search, 41)
        best = (np.inf, s_const, 0.0)
        for s1 in s1s:
            for s0 in s0s:
                v = _table_rms(sse, cnt, cands, s0 + s1 * coord)
                if v < best[0]:
                    best = (v, s0, s1)
        _v, s0, s1 = best
        return FineResult(float(s0), s0 + s1 * coord, model, float(s1), cands, rms, before, float(_v), "px")
    msg = "" if model == "constant" else "points span too little of the image for a rolling-shutter fit; constant shift used"
    return FineResult(s_const, np.full(Q, s_const), "constant", 0.0, cands, rms, before,
                      float(np.nanmin(rms)), "px", msg)


def _table_rms(sse, cnt, cands, shifts) -> float:
    """RMS when point q uses shift shifts[q] (linear interpolation in the table)."""
    tot, n = 0.0, 0.0
    for q in range(sse.shape[0]):
        if not (cands[0] <= shifts[q] <= cands[-1]):
            return np.inf
        good = cnt[q] > 0
        if good.sum() < 2:
            continue
        tot += float(np.interp(shifts[q], cands[good], sse[q, good]))
        n += float(np.interp(shifts[q], cands[good], cnt[q, good]))
    return float(np.sqrt(tot / n)) if n > 0 else np.inf


# ══ Utilities used by the node ═════════════════════════════════════════════

def timing_residual(t_all: np.ndarray, dt_nom: float) -> np.ndarray:
    """t - (t[0] + k * dt_nom): drift shows as a slope, a missed frame /
    stall as a step, jitter as noise."""
    t = np.asarray(t_all, dtype=np.float64)
    return t - (t[0] + np.arange(len(t)) * dt_nom) if len(t) else t


def parse_cells(text: str, n_cols: int) -> list[int]:
    """'1,1 1,5 3,3' (row,col 1-based mesh cells) -> flat point indices."""
    import re
    out = []
    for item in re.split(r"[;\s]+", (text or "").strip()):
        if not item:
            continue
        parts = [x for x in item.split(",") if x != ""]
        if len(parts) != 2:
            raise ValueError(f"'{item}' is not row,col")
        r, c = int(parts[0]), int(parts[1])
        if r < 1 or c < 1 or c > n_cols:
            raise ValueError(f"cell {item} is outside the mesh")
        out.append((r - 1) * n_cols + (c - 1))
    return out
