# node_editor/common_timeline_engine.py
"""
Common Timeline engine: put the photos of several cameras on ONE reference
time axis, every camera handled by the same rules (no Tk here; the node is
node_editor/nodes/common_timeline_node.py).

Per camera c the inputs are (each optional):
    tau_c     relative times of its photos from Photo Timestamp Refine
              (t_est): right differences (missed shots, stalls, interval),
              unknown zero, clock rate within ~0.1 %.
    clock_c   absolute times on the reference clock, e.g. from Periodic ROI
              Sync reading a clock in the picture (seconds of the clock).
    signal_c  a motion signal of the specimen per photo (e.g. Motion
              Signal: displacement of a box on the specimen), any scale,
              offset or sign.

Rules, the same for every camera:
    1. A camera with clock times keeps them (source "clock").
    2. A camera without clock times but with tau and a signal is matched to
       every clock camera that has a signal: t = a + s * (tau - tau[0]); a
       and s maximize |correlation| of the two signals (scale, offset and
       sign free). tau is by default the straight line of t_est over slot
       (rel_model "slot": the slot count is exact, EXIF times jitter). Fits
       with |corr| < min_corr, or further than `agree` from the fit that
       overlaps the most photos (a short reference can match a wrong cycle),
       are not used. Its times = mean of the used fits; t_lo / t_hi = their
       range widened by `margin` (source "motion").
    3. A clock camera with tau and a signal is ALSO matched that way, only as
       a check: motion time - clock time (median, 5 / 95 %) tells how well
       the two methods agree (and how much to trust rule 2).
    4. Reference zero: "clock" = times as the clock reads them (seconds), or
       "photo" = the chosen photo of the chosen camera is t = 0.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import minimize


@dataclass
class TimelineParams:
    search: float = 1200.0      # +- seconds searched for the offset a
    step: float = 1.0           # coarse step of a (s)
    smooth: int = 5             # running median of the signals (photos), removes tracking spikes
    fit_scale: bool = True      # fit the clock rate s (else s = 1)
    scale_tol: float = 0.005    # |s - 1| allowed
    margin: float = 0.5         # widening of motion limits (s)
    min_corr: float = 0.8       # fits with |corr| below this are not used
    agree: float = 5.0          # s; fits further than this from the fit with the longest overlap are not used
    rel_model: str = "slot"     # "slot": straight line of tau over slot (smooths EXIF jitter); "tau": tau as is
    zero_mode: str = "clock"    # "clock" | "photo"
    zero_cam: int = 0
    zero_photo: int = 0

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "TimelineParams":
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                cur = getattr(p, k)
                try:
                    setattr(p, k, type(cur)(v) if not isinstance(cur, bool) else bool(v))
                except (TypeError, ValueError):
                    pass
        return p


@dataclass
class CameraInput:
    name: str
    tau: np.ndarray | None = None
    slot: np.ndarray | None = None
    clock: np.ndarray | None = None
    clock_lo: np.ndarray | None = None
    clock_hi: np.ndarray | None = None
    signal: np.ndarray | None = None

    @property
    def n(self) -> int:
        for a in (self.clock, self.tau, self.signal):
            if a is not None:
                return len(a)
        return 0


@dataclass
class Fit:
    ref: int
    a: float
    s: float
    corr: float
    used: bool = True
    overlap: int = 0            # photos of this camera inside the reference's time range
    why: str = ""               # why it is not used


@dataclass
class CameraResult:
    name: str
    n: int
    source: str = "none"                 # clock | motion | none
    t: np.ndarray | None = None          # on the reference axis (zero applied)
    t_lo: np.ndarray | None = None
    t_hi: np.ndarray | None = None
    fits: list[Fit] = field(default_factory=list)
    t_motion: np.ndarray | None = None   # motion estimate (clock cameras: the check), zero applied
    check: tuple[float, float, float] | None = None   # motion - clock: median, p5, p95
    note: str = ""

    def summary(self) -> str:
        if self.t is None:
            return f"{self.name}: no time ({self.note})" if self.note else f"{self.name}: no time"
        w = np.nanmax(self.t_hi - self.t_lo) if self.t_lo is not None else float("nan")
        s = f"{self.name}: {self.source}, {self.n} photos"
        if w > 0:
            s += f", width <= {w:.2f} s"
        if self.check is not None:
            s += f", motion check {self.check[0]:+.2f} s ({self.check[1]:+.2f}..{self.check[2]:+.2f})"
        return s


@dataclass
class TimelineResult:
    cams: list[CameraResult]
    zero: float                          # clock seconds subtracted from every time
    signals: list[np.ndarray | None]     # cleaned signals (for plots)
    notes: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    def padded(self, attr: str = "t") -> np.ndarray:
        """(C, N_max) array of t / t_lo / t_hi, NaN past a camera's last photo."""
        n = max([c.n for c in self.cams] + [0])
        out = np.full((len(self.cams), n), np.nan)
        for i, c in enumerate(self.cams):
            v = getattr(c, attr)
            if v is not None:
                out[i, :len(v)] = v
        return out


# ── signals ──────────────────────────────────────────────────────────────

def clean_signal(x, w: int = 5) -> np.ndarray | None:
    """NaN filled by interpolation, then a running median of w photos."""
    if x is None:
        return None
    x = np.asarray(x, float).ravel().copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return None
    if not ok.all():
        idx = np.arange(len(x))
        x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    w = int(w)
    if w > 1:
        x = median_filter(x, w | 1, mode="nearest")
    return x


def corr_at(t: np.ndarray, x: np.ndarray, t_ref: np.ndarray, x_ref: np.ndarray, min_n: int = 50) -> float:
    """Pearson correlation of x(t) and x_ref interpolated at t (overlap only)."""
    m = (t > t_ref[0]) & (t < t_ref[-1])
    if m.sum() < min_n:
        return 0.0
    r = np.interp(t[m], t_ref, x_ref)
    a = x[m] - x[m].mean()
    b = r - r.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def _sorted_ref(t_ref: np.ndarray, x_ref: np.ndarray):
    ok = np.isfinite(t_ref) & np.isfinite(x_ref)
    t, x = t_ref[ok], x_ref[ok]
    o = np.argsort(t, kind="stable")
    return t[o], x[o]


def fit_motion(tau: np.ndarray, x: np.ndarray, t_ref: np.ndarray, x_ref: np.ndarray,
               p: TimelineParams) -> tuple[float, float, float]:
    """(a, s, corr): t = a + s * (tau - tau0) best matches x to x_ref(t_ref)."""
    tau = np.asarray(tau, float)
    ok = np.isfinite(tau) & np.isfinite(x)
    tau0 = float(tau[ok][0])
    u, xs = tau[ok] - tau0, x[ok]
    tr, xr = _sorted_ref(t_ref, x_ref)
    if len(tr) < 50 or len(u) < 50:
        return float("nan"), 1.0, 0.0
    # coarse: s = 1, a over the reference start +- search
    a_grid = np.arange(tr[0] - p.search, tr[0] + p.search + 1e-9, max(p.step, 1e-3))
    cs = np.array([corr_at(a + u, xs, tr, xr) for a in a_grid])
    i = int(np.argmax(np.abs(cs)))
    sign = 1.0 if cs[i] >= 0 else -1.0
    a0 = float(a_grid[i])

    def cost(q):
        a = q[0]
        s = 1.0 + (q[1] * 1e-3 if p.fit_scale else 0.0)
        if abs(s - 1.0) > p.scale_tol:
            return 1.0
        return -sign * corr_at(a + s * u, xs, tr, xr)

    x0 = [a0, 0.0] if p.fit_scale else [a0]
    simplex = None
    if p.fit_scale:
        simplex = [[a0, 0.0], [a0 + p.step, 0.0], [a0, 0.2]]
    res = minimize(cost if p.fit_scale else (lambda q: cost([q[0], 0.0])), x0, method="Nelder-Mead",
                   options=dict(xatol=1e-5, fatol=1e-10, maxiter=3000,
                                **({"initial_simplex": simplex} if simplex else {})))
    a = float(res.x[0])
    s = 1.0 + (float(res.x[1]) * 1e-3 if p.fit_scale else 0.0)
    return a, s, float(-res.fun) * sign


def relative_times(cam: CameraInput, p: TimelineParams) -> np.ndarray | None:
    """The relative times used for motion matching: tau, or (rel_model
    "slot", slot given) the straight line of tau over slot -- the slot
    count is exact, the EXIF-based tau jitters by up to ~1 s."""
    if cam.tau is None:
        return None
    tau = np.asarray(cam.tau, float)
    if p.rel_model != "slot" or cam.slot is None or len(cam.slot) != len(tau):
        return tau
    x = np.asarray(cam.slot, float)
    ok = np.isfinite(x) & np.isfinite(tau)
    if ok.sum() < 2 or np.ptp(x[ok]) == 0:
        return tau
    c = np.polyfit(x[ok], tau[ok], 1)
    return np.polyval(c, x)


def _motion_times(cam: CameraInput, sig: np.ndarray, refs: list[int], cams: list[CameraInput],
                  sigs: list, p: TimelineParams) -> tuple[list[Fit], np.ndarray | None, np.ndarray | None]:
    """Fits of camera `cam` to every reference; (fits, times (F, n) of the used fits, ok)."""
    tau = relative_times(cam, p)
    ok = np.isfinite(tau)
    tau0 = float(tau[ok][0]) if ok.any() else 0.0
    fits, times = [], []
    for j in refs:
        tr = np.asarray(cams[j].clock, float)
        a, s, c = fit_motion(tau, sig, tr, sigs[j], p)
        t = a + s * (tau - tau0)
        ov = int(np.sum((t >= np.nanmin(tr)) & (t <= np.nanmax(tr)))) if np.isfinite(a) else 0
        f = Fit(ref=j, a=a, s=s, corr=c, used=bool(np.isfinite(a) and abs(c) >= p.min_corr), overlap=ov)
        if not f.used:
            f.why = f"|corr| < {p.min_corr}"
        fits.append(f)
        times.append(t)
    # a short reference (e.g. a camera that ran 10 minutes of a cyclic test) can match a wrong cycle with a
    # high corr: keep the fits that agree with the one that overlaps the most photos
    good = [k for k, f in enumerate(fits) if f.used]
    if good:
        lead = max(good, key=lambda k: (fits[k].overlap, abs(fits[k].corr)))
        for k in good:
            d = float(np.nanmedian(times[k] - times[lead]))
            if abs(d) > p.agree:
                fits[k].used = False
                fits[k].why = f"{d:+.1f} s from the longest-overlap fit"
    rows = [times[k] for k, f in enumerate(fits) if f.used]
    return fits, (np.array(rows) if rows else None), ok


def solve(cams: list[CameraInput], p: TimelineParams | None = None, progress=None) -> TimelineResult:
    p = p or TimelineParams()
    t0 = time.perf_counter()
    sigs = [clean_signal(c.signal, p.smooth) for c in cams]
    for i, c in enumerate(cams):
        if sigs[i] is not None and c.n and len(sigs[i]) != c.n:
            sigs[i] = None
    clock_cams = [i for i, c in enumerate(cams) if c.clock is not None and np.isfinite(c.clock).sum() >= 2]
    refs = [i for i in clock_cams if sigs[i] is not None]
    out: list[CameraResult] = []
    notes: list[str] = []
    for i, c in enumerate(cams):
        if progress is not None:
            progress(i, len(cams), f"camera {c.name}")
        r = CameraResult(name=c.name, n=c.n)
        others = [j for j in refs if j != i]
        has_motion = c.tau is not None and sigs[i] is not None and len(c.tau) == c.n
        if i in clock_cams:
            r.source = "clock"
            r.t = np.asarray(c.clock, float).copy()
            r.t_lo = np.asarray(c.clock_lo, float).copy() if c.clock_lo is not None else r.t.copy()
            r.t_hi = np.asarray(c.clock_hi, float).copy() if c.clock_hi is not None else r.t.copy()
            if has_motion and others:
                fits, rows, _ok = _motion_times(c, sigs[i], others, cams, sigs, p)
                r.fits = fits
                if rows is not None:
                    r.t_motion = rows.mean(0)
                    e = r.t_motion - r.t
                    e = e[np.isfinite(e)]
                    if len(e):
                        r.check = (float(np.median(e)), float(np.percentile(e, 5)), float(np.percentile(e, 95)))
        elif has_motion and others:
            fits, rows, _ok = _motion_times(c, sigs[i], others, cams, sigs, p)
            r.fits = fits
            if rows is None:
                r.note = f"no motion fit with |corr| >= {p.min_corr}"
            else:
                r.source = "motion"
                r.t = rows.mean(0)
                r.t_motion = r.t.copy()
                r.t_lo = rows.min(0) - p.margin
                r.t_hi = rows.max(0) + p.margin
        else:
            if c.clock is None and c.tau is None:
                r.note = "no clock times and no relative times (tau)"
            elif c.clock is None and sigs[i] is None:
                r.note = "no clock times and no motion signal"
            elif c.clock is None:
                r.note = "no clock camera with a motion signal to match"
        out.append(r)
    # reference zero
    zero = 0.0
    if p.zero_mode == "photo":
        zc = int(p.zero_cam)
        if 0 <= zc < len(out) and out[zc].t is not None and 0 <= int(p.zero_photo) < out[zc].n \
                and np.isfinite(out[zc].t[int(p.zero_photo)]):
            zero = float(out[zc].t[int(p.zero_photo)])
        else:
            notes.append("zero photo has no time: the clock is used as the reference")
    if zero:
        for r in out:
            for k in ("t", "t_lo", "t_hi", "t_motion"):
                v = getattr(r, k)
                if v is not None:
                    setattr(r, k, v - zero)
            for f in r.fits:
                f.a -= zero
    if not refs:
        notes.append("no clock camera has a motion signal: cameras without a clock cannot be placed")
    return TimelineResult(cams=out, zero=zero, signals=sigs, notes=notes,
                          timings={"solve": time.perf_counter() - t0})


def format_clock(t: float) -> str:
    if t is None or not np.isfinite(t):
        return "-"
    neg = t < 0
    t = abs(float(t))
    h = int(t // 3600)
    m = int((t - 3600 * h) // 60)
    s = t - 3600 * h - 60 * m
    return f"{'-' if neg else ''}{h:02d}:{m:02d}:{s:06.3f}"


# ── moving segments of the specimen, and sorting the photos by them ────────

@dataclass
class MovingParams:
    """How the segments in which the specimen moves are found (on one camera's signal)."""
    ref_cam: int = -1           # camera number (0-based) whose signal decides; -1 = the cleanest signal
    window: int = 3             # photos on each side: range of the signal over 2 * window + 1 photos ...
    threshold: float = 0.0      # ... above this (signal units, px) = moving; 0 = auto
    min_pause: float = 30.0     # s; shorter still times are joined into the motion (a load reversal: speed ~ 0
                                #    for a few photos); a real hold lasts minutes
    min_move: float = 6.0       # s; shorter moving segments are dropped
    pad: float = 2.0            # s added before and after every segment

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "MovingParams":
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                try:
                    setattr(p, k, type(getattr(p, k))(v))
                except (TypeError, ValueError):
                    pass
        return p


def moving_measure(x: np.ndarray, window: int) -> np.ndarray:
    """Range (max - min) of x over the 2 * window + 1 photos around every photo."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    w = 2 * max(0, int(window)) + 1
    return maximum_filter1d(x, w, mode="nearest") - minimum_filter1d(x, w, mode="nearest")


def auto_threshold(d: np.ndarray) -> float:
    """Noise-based threshold: 5 x the 25th percentile of the measure (still photos are
    at least a quarter of a test with holds), at least 0.2 px."""
    d = d[np.isfinite(d)]
    return float(max(0.2, 5.0 * np.percentile(d, 25))) if len(d) else 0.2


def signal_quality(x) -> float:
    """Ratio moving / still of a signal (95th / 25th percentile of the measure): higher = cleaner."""
    x = clean_signal(x, 5)
    if x is None:
        return 0.0
    d = moving_measure(x, 3)
    lo = np.percentile(d, 25)
    return float(np.percentile(d, 95) / max(lo, 1e-3))


def detect_moving(t: np.ndarray, x: np.ndarray, p: MovingParams | None = None,
                  smooth: int = 5) -> tuple[list[list[float]], float]:
    """Segments [t0, t1] (times of t) in which the signal x moves, and the threshold used.
    Moving = the range (max - min, never negative) of x over 2 * window + 1 photos is above the
    threshold. At a load reversal the speed passes through 0, so a few photos there are "still";
    still times shorter than min_pause are therefore joined into the motion. The edges lie
    half-way between photos (plus `pad`)."""
    p = p or MovingParams()
    t = np.asarray(t, float)
    xs = clean_signal(x, smooth)
    if xs is None:
        return [], 0.0
    ok = np.isfinite(t) & np.isfinite(xs)
    t, xs = t[ok], xs[ok]
    if len(t) < 3:
        return [], 0.0
    order = np.argsort(t, kind="stable")
    t, xs = t[order], xs[order]
    d = moving_measure(xs, p.window)
    thr = float(p.threshold) if p.threshold > 0 else auto_threshold(d)
    m = d > thr
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
    n = len(t)
    segs: list[list[float]] = []
    for a, b in zip(edges[::2], edges[1::2] - 1):
        t0 = 0.5 * (t[a - 1] + t[a]) if a > 0 else t[a]
        t1 = 0.5 * (t[b] + t[b + 1]) if b < n - 1 else t[b]
        if segs and t0 - segs[-1][1] < p.min_pause:
            segs[-1][1] = t1
        else:
            segs.append([t0, t1])
    segs = [[s0 - p.pad, s1 + p.pad] for s0, s1 in segs if s1 - s0 >= p.min_move]
    return merge_segments(segs), thr


def merge_segments(segs) -> list[list[float]]:
    """Sorted, overlapping or touching segments joined, empty ones dropped."""
    out: list[list[float]] = []
    for a, b in sorted([sorted([float(s[0]), float(s[1])]) for s in segs or [] if len(s) >= 2]):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def in_segments(t: np.ndarray, segs) -> np.ndarray:
    """True for the times inside any segment (edges included); NaN -> False."""
    t = np.asarray(t, float)
    m = np.zeros(t.shape, bool)
    for a, b in segs or []:
        m |= (t >= a) & (t <= b)
    return m


PHOTO_OPS = {
    "link_moving": ("link", "moving", "_moving_photos"),
    "move_paused": ("move", "paused", "_paused_photos"),
    "move_moving": ("move", "moving", "_moving_photos"),
    "copy_moving": ("copy", "moving", "_moving_photos"),
}


def target_folder(folder: str, suffix: str) -> str:
    """The new folder next to `folder`: <folder name><suffix>."""
    folder = os.path.normpath(folder)
    return os.path.join(os.path.dirname(folder), os.path.basename(folder) + suffix)


def plan_photo_ops(files: list[str], moving: np.ndarray, mode: str,
                   root: str | None = None) -> list[tuple[str, str]]:
    """(source, destination) of every photo the operation touches (one camera).
    The new folder is <folder><suffix> next to the photo folder, or in `root` when given."""
    _op, which, suffix = PHOTO_OPS[mode]
    sel = np.asarray(moving, bool) if which == "moving" else ~np.asarray(moving, bool)
    out = []
    for f, s in zip(files, sel):
        if s:
            folder = os.path.dirname(f)
            dst_dir = (target_folder(folder, suffix) if not root else
                       os.path.join(root, os.path.basename(os.path.normpath(folder)) + suffix))
            out.append((f, os.path.join(dst_dir, os.path.basename(f))))
    return out


def make_link(src: str, dst: str) -> str:
    """A link dst -> src: a hard link where possible (same NTFS volume: no extra space, no rights
    needed), else a symbolic link (Windows: Developer Mode or administrator). Returns "hard" or
    "symbolic"; raises OSError when neither works (e.g. exFAT / FAT32 drives have no links)."""
    try:
        os.link(src, dst)
        return "hard"
    except OSError as hard_err:
        try:
            os.symlink(os.path.abspath(src), dst)
            return "symbolic"
        except OSError as sym_err:
            raise OSError(f"no hard link ({hard_err.strerror or hard_err}), no symbolic link "
                          f"({sym_err.strerror or sym_err})") from sym_err


def link_support(src: str, dst_dir: str) -> tuple[str | None, str]:
    """Which link (hard / symbolic / None) can be made from dst_dir to src, found by trying once
    (a probe link, removed again; a folder made for it is removed when empty). (kind, reason)."""
    made = not os.path.isdir(dst_dir)
    probe = os.path.join(dst_dir, ".impronode_link_probe")
    try:
        os.makedirs(dst_dir, exist_ok=True)
        if os.path.lexists(probe):
            os.remove(probe)
        kind = make_link(src, probe)
        return kind, ""
    except OSError as exc:
        return None, str(exc)
    finally:
        try:
            if os.path.lexists(probe):
                os.remove(probe)
            if made and os.path.isdir(dst_dir) and not os.listdir(dst_dir):
                os.rmdir(dst_dir)
        except OSError:
            pass


def check_photo_ops(ops: list[tuple[str, str]]) -> list[str]:
    """Problems that stop the operation: missing sources, destinations that exist."""
    probs = []
    for src, dst in ops:
        if not os.path.isfile(src):
            probs.append(f"missing: {src}")
        elif os.path.exists(dst):
            probs.append(f"exists already: {dst}")
    return probs


def run_photo_ops(ops: list[tuple[str, str]], mode: str, progress=None) -> tuple[int, list[str]]:
    """Move, copy or link the photos; never overwrites. A log (<destination folder>/
    photo_ops_log.csv: operation, source, destination, time) is appended for
    every photo, so a move can be undone. Links: "link (hard)" or "link (symbolic)"
    in the log. Returns (done, errors)."""
    import csv
    import shutil
    from datetime import datetime
    op = PHOTO_OPS[mode][0]
    done, errors = 0, []
    logs: dict[str, object] = {}
    try:
        for k, (src, dst) in enumerate(ops):
            if progress is not None and not progress(k, len(ops), os.path.basename(src)):
                break
            try:
                if os.path.exists(dst):
                    raise FileExistsError(dst)
                d = os.path.dirname(dst)
                os.makedirs(d, exist_ok=True)
                what = op
                if op == "copy":
                    shutil.copy2(src, dst)
                elif op == "link":
                    what = f"link ({make_link(src, dst)})"
                else:
                    shutil.move(src, dst)
                if d not in logs:
                    path = os.path.join(d, "photo_ops_log.csv")
                    new = not os.path.exists(path)
                    fh = open(path, "a", encoding="utf-8-sig", newline="")
                    w = csv.writer(fh)
                    if new:
                        w.writerow(["operation", "source", "destination", "time"])
                    logs[d] = (fh, w)
                logs[d][1].writerow([what, src, dst, datetime.now().isoformat(timespec="seconds")])
                done += 1
            except OSError as exc:
                errors.append(f"{src}: {exc}")
    finally:
        for fh, _w in logs.values():
            fh.close()
    return done, errors
