# node_editor/photo_time_engine.py
"""
Photo timestamp refinement -- pure numpy, no GUI.

Turns the coarse EXIF "date taken" of an interval-shot photo sequence into a
precise capture time per photo, with hard bounds and a 1-sigma uncertainty.

Model
-----
* Every photo i has a record rec_i (DateTimeOriginal + SubSecTimeOriginal)
  with its own resolution res_i (1 s without sub-seconds, 10**-k with k
  sub-second digits). The camera-clock capture time tau_i lies in
  [rec_i + qa*res_i, rec_i + qb*res_i]: floor (qa, qb) = (0, 1),
  round (-0.5, 0.5).
* Stable segments: tau_i = a + T*n_i (+- eps jitter), n_i an integer slot
  index (missed shots skip slots, they do not stretch T). Each photo is a
  strip constraint on (a, T); the feasible set is a convex polygon, kept
  exactly by incremental half-plane clipping. Its centroid gives the
  estimate, its vertices the hard bounds, its second moments the sigma.
* Unstable segments: each photo keeps its own interval; neighbours are tied
  by dt_min <= tau_{i+1} - tau_i <= dt_max. One forward and one backward
  sweep give the exact tightest bounds on this chain (stable photos act as
  tight boundary conditions).
* Clock: true = c0 + c1*tau from manual reference points (1 point: offset,
  2+: offset + drift by weighted least squares).

Definitions of the outputs
--------------------------
t_lo / t_hi : hard bounds of the capture time (they hold whenever the model
              assumptions hold: quantization model, eps, dt_min / dt_max).
t_sigma     : 1-sigma standard deviation. Stable photos: from the polygon's
              second moments plus eps**2/3; other photos: (t_hi - t_lo)/sqrt(12)
              (uniform over the bounds). Clock-correction uncertainty is added.
"""

from __future__ import annotations

import calendar
import itertools
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

# ── flags (bitmask) ─────────────────────────────────────────────────
HAS_SUBSEC = 1
STABLE = 2
UNSTABLE = 4
GAP_BEFORE = 8
MANUAL_LOCK = 16
OUTLIER_AUTO = 32
OUTLIER_MANUAL = 64
REF_POINT = 128
NO_EXIF = 256
SUBSEC_INVALID = 512
MANUAL_BREAK = 1024
PHASE_DEGENERATE = 2048

FLAG_NAMES = {
    HAS_SUBSEC: "subsec", STABLE: "stable", UNSTABLE: "unstable", GAP_BEFORE: "gap_before",
    MANUAL_LOCK: "locked", OUTLIER_AUTO: "outlier", OUTLIER_MANUAL: "outlier_manual",
    REF_POINT: "ref_point", NO_EXIF: "no_exif", SUBSEC_INVALID: "subsec_invalid",
    MANUAL_BREAK: "manual_break", PHASE_DEGENERATE: "phase_degenerate",
}

TZ_UNKNOWN = -100000
SQRT12 = math.sqrt(12.0)


def flags_to_text(value: int) -> str:
    return "|".join(name for bit, name in FLAG_NAMES.items() if int(value) & bit)


# ══ Time-string helpers ═════════════════════════════════════════════

_DT_RE = re.compile(
    r"^\s*(\d{4})\D(\d{1,2})\D(\d{1,2})[T\s_:-]+(\d{1,2})\D(\d{1,2})\D(\d{1,2})"
    r"(?:[.,](\d+))?\s*(Z|[+-]\d{1,2}:?\d{2})?\s*$")
_TZ_RE = re.compile(r"^\s*(Z|([+-])(\d{1,2}):?(\d{2}))\s*$")


def parse_tz(text: str | None) -> int | None:
    """'+08:00' / '-0530' / 'Z' -> minutes east of UTC; None when unparsable."""
    if not text:
        return None
    m = _TZ_RE.match(str(text))
    if not m:
        return None
    if m.group(1) == "Z":
        return 0
    minutes = int(m.group(3)) * 60 + int(m.group(4))
    return -minutes if m.group(2) == "-" else minutes


def parse_datetime(text: str | None) -> tuple[int, str, int | None] | None:
    """'YYYY:MM:DD HH:MM:SS[.ffff][+hh:mm]' (EXIF or ISO separators) ->
    (naive epoch seconds of the wall-clock reading, fraction digits, tz minutes or None)."""
    if not text:
        return None
    m = _DT_RE.match(str(text))
    if not m:
        return None
    y, mo, d, hh, mm, ss = (int(m.group(k)) for k in range(1, 7))
    try:
        sec = calendar.timegm((y, mo, d, hh, mm, ss, 0, 0, 0))
        datetime(y, mo, d, hh, mm, ss)                 # range check
    except (ValueError, OverflowError):
        return None
    return sec, m.group(7) or "", parse_tz(m.group(8)) if m.group(8) else None


def parse_abs_time(text: str, default_tz_min: int = 0) -> tuple[int, float] | None:
    """Absolute time string -> (UTC epoch whole seconds, fraction)."""
    parsed = parse_datetime(text)
    if parsed is None:
        return None
    sec, frac_digits, tz = parsed
    tz = default_tz_min if tz is None else tz
    frac = int(frac_digits) / 10 ** len(frac_digits) if frac_digits else 0.0
    return sec - tz * 60, frac


def format_abs_time(epoch_sec: int, rel: float, tz_min: int = 0) -> str:
    """epoch_sec + rel (seconds, UTC) -> 'yyyy-mm-dd hh:mm:ss.ffffff+hh:mm'."""
    if rel is None or not np.isfinite(rel):
        return ""
    whole = math.floor(rel)
    us = int(round((rel - whole) * 1e6))
    if us >= 1_000_000:
        whole, us = whole + 1, us - 1_000_000
    tz = timezone(timedelta(minutes=int(tz_min)))
    dt = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=int(epoch_sec) + int(whole), microseconds=us)
    dt = dt.astimezone(tz)
    sign = "+" if tz_min >= 0 else "-"
    hh, mm = divmod(abs(int(tz_min)), 60)
    return dt.strftime("%Y-%m-%d %H:%M:%S.") + f"{dt.microsecond:06d}{sign}{hh:02d}:{mm:02d}"


_GOPRO_RE = re.compile(r"^(G[A-Z]?\d{3})(\d{4})$", re.IGNORECASE)
_TAIL_NUM_RE = re.compile(r"^(.*?)(\d+)$")


def parse_file_number(name: str) -> tuple[str, int]:
    """File-name sequence number: ('G001', 453) for G0010453.JPG, ('IMG_', 12)
    for IMG_0012.JPG, ('', -1) when the name has no trailing number."""
    stem = Path(name).stem
    m = _GOPRO_RE.match(stem)
    if m:
        return m.group(1).upper(), int(m.group(2))
    m = _TAIL_NUM_RE.match(stem)
    if m:
        return m.group(1), int(m.group(2))
    return "", -1


# ══ Data structures ═════════════════════════════════════════════════

@dataclass
class ExifTimes:
    """Per-photo EXIF time fields (structure of arrays, input file order)."""
    paths: list[str]
    names: list[str]
    ok: np.ndarray            # bool: a date-taken tag was read
    sec_local: np.ndarray     # int64: naive epoch seconds of the camera wall-clock reading
    subsec: list[str]         # sub-second digits ("" = none)
    tz_min: np.ndarray        # int32: OffsetTimeOriginal in minutes, TZ_UNKNOWN when absent
    file_group: list[str]
    file_num: np.ndarray      # int64, -1 = no number

    def __len__(self) -> int:
        return len(self.paths)

    @classmethod
    def from_records(cls, paths: list[str], records: list[dict | None]) -> "ExifTimes":
        n = len(paths)
        ok = np.zeros(n, bool)
        sec = np.zeros(n, np.int64)
        tz = np.full(n, TZ_UNKNOWN, np.int32)
        subsec: list[str] = [""] * n
        groups: list[str] = [""] * n
        nums = np.full(n, -1, np.int64)
        names = [Path(p).name for p in paths]
        for i, rec in enumerate(records):
            groups[i], nums[i] = parse_file_number(names[i])
            if not rec:
                continue
            parsed = parse_datetime(rec.get("datetime"))
            if parsed is None:
                continue
            ok[i] = True
            sec[i], inline_frac, inline_tz = parsed
            digits = re.sub(r"\D", "", str(rec.get("subsec") or "")) or inline_frac
            subsec[i] = digits
            off = parse_tz(rec.get("offset"))
            off = inline_tz if off is None else off
            if off is not None:
                tz[i] = off
        return cls(list(paths), names, ok, sec, subsec, tz, groups, nums)


@dataclass
class RefineParams:
    nominal_dt: float | None = None   # configured interval; None = estimate
    dt_min: float | None = None       # physical bounds of one interval; None = 0.5 / 1.5 * T
    dt_max: float | None = None
    quant_mode: str = "auto"          # floor | round | auto
    eps: float | None = None          # stable-segment jitter tolerance (s); None = auto
    min_stable_len: int = 20
    k_max_gap: int = 5                # more missed slots than this = camera stopped, new segment
    t_rel_bounds: float = 0.05        # T searched within nominal * (1 +- this)
    boundary_trim: int | None = None  # coarse photos released at soft stable/unstable boundaries; None = 20
    lookahead: int = 5
    culprit_window: int = 10
    default_tz: str = "+00:00"        # used when a photo has no OffsetTimeOriginal
    share_T: bool = True              # estimate: stable segments share the timer's T (bounds stay per segment)

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "RefineParams":
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p


@dataclass
class ManualEdits:
    """Manual corrections, keyed by file name (basename) so they survive
    changes to the file list."""
    locks: dict[str, list] = field(default_factory=dict)       # name -> [abs time string, +-delta s]
    outliers: list[str] = field(default_factory=list)
    not_outliers: list[str] = field(default_factory=list)      # never flag automatically
    breaks_before: list[str] = field(default_factory=list)
    force_kind: list[list[str]] = field(default_factory=list)  # [first_name, last_name, "stable"|"unstable"]
    ref_points: list[dict] = field(default_factory=list)       # {"file", "time", "sigma"}
    zero_file: str | None = None

    def to_dict(self) -> dict:
        return {
            "locks": {k: list(v) for k, v in self.locks.items()},
            "outliers": list(self.outliers), "not_outliers": list(self.not_outliers),
            "breaks_before": list(self.breaks_before),
            "force_kind": [list(x) for x in self.force_kind],
            "ref_points": [dict(r) for r in self.ref_points],
            "zero_file": self.zero_file,
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> "ManualEdits":
        d = d or {}
        return cls(
            locks={str(k): list(v) for k, v in (d.get("locks") or {}).items()},
            outliers=[str(x) for x in d.get("outliers") or []],
            not_outliers=[str(x) for x in d.get("not_outliers") or []],
            breaks_before=[str(x) for x in d.get("breaks_before") or []],
            force_kind=[list(x) for x in d.get("force_kind") or [] if len(x) == 3],
            ref_points=[dict(r) for r in d.get("ref_points") or []],
            zero_file=d.get("zero_file") or None,
        )


@dataclass
class Segment:
    start: int
    stop: int                   # inclusive
    kind: str                   # "stable" | "unstable"
    count: int
    T: float = float("nan")     # interval in true seconds (clock-corrected)
    T_lo: float = float("nan")
    T_hi: float = float("nan")
    a: float = float("nan")     # camera-clock time of slot 0 (relative to origin)
    n_missed: int = 0
    n_outliers: int = 0
    max_sigma: float = float("nan")
    poly: np.ndarray | None = None   # (m, 2) feasible (a, T) polygon, camera clock
    slot0: int = 0                   # photo index of slot 0


@dataclass
class RefineResult:
    names: list[str]
    t_est: np.ndarray
    t_lo: np.ndarray
    t_hi: np.ndarray
    t_sigma: np.ndarray
    dt_est: np.ndarray
    seg_id: np.ndarray
    slot: np.ndarray
    flags: np.ndarray
    t_rec: np.ndarray           # raw record (+ clock correction) in the output frame
    ref_line: np.ndarray        # per-segment reference line in the output frame (for residual plots)
    tau_est: np.ndarray         # camera clock, relative to origin_epoch
    tau_lo: np.ndarray
    tau_hi: np.ndarray
    tau_sigma: np.ndarray
    rec: np.ndarray             # raw record, camera clock relative to origin_epoch
    res: np.ndarray
    origin_epoch: int           # UTC epoch second that tau is relative to
    zero_rel: float             # output t = c0 + c1*tau - zero_rel
    tz_min: int
    t_zero_abs: str
    t0_abs: str
    segments: list[Segment]
    clock: dict
    quant_mode_used: str
    T0: float
    eps: float
    dt_min: float
    dt_max: float
    warnings: list[str]

    def abs_time_strings(self, values: np.ndarray | None = None) -> list[str]:
        values = self.t_est if values is None else values
        base = self.zero_rel
        return [format_abs_time(self.origin_epoch, base + float(v), self.tz_min) for v in values]


# ══ Feasible-polygon geometry (pure Python: polygons are tiny) ═══════

def _clip_half(poly, n, c, sign):
    """Keep the part of poly where sign*(a + T*n - c) >= 0."""
    vals = [sign * (a + T * n - c) for a, T in poly]
    if min(vals) >= 0.0:
        return poly
    if max(vals) < 0.0:
        return []
    out = []
    m = len(poly)
    for i in range(m):
        p, q = poly[i], poly[(i + 1) % m]
        vp, vq = vals[i], vals[(i + 1) % m]
        if vp >= 0.0:
            out.append(p)
        if (vp >= 0.0) != (vq >= 0.0):
            t = vp / (vp - vq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _clip(poly, n, lo, hi):
    poly = _clip_half(poly, n, lo, 1.0)
    if poly:
        poly = _clip_half(poly, n, hi, -1.0)
    if len(poly) > 6:
        poly = _simplify(poly)
    return poly


def _simplify(poly, tol_a=1e-9, tol_T=1e-12):
    """Merge near-coincident and drop collinear vertices: nearly tangent
    constraints (e.g. T exactly on whole seconds) otherwise pile up hundreds
    of vertices that differ by rounding only."""
    out = []
    for v in poly:
        if out and abs(v[0] - out[-1][0]) < tol_a and abs(v[1] - out[-1][1]) < tol_T:
            continue
        out.append(v)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) < tol_a and abs(out[0][1] - out[-1][1]) < tol_T:
        out.pop()
    if len(out) <= 3:
        return out if len(out) >= 1 else poly[:1]
    keep = []
    m = len(out)
    for i in range(m):
        p0, p1, p2 = out[i - 1], out[i], out[(i + 1) % m]
        cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        scale = (abs(p2[0] - p0[0]) + tol_a) * (abs(p2[1] - p0[1]) + tol_T)
        if abs(cross) > 1e-9 * scale:
            keep.append(p1)
    return keep if len(keep) >= 3 else out


def _poly_moments(verts: np.ndarray, n_scale: float):
    """Centroid and covariance of (a, T) for a uniform density over the polygon."""
    m0 = verts.mean(axis=0)
    x = verts[:, 0] - m0[0]
    y = (verts[:, 1] - m0[1]) * n_scale          # balance the two axes numerically
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    area = 0.5 * cr.sum()
    span = max(np.ptp(x), np.ptp(y), 1e-300)
    if len(verts) < 3 or abs(area) < 1e-14 * span * span:
        cov = np.cov(np.vstack([x, y])) if len(verts) > 1 else np.zeros((2, 2))
        cx = cy = 0.0
    else:
        cx = ((x + x1) * cr).sum() / (6 * area)
        cy = ((y + y1) * cr).sum() / (6 * area)
        ixx = ((x * x + x * x1 + x1 * x1) * cr).sum() / (12 * area)
        iyy = ((y * y + y * y1 + y1 * y1) * cr).sum() / (12 * area)
        ixy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * cr).sum() / (24 * area)
        cov = np.array([[ixx - cx * cx, ixy - cx * cy], [ixy - cx * cy, iyy - cy * cy]])
    s = np.diag([1.0, 1.0 / n_scale])
    center = m0 + np.array([cx, cy / n_scale])
    return center, s @ cov @ s


def _inside(verts: np.ndarray, pt) -> bool:
    d = np.roll(verts, -1, axis=0) - verts
    r = np.asarray(pt) - verts
    cr = d[:, 0] * r[:, 1] - d[:, 1] * r[:, 0]
    return bool(np.all(cr >= -1e-15) or np.all(cr <= 1e-15))


def _constrained_ls(verts: np.ndarray, n: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Weighted least-squares line y = a + T*n with (a, T) kept inside the
    feasible polygon. Returns ((a, T), covariance of the unconstrained fit)."""
    nm = float(np.average(n, weights=w))
    x = n - nm
    H = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
    g = np.array([(w * y).sum(), (w * x * y).sum()])
    try:
        cov_c = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    sol = cov_c @ g                                   # (line value at nm, T)
    pv = np.column_stack([verts[:, 0] + verts[:, 1] * nm, verts[:, 1]])   # polygon in the same coords
    if not _inside(pv, sol):
        best, best_q = None, np.inf
        m = len(pv)
        for i in range(m):
            p0, d = pv[i], pv[(i + 1) % m] - pv[i]
            dHd = d @ H @ d
            t = 0.0 if dHd <= 0 else float(np.clip((g @ d - p0 @ H @ d) / dHd, 0.0, 1.0))
            q = p0 + t * d
            val = q @ H @ q - 2 * g @ q
            if val < best_q:
                best, best_q = q, val
        sol = best
    a = sol[0] - sol[1] * nm
    J = np.array([[1.0, -nm], [0.0, 1.0]])          # back to (a at slot 0, T)
    return (float(a), float(sol[1])), J @ cov_c @ J.T


def _clip_T(poly, t_lo, t_hi):
    """Keep the part of a (a, T) polygon with t_lo <= T <= t_hi."""
    for c, sign in ((t_lo, 1.0), (t_hi, -1.0)):
        vals = [sign * (T - c) for _a, T in poly]
        if min(vals) >= 0.0:
            continue
        if max(vals) < 0.0:
            return []
        out = []
        m = len(poly)
        for i in range(m):
            p, q = poly[i], poly[(i + 1) % m]
            vp, vq = vals[i], vals[(i + 1) % m]
            if vp >= 0.0:
                out.append(p)
            if (vp >= 0.0) != (vq >= 0.0):
                t = vp / (vp - vq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        poly = out
    return poly


def _bounds_polygon(members, slots, lo, hi, tol, T0, rel):
    """Feasible (a, T) polygon of a stable run with every record widened by
    `tol` (the slots are already known). Used for the hard bounds: the fit
    keeps whole-second records strict, so a jitter crossing a whole second
    could tilt its polygon slightly off the true line."""
    t_lo, t_hi = T0 * (1 - rel), T0 * (1 + rel)
    m0, s0 = int(members[0]), int(slots[0])
    a_lo = lo[m0] - tol - t_hi * s0 - 1.0
    a_hi = hi[m0] + tol - t_lo * s0 + 1.0
    poly = [(a_lo, t_lo), (a_hi, t_lo), (a_hi, t_hi), (a_lo, t_hi)]
    for m, n in zip(members.tolist(), slots.tolist()):
        q = _clip(poly, n, lo[m] - tol, hi[m] + tol)
        if not q:
            return None
        poly = q
    return np.array(poly, float)


# ══ Solver for one quantization model ═══════════════════════════════

class _Grow:
    __slots__ = ("members", "slots", "snaps", "outliers", "reason", "base", "sign")


class _Solver:
    def __init__(self, lo, hi, valid, groups, nums, stop_before, blocked, protect,
                 T0, eps, p: RefineParams):
        self.lo, self.hi = lo, hi
        self.lo_l, self.hi_l = lo.tolist(), hi.tolist()
        self.valid = valid.tolist()
        self.groups, self.nums = groups, nums.tolist()
        self.stop_before = stop_before.tolist()
        self.blocked = blocked.tolist()
        self.protect = protect.tolist()
        self.T0, self.eps, self.p = T0, eps, p
        self.N = len(lo)

    # -- helpers ---------------------------------------------------------
    def _lh(self, j, sign):
        return (self.lo_l[j], self.hi_l[j]) if sign > 0 else (-self.hi_l[j], -self.lo_l[j])

    def _broken(self, i, j):
        return self.stop_before[max(i, j)] or self.blocked[j]

    def gap_min(self, i, j):
        """Lower bound on the number of slots between photos i and j from the
        file-name numbers (deleted files leave a gap in the numbering)."""
        ni, nj = self.nums[i], self.nums[j]
        if ni < 0 or nj < 0 or self.groups[i] != self.groups[j]:
            return 1
        g = abs(nj - ni)
        return g if 1 <= g <= self.p.k_max_gap + 1 else 1

    def _kallow(self, slots, mpos, kmax):
        """Missed shots are rare in a stable run: no slot skip is allowed
        within 10 photos of the previous one (this also stops a stable line
        from absorbing a jittery run by skipping slots). Slots taken by
        skipped photos (outliers, photos without EXIF) are not skips."""
        ws, wp = slots[-11:], mpos[-11:]
        return kmax if (ws[-1] - ws[0]) == (wp[-1] - wp[0]) else 1

    def _fit(self, poly, pm, sm, j, sign, base, kmax, kallow=None):
        l, h = self._lh(j, sign)
        l -= base
        h -= base
        eps = self.eps
        kmin = self.gap_min(pm, j)
        am = sum(v[0] for v in poly) / len(poly)
        Tm = sum(v[1] for v in poly) / len(poly)
        npred = (0.5 * (l + h) - am) / Tm
        nr = int(round(npred))
        if nr - sm > kmax:
            return "gap"
        # Smallest feasible slot first: while the polygon is still wide, two
        # slots can both fit (e.g. at a whole-second rollover), and a missed
        # shot is the rarer explanation.
        lo_n = sm + kmin
        top = sm + (kmax if kallow is None else min(kmax, max(kallow, kmin)))
        cands = list(range(max(lo_n, nr - 1), min(top, nr + 1) + 1)) or ([lo_n] if lo_n <= top else [])
        for n in cands:
            vals = [a + T * n for a, T in poly]
            if max(vals) < l - eps or min(vals) > h + eps:
                continue
            q = _clip(poly, n, l - eps, h + eps)
            if q:
                return q, n
        return None

    def _look(self, poly, pm, sm, order, start, sign, base, kmax, slots, mpos):
        slots, mpos = list(slots[-11:]), list(mpos[-11:])
        prev = order[start - 1]
        seen = 0
        pos = start
        while pos < len(order) and seen < self.p.lookahead:
            j = order[pos]
            if self._broken(prev, j):
                return True
            prev = j
            pos += 1
            if not self.valid[j]:
                continue
            r = self._fit(poly, pm, sm, j, sign, base, kmax, self._kallow(slots, mpos, kmax))
            if r == "gap":
                return True
            if r is None:
                return False
            poly, sm = r
            slots.append(sm)
            mpos.append(pos - 1)
            pm = j
            seen += 1
        return True

    # -- region growing ----------------------------------------------------
    def grow(self, order, sign, forced=False, relaxed=False) -> _Grow:
        p, eps = self.p, self.eps
        first = order[0]
        l0, h0 = self._lh(first, sign)
        base = l0
        t_lo, t_hi = self.T0 * (1 - p.t_rel_bounds), self.T0 * (1 + p.t_rel_bounds)
        poly = [(l0 - base - eps, t_lo), (h0 - base + eps, t_lo), (h0 - base + eps, t_hi), (l0 - base - eps, t_hi)]
        members, slots, snaps, outliers, out_pos = [first], [0], [poly], [], []
        mpos = [0]
        kmax = 10 ** 9 if forced else p.k_max_gap
        reason = "end"
        prev = first
        pos = 1
        while pos < len(order):
            j = order[pos]
            if self._broken(prev, j):
                reason = "break"
                break
            prev = j
            if not self.valid[j]:
                pos += 1
                continue
            r = self._fit(poly, members[-1], slots[-1], j, sign, base, kmax,
                          kmax if (forced or relaxed) else self._kallow(slots, mpos, kmax))
            if isinstance(r, tuple):
                poly, n = r
                members.append(j); slots.append(n); snaps.append(poly); mpos.append(pos)
                pos += 1
                continue
            if r == "gap":
                reason = "gap"
                break
            if not forced and isinstance(self._fit(poly, members[-1], slots[-1], j, sign, base, kmax), tuple):
                reason = "skip"       # a second missed shot too soon: end the run cleanly
                break
            # conflict: is photo j an outlier, or one of the last few members?
            recent = sum(1 for q in out_pos if q >= pos - 20)
            can_fix = forced or (len(members) >= max(3, p.min_stable_len // 2) and recent < 2)
            if can_fix and not self.protect[j] and self._look(
                    poly, members[-1], slots[-1], order, pos + 1, sign, base, kmax, slots, mpos):
                outliers.append(j); out_pos.append(pos)
                pos += 1
                continue
            fixed = False
            if can_fix:
                for back in range(1, min(p.culprit_window, len(members) - 1) + 1):
                    ci = len(members) - back
                    if self.protect[members[ci]]:
                        continue
                    pc, newsn, ok = snaps[ci - 1], [], True
                    for mi in range(ci + 1, len(members)):
                        l, h = self._lh(members[mi], sign)
                        pc = _clip(pc, slots[mi], l - base - eps, h - base + eps)
                        if not pc:
                            ok = False
                            break
                        newsn.append(pc)
                    if not ok:
                        continue
                    pm, sm = (members[-1], slots[-1]) if back > 1 else (members[ci - 1], slots[ci - 1])
                    rest, rpos = slots[:ci] + slots[ci + 1:], mpos[:ci] + mpos[ci + 1:]
                    r2 = self._fit(pc, pm, sm, j, sign, base, kmax, self._kallow(rest, rpos, kmax))
                    if not isinstance(r2, tuple):
                        continue
                    if not self._look(r2[0], j, r2[1], order, pos + 1, sign, base, kmax,
                                      rest + [r2[1]], rpos + [pos]):
                        continue
                    outliers.append(members[ci]); out_pos.append(pos)
                    del members[ci]
                    del slots[ci]
                    del mpos[ci]
                    snaps = snaps[:ci] + newsn
                    poly, n = r2
                    members.append(j); slots.append(n); snaps.append(poly); mpos.append(pos)
                    fixed = True
                    break
            if fixed:
                pos += 1
                continue
            if forced:
                outliers.append(j); out_pos.append(pos)
                pos += 1
                continue
            reason = "conflict"
            # An outlier shortly before the final conflict more likely marks
            # where the stable run really ended: cut back to it.
            if out_pos and pos - out_pos[-1] <= 20:
                keepn = sum(1 for q in mpos if q < out_pos[-1])
                if keepn >= 1:
                    members, slots, snaps = members[:keepn], slots[:keepn], snaps[:keepn]
                    outliers.pop()
                    out_pos.pop()
            break
        g = _Grow()
        g.members, g.slots, g.snaps, g.outliers = members, slots, snaps, outliers
        g.reason, g.base, g.sign = reason, base, sign
        return g

    # -- segmentation --------------------------------------------------------
    def _trim_front(self, start, e, trim):
        """Release coarse photos at a soft front boundary: a coarse record of
        a jittery photo can fit the line by chance, and its line bounds would
        then be wrong. A fine record fits by chance only rarely, so three fine
        photos end the trim (released fine photos lose nothing: they keep
        their own interval)."""
        released = fine = 0
        k = start
        first_fine = None
        while k <= e and released < trim:
            if self.valid[k]:
                if self.coarse[k]:
                    released += 1
                else:
                    fine += 1
                    if fine == 1:
                        first_fine = k
                    if fine == 3:
                        return first_fine if released == 0 else k
            k += 1
        while k <= e and not self.valid[k]:
            k += 1
        return k

    def segment(self, forced_stable, trim):
        N, p = self.N, self.p
        UNST, STAB = 0, 1
        label = np.full(N, -1, np.int8)
        stable: list[tuple[int, int, _Grow, int]] = []    # (start, stop, grow, n_members_kept)

        for s, e in forced_stable:
            first = next((k for k in range(s, e + 1) if self.valid[k]), None)
            if first is None:
                continue
            g = self.grow(range(first, e + 1), +1, forced=True)
            stable.append((s, e, g, len(g.members)))
            label[s:e + 1] = STAB
        blocked = list(self.blocked)
        for k in range(N):
            if label[k] >= 0:
                blocked[k] = True
        self.blocked = blocked

        next_blocked = [N] * (N + 1)
        for k in range(N - 1, -1, -1):
            next_blocked[k] = k if blocked[k] else next_blocked[k + 1]

        def scan(lo_idx, hi_idx):
            pos = lo_idx
            while pos < hi_idx:
                if label[pos] >= 0:
                    pos += 1
                    continue
                if blocked[pos] or not self.valid[pos]:
                    label[pos] = UNST
                    pos += 1
                    continue
                stop = min(next_blocked[pos], hi_idx)
                g = self.grow(range(pos, stop), +1)
                if len(g.members) < p.min_stable_len:
                    label[pos] = UNST
                    pos += 1
                    continue
                # The forward run may have absorbed a few unstable photos at
                # either end. Grow backward from well inside it to find the
                # true start, then forward again from that clean start to find
                # the true end.
                e = g.members[-1]
                anchor = g.members[(3 * len(g.members)) // 4]
                gb = self.grow(range(anchor, pos - 1, -1), -1)
                start = gb.members[-1]
                front_soft = start > 0 and not self.stop_before[start] and (
                    start > pos or label[start - 1] == UNST)
                if front_soft and trim:
                    start = self._trim_front(start, stop - 1, trim)
                if start >= stop:
                    label[pos] = UNST
                    pos += 1
                    continue
                g2 = self.grow(range(start, stop), +1)
                if front_soft and trim and g.reason == "conflict" and g.members[-1] < g2.members[-1]:
                    # The run from `pos` stopped early while the one from
                    # `start` goes on: photos before `start` spoiled the line,
                    # and the spoiled part may reach past the trim. Find the
                    # first start that reaches as far, then trim from there.
                    far = g2.members[-1]
                    lo_s, hi_s = pos, start
                    while hi_s - lo_s > 1:
                        mid = (lo_s + hi_s) // 2
                        while mid < hi_s and not self.valid[mid]:
                            mid += 1
                        if mid >= hi_s:
                            break
                        if self.grow(range(mid, stop), +1).members[-1] >= far:
                            hi_s = mid
                        else:
                            lo_s = mid
                    k = self._trim_front(hi_s, stop - 1, trim)
                    if k >= stop:
                        label[pos] = UNST
                        pos += 1
                        continue
                    if k > start:
                        start = k
                        g2 = self.grow(range(start, stop), +1)
                if len(g2.slots) > 1 and g2.slots[1] - g2.slots[0] > 1 and not self.stop_before[start]:
                    # A run that starts with a missed shot more likely starts on
                    # a corrupted record that the line explains by skipping slots.
                    start = g2.members[1]
                    if front_soft and trim:
                        start = self._trim_front(start, stop - 1, trim)
                    if start >= stop:
                        label[pos] = UNST
                        pos += 1
                        continue
                    g2 = self.grow(range(start, stop), +1)
                keep = len(g2.members)
                if g2.reason == "conflict" and trim:
                    released = 0
                    while keep > 0 and released < trim and self.coarse[g2.members[keep - 1]]:
                        keep -= 1
                        released += 1
                if keep > 1 and g2.slots[keep - 1] - g2.slots[keep - 2] > 1:
                    keep -= 1                 # same at the end
                coarse_run = sum(self.coarse[m] for m in g2.members[:keep]) > keep // 2
                need = p.min_stable_len * (3 if coarse_run else 1)
                if keep < need:
                    nxt = max(pos + 1, start)
                    label[pos:nxt] = UNST
                    pos = nxt
                    continue
                stop_idx = g2.members[keep - 1]
                label[start:stop_idx + 1] = STAB
                stable.append((start, stop_idx, g2, keep))
                if start > pos:
                    scan(pos, start)          # whatever lies before: its own runs
                    label[pos:start][label[pos:start] < 0] = UNST
                pos = stop_idx + 1

        scan(0, N)

        # Two stable runs split only because missed shots came close together
        # belong to one timer: regrow them as one run when that is consistent
        # (more photos pin the line much tighter, notably for whole seconds).
        stable.sort(key=lambda x: x[0])
        merged = True
        while merged:
            merged = False
            for k in range(len(stable) - 1):
                (s1, e1, g1, k1), (s2, e2, g2, k2) = stable[k], stable[k + 1]
                if s2 != e1 + 1 or g1.reason != "skip" or self.stop_before[s2] or any(blocked[s1:e2 + 1]):
                    continue
                gm = self.grow(range(g1.members[0], e2 + 1), +1, relaxed=True)
                if gm.members[-1] >= g2.members[k2 - 1] and len(gm.members) >= k1 + k2 - 2:
                    keep = sum(1 for m in gm.members if m <= g2.members[k2 - 1])
                    gm.reason = g2.reason
                    stable[k:k + 2] = [(s1, e2, gm, keep)]
                    merged = True
                    break
        stable.sort(key=lambda x: x[0])
        return label, stable


# ══ Main entry ═══════════════════════════════════════════════════════

def _subsec_model(ex: ExifTimes, flags: np.ndarray, warnings: list[str]):
    n = len(ex)
    frac = np.zeros(n)
    res = np.ones(n)
    has = np.array([bool(s) for s in ex.subsec]) & ex.ok
    if has.any():
        vals = [int(s) / 10 ** len(s) for s, h in zip(ex.subsec, has) if h]
        if len(set(vals)) <= 1:
            warnings.append("Sub-second values are all identical (or all zero); treated as whole seconds.")
            flags[has] |= SUBSEC_INVALID
            return frac, res, np.zeros(n, bool)
        # effective digits: trailing zeros shared by every value of one length are padding
        by_len: dict[int, list[str]] = {}
        for s, h in zip(ex.subsec, has):
            if h:
                by_len.setdefault(len(s), []).append(s)
        eff = {}
        for L, items in by_len.items():
            common = min(len(s) - len(s.rstrip("0")) for s in items)
            eff[L] = max(1, L - common) if len(items) > 1 else L
        for i in np.flatnonzero(has):
            s = ex.subsec[i]
            frac[i] = int(s) / 10 ** len(s)
            res[i] = 10.0 ** -eff[len(s)]
        flags[has] |= HAS_SUBSEC
    return frac, res, has


def _auto_eps(rec, res, valid):
    fine = valid & (res <= 0.01)
    idx = np.flatnonzero(fine)
    if len(idx) >= 12:
        r = rec[idx]
        consec = (np.diff(idx) == 1)
        d2 = np.diff(r, 2)[consec[:-1] & consec[1:]]
        if len(d2) >= 10:
            q20 = float(np.percentile(np.abs(d2), 20))
            sigma = q20 / 0.253 / math.sqrt(6.0)
            floor = max(3 * float(np.median(res[fine])), 5e-4)
            return float(min(max(6 * sigma, floor), 0.05))
    return 0.01


def _auto_T0(rec, res, valid):
    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        return 1.0
    d = np.diff(rec[idx]) / np.diff(idx)
    d = d[d > 0]
    if len(d) == 0:
        return 1.0
    fine = (res[idx[1:]] <= 0.01) & (res[idx[:-1]] <= 0.01)
    fine = fine[np.diff(rec[idx]) / np.diff(idx) > 0]
    if fine.sum() >= 10:
        return float(np.median(d[fine]))
    t = float(np.median(d))
    # integer-second records: average over runs whose step matches the median
    near = d[np.abs(d - t) <= 1.0 + 1e-9]
    return float(near.mean()) if len(near) else t


def _solve_mode(mode, rec, res, valid, ex, masks, T0, eps, dt_min, dt_max, p, lock_tau):
    N = len(rec)
    qa, qb = (0.0, 1.0) if mode == "floor" else (-0.5, 0.5)
    own_lo = np.where(valid, rec + qa * res, -np.inf)
    own_hi = np.where(valid, rec + qb * res, np.inf)
    locked = ~np.isnan(lock_tau[:, 0])
    own_lo[locked] = lock_tau[locked, 0] - lock_tau[locked, 1]
    own_hi[locked] = lock_tau[locked, 0] + lock_tau[locked, 1]
    grow_valid = valid | locked

    coarse = res > 4 * eps
    trim = 20 if p.boundary_trim is None else int(p.boundary_trim)

    # Fit intervals: fine records are widened by the jitter tolerance eps;
    # coarse (e.g. whole-second) records stay strictly half-open. Widening
    # them would let a line that runs along the whole-second grid accept
    # either neighbouring second for every photo, so a jittery run could
    # pass as stable. (eps still widens the final bounds of every photo.)
    tol = np.where(coarse & ~locked, 0.0, eps)
    fit_lo = own_lo - tol
    fit_hi = np.where(coarse & ~locked, own_hi - 1e-9 * np.maximum(res, 1e-3), own_hi + tol)
    solver = _Solver(fit_lo, fit_hi, grow_valid, ex.file_group, ex.file_num,
                     masks["stop_before"], masks["forced_unstable"], masks["protect"], T0, 0.0, p)
    solver.coarse = (coarse & ~locked).tolist()
    label, stable = solver.segment(masks["forced_stable"], trim)

    tau_est = np.full(N, np.nan)
    sig_line = np.full(N, np.nan)
    line_lo = np.full(N, -np.inf)
    line_hi = np.full(N, np.inf)
    slot_local = np.zeros(N, np.int64)
    seg_of = np.full(N, -1, np.int64)
    outlier = np.zeros(N, bool)
    gap_before = np.zeros(N, bool)
    member = np.zeros(N, bool)
    segs: list[Segment] = []
    degenerate = np.zeros(N, bool)
    drop_rec = np.zeros(N, bool)
    far_off = max(20 * eps, 0.1)
    jitter = eps / 6.0                  # eps is a 6-sigma jitter tolerance
    line_var = np.full(N, np.nan)
    jit_of = np.full(N, jitter)

    # The timer's T is the same in every stable segment: the intersection of
    # the T ranges of the long segments pins the line of a segment that by
    # itself saw too few whole-second rollovers. Used for the estimate only;
    # the hard bounds keep each segment's own polygon.
    T_share = None
    if p.share_T:
        ranges = []
        for start, stop, g, keep in stable:
            if keep >= 100:
                tv = [v[1] for v in g.snaps[keep - 1]]
                span = max(1, g.slots[keep - 1] - g.slots[0])
                ranges.append((min(tv) - 2 * eps / span, max(tv) + 2 * eps / span))
        if len(ranges) >= 2:
            t_lo_s, t_hi_s = max(r_[0] for r_ in ranges), min(r_[1] for r_ in ranges)
            if t_lo_s <= t_hi_s:
                T_share = (t_lo_s, t_hi_s)

    for start, stop, g, keep in stable:
        members = np.array(g.members[:keep])
        slots = np.array(g.slots[:keep], dtype=np.int64)
        poly = g.snaps[keep - 1]
        verts = np.array(poly, float)
        verts[:, 0] += g.base
        verts_e = verts
        if T_share is not None:
            clipped = _clip_T([tuple(v) for v in verts], *T_share)
            if len(clipped) >= 3:
                verts_e = np.array(clipped, float)
        center, cov = _poly_moments(verts_e, max(1.0, float(slots[-1]) / 2))
        # slots for every photo in [start, stop]: members known, others interpolated
        idx = np.arange(start, stop + 1)
        sl = np.interp(idx, members, slots).round().astype(np.int64)
        before = idx < members[0]
        sl[before] = slots[0] - (members[0] - idx[before])
        sl[np.searchsorted(idx, members)] = slots
        vb = _bounds_polygon(members, slots, own_lo, own_hi, eps, T0, p.t_rel_bounds)
        vb = verts if vb is None else vb
        vals = vb[:, 0][:, None] + vb[:, 1][:, None] * sl[None, :]
        # Point estimate of the line: the polygon centroid, or -- when the
        # records are fine enough that it is tighter -- a weighted
        # least-squares fit of the record midpoints kept inside the polygon
        # (the polygon only knows the interval edges; least squares uses
        # every record).
        own_w = own_hi[members] - own_lo[members]
        y_mid = 0.5 * (own_lo[members] + own_hi[members])
        jit_seg = jitter
        ls = _constrained_ls(verts_e, slots.astype(float), y_mid, 1.0 / (own_w ** 2 / 12 + jit_seg ** 2))
        if ls is not None and len(members) >= 10:
            # jitter of this run from the residuals: Var = jitter^2 + res^2/12
            (a0, T0_), _ = ls
            resid = y_mid - (a0 + T0_ * slots)
            rv = (1.4826 * np.median(np.abs(resid - np.median(resid)))) ** 2
            jit_seg = float(np.clip(np.sqrt(max(rv - np.median(own_w ** 2) / 12, 0.0)), 1e-6, jitter))
            ls = _constrained_ls(verts_e, slots.astype(float), y_mid, 1.0 / (own_w ** 2 / 12 + jit_seg ** 2))
        jit_of[idx] = jit_seg
        nmid = float(np.mean(slots))
        var_poly = cov[0, 0] + 2 * nmid * cov[0, 1] + nmid * nmid * cov[1, 1]
        if ls is not None:
            (a_ls, T_ls), cov_ls = ls
            var_ls = cov_ls[0, 0] + 2 * nmid * cov_ls[0, 1] + nmid * nmid * cov_ls[1, 1]
            if var_ls < var_poly:
                center, cov = np.array([a_ls, T_ls]), cov_ls
        lin = center[0] + center[1] * sl
        var = cov[0, 0] + 2 * sl * cov[0, 1] + sl * sl * cov[1, 1]
        line_var[idx] = np.maximum(var, 0)
        sid = len(segs)
        tau_est[idx] = lin
        sig_line[idx] = np.sqrt(np.maximum(var, 0) + eps * eps / 3)
        line_lo[idx] = vals.min(axis=0) - eps
        line_hi[idx] = vals.max(axis=0) + eps
        slot_local[idx] = sl
        seg_of[idx] = sid
        mem = np.zeros(len(idx), bool)
        mem[members - start] = True
        member[idx] = mem
        out_idx = [o for o in g.outliers if start <= o <= stop and o not in set(members.tolist())]
        outlier[out_idx] = True
        # A photo far off the line (at any nearby slot) is not a slightly
        # late shot: its record is not trusted at all.
        for o in out_idx:
            if not np.isfinite(own_lo[o]):
                continue
            so = sl[o - start]
            dev = np.inf
            for n_ in (so - 1, so, so + 1):
                v = verts[:, 0] + verts[:, 1] * n_
                dev = min(dev, max(0.0, own_lo[o] - (v.max() + eps), (v.min() - eps) - own_hi[o]))
            if dev > far_off:
                drop_rec[o] = True
        gaps = np.flatnonzero(np.diff(sl) > 1) + 1
        gap_before[idx[gaps]] = True
        a_rng = np.ptp(verts[:, 0] + verts[:, 1] * slots[0])
        seg_res = float(np.median(res[members])) if len(members) else 1.0
        if a_rng > 0.25 * seg_res and seg_res >= 0.5:
            degenerate[idx] = True
        segs.append(Segment(start=int(start), stop=int(stop), kind="stable", count=int(len(idx)),
                            T=float(center[1]),
                            T_lo=float(verts[:, 1].min()) - 2 * eps / max(1, int(slots[-1] - slots[0])),
                            T_hi=float(verts[:, 1].max()) + 2 * eps / max(1, int(slots[-1] - slots[0])),
                            a=float(center[0]), n_missed=int((np.diff(sl) - 1).clip(0).sum()),
                            n_outliers=int(len(out_idx)), poly=verts, slot0=int(start)))

    # ---- chain propagation over the whole sequence ----
    lo = own_lo.copy()
    hi = own_hi.copy()
    in_line = seg_of >= 0
    # Phase-degenerate segments (whole-second records that all fall in the
    # same part of the second) pin the line only loosely; a corrupted record
    # could then shift it without any conflict, so their line is used for the
    # estimate but not as hard bounds.
    # A record narrower than the line band (fine sub-seconds) keeps only its
    # own interval: it is always valid, while cutting it with the line band
    # only matters when the photo barely fits -- typically an unstable photo
    # absorbed at a segment boundary.
    tight = in_line & member & ~outlier & ~degenerate & ((own_hi - own_lo) > (line_hi - line_lo))
    lo[tight] = np.maximum(lo[tight], line_lo[tight])
    hi[tight] = np.minimum(hi[tight], line_hi[tight])
    # Photos that did not fit the line keep their own record in the chain:
    # the chain decides whether the record itself is corrupt (a delayed shot
    # has a valid record that is simply off the line).
    loose = drop_rec & ~locked
    lo[loose], hi[loose] = -np.inf, np.inf

    dmin = np.full(max(N - 1, 0), dt_min)
    dmax = np.full(max(N - 1, 0), dt_max)
    same_seg = np.zeros(max(N - 1, 0), bool)
    # slots spanned between the trusted members enclosing each step
    trusted = np.flatnonzero(member & ~outlier & (seg_of >= 0))
    span_slots = np.ones(max(N - 1, 0), np.int64)
    for a_, b_ in zip(trusted[:-1], trusted[1:]):
        if b_ - a_ > 1 and seg_of[a_] == seg_of[b_]:
            span_slots[a_:b_] = slot_local[b_] - slot_local[a_] - (b_ - a_ - 1)
    pause = max(10 * dt_max, 60.0)
    for i in range(N - 1):
        j = i + 1
        if seg_of[i] >= 0 and seg_of[i] == seg_of[j]:
            k = max(1, int(slot_local[j] - slot_local[i]))
            same_seg[i] = True
        else:
            k = solver.gap_min(i, j)
        if k > 1:
            gap_before[j] = True
        dmin[i], dmax[i] = k * dt_min, k * dt_max
        if k > 1 and not same_seg[i]:
            dmax[i] = np.inf        # a file-number gap is a lower bound only: misses may add slots
        if same_seg[i] and not (member[i] and member[j] and not outlier[i] and not outlier[j]):
            # a passenger / outlier's slot is only interpolated: allow any
            # split of the slots between the trusted members around it
            dmin[i], dmax[i] = dt_min, max(k, span_slots[i]) * dt_max
        if not same_seg[i] and (masks["stop_before"][j] or (
                np.isfinite(own_lo[j]) and np.isfinite(own_hi[i]) and own_lo[j] - own_hi[i] > pause)):
            dmax[i] = np.inf        # a pause (or a manual break that may hide one)
            gap_before[j] = True

    protect = masks["protect"] | locked
    auto_out = np.zeros(N, bool)
    # Records lying on the extrapolated grid of a nearby stable segment are
    # more likely valid: used to break ties between "which record is wrong".
    on_grid = np.zeros(N, bool)
    with np.errstate(invalid="ignore"):
        fit_mid = 0.5 * (own_lo + own_hi)
    for sg in segs:
        a_c = float(np.mean(sg.poly[:, 0]))
        T_c = float(np.mean(sg.poly[:, 1]))
        lo_i, hi_i = max(0, sg.start - 30), min(N, sg.stop + 31)
        for k in range(lo_i, hi_i):
            if not np.isfinite(own_lo[k]):
                continue
            n_ = round((fit_mid[k] - a_c) / T_c)
            v = sg.poly[:, 0] + sg.poly[:, 1] * n_
            if own_lo[k] <= v.max() + eps and own_hi[k] >= v.min() - eps:
                on_grid[k] = True
    lo, hi = _propagate(lo, hi, dmin, dmax)
    for _ in range(400):
        bad = np.flatnonzero(lo > hi + 1e-9)
        if len(bad) == 0:
            break
        i0 = int(bad[0])
        # Two explanations are tried near the first conflict, alone and in
        # small combinations, each judged by the conflicts left in a local
        # window: a missed shot (no upper limit on one interval) or a
        # corrupted record (drop that photo's own record). The smallest set
        # that clears the window wins; one gap beats one dropped record
        # (misses are common), but within mixed sets fewer gaps win.
        w0, w1 = max(0, i0 - 40), min(N, i0 + 41)
        base_lo, base_hi = _chain_inputs(own_lo, own_hi, tight, line_lo, line_hi, loose, auto_out)
        wl, wh = base_lo[w0:w1], base_hi[w0:w1]
        wdn, wdx = dmin[w0:w1 - 1], dmax[w0:w1 - 1]
        # success is judged near this conflict only (others are handled later)
        c0, c1 = max(0, i0 - 12 - w0), min(w1, i0 + 13) - w0

        def conflicts(actions):
            tl, th, tdx = wl.copy(), wh.copy(), wdx
            if any(kind == "gap" for kind, _ in actions):
                tdx = wdx.copy()
            for kind, k in actions:
                if kind == "gap":
                    tdx[k - w0] = np.inf
                else:
                    tl[k - w0], th[k - w0] = -np.inf, np.inf
            tl, th = _propagate(tl, th, wdn, tdx)
            return int((tl[c0:c1] > th[c0:c1] + 1e-9).sum())

        def actions_within(r):
            acts = [("gap", k) for k in range(max(w0, i0 - r), min(w1 - 1, i0 + r))
                    if not same_seg[k] and np.isfinite(dmax[k])]
            acts += [("out", k) for k in range(max(w0, i0 - r), min(w1, i0 + r + 1))
                     if np.isfinite(own_lo[k]) and not protect[k] and not auto_out[k] and not loose[k]]
            return acts

        def rank(combo):
            n_gap = sum(1 for kind, _ in combo if kind == "gap")
            n_out = len(combo) - n_gap
            n_grid = sum(1 for kind, k in combo if kind == "out" and on_grid[k])
            return (len(combo), n_gap if n_out else 0, n_out, n_grid, sum(abs(k - i0) for _, k in combo))

        chosen = None
        best_single, best_single_score = None, (conflicts(()), ())
        for size, radius in ((1, 12), (2, 8), (3, 5)):
            found = []
            for combo in itertools.combinations(actions_within(radius), size):
                c = conflicts(combo)
                if c == 0:
                    found.append(combo)
                elif size == 1 and (c, rank(combo)) < best_single_score:
                    best_single, best_single_score = combo, (c, rank(combo))
            if found:
                chosen = min(found, key=rank)
                if size == 1 and chosen[0][0] == "out":
                    # Several single records each explain the conflict (e.g. two
                    # equal whole-second records): which one is wrong cannot be
                    # told, so drop them all -- less precise, but honest.
                    ties = [c for c in found if rank(c)[:3] == rank(chosen)[:3]]
                    if len(ties) <= 4:
                        chosen = tuple(c[0] for c in ties)
                break
        if chosen is None:
            chosen = best_single
        if chosen is None:
            break
        for kind, k in chosen:
            if kind == "gap":
                dmax[k] = np.inf
                gap_before[k + 1] = True
            else:
                auto_out[k] = True
        lo, hi = _chain_inputs(own_lo, own_hi, tight, line_lo, line_hi, loose, auto_out)
        lo, hi = _propagate(lo, hi, dmin, dmax)
    # dt_max only holds when no shot was missed in between. Wherever the two
    # records allow more than dt_max, a missed shot cannot be ruled out, so
    # the hard bounds must not use dt_max there (dt_min always holds). Done
    # after the outlier search, which needs dt_max to spot corrupted
    # records; opening a gap only loosens the chain.
    opened = False
    for i in range(N - 1):
        j = i + 1
        if same_seg[i] or not np.isfinite(dmax[i]) or auto_out[i] or auto_out[j] or loose[i] or loose[j]:
            continue
        if not (np.isfinite(own_lo[j]) and np.isfinite(own_hi[i])) or dmax[i] > dt_max * 1.0000001:
            continue
        d_lo, d_hi = own_lo[j] - own_hi[i], own_hi[j] - own_lo[i]
        if d_hi > dt_max:
            dmax[i] = np.inf
            if d_lo > dt_max:       # flag only a gap the records prove, not one they merely allow
                gap_before[j] = True
            opened = True
    if opened:
        lo, hi = _chain_inputs(own_lo, own_hi, tight, line_lo, line_hi, loose, auto_out)
        lo, hi = _propagate(lo, hi, dmin, dmax)
    # A dropped record may hide a missed shot on either side of it.
    relax = np.zeros(max(N - 1, 0), bool)
    relax |= auto_out[:-1] | auto_out[1:] | loose[:-1] | loose[1:]
    relax &= ~same_seg
    if relax.any():
        dmax[relax] = np.inf
        lo, hi = _chain_inputs(own_lo, own_hi, tight, line_lo, line_hi, loose, auto_out)
        lo, hi = _propagate(lo, hi, dmin, dmax)
    still = lo > hi + 1e-9
    if still.any():
        mid = 0.5 * (lo[still] + hi[still])
        lo[still], hi[still] = mid, mid
    outlier |= auto_out | still

    # ---- estimates ----
    mid = 0.5 * (lo + hi)
    both = np.isfinite(lo) & np.isfinite(hi)
    est = np.where(both, mid, np.where(np.isfinite(lo), lo, hi))
    use_line = in_line & np.isfinite(tau_est)
    est[use_line] = np.clip(tau_est[use_line], lo[use_line], hi[use_line])
    sigma = np.where(both, (hi - lo) / SQRT12, np.inf)
    sigma[use_line] = np.minimum(sig_line[use_line], sigma[use_line])
    # Members of a stable run: combine the line (plus jitter) with the photo's
    # own record by inverse variance -- a fine record carries the photo's
    # actual jitter, a whole-second record adds little to the line.
    comb = use_line & member & ~outlier & np.isfinite(own_lo) & np.isfinite(own_hi) & ~locked
    if comb.any():
        w_r = 12.0 / np.maximum(own_hi[comb] - own_lo[comb], 1e-12) ** 2
        w_l = 1.0 / (line_var[comb] + jit_of[comb] ** 2)
        e = (w_r * 0.5 * (own_lo[comb] + own_hi[comb]) + w_l * tau_est[comb]) / (w_r + w_l)
        est[comb] = np.clip(e, lo[comb], hi[comb])
        sigma[comb] = np.minimum(1.0 / np.sqrt(w_r + w_l), sigma[comb])
    est[locked] = lock_tau[locked, 0]
    sigma[locked] = np.minimum(lock_tau[locked, 1] / math.sqrt(3), sigma[locked])
    # Photos without a usable record outside a stable line: the midpoint of
    # their bounds can be far off (e.g. next to a pause, where the bounds are
    # wide), so step one interval from the neighbours instead.
    norec = (~np.isfinite(own_lo) | auto_out | loose) & ~use_line & ~locked
    if norec.any():
        fwd = np.full(N, np.nan)
        bwd = np.full(N, np.nan)
        for k in range(1, N):
            if norec[k]:
                prev = est[k - 1] if not norec[k - 1] else fwd[k - 1]
                fwd[k] = prev + T0 if np.isfinite(prev) else np.nan
        for k in range(N - 2, -1, -1):
            if norec[k]:
                nxt = est[k + 1] if not norec[k + 1] else bwd[k + 1]
                bwd[k] = nxt - T0 if np.isfinite(nxt) else np.nan
        with np.errstate(invalid="ignore"):
            near = np.abs(fwd - bwd) <= 2 * T0
            # across a pause, take the side nearer the photo's own (untrusted)
            # record, else the previous photo's side
            mid_rec = np.where(np.isfinite(rec), rec + 0.5 * res, np.nan)
            pick_b = np.isfinite(mid_rec) & (np.abs(bwd - mid_rec) < np.abs(fwd - mid_rec))
            far = np.where(pick_b, bwd, fwd)
            guess = np.where(np.isfinite(fwd) & np.isfinite(bwd), np.where(near, 0.5 * (fwd + bwd), far),
                             np.where(np.isfinite(fwd), fwd, bwd))
        ok = norec & np.isfinite(guess)
        est[ok] = np.clip(guess[ok], lo[ok], hi[ok])

    # Model selection (floor vs round): a wrong quantization model mostly
    # shows up as photos no stable line explains, so count those first.
    unst = label == 0
    score = (int((unst | outlier).sum()), int(outlier.sum()), len(segs))
    return {
        "mode": mode, "label": label, "segs": segs, "seg_of": seg_of, "slot_local": slot_local,
        "tau_est": est, "tau_lo": lo, "tau_hi": hi, "tau_sigma": sigma, "line": tau_est,
        "outlier": outlier, "gap_before": gap_before, "degenerate": degenerate, "score": score,
        "unresolved": int(still.sum()),
    }


def _chain_inputs(own_lo, own_hi, tight, line_lo, line_hi, loose, auto_out):
    lo, hi = own_lo.copy(), own_hi.copy()
    lo[tight] = np.maximum(lo[tight], line_lo[tight])
    hi[tight] = np.minimum(hi[tight], line_hi[tight])
    gone = loose | auto_out
    lo[gone], hi[gone] = -np.inf, np.inf
    return lo, hi


def _propagate(lo, hi, dmin, dmax):
    """Tightest bounds on a chain with dmin <= x[i+1]-x[i] <= dmax: one
    forward and one backward sweep reach the fixed point on a path graph."""
    lo_l, hi_l = lo.tolist(), hi.tolist()
    dn, dx = dmin.tolist(), dmax.tolist()
    n = len(lo_l)
    for i in range(1, n):
        v = lo_l[i - 1] + dn[i - 1]
        if v > lo_l[i]:
            lo_l[i] = v
        v = hi_l[i - 1] + dx[i - 1]
        if v < hi_l[i]:
            hi_l[i] = v
    for i in range(n - 2, -1, -1):
        v = lo_l[i + 1] - dx[i]
        if v > lo_l[i]:
            lo_l[i] = v
        v = hi_l[i + 1] - dn[i]
        if v < hi_l[i]:
            hi_l[i] = v
    return np.array(lo_l), np.array(hi_l)


def _name_index(names: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i, n in enumerate(names):
        out.setdefault(n, i)
        out.setdefault(n.lower(), i)
    return out


def _clock_fit(refs, tau_est, tau_sigma, warnings):
    """refs: list of (photo index, true time rel. origin, sigma)."""
    if not refs:
        return {"c0": 0.0, "c1": 1.0, "cov": np.zeros((2, 2)), "n": 0, "residuals": [], "corrected": False}
    x = np.array([tau_est[k] for k, _, _ in refs])
    y = np.array([t for _, t, _ in refs])
    sx = np.array([tau_sigma[k] if np.isfinite(tau_sigma[k]) else 1.0 for k, _, _ in refs])
    sr = np.array([s for _, _, s in refs])
    var = np.maximum(sr ** 2 + sx ** 2, 1e-12)
    if len(refs) == 1 or np.ptp(x) < 1e-6:
        w = 1 / var
        c0 = float(np.sum(w * (y - x)) / w.sum())
        cov = np.array([[1 / w.sum(), 0.0], [0.0, 0.0]])
        c1 = 1.0
        if len(refs) > 1:
            warnings.append("Reference points are at the same time; only the offset is corrected.")
    else:
        A = np.vstack([np.ones_like(x), x]).T
        W = np.diag(1 / var)
        cov = np.linalg.inv(A.T @ W @ A)
        c0, c1 = (cov @ A.T @ W @ y).tolist()
        dof = len(refs) - 2
        if dof > 0:
            chi2 = float(((y - (c0 + c1 * x)) ** 2 / var).sum() / dof)
            cov = cov * max(1.0, chi2)
    resid = (y - (c0 + c1 * x)).tolist()
    return {"c0": float(c0), "c1": float(c1), "cov": cov, "n": len(refs), "residuals": resid, "corrected": True}


def refine(ex: ExifTimes, params: RefineParams | None = None, edits: ManualEdits | None = None,
           time_base: str | None = None) -> RefineResult:
    """Estimate precise capture times. Outputs follow the input file order."""
    p = params or RefineParams()
    m = edits or ManualEdits()
    warnings: list[str] = []
    N = len(ex)
    flags = np.zeros(N, np.int32)
    default_tz = parse_tz(p.default_tz)
    if default_tz is None:
        default_tz = 0
        warnings.append(f"Default time zone {p.default_tz!r} not understood; using +00:00.")
    tz = np.where(ex.tz_min == TZ_UNKNOWN, default_tz, ex.tz_min).astype(np.int64)

    valid = ex.ok.copy()
    flags[~valid] |= NO_EXIF
    frac, res, _ = _subsec_model(ex, flags, warnings)

    names = ex.names
    name_idx = _name_index(names)

    def idx_of(name):
        if name is None:
            return None
        return name_idx.get(name, name_idx.get(str(name).lower()))

    manual_out = np.zeros(N, bool)
    for nm in m.outliers:
        k = idx_of(nm)
        if k is not None:
            manual_out[k] = True
    protect = np.zeros(N, bool)
    for nm in m.not_outliers:
        k = idx_of(nm)
        if k is not None:
            protect[k] = True
    stop_before = np.zeros(N, bool)
    for nm in m.breaks_before:
        k = idx_of(nm)
        if k is not None:
            stop_before[k] = True
            flags[k] |= MANUAL_BREAK
    forced_unstable = np.zeros(N, bool)
    forced_stable: list[tuple[int, int]] = []
    for first, last, kind in m.force_kind:
        a, b = idx_of(first), idx_of(last)
        if a is None or b is None:
            continue
        a, b = min(a, b), max(a, b)
        if kind == "unstable":
            forced_unstable[a:b + 1] = True
        else:
            forced_stable.append((a, b))
            stop_before[a] = True
            if b + 1 < N:
                stop_before[b + 1] = True
    valid_fit = valid & ~manual_out
    flags[manual_out] |= OUTLIER_MANUAL

    if not valid.any():
        warnings.append("No photo has a readable EXIF date taken.")
        return _empty_result(ex, flags, warnings)

    sec_utc = ex.sec_local.astype(np.int64) - tz * 60
    first_valid = int(np.flatnonzero(valid)[0])
    origin = int(sec_utc[first_valid])
    rec = np.where(valid, (sec_utc - origin).astype(float) + frac, np.nan)
    d = np.diff(rec[valid])
    if len(d) and (d < -1.0).mean() > 0.01:
        warnings.append("Records are not in time order for some photos; check the file order.")

    T0 = float(p.nominal_dt) if p.nominal_dt else _auto_T0(rec, res, valid_fit)
    eps = float(p.eps) if p.eps else _auto_eps(rec, res, valid_fit)
    dt_min = float(p.dt_min) if p.dt_min else 0.5 * T0
    dt_max = float(p.dt_max) if p.dt_max else 1.5 * T0
    if dt_max <= dt_min:
        warnings.append("dt_max <= dt_min; using 0.5*T and 1.5*T.")
        dt_min, dt_max = 0.5 * T0, 1.5 * T0

    masks = {"stop_before": stop_before, "forced_unstable": forced_unstable,
             "forced_stable": forced_stable, "protect": protect}

    mixed = valid_fit.any() and len(np.unique(res[valid_fit])) > 1
    if p.quant_mode in ("floor", "round"):
        modes = [p.quant_mode]
    else:
        modes = ["floor", "round"] if mixed else ["floor"]

    locks: list[tuple[int, int, float, float]] = []     # (index, abs int, abs frac, delta)
    for nm, (text, delta) in m.locks.items():
        k = idx_of(nm)
        parsed = parse_abs_time(str(text), int(tz[k]) if k is not None else default_tz)
        if k is None or parsed is None:
            continue
        locks.append((k, parsed[0], parsed[1], float(delta or 0.0005)))
    refs: list[tuple[int, float, float]] = []
    for r in m.ref_points:
        k = idx_of(r.get("file"))
        parsed = parse_abs_time(str(r.get("time", "")), int(tz[k]) if k is not None else default_tz)
        if k is None or parsed is None:
            warnings.append(f"Reference point {r!r} ignored (unknown file or time).")
            continue
        refs.append((k, float(parsed[0] - origin) + parsed[1], float(r.get("sigma") or 0.0)))
        flags[k] |= REF_POINT

    def run(lock_tau):
        best = None
        for mode in modes:
            sol = _solve_mode(mode, rec, res, valid_fit, ex, masks, T0, eps, dt_min, dt_max, p, lock_tau)
            if best is None or sol["score"] < best["score"]:
                best = sol
        return best

    lock_tau = np.full((N, 2), np.nan)
    sol = run(lock_tau)
    clock = _clock_fit(refs, sol["tau_est"], sol["tau_sigma"], warnings)
    if locks:
        for k, ai, af, delta in locks:
            y = float(ai - origin) + af
            lock_tau[k] = ((y - clock["c0"]) / clock["c1"], delta / clock["c1"])
            flags[k] |= MANUAL_LOCK
        sol = run(lock_tau)
        clock = _clock_fit(refs, sol["tau_est"], sol["tau_sigma"], warnings)
    if len(modes) > 1:
        warnings.append(f"Quantization model chosen automatically: {sol['mode']}.")
    if sol["unresolved"]:
        warnings.append(f"{sol['unresolved']} photo(s) have contradictory records that could not be "
                        "resolved; check dt_min / dt_max.")

    # ---- flags / segment ids ----
    label = sol["label"]
    flags[label == 1] |= STABLE
    flags[label == 0] |= UNSTABLE
    flags[sol["gap_before"]] |= GAP_BEFORE
    flags[sol["outlier"] & ~manual_out] |= OUTLIER_AUTO
    flags[sol["degenerate"]] |= PHASE_DEGENERATE

    c0, c1, cov = clock["c0"], clock["c1"], clock["cov"]
    tau_est, tau_lo, tau_hi, tau_sig = sol["tau_est"], sol["tau_lo"], sol["tau_hi"], sol["tau_sigma"]
    t_true = c0 + c1 * tau_est

    tb = parse_abs_time(time_base, default_tz) if time_base else None
    if time_base and tb is None:
        warnings.append(f"time_base {time_base!r} not understood; using a photo of this camera as zero.")
    zk = idx_of(m.zero_file) if m.zero_file else None
    if zk is None or not np.isfinite(t_true[zk]):
        zk = first_valid
    if tb is not None:
        zero_rel = float(tb[0] - origin) + tb[1]
        dtau = tau_est
        clock_var = cov[0, 0] + 2 * tau_est * cov[0, 1] + tau_est ** 2 * cov[1, 1]
    else:
        zero_rel = float(t_true[zk])
        dtau = tau_est - tau_est[zk]
        clock_var = dtau ** 2 * cov[1, 1]

    t_est = t_true - zero_rel
    t_lo = c0 + c1 * tau_lo - zero_rel
    t_hi = c0 + c1 * tau_hi - zero_rel
    t_sigma = np.sqrt((c1 * tau_sig) ** 2 + np.maximum(clock_var, 0))
    for k, ai, af, _ in locks:
        t_est[k] = float(ai - origin) + af - zero_rel
    t_rec = c0 + c1 * rec - zero_rel

    # ---- segments in output units, unstable runs, global slots ----
    seg_id = np.full(N, -1, np.int32)
    segments: list[Segment] = []
    stable_by_start = {s.start: s for s in sol["segs"]}
    i = 0
    while i < N:
        if i in stable_by_start:
            s = stable_by_start[i]
            j = s.stop
        else:
            j = i
            while j + 1 < N and j + 1 not in stable_by_start:
                j += 1
            s = Segment(start=i, stop=j, kind="unstable", count=j - i + 1)
            s.n_missed = int(sol["gap_before"][i + 1:j + 1].sum())
            s.n_outliers = int(sol["outlier"][i:j + 1].sum())
            seg = t_est[i:j + 1]
            fin = np.isfinite(seg)
            if fin.sum() >= 2:
                s.T = float((seg[fin][-1] - seg[fin][0]) / max(1, fin.sum() - 1))
        if s.kind == "stable":
            s.T, s.T_lo, s.T_hi = s.T * c1, s.T_lo * c1, s.T_hi * c1
        seg_id[s.start:s.stop + 1] = len(segments)
        sig = t_sigma[s.start:s.stop + 1]
        sig = sig[np.isfinite(sig)]
        s.max_sigma = float(sig.max()) if len(sig) else float("nan")
        segments.append(s)
        i = j + 1

    def steps(dt):
        with np.errstate(invalid="ignore"):
            k = np.round(dt / (T0 * c1))
        return np.where(np.isfinite(k), np.maximum(k, 1), 1).astype(np.int64)

    slot = np.zeros(N, np.int64)
    ref_line = np.full(N, np.nan)
    last_slot = None
    for s in segments:
        rng = np.arange(s.start, s.stop + 1)
        te = t_est[rng]
        if s.kind == "stable":
            sl = sol["slot_local"][rng]
            ref_line[rng] = c0 + c1 * sol["line"][rng] - zero_rel
        else:
            fin = np.flatnonzero(np.isfinite(te))
            if len(fin) >= 2:
                ref_line[rng] = np.interp(rng, rng[[fin[0], fin[-1]]], te[[fin[0], fin[-1]]])
            sl = _unstable_slots(te, T0 * c1)
        off = 0 if last_slot is None else last_slot + int(steps(np.array([t_est[s.start] - t_est[s.start - 1]]))[0])
        slot[rng] = sl - sl[0] + off
        last_slot = int(slot[s.stop])
    dt_est = np.diff(t_est)

    zero_tz = int(tz[zk])
    t_zero_abs = format_abs_time(origin, zero_rel, zero_tz)
    t0_abs = format_abs_time(origin, zero_rel + float(t_est[first_valid]), zero_tz)
    if not clock["corrected"]:
        warnings.append("No reference points: absolute times are the camera clock.")

    return RefineResult(
        names=list(names), t_est=t_est, t_lo=t_lo, t_hi=t_hi, t_sigma=t_sigma, dt_est=dt_est,
        seg_id=seg_id, slot=slot, flags=flags, t_rec=t_rec, ref_line=ref_line,
        tau_est=tau_est, tau_lo=tau_lo, tau_hi=tau_hi, tau_sigma=tau_sig, rec=rec, res=res,
        origin_epoch=origin, zero_rel=zero_rel, tz_min=zero_tz, t_zero_abs=t_zero_abs, t0_abs=t0_abs,
        segments=segments, clock={k: v for k, v in clock.items() if k != "cov"} | {
            "sigma_c0": float(math.sqrt(max(cov[0, 0], 0))), "sigma_c1": float(math.sqrt(max(cov[1, 1], 0)))},
        quant_mode_used=sol["mode"], T0=T0, eps=eps, dt_min=dt_min, dt_max=dt_max, warnings=warnings,
    )


def _unstable_slots(te: np.ndarray, T: float) -> np.ndarray:
    """Slots of the photos of an unstable run (times te, interval T).

    The timestamps jitter there (e.g. steps of 3 s then 1 s for a 2 s
    timer: one photo stamped late): rounding every step on its own counts a
    missed shot at each long step. Instead, every time is first pulled down
    to the lower envelope of the next photos minus whole intervals (a late
    stamp is undone, a real gap stays), then rounded against one common
    phase of the run (the mean phase), so only a gap that stays adds
    slots. Slots always increase by at least 1."""
    n = len(te)
    out = np.zeros(n, np.int64)
    fin = np.flatnonzero(np.isfinite(te))
    if n < 2 or len(fin) == 0 or not (T > 0):
        return np.arange(n, dtype=np.int64)
    rel = te - te[fin[0]]
    # a late timestamp (write delay) is bounded by the next photos, which
    # cannot be earlier than one interval each: lower envelope over 3 ahead
    env = rel.copy()
    for d in range(1, 4):
        nxt = np.full(n, np.nan)
        nxt[:n - d] = rel[d:] - d * T
        env = np.fmin(env, nxt)
    rel = np.where(np.isfinite(rel), env, np.nan)
    ang = 2 * np.pi * np.mod(rel[fin], T) / T
    phase = float(np.angle(np.mean(np.exp(1j * ang)))) * T / (2 * np.pi)
    k = np.round((rel - phase) / T)
    prev = None
    for i in range(n):
        if not np.isfinite(k[i]):
            out[i] = 0 if prev is None else prev + 1
        else:
            out[i] = int(k[i]) if prev is None else max(int(k[i]), prev + 1)
        prev = out[i]
    return out - out[0]


def _empty_result(ex: ExifTimes, flags, warnings) -> RefineResult:
    N = len(ex)
    nan = np.full(N, np.nan)
    return RefineResult(
        names=list(ex.names), t_est=nan.copy(), t_lo=nan.copy(), t_hi=nan.copy(), t_sigma=nan.copy(),
        dt_est=np.full(max(N - 1, 0), np.nan), seg_id=np.full(N, -1, np.int32), slot=np.zeros(N, np.int64),
        flags=flags, t_rec=nan.copy(), ref_line=nan.copy(), tau_est=nan.copy(), tau_lo=nan.copy(),
        tau_hi=nan.copy(), tau_sigma=nan.copy(), rec=nan.copy(), res=np.ones(N), origin_epoch=0,
        zero_rel=0.0, tz_min=0, t_zero_abs="", t0_abs="", segments=[], clock={"corrected": False},
        quant_mode_used="", T0=float("nan"), eps=float("nan"), dt_min=float("nan"), dt_max=float("nan"),
        warnings=warnings,
    )


# ══ Reporting / export ═══════════════════════════════════════════════

def segment_table(result: RefineResult) -> list[dict]:
    rows = []
    for k, s in enumerate(result.segments):
        rows.append({
            "seg": k, "kind": s.kind, "first": s.start, "last": s.stop, "count": s.count,
            "T": s.T, "T_lo": s.T_lo, "T_hi": s.T_hi, "max_sigma": s.max_sigma,
            "missed": s.n_missed, "outliers": s.n_outliers,
        })
    return rows


def result_arrays(result: RefineResult) -> dict[str, np.ndarray]:
    return {
        "t_est": result.t_est, "t_lo": result.t_lo, "t_hi": result.t_hi, "t_sigma": result.t_sigma,
        "dt_est": result.dt_est, "seg_id": result.seg_id, "slot": result.slot, "flags": result.flags,
    }


def export_npz(result: RefineResult, path: str) -> None:
    np.savez(
        path, **result_arrays(result),
        t_rec=result.t_rec, names=np.array(result.names),
        t_zero_abs=np.array(result.t_zero_abs), t0_abs=np.array(result.t0_abs),
        t_abs=np.array(result.abs_time_strings()),
        segments=np.array([[r["first"], r["last"], r["kind"] == "stable", r["T"], r["T_lo"], r["T_hi"]]
                           for r in segment_table(result)], dtype=float).reshape(-1, 6),
    )


def _table_rows(result: RefineResult):
    header = ["index", "file", "abs_time_est", "abs_time_record", "t_est", "t_lo", "t_hi", "t_sigma",
              "dt_est", "seg_id", "slot", "flags", "flag_text"]
    abs_est = result.abs_time_strings()
    abs_rec = result.abs_time_strings(result.t_rec)
    rows = []
    for i, name in enumerate(result.names):
        rows.append([
            i, name, abs_est[i], abs_rec[i], float(result.t_est[i]), float(result.t_lo[i]),
            float(result.t_hi[i]), float(result.t_sigma[i]),
            float(result.dt_est[i - 1]) if i > 0 else float("nan"),
            int(result.seg_id[i]), int(result.slot[i]), int(result.flags[i]), flags_to_text(result.flags[i]),
        ])
    return header, rows


def export_csv(result: RefineResult, path: str) -> None:
    import csv
    header, rows = _table_rows(result)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if isinstance(v, float) and not np.isfinite(v) else
                        (f"{v:.6f}" if isinstance(v, float) else v) for v in r])


def export_xlsx(result: RefineResult, path: str) -> None:
    from openpyxl import Workbook
    header, rows = _table_rows(result)
    wb = Workbook()
    ws = wb.active
    ws.title = "photos"
    ws.append(header)
    for r in rows:
        ws.append([None if isinstance(v, float) and not np.isfinite(v) else v for v in r])
    ws2 = wb.create_sheet("segments")
    seg_rows = segment_table(result)
    if seg_rows:
        ws2.append(list(seg_rows[0].keys()))
        for r in seg_rows:
            ws2.append([None if isinstance(v, float) and not np.isfinite(v) else v for v in r.values()])
    ws3 = wb.create_sheet("info")
    for k, v in (("t_zero_abs", result.t_zero_abs), ("t0_abs", result.t0_abs),
                 ("quant_mode", result.quant_mode_used), ("T0", result.T0), ("eps", result.eps),
                 ("dt_min", result.dt_min), ("dt_max", result.dt_max),
                 ("clock", str(result.clock)), ("warnings", "\n".join(result.warnings))):
        ws3.append([k, v])
    wb.save(path)
