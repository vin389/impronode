"""Synthetic interval-shot photo sequences for testing photo_time_engine.

The camera's timer and EXIF clock share one oscillator, so the sequence is
generated in camera-clock seconds c_i; the true (reference) time is
t_i = (c_i - offset) / (1 + drift). Records are the camera clock quantized to
whole seconds or k sub-second digits.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass

import numpy as np

from node_editor.photo_time_engine import ExifTimes


@dataclass
class Synth:
    ex: ExifTimes
    cam: np.ndarray          # camera-clock capture time, seconds after the base reading
    true: np.ndarray         # true time, seconds after the true base instant
    base_local: int          # naive epoch of the camera wall clock at cam == 0
    tz_min: int
    true_base_utc: int       # UTC epoch of true == 0
    outliers: np.ndarray     # indices whose record was corrupted
    missed_before: np.ndarray  # indices preceded by a missed (not taken) shot
    kind: np.ndarray         # 1 stable / 0 unstable, per photo

    def tau_true(self, origin_epoch: int) -> np.ndarray:
        """Camera-clock capture time in the engine's tau frame (UTC, rel. origin)."""
        return float(self.base_local - self.tz_min * 60 - origin_epoch) + self.cam

    def true_rel(self, origin_epoch: int) -> np.ndarray:
        return float(self.true_base_utc - origin_epoch) + self.true


def make_sequence(plan, *, seed=0, digits=0, digit_mix=None, quant="floor",
                  offset=0.0, drift=0.0, n_outliers=0, n_deleted=0,
                  base=(2016, 3, 1, 8, 0, 0), tz="+08:00", true_base=(2024, 5, 1, 9, 30, 0)) -> Synth:
    """plan: list of
        ("stable", n, T, jitter_sd, miss_prob)
        ("unstable", n, dt_lo, dt_hi)
        ("pause", seconds)
    digits: sub-second digits for every photo (0 = whole seconds), or
    digit_mix: list of (digits, probability) drawn per photo.
    """
    rng = np.random.default_rng(seed)
    cam, kind, missed = [], [], []
    t = 0.0
    pending_gap = False
    for item in plan:
        if item[0] == "pause":
            t += item[1]
            pending_gap = True
            continue
        if item[0] == "stable":
            _, n, T, jit, miss = item
            phase0 = t
            k = 0
            taken = 0
            while taken < n:
                if taken > 0 and rng.random() < miss:
                    k += 1
                    pending_gap = True
                    continue
                cam.append(phase0 + k * T + rng.normal(0, jit) if jit else phase0 + k * T)
                kind.append(1)
                missed.append(pending_gap)
                pending_gap = False
                k += 1
                taken += 1
            t = phase0 + k * T
        else:
            _, n, lo, hi = item
            for _ in range(n):
                cam.append(t)
                kind.append(0)
                missed.append(pending_gap)
                pending_gap = False
                t += rng.uniform(lo, hi)
    cam = np.array(cam)
    kind = np.array(kind)
    missed = np.array(missed)
    N = len(cam)

    # file numbering counts every taken photo; then delete a few files
    group, nums = [], []
    for i in range(N):
        num = 1 + i
        group.append(1 + (num - 1) // 9999)
        nums.append(1 + (num - 1) % 9999)
    keep = np.ones(N, bool)
    if n_deleted:
        keep[rng.choice(np.arange(5, N - 5), n_deleted, replace=False)] = False

    if digit_mix is None:
        dig = np.full(N, digits)
    else:
        choices, probs = zip(*digit_mix)
        dig = rng.choice(np.array(choices), size=N, p=np.array(probs) / np.sum(probs))

    rec_cam = cam.copy()
    out_idx = np.array([], int)
    if n_outliers:
        out_idx = rng.choice(np.flatnonzero(keep)[10:-10], n_outliers, replace=False)
        rec_cam[out_idx] += rng.choice([-1, 1], n_outliers) * rng.uniform(2.5, 6.0, n_outliers)

    base_local = calendar.timegm(base + (0, 0, 0))
    sign = 1 if tz[0] == "+" else -1
    tz_min = sign * (int(tz[1:3]) * 60 + int(tz[4:6]))
    records, paths = [], []
    for i in range(N):
        v = rec_cam[i]
        k = int(dig[i])
        if quant == "round":
            q = 10.0 ** -k
            v = np.round(v / q) * q
            whole = int(np.floor(v + 1e-9))
            frac = v - whole
            sub = f"{int(round(frac * 10 ** k)):0{k}d}" if k else ""
        else:
            whole = int(np.floor(v))
            frac = v - whole
            sub = f"{int(np.floor(frac * 10 ** k + 1e-9)):0{k}d}" if k else ""
        sec = base_local + whole
        y, mo, d, hh, mm, ss = __import__("time").gmtime(sec)[:6]
        records.append({"datetime": f"{y:04d}:{mo:02d}:{d:02d} {hh:02d}:{mm:02d}:{ss:02d}",
                        "subsec": sub, "offset": tz})
        paths.append(f"D:/synthetic/G{group[i]:03d}{nums[i]:04d}.JPG")

    true = (cam - offset) / (1.0 + drift)
    sel = np.flatnonzero(keep)
    remap = -np.ones(N, int)
    remap[sel] = np.arange(len(sel))
    ex = ExifTimes.from_records([paths[i] for i in sel], [records[i] for i in sel])
    out_new = remap[out_idx]
    return Synth(ex=ex, cam=cam[sel], true=true[sel], base_local=base_local, tz_min=tz_min,
                 true_base_utc=calendar.timegm(true_base + (0, 0, 0)),
                 outliers=out_new[out_new >= 0], missed_before=np.flatnonzero(missed[sel]), kind=kind[sel])


STANDARD_PLAN = [
    ("stable", 1200, 2.002, 0.0003, 0.01),
    ("unstable", 300, 1.2, 2.9),
    ("stable", 1500, 2.002, 0.0003, 0.005),
    ("pause", 137.3),
    ("unstable", 200, 1.2, 2.9),
    ("stable", 800, 2.002, 0.0003, 0.01),
]
