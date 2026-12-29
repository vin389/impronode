# node_editor/motion_signal_engine.py
"""
Motion Signal engine: the displacement of one box (e.g. a patch of the test
specimen) in every photo of a camera, by template matching against a
reference photo. No Tk here; the node is node_editor/nodes/motion_signal_node.py.

Reading the photos uses the same region read and cache as Periodic ROI Sync
(node_editor.periodic_roi_sync_engine: read_crops, crop_cache_key,
save_crops, load_crops): only the region = box + margin is decoded, at 1/2,
1/4 or 1/8 size.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from node_editor.periodic_roi_sync_engine import norm_rect


@dataclass
class MotionParams:
    ref_photo: int = 0          # reference photo (template); -1 = middle readable photo
    component: str = "mag"      # mag = sqrt(u^2 + v^2) (default) | u (horizontal) | v (vertical)
    min_score: float = 0.4      # matches below this normalized correlation -> NaN (a cracked, strongly
                                #    displaced specimen still matches at ~0.45; wrong matches are < 0.3)
    blur: float = 0.0           # Gaussian blur sigma (crop px) before matching

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict | None) -> "MotionParams":
        p = cls()
        for k, v in (d or {}).items():
            if hasattr(p, k):
                cur = getattr(p, k)
                try:
                    setattr(p, k, type(cur)(v))
                except (TypeError, ValueError):
                    pass
        return p


@dataclass
class MotionResult:
    n: int
    u: np.ndarray               # horizontal displacement, full-photo px (+ = right)
    v: np.ndarray               # vertical displacement, full-photo px (+ = down)
    score: np.ndarray           # match score (normalized correlation), 0 = not readable
    signal: np.ndarray          # chosen component, NaN where the match is poor
    ref: int
    good: np.ndarray            # used photos

    def summary(self) -> str:
        g = self.good
        if not g.any():
            return "no photo matched"
        return (f"{int(g.sum())}/{self.n} photos matched, u {np.nanmin(self.u[g]):+.1f} .. "
                f"{np.nanmax(self.u[g]):+.1f} px, v {np.nanmin(self.v[g]):+.1f} .. {np.nanmax(self.v[g]):+.1f} px")


def region_for(box, margin: float) -> list[float]:
    """The region read: the box plus `margin` full-photo pixels on every side."""
    a, c, b, d = norm_rect(box)
    m = max(0.0, float(margin))
    return [max(0.0, a - m), max(0.0, c - m), b + m, d + m]


def _subpixel(res: np.ndarray, loc: tuple[int, int]) -> tuple[float, float]:
    x, y = loc
    dx = dy = 0.0
    if 0 < x < res.shape[1] - 1:
        l, c, r = res[y, x - 1], res[y, x], res[y, x + 1]
        den = l - 2 * c + r
        if den < 0:
            dx = float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    if 0 < y < res.shape[0] - 1:
        u, c, d = res[y - 1, x], res[y, x], res[y + 1, x]
        den = u - 2 * c + d
        if den < 0:
            dy = float(np.clip(0.5 * (u - d) / den, -0.5, 0.5))
    return x + dx, y + dy


def track(crops: np.ndarray, ok: np.ndarray, box_r: tuple, reduce: int, p: MotionParams | None = None,
          progress=None) -> MotionResult:
    """Displacement of the box (bounds in region-crop pixels) in every photo,
    relative to the reference photo, in full-photo pixels (sub-pixel)."""
    p = p or MotionParams()
    n = len(crops)
    u = np.full(n, np.nan)
    v = np.full(n, np.nan)
    score = np.zeros(n)
    ok = np.asarray(ok, bool)
    idx = np.flatnonzero(ok)
    ref = int(p.ref_photo)
    if not len(idx):
        return MotionResult(n, u, v, score, np.full(n, np.nan), ref, np.zeros(n, bool))
    if ref < 0 or ref >= n or not ok[ref]:
        ref = int(idx[len(idx) // 2]) if ref < 0 else int(idx[0])
    a, c, b, d = [int(x) for x in box_r]

    def prep(img):
        img = img.astype(np.float32)
        if p.blur > 0:
            img = cv2.GaussianBlur(img, (0, 0), p.blur)
        return img
    tpl = prep(crops[ref])[c:d, a:b]
    if tpl.size == 0 or tpl.std() < 1e-3:
        return MotionResult(n, u, v, score, np.full(n, np.nan), ref, np.zeros(n, bool))
    for j, i in enumerate(idx):
        win = prep(crops[i])
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
            continue
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        x, y = _subpixel(res, loc)
        u[i] = (x - a) * reduce
        v[i] = (y - c) * reduce
        score[i] = mx
        if progress is not None and j % 200 == 0:
            progress(j, len(idx))
    good = ok & (score >= p.min_score)
    comp = {"u": u, "v": v, "mag": np.hypot(u, v)}.get(p.component, u)
    signal = np.where(good, comp, np.nan)
    return MotionResult(n, u, v, score, signal, ref, good)
