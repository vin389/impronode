# node_editor/field_filter.py
"""
Filters for fields on a mesh of R rows x K columns with m components, NaN = no
value: displacement (X, Y, Z), strain (euu, evv, guv). No Tk.

All filters: a node without value keeps no value and never counts for its
neighbours; at the border the window is cut, nothing is mirrored; the
components of a node are weighted together, so a tensor or a vector stays one.
Principal and equivalent strains have to be computed AFTER filtering euu, evv,
guv: e1 - e2 and the equivalent strain are never negative, so noise makes them
too large, and averaging them does not take that away.

'noise' = robust spread (1.4826 MAD) of a component around its local 5 x 5
median, one value per component and field.
"""

from __future__ import annotations

import warnings

import numpy as np

FILTERS = ("none", "outliers only", "median", "mean", "gaussian", "local fit", "adaptive", "bilateral", "non-local means",
           "total variation")
TIME_FILTERS = ("none", "median", "mean", "gaussian", "adaptive")


def _median(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)               # nodes without any value
        return np.nanmedian(a, axis=axis)


def windows(v, half: int) -> np.ndarray:
    """(R, K, m) -> (W, R, K, m), the W = (2 half + 1)^2 nodes around each node."""
    p = np.pad(v, ((half, half), (half, half), (0, 0)), constant_values=np.nan)
    w = np.lib.stride_tricks.sliding_window_view(p, (2 * half + 1,) * 2, axis=(0, 1))    # R, K, m, w, w
    return np.moveaxis(w.reshape(*v.shape, -1), -1, 0)


def _offsets(half: int):
    i, j = np.mgrid[-half:half + 1, -half:half + 1]
    return i.ravel(), j.ravel()


def noise(v) -> np.ndarray:
    """(m,) robust spread of the grain of each component."""
    v = np.asarray(v, float)
    r = (v - _median(windows(v, 2))).reshape(-1, v.shape[2])
    s = 1.4826 * _median(np.abs(r))
    return np.where(np.isfinite(s) & (s > 0), s, 1e-12)


def remove_outliers(v, limit: float = 3.0, sigma=None) -> np.ndarray:
    """Nodes more than limit x noise from the median of their 8 neighbours (in any
    component) get that median; all others stay exactly as they are. Always the 8
    neighbours: with a larger window a real narrow band would be an outlier too."""
    s = noise(v) if sigma is None else sigma
    w = windows(v, 1).copy()
    w[len(w) // 2] = np.nan                                            # the node itself does not vote
    m = _median(w)
    bad = np.any(np.abs(v - m) > limit * s, axis=2) & (np.isfinite(w[..., 0]).sum(0) >= 3)
    return np.where(bad[..., None], m, v)


def _weighted(w, wt) -> np.ndarray:
    ok = np.isfinite(w)
    wt = np.where(ok, wt, 0.0)
    n = wt.sum(0)
    with np.errstate(all="ignore"):
        return np.where(n > 0, (np.where(ok, w, 0.0) * wt).sum(0) / n, np.nan)


def _spatial(half: int) -> np.ndarray:
    i, j = _offsets(half)
    return np.exp(-(i ** 2 + j ** 2) / (2 * (half / 1.5) ** 2))[:, None, None, None]


def local_fit(v, half: int) -> np.ndarray:
    """Value at the node of a surface fitted to its window: a plane for half 1, a
    second-degree surface for larger windows (Savitzky-Golay, also valid at
    borders and holes)."""
    i, j = _offsets(half)
    i, j = i / half, j / half
    B = np.stack([np.ones(len(i)), i, j] + ([i * i, i * j, j * j] if half > 1 else []), 1)       # W, p
    w = windows(v, half)
    ok = np.isfinite(w).all(-1)                                        # W, R, K
    N = np.einsum("wrk,wp,wq->rkpq", ok.astype(float), B, B)
    b = np.einsum("wrkm,wp->rkpm", np.where(ok[..., None], w, 0.0), B)
    out = np.einsum("rkq,rkqm->rkm", np.linalg.pinv(N, rcond=1e-6, hermitian=True)[..., 0, :], b)
    few = ok.sum(0) < (9 if half > 1 else 4)                            # too few nodes for the surface: their mean
    return np.where(few[..., None], _weighted(w, 1.0), out)


def adaptive(v, half: int, strength: float, sigma) -> np.ndarray:
    """Local Wiener filter: the window mean where the window varies no more than the
    noise, the measured value where it varies much more, in between a mixture."""
    w = windows(v, half)
    m = _weighted(w, 1.0)
    var = _weighted((((w - m) / sigma) ** 2).mean(-1, keepdims=True), 1.0)
    return m + np.maximum(0.0, 1.0 - strength ** 2 / np.maximum(var, 1e-12)) * (v - m)


def bilateral(v, half: int, strength: float, sigma) -> np.ndarray:
    w = windows(v, half)
    d = (((w - v) / (2.0 * strength * sigma)) ** 2).mean(-1, keepdims=True)
    return _weighted(w, _spatial(half) * np.exp(-0.5 * np.where(np.isfinite(d), d, np.inf)))


def nonlocal_means(v, half: int, strength: float, sigma) -> np.ndarray:
    """Mean of the nodes whose 3 x 3 surroundings look alike, searched within
    3 x half nodes."""
    from scipy.ndimage import uniform_filter
    R, K, _m = v.shape
    s = 3 * half
    ok = np.isfinite(v).all(-1)
    z = np.where(ok[..., None], v, 0.0) / sigma
    top, bot, best = np.zeros_like(z), np.zeros((R, K, 1)), np.zeros((R, K, 1))

    def cut(n, d):
        return slice(max(0, -d), min(n, n - d)), slice(max(0, d), min(n, n + d))
    for di in range(-min(s, R - 1), min(s, R - 1) + 1):
        for dj in range(-min(s, K - 1), min(s, K - 1) + 1):
            if di == 0 and dj == 0:
                continue
            (a, b), (c, e) = cut(R, di), cut(K, dj)
            both = (ok[a, c] & ok[b, e]).astype(float)
            d2 = ((z[a, c] - z[b, e]) ** 2).mean(-1) * both
            n = uniform_filter(both, 3, mode="constant")
            d = np.where(n > 0.2, uniform_filter(d2, 3, mode="constant") / np.maximum(n, 1e-9), np.inf)
            w = (np.exp(-np.maximum(d - 2.0, 0.0) / (0.5 * strength ** 2)) * both)[..., None]     # 2 = noise alone
            top[a, c] += w * z[b, e]
            bot[a, c] += w
            best[a, c] = np.maximum(best[a, c], w)
    best = np.where(best > 0, best, 1.0)                               # the node itself: like its best partner
    return (top + best * z) / (bot + best) * sigma


def total_variation(v, strength: float, sigma, iterations: int = 200) -> np.ndarray:
    """Field u with the least |u - v|^2 / 2 + strength x (sum of the jumps between
    neighbours), in units of the noise: flat areas with sharp borders."""
    ok = np.isfinite(v).all(-1)
    z = np.where(ok[..., None], v, 0.0) / sigma
    ei, ej = (ok[1:] & ok[:-1])[..., None], (ok[:, 1:] & ok[:, :-1])[..., None]
    p, q = np.zeros_like(z), np.zeros_like(z)                          # one dual value per link

    def primal(p, q):
        u = z.copy()
        u[:-1] += p[:-1]
        u[1:] -= p[:-1]
        u[:, :-1] += q[:, :-1]
        u[:, 1:] -= q[:, :-1]
        return u
    pp, qq, t = p, q, 1.0
    for _ in range(iterations):                                        # accelerated projected gradient (FISTA)
        u = primal(pp, qq)
        pn, qn = pp.copy(), qq.copy()
        pn[:-1] += 0.125 * (u[1:] - u[:-1]) * ei
        qn[:, :-1] += 0.125 * (u[:, 1:] - u[:, :-1]) * ej
        f = np.maximum(1.0, np.sqrt((pn ** 2 + qn ** 2).sum(-1, keepdims=True)) / strength)
        pn, qn = pn / f, qn / f
        t1 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        pp, qq = pn + (t - 1) / t1 * (pn - p), qn + (t - 1) / t1 * (qn - q)
        p, q, t = pn, qn, t1
    return primal(p, q) * sigma


def filter_field(v, kind: str, half: int = 1, strength: float = 1.0, limit: float = 3.0,
                 sigma=None) -> np.ndarray:
    """v (R, K) or (R, K, m) -> the filtered field. limit: outliers are replaced
    first ('outliers only': nothing else is done), 0 = not. sigma: (m,) known noise,
    e.g. of the unloaded specimen; None = from the field itself, which takes
    real local differences for noise as soon as there are many."""
    if kind not in FILTERS:
        raise ValueError(f"unknown filter '{kind}'")
    v = np.asarray(v, float)
    if kind == "none":
        return v
    if v.ndim == 2:
        return filter_field(v[..., None], kind, half, strength, limit, sigma)[..., 0]
    miss = ~np.isfinite(v).all(-1)
    if miss.all():
        return v
    x = np.where(miss[..., None], np.nan, v)
    s = noise(x) if sigma is None else np.maximum(np.asarray(sigma, float).ravel(), 1e-12)
    if limit > 0:
        x = remove_outliers(x, limit, s)
    if kind == "median":
        x = _median(windows(x, half))
    elif kind == "mean":
        x = _weighted(windows(x, half), 1.0)
    elif kind == "gaussian":
        x = _weighted(windows(x, half), _spatial(half))
    elif kind == "local fit":
        x = local_fit(x, half)
    elif kind == "adaptive":
        x = adaptive(x, half, strength, s)
    elif kind == "bilateral":
        x = bilateral(x, half, strength, s)
    elif kind == "non-local means":
        x = nonlocal_means(x, half, strength, s)
    elif kind == "total variation":
        x = total_variation(x, strength, s)
    return np.where(miss[..., None], np.nan, x)


def filter_displacement(d, kind: str, half: int = 1, strength: float = 1.0, limit: float = 3.0,
                        sigma=None) -> np.ndarray:
    """filter_field for displacements d (R, K, 3). These have a slope, and at a
    border or a hole the middle of a cut window is not at the node: the average
    would be wrong by slope x offset, a false strain. So a smooth surface (local
    second-degree fit, 7 x 7 nodes) is taken off before and added after."""
    if kind == "none":
        return np.asarray(d, float)
    d = np.asarray(d, float)
    x = np.where(np.isfinite(d).all(-1, keepdims=True), d, np.nan)
    if limit > 0:
        base = local_fit(x, 3)
        x = base + filter_field(x - base, "outliers only", limit=limit, sigma=sigma)
        if kind == "outliers only":
            return x
    if kind == "local fit":
        return local_fit(x, half) + 0.0 * x
    base = local_fit(x, 3)
    return base + filter_field(x - base, kind, half, strength, 0, sigma)


def time_window(k: int, n: int, half: int, t=None) -> list:
    """Rows around k for a time filter: pairs k - j, k + j, so that the middle stays
    at k (no lag); a pair across a pause (more than twice the usual step) ends it."""
    if t is not None:
        d = np.diff(np.asarray(t, float))
        cut = 2 * np.nanmedian(d) if len(d) else np.inf
    out = [k]
    for j in range(1, half + 1):
        if k - j < 0 or k + j >= n or (t is not None and max(d[k - j], d[k + j - 1]) > cut):
            break
        out = [k - j] + out + [k + j]
    return out


def _unchanged(a, c, sigma) -> np.ndarray:
    """(T, R, K, 1) weight of each time: 1 where nothing but noise is between it and
    the middle row c, towards 0 where the node or its 5 x 5 surroundings moved on.
    The mean of 25 nodes shows a change far smaller than the noise of one node."""
    w = np.empty((*a.shape[:3], 1))
    for i, v in enumerate(a):
        d = (v - c) / (np.sqrt(2) * sigma)
        around = _weighted(windows(d, 2), 1.0) * 2.5                   # neighbours share points: 25 count as about 6
        q = np.fmax((d ** 2).mean(-1), (around ** 2).mean(-1))
        w[i, ..., 0] = np.exp(-np.maximum(np.nan_to_num(q, nan=np.inf) - 1.0, 0.0))
    return w


def filter_time(stack, kind: str, sigma=None) -> np.ndarray:
    """stack (T, R, K, m), T odd -> the filtered middle row. sigma: (m,) known noise,
    used by 'adaptive' only; None = the noise of the middle row."""
    a = np.asarray(stack, float)
    c = a[len(a) // 2]
    if kind == "none" or len(a) == 1:
        return c
    if kind not in TIME_FILTERS:
        raise ValueError(f"unknown time filter '{kind}'")
    a = np.where(np.isfinite(a) & np.isfinite(a[::-1]), a, np.nan)     # only complete pairs: no lag
    if kind == "median":
        x = _median(a)
    elif kind == "adaptive":
        w = _unchanged(a, c, noise(c) if sigma is None else np.maximum(np.asarray(sigma, float).ravel(), 1e-12))
        x = _weighted(a, np.minimum(w, w[::-1]))                       # pairs again: no lag
    else:
        h = len(a) // 2
        w = np.ones(len(a)) if kind == "mean" else np.exp(-np.arange(-h, h + 1) ** 2 / (2 * (h / 1.5) ** 2))
        x = _weighted(a, w[:, None, None, None])
    return np.where(np.isfinite(c), x, np.nan)
