# node_editor/field_render.py
"""
Draws values and vectors of mesh points over a photo: coloured cells (like
pcolor), dots, arrows (like quiver), transparency, colour bar, title and a
time strip; and correspondence lines between photos. Plain numpy / OpenCV,
no Tk and no figure, so the frames of a video are drawn quickly.

All images here are BGR uint8 (OpenCV order).
"""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np

COLORMAPS = ("viridis", "turbo", "plasma", "inferno", "magma", "cividis", "jet", "hot", "Reds", "Blues", "Greys",
             "coolwarm", "RdBu_r", "seismic", "bwr", "PiYG", "twilight")
STYLES = ("cells", "dots", "arrows", "cells + arrows", "dots + arrows")
MARKERS = ("circle", "disc", "square", "filled square", "diamond", "triangle", "cross +", "cross x", "star", "none")
FONT = cv2.FONT_HERSHEY_SIMPLEX
_SH = 4                                              # sub-pixel bits of the OpenCV drawing functions


# ══ photos ═══════════════════════════════════════════════════════════════════
def read_photo(path: str, reduce: int = 1) -> np.ndarray | None:
    """BGR photo, EXIF orientation applied; reduce 1, 2, 4 or 8 decodes a JPEG
    at that fraction of its size (much faster for large photos)."""
    flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
            8: cv2.IMREAD_REDUCED_COLOR_8}[reduce]
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flag) if data.size else None


@lru_cache(maxsize=256)
def _photo_size(path: str, _mtime: float):
    im = read_photo(path, 8)
    if im is None:
        return None
    try:
        from PIL import Image
        with Image.open(path) as p:
            w, h = p.size
        if (w > h) != (im.shape[1] > im.shape[0]):
            w, h = h, w                              # EXIF orientation turns the photo
        return w, h
    except Exception:                                # noqa: BLE001
        full = read_photo(path, 1)
        return None if full is None else (full.shape[1], full.shape[0])


def photo_size(path: str):
    """(width, height) of the photo as read_photo returns it, or None."""
    return _photo_size(path, os.path.getmtime(path)) if os.path.isfile(path) else None


def photo_view(path: str | None, roi, width: int, tone: str = "photo", dim: float = 0.0):
    """The part roi = (x0, y0, x1, y1) (photo pixels) of a photo, `width` px wide.
    tone 'photo', 'grey', 'white' or 'black'; dim 0..1 fades it to white.
    -> image, 2 x 3 matrix from photo pixels to image pixels."""
    x0, y0, x1, y1 = (float(v) for v in roi)
    s = width / max(x1 - x0, 1e-9)
    height = max(2, int(round((y1 - y0) * s)))
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]])
    blank = 0 if tone == "black" else 255
    im = None
    if path and tone in ("photo", "grey"):
        red = 8 if s <= 1 / 8 else 4 if s <= 1 / 4 else 2 if s <= 1 / 2 else 1
        size = photo_size(path)
        im = read_photo(path, red) if size else None
        if im is not None:
            rx, ry = im.shape[1] / size[0], im.shape[0] / size[1]
            # pixel centres: reduced pixel u' = (u + 0.5) * r - 0.5
            T = np.array([[rx, 0, (rx - 1) / 2], [0, ry, (ry - 1) / 2], [0, 0, 1]])
            A = np.vstack([M, [0, 0, 1]]) @ np.linalg.inv(T)
            im = cv2.warpAffine(im, A[:2], (width, height), flags=cv2.INTER_LINEAR,
                                borderValue=(blank,) * 3)
    if im is None:
        return np.full((height, width, 3), blank, np.uint8), M
    if tone == "grey":
        im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if dim > 0:
        im = cv2.addWeighted(im, 1 - dim, np.full_like(im, 255), dim, 0)
    return im, M


def apply(M, p) -> np.ndarray:
    return np.asarray(p, float) @ np.asarray(M)[:, :2].T + np.asarray(M)[:, 2]


# ══ colours ══════════════════════════════════════════════════════════════════
@lru_cache(maxsize=64)
def lut(name: str) -> np.ndarray:
    """(256, 3) BGR uint8 of a matplotlib colour map."""
    import matplotlib
    cm = matplotlib.colormaps[name]
    return (cm(np.linspace(0, 1, 256))[:, 2::-1] * 255 + 0.5).astype(np.uint8)


def colours(values, lo: float, hi: float, name: str) -> np.ndarray:
    v = (np.nan_to_num(np.asarray(values, float)) - lo) / max(hi - lo, 1e-300)
    return lut(name)[(np.clip(v, 0, 1) * 255 + 0.5).astype(int)]


def nice(x: float) -> float:
    """x rounded to 1, 2 or 5 times a power of ten."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    return float(min((1, 2, 5, 10), key=lambda k: abs(np.log(x / (k * e)))) * e)


def auto_range(values, signed: bool = False, percentile: float = 98.0) -> tuple[float, float]:
    """Colour range from the values: 0 .. percentile, or - .. + for signed ones."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return (-1.0, 1.0) if signed else (0.0, 1.0)
    h = float(np.percentile(np.abs(v), percentile))
    h = h if h > 0 else 1.0
    if signed:
        return -h, h
    if v.min() >= 0:
        return 0.0, h
    return float(np.percentile(v, 100 - percentile)), float(np.percentile(v, percentile))


# ══ cells and dots ═══════════════════════════════════════════════════════════
def cell_corners(P) -> np.ndarray:
    """P (R, K, 2) node positions -> (R, K, 4, 2): the cell around each node,
    half way to its neighbours (a missing neighbour is replaced by the opposite
    one, then by the typical spacing)."""
    P = np.asarray(P, float)

    def half(axis):
        d = np.diff(P, axis=axis) / 2
        pad = np.full_like(np.take(P, [0], axis), np.nan)
        nxt, prv = np.concatenate([d, pad], axis), np.concatenate([pad, d], axis)
        ok = np.isfinite(d[..., 0])
        typ = np.median(d[ok], axis=0) if ok.any() else np.array([2.0, 0.0] if axis else [0.0, 2.0])
        a = np.where(np.isfinite(nxt), nxt, np.where(np.isfinite(prv), prv, typ))
        b = np.where(np.isfinite(prv), prv, np.where(np.isfinite(nxt), nxt, typ))
        return a, b
    (r, lt), (dn, up) = half(1), half(0)
    return np.stack([P - lt - up, P + r - up, P + r + dn, P - lt + dn], axis=2)


def draw_cells(img, P, col, ok) -> None:
    """P (R, K, 2) image positions, col (R, K, 3), ok (R, K)."""
    q = cell_corners(P)
    ok = ok & np.all(np.isfinite(q), axis=(2, 3))
    q = np.clip(np.nan_to_num(q), -20000, 20000)
    pts = np.round(q * (1 << _SH)).astype(np.int32)
    for i, j in zip(*np.nonzero(ok)):
        cv2.fillConvexPoly(img, pts[i, j], tuple(int(v) for v in col[i, j]), cv2.LINE_8, _SH)


def draw_dots(img, p, col, ok, radius: float) -> None:
    r = max(1, int(round(radius * (1 << _SH))))
    for i in np.nonzero(ok & np.all(np.isfinite(p), 1) & (np.abs(np.nan_to_num(p)).max(1) < 20000))[0]:
        cv2.circle(img, tuple(int(round(v * (1 << _SH))) for v in p[i]), r, tuple(int(v) for v in col[i]), -1,
                   cv2.LINE_AA, _SH)


def draw_arrows(img, p, d, col, ok, thickness: int = 1) -> None:
    """Arrows from p to p + d (image px). Arrows shorter than 1 px are dots."""
    ok = ok & np.all(np.isfinite(p), 1) & np.all(np.isfinite(d), 1)
    ok &= (np.abs(np.nan_to_num(p)).max(1) < 20000) & (np.abs(np.nan_to_num(d)).max(1) < 20000)
    for i in np.nonzero(ok)[0]:
        c = tuple(int(v) for v in col[i])
        a = tuple(int(round(v * (1 << _SH))) for v in p[i])
        b = tuple(int(round(v * (1 << _SH))) for v in p[i] + d[i])
        n = float(np.hypot(*d[i]))
        if n < 1:
            cv2.circle(img, a, (thickness << _SH) // 2 + 8, c, -1, cv2.LINE_AA, _SH)
        else:
            cv2.arrowedLine(img, a, b, c, thickness, cv2.LINE_AA, _SH, min(0.35, 9 / n) if n > 9 else 0.35)


def blend(bg, over, alpha: float):
    return cv2.addWeighted(bg, 1 - alpha, over, alpha, 0)


# ══ flattened photo ══════════════════════════════════════════════════════════
def fill_missing(P) -> np.ndarray:
    """(R, K, 2) with gaps filled: affine fit of position to row / column plus the
    nearest node's deviation from it."""
    from scipy.ndimage import distance_transform_edt
    P = np.asarray(P, float)
    ok = np.all(np.isfinite(P), 2)
    if ok.all() or ok.sum() < 3:
        return P
    i, j = np.indices(ok.shape)
    A = np.stack([i, j, i * j, np.ones_like(i)], -1).astype(float)
    fit = A @ np.linalg.lstsq(A[ok], P[ok], rcond=None)[0]
    dev = np.where(ok[..., None], P - fit, 0)
    near = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return fit + dev[tuple(near)]


def flatten_into(img, photo, P, UV, M) -> None:
    """Draw the part of `photo` covered by a mesh into img at flat positions:
    P (R, K, 2) node positions in the photo, UV (R, K, 2) flat coordinates on a
    regular grid, M maps UV to img pixels."""
    P = fill_missing(P)
    if not np.isfinite(P).all():
        return
    Q = apply(M, UV)
    R, K = P.shape[:2]
    if R < 2 or K < 2:
        return
    u, v = Q[0, :, 0], Q[:, 0, 1]
    du, dv = (u[-1] - u[0]) / (K - 1), (v[-1] - v[0]) / (R - 1)
    (ua, ub), (va, vb) = sorted((u[0] - du / 2, u[-1] + du / 2)), sorted((v[0] - dv / 2, v[-1] + dv / 2))
    x0, x1 = max(0, int(np.ceil(ua))), min(img.shape[1], int(np.floor(ub)) + 1)
    y0, y1 = max(0, int(np.ceil(va))), min(img.shape[0], int(np.floor(vb)) + 1)
    if x1 <= x0 or y1 <= y0:
        return
    # one extra (extrapolated) row / column on every side, so that the outer half cells are filled
    E = np.pad(P, ((1, 1), (1, 1), (0, 0)))
    E[0], E[-1] = 2 * E[1] - E[2], 2 * E[-2] - E[-3]
    E[:, 0], E[:, -1] = 2 * E[:, 1] - E[:, 2], 2 * E[:, -2] - E[:, -3]
    X, Y = np.meshgrid((np.arange(x0, x1) - u[0]) / du + 1, (np.arange(y0, y1) - v[0]) / dv + 1)
    m = cv2.remap(E.astype(np.float32), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR)
    img[y0:y1, x0:x1] = cv2.remap(photo, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderValue=(255, 255, 255))


# ══ frame around the picture ═════════════════════════════════════════════════
def _ascii(s: str) -> str:
    return str(s).encode("ascii", "replace").decode()


def text(img, s, x, y, size=0.5, col=(30, 30, 30), bold=1) -> None:
    cv2.putText(img, _ascii(s), (int(x), int(y)), FONT, size, col, bold, cv2.LINE_AA)


def number(v: float) -> str:
    return "0" if abs(v) < 1e-12 else f"{v:.3g}" if 1e-3 <= abs(v) < 1e5 else f"{v:.1e}"


def colour_bar(height: int, lo: float, hi: float, name: str, label: str, width: int = 120) -> np.ndarray:
    out = np.full((height, width, 3), 255, np.uint8)
    y0, y1 = 40, max(60, height - 30)
    n = y1 - y0
    out[y0:y1, 12:34] = lut(name)[np.linspace(255, 0, n).astype(int)][:, None]
    cv2.rectangle(out, (12, y0), (34, y1), (60, 60, 60), 1)
    for k in range(6):
        y = int(round(y1 - k * n / 5))
        cv2.line(out, (34, y), (39, y), (60, 60, 60), 1)
        text(out, number(lo + (hi - lo) * k / 5), 43, y + 4, 0.42)
    text(out, label, 8, 22, 0.45)
    return out


def time_strip(width: int, x, curve, k: int, label: str = "", height: int = 70) -> np.ndarray:
    """Curve over the whole record (None = only a progress bar) with a mark at
    position k. x: positions (time or numbers), curve: values or None."""
    out = np.full((height, width, 3), 255, np.uint8)
    x = np.asarray(x, float)
    if not len(x):
        return out
    a, b = float(np.nanmin(x)), float(np.nanmax(x))
    X = 10 + (x - a) / max(b - a, 1e-12) * (width - 20)
    xm = int(round(X[min(max(k, 0), len(X) - 1)]))
    if curve is None:
        cv2.rectangle(out, (10, height // 2 - 4), (width - 10, height // 2 + 4), (225, 225, 225), -1)
        cv2.rectangle(out, (10, height // 2 - 4), (xm, height // 2 + 4), (170, 110, 40), -1)
        return out
    y = np.asarray(curve, float)
    ok = np.isfinite(y)
    if ok.any():
        lo, hi = float(y[ok].min()), float(y[ok].max())
        Y = height - 8 - (y - lo) / max(hi - lo, 1e-12) * (height - 26)
        if lo < 0 < hi:
            yz = int(round(height - 8 + lo / (hi - lo) * (height - 26)))
            cv2.line(out, (10, yz), (width - 10, yz), (205, 205, 205), 1)
        for px, py in zip(X[ok], Y[ok]):
            cv2.circle(out, (int(px), int(py)), 1, (170, 110, 40), -1)
        text(out, f"{label}   {number(lo)} .. {number(hi)}", 12, 13, 0.42, (90, 90, 90))
    cv2.line(out, (xm, 16), (xm, height - 2), (40, 40, 220), 2)
    return out


def compose(img, title: str, bar=None, strip=None, subtitle: str = "") -> np.ndarray:
    """Title above, colour bar on the right, strip below; even size (video)."""
    if bar is not None:
        if bar.shape[0] != img.shape[0]:
            raise ValueError("the colour bar must be as high as the picture")
        img = np.hstack([img, bar])
    W = img.shape[1]
    head = np.full((46, W, 3), 255, np.uint8)
    size = min(0.6, 0.6 * (W - 16) / max(1, cv2.getTextSize(_ascii(title), FONT, 0.6, 1)[0][0]))
    text(head, title, 8, 19, size, (20, 20, 20))
    size = min(0.45, 0.45 * (W - 16) / max(1, cv2.getTextSize(_ascii(subtitle), FONT, 0.45, 1)[0][0]))
    text(head, subtitle, 8, 38, size, (90, 90, 90))
    parts = [head, img]
    if strip is not None:
        if strip.shape[1] != W:
            strip = cv2.resize(strip, (W, strip.shape[0]))
        parts.append(strip)
    out = np.vstack(parts)
    return np.ascontiguousarray(out[:out.shape[0] // 2 * 2, :W // 2 * 2])


# ══ video ════════════════════════════════════════════════════════════════════
class VideoWriter:
    """mp4 / avi file written next to its final name and renamed when closed, so
    a cancelled video never replaces a good one. Every frame has the size of the first."""

    def __init__(self, path: str, fps: float):
        self.path, self.fps = path, float(fps)
        root, ext = os.path.splitext(path)
        if ext.lower() not in (".mp4", ".avi"):
            raise ValueError("the video file name must end with .mp4 or .avi")
        self._tmp = root + ".part" + ext
        self._four = "mp4v" if ext.lower() == ".mp4" else "MJPG"
        self._w = self._size = None
        self.n = 0

    def write(self, frame) -> None:
        if self._w is None:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            self._size = (frame.shape[1], frame.shape[0])
            self._w = cv2.VideoWriter(self._tmp, cv2.VideoWriter_fourcc(*self._four), self.fps, self._size)
            if not self._w.isOpened():
                raise OSError(f"cannot write the video {self.path}")
        if (frame.shape[1], frame.shape[0]) != self._size:
            frame = cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)
        self._w.write(frame)
        self.n += 1

    def close(self, keep: bool = True) -> None:
        if self._w is None:
            return
        self._w.release()
        self._w = None
        if keep:
            os.replace(self._tmp, self.path)
        elif os.path.isfile(self._tmp):
            os.remove(self._tmp)


def save_tiff(path: str, img, dpi: float) -> str:
    """BGR picture -> TIFF with its resolution. Not compressed and through
    OpenCV: with some installations of Pillow, writing an LZW file blocks for ever
    and reading one ends the program."""
    ok, buf = cv2.imencode(".tif", img, [cv2.IMWRITE_TIFF_COMPRESSION, 1, cv2.IMWRITE_TIFF_RESUNIT, 2,
                                         cv2.IMWRITE_TIFF_XDPI, int(dpi), cv2.IMWRITE_TIFF_YDPI, int(dpi)])
    if not ok:
        raise ValueError(f"cannot write {path}")
    buf.tofile(path)
    return path


def save_png(path: str, img) -> None:
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if not ok:
        raise OSError(f"cannot write {path}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    buf.tofile(path)


# ══ correspondence lines ═════════════════════════════════════════════════════
def group_lines(a, b, radius_a: float, radius_b: float, min_lines: int):
    """Lines from a[i] to b[i] (N, 2). Lines whose BOTH ends lie within the
    radius of the ends of another line are neighbours. Every line with at least
    min_lines neighbours (itself counted) is in a dense area: there one line is
    drawn for all its neighbours, densest places first, and a line belongs to one
    group only (at the seams a group can be smaller). Lines that are neither dense
    nor close to a drawn line are all kept, so a wrong mapping (its ends are not
    where its neighbours' are) always stays visible.
    -> [(index of the line to draw, indices of the lines it stands for)]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if min_lines < 2 or n < 2:
        return [(i, np.array([i])) for i in range(n)]
    from scipy.spatial import cKDTree
    q = np.c_[a / max(radius_a, 1e-9), b / max(radius_b, 1e-9)]
    near = cKDTree(q).query_ball_point(q, np.sqrt(2) + 1e-9)
    nb = []
    for i, idx in enumerate(near):
        idx = np.asarray(idx, int)
        d = q[idx] - q[i]
        nb.append(idx[(np.hypot(d[:, 0], d[:, 1]) <= 1 + 1e-9) & (np.hypot(d[:, 2], d[:, 3]) <= 1 + 1e-9)])
    free = np.ones(n, bool)
    count = np.array([len(x) for x in nb])
    dense = count >= min_lines
    out = []
    while True:
        i = int(np.argmax(np.where(free & dense, count, -1)))
        if not (free[i] and dense[i]):
            break
        g = nb[i][free[nb[i]]]
        out.append((i, g))
        free[g] = False
        for j in g:                                  # these lines no longer count for the others
            count[nb[j]] -= 1
    out += [(int(i), np.array([i])) for i in np.nonzero(free)[0]]
    return out


def auto_radius(a, b, width_a: float, width_b: float, min_lines: int, limit: float = 0.10) -> float:
    """End distance (share of the picture width) at which 90 % of the lines have
    min_lines close lines (themselves counted), so that the borders of a mesh are
    grouped too. Not more than twice the distance that half of the lines need
    (wrong mappings do not enlarge it), and not more than `limit`."""
    n = len(a)
    if n < min_lines or min_lines < 2:
        return min(0.03, limit)
    from scipy.spatial import cKDTree
    q = np.c_[np.asarray(a, float) / width_a, np.asarray(b, float) / width_b]
    k = min(n, 4 * min_lines + 8)                    # nearest in 4D, a little more than needed
    _d, i = cKDTree(q).query(q, k=k)
    e = q[i] - q[:, None]
    far = np.sort(np.maximum(np.hypot(e[..., 0], e[..., 1]), np.hypot(e[..., 2], e[..., 3])), axis=1)
    half, most = np.percentile(far[:, min_lines - 1], [50, 90])
    return float(min(1.02 * most, 2 * half, limit))


def draw_marker(img, p, kind: str, size: float, col, thickness: int = 1) -> None:
    if kind == "none" or size <= 0 or not np.all(np.isfinite(p)):
        return
    c = tuple(int(round(v * (1 << _SH))) for v in p)
    r = size / 2
    if kind in ("circle", "disc"):
        cv2.circle(img, c, int(round(r * (1 << _SH))), col, -1 if kind == "disc" else thickness, cv2.LINE_AA, _SH)
        return
    if kind in ("square", "filled square", "diamond", "triangle"):
        pts = {"diamond": [(0, -r), (r, 0), (0, r), (-r, 0)], "triangle": [(0, -r), (r, r * .8), (-r, r * .8)]}.get(
            kind, [(-r, -r), (r, -r), (r, r), (-r, r)])
        q = np.round((np.array(pts) + np.asarray(p, float)) * (1 << _SH)).astype(np.int32)
        if kind == "filled square":
            cv2.fillPoly(img, [q], col, cv2.LINE_AA, _SH)
        else:
            cv2.polylines(img, [q], True, col, thickness, cv2.LINE_AA, _SH)
        return
    segs = {"cross +": [(r, 0), (0, r)], "cross x": [(r * .7, r * .7), (r * .7, -r * .7)],
            "star": [(r, 0), (r * .5, r * .87), (r * .5, -r * .87)]}[kind]
    for dx, dy in segs:
        e = [tuple(int(round(v * (1 << _SH))) for v in (p[0] + s * dx, p[1] + s * dy)) for s in (-1, 1)]
        cv2.line(img, e[0], e[1], col, thickness, cv2.LINE_AA, _SH)
