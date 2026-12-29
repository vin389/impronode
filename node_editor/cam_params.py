# node_editor/cam_params.py
"""
'camParams': all parameters of one camera in ONE flat float64 vector, so one
pin and one link carry a whole camera:

    index   0      1      2..4    5..7    8..16                   17..
            width  height rvec    tvec    camera matrix (3 x 3,   distortion
                                          row-major)              (n values)

length = 17 + n, n = 4, 5, 8, 12 or 14 (OpenCV distortion models). The
distortion is last because it is the only part whose length varies.
rvec / tvec: OpenCV convention, X_camera = R(rvec) X_world + tvec.

Several cameras: a (n_cameras, 17 + n_max) array, one camera per row; a
shorter distortion is padded with zeros (the same lens model: zero
coefficients change nothing). A row of NaN = a camera without parameters
(e.g. not calibrated yet).

Pure numpy, no Tk: used by Camera Calibration 2 and the Camera Params
Convert node.
"""

from __future__ import annotations

import numpy as np

N_FIXED = 17                      # values before the distortion coefficients
DIST_LENGTHS = (4, 5, 8, 12, 14)  # the lengths OpenCV accepts
LAYOUT = ("width", "height", "rvec x", "rvec y", "rvec z", "tvec x", "tvec y", "tvec z",
          "K00", "K01", "K02", "K10", "K11", "K12", "K20", "K21", "K22")


def pack(size, rvec, tvec, K, D) -> np.ndarray:
    """One camera -> (17 + n,) vector. Missing rvec / tvec (None) -> NaN."""
    w, h = (np.nan, np.nan) if size is None else (float(size[0]), float(size[1]))
    rv = np.full(3, np.nan) if rvec is None else np.asarray(rvec, np.float64).reshape(3)
    tv = np.full(3, np.nan) if tvec is None else np.asarray(tvec, np.float64).reshape(3)
    K = np.asarray(K, np.float64).reshape(9)
    D = np.zeros(0) if D is None else np.asarray(D, np.float64).ravel()
    return np.concatenate([[w, h], rv, tv, K, D])


def trim_dist(D) -> np.ndarray:
    """The shortest OpenCV length (4, 5, 8, 12, 14) that keeps every nonzero
    coefficient (zeros at the end change nothing); at least 5."""
    D = np.asarray(D, np.float64).ravel()
    nz = np.flatnonzero(np.nan_to_num(D, nan=1.0))
    need = max(5, int(nz[-1]) + 1 if len(nz) else 0)
    n = next((m for m in DIST_LENGTHS if m >= need), len(D))
    out = np.zeros(max(n, 0))
    out[:min(n, len(D))] = D[:n]
    return out


def unpack(vec) -> dict | None:
    """(17 + n,) vector -> {"size": (w, h), "rvec" (3, 1), "tvec" (3, 1),
    "K" (3, 3), "D" (1, n)}, or None for a NaN / too short row. rvec / tvec
    are None when they are NaN (a camera without pose)."""
    v = np.asarray(vec, np.float64).ravel()
    if len(v) < N_FIXED or not np.all(np.isfinite(v[8:N_FIXED])):
        return None
    D = v[N_FIXED:]
    D = trim_dist(D) if len(D) else np.zeros(5)
    rv, tv = v[2:5], v[5:8]
    w, h = v[0], v[1]
    return {"size": (int(round(w)), int(round(h))) if np.isfinite(w) and np.isfinite(h) else None,
            "rvec": rv.reshape(3, 1).copy() if np.all(np.isfinite(rv)) else None,
            "tvec": tv.reshape(3, 1).copy() if np.all(np.isfinite(tv)) else None,
            "K": v[8:17].reshape(3, 3).copy(), "D": D.reshape(1, -1)}


def stack(vectors: list) -> np.ndarray:
    """Vectors of several cameras (None = no parameters) -> (n, 17 + n_max);
    distortion zero-padded, missing cameras as NaN rows."""
    rows = [None if v is None else np.asarray(v, np.float64).ravel() for v in vectors]
    width = max([len(r) for r in rows if r is not None] + [N_FIXED + 5])
    out = np.full((len(rows), width), np.nan)
    for k, r in enumerate(rows):
        if r is not None:
            out[k, :N_FIXED] = r[:N_FIXED]
            out[k, N_FIXED:] = 0.0
            out[k, N_FIXED:len(r)] = r[N_FIXED:]
    return out


def split(value) -> list:
    """A camParams value -> list of per-camera vectors (None for a NaN row).
    Accepts one (L,) vector, a (n, L) array or a list / tuple of vectors."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = list(value)
        if items and all(np.isscalar(x) for x in items):          # a plain list of numbers = one camera
            items = [np.asarray(items, np.float64)]
        out = []
        for x in items:
            out += split(x) if x is not None and np.asarray(x).ndim == 2 else [x]
        return [None if x is None or unpack(x) is None else np.asarray(x, np.float64).ravel() for x in out]
    a = np.asarray(value, np.float64)
    if a.ndim <= 1:
        return [a.ravel() if unpack(a) is not None else None]
    a = a.reshape(-1, a.shape[-1])
    return [row.copy() if unpack(row) is not None else None for row in a]


def fill_inputs(inputs: dict, row: int = 0, suffix: str = "", pin: str = "cam_params",
                size_key: str | None = None) -> dict:
    """A copy of a node's `inputs` where the OpenCV pieces of one camera --
    'cmat', 'dvec', 'rvec', 'tvec' and the image size (each + `suffix`, e.g.
    'cmat1') -- that are not given are taken from row `row` of the
    'cam_params' input (CONVENTIONS.md, "Camera parameters"). A separate
    pin that IS given wins, so e.g. the intrinsics can come from cam_params
    and the pose of every frame from 'rvec' / 'tvec'. The distortion is the
    full one of the camera: unpack keeps every coefficient up to the last
    non-zero one (k4 ... tau_y included). size_key: the input name of the
    image size (default 'img_size' + suffix)."""
    out = dict(inputs or {})
    rows = split(out.get(pin))
    if not (0 <= row < len(rows)) or rows[row] is None:
        return out
    cam = unpack(rows[row])
    parts = {"cmat" + suffix: cam["K"], "dvec" + suffix: cam["D"], "rvec" + suffix: cam["rvec"],
             "tvec" + suffix: cam["tvec"],
             size_key or "img_size" + suffix: None if cam["size"] is None else np.array(cam["size"], np.int64)}
    for key, value in parts.items():
        if out.get(key) is None and value is not None:
            out[key] = value
    return out
