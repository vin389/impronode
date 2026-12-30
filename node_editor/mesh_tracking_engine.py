# node_editor/mesh_tracking_engine.py
"""
Mesh tracking over photo sequences of several cameras, camera-motion
correction with fixed reference points, and time resampling onto one
reference camera. Plain functions, no Tk (used by the Surface Mesh Tracker,
Camera Motion Correction and Time Resample nodes and by scripts).

The data handed from node to node is a TRACK SET (a dict, pin type ANY):

    names        [C] camera names (camParams order)
    set_sizes    [n_1, n_2, ...]  points of each input set (e.g. one per surface)
    grid_shapes  [[rows, cols] or None, ...] per set (regular meshes)
    p0           (C, N, 2) initial image points (NaN = not seen)
    cams         [C] per camera None or a dict:
                    ref_file  photo the templates come from (the initial state)
                    files     [S] paths of the tracked photos
                    frames    (S,) 0-based numbers of those photos in the folder
                    pts       (S, N, 2) tracked pixels (NaN = failed)
                    cc        (S, N) match quality, status (S, N) int
    corrected    bool, True after Camera Motion Correction
    motion       [C] None or (S, 5): rx ry rz (rad), scale - 1, fit RMS (px)

Image coordinates: OpenCV pixels ((0, 0) = centre of the top-left pixel).

TRACKING (track_camera)
    Templates come from the reference photo (fixed reference: no drift).
    The search in photo k starts at the point's position in photo k-1, so
    'search' only has to cover the motion between two photos; the first
    photo uses a coarse pyramid search ('first_search'). Matching is
    calcTemplateMatchPyr (coarse-to-fine pyramid, ZNCC, sub-pixel paraboloid).
    Key frames (key_cc > 0): a point whose match quality falls below key_cc
    but is still accepted gets a new template from that photo (its own
    appearance now); drift then only builds up at such switches.
    Neighbour check (regular meshes, neighbor_tol > 0): a point whose
    displacement differs from the median of its 8 neighbours by more than
    neighbor_tol px is searched again around the neighbours' prediction;
    if it still disagrees it is set to NaN for that photo.
    status: 0 failed, 1 ok, 2 ok after the neighbour retry.
    Matching 'affine' / 'quadratic' (default 'template'): every accepted
    match is then refined with a subset that follows rotation and strain, or
    also bending (subset_matching_engine); where the refinement fails or
    stays below min_cc, the template match is kept.

CAMERA MOTION (fit_motion, correct_tracks)
    In undistorted normalised coordinates n, per photo k:
        none : n_k = n_0
        dR   : n_k = proj(dR * [n_0, 1])            camera turns about its centre
        dR+s : n_k = s * proj(dR * [n_0, 1])        + focal scale (zoom / focus)
    fitted to the fixed points (robust soft-L1 least squares, points with a
    residual > max(min_thr, 3 * 1.4826 * MAD) dropped, repeated).
    Corrected point = model^-1(tracked point): where it would be seen by the
    camera as it was in the reference photo, so ONE calibration serves all
    photos. A camera translation cannot be separated from a rotation with
    fixed points at one depth: it is absorbed at that depth and leaves a
    residual of about f * t * (1/Z_surface - 1/Z_fixed) on the surface.

TIME (resample)
    Each camera's corrected points are interpolated along time (PCHIP or
    linear) to the reference camera's photo times; no interpolation across
    gaps longer than max_gap s or outside a camera's photos (NaN).
"""

from __future__ import annotations

import fnmatch
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from calcTemplateMatchPyr_codex import calcTemplateMatchPyr       # noqa: E402
from node_editor import project_paths                           # noqa: E402

MODELS = ("none", "dR", "dR+s")
MATCHING = ("template", "affine", "quadratic")


# ══ photos ═══════════════════════════════════════════════════════════════════

def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(name))]


def is_photo_list(path: str) -> bool:
    return bool(path) and path.lower().endswith(".txt") and os.path.isfile(path)


def read_photo_list(path: str) -> list[str]:
    """Photos of a .txt list: one path per line (relative to the list file, or
    absolute), '#' = comment. For photos spread over several card folders
    (100GOPRO, 101GOPRO, ...). Photo numbers = positions in the list."""
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8-sig") as fh:
        lines = [ln.strip() for ln in fh]
    return [os.path.normpath(os.path.join(base, ln.replace("\\", os.sep))) for ln in lines
            if ln and not ln.startswith("#")]


def list_photos(folder: str, pattern: str = "*.jpg;*.jpeg") -> list[str]:
    """Photos of a folder matching one of the ';'-separated patterns (case
    ignored), in natural name order (the order Photo Timestamp Refine and
    Common Timeline number them). `folder` may also be a .txt photo list (see
    read_photo_list): then the photos and their order are the list's own and
    the pattern is not used."""
    if is_photo_list(folder):
        return read_photo_list(folder)
    if not folder or not os.path.isdir(folder):
        return []
    pats = [p.strip().lower() for p in (pattern or "*").split(";") if p.strip()] or ["*"]
    names = [n for n in os.listdir(folder) if any(fnmatch.fnmatch(n.lower(), p) for p in pats)]
    return [os.path.join(folder, n) for n in sorted(names, key=natural_key)]


def parse_frames(text: str, n: int) -> list[int]:
    """'all' / '' -> every photo; '1300:1400' (1-based, inclusive), '1:1563:2',
    '5', several ranges separated by spaces or commas. Returns 0-based numbers."""
    text = (text or "").strip().lower()
    if text in ("", "all", "*"):
        return list(range(n))
    out = []
    for part in re.split(r"[,\s]+", text):
        if not part:
            continue
        bits = part.split(":")
        try:
            if len(bits) == 1:
                a = int(bits[0])
                out.append(a - 1)
                continue
            a = int(bits[0]) if bits[0] else 1
            b = int(bits[1]) if bits[1] else n
            st = int(bits[2]) if len(bits) > 2 and bits[2] else 1
        except ValueError:
            raise ValueError(f"frames: cannot read '{part}' (use e.g. all, 1:1563, 1300:1400, 1:1563:2)")
        if st <= 0:
            raise ValueError("frames: the step must be > 0")
        out.extend(range(a - 1, b, st))
    out = sorted({i for i in out if 0 <= i < n})
    if not out:
        raise ValueError(f"frames: no photo selected (the folder has {n})")
    return out


def read_gray(path: str) -> np.ndarray | None:
    """Grey uint8 photo, EXIF orientation applied (as cv2.imread does)."""
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


# ══ tracking ═════════════════════════════════════════════════════════════════

@dataclass
class TrackSettings:
    template: int = 41          # px, full resolution
    search: int = 14            # px, +- between two consecutive photos
    first_search: int = 96      # px, +- for the first tracked photo (from the reference)
    levels: int = 2             # pyramid levels (consecutive photos)
    first_levels: int = 4       # pyramid levels for the first photo
    min_cc: float = 0.6         # accept a match from this quality
    fine: int = 4               # px, residual search on the finer pyramid levels
    key_cc: float = 0.0         # 0 = fixed reference; e.g. 0.75 = new template below this
    neighbor_tol: float = 3.0   # px, 0 = no neighbour check
    matching: str = "template"  # MATCHING: template only, or refined by a deforming subset


def mesh_neighbors(set_sizes, grid_shapes) -> list[np.ndarray]:
    """8-neighbour index lists of every point (points of sets without a grid: none)."""
    nb = []
    start = 0
    for n, g in zip(set_sizes, grid_shapes):
        if g is not None and int(g[0]) * int(g[1]) == int(n):
            r, c = int(g[0]), int(g[1])
            for i in range(r):
                for j in range(c):
                    lst = [start + a * c + b for a in range(max(0, i - 1), min(r, i + 2))
                           for b in range(max(0, j - 1), min(c, j + 2)) if (a, b) != (i, j)]
                    nb.append(np.array(lst, int))
        else:
            nb.extend(np.zeros(0, int) for _ in range(int(n)))
        start += int(n)
    return nb


def _match(ref_img, img, ref_pts, init, s: TrackSettings, search, levels):
    p, st, cf = calcTemplateMatchPyr(ref_img, img, ref_pts.astype(np.float32), int(s.template), int(search),
                                     int(levels), min_correlation=float(s.min_cc), fine_search_radius=int(s.fine),
                                     next_pts_init=init.astype(np.float32))
    p = np.asarray(p, float).reshape(-1, 2)
    ok = np.asarray(st).ravel().astype(bool) & np.all(np.isfinite(p), 1)
    return p, ok, np.asarray(cf, float).ravel()


def track_camera(files: list[str], frames: list[int], p0: np.ndarray, ref_file: str, s: TrackSettings,
                 neighbors: list[np.ndarray] | None = None, progress=None, cancel: threading.Event | None = None,
                 start: dict | None = None, read=read_gray, checkpoint=None, checkpoint_every: int = 200) -> dict:
    """Track points p0 (N, 2; NaN = not tracked) of the reference photo through
    files[frames]. progress(k_done, n) after each photo; cancel.set() stops
    (the photos done so far are kept, the rest NaN). start: an earlier partial
    result (same frames) to continue from its last photo."""
    p0 = np.asarray(p0, float).reshape(-1, 2)
    N, S = len(p0), len(frames)
    valid = np.all(np.isfinite(p0), 1)
    if s.matching not in MATCHING:
        raise ValueError(f"unknown matching '{s.matching}'")
    sm = None
    if s.matching != "template":
        from node_editor import subset_matching_engine as sm       # needs numba
    ref = read(ref_file)
    if ref is None:
        raise ValueError(f"cannot read the reference photo {ref_file}")
    pts = np.full((S, N, 2), np.nan)
    cc = np.zeros((S, N))
    status = np.zeros((S, N), np.int8)
    k0 = 0
    prev = np.where(valid[:, None], p0, 0.0)
    if start is not None and start.get("done", 0) > 0:
        k0 = int(start["done"])
        pts[:k0], cc[:k0], status[:k0] = start["pts"][:k0], start["cc"][:k0], start["status"][:k0]
        for k in range(k0):                                     # last good position of each point
            okk = np.isfinite(pts[k, :, 0])
            prev[okk] = pts[k, okk]
    # key frames: per point the photo its template comes from (-1 = reference) and the position there
    key_of = np.full(N, -1)
    key_pos = np.where(valid[:, None], p0, 0.0).copy()
    key_imgs = {-1: ref}
    key_prep = {}                                                   # the same photos, for the refinement
    done = k0
    for k in range(k0, S):
        if cancel is not None and cancel.is_set():
            break
        img = read(files[frames[k]])
        if img is None:
            raise ValueError(f"cannot read {files[frames[k]]}")
        first = k == 0
        search, levels = (s.first_search, s.first_levels) if first else (s.search, s.levels)
        p_k = np.full((N, 2), np.nan)
        c_k = np.zeros(N)
        for kf in np.unique(key_of[valid]):
            idx = np.where(valid & (key_of == kf))[0]
            if not len(idx):
                continue
            p, ok, cf = _match(key_imgs[kf], img, key_pos[idx], prev[idx], s, search, levels)
            p_k[idx[ok]] = p[ok]
            c_k[idx] = cf
        st = np.where(np.isfinite(p_k[:, 0]), 1, 0).astype(np.int8)
        if neighbors is not None and s.neighbor_tol > 0:
            d = p_k - p0
            bad, pred = [], []
            for i in np.where(valid)[0]:
                nb = neighbors[i]
                if len(nb) < 3:
                    continue
                dn = d[nb]
                dn = dn[np.isfinite(dn[:, 0])]
                if len(dn) < 3:
                    continue
                med = np.median(dn, 0)
                if not np.isfinite(d[i, 0]) or np.hypot(*(d[i] - med)) > s.neighbor_tol:
                    bad.append(i)
                    pred.append(p0[i] + med)
            if bad:
                bad, pred = np.array(bad), np.array(pred)
                for kf in np.unique(key_of[bad]):
                    sel = key_of[bad] == kf
                    idx = bad[sel]
                    p, ok, cf = _match(key_imgs[kf], img, key_pos[idx], pred[sel], s,
                                       int(np.ceil(s.neighbor_tol)) + 2, 1)
                    good = ok & (np.hypot(*(p - pred[sel]).T) <= s.neighbor_tol)
                    p_k[idx] = np.where(good[:, None], p, np.nan)
                    c_k[idx] = np.where(good, cf, c_k[idx])
                    st[idx] = np.where(good, 2, 0)
                    prev[idx[~good]] = pred[sel][~good]            # search there next time
        ok = np.isfinite(p_k[:, 0])
        if sm is not None and ok.any():
            im = sm.prepare(img)
            for kf in np.unique(key_of[ok]):
                idx = np.where(ok & (key_of == kf))[0]
                if kf not in key_prep:
                    key_prep[kf] = sm.prepare(key_imgs[kf])
                q, cq = sm.refine(key_prep[kf], im, key_pos[idx], p_k[idx], s.template, s.matching)
                good = np.isfinite(q[:, 0]) & (cq >= s.min_cc)
                p_k[idx[good]], c_k[idx[good]] = q[good], cq[good]
        pts[k], cc[k], status[k] = p_k, c_k, st
        prev[ok] = p_k[ok]
        if s.key_cc > 0:
            newkey = ok & (c_k < s.key_cc)
            if newkey.any():
                key_of[newkey] = k
                key_pos[newkey] = p_k[newkey]
                key_imgs[k] = img
            used = set(np.unique(key_of[valid]).tolist()) | {-1}
            for kk in list(key_imgs):
                if kk not in used:
                    del key_imgs[kk]
                    key_prep.pop(kk, None)
        done = k + 1
        if progress is not None:
            progress(done, S)
        if checkpoint is not None and done % max(1, int(checkpoint_every)) == 0 and done < S:
            checkpoint({"pts": pts, "cc": cc, "status": status, "done": done})
    return {"pts": pts, "cc": cc, "status": status, "done": done}


def track_all(jobs: list[dict | None], s: TrackSettings, neighbors=None, progress=None, cancel=None,
              threads: int | None = None, starts: list | None = None, checkpoint=None,
              checkpoint_every: int = 200) -> list[dict | None]:
    """Several cameras in parallel threads (OpenCV releases the GIL).
    jobs[c] = dict(files, frames, p0, ref_file) or None. progress(c, done, n);
    checkpoint(c, partial) every checkpoint_every photos (to save a partial result)."""
    out = [None] * len(jobs)
    threads = threads or max(1, min(len([j for j in jobs if j]), os.cpu_count() or 1))

    def one(c):
        j = jobs[c]
        if j is None:
            return
        out[c] = track_camera(j["files"], j["frames"], j["p0"], j["ref_file"], s, neighbors,
                              (lambda d, n, c=c: progress(c, d, n)) if progress else None, cancel,
                              None if starts is None else starts[c],
                              checkpoint=(lambda part, c=c: checkpoint(c, part)) if checkpoint else None,
                              checkpoint_every=checkpoint_every)
    with ThreadPoolExecutor(threads) as ex:
        for f in [ex.submit(one, c) for c in range(len(jobs))]:
            f.result()
    return out


def camera_name(folder: str) -> str:
    """'GoPro1_Left__moving_photos' -> 'GoPro1_Left' (double underscore separates)."""
    name = os.path.basename(os.path.normpath(folder))
    if name.lower().endswith(".txt"):                       # a photo list, see read_photo_list
        name = name[:-4]
    return name.split("__")[0]


def per_camera(text: str, C: int, default: str) -> list[str]:
    """One line per camera; a single line is used for every camera."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if not lines:
        return [default] * C
    if len(lines) == 1:
        return lines * C
    return (lines + [default] * C)[:C]


def build_jobs(folders: list[str], pattern: str, frames_text: str, ref_text: str, p0: np.ndarray) -> list:
    """Jobs for track_all: per camera (folder, '' = not used) the photos, the
    selected frames (1-based text) and the reference photo (1-based number)."""
    C = p0.shape[0]
    frames_l = per_camera(frames_text, C, "all")
    refs = per_camera(ref_text, C, "1")
    jobs = []
    for c in range(C):
        folder = folders[c] if c < len(folders) else ""
        if not folder or folder == "-":
            jobs.append(None)
            continue
        files = list_photos(folder, pattern)
        if not files:
            raise ValueError(f"camera {c + 1}: no photos in {folder}")
        try:
            r = int(refs[c]) - 1
        except ValueError:
            raise ValueError(f"camera {c + 1}: reference photo must be a number (1 = first)")
        if not 0 <= r < len(files):
            raise ValueError(f"camera {c + 1}: reference photo {r + 1} outside 1..{len(files)}")
        fr = parse_frames(frames_l[c], len(files))
        if not np.isfinite(p0[c]).any():
            jobs.append(None)
            continue
        jobs.append({"files": files, "frames": fr, "p0": p0[c], "ref_file": files[r]})
    return jobs


def assemble_trackset(names, set_sizes, grid_shapes, p0, jobs, results) -> dict:
    cams = []
    for j, r in zip(jobs, results):
        if j is None or r is None:
            cams.append(None)
            continue
        d = int(r.get("done", len(j["frames"])))
        cams.append({"ref_file": j["ref_file"], "files": [j["files"][i] for i in j["frames"]],
                     "frames": np.asarray(j["frames"], int), "pts": r["pts"], "cc": r["cc"],
                     "status": r["status"], "done": d})
    return {"names": list(names), "set_sizes": [int(n) for n in set_sizes], "grid_shapes": list(grid_shapes),
            "p0": np.asarray(p0, float), "cams": cams, "corrected": False, "motion": [None] * len(cams)}


def trackset_summary(ts: dict) -> list[str]:
    out = []
    for c, cam in enumerate(ts.get("cams", [])):
        name = ts["names"][c] if c < len(ts.get("names", [])) else f"camera {c + 1}"
        if cam is None:
            out.append(f"{name}: not tracked")
            continue
        valid = np.all(np.isfinite(ts["p0"][c]), 1)
        d = int(cam.get("done", len(cam["frames"])))
        ok = np.isfinite(cam["pts"][:d, valid, 0])
        cc = cam["cc"][:d, valid][ok]
        out.append(f"{name}: {d}/{len(cam['frames'])} photos, {int(valid.sum())} points, tracked "
                   f"{100 * ok.mean() if ok.size else 0:.1f}%, median quality {np.median(cc) if cc.size else 0:.2f}, "
                   f"neighbour fixes {int((cam['status'][:d] == 2).sum())}")
    return out


# ══ fixed reference points ═══════════════════════════════════════════════════

def _in_poly(poly, x, y) -> bool:
    return cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2), (float(x), float(y)), False) >= 0


def region_mask_test(regions: list[dict], x: float, y: float) -> bool:
    """Inside an include region and not inside an exclude region."""
    inc = [r for r in regions if r.get("kind") == "include"]
    exc = [r for r in regions if r.get("kind") == "exclude"]
    return any(_in_poly(r["poly"], x, y) for r in inc) and not any(_in_poly(r["poly"], x, y) for r in exc)


def detect_holes(gray: np.ndarray, box=None, min_area=250, max_area=5000) -> np.ndarray:
    """Dark round blobs (bolt holes of a reaction structure), centres (M, 2)."""
    x0, y0, x1, y1 = box if box is not None else (0, 0, gray.shape[1], gray.shape[0])
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(gray.shape[1], int(x1)), min(gray.shape[0], int(y1))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return np.zeros((0, 2))
    p = cv2.SimpleBlobDetector_Params()
    p.filterByColor, p.blobColor = True, 0
    p.filterByArea, p.minArea, p.maxArea = True, float(min_area), float(max_area)
    p.filterByCircularity, p.minCircularity = True, 0.6
    p.filterByInertia, p.minInertiaRatio = True, 0.35
    p.filterByConvexity, p.minConvexity = True, 0.85
    p.minThreshold, p.maxThreshold, p.thresholdStep = 10, 220, 8
    sub = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 0))
    kp = cv2.SimpleBlobDetector_create(p).detect(sub)
    return np.array([[k.pt[0] + x0, k.pt[1] + y0] for k in kp]).reshape(-1, 2)


def auto_points(gray: np.ndarray, regions: list[dict], holes=True, patches=True, max_points=80,
                min_dist=60.0, patch_step=160, min_std=12.0, margin=60) -> list[dict]:
    """Points inside the include regions (minus exclude regions): dark round
    holes first, then textured patches on a grid; at least min_dist px apart."""
    inc = [r for r in regions if r.get("kind") == "include"]
    if not inc:
        return []
    allp = np.concatenate([np.asarray(r["poly"], float) for r in inc])
    x0, y0 = allp.min(0)
    x1, y1 = allp.max(0)
    cand = []
    if holes:
        cand += [(x, y, "hole") for x, y in detect_holes(gray, (x0, y0, x1, y1))]
    if patches:
        h, w = gray.shape
        for y in np.arange(y0 + patch_step / 2, y1, patch_step):
            for x in np.arange(x0 + patch_step / 2, x1, patch_step):
                xi, yi = int(x), int(y)
                if margin <= xi < w - margin and margin <= yi < h - margin and \
                        gray[yi - 40:yi + 41, xi - 40:xi + 41].std() >= min_std:
                    cand.append((float(x), float(y), "patch"))
    out = []
    for x, y, kind in cand:
        if not region_mask_test(regions, x, y):
            continue
        if any(np.hypot(x - q["x"], y - q["y"]) < min_dist for q in out):
            continue
        out.append({"x": float(x), "y": float(y), "kind": kind, "use": True, "flag": ""})
        if len(out) >= max_points:
            break
    return out


def refine_pick(gray: np.ndarray, x: float, y: float, radius: int = 40) -> tuple[float, float, str]:
    """A picked point snaps to the centre of a dark round hole within radius px
    (else it stays where it was clicked)."""
    c = detect_holes(gray, (x - radius - 30, y - radius - 30, x + radius + 30, y + radius + 30), min_area=60)
    if len(c):
        d = np.hypot(c[:, 0] - x, c[:, 1] - y)
        i = int(np.argmin(d))
        if d[i] <= radius:
            return float(c[i, 0]), float(c[i, 1]), "hole"
    return float(x), float(y), "pick"


# ══ camera-motion models ═════════════════════════════════════════════════════

def undistort(K, D, px) -> np.ndarray:
    px = np.asarray(px, float)
    out = np.full(px.shape, np.nan)
    ok = np.all(np.isfinite(px), -1)
    if ok.any():
        out[ok] = cv2.undistortPointsIter(px[ok].reshape(-1, 1, 2), np.asarray(K, float), np.asarray(D, float),
                                          None, None, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)
                                          ).reshape(-1, 2)
    return out


def distort(K, D, n) -> np.ndarray:
    n = np.asarray(n, float)
    out = np.full(n.shape, np.nan)
    ok = np.all(np.isfinite(n), -1)
    if ok.any():
        X = np.c_[n[ok].reshape(-1, 2), np.ones(int(ok.sum()))]
        out[ok] = cv2.projectPoints(X, np.zeros(3), np.zeros(3), np.asarray(K, float),
                                    np.asarray(D, float))[0].reshape(-1, 2)
    return out


def apply_model(p, n, inverse=False) -> np.ndarray:
    """p = (rx, ry, rz[, ln s]); n (M, 2) normalised coordinates."""
    R, _ = cv2.Rodrigues(np.asarray(p[:3], float))
    s = float(np.exp(p[3])) if len(p) > 3 else 1.0
    n = np.asarray(n, float).reshape(-1, 2)
    if inverse:
        X = np.c_[n / s, np.ones(len(n))] @ R
    else:
        X = np.c_[n, np.ones(len(n))] @ R.T
    out = X[:, :2] / X[:, 2:]
    return out if inverse else s * out


def fit_frame(n0, nk, model: str, f: float, min_thr: float = 0.4):
    """Robust fit of one photo. Returns p (4,: rx ry rz ln s), inlier mask, residual (px)."""
    from scipy.optimize import least_squares
    ok = np.all(np.isfinite(nk), 1) & np.all(np.isfinite(n0), 1)
    if model == "none" or ok.sum() < (3 if model == "dR" else 4):
        e = np.linalg.norm(nk - n0, axis=1) * f
        return np.zeros(4), ok, e
    npar = 3 if model == "dR" else 4
    p = np.zeros(npar)
    keep = ok.copy()
    e = np.full(len(n0), np.nan)
    for _ in range(5):
        r = least_squares(lambda q: ((apply_model(q, n0[keep]) - nk[keep]) * f).ravel(), p, loss="soft_l1",
                          f_scale=0.3)
        p = r.x
        e = np.full(len(n0), np.nan)
        e[ok] = np.linalg.norm(apply_model(p, n0[ok]) - nk[ok], axis=1) * f
        thr = max(min_thr, 3 * 1.4826 * float(np.median(e[keep])))
        new = ok & (e < thr)
        if new.sum() < npar + 1 or (new == keep).all():
            break
        keep = new
    return np.r_[p, np.zeros(4 - npar)], keep, e


def fit_motion(K, D, fixed0, fixed_k, model: str = "dR+s", min_thr: float = 0.4) -> dict:
    """fixed0 (M, 2) reference pixels, fixed_k (S, M, 2) tracked pixels.
    Returns params (S, 4), inlier (S, M), resid (S, M) px, rms (S,) px."""
    f = float(np.asarray(K)[0, 0])
    n0 = undistort(K, D, fixed0)
    nk = undistort(K, D, fixed_k)
    S, M = nk.shape[:2]
    P = np.zeros((S, 4))
    inl = np.zeros((S, M), bool)
    res = np.full((S, M), np.nan)
    rms = np.full(S, np.nan)
    for k in range(S):
        p, keep, e = fit_frame(n0, nk[k], model, f, min_thr)
        P[k], inl[k], res[k] = p, keep, e
        if keep.any():
            rms[k] = float(np.sqrt(np.nanmean(e[keep] ** 2)))
    return {"params": P, "inlier": inl, "resid": res, "rms": rms, "model": model}


def correct_points(K, D, params, pts) -> np.ndarray:
    """pts (S, N, 2) tracked pixels -> where the camera of the reference photo would see them."""
    pts = np.asarray(pts, float)
    out = np.full(pts.shape, np.nan)
    n = undistort(K, D, pts)
    for k in range(len(pts)):
        ok = np.all(np.isfinite(n[k]), 1)
        if ok.any():
            out[k, ok] = distort(K, D, apply_model(params[k], n[k, ok], inverse=True))
    return out


def flag_fixed_points(resid: np.ndarray, inlier: np.ndarray, motion_signal: np.ndarray | None = None,
                      min_px: float = 0.5, corr_limit: float = 0.7) -> list[str]:
    """Per fixed point: '' (fine), 'inconsistent' (residual well above the others),
    'moves with load' (residual follows the measured motion), 'lost' (rarely tracked)."""
    S, M = resid.shape
    med = np.nanmedian(np.where(np.isfinite(resid), resid, np.nan), axis=0)
    typical = np.nanmedian(med) if np.isfinite(med).any() else 0.0
    flags = []
    for j in range(M):
        r = resid[:, j]
        okj = np.isfinite(r)
        if okj.mean() < 0.5:
            flags.append("lost")
            continue
        if med[j] > max(3 * typical, min_px):
            flags.append("inconsistent")
            continue
        if motion_signal is not None and okj.sum() > 5 and np.nanstd(r[okj]) > 1e-6:
            sig = np.asarray(motion_signal, float)[okj]
            if np.std(sig) > 1e-9:
                c = np.corrcoef(r[okj], np.abs(sig - np.median(sig)))[0, 1]
                if np.isfinite(c) and c > corr_limit and np.nanpercentile(r[okj], 95) > min_px:
                    flags.append("moves with load")
                    continue
        flags.append("")
    return flags


# ══ time ═════════════════════════════════════════════════════════════════════

def resample(t_src: np.ndarray, x_src: np.ndarray, t_dst: np.ndarray, method: str = "pchip",
             max_gap: float = 3.0, edge_hold: float = 0.0) -> np.ndarray:
    """x_src (S, ...) at t_src -> (len(t_dst), ...) at t_dst. NaN outside the
    photos, across gaps > max_gap s, and next to a missing sample. edge_hold > 0:
    outside the photos and in such gaps, the nearest photo's value when it is at most
    edge_hold s away (no extrapolation)."""
    from scipy.interpolate import PchipInterpolator
    t_src = np.asarray(t_src, float)
    t_dst = np.asarray(t_dst, float)
    order = np.argsort(t_src)
    t_src, x_src = t_src[order], np.asarray(x_src, float)[order]
    flat = x_src.reshape(len(t_src), -1)
    out = np.full((len(t_dst), flat.shape[1]), np.nan)
    if len(t_src) < 2:
        return out.reshape((len(t_dst),) + x_src.shape[1:])
    j = np.searchsorted(t_src, t_dst)
    bad = (j <= 0) | (j >= len(t_src))
    exact = np.isin(t_dst, t_src)
    jj = np.clip(j, 1, len(t_src) - 1)
    bad |= (t_src[jj] - t_src[jj - 1]) > max_gap
    bad &= ~exact
    finite = np.isfinite(flat)
    full = finite.all(0)

    def interp(cols, tt, xx):
        if method == "linear" or len(tt) < 3:
            return np.stack([np.interp(t_dst, tt, xx[:, q]) for q in range(xx.shape[1])], 1)
        return PchipInterpolator(tt, xx, axis=0, extrapolate=False)(t_dst)

    if full.any():
        out[:, full] = interp(None, t_src, flat[:, full])
        out[bad[:, None] & full[None, :]] = np.nan
    for q in np.where(~full)[0]:
        ok = finite[:, q]
        if ok.sum() < 2:
            continue
        v = interp(None, t_src[ok], flat[ok, q:q + 1])[:, 0]
        miss = ~ok[jj] | ~ok[jj - 1]
        v[(bad | miss) & ~exact] = np.nan
        out[:, q] = v
    if edge_hold > 0 and bad.any():
        i = np.flatnonzero(bad)
        k = np.where(np.abs(t_src[jj[i]] - t_dst[i]) < np.abs(t_src[jj[i] - 1] - t_dst[i]), jj[i], jj[i] - 1)
        near = np.abs(t_src[k] - t_dst[i]) <= edge_hold
        out[i[near]] = flat[k[near]]
    return out.reshape((len(t_dst),) + x_src.shape[1:])


def consistency_change(cams3: list, pts: np.ndarray, e0: np.ndarray) -> np.ndarray:
    """pts (C, S, N, 2) -> |dE| (S, C, N): change of each point's reprojection-error
    vector from the initial state (e0 (C, N, 2)); NaN where not all cameras see it."""
    from node_editor.nodes.stereo_triangulation_node import triangulate_views
    C, S, N = pts.shape[:3]
    out = np.full((S, C, N), np.nan)
    for k in range(S):
        _x, _r, er = triangulate_views(cams3, pts[:, k])
        d = np.linalg.norm(er - e0, axis=2)
        three = np.all(np.isfinite(pts[:, k, :, 0]), 0)
        out[k] = np.where(three[None], d, np.nan)
    return out


# ══ track-set files ══════════════════════════════════════════════════════════

PATHS_RELATIVE = "paths_relative"         # in the .npz: photo paths are relative to its folder


def _paths_to_file(arr: dict, folder: str) -> None:
    """Make the photo paths of the arrays relative to the folder of the
    .npz, so results and photos can be moved together (a photo on another
    drive keeps its absolute path)."""
    changed = False
    for k in [k for k in arr if re.fullmatch(r"c\d+_(files|ref_file)", k)]:
        old = [str(f) for f in np.ravel(arr[k])]
        new = [(project_paths.to_relative(f, folder) or f) if project_paths.is_absolute(f) else f for f in old]
        if new != old:
            arr[k] = np.array(new, dtype=str).reshape(np.shape(arr[k]))
            changed = True
    if changed:
        arr[PATHS_RELATIVE] = np.array(True)


def save_trackset(path: str, ts: dict) -> None:
    arr = {"names": np.array(ts.get("names", []), dtype=str),
           "set_sizes": np.asarray(ts.get("set_sizes", []), int),
           "grid_shapes": np.array([g if g is not None else (-1, -1) for g in ts.get("grid_shapes", [])], int
                                   ).reshape(-1, 2),
           "p0": np.asarray(ts["p0"], float), "corrected": np.array(bool(ts.get("corrected", False)))}
    for c, cam in enumerate(ts.get("cams", [])):
        if cam is None:
            continue
        for k in ("pts", "cc", "status", "frames"):
            arr[f"c{c}_{k}"] = np.asarray(cam[k])
        arr[f"c{c}_files"] = np.array(cam["files"], dtype=str)
        arr[f"c{c}_ref_file"] = np.array(cam["ref_file"], dtype=str)
        arr[f"c{c}_done"] = np.array(int(cam.get("done", len(cam["frames"]))))
    for c, m in enumerate(ts.get("motion") or []):
        if m is not None:
            arr[f"c{c}_motion"] = np.asarray(m, float)
    for k, v in (ts.get("extra") or {}).items():
        arr[f"x_{k}"] = np.asarray(v)
    _paths_to_file(arr, os.path.dirname(os.path.abspath(path)))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arr)
    os.replace(tmp, path)


def load_trackset(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    folder = os.path.dirname(os.path.abspath(path)) if PATHS_RELATIVE in z else None

    def full(f) -> str:
        return project_paths.to_absolute(str(f), folder) if folder and str(f) else str(f)

    names = [str(n) for n in z["names"]]
    ts = {"names": names, "set_sizes": [int(v) for v in z["set_sizes"]],
          "grid_shapes": [None if g[0] < 0 else [int(g[0]), int(g[1])] for g in z["grid_shapes"]],
          "p0": z["p0"], "corrected": bool(z["corrected"]), "cams": [], "motion": [], "extra": {}}
    C = z["p0"].shape[0]
    for c in range(C):
        if f"c{c}_pts" not in z:
            ts["cams"].append(None)
            ts["motion"].append(None)
            continue
        ts["cams"].append({"pts": z[f"c{c}_pts"], "cc": z[f"c{c}_cc"], "status": z[f"c{c}_status"],
                           "frames": z[f"c{c}_frames"], "files": [full(f) for f in z[f"c{c}_files"]],
                           "ref_file": full(z[f"c{c}_ref_file"]), "done": int(z[f"c{c}_done"])})
        ts["motion"].append(z[f"c{c}_motion"] if f"c{c}_motion" in z else None)
    for k in z.files:
        if k.startswith("x_"):
            ts["extra"][k[2:]] = z[k]
    return ts


def split_sets(arr: np.ndarray, set_sizes, axis: int) -> list[np.ndarray]:
    """Split the point axis of arr into the input sets."""
    edges = np.cumsum([0] + [int(n) for n in set_sizes])
    return [np.take(arr, np.arange(edges[i], edges[i + 1]), axis=axis) for i in range(len(set_sizes))]
