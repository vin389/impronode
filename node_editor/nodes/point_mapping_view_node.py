# node_editor/nodes/point_mapping_view_node.py
"""
Point Mapping View node: which point of one camera is which point of another
camera, drawn as lines between the photos. With hundreds of points the lines
hide each other, so of many lines with nearly the same two ends only one is
drawn. See HELP_TEXT; the grouping is field_render.group_lines.
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass

import cv2
import numpy as np

from node_editor import field_render as fr
from node_editor.field_view_ui import ViewNode
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.tracking_ui import Form, pin_table

HELP_TEXT = """\
Point Mapping View
==================
Shows the same calibration point (or mesh point) in the photos of several
cameras, connected by a line.

WHICH POINTS BELONG TOGETHER
  img_pts as one array (C, N, 2): row k is the same point in every camera
    (Surface Mesh Matcher, common points).
  img_pts as a list with one (N_c, 2) array per camera, with obj_pts as the
    same kind of list (Camera Calibration 2 imgPtss / objPtss): points with
    the same X, Y, Z belong together.

FEWER LINES
  Two lines are close when BOTH their ends are within 'end distance' of each
  other ('auto' chooses the distance from the density of the points). Where a
  line has at least 'lines per group' close lines (itself counted), one line
  is drawn for all of them. The densest places come first; where two groups
  meet, a group can be smaller. Example: lines per group 20 = where 20 or more
  lines run together, one is drawn.
  Lines in thinner areas are all drawn. A wrong mapping therefore stays
  visible: one of its ends is not where the ends of its neighbours are.
  Lines per group 1 = draw every line.
  'number at the line' writes how many lines it stands for.

LAYOUT
  Photos next to each other (row), below each other (column) or as a grid.
  'neighbours' connects 1-2, 2-3, 3-4; 'first camera' 1-2, 1-3, 1-4; 'all
  pairs' every pair; or give the pairs yourself: 1-3 2-4.

PHOTOS
  One file per line in the inspector (camParams order), or the 'files' pin,
  or the reference photos of a track set ('tracks' pin).
"""

LAYOUTS = ("row", "column", "grid")
PAIRS = ("neighbours", "first camera", "all pairs")
LINE_COLORS = ("by position", "by error", "by camera pair", "yellow", "white", "red", "cyan", "black")
FIXED = {"yellow": (0, 230, 255), "white": (255, 255, 255), "red": (40, 40, 230), "cyan": (255, 230, 0),
         "black": (0, 0, 0)}
PAIR_COLORS = ((40, 39, 214), (180, 119, 31), (44, 160, 44), (189, 103, 148), (14, 127, 255), (75, 86, 140))
HEAD = 46                                            # height of the title, px


@dataclass(frozen=True)
class Pair:
    a: int
    b: int
    ids: np.ndarray                                  # rows of the table of common points
    groups: list


class PointMappingViewNode(ViewNode):
    """Lines between the images of the same point in several cameras, thinned out."""

    NODE_TYPE = "point_mapping_view"
    DISPLAY_NAME = "Point Mapping View"
    SEARCH_KEYWORDS = ("mapping", "correspondence", "matches", "calibration points", "lines", "cameras", "epipolar",
                       "visualization")
    HELP_TEXT = HELP_TEXT
    PATHS = ("photos",)
    MY_DEFAULTS = {
        "photos": "", "layout": "row", "pairs": "neighbours", "width": "1800", "roi": "points", "dim": "0.2",
        "group": "5", "radius": "auto", "count": "0", "line_width": "2", "line_color": "by position", "alpha": "0.9",
        "marker": "circle", "marker_size": "11", "marker_width": "2", "hidden": "dots", "err_max": "auto",
        "fig_width": "190", "fig_dpi": "300",
    }
    MY_TIPS = {
        "photos": "Photo of each camera, one per line, in camParams order ('-' = none). Relative to the project "
                  "folder. Empty = from the 'files' or 'tracks' pin.",
        "layout": "Arrangement of the photos.\nRecommended: row for 2-3 cameras, grid for 4 and more.",
        "pairs": "Which cameras are connected: neighbours (1-2, 2-3 ...), first camera (1-2, 1-3 ...), all pairs, or "
                 "your own list such as 1-3 2-4 (camera numbers).\nRecommended: neighbours.",
        "width": "Width of the picture (px).\nRecommended: 1600-3000; zoom with the mouse wheel.\n"
                 "Too small: neighbouring points merge.\nToo large: slow.",
        "roi": "points: each photo cut to the area of its points. full: whole photos.",
        "dim": "Fades the photos to white, 0 = as they are, 1 = white.\nRecommended: 0.2-0.5, so that the lines stand "
               "out.\nToo small: lines are lost in a busy photo.\nToo large: the photo disappears.",
        "group": "Where at least this many lines have both ends close together, only one of them is drawn. 1 = draw "
                 "every line.\nRecommended: 5 for up to 200 points, 10-30 for more.\n"
                 "Too small: groups of a few lines already lose lines.\n"
                 "Too large: hardly any line is left out, the picture stays crowded.",
        "radius": "How close the ends must be, in % of the width of the shown part of each photo, or 'auto' "
                  "= so that about one line is left of every 'lines per group' lines (at most 10 %).\n"
                  "Recommended: auto; 2-6 to choose it yourself.\nToo small: no groups are found.\n"
                  "Too large: one line stands for a large area, local mistakes inside a group are not seen.",
        "count": "Writes at each drawn line how many lines it stands for (nothing for a single line).",
        "line_width": "Thickness of the lines (px).\nRecommended: 1-2.\nToo small: 0 = no lines.\n"
                      "Too large: lines cover the points.",
        "line_color": "by position: colour changes with the position in the first photo, so a line that crosses the "
                      "others is easy to see. by error: from pt_err (reprojection error in px, mean of both ends). "
                      "by camera pair, or one colour.\nRecommended: by position.",
        "alpha": "Opacity of lines and markers, 0-1.\nRecommended: 0.7-1.\nToo small: hard to see.\n"
                 "Too large: with many lines the photo is hidden.",
        "marker": "Shape of the markers at the two ends of a line.",
        "marker_size": "Diameter of the markers (px).\nRecommended: 7-13.\nToo small: ends cannot be found.\n"
                       "Too large: markers overlap.",
        "marker_width": "Line thickness of open markers (px).\nRecommended: 1-2.",
        "hidden": "What is shown for the points whose line is left out: a small dot, the full marker, or nothing.\n"
                  "Recommended: dots, so that every calibration point can still be seen.",
        "fig_width": "Printed width of 'Save figure' in mm.\nRecommended: 90 (one column) or 190 (two columns).\n"
                     "Too small: lines and names run together.\nToo large: the journal shrinks the figure.",
        "fig_dpi": "Resolution of 'Save figure' (dots per inch). Lines, markers and names grow with it, so the figure "
                   "looks like the picture on the right.\nRecommended: 300-600.\nToo small: coarse in print.\n"
                   "Too large: large files.",
        "err_max": "For 'by error': error (px) of the last colour, or 'auto' = the largest one.\n"
                   "Too small: many lines have the last colour.\nToo large: all lines look alike.",
    }
    PINS = [("in", "img_pts", "Image points: (C, N, 2) with row k = the same point in every camera (NaN = not seen), "
                              "or a list per camera (Camera Calibration 2 imgPtss, together with objPtss)."),
            ("in", "obj_pts", "Object points, a list per camera like img_pts (Camera Calibration 2 objPtss). Needed "
                              "when img_pts is a list: equal X, Y, Z = the same point."),
            ("in", "pt_err", "Optional: reprojection error per point (Camera Calibration 2 ptErrs), for 'by error'."),
            ("in", "files", "Optional: one photo path per camera (list, or one per line)."),
            ("in", "tracks", "Optional: track set; its reference photos are shown when no other photo is given, "
                             "and its mesh points when imgPts is not connected."),
            ("out", "image", "The picture last drawn, RGB."),
            ("out", "common", "(C, M, 2) the common points: row k is the same point in every camera, NaN = not "
                              "seen.")]

    def __init__(self, node_id, canvas):
        super().__init__(node_id, canvas)
        self._t: dict | None = None
        self._pairs: list = []

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("img_pts", PinType.ANY, "imgPts", optional=True), PinDef("obj_pts", PinType.ANY, "objPts", optional=True),
                    PinDef("pt_err", PinType.ANY, "ptErr", optional=True),
                    PinDef("files", PinType.ANY, "files", optional=True),
                    PinDef("tracks", PinType.ANY, "tracks", optional=True)],
            outputs=[PinDef("image", PinType.IMAGE, "image"), PinDef("common", PinType.ARRAY, "common")])

    # ── common points ─────────────────────────────────────────────────────
    @staticmethod
    def common_points(img_pts, obj_pts=None, pt_err=None):
        """-> image points (C, M, 2), errors (C, M); row k = one point."""
        if isinstance(img_pts, np.ndarray) and img_pts.dtype != object and img_pts.ndim == 3:
            P = np.asarray(img_pts, float)
            E = np.full(P.shape[:2], np.nan)
            if pt_err is not None:
                e = np.asarray(pt_err, float)
                if e.shape == E.shape:
                    E = e
            return P, E
        I = [None if p is None else np.asarray(p, float).reshape(-1, 2) for p in img_pts]
        same = len({len(p) for p in I if p is not None}) == 1
        if obj_pts is None:
            if not same:
                raise ValueError("img_pts has a different number of points per camera: connect obj_pts too")
            return PointMappingViewNode.common_points(np.stack([p if p is not None else np.full_like(next(
                q for q in I if q is not None), np.nan) for p in I]), None, pt_err)
        if isinstance(obj_pts, np.ndarray) and obj_pts.dtype != object and obj_pts.ndim == 2:
            obj_pts = [obj_pts] * len(I)
        rows: dict = {}
        E: dict = {}
        for c, p in enumerate(I):
            o = obj_pts[c] if c < len(obj_pts) else None
            if p is None or o is None:
                continue
            o = np.asarray(o, float).reshape(-1, 3)
            if len(o) != len(p):
                raise ValueError(f"camera {c + 1}: {len(p)} image points but {len(o)} object points")
            e = None if pt_err is None or c >= len(pt_err) or pt_err[c] is None else np.asarray(pt_err[c], float).ravel()
            for k in range(len(p)):
                if np.all(np.isfinite(o[k])) and np.all(np.isfinite(p[k])):
                    key = tuple(np.round(o[k], 6) + 0.0)
                    rows.setdefault(key, {})[c] = p[k]
                    if e is not None and len(e) == len(p):
                        E.setdefault(key, {})[c] = e[k]
        P, Q = np.full((len(I), len(rows), 2), np.nan), np.full((len(I), len(rows)), np.nan)
        for m, (key, seen) in enumerate(rows.items()):
            for c, uv in seen.items():
                P[c, m] = uv
                Q[c, m] = E.get(key, {}).get(c, np.nan)
        return P, Q

    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        ts = inputs.get("tracks")
        pts = inputs.get("img_pts")
        if pts is None and isinstance(ts, dict):
            pts = np.asarray(ts["p0"], float)                        # the mesh points of the reference photos
        if pts is None:
            self._t = None
            self._face_var.set("connect imgPts or tracks")
            self.set_status("missing", "#cc6666")
            return {}
        try:
            P, E = self.common_points(pts, inputs.get("obj_pts"), inputs.get("pt_err"))
            f = inputs.get("files")
            f = f.splitlines() if isinstance(f, str) else [] if f is None else [
                x if isinstance(x, str) else (x[0] if x is not None and len(x) else "") for x in f]
            if not f and isinstance(ts, dict):
                f = ["" if c is None else str(c["ref_file"]) for c in ts["cams"]]
            names = [str(n) for n in ts["names"]] if isinstance(ts, dict) else []
            names += [f"camera {c + 1}" for c in range(len(names), len(P))]
            self._t = {"P": P, "E": E, "files": f, "names": names[:len(P)]}
        except Exception as e:                                       # noqa: BLE001
            self._t = None
            self._error(e)
            return {}
        both = int((np.isfinite(P[..., 0]).sum(0) >= 2).sum())
        self._face_var.set(f"{len(P)} cameras, {P.shape[1]} points\n{both} seen by 2 or more")
        self.set_status("ok", "#2f6b3b")
        return {"image": self.picture_rgb(), "common": P}

    # ── drawing ───────────────────────────────────────────────────────────
    def cfg(self) -> dict:
        self._sync_texts()
        if self._t is None:
            raise ValueError("no points yet: connect imgPts or tracks")
        g = {k: v.get().strip() for k, v in self._vars.items()}
        for k, ok in (("layout", LAYOUTS), ("line_color", LINE_COLORS), ("marker", fr.MARKERS)):
            if g[k] not in ok:
                raise ValueError(f"{k}: unknown '{g[k]}'")
        out = dict(g, width=self._num("width", 200, 12000, integer=True), dim=self._num("dim", 0, 1),
                   group=self._num("group", 1, integer=True), 
                   line_width=self._num("line_width", 0, 50, integer=True), alpha=self._num("alpha", 0, 1),
                   marker_size=self._num("marker_size", 0, 200), marker_width=self._num("marker_width", 1, 50, True),
                   fig_width=self._num("fig_width", 20, 1000), fig_dpi=self._num("fig_dpi", 50, 1200, True),
                   count=g["count"] not in ("0", ""))
        out["radius"] = None if g["radius"].lower() in ("", "auto") else self._num("radius", 0, 100)
        out["err_max"] = None if g["err_max"].lower() in ("", "auto") else self._num("err_max", 1e-9)
        return out

    @staticmethod
    def camera_pairs(text: str, C: int) -> list:
        if text == "neighbours":
            return [(c, c + 1) for c in range(C - 1)]
        if text == "first camera":
            return [(0, c) for c in range(1, C)]
        if text in ("all pairs", "all"):
            return [(a, b) for a in range(C) for b in range(a + 1, C)]
        out = []
        for part in text.replace(",", " ").split():
            try:
                a, b = (int(v) - 1 for v in part.split("-"))
                if not (0 <= a < C and 0 <= b < C) or a == b:
                    raise ValueError
            except ValueError:
                raise ValueError(f"pairs: cannot use '{part}' (e.g. 1-2 2-3; there are {C} cameras)")
            out.append((a, b))
        if not out:
            raise ValueError("pairs: choose which cameras are connected")
        return out

    def _photo_files(self, C: int) -> list:
        own = [ln.strip() for ln in self._vars["photos"].get().splitlines() if ln.strip()]
        f = [None if ln == "-" else self._abs(ln) for ln in own] if own else [
            self._abs(p) if p else None for p in self._t["files"]]
        return (f + [None] * C)[:C]

    def save_figure(self, path: str) -> str:
        """The picture without title at the printed size -> .pdf, .tif or .png."""
        from PIL import Image
        cfg = self.cfg()
        width = int(round(cfg["fig_width"] / 25.4 * cfg["fig_dpi"]))
        z = width / cfg["width"]
        cfg.update(width=width, line_width=max(1, round(cfg["line_width"] * z)) if cfg["line_width"] else 0,
                   marker_size=cfg["marker_size"] * z, marker_width=max(1, round(cfg["marker_width"] * z)))
        img = self.render(cfg, z, False)
        if path.lower().endswith((".tif", ".tiff")):
            return fr.save_tiff(path, img, cfg["fig_dpi"])
        img = Image.fromarray(img[..., ::-1])
        if path.lower().endswith(".pdf"):
            img.save(path, resolution=cfg["fig_dpi"], quality=95)
        else:
            img.save(path, dpi=(cfg["fig_dpi"],) * 2)
        return path

    def _ask_figure(self) -> None:
        p = self.ask_save_as_filename("figure", parent=self._dlg_parent(), defaultextension=".tif", filetypes=[
            ("TIFF", "*.tif"), ("PDF", "*.pdf"), ("PNG", "*.png")])
        if p:
            self.save_figure(p)

    def render(self, cfg: dict, z: float = 1.0, title: bool = True) -> np.ndarray:
        """The picture (BGR); z enlarges the text."""
        P, E, names = self._t["P"], self._t["E"], self._t["names"]
        C = len(P)
        pairs = self.camera_pairs(cfg["pairs"], C)
        files = self._photo_files(C)
        shown = sorted({c for p in pairs for c in p})
        n = len(shown)
        cols = {"row": n, "column": 1, "grid": int(np.ceil(np.sqrt(n)))}[cfg["layout"]]
        gap = 8
        w = (cfg["width"] - gap * (cols - 1)) // cols
        tiles, rois = {}, {}
        for c in shown:
            ok = np.all(np.isfinite(P[c]), 1)
            size = fr.photo_size(files[c]) if files[c] else None
            if files[c] and size is None:
                raise ValueError(f"cannot read the photo {files[c]}")
            if cfg["roi"] == "full" and size:
                roi = (-0.5, -0.5, size[0] - 0.5, size[1] - 0.5)
            elif ok.any():
                a, b = P[c][ok].min(0), P[c][ok].max(0)
                m = max(0.06 * float((b - a).max()), 20.0)
                roi = (a[0] - m, a[1] - m, b[0] + m, b[1] + m)
                if size:                                             # not beyond the photo
                    roi = (max(roi[0], -0.5), max(roi[1], -0.5), min(roi[2], size[0] - .5), min(roi[3], size[1] - .5))
            else:
                roi = (0, 0, 100, 100)
            rois[c] = roi
        # in a row all photos get the same height, otherwise the same width
        asp = {c: (r[3] - r[1]) / (r[2] - r[0]) for c, r in rois.items()}
        if cfg["layout"] == "row":
            h = (cfg["width"] - gap * (n - 1)) / sum(1 / a for a in asp.values())
            tw = {c: max(20, int(h / asp[c])) for c in shown}
        else:
            tw = dict.fromkeys(shown, w)
        for c in shown:
            tiles[c] = fr.photo_view(files[c], rois[c], tw[c], "photo" if files[c] else "white", cfg["dim"])
        off, x, y, line_h = {}, 0, 0, 0
        for i, c in enumerate(shown):
            if i and i % cols == 0:
                x, y, line_h = 0, y + line_h + gap, 0
            off[c] = np.array([x, y], float)
            x += tw[c] + gap
            line_h = max(line_h, tiles[c][0].shape[0])
        H = y + line_h
        img = np.full((H, cfg["width"], 3), 255, np.uint8)
        Q = np.full(P.shape, np.nan)
        for c in shown:
            t, M = tiles[c]
            x0, y0 = off[c].astype(int)
            t = t[:, :cfg["width"] - x0]
            img[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
            q = fr.apply(M, P[c])
            inside = np.all(np.isfinite(q), 1)
            Q[c] = np.where(inside[:, None], q + off[c], np.nan)
        over, self._pairs = img.copy(), []
        hi = cfg["err_max"] or (float(np.nanmax(E)) if np.isfinite(E).any() else 1.0)
        if cfg["line_color"] == "by error" and not np.isfinite(E).any():
            raise ValueError("'by error' needs the pt_err pin")
        total = drawn = 0
        labels, used = [], []
        for ip, (a, b) in enumerate(pairs):
            ids = np.nonzero(np.all(np.isfinite(P[a]), 1) & np.all(np.isfinite(P[b]), 1))[0]
            wa, wb = (rois[c][2] - rois[c][0] for c in (a, b))
            rad = fr.auto_radius(P[a][ids], P[b][ids], wa, wb, cfg["group"]) if cfg["radius"] is None else (
                cfg["radius"] / 100)
            used.append(rad)
            groups = fr.group_lines(P[a][ids], P[b][ids], rad * wa, rad * wb, cfg["group"])
            self._pairs.append(Pair(a, b, ids, groups))
            total, drawn = total + len(ids), drawn + len(groups)
            col = self._colours(cfg, P[a], ids, rois[a], ip, np.nanmean(np.stack([E[a], E[b]]), 0)
                                if np.isfinite(E).any() else None, hi)
            if cfg["hidden"] != "nothing":
                for i, g in groups:
                    for j in g[g != i]:
                        for c in (a, b):
                            fr.draw_marker(over, Q[c, ids[j]], cfg["marker"] if cfg["hidden"] == "markers" else "disc",
                                           cfg["marker_size"] if cfg["hidden"] == "markers" else 3 * z, col[j],
                                           cfg["marker_width"])
            for i, g in sorted(groups, key=lambda z: -len(z[1])):   # single lines (possible mistakes) on top
                p, q = Q[a, ids[i]], Q[b, ids[i]]
                if cfg["line_width"]:
                    cv2.line(over, *(tuple(int(round(v * 16)) for v in e) for e in (p, q)), col[i], cfg["line_width"],
                             cv2.LINE_AA, 4)
                for e in (p, q):
                    fr.draw_marker(over, e, cfg["marker"], cfg["marker_size"], col[i], cfg["marker_width"])
                if cfg["count"] and len(g) > 1:
                    labels.append((p, len(g)))
        img = fr.blend(img, over, cfg["alpha"])
        for p, m in labels:
            for cl, th in (((255, 255, 255), 3), ((20, 20, 20), 1)):
                fr.text(img, str(m), p[0] + cfg["marker_size"] / 2 + 2 * z, p[1] - 3 * z, 0.42 * z, cl,
                        max(1, round(th * z)))
        for c in shown:
            for cl, th in (((255, 255, 255), 4), ((20, 20, 20), 1)):
                fr.text(img, f"{c + 1}: {names[c]}", off[c][0] + 8 * z, off[c][1] + 20 * z, 0.55 * z, cl,
                        max(1, round(th * z)))
        if not title:
            return img
        few = cfg["group"] > 1
        sub = (f"one line for {cfg['group']} or more lines whose ends are within {' / '.join(f'{100 * r:.1f}' for r in used)} % "
               "of the photo width" if few else "every line is drawn")
        self._info_var.set(f"{total} mappings, {drawn} lines drawn\n" + "\n".join(
            f"{p.a + 1}-{p.b + 1}: {len(p.ids)} mappings, {len(p.groups)} lines, largest group "
            f"{max((len(g) for _i, g in p.groups), default=0)}" for p in self._pairs))
        return fr.compose(img, f"Point mapping: {total} mappings, {drawn} lines drawn", subtitle=sub)

    @staticmethod
    def _colours(cfg, Pa, ids, roi, ip, err, hi) -> list:
        kind = cfg["line_color"]
        if kind in FIXED:
            return [FIXED[kind]] * len(ids)
        if kind == "by camera pair":
            return [PAIR_COLORS[ip % len(PAIR_COLORS)]] * len(ids)
        if kind == "by error":
            col = fr.colours(err[ids], 0, hi, "turbo")
        else:                                                        # hue along x, lightness along y
            u = (Pa[ids] - [roi[0], roi[1]]) / [roi[2] - roi[0], roi[3] - roi[1]]
            hsv = np.stack([np.clip(u[:, 0], 0, 1) * 150, np.full(len(ids), 230.0),
                            255 - 90 * np.clip(u[:, 1], 0, 1)], 1).astype(np.uint8)
            col = cv2.cvtColor(hsv[None], cv2.COLOR_HSV2BGR)[0] if len(ids) else np.zeros((0, 3), np.uint8)
        return [tuple(int(v) for v in x) for x in col]

    def draw(self) -> None:
        try:
            img = self.render(self.cfg())
        except Exception as e:                                       # noqa: BLE001
            bad = np.full((120, 900, 3), 255, np.uint8)
            fr.text(bad, str(e)[:110], 12, 60, 0.5, (0, 0, 190))
            self._show_picture(bad)
            self._picture = None
            return
        self._show_picture(img)
        self._push()

    # ── inspector ─────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        pane = tk.PanedWindow(parent, orient="horizontal", sashwidth=5)
        pane.pack(fill="both", expand=True)
        left, right = tk.Frame(pane), tk.Frame(pane)
        pane.add(left, minsize=360)
        pane.add(right, minsize=400)
        T, V, f = self.MY_TIPS, self._vars, Form(left)
        f.section("Photos", "Photos and their arrangement.")
        self._texts["photos"] = f.text(V["photos"], T["photos"], height=4)
        f.combo("layout", V["layout"], LAYOUTS, T["layout"], self.draw)
        f.combo("connect", V["pairs"], PAIRS, T["pairs"], self.draw).configure(state="normal")
        f.combo("photo part", V["roi"], ("points", "full"), T["roi"], self.draw)
        f.entry("picture width px", V["width"], T["width"], on_enter=self.draw)
        f.entry("fade photo 0..1", V["dim"], T["dim"], on_enter=self.draw)
        f.section("Fewer lines", "One line for many lines that run together.")
        f.combo("lines per group", V["group"], ("1", "5", "10", "20", "30", "50"), T["group"],
                self.draw).configure(state="normal")
        f.entry("end distance %", V["radius"], T["radius"], on_enter=self.draw)
        f.combo("left-out points", V["hidden"], ("dots", "markers", "nothing"), T["hidden"], self.draw)
        f.check("number at the line", V["count"], T["count"], self.draw)
        f.section("Lines and markers")
        f.entry("line width px", V["line_width"], T["line_width"], on_enter=self.draw)
        f.combo("line colour", V["line_color"], LINE_COLORS, T["line_color"], self.draw)
        f.entry("largest error px", V["err_max"], T["err_max"], on_enter=self.draw)
        f.combo("marker", V["marker"], fr.MARKERS, T["marker"], self.draw)
        f.entry("marker size px", V["marker_size"], T["marker_size"], on_enter=self.draw)
        f.entry("marker line px", V["marker_width"], T["marker_width"], on_enter=self.draw)
        f.entry("opacity 0..1", V["alpha"], T["alpha"], on_enter=self.draw)
        f.entry("figure width mm", V["fig_width"], T["fig_width"])
        f.entry("figure dpi", V["fig_dpi"], T["fig_dpi"])
        f.buttons([("Save figure ...", lambda: self._safe(self._ask_figure),
                    "The picture without title at the printed size, for a publication: TIFF, PDF or PNG.")])
        f.buttons([("Draw", self.draw, "Draw the picture again with the settings above and send it to the 'image' "
                                       "output."),
                   ("Save picture ...", lambda: self._safe(self._save_png), "Save the picture as PNG or JPEG."),
                   ("Help", self._help, "How the lines are chosen.")])
        f.info(self._info_var, "Number of mappings and of drawn lines per camera pair.")
        pin_table(left, self.PINS).grid(row=f.row, column=0, columnspan=3, sticky="we", pady=4)
        left.columnconfigure(1, weight=1)
        self._make_view(right)
        self._view.canvas.after(100, self.draw)
