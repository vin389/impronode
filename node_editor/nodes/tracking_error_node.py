# node_editor/nodes/tracking_error_node.py
"""
Tracking Error node: how good the tracked points of a Surface Mesh Tracker
are, drawn over the photos (colours, arrows), with statistics over time and
video. See HELP_TEXT; formulas in node_editor/surface_field_engine.py.
"""

from __future__ import annotations

import numpy as np

from node_editor import cam_params as cp
from node_editor import surface_field_engine as sf
from node_editor.field_view_ui import COMMON_PINS, FieldViewNode, Quantity
from node_editor.pin_types import PinDef, PinSchema, PinType

HELP_TEXT = """\
Tracking Error
==============
Shows how reliable the points of a Surface Mesh Tracker are, on the photos
themselves. The true positions are unknown, so four different signs of an
error are offered; a wrong match normally shows in several of them.

QUANTITIES
  neighbour deviation (px)  the point's displacement minus the plane fitted
      to the displacements of its up to 8 mesh neighbours (the point itself
      left out). Smooth motion, rotation and uniform strain give 0. A wrong
      or noisy match does not. Real local deformation (a buckle, a crack, a
      bolt head) also shows: look at the photo. Arrows: direction.
      Pure noise s gives about 1.06 s inside the mesh.
  time jitter (px)          the position minus the middle of the positions one
      photo before and after, scaled so that random noise of size s gives s.
      Real acceleration (load reversal) also shows, as the same value over
      the whole surface.
  1 - match quality         1 - ZNCC of the template matching: 0 = identical.
      Grows when the surface changes (paint, light, rotation, buckling).
  not tracked (%)           0 = tracked, 50 = corrected by the neighbour
      check, 100 = failed. With 'mean over time' = share of lost photos.
  displacement (px)         motion from the reference photo, for orientation.

USE
  1. Connect 'tracks' (Surface Mesh Tracker, or tracks_out of Camera Motion
     Correction: then the shaking of the camera is not part of the result).
  2. Choose the camera, move the slider.
  3. Analyze: table per camera, curve over time, maps 'over time'.
  4. Save video: one picture per selected row at the given fps.
  Points without a mesh (no grid_shape) have no neighbour deviation.

VIEW 'flat'
  Every mesh node is one unit wide; several meshes are drawn side by side,
  turned as in the photo.
"""


class TrackingErrorNode(FieldViewNode):
    """Error signs of tracked mesh points, drawn over the photos."""

    NODE_TYPE = "tracking_error"
    DISPLAY_NAME = "Tracking Error"
    SEARCH_KEYWORDS = ("tracking", "error", "quality", "ZNCC", "noise", "jitter", "outlier", "pcolor", "quiver",
                       "color map", "heat map", "video", "animation", "visualization")
    HELP_TEXT = HELP_TEXT
    ROW_NAME = "photo"
    FIRST = "neighbour"
    QUANTITIES = {
        "neighbour": Quantity("neighbour deviation", "px", vector=True, cmap="turbo",
                              tip="displacement minus the plane through the neighbours' displacements."),
        "jitter": Quantity("time jitter", "px", vector=True, cmap="turbo",
                           tip="position minus the middle of the photos before and after."),
        "quality": Quantity("1 - match quality", "", cmap="viridis", tip="1 - ZNCC of the template matching."),
        "lost": Quantity("not tracked", "%", cmap="Reds", tip="0 tracked, 50 neighbour fix, 100 failed."),
        "disp": Quantity("displacement", "px", vector=True, cmap="viridis",
                         tip="motion from the reference photo."),
    }
    PINS = [("in", "tracks", "Track set of Surface Mesh Tracker (tracks) or Camera Motion Correction (tracks_out; "
                             "recommended, the camera's own motion is then removed)."),
            ("in", "cam_params", "Optional (C, 17 + n): with tracks_out, needed to put the corrected points back at "
                                 "their place on each photo (without it they can be some px beside it)."),
            ("in", "photo_t", COMMON_PINS["photo_t"]), ("in", "names", COMMON_PINS["names"]),
            ("out", "image", "The picture last drawn, RGB (e.g. for Image Save)."),
            ("out", "point_err", "(C, N) RMS over time per camera and point, after Analyze.")]

    def __init__(self, node_id, canvas):
        super().__init__(node_id, canvas)
        self._ts = None
        self._look = sf.PhotoLookup()
        self._cams: list = []
        self._seen: tuple = ()

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("tracks", PinType.ANY, "tracks"),
                    PinDef("cam_params", PinType.ARRAY, "camParams", optional=True),
                    PinDef("photo_t", PinType.ARRAY, "photo_t", optional=True),
                    PinDef("names", PinType.STRING, "names", optional=True)],
            outputs=[PinDef("image", PinType.IMAGE, "image"), PinDef("point_err", PinType.ARRAY, "point_err")])

    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        ts = inputs.get("tracks")
        if not isinstance(ts, dict) or "cams" not in ts:
            self._ts = None
            self.new_data()
            self._face_var.set("connect tracks")
            self.set_status("missing", "#cc6666")
            return {}
        try:
            seen = tuple(id(inputs.get(k)) for k in ("tracks", "cam_params", "photo_t", "names")) + (
                self._vars["timeline_csv"].get(),)
            if seen != self._seen or self._ts is not ts:
                rows = cp.split(inputs.get("cam_params"))
                cams = [None if r is None else cp.unpack(r) for r in rows]
                self._cams = [None if q is None else (q["K"], q["D"]) for q in cams]
                self._look = sf.PhotoLookup(ts, self.photo_times(inputs))
                self._ts, self._seen = ts, seen
                self._keep = list(inputs.values())                   # the ids stay valid
                self.new_data()
        except Exception as e:                                       # noqa: BLE001
            self._error(e)
            return {}
        n = [self.n_rows(c) for c in range(self.n_cams())]
        self._face_var.set(f"{len(n)} cameras, {sum(self.set_sizes())} points\nphotos {min(n)} .. {max(n)}")
        self.set_status("ok", "#2f6b3b")
        out = {"image": self.picture_rgb()}
        if self._stats:
            out["point_err"] = np.stack([a["maps"]["RMS over time"] for a in self._stats["cams"].values()])
        return out

    # data
    def n_cams(self) -> int:
        return 0 if self._ts is None else len(self._ts["cams"])

    def cam_names(self) -> list:
        nm = list(self._ts["names"]) if self._ts else []
        return [str(nm[c]) if c < len(nm) else f"camera {c + 1}" for c in range(self.n_cams())]

    def n_rows(self, c: int) -> int:
        cam = self._look.cam(c)
        return 0 if cam is None else int(cam.get("done", len(cam["files"])))

    def row_time(self, c: int, k: int):
        t = self._look.times[c] if c < len(self._look.times) else None
        return None if t is None or not np.isfinite(t[k]) else float(t[k])

    def mesh_shapes(self) -> list:
        return [None if g is None or int(g[0]) * int(g[1]) != int(n) else (int(g[0]), int(g[1]))
                for g, n in zip(self._ts["grid_shapes"], self._ts["set_sizes"])]

    def set_sizes(self) -> list:
        return [int(n) for n in self._ts["set_sizes"]] if self._ts else []

    def values(self, cfg: dict, k: int):
        c, key = cfg["c"], cfg["quantity"]
        cam, p0 = self._look.cam(c), np.asarray(self._ts["p0"][c], float)
        seen = np.all(np.isfinite(p0), 1)
        pts = np.asarray(cam["pts"][k], float)
        if key == "quality":
            v = 1 - np.asarray(cam["cc"][k], float)
            return np.where(seen & np.isfinite(pts[:, 0]), v, np.nan), None
        if key == "lost":
            st = np.asarray(cam["status"][k])
            v = np.select([st == 2, np.isfinite(pts[:, 0])], [50.0, 0.0], 100.0)
            return np.where(seen, v, np.nan), None
        if key == "jitter":
            if k == 0 or k + 1 >= self.n_rows(c):
                d = np.full(pts.shape, np.nan)
            else:
                d = sf.time_jitter(cam["pts"][k - 1], pts, cam["pts"][k + 1])
        else:
            d = pts - p0
            if key == "neighbour":
                e, parts = 0, []
                for n, g in zip(self.set_sizes(), self.mesh_shapes()):
                    parts.append(np.full((n, 2), np.nan) if g is None else sf.neighbour_deviation(d[e:e + n], g))
                    e += n
                d = np.concatenate(parts)
        return np.linalg.norm(d, axis=1), d

    def photo_points(self, cfg: dict, k: int):
        c = cfg["c"]
        cam = self._look.cam(c)
        p = np.asarray(cam["pts"][k], float)
        if cfg["quantity"] == "lost" or cfg["stat"] != "this time":
            # show the lost points where they are expected: initial position + typical motion of the others
            p0 = np.asarray(self._ts["p0"][c], float)
            d = p - p0
            ok = np.isfinite(d[:, 0])
            p = np.where(np.isfinite(p), p, p0 + (np.median(d[ok], 0) if ok.any() else 0))
        return self._look.to_photo(c, k, p, self._cams[c] if c < len(self._cams) else None)

    def photo_file(self, cfg: dict, k: int):
        return self._look.path(cfg["c"], k)

    def flat_points(self, cfg: dict):
        out, x = [], 0.0
        for n, g in zip(self.set_sizes(), self.mesh_shapes()):
            if g is None:
                raise ValueError("the flat view needs meshes (grid_shape at the tracker)")
            out.append(sf.index_grid(g).reshape(-1, 2) + [x, 0])
            x += g[1] + 1
        q = np.concatenate(out)
        # as in the photo of this camera: not mirrored, not upside down
        p0, e, d = np.asarray(self._ts["p0"][cfg["c"]], float), 0, []
        for n, g in zip(self.set_sizes(), self.mesh_shapes()):
            r = p0[e:e + n].reshape(*g, 2)
            d.append([np.nansum(np.diff(r[..., 0], axis=1)), np.nansum(np.diff(r[..., 1], axis=0))])
            e += n
        return q * np.where(np.sum(d, 0) < 0, -1, 1)

    def note(self, cfg: dict, k: int) -> str:
        import os
        return os.path.basename(self._look.path(cfg["c"], k) or "")
