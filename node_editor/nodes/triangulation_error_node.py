# node_editor/nodes/triangulation_error_node.py
"""
Triangulation Error node: how well the viewing rays of the cameras meet.
Reprojection errors (cv2.projectPoints) and 3D errors of every point, drawn
over the photos or on the flattened surface, a 3D view of the rays, the
statistics over time and videos. See HELP_TEXT; formulas in
node_editor/surface_field_engine.py.
"""

from __future__ import annotations

import tkinter as tk

import cv2
import numpy as np

from node_editor import field_render as fr
from node_editor import surface_field_engine as sf
from node_editor.field_view_ui import COMMON_PINS, FieldViewNode, Quantity, clock
from node_editor.pin_types import PinDef, PinSchema, PinType

N_SETS = 3
CAMERA_COLORS = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf")

HELP_TEXT = """\
Triangulation Error
===================
A point seen by several cameras lies on one viewing ray per camera. With
perfect data the rays meet in one point. In reality they pass each other
inside a small space. The 3D point is placed where the sum of the squared
reprojection errors (px) of all cameras is smallest; any 2 or more cameras
are used. This node shows what is left.

PER CAMERA
  reprojection error (px)  cv2.projectPoints(3D point) - measured point, with
      arrows. Neighbouring arrows in the same direction = calibration or
      synchronisation error; random directions = tracking noise.
  ray misses the point by  the same in space: distance between the 3D point
      and the ray of this camera, in the unit of the calibration (mm).
  shift without this camera  how far the 3D point moves when this camera is
      left out (needs 3 cameras). A camera with much larger values than the
      others disagrees with them, or it alone carries the depth.
FOR ALL CAMERAS TOGETHER
  RMS reprojection error (px)
  position uncertainty     longest half axis of the 1-sigma ellipsoid, from
      the directions of the rays and the pixel noise.
  largest ray angle (deg)  small angles give a poor depth.
  cameras used

INITIAL ERROR
  'remove initial error': each camera's reprojection error in the initial
  state is taken off in every row. The initial state is img_pts_0_1..3 when
  connected (Surface Mesh Matcher imgPts), otherwise the first row in which
  all cameras see the surface. What remains is the change during the test, which is what
  matters for displacements; the constant part comes from the calibration.
  Off = the full error including the calibration.
  Note that 2 cameras can agree and still be wrong together: only 3 or more
  cameras check each other fully.

3D VIEWS
  3D scene     cameras, surface points in the colours of the quantity, and
               the rays to the chosen point.
  3D close-up  the space around the chosen point, some mm wide: one line per
               ray, a dot where it passes nearest to the 3D point, small
               crosses in the middle between two rays, and the 1-sigma
               ellipsoid (grey). The table lists the numbers per camera.
  Choose the point with a click in the 'photo' or 'flat' view (nearest point)
  or by its number. '3D window' opens a view that turns with the mouse; its
  direction is then used for pictures and videos.
"""


class TriangulationErrorNode(FieldViewNode):
    """Reprojection and ray-intersection errors of triangulated mesh points."""

    NODE_TYPE = "triangulation_error"
    DISPLAY_NAME = "Triangulation Error"
    SEARCH_KEYWORDS = ("triangulation", "reprojection", "projectPoints", "error", "rays", "intersection", "epipolar",
                       "uncertainty", "pcolor", "quiver", "color map", "3D", "video", "animation", "visualization")
    HELP_TEXT = HELP_TEXT
    FIRST = "reproj"
    VIEWS = ("photo", "flat", "3D scene", "3D close-up")
    FILL, LINE, INK = "#f4efff", "#7d64b8", "#5d478f"
    QUANTITIES = {
        "reproj": Quantity("reprojection error", "px", vector=True, cmap="turbo",
                           tip="projected 3D point minus measured point, this camera."),
        "miss": Quantity("ray misses the point by", "mm", cmap="turbo",
                         tip="distance between the 3D point and this camera's ray."),
        "shift": Quantity("shift without this camera", "mm", cmap="turbo",
                          tip="motion of the 3D point when this camera is left out."),
        "rms": Quantity("RMS reprojection error", "px", cmap="turbo", tip="over all cameras that see the point."),
        "sigma": Quantity("position uncertainty", "mm", cmap="viridis",
                          tip="longest half axis of the 1-sigma ellipsoid."),
        "angle": Quantity("largest ray angle", "deg", cmap="viridis", tip="largest angle between two rays."),
        "n_cam": Quantity("cameras used", "", cmap="viridis", tip="number of cameras that see the point."),
    }
    MY_DEFAULTS = {"remove_initial": "1", "noise_px": "auto", "point": "auto", "box": "auto", "elev": "20",
                   "azim": "-60"}
    MY_TIPS = {
        "remove_initial": "Takes each camera's reprojection error of the initial state (img_pts_0_1..3, or the first "
                          "row in which all cameras see the surface) off in every row.\nRecommended: on to judge displacements and strains, off to judge the "
                          "calibration.",
        "noise_px": "Pixel noise (1 sigma) for 'position uncertainty', or 'auto' = from the reprojection errors of "
                    "each point itself.\nRecommended: a number (e.g. 0.1, the time jitter of the Tracking Error "
                    "node) to compare camera layouts; auto to see the real disagreement.\n"
                    "Too small: the uncertainty looks better than it is.\nToo large: the opposite.",
        "point": "Number of the point for the 3D views (1 = first point of the first mesh), 'auto' = the point in "
                 "the middle. A click in the photo or flat view chooses the nearest point.",
        "box": "Half width of the 3D close-up in the unit of the calibration (mm), or 'auto'.\n"
               "Recommended: auto for one picture; a fixed value (e.g. 1) to compare points and for videos.\n"
               "Too small: the rays lie outside.\nToo large: the rays seem to meet in one point.",
        "elev": "Viewing direction of the 3D views: height angle in degrees (as in matplotlib). Turning the 3D "
                "window sets it.",
        "azim": "Viewing direction of the 3D views: angle around the vertical axis in degrees. Turning the 3D "
                "window sets it.",
    }
    PINS = [("in", "cam_params", "Calibration (C, 17 + n), one row per camera, with poses."),
            ("in", "img_pts_1..3", "Image points of up to 3 meshes, (S, C, N, 2) for S times (Time Resample "
                                   "img_pts_1..3) or (C, N, 2) for one state; NaN = not seen."),
            ("in", "img_pts_0_1..3", "Optional: (C, N, 2) image points of the initial state, Surface Mesh Matcher "
                                     "imgPts, for 'remove initial error'."),
            ("in", "grid_shape_1..3", "Rows, cols of each mesh, for coloured cells and the flat view."),
            ("in", "t", "Optional: (S,) times in seconds, Time Resample 't'."),
            ("in", "tracks", COMMON_PINS["tracks"]), ("in", "photo_t", COMMON_PINS["photo_t"]),
            ("in", "names", COMMON_PINS["names"]),
            ("out", "image", "The picture last drawn, RGB (e.g. for Image Save)."),
            ("out", "point_err", "(C, N) RMS over time per camera and point, after Analyze.")]

    def __init__(self, node_id, canvas):
        super().__init__(node_id, canvas)
        self._d: dict | None = None
        self._seen: tuple = ()
        self._win = None

    def get_pin_schema(self) -> PinSchema:
        ins = [PinDef("cam_params", PinType.ARRAY, "camParams")]
        ins += [PinDef(f"img_pts_{i}", PinType.ARRAY, f"img_pts_{i}", optional=i > 1) for i in range(1, N_SETS + 1)]
        ins += [PinDef(f"img_pts_0_{i}", PinType.ARRAY, f"img_pts_0_{i}", optional=True) for i in range(1, N_SETS + 1)]
        ins += [PinDef(f"grid_shape_{i}", PinType.ARRAY, f"grid_shape_{i}", optional=True)
                for i in range(1, N_SETS + 1)]
        ins += [PinDef("t", PinType.ARRAY, "t", optional=True), PinDef("tracks", PinType.ANY, "tracks", optional=True),
                PinDef("photo_t", PinType.ARRAY, "photo_t", optional=True),
                PinDef("names", PinType.STRING, "names", optional=True)]
        return PinSchema(inputs=ins, outputs=[PinDef("image", PinType.IMAGE, "image"),
                                              PinDef("point_err", PinType.ARRAY, "point_err")])

    # ── inputs ────────────────────────────────────────────────────────────
    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        if inputs.get("cam_params") is None or inputs.get("img_pts_1") is None:
            self._d = None
            self.new_data()
            self._face_var.set("connect camParams and img_pts_1")
            self.set_status("missing", "#cc6666")
            return {}
        try:
            seen = tuple(id(v) for _k, v in sorted(inputs.items())) + (self._vars["timeline_csv"].get(),)
            if seen != self._seen or self._d is None:
                self._d = self._read(inputs)
                self._keep = list(inputs.values())                   # the ids stay valid
                self._seen = seen
                self.new_data()
        except Exception as e:                                       # noqa: BLE001
            self._d = None
            self._error(e)
            return {}
        d = self._d
        self._face_var.set(f"{len(d['cams'])} cameras, {sum(d['sizes'])} points\n{d['S']} time(s)")
        self.set_status("ok", "#2f6b3b")
        out = {"image": self.picture_rgb()}
        if self._stats:
            out["point_err"] = np.stack([a["maps"]["RMS over time"] for a in self._stats["cams"].values()])
        return out

    def _read(self, inputs: dict) -> dict:
        cams = sf.cams_of(inputs["cam_params"])
        pts, shapes, p0 = [], [], []
        for i in range(1, N_SETS + 1):
            p = inputs.get(f"img_pts_{i}")
            if p is None:
                continue
            p = np.asarray(p, float)
            p = p[None] if p.ndim == 3 else p
            if p.ndim != 4 or p.shape[1] != len(cams) or p.shape[3] != 2:
                raise ValueError(f"img_pts_{i}: (S, C, N, 2) or (C, N, 2) with C = {len(cams)}; got {p.shape}")
            if pts and len(p) != len(pts[0]):
                raise ValueError(f"img_pts_{i} has {len(p)} times, img_pts_1 {len(pts[0])}")
            q = inputs.get(f"img_pts_0_{i}")
            if q is not None and np.shape(q) != p.shape[1:]:
                raise ValueError(f"img_pts_0_{i} must be {p.shape[1:]}; got {np.shape(q)}")
            p0.append(None if q is None else np.asarray(q, float))
            g = inputs.get(f"grid_shape_{i}")
            g = None if g is None else tuple(int(round(float(v))) for v in np.asarray(g, float).ravel()[:2])
            pts.append(p)
            shapes.append(g if g is not None and len(g) == 2 and g[0] * g[1] == p.shape[2] else None)
        S = len(pts[0])
        first = 0
        if any(q is None for q in p0):
            first = sf.first_complete(np.concatenate(pts, axis=2))
            p0 = [p[first] if q is None else q for p, q in zip(pts, p0)]
        t = inputs.get("t")
        t = None if t is None else np.asarray(t, float).ravel()
        if t is not None and len(t) != S:
            raise ValueError(f"t has {len(t)} values, the points {S} times")
        ts = inputs.get("tracks")
        ts = ts if isinstance(ts, dict) and "cams" in ts else None
        names = [str(n) for n in ts["names"]] if ts else []
        names += [f"camera {c + 1}" for c in range(len(names), len(cams))]
        return {"cams": cams, "pts": pts, "shapes": shapes, "sizes": [p.shape[2] for p in pts], "S": S, "t": t,
                "p0": np.concatenate(p0, axis=1),
                "names": names[:len(cams)], "look": sf.PhotoLookup(ts, self.photo_times(inputs) if ts else None)}

    def n_cams(self) -> int:
        return len(self._d["cams"]) if self._d else 0

    def cam_names(self) -> list:
        return self._d["names"]

    def n_rows(self, c: int) -> int:
        return self._d["S"] if self._d else 0

    def row_time(self, c: int, k: int):
        return None if self._d["t"] is None or not np.isfinite(self._d["t"][k]) else float(self._d["t"][k])

    def mesh_shapes(self) -> list:
        return self._d["shapes"]

    def set_sizes(self) -> list:
        return self._d["sizes"] if self._d else []

    def same_for_all_cameras(self, key: str) -> bool:
        return key in ("rms", "sigma", "angle", "n_cam")

    # ── values ────────────────────────────────────────────────────────────
    def extra_cfg(self, cfg: dict) -> None:
        cfg["remove_initial"] = cfg["remove_initial"] not in ("0", "", "False")
        for k in ("noise_px", "box"):
            cfg[k] = None if cfg[k].lower() in ("", "auto") else self._num(k, 1e-9)
        N = sum(self.set_sizes())
        cfg["point"] = None if cfg["point"].lower() in ("", "auto") else self._num("point", 1, N, integer=True) - 1
        cfg["elev"], cfg["azim"] = self._num("elev"), self._num("azim")

    def data_key(self, cfg: dict) -> tuple:
        return super().data_key(cfg) + (cfg["remove_initial"], cfg["noise_px"])

    def pixels(self, k: int) -> np.ndarray:
        """(C, N, 2) of all meshes at row k."""
        return np.concatenate([p[k] for p in self._d["pts"]], axis=1)

    def initial(self) -> dict:
        return self.cached(("initial", self._version), lambda: sf.triangulation_errors(
            self._d["cams"], self._d["p0"], leave_out=False), keep=60)

    def errors(self, cfg: dict, k: int) -> dict:
        """triangulation_errors of row k (remembered for the last rows)."""
        lo = cfg["quantity"] == "shift" or cfg["view"].startswith("3D")
        e0 = self.initial()["err"] if cfg["remove_initial"] else None
        return self.cached(("row", k, lo, cfg["remove_initial"], cfg["noise_px"], cfg["version"]),
                           lambda: sf.triangulation_errors(self._d["cams"], self.pixels(k), cfg["noise_px"], e0, lo),
                           keep=60)

    def values(self, cfg: dict, k: int):
        r, c, key = self.errors(cfg, k), cfg["c"], cfg["quantity"]
        if key == "reproj":
            return np.linalg.norm(r["err"][c], axis=1), r["err"][c]
        if key in ("miss", "shift"):
            return r[key][c], None
        v = np.asarray(r[key], float)
        return np.where(r["n_cam"] > 0, v, np.nan), None

    def photo_points(self, cfg: dict, k: int):
        c, d = cfg["c"], self._d
        p = self.pixels(k)[c]
        if cfg["quantity"] not in ("reproj", "miss", "shift") or cfg["stat"] != "this time":
            X = self.errors(cfg, k)["xw"]
            p = np.where(np.isfinite(p), p, sf.project_all([d["cams"][c]], X)[0])      # not seen here: projected
        return d["look"].to_photo(c, self._photo(cfg, k), p, d["cams"][c])

    def _photo(self, cfg: dict, k: int):
        return self._d["look"].index(cfg["c"], self.row_time(cfg["c"], k), k, self._d["S"])

    def photo_file(self, cfg: dict, k: int):
        return self._d["look"].path(cfg["c"], self._photo(cfg, k))

    def flat_signs(self) -> tuple:
        return self.cached(("signs", self._version), lambda: sf.flat_signs(
            self._d["cams"], self.initial()["xw"], self._main_axes()), keep=60)

    def _main_axes(self) -> np.ndarray:
        """Directions u, v, n of the largest mesh."""
        def get():
            i, e = int(np.argmax(self.set_sizes())), np.cumsum([0, *self.set_sizes()])
            return sf.surface_axes(self.initial()["xw"][e[i]:e[i + 1]].reshape(*self.mesh_shapes()[i], 3))[1]
        return self.cached(("main", self._version), get, keep=60)

    def flat_axes(self) -> tuple:
        A, s = self._main_axes(), self.flat_signs()
        return (self.axis_name(A[0], "u"), s[0]), (self.axis_name(A[1], "v"), s[1])

    def flat_points(self, cfg: dict):
        return self.cached(("flat", cfg["version"]), lambda: sf.flat_layout(
            self.initial()["xw"], self.set_sizes(), self.mesh_shapes(), self.flat_signs()), keep=60)

    # ── 3D ────────────────────────────────────────────────────────────────
    def build_extra(self, f) -> None:
        T, V = self.MY_TIPS, self._vars
        f.section("Triangulation", "Initial error, noise and the point of the 3D views.")
        f.check("remove initial error", V["remove_initial"], T["remove_initial"], self.draw)
        for key, label in (("noise_px", "pixel noise px"), ("point", "point number"), ("box", "close-up +- mm"),
                           ("elev", "3D elevation deg"), ("azim", "3D azimuth deg")):
            f.entry(label, V[key], T[key], on_enter=self.draw)

    def extra_buttons(self) -> list:
        return [("3D window", lambda: self._safe(self._open_3d),
                 "The 3D scene or close-up of the shown row in its own window; turn it with the mouse.")]

    def _clicked(self, x: float, y: float, _e) -> None:
        cfg = self.cfg()
        if cfg["view"] not in ("photo", "flat"):
            return
        k = self.row(cfg["c"])
        roi, pos = self.region(cfg), self._positions(cfg, k)
        s = cfg["width"] / max(roi[2] - roi[0], roi[3] - roi[1])
        q = np.array([x / s + roi[0], (y - 46) / s + roi[1]])
        i = int(np.nanargmin(np.where(np.isfinite(pos[:, 0]), np.linalg.norm(np.nan_to_num(pos) - q, axis=1), np.inf)))
        self._vars["point"].set(str(i + 1))
        self._info_var.set(self.point_text(cfg, k, i))

    def point_text(self, cfg: dict, k: int, i: int) -> str:
        r = self.errors(dict(cfg, view="3D close-up"), k)
        X = r["xw"][i]
        L = [f"point {i + 1}, row {k + 1}: X = " + "  ".join(f"{v:.2f}" for v in X)
             + f"\nRMS {fr.number(r['rms'][i])} px, 1 sigma {fr.number(r['sigma'][i])} mm, "
               f"ray angle {r['angle'][i]:.1f} deg",
             f"{'camera':<17}{'error px':>9}{'miss mm':>9}{'shift mm':>9}"]
        for c, n in enumerate(cfg["names"]):
            L.append(f"{n[:16]:<17}" + (f"{'not seen':>9}" if not np.isfinite(r["err"][c, i, 0]) else "".join(
                f"{fr.number(v) if np.isfinite(v) else '-':>9}"
                for v in (np.hypot(*r["err"][c, i]), r["miss"][c, i], r["shift"][c, i]))))
        return "\n".join(L)

    def _point(self, cfg: dict, r: dict) -> int:
        if cfg["point"] is not None:
            return cfg["point"]

        def middle():
            X = self.initial()["xw"]
            many = self.initial()["n_cam"] == self.initial()["n_cam"].max()
            d = np.linalg.norm(X - np.nanmedian(X, 0), axis=1)
            return int(np.nanargmin(np.where(many, d, np.nan)))
        return self.cached(("middle", cfg["version"]), middle, keep=60)

    def plot_3d(self, fig, cfg: dict, k: int):
        """Draws the 3D scene or close-up into a matplotlib figure -> axes."""
        r = self.errors(cfg, k)
        i = self._point(cfg, r)
        X, ctr = r["xw"][i], r["centres"]
        fig.clear()
        close = cfg["view"] == "3D close-up"
        ax = fig.add_axes([0.0, 0.0, 0.68 if close else 0.86, 0.9], projection="3d")
        # the vertical axis of the photos upwards
        down = np.sum([cv2.Rodrigues(np.asarray(q[2], float))[0][1] for q in self._d["cams"]], axis=0)
        up = int(np.argmax(np.abs(down)))
        ax.view_init(cfg["elev"], cfg["azim"], vertical_axis="xyz"[up])
        turn = [-1 if a == up and down[a] > 0 else 1 for a in range(3)]
        head, sub = self.titles(cfg, k)
        fig.text(0.01, 0.965, f"{'Rays around point ' + str(i + 1) if close else head}", fontsize=12)
        fig.text(0.01, 0.935, f"row {k + 1}/{self._d['S']}   {clock(self.row_time(0, k))}   point {i + 1}"
                 + ("   initial error removed" if cfg["remove_initial"] else ""), fontsize=9, color="0.4")
        seen = [c for c in range(len(ctr)) if np.isfinite(r["err"][c, i, 0])]
        if close:
            fig.text(0.66, 0.9, self.point_text(cfg, k, i), fontsize=7.5, family="monospace", va="top")
            if not np.isfinite(X).all():
                ax.text2D(0.3, 0.5, "fewer than 2 cameras see this point", transform=ax.transAxes)
                return ax
            box = cfg["box"]
            if box is None:
                box = fr.nice(2.5 * max(np.nanmax(r["miss"][:, i]), np.nan_to_num(r["sigma"][i]), 1e-3))
            for c in seen:
                col = CAMERA_COLORS[c % len(CAMERA_COLORS)]
                foot, u = r["foot"][c, i] - X, r["dirs"][c, i]
                s = np.linspace(-2 * box, 2 * box, 401)[:, None] * u + foot
                s = s[np.all(np.abs(s) <= box, 1)]
                if len(s):
                    ax.plot(*s.T, color=col, lw=2, label=cfg["names"][c])
                ax.plot(*np.array([np.zeros(3), foot]).T, color=col, lw=1, ls=":")
                ax.scatter(*foot[:, None], color=col, s=28)
            for _a, _b, m, _dist in sf.pair_points(ctr[seen], r["dirs"][seen, i]):
                if np.all(np.abs(m - X) <= box):
                    ax.scatter(*(m - X)[:, None], color="0.35", marker="x", s=22)
            w, V = np.linalg.eigh(r["cov"][i])
            a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 25), np.linspace(0, np.pi, 13))
            ball = np.stack([np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)], -1)
            q = ball * np.sqrt(np.maximum(w, 0)) @ V.T
            q = np.where(np.all(np.abs(q) <= box, -1, keepdims=True), q, np.nan)
            ax.plot_wireframe(q[..., 0], q[..., 1], q[..., 2], color="0.6", lw=0.5)
            ax.scatter([0], [0], [0], color="k", s=40, marker="*")
            for g, s in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), turn):
                g(-s * box, s * box)
            ax.set_xlabel("X (mm from the point)")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_box_aspect((1, 1, 1))
            if seen:
                ax.legend(loc="lower left", fontsize=8)
            return ax
        val = self.values(cfg, k)[0]
        lo, hi = self.colour_range(cfg)
        cmap = self.QUANTITIES[cfg["quantity"]].cmap if cfg["cmap"] == "auto" else cfg["cmap"]
        ok = np.isfinite(val) & np.all(np.isfinite(r["xw"]), 1)
        sc = ax.scatter(*r["xw"][ok].T, c=val[ok], cmap=cmap, vmin=lo, vmax=hi, s=5, alpha=max(0.1, cfg["alpha"]),
                        depthshade=False)
        fig.colorbar(sc, cax=fig.add_axes([0.89, 0.2, 0.02, 0.55]), label=self.QUANTITIES[cfg["quantity"]].unit)
        for c, C in enumerate(ctr):
            col = CAMERA_COLORS[c % len(CAMERA_COLORS)]
            ax.scatter(*C[:, None], color=col, s=50, marker="s")
            ax.text(*C, "  " + cfg["names"][c], color=col, fontsize=8)
            if c in seen and np.isfinite(X).all():
                ax.plot(*np.array([C, C + 1.15 * (r["foot"][c, i] - C)]).T, color=col, lw=1.2)
        P = np.concatenate([ctr, r["xw"][ok]])
        m, h = (P.max(0) + P.min(0)) / 2, np.ptp(P, axis=0).max() / 2
        for g, s, a in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), turn, m):
            g(a - s * h, a + s * h)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        return ax

    def extra_view(self, cfg: dict, k: int):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        w = cfg["width"] // 2 * 2
        fig = Figure(figsize=(w / 100, w * 0.75 // 2 * 2 / 100), dpi=100)
        cv = FigureCanvasAgg(fig)
        self.plot_3d(fig, cfg, k)
        cv.draw()
        return np.asarray(cv.buffer_rgba())[..., 2::-1].copy()

    def _open_3d(self) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure
        cfg = self.cfg()
        if not cfg["view"].startswith("3D"):
            cfg["view"] = "3D close-up"
        if self._win is not None and self._win.winfo_exists():
            self._win.destroy()
        win = self._win = tk.Toplevel(self._dlg_parent())
        win.title(f"{self.get_inspector_title()} - {cfg['view']}")
        fig = Figure(figsize=(9.5, 7), dpi=100)
        cv = FigureCanvasTkAgg(fig, master=win)
        cv.get_tk_widget().pack(fill="both", expand=True)
        ax = self.plot_3d(fig, cfg, self.row(cfg["c"]))
        cv.draw()

        def turned(_e):
            self._vars["elev"].set(f"{ax.elev:.0f}")
            self._vars["azim"].set(f"{ax.azim:.0f}")
        cv.mpl_connect("button_release_event", turned)
