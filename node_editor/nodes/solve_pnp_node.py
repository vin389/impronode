# node_editor/nodes/solve_pnp_node.py
"""
Solve PnP node: the pose of every camera in one world frame from surveyed
points in a table, with the intrinsics of an earlier calibration kept fixed.
See HELP_TEXT; the method is in node_editor/pnp_engine.py.
"""

from __future__ import annotations

import json
import os
import re
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np

from node_editor import cam_params as cp
from node_editor import pnp_engine as pe
from node_editor.base_node import BaseNode
from node_editor.execution import ExecutionMode
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.pnp_views_ui import PnpViews
from node_editor.project_context import get_project_directory
from node_editor.node_help import show_node_help
from node_editor.tooltip import add_tooltip
from node_editor.tracking_ui import Form, pin_table

HELP_TEXT = """\
Solve PnP (several cameras)
===========================
Extrinsic calibration: where every camera stands and looks, in the world
frame of surveyed points. The intrinsics (camera matrix, distortion) come
from cam_params and are NOT changed, e.g. from chessboard photos.

  Camera Calibration 2 'camParams' -> cam_params;  cam_params (out) ->
  Surface Mesh Matcher, Triangulation, Camera Motion Correction ...

INPUT PINS
  cam_params   (C0, 17 + n) intrinsics, one row per calibrated camera. Poses in
               it are ignored.
  obj_pts      optional (N, 3) world points, instead of the table
  img_pts      optional (C, N, 2) their pixels, NaN = not seen; row k = line k
               of 'Cameras'
OUTPUT PINS
  cam_params   (C, 17 + n) one row per line of 'Cameras', intrinsics + pose
  obj_pts      (N, 3) the points of the table
  img_pts, proj_pts, pt_err   (C, N, 2), (C, N, 2), (C, N): picked and projected
               pixels, distance between them (px)
  rms          (C,) reprojection error of the used points (px)
  names        point names, one per line

TABLE
  .xlsx (with a sheet name) or .csv. Header row: point name, Xw, Yw, Zw and
  for each camera '<label> Xi', '<label> Yi'. '*', -1 or empty = not seen.

CAMERAS, one line per output camera, separated by ';' :
    name ; row of cam_params ; label in the table ; photo (optional)
  e.g.  GoPro1_Left ; 3 ; GoPro1 ; ..\\20260924\\GoPro1_Left\\G0010463.JPG
  The photo is only for the picture on the right.

METHOD
  cv2.solvePnP (SQPNP, needs no initial value) and Levenberg-Marquardt
  refinement of the reprojection error, for each camera on its own.

WRONG POINTS
  'Leave out' lists points that are not used in any camera. 'Max error' > 0
  also drops points on its own: a wrong surveyed coordinate is wrong in every
  camera, so a point is judged by the median of its errors in all cameras and
  dropped from all of them, worst first. Dropped points stay in the table and
  the picture. dX dY dZ in the table = position triangulated from the
  cameras minus the surveyed one, with 'ray' = how well the rays meet (px): a
  large difference with a small 'ray' error means the coordinate is wrong.

TABS ON THE RIGHT (as in Camera Calibration 2)
  Image        picked and projected points on the photo of the selected camera
  Errors       error of every point, and the error vectors
  3D           all cameras and points in the world frame
  Undistort    the photo without distortion: a check of the intrinsics
  Sensitivity  solve without one point at a time: which points matter most
  Runs         earlier solves with their settings; 'Restore' goes back to one
  Matches      two cameras side by side, lines join the same point
  Points are changed in the table file, not in the tabs. Chessboards, feature
  suggestions and unknown ('?') coordinates do not exist here, so the tabs have
  no buttons for them.
"""

DEFAULTS = {"table": "", "sheet": "", "cameras": "", "leave_out": "", "max_err": "0"}

TIPS = {
    "table": "Table of the surveyed points and their pixels, .xlsx or .csv (HELP: TABLE). Not used when obj_pts and "
             "img_pts are connected.",
    "sheet": "Name of the sheet in the .xlsx. Empty = the first sheet.",
    "cameras": "One line per output camera:  name ; row of cam_params (1 = first) ; label in the table ; photo. The "
               "order here is the camera order of everything after this node.",
    "leave_out": "Names of points not used in any camera, separated by spaces or commas. They are still projected and "
                 "listed, so you can see how far off they are.",
    "max_err": "px. 0 = use every point that is not left out. > 0: the worst point is dropped from all cameras "
               "while the median of its errors is above this. About 2-3 x the RMS of good points. Too small drops "
               "good points and makes the RMS look better than the survey is.",
}

PINS = [("in", "cam_params", "Intrinsics of the calibrated cameras, one row each. Poses in it are ignored."),
        ("in", "obj_pts", "Optional (N, 3) world points, instead of the table."),
        ("in", "img_pts", "Optional (C, N, 2) pixels of these points, NaN = not seen."),
        ("out", "cam_params", "Intrinsics and pose, one row per line of 'Cameras'."),
        ("out", "obj_pts", "(N, 3) world points."),
        ("out", "img_pts", "(C, N, 2) picked pixels."),
        ("out", "proj_pts", "(C, N, 2) the points projected with the solved pose."),
        ("out", "pt_err", "(C, N) distance between picked and projected (px)."),
        ("out", "rms", "(C,) RMS reprojection error of the used points (px)."),
        ("out", "names", "Point names, one per line.")]


class SolvePnPNode(PnpViews, BaseNode):
    """Poses of several cameras from surveyed points, intrinsics fixed (solvePnP)."""

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "solve_pnp"
    DISPLAY_NAME = "Solve PnP"
    SEARCH_KEYWORDS = ("solvePnP", "extrinsic", "pose", "camera position", "calibration", "control points", "survey",
                       "multi camera")
    CATEGORY = "process"
    NODE_WIDTH = 250
    NODE_HEIGHT = 150
    HELP_TEXT = HELP_TEXT

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._vars = {k: tk.StringVar(value=v) for k, v in DEFAULTS.items()}
        self._face_var = tk.StringVar(value="connect cam_params")
        self._info_var = tk.StringVar(value="")
        self._last_inputs: dict = {}
        self._res: dict | None = None
        self._texts: dict = {}
        self._tree = None
        self._views_init()

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("cam_params", PinType.ARRAY, "cam_params"),
                    PinDef("obj_pts", PinType.ARRAY, "obj_pts", optional=True),
                    PinDef("img_pts", PinType.ARRAY, "img_pts", optional=True)],
            outputs=[PinDef("cam_params", PinType.ARRAY, "cam_params"), PinDef("obj_pts", PinType.ARRAY, "obj_pts"),
                     PinDef("img_pts", PinType.ARRAY, "img_pts"), PinDef("proj_pts", PinType.ARRAY, "proj_pts"),
                     PinDef("pt_err", PinType.ARRAY, "pt_err"), PinDef("rms", PinType.ARRAY, "rms"),
                     PinDef("names", PinType.STRING, "names")])

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(x, y, x + w, y + h, fill="#fdf3ea", outline="#b0713a",
                                                       width=2, tags=(self.node_id, "node_body"))
        self._title_item = self.canvas.create_text(x + w / 2, y + 13, text=self.DISPLAY_NAME,
                                                   font=("Arial", 9, "bold"), fill="#8a4f1d", tags=(self.node_id,))
        lbl = tk.Label(self.canvas, textvariable=self._face_var, font=("Arial", 8), bg="#fdf3ea", fg="#6a4a2f",
                       justify="left", wraplength=w - 20)
        self.canvas.create_window(x + w / 2, y + h / 2 + 8, window=lbl, tags=(self.node_id,))
        self._canvas_items += [self._body_rect, self._title_item]

    # ── settings ──────────────────────────────────────────────────────────
    @staticmethod
    def _abs(p: str) -> str:
        q = Path(str(p).strip().strip('"'))
        base = get_project_directory()
        if not q.is_absolute() and base is not None:
            q = Path(base) / q
        return os.path.normpath(str(q))

    @staticmethod
    def _rel(p: str) -> str:
        base = get_project_directory()
        try:
            return os.path.relpath(p, base) if base is not None else p
        except ValueError:
            return p

    def _camera_lines(self) -> list[dict]:
        out = []
        for ln in self._vars["cameras"].get().splitlines():
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            b = [s.strip() for s in ln.split(";")]
            if len(b) < 2 or not b[1].isdigit() or int(b[1]) < 1:
                raise ValueError(f"cameras: cannot read '{ln}' (name ; row ; label ; photo)")
            out.append({"name": b[0], "row": int(b[1]) - 1, "label": b[2] if len(b) > 2 else b[0],
                        "photo": b[3] if len(b) > 3 else ""})
        if not out:
            raise ValueError("no cameras: one line per camera in the inspector")
        return out

    def _points(self, inputs, lines) -> tuple[list, np.ndarray, list]:
        obj, img = inputs.get("obj_pts"), inputs.get("img_pts")
        if obj is not None and img is not None:
            obj = np.asarray(obj, float).reshape(-1, 3)
            img = [np.asarray(v, float).reshape(-1, 2) for v in img]
            if len(img) != len(lines) or any(len(v) != len(obj) for v in img):
                raise ValueError(f"img_pts must be ({len(lines)}, {len(obj)}, 2)")
            return [f"P{i + 1:03d}" for i in range(len(obj))], obj, img
        if not self._vars["table"].get().strip():
            raise ValueError("give a table of points")
        p = self._abs(self._vars["table"].get())
        if not os.path.isfile(p):
            raise ValueError(f"table not found: {p}")
        t = pe.read_points_table(p, self._vars["sheet"].get().strip())
        bad = [ln["label"] for ln in lines if ln["label"] not in t["img"]]
        if bad:
            raise ValueError(f"no columns for {', '.join(bad)} in the table (there are: {', '.join(t['img'])})")
        return t["names"], t["obj"], [t["img"][ln["label"]] for ln in lines]

    # ── compute ───────────────────────────────────────────────────────────
    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        self._res = None
        self._loo = []
        rows = cp.split(inputs.get("cam_params"))
        if not rows:
            self._face_var.set("connect cam_params")
            self.set_status("idle", "#888888")
            self._show()
            return {}
        try:
            lines = self._camera_lines()
            for ln in lines:
                if ln["row"] >= len(rows) or rows[ln["row"]] is None:
                    raise ValueError(f"{ln['name']}: cam_params has no camera {ln['row'] + 1}")
            u = [cp.unpack(rows[ln["row"]]) for ln in lines]
            names, obj, imgs = self._points(inputs, lines)
            out_names = [s for s in re.split(r"[,\s]+", self._vars["leave_out"].get().strip()) if s]
            unknown = [s for s in out_names if s not in names]
            if unknown:
                raise ValueError(f"leave out: no point {', '.join(unknown)}")
            use = np.array([n not in out_names for n in names])
            cams = [(c["K"], c["D"]) for c in u]
            r = pe.solve_all(cams, obj, imgs, use, float(self._vars["max_err"].get() or 0))
            dxyz, ray = pe.check_points(cams, r["cams"], obj, imgs)
        except Exception as e:                                       # noqa: BLE001
            self._face_var.set(f"error: {e}")
            self._info_var.set(str(e))
            self.set_status("error", "#cc0000")
            self._show()
            return {}
        err = np.array([np.linalg.norm(c["err"], axis=1) for c in r["cams"]])
        proj = np.array([pe.project(K, D, c["rvec"], c["tvec"], obj) for (K, D), c in zip(cams, r["cams"])])
        self._res = {"lines": lines, "names": names, "obj": obj, "img": np.array(imgs), "proj": proj, "err": err,
                     "use": r["use"], "dxyz": dxyz, "ray": ray, "cams": r["cams"], "K": [np.asarray(c["K"], float) for c in u],
                     "D": [np.asarray(c["D"], float).ravel() for c in u],
                     "size": [tuple(int(v) for v in c["size"]) for c in u], "dropped": r["dropped"]}
        self._add_run()
        self._face_var.set("\n".join(f"{ln['name']}: {c['rms']:.2f} px, {int(c['used'].sum())} points"
                                     for ln, c in zip(lines, r["cams"])))
        info = []
        for ln, c in zip(lines, r["cams"]):
            info.append(f"{ln['name']}: RMS {c['rms']:.2f} px, {int(c['used'].sum())} of {int(c['seen'].sum())} points\n"
                        f"   at X {c['centre'][0]:.0f}  Y {c['centre'][1]:.0f}  Z {c['centre'][2]:.0f}")
        if r["dropped"]:
            info.append("dropped by max error: " + " ".join(names[i] for i in r["dropped"]))
        self._info_var.set("\n".join(info))
        self.set_status("ok", "#8a4f1d")
        self._show()
        return {"cam_params": cp.stack([cp.pack(c["size"], p["rvec"], p["tvec"], c["K"], c["D"])
                                        for c, p in zip(u, r["cams"])]),
                "obj_pts": obj, "img_pts": np.array(imgs), "proj_pts": proj, "pt_err": err,
                "rms": np.array([c["rms"] for c in r["cams"]]), "names": "\n".join(names)}

    def _recompute(self) -> None:
        self._sync_texts()
        if self._request_downstream:
            self._request_downstream(self.node_id)
        else:
            self.compute(self._last_inputs)

    # ── params ────────────────────────────────────────────────────────────
    def get_params(self) -> dict:
        self._sync_texts()
        p = {k: v.get() for k, v in self._vars.items()}
        if p["table"].strip():
            p["table"] = self._rel(self._abs(p["table"]))
        if self._runs:
            p["runs"] = json.dumps(self._runs)
        return p

    def set_params(self, params: dict) -> None:
        for k, v in (params or {}).items():
            if k in self._vars:
                self._vars[k].set(str(v))
        self._runs_load((params or {}).get("runs", ""))

    def _sync_texts(self) -> None:
        for key, t in self._texts.items():
            try:
                if t.winfo_exists():
                    self._vars[key].set(t.get("1.0", "end").strip())
            except tk.TclError:
                pass

    # ── inspector ─────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        pane = tk.PanedWindow(parent, orient="horizontal", sashwidth=5)
        pane.pack(fill="both", expand=True)
        left, right = tk.Frame(pane), tk.Frame(pane)
        pane.add(left, minsize=430)
        pane.add(right, minsize=560)
        f = Form(left)
        f.section("Points", "Surveyed world points and where each camera sees them.")
        f.entry("table", self._vars["table"], TIPS["table"], width=36, on_enter=self._recompute)
        f.entry("sheet", self._vars["sheet"], TIPS["sheet"], on_enter=self._recompute)
        f.buttons([("Browse ...", self._browse, "Choose the table (.xlsx or .csv).")])
        f.section("Cameras:  name ; cam_params row ; label in the table ; photo", TIPS["cameras"])
        self._texts["cameras"] = f.text(self._vars["cameras"], TIPS["cameras"], height=5, width=60)
        f.entry("leave out", self._vars["leave_out"], TIPS["leave_out"], on_enter=self._recompute)
        f.entry("max error px", self._vars["max_err"], TIPS["max_err"], on_enter=self._recompute)
        f.buttons([("Apply", self._recompute, "Read the table again and solve every camera."),
                   ("Help", lambda: show_node_help(parent, self),
                    "How the node works.")])
        f.info(self._info_var, "Per camera: RMS reprojection error of the used points and the camera's position.", 430)
        cols = ("use", "err", "dX", "dY", "dZ", "ray")
        self._tree = ttk.Treeview(left, columns=cols, height=14)
        self._tree.heading("#0", text="point")
        self._tree.column("#0", width=60)
        for c in cols:
            self._tree.heading(c, text=c)
            self._tree.column(c, width=130 if c == "err" else 44, anchor="center")
        self._tree.tag_configure("off", foreground="#b03020")
        self._tree.grid(row=f.row, column=0, columnspan=3, sticky="nswe")
        self._tree.bind("<<TreeviewSelect>>", lambda _e: self._point_selected())
        add_tooltip(self._tree, "err: reprojection error in each camera (px). dX dY dZ: triangulated minus surveyed "
                                "position (world unit). ray: how well the rays of the cameras meet (px). Red = not "
                                "used. Click a row to select the point in all tabs.")
        left.rowconfigure(f.row, weight=1)
        left.columnconfigure(1, weight=1)
        pin_table(left, PINS).grid(row=f.row + 1, column=0, columnspan=3, sticky="we", pady=4)
        self._build_views(right)
        self._show()

    def close_inspector(self) -> None:
        self._sync_texts()
        super().close_inspector()
        self._texts, self._tree = {}, None
        self._views_clear()

    def _browse(self) -> None:
        p = self.ask_open_filename(filetypes=[("tables", "*.xlsx *.csv")])
        if p:
            self._vars["table"].set(self._rel(p))
            self._recompute()

    def _show(self) -> None:
        if self._tree is None or not self.is_inspector_open():
            return
        sel = self._selected_point()
        self._tree.delete(*self._tree.get_children())
        r = self._res

        def s(v, nd=1):
            return "" if not np.isfinite(v) else f"{v:.{nd}f}"
        for i, n in enumerate(r["names"] if r else ()):
            if not np.isfinite(r["err"][:, i]).any():
                continue
            self._tree.insert("", "end", iid=str(i), text=n, tags=() if r["use"][i] else ("off",), values=(
                "yes" if r["use"][i] else "no", "  ".join(s(e) or "-" for e in r["err"][:, i]),
                *(s(v) for v in r["dxyz"][i]), s(r["ray"][i])))
        if sel is not None:
            self._select(sel)
        self._result_changed()
