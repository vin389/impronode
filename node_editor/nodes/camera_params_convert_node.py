# node_editor/nodes/camera_params_convert_node.py
"""
Camera Params Convert: two-way conversion between the one-pin camera
parameter set 'camParams' (node_editor/cam_params.py) and its parts
imgSize, rvec, tvec, cmat, dvec.

  camParams connected      -> split into imgSize, rvec, tvec, cmat, dvec
  camParams not connected  -> the parts are packed into camParams

Several cameras: camParams is an (n, 17 + n_dist) array (one camera per
row); the parts are then lists with one entry per camera. Packing accepts a
single value or a list (or stacked array) per part; a single value is used
for every camera (e.g. one camera matrix with several poses).
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np

from node_editor import cam_params as cp
from node_editor.base_node import BaseNode
from node_editor.execution import ExecutionMode
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.tooltip import add_tooltip

HELP_TEXT = """\
Camera Params Convert
=====================
Converts between 'camParams' -- ALL parameters of a camera in one vector,
so one link carries a whole camera -- and its separate parts.

camParams LAYOUT (one camera, float64, length 17 + n)
  [0]  [1]     [2:5]  [5:8]  [8:17]                    [17:]
  w    h       rvec   tvec   camera matrix, row-major  distortion (n = 4,
                                                       5, 8, 12 or 14)
  rvec / tvec: OpenCV, X_camera = R(rvec) X_world + tvec.
  Several cameras: (n_cameras, 17 + n_max), one row per camera, shorter
  distortion zero-padded; a NaN row = a camera without parameters.

DIRECTION
  camParams input connected  -> SPLIT: imgSize [w, h], rvec (3, 1),
                                tvec (3, 1), cmat (3, 3), dvec (1, n)
  otherwise                  -> PACK the part inputs into camParams
  The camParams output is always 2-D (n_cameras, 17 + n).

CAMERA (inspector)
  all  : every camera. With one camera the parts are single arrays (as the
         Camera Calibration node gives them); with more they are lists,
         one entry per camera (None for a camera without parameters).
  1, 2 : only that camera (single arrays; camParams output (1, L)).

PACKING SEVERAL CAMERAS
  Each part input may be one value or a list (or a stacked array:
  imgSize (n, 2), rvec / tvec (n, 3), cmat (n, 3, 3), dvec (n, k)). A single
  value is used for every camera. A missing rvec / tvec gives NaN there;
  cmat is required.
"""


def _per_camera(value, unit: int) -> list | None:
    """A part input -> list of per-camera values (None = not connected).
    `unit` = number of values of one camera (2 imgSize, 3 rvec / tvec, 9 cmat,
    0 = dvec: one camera per row)."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and value and not np.isscalar(value[0]):
        return list(value)
    a = np.asarray(value, np.float64)
    if unit == 0:
        if a.ndim <= 1 or a.shape[0] == 1:
            return [a.ravel()]
        return [row.ravel() for row in a.reshape(a.shape[0], -1)]
    if a.size == unit:
        return [a.ravel()]
    if a.size % unit:
        raise ValueError(f"cannot split {a.shape} into cameras of {unit} values")
    return list(a.reshape(-1, unit))


class CameraParamsConvertNode(BaseNode):
    """camParams <-> imgSize, rvec, tvec, cmat, dvec."""

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "camera_params_convert"
    DISPLAY_NAME = "Camera Params Convert"
    CATEGORY = "process"
    SEARCH_KEYWORDS = ("camParams", "camera parameters", "pack", "unpack", "split", "cmat", "dvec",
                       "rvec", "tvec", "multi camera")
    NODE_WIDTH = 200
    NODE_HEIGHT = 150
    HELP_TEXT = HELP_TEXT

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._camera_var = tk.StringVar(value="all")
        self._face_var = tk.StringVar(value="waiting for input")
        self._report = ""
        self._report_text = None
        self._n_seen = 0
        self._camera_combo = None

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("cam_params", PinType.ARRAY, "camParams", optional=True),
                    PinDef("img_size", PinType.ARRAY, "imgSize", optional=True),
                    PinDef("rvec", PinType.ARRAY, "rvec", optional=True),
                    PinDef("tvec", PinType.ARRAY, "tvec", optional=True),
                    PinDef("cmat", PinType.ARRAY, "cmat", optional=True),
                    PinDef("dvec", PinType.ARRAY, "dvec", optional=True)],
            outputs=[PinDef("cam_params", PinType.ARRAY, "camParams"),
                     PinDef("img_size", PinType.ARRAY, "imgSize"),
                     PinDef("rvec", PinType.ARRAY, "rvec"),
                     PinDef("tvec", PinType.ARRAY, "tvec"),
                     PinDef("cmat", PinType.ARRAY, "cmat"),
                     PinDef("dvec", PinType.ARRAY, "dvec")])

    # ── node face ──────────────────────────────────────────────────────────
    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(
            x, y, x + w, y + h, fill=self.BODY_COLOR, outline="#555555", tags=(self.node_id, "node_body"))
        self._title_item = self.canvas.create_text(
            x + w / 2, y + 12, text=self.get_canvas_title(), font=("Arial", 9, "bold"),
            fill=self.TITLE_COLOR, tags=(self.node_id,))
        lbl = tk.Label(self.canvas, textvariable=self._face_var, font=("Arial", 8), bg=self.BODY_COLOR,
                       justify="center")
        self.canvas.create_window(x + w / 2, y + h / 2 + 10, window=lbl, tags=(self.node_id,))
        self._canvas_items += [self._body_rect, self._title_item]

    # ── conversion ─────────────────────────────────────────────────────────
    def _selected(self, n: int) -> list:
        """Camera indices to output."""
        sel = self._camera_var.get().strip()
        if sel == "all" or not sel:
            return list(range(n))
        try:
            k = int(sel) - 1
        except ValueError:
            return list(range(n))
        if not 0 <= k < n:
            raise ValueError(f"camera {sel} chosen, but there are {n} camera(s)")
        return [k]

    def _pack_parts(self, inputs: dict) -> list:
        """The part inputs -> list of per-camera camParams vectors."""
        parts = {name: _per_camera(inputs.get(name), unit) for name, unit in
                 (("img_size", 2), ("rvec", 3), ("tvec", 3), ("cmat", 9), ("dvec", 0))}
        if parts["cmat"] is None:
            raise ValueError("connect 'cmat' (or 'camParams' to split it)")
        lengths = {name: len(v) for name, v in parts.items() if v is not None and len(v) != 1}
        n = max([1] + list(lengths.values()))
        bad = {name: m for name, m in lengths.items() if m != n}
        if bad:
            raise ValueError("the lists have different lengths: "
                             + ", ".join(f"{k} {m}" for k, m in {**lengths}.items()))

        def at(name, k):
            v = parts[name]
            return None if v is None else v[0 if len(v) == 1 else k]
        out = []
        for k in range(n):
            K = at("cmat", k)
            if K is None:
                out.append(None)
                continue
            out.append(cp.pack(at("img_size", k), at("rvec", k), at("tvec", k), K, at("dvec", k)))
        return out

    def compute(self, inputs: dict) -> dict:
        try:
            if inputs.get("cam_params") is not None:
                vecs = cp.split(inputs["cam_params"])
                mode = "split"
            else:
                vecs = self._pack_parts(inputs)
                mode = "pack"
            if not vecs:
                raise ValueError("no camera in the input")
            self._n_seen = len(vecs)
            idx = self._selected(len(vecs))
        except Exception as e:
            self._set_report(f"error: {e}", f"error:\n{e}")
            self.set_status("error", "#cc0000")
            return {}
        vecs = [vecs[k] for k in idx]
        cams = [None if v is None else cp.unpack(v) for v in vecs]
        single = len(cams) == 1

        def part(fn):
            vals = [None if c is None else fn(c) for c in cams]
            return vals[0] if single else vals
        out = {"cam_params": cp.stack(vecs),
               "img_size": part(lambda c: None if c["size"] is None else np.array(c["size"], np.int64)),
               "rvec": part(lambda c: c["rvec"]), "tvec": part(lambda c: c["tvec"]),
               "cmat": part(lambda c: c["K"]), "dvec": part(lambda c: c["D"])}
        out = {k: v for k, v in out.items() if v is not None}
        n_ok = sum(c is not None for c in cams)
        face = f"{mode}: {len(cams)} camera(s)" + ("" if n_ok == len(cams) else f", {len(cams) - n_ok} empty")
        self._set_report(face, self._describe(idx, cams))
        self.set_status("ok", "#55aa55")
        return out

    @staticmethod
    def _describe(idx: list, cams: list) -> str:
        lines = []
        for k, c in zip(idx, cams):
            lines.append(f"camera {k + 1}:")
            if c is None:
                lines.append("  (no parameters)")
                continue
            K, D = c["K"], c["D"].ravel()
            lines.append(f"  size {c['size']}")
            lines.append(f"  fx {K[0, 0]:.3f}  fy {K[1, 1]:.3f}  cx {K[0, 2]:.3f}  cy {K[1, 2]:.3f}")
            lines.append("  dist " + "  ".join(f"{v:.6g}" for v in D))
            for name in ("rvec", "tvec"):
                v = c[name]
                lines.append(f"  {name} " + ("(none)" if v is None else "  ".join(f"{x:.6g}" for x in v.ravel())))
        return "\n".join(lines)

    def _set_report(self, face: str, report: str) -> None:
        self._face_var.set(face)
        self._report = report
        if self._report_text is not None:
            try:
                self._report_text.configure(state="normal")
                self._report_text.delete("1.0", tk.END)
                self._report_text.insert("1.0", report)
                self._report_text.configure(state="disabled")
            except tk.TclError:
                self._report_text = None
        if self._camera_combo is not None:
            try:
                self._camera_combo.configure(values=["all"] + [str(k + 1) for k in range(max(1, self._n_seen))])
            except tk.TclError:
                self._camera_combo = None

    # ── inspector ──────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        row = tk.Frame(parent)
        row.pack(fill="x")
        lbl = tk.Label(row, text="Camera:", font=("Arial", 9))
        lbl.pack(side="left")
        self._camera_combo = ttk.Combobox(row, textvariable=self._camera_var, width=6,
                                          values=["all"] + [str(k + 1) for k in range(max(1, self._n_seen))])
        self._camera_combo.pack(side="left", padx=4)
        self._camera_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_camera())
        self._camera_combo.bind("<Return>", lambda _e: self._on_camera())
        tip = ("Which camera(s) to output.\nall: every camera (with more than one, the part outputs are lists, "
               "one entry per camera).\n1, 2, ...: only that camera, as single arrays.\n"
               "Recommended: all; a number to feed one camera into a single-camera node.")
        add_tooltip(lbl, tip)
        add_tooltip(self._camera_combo, tip)
        tk.Label(parent, font=("Arial", 8), fg="#4a5568", justify="left", anchor="w", wraplength=420, text=(
            "camParams connected: it is split into imgSize, rvec, tvec, cmat, dvec. Otherwise the parts "
            "are packed into camParams = [w, h, rvec(3), tvec(3), cmat(9, row-major), dist(n)].")).pack(
            fill="x", pady=(4, 2))
        self._report_text = tk.Text(parent, height=14, width=60, font=("Consolas", 8), relief=tk.FLAT, bg="#f7f8fa")
        self._report_text.pack(fill="both", expand=True)
        add_tooltip(self._report_text, "The values of the last conversion.")
        self._set_report(self._face_var.get(), self._report)

    def close_inspector(self) -> None:
        super().close_inspector()
        self._report_text = None
        self._camera_combo = None

    def _on_camera(self) -> None:
        if self._request_downstream is not None:
            self._request_downstream(self.node_id)

    def get_help_text(self) -> str:
        return HELP_TEXT

    def get_params(self) -> dict:
        return {"camera": self._camera_var.get()}

    def set_params(self, params: dict) -> None:
        self._camera_var.set(str(params.get("camera", "all")))
