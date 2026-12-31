# node_editor/nodes/fine_sync_node.py
"""
Fine Sync node: small corrections of the photo times of several cameras that
make the triangulation reprojection error smallest. See HELP_TEXT and
node_editor/fine_sync_engine.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from node_editor import cam_params as cp
from node_editor import fine_sync_engine as fs
from node_editor.base_node import BaseNode
from node_editor.execution import ExecutionMode
from node_editor.job_progress import run_job
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory
from node_editor.node_help import show_node_help
from node_editor.tooltip import add_tooltip
from node_editor.tracking_ui import Form, pin_table

HELP_TEXT = """\
Fine Sync
=========
Photo times from clocks, EXIF or a motion signal are right to about 0.1-0.5 s.
A point that moves at 5 px/s is then seen up to 2 px beside its place, and the
rays of the cameras miss each other. This node uses that: it finds the small
corrections of the photo times with the smallest triangulation reprojection
error, for all cameras together.

HOW TO USE
  1. Connect tracks (from Camera Motion Correction or Surface Mesh Tracker),
     cam_params (with poses), and t / names (from Common Timeline).
  2. Choose the reference camera: its times are not changed.
  3. Press Run (background, about a minute). Until then the times are passed
     on unchanged.
  4. Connect t and names to Time Resample.

METHOD
  Every camera's points are interpolated to the reference camera's photo times
  and triangulated. A time error d of a camera shifts its points by velocity x
  d; the part of that shift no 3D position can explain is reprojection error,
  and is linear in d. So d comes from least squares over all points and times
  (repeated a few times, large errors get less weight). For every point its
  constant error and the error that goes with its position are taken out
  first: these come from the calibration, not from the time.

MODEL OF THE CORRECTION
  offset        one number per camera
  offset+rate   the camera's clock also runs a little fast or slow
  segment cameras   for these cameras one more number per recording segment
                (between pauses): cameras whose photos carry whole seconds only,
                so that their time is known separately in every segment. Leave
                cameras with a good clock out: then their offset and rate tie
                the whole record together, which is much better determined.
                With whole seconds the photos of a long segment still show the
                clock's phase to some 0.01 s, of a short one only to 0.3 s.
                Photo Timestamp Refine knows which is which: connect its
                t_sigma, then only the uncertain segments are free.

WHAT IT CANNOT SEE WELL
  Motion along the line between two cameras (sideways motion, cameras side by
  side) changes the depth, not the reprojection error. A COMMON shift of all
  other cameras against the reference is then found only from the smaller
  motion across that line. The result therefore shows +- (one standard
  deviation, from the scatter between blocks of time) for every correction and
  for the common shift, and an independent depth check: the common shift that
  would explain an out-of-plane displacement following the in-plane velocity.
  Both should agree within their +-.

INPUT PINS
  tracks, cam_params, t (C_t, n) photo times (s), names (one per row of t)
  t_sigma      optional, accuracy (s) of the photo times of the segment camera
OUTPUT PINS
  t            corrected times, same rows as the input t. Rows of cameras that
               are not tracked, and of the reference camera, are unchanged.
  names        passed on
  correction   (C_t, n) what was added to the times (s)
"""

DEFAULTS = {"ref_camera": "1", "model": "offset+rate", "seg_cams": "", "prior": "1.0", "seg_prior": "0.3", "max_points": "400", "max_gap": "3.0",
            "seg_gap": "4.0", "block": "120", "result_file": ""}

TIPS = {
    "ref_camera": "Camera whose times are not changed: its number in the track set (1 = first) or its name. Take the "
                  "camera with the best clock, and the same one as in Time Resample.",
    "model": "offset: one correction per camera. offset+rate (suggested for records longer than some minutes): also a "
             "clock that runs a little fast or slow.",
    "seg_cams": "Names (or numbers, 1 = first) of the cameras that get an extra correction in every recording segment, "
                "separated by commas. For cameras whose photos carry whole seconds only (DJI). Empty = none.",
    "seg_prior": "Seconds. How large the extra corrections of the segments may reasonably be (one standard "
                 "deviation): 0.2-0.5 for a clock with whole seconds.",
    "prior": "Seconds. How large a correction may reasonably be (one standard deviation). It only matters where the "
             "motion is too small to tell. About the accuracy of the coarse times: 0.3-2 s.",
    "max_points": "Number of points used (the fast ones first, spread over the surface). 200-800. More = steadier, slower.",
    "max_gap": "Seconds: no interpolation between two photos farther apart than this (paused recording). About 1.5 x "
               "the photo interval: 3 s for 2 s photos.",
    "seg_gap": "Seconds: a longer pause between two photos of the reference camera starts a new recording segment. "
               "About 2 x the photo interval.",
    "block": "Seconds: length of the blocks of time whose scatter gives the +- values. Longer than one load cycle "
             "gives safer (larger) values. 60-300.",
    "result_file": "File the result is saved in (.npz, relative to the project folder); it is read again when the "
                   "project is opened. Empty = <project>_<node>_fine_sync.npz.",
}

PINS = [("in", "tracks", "Track set from Camera Motion Correction (tracks_out) or Surface Mesh Tracker (tracks)."),
        ("in", "cam_params", "(C, 17 + n) calibration with poses, same camera order as the track set."),
        ("in", "t", "(C_t, n) photo times (s) per camera: Common Timeline 't'."),
        ("in", "names", "Camera names of the rows of t: Common Timeline 'names' (one per line)."),
        ("in", "t_sigma", "Optional: (n,) accuracy (s) of every photo time of the segment camera (Photo Timestamp Refine "
                          "t_sigma), or (C_t, n) with the rows of t for several segment cameras."),
        ("out", "t", "(C_t, n) corrected photo times (s): connect to Time Resample t."),
        ("out", "names", "Camera names, passed on."),
        ("out", "correction", "(C_t, n) seconds added to the times.")]


def match_rows(track_names, names) -> list:
    """Row of `names` for every tracked camera (None = no such row)."""
    low = [n.lower() for n in names]
    out = []
    for n in track_names:
        w = n.lower()
        if w in low:
            out.append(low.index(w))
            continue
        cand = [i for i, x in enumerate(low) if x.startswith(w) or w.startswith(x)]
        out.append(cand[0] if len(cand) == 1 else None)
    return out


class FineSyncNode(BaseNode):
    """Corrects photo times so that the triangulation reprojection error is smallest."""

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "fine_sync"
    DISPLAY_NAME = "Fine Sync"
    SEARCH_KEYWORDS = ("synchronize", "sync", "time offset", "clock", "reprojection error", "triangulation", "timeline",
                       "multi camera")
    CATEGORY = "process"
    NODE_WIDTH = 250
    NODE_HEIGHT = 170
    HELP_TEXT = HELP_TEXT

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._vars = {k: tk.StringVar(value=v) for k, v in DEFAULTS.items()}
        self._face_var = tk.StringVar(value="connect tracks, cam_params, t")
        self._info_var = tk.StringVar(value="")
        self._last_inputs: dict = {}
        self._result: dict | None = None
        self._file_key = None
        self._running = False
        self._fig = self._figcanvas = None

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef("tracks", PinType.ANY, "tracks"), PinDef("cam_params", PinType.ARRAY, "cam_params"),
                    PinDef("t", PinType.ARRAY, "t"), PinDef("names", PinType.STRING, "names", optional=True),
                    PinDef("t_sigma", PinType.ARRAY, "t_sigma", optional=True)],
            outputs=[PinDef("t", PinType.ARRAY, "t"), PinDef("names", PinType.STRING, "names"),
                     PinDef("correction", PinType.ARRAY, "correction")])

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(x, y, x + w, y + h, fill="#eef6ee", outline="#4c8a5b",
                                                       width=2, tags=(self.node_id, "node_body"))
        self._title_item = self.canvas.create_text(x + w / 2, y + 13, text=self.DISPLAY_NAME,
                                                   font=("Arial", 9, "bold"), fill="#2f6b3b", tags=(self.node_id,))
        lbl = tk.Label(self.canvas, textvariable=self._face_var, font=("Arial", 8), bg="#eef6ee", fg="#35523c",
                       justify="left", wraplength=w - 20)
        self.canvas.create_window(x + w / 2, y + h / 2 + 8, window=lbl, tags=(self.node_id,))
        self._canvas_items += [self._body_rect, self._title_item]

    # ── paths ─────────────────────────────────────────────────────────────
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

    def result_path(self) -> str:
        f = self._vars["result_file"].get().strip()
        if not f:
            from node_editor.project_context import get_project_file_path
            pf = get_project_file_path()
            f = f"{Path(pf).stem if pf else 'project'}_{self.node_id}_fine_sync.npz"
        return self._abs(f)

    # ── inputs ────────────────────────────────────────────────────────────
    def _settings(self) -> dict:
        try:
            s = {"model": self._vars["model"].get(), "prior": float(self._vars["prior"].get()),
                 "seg_prior": float(self._vars["seg_prior"].get()),
                 "max_points": int(self._vars["max_points"].get()), "max_gap": float(self._vars["max_gap"].get()),
                 "seg_gap": float(self._vars["seg_gap"].get()), "block": float(self._vars["block"].get())}
        except ValueError as e:
            raise ValueError(f"a setting is not a number: {e}")
        if s["model"] not in fs.MODELS:
            raise ValueError(f"model: one of {', '.join(fs.MODELS)}")
        if s["prior"] <= 0 or s["seg_prior"] <= 0 or s["max_points"] < 10 or s["max_gap"] <= 0 or s["seg_gap"] <= 0 or s["block"] <= 0:
            raise ValueError("prior, max gap, segment gap and block must be > 0, points >= 10")
        return s

    @staticmethod
    def _camera(text: str, names) -> int:
        w, low = text.strip().lower(), [n.lower() for n in names]
        if w.isdigit() and 1 <= int(w) <= len(low):
            return int(w) - 1
        if w in low:
            return low.index(w)
        raise ValueError(f"camera '{text.strip()}' is not one of {', '.join(names)}")

    def _prepare(self, inputs) -> dict:
        ts = inputs["tracks"]
        t = np.atleast_2d(np.asarray(inputs["t"], float))
        names = [s.strip() for s in str(inputs.get("names") or "").splitlines() if s.strip()]
        if len(names) != len(t):
            if len(t) != len(ts["cams"]):
                raise ValueError(f"names must have one line per row of t ({len(t)})")
            names = list(ts["names"])
        rows = match_rows(ts["names"], names)
        ref = self._camera(self._vars["ref_camera"].get(), ts["names"])
        seg = [self._camera(w, ts["names"]) for w in self._vars["seg_cams"].get().replace("\n", ",").split(",") if w.strip()]
        cams3 = []
        prm = cp.split(inputs.get("cam_params"))
        if len(prm) != len(ts["cams"]):
            raise ValueError(f"cam_params has {len(prm)} cameras, the track set {len(ts['cams'])}")
        for q in prm:
            u = None if q is None else cp.unpack(q)
            if u is None or u["rvec"] is None:
                raise ValueError("every camera needs a pose in cam_params")
            cams3.append((u["K"], u["D"], u["rvec"], u["tvec"]))
        sig = inputs.get("t_sigma")
        if sig is not None:
            sig = np.asarray(sig, float)
            if sig.ndim == 1 and len(seg) != 1:
                raise ValueError("t_sigma of one camera needs exactly one segment camera")
        pts, times, seg_sigma = [], [], {}
        for c, cam in enumerate(ts["cams"]):
            if cam is None or rows[c] is None:
                pts.append(None)
                times.append(None)
                continue
            d = int(cam.get("done", len(cam["frames"])))
            fr = np.asarray(cam["frames"][:d], int)
            if fr.max() >= t.shape[1]:
                raise ValueError(f"{ts['names'][c]}: photo {fr.max() + 1} is tracked but t has {t.shape[1]} columns")
            tc = t[rows[c], fr]
            ok = np.isfinite(tc)
            pts.append(np.asarray(cam["pts"][:d])[ok])
            if sig is not None and c in seg:
                row = sig if sig.ndim == 1 else sig[rows[c]]
                if fr.max() >= len(row):
                    raise ValueError(f"t_sigma has {len(row)} values, but photo {fr.max() + 1} of {ts['names'][c]} is tracked")
                seg_sigma[c] = row[fr][ok]
            times.append(tc[ok])
        return {"cams": cams3, "pts": pts, "times": times, "ref": ref, "rows": rows, "names": names, "t": t,
                "track_names": list(ts["names"]), "seg_cams": seg, "seg_sigma": seg_sigma}

    def _signature(self, p) -> str:
        h = hashlib.sha1(np.nan_to_num(p["t"], nan=-1.0).round(4).tobytes())
        for q in p["cams"]:
            for a in q:
                h.update(np.asarray(a, float).round(8).tobytes())
        for x in p["pts"]:
            if x is not None:
                h.update(np.nan_to_num(x[::max(1, len(x) // 20), ::37], nan=-1.0).round(2).tobytes())
        h.update(json.dumps([p["ref"], p["names"], p["track_names"]]).encode())
        return h.hexdigest()

    # ── compute ───────────────────────────────────────────────────────────
    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        if not isinstance(inputs.get("tracks"), dict) or inputs.get("t") is None or inputs.get("cam_params") is None:
            self._face_var.set("connect tracks, cam_params, t")
            self.set_status("idle", "#888888")
            return {}
        try:
            p = self._prepare(inputs)
            self._load()
        except Exception as e:                                       # noqa: BLE001
            self._face_var.set(f"error: {e}")
            self.set_status("error", "#cc0000")
            return {}
        out = {"t": p["t"], "names": "\n".join(p["names"]), "correction": np.zeros_like(p["t"])}
        r = self._result
        if r is None or str(r["signature"]) != self._signature(p):
            self._face_var.set("times NOT corrected:\n" + ("press Run in the inspector" if r is None else
                                                          "the inputs changed, press Run again"))
            self.set_status("partial", "#cc8800")
            self._show()
            return out
        out["correction"] = np.asarray(r["correction"], float)
        out["t"] = p["t"] + out["correction"]
        self._face_var.set("\n".join(self._lines(r, short=True)))
        self.set_status("ok", "#2f6b3b")
        self._show()
        return out

    def _load(self) -> None:
        path = self.result_path()
        key = (path, os.path.getmtime(path)) if os.path.isfile(path) else None
        if key == self._file_key and self._result is not None:
            return
        self._file_key, self._result = key, None
        if key is not None:
            with np.load(path, allow_pickle=False) as z:
                self._result = {k: z[k] for k in z.files}

    @staticmethod
    def _lines(r, short=False) -> list[str]:
        names, model = [str(n) for n in r["movers"]], str(r["model"])
        out = []

        K = int(r["n_main"])

        def val(v, s):
            return f"{v[0]:+.3f} +- {s[0]:.3f} s" + (f", rate {v[1]:+.3f} +- {s[1]:.3f}" if K > 1 else "")
        for n, v, s in zip(names, r["par"], r["sigma"]):
            out.append(f"{n}: {val(v, s)}")
            if np.any(s[K:] > 0):
                out.append(f"  and {v[K:].min():+.2f} .. {v[K:].max():+.2f} s in {len(v) - K} segments")
        if len(names) > 1:
            out.append(f"common shift: {val(r['common'], r['common_sigma'])}")
        out.append(f"median error {float(r['median0']):.3f} -> {float(r['median1']):.3f} px")
        if not short:
            if model == "offset+rate":
                out.append("rate = correction (s) at the end of the record minus the one\n  at its middle")
            out.append(f"depth check, common shift still missing:\n  before {float(r['depth0'][0]):+.3f} +- "
                       f"{float(r['depth0'][1]):.3f} s, after {float(r['depth1'][0]):+.3f} +- {float(r['depth1'][1]):.3f} s")
        return out

    # ── run ───────────────────────────────────────────────────────────────
    def run(self, headless: bool = False, log=None):
        """Solve (GUI: background job). headless=True runs in this thread and returns the result."""
        if self._running:
            return None
        i = self._last_inputs
        if not isinstance(i.get("tracks"), dict) or i.get("t") is None or i.get("cam_params") is None:
            raise ValueError("connect tracks, cam_params and t first")
        p, s = self._prepare(i), self._settings()
        path = self.result_path()

        def work(job):
            def prog(k, n, med):
                if job is not None:
                    job.done, job.total, job.text = k, n + 1, f"iteration {k}: median error {med:.3f} px"
                elif log is not None:
                    log(f"iteration {k}: median error {med:.4f} px")
            r = fs.solve(p["cams"], p["pts"], p["times"], p["ref"], seg_cams=p["seg_cams"], seg_sigma=p["seg_sigma"], progress=prog,
                         check=job.check if job is not None else None, **s)
            corr = np.zeros_like(p["t"])
            for k, c in enumerate(r["movers"]):
                row = p["t"][p["rows"][c]]
                ok = np.isfinite(row)
                corr[p["rows"][c], ok] = fs.basis(s["model"], row[ok], r["range"], r["starts"]) @ r["par"][k]
            d0 = fs.depth_check(r["T"], r["X0"], r["gain"], block=s["block"])
            d1 = fs.depth_check(r["T"], r["X"], r["gain"], block=s["block"])
            n0, n1 = (np.linalg.norm(r[k], axis=2) for k in ("resid0", "resid1"))
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    m0, m1 = np.nanmedian(n0, 1), np.nanmedian(n1, 1)
            cv, mv = r["curves"], r["movers"]
            res = {"signature": np.array(self._signature(p)), "model": np.array(s["model"]),
                   "movers": np.array([p["track_names"][c] for c in mv]), "ref": np.array(p["track_names"][p["ref"]]),
                   "par": r["par"], "sigma": r["sigma"], "common": r["common"].get("value", np.zeros(0)),
                   "common_sigma": r["common"].get("sigma", np.zeros(0)), "correction": corr, "median0": r["median0"],
                   "median1": r["median1"], "rms0": r["rms0"], "rms1": r["rms1"], "depth0": [d0["shift"], d0["sigma"]],
                   "depth1": [d1["shift"], d1["sigma"]], "T": r["T"], "err0": m0, "err1": m1, "starts": r["starts"],
                   "range": r["range"], "n_main": r["n_main"], "sd": r["sd"], "shift": cv["shift"], "single": np.array([cv["single"][c] for c in mv]),
                   "together": cv["common"] if cv["common"] is not None else np.zeros(0)}
            res = {k: np.asarray(v) for k, v in res.items()}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".part"
            with open(tmp, "wb") as fh:
                np.savez(fh, **res)
            os.replace(tmp, path)
            return res

        def done(res):
            self._result, self._file_key = res, (path, os.path.getmtime(path))
            self._vars["result_file"].set(self._rel(path))
        if headless:
            done(work(None))
            return self._result

        def finished(res):
            done(res)
            self._recompute()

        def fin():
            self._running = False
        self._running = True
        run_job(self, "Fine Sync", work, finished, on_finally=fin)
        return None

    def _recompute(self) -> None:
        if self._request_downstream:
            self._request_downstream(self.node_id)
        else:
            self.compute(self._last_inputs)

    # ── params ────────────────────────────────────────────────────────────
    def get_params(self) -> dict:
        p = {k: v.get() for k, v in self._vars.items()}
        if p["result_file"].strip():
            p["result_file"] = self._rel(self._abs(p["result_file"]))
        return p

    def set_params(self, params: dict) -> None:
        for k, v in (params or {}).items():
            if k in self._vars:
                self._vars[k].set(str(v))
        self._result = self._file_key = None

    # ── inspector ─────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        pane = tk.PanedWindow(parent, orient="horizontal", sashwidth=5)
        pane.pack(fill="both", expand=True)
        left, right = tk.Frame(pane), tk.Frame(pane)
        pane.add(left, minsize=380)
        pane.add(right, minsize=420)
        f = Form(left)
        f.section("Time corrections", "Which camera keeps its times and what the corrections of the others may look like.")
        f.entry("reference camera", self._vars["ref_camera"], TIPS["ref_camera"])
        f.combo("model", self._vars["model"], fs.MODELS, TIPS["model"])
        f.entry("prior +- s", self._vars["prior"], TIPS["prior"])
        f.entry("segment cameras", self._vars["seg_cams"], TIPS["seg_cams"])
        f.entry("segment prior +- s", self._vars["seg_prior"], TIPS["seg_prior"])
        f.section("Data")
        f.entry("points", self._vars["max_points"], TIPS["max_points"])
        f.entry("max gap s", self._vars["max_gap"], TIPS["max_gap"])
        f.entry("segment gap s", self._vars["seg_gap"], TIPS["seg_gap"])
        f.entry("block s", self._vars["block"], TIPS["block"])
        f.section("Result")
        f.entry("result file", self._vars["result_file"], TIPS["result_file"], width=30)
        f.buttons([("Run", lambda: self._safe(self.run), "Find the time corrections in the background with these "
                                                          "settings, save them and pass the corrected times on."),
                   ("Help", lambda: show_node_help(parent, self),
                    "How the node works.")])
        f.info(self._info_var, "Correction of each camera with +- one standard deviation, the common shift of all of them "
                               "against the reference, the median error before and after, and the depth check.", 400)
        pin_table(left, PINS).grid(row=f.row, column=0, columnspan=3, sticky="we", pady=4)
        left.columnconfigure(1, weight=1)
        self._fig = Figure(figsize=(5.4, 6.6), dpi=90)
        self._figcanvas = FigureCanvasTkAgg(self._fig, master=right)
        self._figcanvas.get_tk_widget().pack(fill="both", expand=True)
        add_tooltip(self._figcanvas.get_tk_widget(),
                    "Top: median error (px) of the fast points if a camera got an extra shift (s). A sharp valley at 0 = "
                    "well determined; the dashed common curve is flatter when the cameras stand side by side.\n"
                    "Middle: the correction of each camera over time, with +- one standard deviation.\n"
                    "Bottom: median error of all points at each time, before and after.")
        self._show()

    def close_inspector(self) -> None:
        super().close_inspector()
        self._fig = self._figcanvas = None

    def _safe(self, fn):
        try:
            fn()
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror(self.DISPLAY_NAME, str(e), parent=self._dlg_parent())

    def _dlg_parent(self):
        try:
            return self._figcanvas.get_tk_widget().winfo_toplevel() if self._figcanvas else self.canvas.winfo_toplevel()
        except tk.TclError:
            return None

    def _show(self) -> None:
        r = self._result
        self._info_var.set("\n".join(self._lines(r)) if r is not None else "not solved yet: press Run")
        if self._fig is None:
            return
        try:
            if not self._figcanvas.get_tk_widget().winfo_exists():
                return
        except tk.TclError:
            return
        self._fig.clear()
        if r is not None:
            draw(self._fig, r)
        self._figcanvas.draw_idle()


def draw(fig, r) -> None:
    """The three plots of a result (also used by scripts)."""
    a, b, c = fig.subplots(3, 1)
    names = [str(n) for n in r["movers"]]
    colors = ["#2a78c2", "#d9822b", "#4c8a5b", "#a04c9c", "#8a6d3b"]
    for k, n in enumerate(names):
        a.plot(r["shift"], r["single"][k], color=colors[k % 5], lw=1.5, label=n)
    if len(r["together"]):
        a.plot(r["shift"], r["together"], color="#444444", lw=1.5, ls="--", label="all together")
    a.set_xlabel("extra shift (s)", fontsize=8)
    a.set_ylabel("median error (px)", fontsize=8)
    t = r["T"]
    m = (t - t[0]) / 60
    y = fs.basis(str(r["model"]), t, r["range"], r["starts"]) @ r["par"].T
    for k, n in enumerate(names):
        b.plot(m, y[:, k], color=colors[k % 5], lw=1.5, label=n)
        b.fill_between(m, y[:, k] - r["sd"][k], y[:, k] + r["sd"][k], color=colors[k % 5], alpha=0.25, lw=0)
    b.set_ylabel("correction (s)", fontsize=8)
    c.plot(m, r["err0"], ".", ms=2, color="#b0b0b0", label="before")
    c.plot(m, r["err1"], ".", ms=2, color="#2a78c2", label="after")
    top = np.nanpercentile(np.r_[r["err0"], r["err1"]], 99.5)
    c.set_ylim(0, 1.1 * top if np.isfinite(top) and top > 0 else 1)
    c.set_ylabel("median error (px)", fontsize=8)
    for ax in (b, c):
        ax.set_xlabel("time (min)", fontsize=8)
    for ax in (a, b, c):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
