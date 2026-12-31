# node_editor/nodes/surface_mesh_tracker_node.py
"""
Surface Mesh Tracker node: tracks the mesh points of one or more Surface
Mesh Matcher nodes through the photo sequences of all cameras (pyramid
template matching, sub-pixel), in parallel per camera. See HELP_TEXT and
node_editor/mesh_tracking_engine.py.
"""

from __future__ import annotations

import importlib.util
import os
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np

from node_editor import mesh_tracking_engine as mt
from node_editor import track_split
from node_editor.base_node import BaseNode
from node_editor.execution import ExecutionMode
from node_editor.job_progress import run_job
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory, get_project_file_path
from node_editor.node_help import show_node_help
from node_editor.tooltip import add_tooltip
from node_editor.tracking_ui import Form, ZoomView, pin_table

N_SETS = 3

HELP_TEXT = """\
Surface Mesh Tracker
====================
Tracks the mesh points of up to 3 point sets (e.g. the three surfaces of a
specimen, each from a Surface Mesh Matcher) through the photos of every
camera. The result goes on to Camera Motion Correction and Time Resample.

INPUT PINS
  img_pts_1..3  (C, N, 2)  initial image points of each set, one row per
                           camera (camParams order), NaN = not seen. From a
                           Surface Mesh Matcher's imgPts.
  grid_shape_1..3 (2,)     rows, cols of each set (Matcher's gridShape):
                           enables the neighbour check.
OUTPUT PIN
  tracks        track set (dict): per camera the tracked photos, points
                (S, N, 2), match quality and status (see the engine module).

PHOTOS
  Folders, one per line in camParams order ('-' = camera not tracked).
  Photos are taken in natural name order, the same order Photo Timestamp
  Refine and Common Timeline number them, so the photo numbers match the
  common time axis. Frames: 'all', or 1-based ranges '1300:1400',
  '1:1563:2' (one line for all cameras, or one per camera). Reference photo:
  the photo the initial points belong to (1 = the first; one value or one
  per camera). Relative paths: to the project folder.

METHOD
  Every template comes from the reference photo (fixed reference: errors
  do not add up). The search in a photo starts where the point was in the
  previous one, so 'search' only covers the motion between two photos; the
  first photo uses a wide coarse search. Matching: coarse-to-fine image
  pyramid, ZNCC (TM_CCOEFF_NORMED), sub-pixel paraboloid peak.
  Key frames (key ZNCC > 0): a point whose match quality falls below it gets
  a new template from that photo; useful when cracks change the surface.
  Neighbour check: a point whose displacement disagrees with its 8 mesh
  neighbours by more than 'neighbour tol' px is searched again around the
  neighbours' prediction; still wrong = NaN for that photo.
  Matching: 'template' uses the template match as it is: the template only
  moves, it does not rotate or deform. 'affine' and 'quadratic' then refine
  every match with a subset that follows the surface: affine = rotation and
  strain; quadratic = bending too, for buckled plates, where the other two
  flatten the top of the buckle. Quadratic is noisier on flat areas. Where
  the refinement fails the template match is kept. Both need the Python
  package numba and take longer.
  Cameras run in parallel threads. 'processes' > 1 is several times faster:
  every camera's photos are cut into pieces tracked at the same time. The
  result is the same (each photo is matched with the reference photo), but
  'first search' must then cover the largest motion of the whole test. The
  photo at each joint is tracked twice and the difference is reported.

RUN / RESULT
  Run starts tracking in the background (progress window, Cancel keeps the
  photos done). The result is saved to the result file (default: next to
  the project, <project>__<node>__tracks.npz) every 200 photos and at the
  end, and loaded again when the project is opened. Resume continues a
  partly done result. The project stores only the file name.

PREVIEW
  Camera / photo: shows the tracked points on that photo. Green = tracked,
  yellow = fixed by the neighbour check, red = failed in this photo.
"""

DEFAULTS = {
    "folders": "", "pattern": "*.jpg;*.jpeg", "frames": "all", "ref_photo": "1",
    "template": "41", "search": "14", "first_search": "96", "levels": "2", "first_levels": "4",
    "min_cc": "0.6", "fine": "4", "key_cc": "0", "neighbor_tol": "3",
    "matching": "template", "threads": "auto", "processes": "1", "result_file": "",
}

TIPS = {
    "folders": "Photo folder of each camera, one per line, in camParams order (the order of the rows of "
               "img_pts). '-' = do not track that camera. Relative paths are relative to the project folder. "
               "Photos are used in natural name order (as Photo Timestamp Refine / Common Timeline number them). "
               "A line may also be a .txt photo list (one photo path per line, relative to the list file) for "
               "photos spread over several folders: the order is the list's order and 'pattern' is not used; "
               "name it <camera>__anything.txt. The timeline must number the photos in the same order.",
    "pattern": "File name patterns, separated by ';' (case ignored). Default '*.jpg;*.jpeg'.",
    "frames": "Which photos to track, 1-based: 'all', '1300:1400', '1:1563:2' (every 2nd), several ranges "
              "separated by spaces. One line = all cameras, or one line per camera. Start with a short range "
              "to check the settings, then 'all'.",
    "ref_photo": "Photo number (1 = first of the folder) that the initial points (img_pts) belong to: the "
                 "templates are cut from it. One value or one per line per camera. Usually 1 (initial state).",
    "template": "Template size in pixels (full resolution), odd. About the mesh spacing in pixels: 31-61. "
                "Larger = more texture, more robust, but follows local deformation less. Suggested 41 for "
                "25 mm mesh at about 1 px/mm.",
    "search": "Largest motion (+- pixels) between two consecutive tracked photos. Set a bit above the fastest "
              "motion per photo (0924: ~4 px/photo at the bottom, so 14 leaves margin). Larger = slower and a "
              "higher risk of a wrong match.",
    "first_search": "Search range (+- pixels) for the first tracked photo, measured from the reference photo. "
                    "Must cover the motion from the reference photo to the first tracked one (0924 window "
                    "starting at a load peak: ~60 px, so 96).",
    "levels": "Pyramid levels for consecutive photos (1 = full resolution only). 2 is enough for small motion; "
              "more levels allow a larger search quickly.",
    "first_levels": "Pyramid levels for the first photo (wide search). 3-4.",
    "min_cc": "Match quality (ZNCC, 0-1) needed to accept a match; below it the point is NaN in that photo and "
              "searched again in the next. 0.5-0.7. Lower keeps more points in damaged areas but accepts "
              "doubtful matches.",
    "fine": "After the coarsest pyramid level each finer level searches +- this many pixels around the coarse "
            "result. 3-6. Increase if points fail on fine levels.",
    "key_cc": "Key frames: 0 = off (every template from the reference photo, no drift). E.g. 0.75 = a point "
              "whose match quality falls below 0.75 (but is still >= min ZNCC) takes a new template from that "
              "photo. Use when cracking changes the surface; each switch can add ~0.02 px drift.",
    "neighbor_tol": "Neighbour check tolerance in pixels (0 = off; needs grid_shape). A point whose displacement "
                    "differs from the median of its 8 neighbours by more is searched again around the "
                    "neighbours' prediction. 2-5 px. Smaller catches more wrong matches but may reject real "
                    "local deformation (cracks).",
    "matching": "How the final position of a point is found.\n"
                "template: the template only moves (fast).\n"
                "affine: then refined, the subset also rotates and stretches with the surface.\n"
                "quadratic: the subset also bends.\n"
                "Recommended: template for a first run; affine when the specimen rotates or strains; quadratic with "
                "template 41 px for buckled plates. Affine and quadratic need numba and take longer.\n"
                "Risk: template and affine underestimate the top of a buckle, more with a larger template; quadratic "
                "is noisier where the surface stays flat.",
    "threads": "Cameras tracked at the same time: 'auto' = one thread per camera (up to the CPU count), or a "
               "number. Use 1 if the computer becomes unresponsive.",
    "processes": "1 = one thread per camera. More = the photos of every camera are cut into pieces that are tracked at "
                 "the same time in this many processes (about 0.6 GB of memory each): several times faster. Advised: "
                 "up to half the number of logical processors. Needs key ZNCC 0, and 'first search' larger than the "
                 "largest motion of the whole test. Not used together with Resume of an unfinished result: a "
                 "cancelled run goes on with its finished pieces when you press Run again.",
    "result_file": "File the result is saved to (.npz) and loaded from when the project opens. Empty = "
                   "<project name>__<node>__tracks.npz next to the project.",
}

PINS = [("in", "img_pts_1..3", "Initial image points of each point set, (C, N, 2), one row per camera in camParams "
                               "order, NaN = not seen. Connect a Surface Mesh Matcher's imgPts."),
        ("in", "grid_shape_1..3", "Rows, cols of each set (Surface Mesh Matcher gridShape). Needed for the "
                                  "neighbour check; without it the check is off for that set."),
        ("out", "tracks", "Track set: per camera the tracked photo files and numbers, points (S, N, 2) in pixels "
                          "(NaN = failed), match quality, status. Connect to Camera Motion Correction (or "
                          "directly to Time Resample).")]

STATUS_COL = {1: "#00d000", 2: "#ffd000", 0: "#ff3030"}


class SurfaceMeshTrackerNode(BaseNode):
    """Tracks mesh points of several surfaces through every camera's photo sequence."""

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "surface_mesh_tracker"
    DISPLAY_NAME = "Surface Mesh Tracker"
    SEARCH_KEYWORDS = ("track", "tracking", "mesh", "surface", "template", "pyramid", "DIC", "multi camera",
                       "time series", "sub-pixel")
    CATEGORY = "process"
    NODE_WIDTH = 250
    NODE_HEIGHT = 140
    HELP_TEXT = HELP_TEXT

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._vars = {k: tk.StringVar(value=v) for k, v in DEFAULTS.items()}
        self._face_var = tk.StringVar(value="no result yet\n(inspector: Run)")
        self._info_var = tk.StringVar(value="")
        self._result: dict | None = None
        self._last_inputs: dict = {}
        self._joint_notes: list[str] = []
        self._running = False
        self._view: ZoomView | None = None
        self._prev_cam = tk.IntVar(value=1)
        self._prev_frame = tk.IntVar(value=1)
        self._img = None
        self._img_key = None
        self._texts = {}

    # ── pins ──────────────────────────────────────────────────────────────
    def get_pin_schema(self) -> PinSchema:
        ins = []
        for i in range(1, N_SETS + 1):
            ins.append(PinDef(f"img_pts_{i}", PinType.ARRAY, f"img_pts_{i}", optional=i > 1))
        for i in range(1, N_SETS + 1):
            ins.append(PinDef(f"grid_shape_{i}", PinType.ARRAY, f"grid_shape_{i}", optional=True))
        return PinSchema(inputs=ins, outputs=[PinDef("tracks", PinType.ANY, "tracks")])

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(x, y, x + w, y + h, fill="#eef3fb", outline="#4f6f9a",
                                                       width=2, tags=(self.node_id, "node_body"))
        self._title_item = self.canvas.create_text(x + w / 2, y + 13, text=self.DISPLAY_NAME,
                                                   font=("Arial", 9, "bold"), fill="#2f4f7b", tags=(self.node_id,))
        lbl = tk.Label(self.canvas, textvariable=self._face_var, font=("Arial", 8), bg="#eef3fb", fg="#2f3f5f",
                       justify="left", wraplength=w - 20)
        self.canvas.create_window(x + w / 2, y + h / 2 + 8, window=lbl, tags=(self.node_id,))
        self._canvas_items += [self._body_rect, self._title_item]

    def _dlg_parent(self):
        return self._inspector_win if self.is_inspector_open() else self.canvas.winfo_toplevel()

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
        if base is None:
            return p
        try:
            return os.path.relpath(p, base)
        except ValueError:
            return p

    def _folders(self) -> list[str]:
        out = []
        for ln in self._vars["folders"].get().splitlines():
            ln = ln.strip()
            if not ln:
                continue
            out.append("" if ln == "-" else self._abs(ln))
        return out

    def result_path(self) -> str:
        f = self._vars["result_file"].get().strip()
        if f:
            return self._abs(f)
        proj = get_project_file_path()
        stem = Path(proj).stem if proj is not None else "project"
        base = get_project_directory() or Path.cwd()
        name = (getattr(self, "node_name", "") or self.node_id).strip().replace(" ", "_")
        return os.path.join(str(base), f"{stem}__{name}__tracks.npz")

    # ── inputs ────────────────────────────────────────────────────────────
    def _input_sets(self, inputs: dict):
        sets, shapes = [], []
        for i in range(1, N_SETS + 1):
            p = inputs.get(f"img_pts_{i}")
            if p is None:
                continue
            p = np.asarray(p, float)
            if p.ndim == 2:
                p = p[None]
            if p.ndim != 3 or p.shape[2] != 2:
                raise ValueError(f"img_pts_{i} must be (C, N, 2); got {p.shape}")
            g = inputs.get(f"grid_shape_{i}")
            gs = None
            if g is not None:
                r, c = (int(round(float(v))) for v in np.asarray(g, float).ravel()[:2])
                gs = [r, c] if r * c == p.shape[1] else None
            sets.append(p)
            shapes.append(gs)
        if not sets:
            raise ValueError("connect img_pts_1 (Surface Mesh Matcher imgPts)")
        C = max(s.shape[0] for s in sets)
        sets = [np.concatenate([s, np.full((C - s.shape[0],) + s.shape[1:], np.nan)]) if s.shape[0] < C else s
                for s in sets]
        p0 = np.concatenate(sets, axis=1)
        return p0, [s.shape[1] for s in sets], shapes

    def _names(self, C: int) -> list[str]:
        folders = self._folders()
        return [mt.camera_name(folders[c]) if c < len(folders) and folders[c] else f"camera {c + 1}"
                for c in range(C)]

    # ── compute ───────────────────────────────────────────────────────────
    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        try:
            p0, sizes, shapes = self._input_sets(inputs)
        except Exception as e:                                       # noqa: BLE001
            self._face_var.set(f"error: {e}")
            self.set_status("error", "#cc0000")
            return {}
        if self._result is None:
            path = self.result_path()
            if os.path.isfile(path):
                try:
                    self._result = mt.load_trackset(path)
                except Exception as e:                               # noqa: BLE001
                    self._info_var.set(f"result file not readable: {e}")
        r = self._result
        if r is None:
            self._face_var.set(f"{p0.shape[0]} cameras, {p0.shape[1]} points\nno result yet (inspector: Run)")
            self.set_status("idle", "#888888")
            return {}
        if np.asarray(r["p0"]).shape != p0.shape or not np.allclose(np.nan_to_num(r["p0"], nan=-1),
                                                                    np.nan_to_num(p0, nan=-1), atol=1e-6):
            self._face_var.set("the result belongs to other input points:\nRun again")
            self.set_status("stale", "#cc8800")
            return {}
        done = [c["done"] for c in r["cams"] if c is not None]
        total = [len(c["frames"]) for c in r["cams"] if c is not None]
        self._face_var.set(f"{len(done)} cameras tracked\nphotos {min(done) if done else 0}/{max(total) if total else 0}"
                           f", {p0.shape[1]} points")
        self._info_var.set("\n".join(mt.trackset_summary(r) + self._joint_notes))
        self.set_status("ok" if done == total else "partial", "#2f6b3b" if done == total else "#cc8800")
        return {"tracks": r}

    # ── run ───────────────────────────────────────────────────────────────
    def _settings(self) -> mt.TrackSettings:
        g = {k: v.get().strip() for k, v in self._vars.items()}
        try:
            s = mt.TrackSettings(template=int(g["template"]), search=int(g["search"]),
                                 first_search=int(g["first_search"]), levels=int(g["levels"]),
                                 first_levels=int(g["first_levels"]), min_cc=float(g["min_cc"]),
                                 fine=int(g["fine"]), key_cc=float(g["key_cc"]),
                                 neighbor_tol=float(g["neighbor_tol"]), matching=g["matching"])
        except ValueError as e:
            raise ValueError(f"a tracking setting is not a number: {e}")
        if s.template < 7 or s.template % 2 == 0:
            raise ValueError("template: an odd number >= 7")
        if s.search < 1 or s.first_search < 1 or s.levels < 1 or s.first_levels < 1:
            raise ValueError("search ranges and levels must be >= 1")
        if s.matching not in mt.MATCHING:
            raise ValueError(f"matching: one of {', '.join(mt.MATCHING)}")
        if s.matching != "template" and importlib.util.find_spec("numba") is None:
            raise ValueError(f"matching '{s.matching}' needs the Python package numba (pip install numba); "
                             "'template' works without it")
        return s

    def run(self, resume: bool = False, headless: bool = False, log=None):
        """Start tracking (GUI: background job). headless=True runs in this thread and returns the result."""
        self._sync_texts()
        p0, sizes, shapes = self._input_sets(self._last_inputs)
        s = self._settings()
        folders = self._folders()
        if len([f for f in folders if f]) == 0:
            raise ValueError("enter the photo folders (one per camera)")
        jobs = mt.build_jobs(folders, self._vars["pattern"].get(), self._vars["frames"].get(),
                             self._vars["ref_photo"].get(), p0)
        names = self._names(p0.shape[0])
        starts = None
        if resume and self._result is not None:
            was = str((self._result.get("extra") or {}).get("matching", "template"))
            if was != s.matching:
                raise ValueError(f"the partial result was tracked with matching '{was}': choose it again, or Run")
            starts = []
            for j, cam in zip(jobs, self._result["cams"]):
                ok = cam is not None and j is not None and len(cam["frames"]) == len(j["frames"])
                starts.append(cam if ok else None)
        nb = mt.mesh_neighbors(sizes, shapes)
        th = self._vars["threads"].get().strip().lower()
        threads = None if th in ("", "auto") else max(1, int(th))
        pr = self._vars["processes"].get().strip()
        processes = int(pr) if pr.isdigit() and starts is None else 1
        path = self.result_path()
        partial = {}
        lock = threading.Lock()

        def save(results):
            ts = mt.assemble_trackset(names, sizes, shapes, p0, jobs, results)
            ts["extra"] = {"matching": s.matching}
            mt.save_trackset(path, ts)
            return ts

        def checkpoint(c, part):
            with lock:
                partial[c] = part
                res = [partial.get(k) for k in range(len(jobs))]
                if all(r is not None for r, j in zip(res, jobs) if j is not None):
                    save(res)

        def work(job):
            total = sum(len(j["frames"]) for j in jobs if j)
            dn = [0] * len(jobs)

            def prog(c, d, n):
                dn[c] = d
                text = "  ".join(f"{names[k]} {dn[k]}/{len(jobs[k]['frames'])}" for k in range(len(jobs)) if jobs[k])
                if job is not None:
                    job.done, job.total, job.text = sum(dn), total, text
                elif log is not None and (d % 25 == 0 or processes > 1):
                    log(text)
            if processes > 1:
                res, notes = track_split.track_split(jobs, s, nb, processes, path + ".parts", progress=prog,
                                                     cancel=job.cancel if job is not None else None)
                self._joint_notes = notes
                ts = save(res)
                track_split.clear_parts(path + ".parts")
                return ts
            res = mt.track_all(jobs, s, nb, prog, job.cancel if job is not None else None, threads, starts,
                               checkpoint=checkpoint)
            return save(res)

        if headless:
            self._result = work(None)
            self._vars["result_file"].set(self._rel(path))
            return self._result

        def done(ts):
            self._result = ts
            self._vars["result_file"].set(self._rel(path))
            self._recompute()
            self._draw()

        def fin():
            self._running = False
        self._running = True
        run_job(self, "Surface Mesh Tracker", work, done, on_finally=fin)
        return None

    def _recompute(self) -> None:
        if self._request_downstream:
            self._request_downstream(self.node_id)
        else:
            self.compute(self._last_inputs)

    # ── params ────────────────────────────────────────────────────────────
    def get_params(self) -> dict:
        self._sync_texts()
        p = {k: v.get() for k, v in self._vars.items()}
        p["folders"] = "\n".join("-" if ln.strip() == "-" else self._rel(self._abs(ln))
                                 for ln in p["folders"].splitlines() if ln.strip())
        if p["result_file"].strip():
            p["result_file"] = self._rel(self._abs(p["result_file"]))
        return p

    def set_params(self, params: dict) -> None:
        for k, v in (params or {}).items():
            if k in self._vars:
                self._vars[k].set(str(v))
        self._result = None

    # ── inspector ─────────────────────────────────────────────────────────
    def build_inspector(self, parent: tk.Frame) -> None:
        pane = tk.PanedWindow(parent, orient="horizontal", sashwidth=5)
        pane.pack(fill="both", expand=True)
        left, right = tk.Frame(pane), tk.Frame(pane)
        pane.add(left, minsize=360)
        pane.add(right, minsize=360)
        f = Form(left)
        f.section("Photos", "Where the photos of each camera are and which of them to track.")
        tk.Label(left, text="folders (one per camera, camParams order)", font=("Arial", 8)).grid(
            row=f.row, column=0, columnspan=3, sticky="w")
        f.row += 1
        self._texts["folders"] = f.text(self._vars["folders"], TIPS["folders"], height=4)
        f.buttons([("Add folder ...", self._add_folder, "Choose a photo folder and add it as the next camera "
                                                        "line (camParams order).")])
        f.entry("pattern", self._vars["pattern"], TIPS["pattern"])
        f.entry("frames", self._vars["frames"], TIPS["frames"])
        f.entry("reference photo", self._vars["ref_photo"], TIPS["ref_photo"])
        f.section("Matching", "Template matching settings (pixels at full resolution).")
        for key, label in (("template", "template px"), ("search", "search +- px"),
                           ("first_search", "first search +- px"), ("levels", "pyramid levels"),
                           ("first_levels", "first levels"), ("min_cc", "min ZNCC"), ("fine", "fine radius px"),
                           ("key_cc", "key-frame ZNCC"), ("neighbor_tol", "neighbour tol px"),
                           ("threads", "threads"), ("processes", "processes")):
            f.entry(label, self._vars[key], TIPS[key])
        f.combo("matching", self._vars["matching"], mt.MATCHING, TIPS["matching"])
        f.section("Result")
        f.entry("result file", self._vars["result_file"], TIPS["result_file"], width=30)
        f.buttons([("Run", lambda: self._safe(self.run), "Track the selected photos of every camera in the "
                                                          "background (replaces the current result)."),
                   ("Resume", lambda: self._safe(lambda: self.run(resume=True)),
                    "Continue a partly done result (after Cancel or a crash) from its last photo."),
                   ("Load ...", self._load, "Load a result file (.npz) saved by this node."),
                   ("Help", lambda: show_node_help(parent, self),
                    "How the node works.")])
        f.info(self._info_var, "Per camera: photos done / selected, tracked points, share of successful matches, "
                               "median match quality (ZNCC) and neighbour-check fixes.")
        pin_table(left, PINS).grid(row=f.row, column=0, columnspan=3, sticky="we", pady=4)
        left.columnconfigure(1, weight=1)
        top = tk.Frame(right)
        top.pack(fill="x")
        lb = tk.Label(top, text="camera", font=("Arial", 8))
        lb.pack(side="left")
        sp = tk.Spinbox(top, from_=1, to=16, width=3, textvariable=self._prev_cam, command=self._draw)
        sp.pack(side="left")
        add_tooltip(sp, "Camera shown in the preview (1 = first row of img_pts).")
        add_tooltip(lb, "Camera shown in the preview (1 = first row of img_pts).")
        self._slider = tk.Scale(top, from_=1, to=1, orient="horizontal", variable=self._prev_frame, length=260,
                                showvalue=True, font=("Arial", 7))
        self._slider.pack(side="left", fill="x", expand=True, padx=4)
        self._slider.bind("<ButtonRelease-1>", lambda _e: self._draw())
        add_tooltip(self._slider, "Tracked photo shown (1 = first tracked photo). The photo loads when the slider "
                                  "is released.")
        leg = tk.Label(right, text="green tracked, yellow neighbour fix, red failed in this photo", font=("Arial", 7),
                       fg="#555555")
        leg.pack(anchor="w")
        self._view = ZoomView(right, draw_overlay=self._overlay)
        self._view.canvas.pack(fill="both", expand=True)
        self._draw()

    def _safe(self, fn):
        try:
            fn()
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Surface Mesh Tracker", str(e), parent=self._dlg_parent())

    def _sync_texts(self) -> None:
        for key, t in self._texts.items():
            try:
                if t.winfo_exists():
                    self._vars[key].set(t.get("1.0", "end").strip())
            except tk.TclError:
                pass

    def _add_folder(self) -> None:
        d = filedialog.askdirectory(parent=self._dlg_parent(), title="Photo folder of the next camera")
        if not d:
            return
        t = self._texts.get("folders")
        cur = t.get("1.0", "end").strip() if t is not None else self._vars["folders"].get()
        new = (cur + "\n" if cur else "") + self._rel(d)
        self._vars["folders"].set(new)
        if t is not None:
            t.delete("1.0", "end")
            t.insert("1.0", new)

    def _load(self) -> None:
        p = filedialog.askopenfilename(parent=self._dlg_parent(), filetypes=[("track set", "*.npz")])
        if not p:
            return
        try:
            self._result = mt.load_trackset(p)
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Load", str(e), parent=self._dlg_parent())
            return
        self._vars["result_file"].set(self._rel(p))
        self._recompute()
        self._draw()

    # preview
    def _draw(self) -> None:
        v = self._view
        if v is None:
            return
        try:
            if not v.canvas.winfo_exists():
                return
        except tk.TclError:
            return
        r = self._result
        if r is None:
            v.set_image(None)
            return
        c = max(0, min(int(self._prev_cam.get() or 1) - 1, len(r["cams"]) - 1))
        cam = r["cams"][c]
        if cam is None:
            v.set_image(None)
            return
        S = len(cam["files"])
        self._slider.configure(to=max(1, S))
        k = max(0, min(int(self._prev_frame.get() or 1) - 1, S - 1))
        key = (c, k)
        if key != self._img_key:
            self._img = mt.read_gray(cam["files"][k])
            self._img_key = key
            pts = cam["pts"][k]
            ok = np.all(np.isfinite(pts), 1)
            first = v.img is None
            v.set_image(self._img)
            if first and ok.any():
                x0, y0 = np.nanmin(pts[ok], 0) - 100
                x1, y1 = np.nanmax(pts[ok], 0) + 100
                v.show_box(x0, y0, x1, y1)
        else:
            v.redraw()

    def _overlay(self, v: ZoomView) -> None:
        r = self._result
        if r is None or self._img_key is None:
            return
        c, k = self._img_key
        cam = r["cams"][c]
        valid = np.all(np.isfinite(r["p0"][c]), 1)
        pts = cam["pts"][k]
        st = cam["status"][k]
        prev = None
        for kk in range(k - 1, -1, -1):
            prev = cam["pts"][kk]
            break
        rr = max(1.5, min(4.0, v.scale * 6))
        for i in np.where(valid)[0]:
            p = pts[i]
            if np.all(np.isfinite(p)):
                col = STATUS_COL.get(int(st[i]), "#00d000")
            else:
                if prev is None or not np.all(np.isfinite(prev[i])):
                    continue
                p, col = prev[i], STATUS_COL[0]
            u, w = v.to_canvas(p[0], p[1])
            v.canvas.create_oval(float(u) - rr, float(w) - rr, float(u) + rr, float(w) + rr, outline=col)
