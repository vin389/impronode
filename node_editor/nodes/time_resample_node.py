# node_editor/nodes/time_resample_node.py
"""
Time Resample node: brings the tracked points of every camera onto the photo
times of one reference camera (interpolation along time), so that the
cameras' points of one time can be triangulated together. See HELP_TEXT and
node_editor/mesh_tracking_engine.py.
"""

from __future__ import annotations

import csv
import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from node_editor import cam_params as cp
from node_editor import mesh_tracking_engine as mt
from node_editor.base_node import BaseNode
from node_editor.execution import ExecutionMode
from node_editor.job_progress import run_job
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory
from node_editor.node_help import show_node_help
from node_editor.tooltip import add_tooltip
from node_editor.tracking_ui import Form, pin_table

N_SETS = 3

HELP_TEXT = """\
Time Resample
=============
Cameras do not take their photos at the same moments (e.g. one every
1.992 s, another every 2.002 s). This node interpolates every camera's
tracked points along time to the photo times of ONE reference camera, so
that each output row holds the points of all cameras at the same time and
can be triangulated.

INPUT PINS
  tracks      track set (from Camera Motion Correction, or directly from
              Surface Mesh Tracker)
  t           (C_t, n) photo times (s) per camera, from Common Timeline 't'
              (row k = k-th camera of its 'names'; photo numbers = the
              natural-order position in the photo folder)
  names       camera names of the rows of t (Common Timeline 'names')
  cam_params  optional; needed only for the sync check
OUTPUT PINS
  img_pts_1..3   (S, C, N_i, 2) points of each input set at the reference
                 times, one per point set: connect to Stereo Triangulation
                 img_pts (it accepts this time series)
  grid_shape_1..3  passed on from the tracker inputs (for xw_grid)
  t              (S,) reference times (s)
  t_rel          (S,) the same, in s from the first output time

TIMES
  Instead of the t / names pins a timeline CSV (Common Timeline 'Export
  CSV': columns camera, photo, t) can be given. Cameras are matched by name
  (the tracker's names come from the photo folders, before '__'); 'camera
  map' overrides it: one line per tracker camera with the timeline camera's
  name or row number (1 = first).
  Reference camera: its tracked photos define the output times.
  Offsets: per tracker camera a time shift (s) added to its times (fixes a
  small sync error; the sync check suggests values).

INTERPOLATION
  PCHIP (shape-preserving cubic, no overshoot) or linear. No value across a
  gap longer than 'max gap' s (paused recording), next to a failed photo,
  or outside a camera's tracked photos (NaN).
  Every photo of the reference camera gives an output time; none is left out.
  The first or last photo of a recording segment often has no photo of another
  camera on one side, so that camera would have no value there. 'edge hold' > 0
  gives it the value of its nearest photo instead, when that is at most so many
  seconds away. Right when the specimen stands still at the ends of a segment.

SYNC CHECK (optional)
  For every non-reference camera, its offset is varied (+- range, step) and
  the triangulation consistency is measured: |dE| = change, from the first
  output time, of each point's reprojection-error vector, on the fastest
  moving points. The offset with the smallest median |dE| is the best
  sync; 'Use suggested offsets' copies them into the offsets.
"""

DEFAULTS = {"timeline_csv": "", "cam_map": "", "ref_camera": "1", "offsets": "", "method": "pchip",
            "max_gap": "3.0", "edge_hold": "0", "scan_range": "0.6", "scan_step": "0.05", "scan_frames": "200"}

TIPS = {
    "timeline_csv": "Optional: timeline CSV exported by Common Timeline (columns camera, photo, t). Used when the "
                    "t / names pins are not connected. Relative paths: to the project folder.",
    "cam_map": "Optional, one line per tracker camera (camParams order): the timeline camera's name, or its row "
               "number (1 = first). Empty = match by name (the tracker's camera names come from the photo folder "
               "names before '__').",
    "ref_camera": "Reference camera: a tracker camera number (1 = first) or name. Its tracked photos are the "
                  "output times. Choose the camera whose clock you trust most (0924: the camera used as the "
                  "sync reference).",
    "offsets": "Optional time shift (s) per tracker camera, one value per line or one 'name value' per line, added "
               "to that camera's times before interpolation. Usually 0; the sync check suggests values. A "
               "positive value = that camera's photos were taken later than the timeline says.",
    "method": "pchip (suggested): cubic, shape-preserving, does not overshoot at load reversals. linear: straight "
              "lines between photos (a bit smoother noise, but cuts the peaks of fast cycles).",
    "max_gap": "Seconds: no interpolation across a gap between two photos longer than this (paused recording). "
               "About 1.5 x the photo interval: 3 s for ~2 s photos.",
    "edge_hold": "Seconds, 0 = off. At the ends of a recording segment, where a camera has a photo on one side only: "
                 "use its nearest photo when it is at most this far away, so that no time loses that camera. About "
                 "1.5 x the photo interval. The error is the motion during that time, so use it only when the "
                 "specimen is held still at the ends of the segments.",
    "scan_range": "Sync check: offsets from -range to +range seconds are tried. 0.3-1.0 s.",
    "scan_step": "Sync check: step of the offsets tried (s). 0.02-0.1. Smaller = finer, slower.",
    "scan_frames": "Sync check: number of output times used (evenly spread over the record). 100-300. More = "
                   "steadier, slower.",
}

PINS = [("in", "tracks", "Track set from Camera Motion Correction (tracks_out) or Surface Mesh Tracker (tracks)."),
        ("in", "t", "(C_t, n) photo times in seconds per camera: Common Timeline 't'. Photo numbers = natural-order "
                    "position in the photo folder."),
        ("in", "names", "Camera names of the rows of t: Common Timeline 'names' (one per line)."),
        ("in", "cam_params", "Optional calibration (C, 17 + n): only for the sync check."),
        ("out", "img_pts_1..3", "(S, C, N_i, 2) pixels of each point set at the S reference times, all cameras; "
                                "NaN where a camera has no value. Connect to Stereo Triangulation img_pts."),
        ("out", "grid_shape_1..3", "Rows, cols of each set, passed on (connect to Stereo Triangulation grid_shape "
                                   "for xw_grid)."),
        ("out", "t", "(S,) reference times in seconds (the time axis of the timeline)."),
        ("out", "t_rel", "(S,) reference times in seconds from the first output time.")]


def read_timeline_csv(path: str) -> dict[str, np.ndarray]:
    rows: dict[str, list] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rows.setdefault(r["camera"].strip(), []).append((int(r["photo"]), float(r["t"]) if r["t"] else np.nan))
    out = {}
    for name, lst in rows.items():
        n = max(p for p, _ in lst) + 1
        a = np.full(n, np.nan)
        for p, t in lst:
            a[p] = t
        out[name] = a
    return out


class TimeResampleNode(BaseNode):
    """Interpolates every camera's tracked points to the photo times of a reference camera."""

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "time_resample"
    DISPLAY_NAME = "Time Resample"
    SEARCH_KEYWORDS = ("time", "resample", "interpolate", "synchronize", "sync", "timeline", "pchip", "multi camera")
    CATEGORY = "process"
    NODE_WIDTH = 240
    NODE_HEIGHT = 170
    HELP_TEXT = HELP_TEXT

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._vars = {k: tk.StringVar(value=v) for k, v in DEFAULTS.items()}
        self._face_var = tk.StringVar(value="connect tracks and t / names")
        self._info_var = tk.StringVar(value="")
        self._last_inputs: dict = {}
        self._scan: dict | None = None
        self._texts = {}
        self._fig = self._figcanvas = None
        self._csv_cache = (None, None)

    def get_pin_schema(self) -> PinSchema:
        ins = [PinDef("tracks", PinType.ANY, "tracks"), PinDef("t", PinType.ARRAY, "t", optional=True),
               PinDef("names", PinType.STRING, "names", optional=True),
               PinDef("cam_params", PinType.ARRAY, "cam_params", optional=True)]
        outs = [PinDef(f"img_pts_{i}", PinType.ARRAY, f"img_pts_{i}") for i in range(1, N_SETS + 1)]
        outs += [PinDef(f"grid_shape_{i}", PinType.ARRAY, f"grid_shape_{i}") for i in range(1, N_SETS + 1)]
        outs += [PinDef("t", PinType.ARRAY, "t", dtype="float64"), PinDef("t_rel", PinType.ARRAY, "t_rel")]
        return PinSchema(inputs=ins, outputs=outs)

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(x, y, x + w, y + h, fill="#eefbef", outline="#4f9a5f",
                                                       width=2, tags=(self.node_id, "node_body"))
        self._title_item = self.canvas.create_text(x + w / 2, y + 13, text=self.DISPLAY_NAME,
                                                   font=("Arial", 9, "bold"), fill="#2f6b3b", tags=(self.node_id,))
        lbl = tk.Label(self.canvas, textvariable=self._face_var, font=("Arial", 8), bg="#eefbef", fg="#2f4f3f",
                       justify="left", wraplength=w - 20)
        self.canvas.create_window(x + w / 2, y + h / 2 + 8, window=lbl, tags=(self.node_id,))
        self._canvas_items += [self._body_rect, self._title_item]

    def _dlg_parent(self):
        return self._inspector_win if self.is_inspector_open() else self.canvas.winfo_toplevel()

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

    # ── time per tracker camera ───────────────────────────────────────────
    def _timeline(self, inputs) -> dict[str, np.ndarray]:
        t, names = inputs.get("t"), inputs.get("names")
        if t is not None:
            t = np.asarray(t, float)
            t = t[None] if t.ndim == 1 else t
            nm = [s.strip() for s in str(names or "").splitlines() if s.strip()]
            nm = nm if len(nm) == len(t) else [f"row {i + 1}" for i in range(len(t))]
            return {n: row[np.isfinite(row)] if np.isfinite(row).any() else row for n, row in zip(nm, t)}
        f = self._vars["timeline_csv"].get().strip()
        if not f:
            raise ValueError("connect t / names (Common Timeline) or give a timeline CSV")
        p = self._abs(f)
        key = (p, os.path.getmtime(p) if os.path.isfile(p) else None)
        if self._csv_cache[0] != key:
            if not os.path.isfile(p):
                raise ValueError(f"timeline CSV not found: {p}")
            self._csv_cache = (key, read_timeline_csv(p))
        return self._csv_cache[1]

    def _times(self, ts, tl) -> list:
        C = len(ts["cams"])
        keys = list(tl)
        mp = [ln.strip() for ln in self._vars["cam_map"].get().splitlines()]
        out = []
        for c in range(C):
            name = ts["names"][c] if c < len(ts["names"]) else ""
            want = mp[c] if c < len(mp) and mp[c] else name
            k = None
            if want.isdigit() and 1 <= int(want) <= len(keys):
                k = keys[int(want) - 1]
            else:
                low = {x.lower(): x for x in keys}
                k = low.get(want.lower())
                if k is None:
                    cand = [x for x in keys if x.lower().startswith(want.lower()) or want.lower().startswith(x.lower())]
                    k = cand[0] if len(cand) == 1 else None
            out.append(None if k is None else tl[k])
        return out

    def _offsets(self, ts) -> np.ndarray:
        C = len(ts["cams"])
        off = np.zeros(C)
        lines = [ln.strip() for ln in self._vars["offsets"].get().splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            bits = ln.replace(",", " ").split()
            try:
                if len(bits) >= 2:
                    nm = " ".join(bits[:-1]).lower()
                    for c, n in enumerate(ts["names"]):
                        if n.lower() == nm:
                            off[c] = float(bits[-1])
                elif i < C:
                    off[i] = float(bits[0])
            except ValueError:
                raise ValueError(f"offsets: cannot read '{ln}'")
        return off

    def _ref(self, ts) -> int:
        r = self._vars["ref_camera"].get().strip()
        if r.isdigit():
            c = int(r) - 1
        else:
            low = [n.lower() for n in ts["names"]]
            if r.lower() not in low:
                raise ValueError(f"reference camera '{r}' is not one of {ts['names']}")
            c = low.index(r.lower())
        if not 0 <= c < len(ts["cams"]) or ts["cams"][c] is None:
            raise ValueError(f"reference camera {r}: not tracked")
        return c

    def resample_all(self, ts, tl, offsets=None, ref_rows=None):
        """-> (pts (S, C, N, 2), t_ref (S,), per-camera time used)."""
        times = self._times(ts, tl)
        off = self._offsets(ts) if offsets is None else offsets
        rc = self._ref(ts)
        if times[rc] is None:
            raise ValueError(f"no timeline times for the reference camera {ts['names'][rc]}")
        ref = ts["cams"][rc]
        d = int(ref.get("done", len(ref["frames"])))
        fr = np.asarray(ref["frames"][:d], int)
        if fr.max() >= len(times[rc]):
            raise ValueError(f"{ts['names'][rc]}: tracked photo {fr.max() + 1} but the timeline has "
                             f"{len(times[rc])} photos (another folder / pattern?)")
        t_ref = times[rc][fr] + off[rc]
        if ref_rows is not None:
            t_ref = t_ref[ref_rows]
        C, N = len(ts["cams"]), ts["p0"].shape[1]
        out = np.full((len(t_ref), C, N, 2), np.nan)
        method, gap = self._vars["method"].get(), float(self._vars["max_gap"].get() or 3)
        hold = float(self._vars["edge_hold"].get() or 0)
        missing = []
        for c, cam in enumerate(ts["cams"]):
            if cam is None:
                continue
            if times[c] is None:
                missing.append(ts["names"][c])
                continue
            dc = int(cam.get("done", len(cam["frames"])))
            fc = np.asarray(cam["frames"][:dc], int)
            ok = fc < len(times[c])
            tc = times[c][fc[ok]] + off[c]
            if c == rc and offsets is None and ref_rows is None:
                out[:, c] = cam["pts"][:dc][ok]
            else:
                out[:, c] = mt.resample(tc, cam["pts"][:dc][ok], t_ref, method, gap, hold)
        return out, t_ref, missing

    # ── compute ───────────────────────────────────────────────────────────
    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        ts = inputs.get("tracks")
        if not isinstance(ts, dict) or "cams" not in ts:
            self._face_var.set("connect tracks")
            self.set_status("idle", "#888888")
            return {}
        try:
            tl = self._timeline(inputs)
            pts, t_ref, missing = self.resample_all(ts, tl)
        except Exception as e:                                       # noqa: BLE001
            self._face_var.set(f"error: {e}")
            self.set_status("error", "#cc0000")
            return {}
        out = {"t": t_ref, "t_rel": t_ref - t_ref[0] if len(t_ref) else t_ref}
        sets = mt.split_sets(pts, ts["set_sizes"], axis=2)
        for i in range(N_SETS):
            if i < len(sets):
                out[f"img_pts_{i + 1}"] = sets[i]
                g = ts["grid_shapes"][i]
                if g is not None:
                    out[f"grid_shape_{i + 1}"] = np.array(g, float)
        all_ok = np.all(np.isfinite(pts[..., 0]), axis=1)
        self._face_var.set(f"{len(t_ref)} times x {pts.shape[1]} cameras\n{len(sets)} point sets, "
                           f"{100 * all_ok.mean():.1f}% seen by all cameras"
                           + (f"\nno times: {', '.join(missing)}" if missing else "")
                           + ("" if ts.get("corrected") else "\n(not camera-motion corrected)"))
        lines = []
        for c, cam in enumerate(ts["cams"]):
            if cam is None:
                continue
            v = np.all(np.isfinite(ts["p0"][c]), 1)
            lines.append(f"{ts['names'][c]}: values at {100 * np.isfinite(pts[:, c, v, 0]).mean():.1f}% of times")
        self._info_var.set("\n".join(lines))
        self.set_status("partial" if missing else "ok", "#cc8800" if missing else "#2f6b3b")
        return out

    def _recompute(self) -> None:
        self._sync_texts()
        if self._request_downstream:
            self._request_downstream(self.node_id)
        else:
            self.compute(self._last_inputs)

    # ── sync check ────────────────────────────────────────────────────────
    def sync_check(self, headless: bool = False):
        self._sync_texts()
        ts = self._last_inputs.get("tracks")
        rows = cp.split(self._last_inputs.get("cam_params"))
        if not isinstance(ts, dict) or not rows:
            raise ValueError("connect tracks and cam_params for the sync check")
        cams3 = []
        for r in rows:
            u = None if r is None else cp.unpack(r)
            if u is None or u["rvec"] is None:
                raise ValueError("every camera needs a pose in cam_params")
            cams3.append((u["K"], u["D"], u["rvec"], u["tvec"]))
        tl = self._timeline(self._last_inputs)
        base_off = self._offsets(ts)
        rc = self._ref(ts)
        rng, step = float(self._vars["scan_range"].get()), float(self._vars["scan_step"].get())
        nf = int(self._vars["scan_frames"].get())
        shifts = np.arange(-rng, rng + step / 2, step)
        full, t_ref, _ = self.resample_all(ts, tl)
        S = len(t_ref)
        rows_sel = np.unique(np.linspace(0, S - 1, min(nf, S)).astype(int))
        # base = the earliest time with the most points seen by every camera; fastest points among them
        seen_all = np.all(np.isfinite(full[..., 0]), axis=1)                  # (S, N)
        cnt = seen_all.sum(1)
        if cnt.max() == 0:
            raise ValueError("no time where any point is seen by every camera")
        b = int(np.argmax(cnt >= 0.9 * cnt.max()))
        rows_sel = np.unique(np.r_[b, rows_sel[rows_sel > b]])
        p0 = full[b]
        seen0 = seen_all[b]
        from node_editor.nodes.stereo_triangulation_node import triangulate_views
        _x, _r, err0 = triangulate_views(cams3, p0)
        sp = np.nanmedian(np.abs(np.diff(full[:, rc, :, 0], axis=0)), axis=0)
        sp[~seen0] = np.nan
        fast = np.where(sp >= np.nanpercentile(sp, 75))[0] if np.isfinite(sp).any() else np.where(seen0)[0]
        movers = [c for c in range(len(ts["cams"])) if c != rc and ts["cams"][c] is not None]

        def work(job):
            res = {}
            total = len(movers) * len(shifts)
            n = 0
            for c in movers:
                med = []
                for s in shifts:
                    if job is not None:
                        job.check()
                    off = base_off.copy()
                    off[c] += s
                    pts, _t, _m = self.resample_all(ts, tl, offsets=off, ref_rows=rows_sel)
                    sub = np.moveaxis(pts[:, :, fast], 1, 0)          # (C, S', n, 2)
                    dE = mt.consistency_change(cams3, sub, err0[:, fast])
                    med.append(float(np.nanmedian(dE)))
                    n += 1
                    if job is not None:
                        job.done, job.total, job.text = n, total, f"{ts['names'][c]} {s:+.2f} s"
                res[c] = np.array(med)
            return {"shifts": shifts, "res": res, "base": base_off, "names": list(ts["names"])}

        def done(r):
            self._scan = r
            best = []
            for c, med in r["res"].items():
                if not np.isfinite(med).any():
                    best.append(f"{r['names'][c]}: no result (too few points seen by all cameras)")
                    continue
                i = int(np.nanargmin(med))
                best.append(f"{r['names'][c]}: best extra offset {r['shifts'][i]:+.2f} s (|dE| {med[i]:.3f} px, "
                            f"at 0: {med[np.argmin(np.abs(r['shifts']))]:.3f} px)")
            self._info_var.set("\n".join(best))
            self._draw_plot()

        if headless:
            r = work(None)
            done(r)
            return r
        run_job(self, "Time Resample: sync check", work, done)
        return None

    def _use_suggested(self) -> None:
        r = self._scan
        if r is None:
            return
        off = r["base"].copy()
        for c, med in r["res"].items():
            if np.isfinite(med).any():
                off[c] += r["shifts"][int(np.nanargmin(med))]
        txt = "\n".join(f"{n} {o:+.3f}" for n, o in zip(r["names"], off))
        self._vars["offsets"].set(txt)
        t = self._texts.get("offsets")
        if t is not None:
            t.delete("1.0", "end")
            t.insert("1.0", txt)
        self._recompute()

    # ── params ────────────────────────────────────────────────────────────
    def get_params(self) -> dict:
        self._sync_texts()
        p = {k: v.get() for k, v in self._vars.items()}
        if p["timeline_csv"].strip():
            p["timeline_csv"] = self._rel(self._abs(p["timeline_csv"]))
        return p

    def set_params(self, params: dict) -> None:
        for k, v in (params or {}).items():
            if k in self._vars:
                self._vars[k].set(str(v))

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
        pane.add(left, minsize=340)
        pane.add(right, minsize=380)
        f = Form(left)
        f.section("Times", "Where the photo times come from and how cameras are matched.")
        f.entry("timeline CSV", self._vars["timeline_csv"], TIPS["timeline_csv"], width=30)
        f.buttons([("Browse ...", self._browse, "Choose a timeline CSV exported by Common Timeline.")])
        tk.Label(left, text="camera map (optional)", font=("Arial", 8)).grid(row=f.row, column=0, sticky="w")
        f.row += 1
        self._texts["cam_map"] = f.text(self._vars["cam_map"], TIPS["cam_map"], height=3)
        f.entry("reference camera", self._vars["ref_camera"], TIPS["ref_camera"], on_enter=self._recompute)
        tk.Label(left, text="offsets s (optional)", font=("Arial", 8)).grid(row=f.row, column=0, sticky="w")
        f.row += 1
        self._texts["offsets"] = f.text(self._vars["offsets"], TIPS["offsets"], height=3)
        f.section("Interpolation")
        f.combo("method", self._vars["method"], ("pchip", "linear"), TIPS["method"], on_change=self._recompute)
        f.entry("max gap s", self._vars["max_gap"], TIPS["max_gap"], on_enter=self._recompute)
        f.entry("edge hold s", self._vars["edge_hold"], TIPS["edge_hold"], on_enter=self._recompute)
        f.buttons([("Apply", self._recompute, "Resample again with the settings above and send the result on."),
                   ("Help", lambda: show_node_help(parent, self),
                    "How the node works.")])
        f.section("Sync check (needs cam_params)")
        f.entry("range +- s", self._vars["scan_range"], TIPS["scan_range"])
        f.entry("step s", self._vars["scan_step"], TIPS["scan_step"])
        f.entry("times used", self._vars["scan_frames"], TIPS["scan_frames"])
        f.buttons([("Sync check", lambda: self._safe(self.sync_check),
                    "Try time offsets for every non-reference camera and measure the triangulation consistency "
                    "(background job). See the plot on the right."),
                   ("Use suggested offsets", self._use_suggested,
                    "Copy the best offsets of the last sync check into 'offsets' and resample.")])
        f.info(self._info_var, "Per camera: share of output times with a value; after a sync check the best offset.")
        pin_table(left, PINS).grid(row=f.row, column=0, columnspan=3, sticky="we", pady=4)
        left.columnconfigure(1, weight=1)
        self._fig = Figure(figsize=(5.0, 3.6), dpi=90)
        self._figcanvas = FigureCanvasTkAgg(self._fig, master=right)
        self._figcanvas.get_tk_widget().pack(fill="both", expand=True)
        add_tooltip(self._figcanvas.get_tk_widget(),
                    "Sync check: median |dE| (px) of the fastest-moving points against the extra time offset of "
                    "each camera (s). The minimum is the best sync; a flat curve = the data cannot tell (slow "
                    "motion). |dE| = change of a point's reprojection-error vector from the first output time.")
        self._draw_plot()

    def _browse(self) -> None:
        p = filedialog.askopenfilename(parent=self._dlg_parent(), filetypes=[("CSV", "*.csv")])
        if p:
            self._vars["timeline_csv"].set(self._rel(p))
            self._recompute()

    def _safe(self, fn):
        try:
            fn()
        except Exception as e:                                       # noqa: BLE001
            messagebox.showerror("Time Resample", str(e), parent=self._dlg_parent())

    def _draw_plot(self) -> None:
        if self._fig is None:
            return
        try:
            if not self._figcanvas.get_tk_widget().winfo_exists():
                return
        except tk.TclError:
            return
        self._fig.clear()
        ax = self._fig.add_subplot(111)
        r = self._scan
        if r is None:
            ax.text(0.03, 0.5, "no sync check yet", transform=ax.transAxes, fontsize=8)
        else:
            for c, med in r["res"].items():
                ax.plot(r["shifts"], med, lw=1, marker=".", label=r["names"][c])
            ax.set_xlabel("extra offset (s)", fontsize=7)
            ax.set_ylabel("median |dE| (px)", fontsize=7)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
        self._fig.tight_layout()
        self._figcanvas.draw_idle()
