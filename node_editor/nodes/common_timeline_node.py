# node_editor/nodes/common_timeline_node.py
"""
Common Timeline node.

Puts the photos of up to 6 cameras on ONE reference time axis, every camera
by the same rules (node_editor.common_timeline_engine, no Tk):
  * a camera with clock times (e.g. Periodic ROI Sync reading a clock in the
    picture) keeps them;
  * a camera without a clock is placed by its motion: its motion signal is
    matched to the signals of the clock cameras (t = a + s * relative time);
  * a clock camera with a motion signal is matched as well, as a check of
    both methods.
Every camera connects the same pins: t_est / slot from Photo Timestamp
Refine, t from its clock sync (if it sees a clock), and signal from its
Motion Signal node (displacement of the specimen in its photos).

Per-camera inputs are numbered (`t_est_1`, `signal_1` ...): each camera's arrays have
their own length and come from separate nodes (CONVENTIONS.md, section 4).
"""

from __future__ import annotations

import os
import re
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from node_editor import common_timeline_engine as eng
from node_editor.base_node import BaseNode
from node_editor.job_progress import run_job
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.tooltip import add_tooltip, add_tooltips_by_text

N_CAMS = 6
_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
_GREEN = "#ccf5cc"            # a moving segment
_GREEN_SEL = "#93e093"        # the selected moving segment
_EDGE_PX = 5                  # mouse within this many pixels of a segment's edge = drag the edge
_OPS_LABELS = {
    "move_paused": "1. Move the paused photos to <folder>_paused_photos",
    "move_moving": "2. Move the moving photos to <folder>_moving_photos",
    "copy_moving": "3. Copy the moving photos to <folder>_moving_photos",
    "link_moving": "4. Link the moving photos into <folder>_moving_photos (no extra space)",
}
_OP_DONE = {"move": "moved", "copy": "copied", "link": "linked"}

_HELP_TEXT = """
COMMON TIMELINE  --  all cameras on one reference time

1. WHAT IT DOES
---------------
Several cameras photograph the same test. Each camera has its own clock,
started by hand, with its own missed shots and pauses. This node gives
every photo of every camera a time on ONE common axis, so the cameras can
be combined (triangulation, comparison of views).

Every camera is treated by the same rules -- nothing is preset per camera:
  * Clock: if the camera sees a clock (its times come from Periodic ROI
    Sync, connected to t_k), those times are used. They are the most
    precise (typically +-0.3 s).
  * Motion: a camera that cannot see a clock is placed by the MOTION of
    the specimen. Its motion signal (e.g. the displacement of the specimen
    in its photos) is compared with the motion signals of the clock
    cameras; the time shift and the clock rate where both look the same are
    its time. Typically +-1 s with photos every 2 s.
  * Check: a clock camera that also has a motion signal is placed by motion
    too, only to compare: "motion check" = motion time - clock time. It
    shows how well the two methods agree, and so how far the motion times
    of the cameras without a clock can be trusted.
The reference zero is the clock (times in seconds of the clock, e.g.
22:10:01 = 79801 s) or a chosen photo of a chosen camera (t = 0 there).

2. QUICK START
--------------
 1. For every camera: Photo Timestamp Refine (folder of the camera).
    Connect its t_est -> t_est_k and slot -> slot_k (k = camera number).
 2. Cameras that see the clock: Periodic ROI Sync (slot / seg_id from the
    Refine node), its t -> t_k.
 3. Motion: for every camera a Motion Signal node (same folder, a box on
    the specimen), its signal -> signal_k.
 4. Open the inspector: name the cameras, check the table (source, time of
    photo 0, width, motion check) and the plots, choose the reference zero,
    press Apply.

3. INPUTS
---------
  t_est_k   relative times of camera k's photos (Photo Timestamp Refine
            t_est): right differences, unknown zero.
  slot_k    slot of every photo (Photo Timestamp Refine slot): with
            "Relative time = slot line", the times used for motion are the
            straight line of t_est over slot (the EXIF times jitter by up
            to ~1 s, the slot count is exact).
  t_k       clock times of camera k (Periodic ROI Sync t). Optional.
  signal_k  motion of camera k's photos (Motion Signal signal: the
            displacement of the specimen). Any scale, offset or sign.
            Optional.
  files_k   the photo paths of camera k (Photo Timestamp Refine files).
            Optional: for the file names under the mouse and for moving /
            copying the photos (section 8).
A camera is used when at least t_est_k or t_k is connected.

4. READING THE PLOTS
--------------------
  Aligned signals: one axis per camera, its motion signal in pixels
      (as Motion Signal measured it; a camera seen from behind moves the
      other way), over the common time in seconds; 0 = the first photo of
      the camera that started first. When the timeline is right, the
      reversal points (peaks) of all curves line up under the thin cross
      that follows the mouse; top right of every axis: the photo of that
      camera nearest to the mouse time (file name, index, its time and how
      far from the mouse). Green = the specimen moves (section 8); top left:
      how many photos of the camera are in green. "Photo markers" draws a
      dot at every photo. Grey ticks at the bottom: photos that have no
      signal value (Motion Signal: match score below Min score); the line
      has a gap there.
  Motion check: for every camera matched by motion, the time of every fit
      minus the camera's time. Clock cameras: motion - clock (should scatter
      around 0 within about +-1 s; a slope means the clock rates differ).
      Motion cameras: one line per reference camera; their spread is the
      uncertainty (the shaded limits).
  Times: time of every photo minus a straight line through the camera's
      own first and last photo: pauses and missed shots show as steps,
      drift as a curve; the band is t_lo .. t_hi.
  Mouse: drag = pan, wheel = zoom (ctrl = time only, shift = value only),
  double-click = whole plot. Aligned signals: drag the edge of a green
  segment (the cursor becomes <->), click a segment to select it.

5. PARAMETERS
-------------
  Search +- (s): how far the start of a motion camera may be from the start
      of the reference camera. Default 1200.
  Step (s): coarse step of that search. Default 1.
  Smooth (photos): running median of the signals, removes tracking spikes
      (a target covered for a moment). Default 5.
  Fit clock rate / Rate +-: also fit the rate s of the camera's clock
      (t = a + s * relative time), within 1 +- this. Default on, 0.005.
  Min |corr|: fits with a smaller correlation are not used. Default 0.8.
  Agree (s): a camera matched to several clock cameras: the fit that
      overlaps the most photos leads; fits further than this from it are
      not used (a short reference, e.g. a camera that ran only 10 minutes
      of a cyclic test, can match a wrong cycle with a high corr).
      Default 5.
  Margin (s): the motion limits t_lo / t_hi are the range of the fits
      widened by this. Default 0.5 (the bias seen when a clock camera is
      checked by motion).
  Relative time: "slot line" (default) or "t_est as is" (see slot_k).
  Reference zero: Clock, or Photo (camera + photo index = t 0).

6. OUTPUTS
----------
  t, t_lo, t_hi   (C, N_max): times of every photo of every camera on the
                  reference axis, NaN past a camera's last photo and for a
                  camera that could not be placed.
  t_1 .. t_6      the same, one camera each (for nodes that take one).
  names           camera names, one per line.
  frame_counts    photos per camera.
Every change in the inspector is a preview; Apply sends it to the pins.

7. TROUBLESHOOTING
------------------
  * "no clock camera with a motion signal": at least one camera needs both
    t_k and signal_k.
  * A motion camera with low |corr|: its signal is mostly noise or follows
    something else (check Aligned signals and its Motion Signal node); pick
    a better box on the specimen.
  * Motion check far from 0 (> 2 s) for a clock camera: its clock times are
    wrong (minute anchor, slot) or its Motion Signal box is wrong.
  * Clock cameras show width 0: their limits are in Periodic ROI Sync.

8. MOVING SEGMENTS AND PHOTOS
----------------------------
In a structural test the specimen is held still for long times (to look
at the cracks from close by). Photos taken then are of no use for image
analysis. The node finds the segments in which the specimen MOVES, shows
them green in Aligned signals (the same times for every camera: it is one
common time), and can move or copy the photos by them.
  Finding them: on the signal of one camera ("Decided by"; auto = the
      cleanest signal), the range (max - min) of the signal over
      2 x Window + 1 photos; above Threshold = moving (0 = auto: 5 x the
      noise of the still photos, at least 0.2 px). The range is never
      negative: moving up and moving down both count. At a load reversal
      (a peak) the speed passes through 0, so a few photos there look
      still; still times shorter than Min pause are therefore joined into
      the motion (a real hold lasts minutes). Segments shorter than Min move
      are dropped, every segment is widened by Pad on both sides. Edges lie
      between photos. Defaults: window 3, threshold auto, min pause 30 s,
      min move 6 s, pad 2 s. They are found once; "Detect again" finds them anew with
      the settings (and replaces your changes).
  Changing them: drag an edge (any time, also between two photos).
      Add one: Shift + drag on the plot over its time, or "+ Add segment"
      (above the plot, and on the left) = one in the middle of the time
      shown. Delete one: click it (darker green), then "Delete segment" or
      the Delete key; it asks first. Selected: type its start / end (s) on
      the left. Overlapping segments are joined. Every change to the segments
      is kept at once (no Apply needed; they change no output pin): it
      stays when the inspector is closed and is saved with the project
      (File > Save / Ctrl+S, in "segments" of this node). They are found
      automatically only when the node has none yet (a new node).
  Photos: per camera "k of n photos in green". With files_k connected,
      "Move / copy / link photos ..." does one of:
        1. move the paused photos to <folder>_paused_photos
        2. move the moving photos to <folder>_moving_photos
        3. copy the moving photos to <folder>_moving_photos
        4. link the moving photos into <folder>_moving_photos (default):
           programs see the photos there, but no disk space is used and
           the originals stay where they are
      where <folder> is the camera's photo folder and the new folder is
      made next to it. Links (4): a hard link (same NTFS drive; the same
      file under a second name, no rights needed) or else a symbolic link
      (a pointer; Windows needs Developer Mode or administrator). exFAT /
      FAT32 drives (many external disks) cannot hold links: the node then
      says so and offers another folder, on an NTFS drive, for the link
      folders (<chosen folder>/<camera folder>_moving_photos; only a
      symbolic link can point to another drive). It lists what it will do and asks first; it never
      overwrites (it stops before doing anything if a destination exists)
      and writes photo_ops_log.csv (operation, source, destination, time)
      into every new folder, so a move can be undone. After a move, the
      nodes that read the camera folder see fewer photos.
"""


class _FigCanvas(FigureCanvasTkAgg):
    """Drawn 1:1 in the widget's pixels (matplotlib 3.10 enlarges figures on
    scaled Windows screens, which cut off the bottom and right)."""

    def _update_device_pixel_ratio(self, event=None):
        pass


def _vec(v) -> np.ndarray | None:
    if v is None:
        return None
    try:
        a = np.asarray(v, float).ravel()
    except (TypeError, ValueError):
        return None
    return a if a.size else None


class CommonTimelineNode(BaseNode):
    """All cameras on one reference time: clock where seen, motion elsewhere."""

    NODE_TYPE = "common_timeline"
    DISPLAY_NAME = "Common Timeline"
    CATEGORY = "process"
    SEARCH_KEYWORDS = ("time sync", "synchronization", "common time", "reference time", "clock", "motion sync",
                       "cameras", "timeline", "merge times")
    HELP_TEXT = _HELP_TEXT

    NODE_WIDTH = 190
    NODE_HEIGHT = 120

    TABS = ("Aligned signals", "Motion check", "Times")
    _TAB_HOWTO = {
        "Aligned signals": "One axis per camera (px), common time; the peaks must line up under the cross. "
                           "Green = specimen moving: drag an edge; Shift + drag = add a segment; click = select, then "
                           "Delete segment.",
        "Motion check": "Motion time - camera time: clock cameras scatter around 0 (+-1 s = good); motion "
                        "cameras: one line per reference, spread = uncertainty.",
        "Times": "Time minus a straight line through the first and last photo: steps = pauses / missed shots; "
                 "band = t_lo .. t_hi.",
    }

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._applied: dict = self._default_state()
        self._trial: dict = self._copy_state(self._applied)
        self._in: dict = {}                  # pin -> value
        self._result: eng.TimelineResult | None = None
        self._preview: eng.TimelineResult | None = None
        self._preview_error = ""
        self._preview_ms = 0.0
        self._last_outputs: dict = {}
        self._status_item: int | None = None
        self._vars: dict = {}
        self._cam_widgets: list = []
        self._fig = self._ax = self._mpl = self._tabs = None
        self._howto_var: tk.StringVar | None = None
        self._pan: dict = {"active": False}
        self._extent = None
        self._axes: list = []
        self._al: dict | None = None         # Aligned signals: rows, axes, artists
        self._bg = None                       # blit background (Aligned signals)
        self._sel: int | None = None          # selected moving segment
        self._seg_widgets: dict = {}

    @staticmethod
    def _default_state() -> dict:
        return {"params": eng.TimelineParams().to_dict(),
                "names": [f"cam {i + 1}" for i in range(N_CAMS)],
                "moving": eng.MovingParams().to_dict(),
                "segments": None}          # moving segments [[t0, t1], ...] in clock seconds; None = not detected yet

    @staticmethod
    def _copy_state(s: dict) -> dict:
        names = [str(x) for x in list(s.get("names") or [])][:N_CAMS]
        names += [f"cam {i + 1}" for i in range(len(names), N_CAMS)]
        segs = s.get("segments")
        segs = None if segs is None else eng.merge_segments(segs)
        return {"params": eng.TimelineParams.from_dict(s.get("params")).to_dict(), "names": names,
                "moving": eng.MovingParams.from_dict(s.get("moving")).to_dict(), "segments": segs}

    # ══ Pins ════════════════════════════════════════════════════════

    def get_pin_schema(self) -> PinSchema:
        ins = []
        for i in range(1, N_CAMS + 1):
            ins += [PinDef(f"t_est_{i}", PinType.ARRAY, f"t_est_{i}", optional=True),
                    PinDef(f"slot_{i}", PinType.ARRAY, f"slot_{i}", optional=True),
                    PinDef(f"t_{i}", PinType.ARRAY, f"t_{i}", optional=True),
                    PinDef(f"signal_{i}", PinType.ARRAY, f"signal_{i}", optional=True),
                    PinDef(f"files_{i}", PinType.STRING, f"files_{i}", optional=True)]
        outs = [PinDef("t", PinType.ARRAY, "t", dtype="float64"),
                PinDef("t_lo", PinType.ARRAY, "t_lo", dtype="float64"),
                PinDef("t_hi", PinType.ARRAY, "t_hi", dtype="float64"),
                PinDef("names", PinType.STRING, "names"),
                PinDef("frame_counts", PinType.ARRAY, "frame_counts")]
        outs += [PinDef(f"t_{i}", PinType.ARRAY, f"t_{i}", dtype="float64") for i in range(1, N_CAMS + 1)]
        return PinSchema(inputs=ins, outputs=outs)

    # ══ Compute ═════════════════════════════════════════════════════

    def _cams(self, state: dict) -> tuple[list[eng.CameraInput], list[int]]:
        """Camera inputs of the connected cameras, and their camera numbers (0-based)."""
        cams, idx = [], []
        for i in range(N_CAMS):
            tau = _vec(self._in.get(f"t_est_{i + 1}"))
            clock = _vec(self._in.get(f"t_{i + 1}"))
            if tau is None and clock is None:
                continue
            slot = _vec(self._in.get(f"slot_{i + 1}"))
            n = len(clock) if clock is not None else len(tau)
            if tau is not None and len(tau) != n:
                tau = None
            if slot is not None and len(slot) != n:
                slot = None
            sig = _vec(self._in.get(f"signal_{i + 1}"))
            if sig is not None and len(sig) != n:
                sig = None
            cams.append(eng.CameraInput(state["names"][i], tau=tau, slot=slot, clock=clock, signal=sig))
            idx.append(i)
        return cams, idx

    def _solve(self, state: dict) -> eng.TimelineResult | None:
        cams, idx = self._cams(state)
        if not cams:
            return None
        p = eng.TimelineParams.from_dict(state["params"])
        if p.zero_mode == "photo":
            p.zero_cam = idx.index(p.zero_cam) if p.zero_cam in idx else -1
        r = eng.solve(cams, p)
        r.cam_index = idx                     # camera number of every result row
        return r

    def compute(self, inputs: dict) -> dict:
        self._in = dict(inputs)
        self._result = None
        try:
            self._result = self._solve(self._applied)
        except Exception as exc:              # keep the graph alive; report on the node
            self._set_status(f"error: {exc}")
        if self._result is not None and self._applied["segments"] is None:
            segs, _thr, _ref = self._detect(self._result, self._applied)
            if segs is not None:
                self._applied["segments"] = segs
                if not self.is_inspector_open():
                    self._trial["segments"] = [list(x) for x in segs]
        if self._result is None:
            if not str(self._status_text_now()).startswith("error"):
                self._set_status("no cameras connected")
        else:
            self._set_status(self._status_text(self._result))
        if self.is_inspector_open():
            self._refresh_preview()
        self._last_outputs = self._outputs(self._result)
        return dict(self._last_outputs)

    def _status_text_now(self) -> str:
        if self._status_item is None:
            return ""
        try:
            return self.canvas.itemcget(self._status_item, "text")
        except tk.TclError:
            return ""

    def _outputs(self, r: eng.TimelineResult | None) -> dict:
        if r is None:
            return {}
        names = [self._applied["names"][i] for i in range(N_CAMS)]
        counts = np.zeros(N_CAMS, np.int64)
        per = [None] * N_CAMS
        lo = [None] * N_CAMS
        hi = [None] * N_CAMS
        for row, i in zip(r.cams, r.cam_index):
            counts[i] = row.n
            per[i] = row.t if row.t is not None else np.full(row.n, np.nan)
            lo[i] = row.t_lo if row.t_lo is not None else np.full(row.n, np.nan)
            hi[i] = row.t_hi if row.t_hi is not None else np.full(row.n, np.nan)
        used = [i for i in range(N_CAMS) if per[i] is not None]
        n = max([len(per[i]) for i in used] + [0])

        def pad(lst):
            out = np.full((len(used), n), np.nan)
            for j, i in enumerate(used):
                out[j, :len(lst[i])] = lst[i]
            return out
        out = {"t": pad(per), "t_lo": pad(lo), "t_hi": pad(hi), "names": "\n".join(names[i] for i in used),
               "frame_counts": counts[used]}
        for i in range(N_CAMS):
            if per[i] is not None:
                out[f"t_{i + 1}"] = per[i]
        return out

    @staticmethod
    def _status_text(r: eng.TimelineResult) -> str:
        src = {"clock": 0, "motion": 0, "none": 0}
        for c in r.cams:
            src[c.source] = src.get(c.source, 0) + 1
        return f"{len(r.cams)} cameras\nclock {src['clock']}, motion {src['motion']}, none {src['none']}"

    # ══ Serialization ═══════════════════════════════════════════════

    def get_params(self) -> dict:
        return self._copy_state(self._applied)

    def set_params(self, params: dict) -> None:
        self._applied = self._copy_state(params or {})
        self._trial = self._copy_state(self._applied)

    # ══ Node face ═══════════════════════════════════════════════════

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height
        self._body_rect = self.canvas.create_rectangle(
            x, y, x + w, y + h, fill=self.BODY_COLOR, outline="#666666", width=1, tags=(self.node_id,))
        self._canvas_items.append(self._body_rect)
        self._title_item = self.canvas.create_text(
            x + w / 2, y + 13, text=self.get_canvas_title(), fill=self.TITLE_COLOR,
            font=("Arial", 9, "bold"), tags=(self.node_id,))
        self._canvas_items.append(self._title_item)
        self._status_item = self.canvas.create_text(
            x + w / 2, y + h - 22, text="not computed", fill="#555555", font=("Arial", 7),
            justify="center", tags=(self.node_id,))
        self._canvas_items.append(self._status_item)

    def on_resize(self, old_width, old_height, new_width, new_height) -> None:
        if self._status_item is not None:
            self.canvas.coords(self._status_item, self.x + new_width / 2, self.y + new_height - 22)

    def _set_status(self, text: str) -> None:
        if self._status_item is not None:
            try:
                self.canvas.itemconfig(self._status_item, text=text)
            except tk.TclError:
                pass

    def _dlg_parent(self):
        return self._inspector_win if self.is_inspector_open() else self.canvas.winfo_toplevel()

    # ══ Inspector ═══════════════════════════════════════════════════

    _SECTION_TIPS = {
        "Cameras": "One row per camera: its name, the pins connected, and the result (source, time of photo 0, "
                   "width, motion check).",
        "Motion matching": "How a camera is placed by its motion. Previewed at once.",
        "Reference zero": "Where t = 0 is: the clock itself, or one photo of one camera.",
        "Moving segments": "When the specimen moves (green in Aligned signals), and moving / copying the photos "
                          "by it. See Help, section 8.",
    }
    _LABEL_TIPS = {
        "Search +- (s):": "How far (s) the start of a motion camera may be from the start of the reference "
                          "camera. Default 1200. Larger = slower.",
        "Step (s):": "Coarse step of that search (s). Default 1.",
        "Smooth (photos):": "Running median of the signals (photos), removes tracking spikes. Default 5; "
                            "1 = off.",
        "Rate +-:": "The camera clock's rate is fitted within 1 +- this. Default 0.005.",
        "Min |corr|:": "Fits with a smaller correlation are not used. Default 0.8.",
        "Agree (s):": "Fits further than this from the fit that overlaps the most photos are not used (a short "
                      "reference can match a wrong cycle). Default 5.",
        "Margin (s):": "Motion limits = range of the fits widened by this (s). Default 0.5.",
        "Relative time:": "slot line (default): straight line of t_est over slot, smooths the EXIF jitter; "
                          "t_est as is: Photo Timestamp Refine's t_est.",
        "Zero:": "Clock: times as the clock reads them (s). Photo: the chosen photo of the chosen camera is "
                 "t = 0.",
        "Decided by:": "Which camera's signal decides when the specimen moves (auto = the cleanest signal). "
                       "Used by Detect again.",
        "Threshold (px):": "Range of the signal over the window above this = moving. 0 = auto (5 x the noise "
                           "of the still photos, at least 0.2 px).",
        "Window (photos):": "Photos on each side over which the range of the signal is taken. Default 3.",
        "Min pause (s):": "Still times shorter than this are counted as moving (a load reversal stops for a "
                          "few photos; a real hold lasts minutes). Default 30.",
        "Min move (s):": "Moving segments shorter than this are dropped. Default 6.",
        "Pad (s):": "Every segment is widened by this before and after (keeps a photo or so more). Default 2.",
        "Selected (s):": "Start and end of the selected green segment (s, Aligned signals time axis).",
        "Camera:": "Camera of the zero photo.",
        "Photo:": "Index (0 = first) of the zero photo.",
    }

    def build_inspector(self, parent: tk.Frame) -> None:
        win = self._inspector_win
        if win is not None:
            win.geometry("1300x820")
            for seq in ("<Control-h>", "<Control-H>"):
                win.bind(seq, lambda _e: self._open_help())
        self._trial = self._copy_state(self._applied)
        panes = tk.PanedWindow(parent, orient=tk.HORIZONTAL, sashwidth=6, sashrelief=tk.RAISED, showhandle=True)
        panes.pack(fill="both", expand=True)
        left = tk.Frame(panes, bg="#f7f7f7")
        right = tk.Frame(panes, bg="#ffffff")
        panes.add(left, width=470, minsize=340)
        panes.add(right, minsize=460)
        inner = self._make_scrollable(left)
        top = tk.Frame(inner)
        top.pack(fill="x", padx=6, pady=(6, 0))
        hb = tk.Button(top, text="Help (Ctrl+H)", command=self._open_help)
        hb.pack(side="left")
        qb = tk.Button(top, text="Quick start", command=lambda: self._open_help("2. QUICK START"))
        qb.pack(side="left", padx=(4, 0))
        add_tooltip(hb, "Open the full explanation: what the node does, inputs, how to read the plots, "
                        "parameters, outputs and troubleshooting.")
        add_tooltip(qb, "Open the help at the step-by-step quick start.")
        self._vars["badges"] = tk.StringVar(value="")
        tk.Label(inner, textvariable=self._vars["badges"], font=("Arial", 9, "bold"), fg="#1f4e8c",
                 justify="left", anchor="w", wraplength=440).pack(fill="x", padx=6, pady=(6, 2))
        self._build_cameras(inner)
        self._build_motion(inner)
        self._build_zero(inner)
        self._build_apply(inner)
        self._build_moving(inner)
        pf = tk.LabelFrame(right, text="Plots  (drag = pan, wheel = zoom, ctrl = X, shift = Y, double-click = "
                                       "reset; Aligned signals: drag a green edge, Shift + drag = add a segment, click = select)",
                           font=("Arial", 9), padx=4, pady=4)
        pf.pack(fill="both", expand=True)
        self._build_plots(pf)
        add_tooltips_by_text(inner, self._SECTION_TIPS, with_inputs=False)
        add_tooltips_by_text(inner, self._LABEL_TIPS, with_inputs=True)
        self._refresh_preview()

    def _make_scrollable(self, parent) -> tk.Frame:
        outer = tk.Frame(parent)
        outer.pack(fill="both", expand=True)
        cv = tk.Canvas(outer, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        cv.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        cv.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(cv)
        wid = cv.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        cv.bind("<Configure>", lambda e: cv.itemconfigure(wid, width=e.width))
        return inner

    def _frame(self, parent, text: str) -> tk.LabelFrame:
        f = tk.LabelFrame(parent, text=text, font=("Arial", 9), padx=6, pady=4)
        f.pack(fill="x", padx=6, pady=(6, 0))
        return f

    def _build_cameras(self, parent) -> None:
        f = self._frame(parent, "Cameras")
        hdr = tk.Frame(f)
        hdr.pack(fill="x")
        for text, w in (("#", 2), ("Name", 18), ("Inputs", 20)):
            tk.Label(hdr, text=text, width=w, anchor="w", font=("Arial", 8, "bold")).pack(side="left")
        self._cam_widgets = []
        for i in range(N_CAMS):
            row = tk.Frame(f)
            row.pack(fill="x", pady=(2, 0))
            tk.Label(row, text=str(i + 1), width=2, anchor="w", font=("Arial", 9),
                     fg=_COLORS[i % len(_COLORS)]).pack(side="left")
            nv = tk.StringVar(value=self._trial["names"][i])
            ne = tk.Entry(row, textvariable=nv, width=18)
            ne.pack(side="left")
            ne.bind("<Return>", lambda _e: self._on_cams_changed())
            ne.bind("<FocusOut>", lambda _e: self._on_cams_changed())
            add_tooltip(ne, f"Name of camera {i + 1} (shown in the plots and on the names pin).")
            iv = tk.StringVar(value="")
            tk.Label(row, textvariable=iv, font=("Consolas", 8), anchor="w").pack(side="left", padx=(6, 0))
            ov = tk.StringVar(value="")
            ol = tk.Label(f, textvariable=ov, font=("Arial", 8), fg="#333333", anchor="w", justify="left",
                          wraplength=440)
            ol.pack(fill="x", padx=(18, 0))
            self._cam_widgets.append({"name": nv, "inputs": iv, "result": ov})

    def _on_cams_changed(self) -> None:
        names = [w["name"].get().strip() or f"cam {i + 1}" for i, w in enumerate(self._cam_widgets)]
        if names == self._trial["names"]:
            return
        self._trial["names"] = names
        self._refresh_preview()

    def _entry(self, parent, key: str, value, width: int = 8) -> tk.Entry:
        v = tk.StringVar(value=str(value))
        self._vars[key] = v
        e = tk.Entry(parent, textvariable=v, width=width)
        e.pack(side="left")
        e.bind("<Return>", lambda _e: self._on_params_changed())
        e.bind("<FocusOut>", lambda _e: self._on_params_changed())
        return e

    @staticmethod
    def _row(parent, label: str, width: int = 16) -> tk.Frame:
        row = tk.Frame(parent)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=label, width=width, anchor="w", font=("Arial", 9)).pack(side="left")
        return row

    def _build_motion(self, parent) -> None:
        f = self._frame(parent, "Motion matching (previewed)")
        p = self._trial["params"]
        for label, key in (("Search +- (s):", "search"), ("Step (s):", "step"), ("Smooth (photos):", "smooth"),
                           ("Rate +-:", "scale_tol"), ("Min |corr|:", "min_corr"), ("Agree (s):", "agree"),
                           ("Margin (s):", "margin")):
            self._entry(self._row(f, label), key, p[key])
        self._vars["fit_scale"] = tk.BooleanVar(value=bool(p["fit_scale"]))
        c = tk.Checkbutton(f, text="Fit clock rate", variable=self._vars["fit_scale"], font=("Arial", 9),
                           command=self._on_params_changed)
        c.pack(anchor="w")
        add_tooltip(c, "Fit the rate s of each motion camera's clock (t = a + s * relative time). Default on. "
                       "Off: s = 1.")
        row = self._row(f, "Relative time:")
        self._vars["rel_model"] = tk.StringVar(value="slot line" if p["rel_model"] == "slot" else "t_est as is")
        cb = ttk.Combobox(row, textvariable=self._vars["rel_model"], values=("slot line", "t_est as is"),
                          width=12, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_params_changed())

    def _build_zero(self, parent) -> None:
        f = self._frame(parent, "Reference zero")
        p = self._trial["params"]
        row = self._row(f, "Zero:", 8)
        self._vars["zero_mode"] = tk.StringVar(value="Photo" if p["zero_mode"] == "photo" else "Clock")
        cb = ttk.Combobox(row, textvariable=self._vars["zero_mode"], values=("Clock", "Photo"), width=7,
                          state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_params_changed())
        tk.Label(row, text="Camera:", font=("Arial", 9)).pack(side="left", padx=(8, 2))
        self._vars["zero_cam"] = tk.StringVar(value=str(int(p["zero_cam"]) + 1))
        zc = ttk.Combobox(row, textvariable=self._vars["zero_cam"], values=[str(i + 1) for i in range(N_CAMS)],
                          width=3, state="readonly")
        zc.pack(side="left")
        zc.bind("<<ComboboxSelected>>", lambda _e: self._on_params_changed())
        tk.Label(row, text="Photo:", font=("Arial", 9)).pack(side="left", padx=(8, 2))
        self._entry(row, "zero_photo", int(p["zero_photo"]), 6)

    def _on_params_changed(self) -> None:
        p = dict(self._trial["params"])
        for key in ("search", "step", "scale_tol", "min_corr", "agree", "margin"):
            try:
                p[key] = float(self._vars[key].get())
            except (ValueError, KeyError):
                pass
        for key in ("smooth", "zero_photo"):
            try:
                p[key] = int(float(self._vars[key].get()))
            except (ValueError, KeyError):
                pass
        p["fit_scale"] = bool(self._vars["fit_scale"].get())
        p["rel_model"] = "slot" if self._vars["rel_model"].get() == "slot line" else "tau"
        p["zero_mode"] = "photo" if self._vars["zero_mode"].get() == "Photo" else "clock"
        try:
            p["zero_cam"] = int(self._vars["zero_cam"].get()) - 1
        except ValueError:
            pass
        p["step"] = max(p["step"], 0.01)
        p["smooth"] = max(1, p["smooth"])
        if p == self._trial["params"]:
            return
        self._trial["params"] = p
        self._refresh_preview()

    def _build_apply(self, parent) -> None:
        f = tk.Frame(parent)
        f.pack(fill="x", padx=6, pady=(10, 4))
        b = tk.Button(f, text="Apply", font=("Arial", 9, "bold"), width=12, command=self._on_apply_clicked)
        b.pack(side="left")
        add_tooltip(b, "Send the preview to the output pins. Until you press Apply, every change is only a "
                       "preview and downstream nodes keep the previous result.")
        self._vars["applied_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["applied_info"], font=("Arial", 8), fg="#555555").pack(
            side="left", padx=(8, 0))
        row = tk.Frame(parent)
        row.pack(fill="x", padx=6, pady=(2, 4))
        tk.Label(row, text="Export applied:", font=("Arial", 8)).pack(side="left")
        eb = tk.Button(row, text=".csv", width=5, command=self._export)
        eb.pack(side="left", padx=(4, 0))
        add_tooltip(eb, "Save the applied times as .csv: camera, photo, t, t_lo, t_hi, clock time, source.")
        self._vars["warn_info"] = tk.StringVar(value="")
        tk.Label(parent, textvariable=self._vars["warn_info"], font=("Arial", 8), fg="#9a4b00", justify="left",
                 anchor="w", wraplength=440).pack(fill="x", padx=6, pady=(0, 6))

    # -- moving segments and photos (left panel) ---------------------------------

    def _build_moving(self, parent) -> None:
        f = self._frame(parent, "Moving segments (green in Aligned signals) and photos")
        mp = self._trial["moving"]
        row = self._row(f, "Decided by:")
        self._vars["ref_cam"] = tk.StringVar(value=self._ref_text(mp["ref_cam"]))
        cb = ttk.Combobox(row, textvariable=self._vars["ref_cam"], width=22, state="readonly",
                          values=["auto (cleanest signal)"] + [f"{i + 1} {self._trial['names'][i]}"
                                                               for i in range(N_CAMS)])
        cb.pack(side="left")
        self._ref_combo = cb
        for label, key in (("Threshold (px):", "threshold"), ("Window (photos):", "window"),
                           ("Min pause (s):", "min_pause"), ("Min move (s):", "min_move"), ("Pad (s):", "pad")):
            e = tk.Entry(self._row(f, label), width=8)
            e.insert(0, str(mp[key]))
            e.pack(side="left")
            self._vars["mv_" + key] = e
        row = tk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        db = tk.Button(row, text="Detect again", command=self._redetect)
        db.pack(side="left")
        ab = tk.Button(row, text="Add segment", command=self._add_segment)
        ab.pack(side="left", padx=(6, 0))
        xb = tk.Button(row, text="Delete segment", command=self._delete_segment)
        xb.pack(side="left", padx=(4, 0))
        add_tooltip(db, "Find the moving segments again from the chosen camera's signal with the settings above. "
                        "Replaces all segments, also the ones you changed.")
        add_tooltip(ab, "Add a segment in the middle of the time shown in Aligned signals; then drag its edges "
                        "or type its start / end below.")
        add_tooltip(xb, "Delete the selected (darker green) segment. Also the Delete key on the plot.")
        self._vars["detect_info"] = tk.StringVar(value="found when the node first computed; Detect again = anew"
                                                 if self._trial["segments"] is not None else "")
        tk.Label(f, textvariable=self._vars["detect_info"], font=("Arial", 8), fg="#555555", anchor="w").pack(
            fill="x")
        row = self._row(f, "Selected (s):", 12)
        self._vars["sel_start"] = tk.StringVar(value="")
        self._vars["sel_end"] = tk.StringVar(value="")
        for key in ("sel_start", "sel_end"):
            e = tk.Entry(row, textvariable=self._vars[key], width=9)
            e.pack(side="left", padx=(0, 4))
            e.bind("<Return>", lambda _e: self._on_sel_entry())
            add_tooltip(e, "Start / end of the selected segment, seconds on the Aligned signals time axis "
                           "(any time, also between two photos). Enter = use it.")
        self._vars["sel_info"] = tk.StringVar(value="")
        tk.Label(row, textvariable=self._vars["sel_info"], font=("Arial", 8), fg="#555555").pack(side="left")
        self._vars["segment_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["segment_info"], font=("Consolas", 8), fg="#1b5e20", justify="left",
                 anchor="w").pack(fill="x", pady=(4, 0))
        row = tk.Frame(f)
        row.pack(fill="x", pady=(6, 0))
        self._vars["photo_op"] = tk.StringVar(value=_OPS_LABELS["link_moving"])
        oc = ttk.Combobox(row, textvariable=self._vars["photo_op"], values=list(_OPS_LABELS.values()), width=50,
                          state="readonly")
        oc.pack(side="left", fill="x", expand=True)
        add_tooltip(oc, "What to do with the photos, by the green segments (for every camera with files_k "
                        "connected). <folder> = the camera's photo folder; the new folder is made next to it. "
                        "1 and 2 MOVE photos out of the camera folder, 3 copies (the originals stay), 4 (default) "
                        "makes links: programs see the photos in the new folder, but no disk space is used and the "
                        "originals stay. Needs an NTFS drive (not exFAT / FAT32); see Help, section 8.")
        row = tk.Frame(f)
        row.pack(fill="x", pady=(4, 4))
        ob = tk.Button(row, text="Move / copy / link photos ...", font=("Arial", 9, "bold"),
                       command=self._photo_ops)
        ob.pack(side="left")
        add_tooltip(ob, "Shows what will be moved or copied (per camera: how many photos, to which folder) and "
                        "asks before doing it. Never overwrites; a log photo_ops_log.csv (source, destination) "
                        "is written to every new folder, so a move can be undone.")

    @staticmethod
    def _ref_text(ref: int) -> str:
        return "auto (cleanest signal)" if ref < 0 else f"{ref + 1}"

    def _read_moving_vars(self) -> None:
        mp = dict(self._trial["moving"])
        for key in ("threshold", "window", "min_pause", "min_move", "pad"):
            try:
                mp[key] = float(self._vars["mv_" + key].get())
            except (ValueError, KeyError):
                pass
        mp["window"] = max(1, int(mp["window"]))
        t = self._vars["ref_cam"].get() if "ref_cam" in self._vars else ""
        mp["ref_cam"] = int(t.split()[0]) - 1 if t[:1].isdigit() else -1
        self._trial["moving"] = eng.MovingParams.from_dict(mp).to_dict()

    def photo_ops_plan(self, mode: str, root: str | None = None
                       ) -> tuple[list[tuple[str, list[tuple[str, str]]]], list[str]]:
        """What the photo operation would do with the preview shown: ([(camera, [(src, dst)])], skipped cameras)."""
        r = self._preview
        plan, skipped = [], []
        if r is None:
            return plan, skipped
        segs = self._segs()
        for row, i in zip(r.cams, r.cam_index):
            files = self._files(i, row.n)
            if row.t is None or files is None:
                skipped.append(f"{row.name} ({'no times' if row.t is None else f'files_{i + 1} not connected'})")
                continue
            moving = eng.in_segments(row.t + r.zero, segs)
            plan.append((row.name, eng.plan_photo_ops(files, moving, mode, root)))
        return plan, skipped

    def _photo_ops(self) -> None:
        mode = next((k for k, v in _OPS_LABELS.items() if v == self._vars["photo_op"].get()), "link_moving")
        plan, skipped = self.photo_ops_plan(mode)
        ops = [op for _nm, lst in plan for op in lst]
        parent = self._dlg_parent()
        if not ops:
            messagebox.showinfo(self.DISPLAY_NAME, "Nothing to do." + (
                "\nNot used: " + ", ".join(skipped) if skipped else ""), parent=parent)
            return
        kinds: dict[str, str] = {}
        if eng.PHOTO_OPS[mode][0] == "link":
            got = self._link_plan(mode, plan, skipped)
            if got is None:
                return
            plan, kinds = got
            ops = [op for _nm, lst in plan for op in lst]
        probs = eng.check_photo_ops(ops)
        if probs:
            messagebox.showerror(self.DISPLAY_NAME, f"Stopped, nothing was changed: {len(probs)} problem(s).\n\n"
                                 + "\n".join(probs[:12]) + ("\n..." if len(probs) > 12 else ""), parent=parent)
            return
        op = eng.PHOTO_OPS[mode][0]
        verb = op.upper()
        lines = [f"{verb} {len(ops)} photos:"]
        for nm, lst in plan:
            if lst:
                d = os.path.dirname(lst[0][1])
                lines.append(f"  {nm}: {len(lst)} -> {d}" + (f"  ({kinds[d]} links)" if d in kinds else ""))
            else:
                lines.append(f"  {nm}: none")
        if skipped:
            lines.append("Not used: " + ", ".join(skipped))
        if self._copy_state(self._trial) != self._copy_state(self._applied):
            lines.append("\n(uses the segments shown now, which are not applied yet)")
        if op == "link":
            lines.append("\nHard link: the same file under a second name (no extra space; deleting the link does "
                         "not delete the photo; changing the photo through the link changes the original). "
                         "Symbolic link: a pointer to the photo (deleting it does not delete the photo).")
        if verb == "MOVE":
            lines.append("\nThe moved photos leave the camera folders: nodes that read these folders "
                         "(Photo Timestamp Refine, Periodic ROI Sync, Motion Signal) will then see fewer photos. "
                         "A log photo_ops_log.csv in every new folder lists source and destination of every photo.")
        if not messagebox.askyesno(self.DISPLAY_NAME, "\n".join(lines) + "\n\nGo ahead?", parent=parent):
            return

        def work(job):
            done_all, errors = 0, []
            total = len(ops)
            for nm, lst in plan:
                base = done_all

                def prog(k, _n, txt, nm=nm, base=base):
                    job.step(base + k, total, f"{nm}: {txt}")
                    return not job.cancel.is_set()
                d, e = eng.run_photo_ops(lst, mode, progress=prog)
                done_all += d
                errors += e
                if job.cancel.is_set():
                    break
            return done_all, errors

        def on_done(res):
            d, errors = res
            msg = f"{d} of {len(ops)} photos {_OP_DONE[op]}."
            if errors:
                msg += f"\n{len(errors)} error(s):\n" + "\n".join(errors[:10])
            messagebox.showinfo(self.DISPLAY_NAME, msg, parent=self._dlg_parent())

        run_job(self, f"Common Timeline - {op} photos", work, on_done)

    def _link_plan(self, mode, plan, skipped):
        """Check that links can be made in every new folder (one probe link each). If not (e.g. the photos
        are on an exFAT / FAT32 drive), say why and offer another place for the link folders.
        (plan, {folder: "hard" / "symbolic"}) or None = stop."""
        root = None
        while True:
            kinds, fails = {}, []
            for _nm, lst in plan:
                if not lst:
                    continue
                d = os.path.dirname(lst[0][1])
                kind, why = eng.link_support(lst[0][0], d)
                if kind is None:
                    fails.append(f"{d}: {why}")
                else:
                    kinds[d] = kind
            if not fails:
                return plan, kinds
            msg = ("Links cannot be made here:\n  " + "\n  ".join(fails[:6]) +
                   "\n\nWindows makes links only on NTFS drives (exFAT / FAT32, e.g. many external disks, have "
                   "none). A hard link needs the photo and the link on the same NTFS drive; a symbolic link can "
                   "point to another drive but needs Windows Developer Mode (Settings > System > For "
                   "developers) or running as administrator.\n\nChoose another folder (on an NTFS drive) for "
                   "the link folders?")
            if not messagebox.askyesno(self.DISPLAY_NAME, msg, parent=self._dlg_parent()):
                return None
            root = self.ask_directory(parent=self._inspector_win, title="Folder for the link folders (NTFS drive)")
            if not root:
                return None
            plan, _sk = self.photo_ops_plan(mode, root)
            probs = eng.check_photo_ops([o for _nm, lst in plan for o in lst])
            if probs:
                messagebox.showerror(self.DISPLAY_NAME, "Stopped, nothing was changed:\n" + "\n".join(probs[:12]),
                                     parent=self._dlg_parent())
                return None

    def _on_apply_clicked(self) -> None:
        self._applied = self._copy_state(self._trial)
        self._result = self._preview
        if self._result is not None:
            self._set_status(self._status_text(self._result))
        self._last_outputs = self._outputs(self._result)
        self._update_texts()
        if self._request_downstream is not None:
            self._request_downstream(self.node_id)

    def _export(self) -> None:
        if self._result is None:
            messagebox.showwarning(self.DISPLAY_NAME, "Nothing applied yet: press Apply first.",
                                   parent=self._dlg_parent())
            return
        path = self.ask_save_as_filename(parent=self._inspector_win, title="Export .csv", defaultextension=".csv",
                                         filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            export_csv(self._result, path)
        except Exception as exc:
            messagebox.showerror("Export", f"Export failed: {exc}", parent=self._inspector_win)

    # -- preview ------------------------------------------------------------

    def _refresh_preview(self) -> None:
        self._preview, self._preview_error = None, ""
        t0 = time.perf_counter()
        try:
            self._preview = self._solve(self._trial)
            if self._preview is None:
                self._preview_error = "No camera connected: connect t_est_k (Photo Timestamp Refine) and/or t_k."
        except Exception as exc:
            self._preview_error = f"{type(exc).__name__}: {exc}"
        self._preview_ms = (time.perf_counter() - t0) * 1000
        if self._preview is not None and self._trial["segments"] is None:
            segs, thr, cam = self._detect(self._preview, self._trial)
            if segs is not None:
                self._trial["segments"] = segs
                if self._applied["segments"] is None:
                    self._applied["segments"] = [list(x) for x in segs]
                if "detect_info" in self._vars:
                    self._vars["detect_info"].set(f"found on {self._trial['names'][cam]}, threshold {thr:.3g} px")
        self._update_texts()
        self._redraw(keep_view=False)

    def _update_texts(self) -> None:
        if not self._vars:
            return
        r = self._preview
        for i, w in enumerate(self._cam_widgets):
            pins = [nm for nm, key in (("t_est", "t_est"), ("slot", "slot"), ("t", "t"), ("signal", "signal"))
                    if _vec(self._in.get(f"{key}_{i + 1}")) is not None]
            w["inputs"].set(" ".join(pins) or "(not connected)")
            w["result"].set("")
        if r is not None:
            for row, i in zip(r.cams, r.cam_index):
                txt = f"{row.source}: {row.n} photos"
                if row.t is not None:
                    w = float(np.nanmax(row.t_hi - row.t_lo))
                    txt += f", photo 0 at {self._fmt(row.t[0])}" + (f", width <= {w:.2f} s" if w > 0 else "")
                if row.check is not None:
                    txt += f"\nmotion check {row.check[0]:+.2f} s (5-95 %: {row.check[1]:+.2f} .. {row.check[2]:+.2f})"
                if row.fits:
                    txt += "\nfits: " + ", ".join(
                        f"{r.cams[f.ref].name} corr {f.corr:+.3f}{'' if f.used else f' (not used: {f.why})'}"
                        for f in row.fits)
                if row.note:
                    txt += f"\n{row.note}"
                self._cam_widgets[i]["result"].set(txt)
            src = [c.source for c in r.cams]
            self._vars["badges"].set(f"{len(r.cams)} cameras: clock {src.count('clock')}, motion "
                                     f"{src.count('motion')}, none {src.count('none')}   "
                                     f"time {self._preview_ms:.0f} ms")
            self._vars["warn_info"].set("\n".join(r.notes))
        else:
            self._vars["badges"].set(self._preview_error)
            self._vars["warn_info"].set("")
        same = self._copy_state(self._trial) == self._copy_state(self._applied)
        self._vars["applied_info"].set("outputs = preview" if same and self._result is not None
                                       else "preview differs from the outputs: press Apply")

    def _fmt(self, t: float) -> str:
        p = eng.TimelineParams.from_dict(self._trial["params"])
        if p.zero_mode == "photo":
            return f"{t:+.2f} s"
        return eng.format_clock(t)

    # -- plots --------------------------------------------------------------

    def _build_plots(self, parent) -> None:
        self._tabs = ttk.Notebook(parent)
        self._tabs.pack(fill="x")
        for name in self.TABS:
            self._tabs.add(tk.Frame(self._tabs, height=1), text=name)
        self._tabs.bind("<<NotebookTabChanged>>", lambda _e: self._redraw(keep_view=False))
        bar = tk.Frame(parent)
        bar.pack(fill="x")
        self._howto_var = tk.StringVar(value="")
        tk.Label(bar, textvariable=self._howto_var, font=("Arial", 8), fg="#333333", anchor="w",
                 justify="left", wraplength=640).pack(side="left", fill="x", expand=True)
        hb = tk.Button(bar, text="? Reading the plots", font=("Arial", 8), relief=tk.FLAT, fg="#1f4e8c",
                       cursor="hand2", command=lambda: self._open_help("4. READING THE PLOTS"))
        hb.pack(side="right")
        add_tooltip(hb, "Open the help at 'Reading the plots': what every plot shows and what to look for.")
        xb = tk.Button(bar, text="Delete segment", font=("Arial", 8), command=self._delete_segment)
        xb.pack(side="right", padx=(2, 6))
        ab = tk.Button(bar, text="+ Add segment", font=("Arial", 8), command=self._add_segment)
        ab.pack(side="right")
        add_tooltip(ab, "Add a moving (green) segment, in Aligned signals. Easiest: Shift + drag on the plot over "
                        "the time it should cover. This button adds one in the middle of the time shown (then "
                        "drag its edges or type its start / end on the left).")
        add_tooltip(xb, "Delete the selected (darker green) segment, after asking. Click a segment to select it. "
                        "Also the Delete key on the plot.")
        self._vars["markers"] = tk.BooleanVar(value=False)
        mc = tk.Checkbutton(bar, text="Photo markers", variable=self._vars["markers"], font=("Arial", 8),
                            command=lambda: self._redraw(keep_view=True))
        mc.pack(side="right")
        add_tooltip(mc, "Aligned signals: draw a dot at every photo (on = see where the photos are, e.g. how "
                        "many photos a green edge leaves out).")
        self._fig = Figure(figsize=(5, 3), dpi=100)
        self._ax = self._fig.add_subplot(111)
        self._axes = [self._ax]
        self._mpl = _FigCanvas(self._fig, master=parent)
        w = self._mpl.get_tk_widget()
        w.pack(fill="both", expand=True)
        w.bind("<Delete>", lambda _e: self._delete_segment())
        self._mpl.mpl_connect("scroll_event", self._on_scroll)
        self._mpl.mpl_connect("button_press_event", self._on_press)
        self._mpl.mpl_connect("motion_notify_event", self._on_motion)
        self._mpl.mpl_connect("button_release_event", self._on_release)
        self._mpl.mpl_connect("draw_event", self._on_draw)
        self._mpl.mpl_connect("figure_leave_event", lambda _e: self._hide_cross())

    def _tab(self) -> str:
        if self._tabs is None:
            return self.TABS[0]
        try:
            return self._tabs.tab(self._tabs.select(), "text")
        except tk.TclError:
            return self.TABS[0]

    def _redraw(self, keep_view: bool = True) -> None:
        if self._mpl is None:
            return
        tab = self._tab()
        if self._howto_var is not None:
            self._howto_var.set(self._TAB_HOWTO.get(tab, ""))
        view = None
        if keep_view and getattr(self, "_drawn_tab", None) == tab and self._axes:
            view = (self._axes[0].get_xlim(), [a.get_ylim() for a in self._axes])
        self._fig.clf()
        self._al, self._bg = None, None
        r = self._preview
        if r is None:
            ax = self._fig.add_subplot(111)
            ax.text(0.5, 0.5, self._preview_error or "No preview.", ha="center", va="center",
                    transform=ax.transAxes, wrap=True)
            ax.set_xticks([])
            ax.set_yticks([])
            self._axes, self._ax = [ax], ax
            self._drawn_tab = None
            self._mpl.draw_idle()
            return
        if tab == "Aligned signals":
            self._draw_aligned(r)
        else:
            ax = self._fig.add_subplot(111)
            self._fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.12)
            {"Motion check": self._draw_check, "Times": self._draw_times}[tab](ax, r)
            self._axes = [ax]
        self._ax = self._axes[0]
        self._extent = [(a.get_xlim(), a.get_ylim()) for a in self._axes]
        if view is not None and len(view[1]) == len(self._axes):
            self._axes[0].set_xlim(view[0])
            for a, yl in zip(self._axes, view[1]):
                a.set_ylim(yl)
        self._drawn_tab = tab
        self._mpl.draw_idle()

    def _xlabel(self) -> str:
        p = eng.TimelineParams.from_dict(self._trial["params"])
        return "time from the zero photo (s)" if p.zero_mode == "photo" else "clock time (h)"

    def _x(self, t: np.ndarray) -> np.ndarray:
        p = eng.TimelineParams.from_dict(self._trial["params"])
        return t if p.zero_mode == "photo" else t / 3600.0

    # -- Aligned signals: one axis per camera, moving segments -------------------

    def _files(self, i: int, n: int) -> list[str] | None:
        """Photo paths of camera i (0-based) from files_k, when they match its photo count."""
        v = self._in.get(f"files_{i + 1}")
        if v is None:
            return None
        if isinstance(v, np.ndarray):
            v = v.ravel().tolist()
        if isinstance(v, (list, tuple)):
            files = [str(x) for x in v if str(x).strip()]
        else:
            files = [x.strip() for x in re.split(r"[\r\n;]+", str(v)) if x.strip()]
        return files if len(files) == n else None

    def _aligned_rows(self, r: eng.TimelineResult) -> list[tuple]:
        """(result row, camera number, raw signal or None) of every camera with times."""
        rows = []
        for row, i in zip(r.cams, r.cam_index):
            if row.t is None or not np.isfinite(row.t).any():
                continue
            sig = _vec(self._in.get(f"signal_{i + 1}"))
            rows.append((row, i, sig if sig is not None and len(sig) == row.n else None))
        return rows

    def _detect(self, r: eng.TimelineResult, state: dict):
        """Automatic moving segments (clock seconds) for this result: (segments or None, threshold, camera)."""
        mp = eng.MovingParams.from_dict(state["moving"])
        rows = [x for x in self._aligned_rows(r) if x[2] is not None]
        if not rows:
            return None, 0.0, None
        pick = [x for x in rows if x[1] == mp.ref_cam]
        if pick:
            row, i, sig = pick[0]
        else:
            row, i, sig = max(rows, key=lambda x: eng.signal_quality(x[2]))
        segs, thr = eng.detect_moving(row.t + r.zero, sig, mp, smooth=eng.TimelineParams.from_dict(
            state["params"]).smooth)
        return segs, thr, i

    def _segs(self) -> list[list[float]]:
        return self._trial["segments"] or []

    def _draw_aligned(self, r: eng.TimelineResult) -> None:
        rows = self._aligned_rows(r)
        if not rows:
            ax = self._fig.add_subplot(111)
            ax.text(0.5, 0.5, "No camera has times.", ha="center", va="center", transform=ax.transAxes)
            self._axes = [ax]
            return
        origin = min(float(np.nanmin(row.t)) for row, _i, _s in rows)
        markers = bool(self._vars["markers"].get()) if "markers" in self._vars else False
        axes, info = [], []
        n = len(rows)
        self._fig.subplots_adjust(left=0.09, right=0.985, top=0.98, bottom=0.075, hspace=0.06)
        for k, (row, i, sig) in enumerate(rows):
            ax = self._fig.add_subplot(n, 1, k + 1, sharex=axes[0] if axes else None)
            axes.append(ax)
            c = _COLORS[i % len(_COLORS)]
            x = row.t - origin
            nosig = 0
            if sig is not None:
                ax.plot(x, sig, lw=0.7, color=c, marker="." if markers else None, ms=3, zorder=2)
                bad = ~np.isfinite(sig) & np.isfinite(x)
                nosig = int(bad.sum())
                if nosig:                      # photos without a signal value (poor match): grey ticks at the bottom
                    ax.plot(x[bad], np.full(nosig, 0.03), ls="none", marker="|", ms=7, color="#888888",
                            transform=ax.get_xaxis_transform(), zorder=3)
            else:
                ax.plot(x, np.zeros(row.n), lw=0, marker="|" if markers else None, color=c)
                ax.text(0.5, 0.5, f"no signal_{i + 1} connected", ha="center", va="center", fontsize=8,
                        color="#888888", transform=ax.transAxes)
            ax.set_ylabel(f"{row.name}\n(px)", fontsize=8, color=c)
            ax.tick_params(labelsize=7)
            ax.grid(True, lw=0.3, alpha=0.5)
            if k < n - 1:
                ax.tick_params(labelbottom=False)
            box = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8)
            count = ax.text(0.004, 0.95, "", transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
                            color="#1b5e20", bbox=box, zorder=5)
            hover = ax.text(0.996, 0.95, "", transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                            family="monospace", bbox=box, zorder=6, animated=True, visible=False)
            vl = ax.axvline(0, color="#333333", lw=0.5, animated=True, visible=False, zorder=7)
            hl = ax.axhline(0, color="#333333", lw=0.5, animated=True, visible=False, zorder=7)
            ok = np.flatnonzero(np.isfinite(x))
            order = ok[np.argsort(x[ok], kind="stable")]
            files = self._files(i, row.n)
            info.append({"row": row, "cam": i, "x": x, "order": order, "xs": x[order], "files": files,
                         "nosig": nosig, "sig": sig,
                         "count": count, "hover": hover, "vl": vl, "hl": hl, "spans": []})
        axes[-1].set_xlabel("time (s) from the first photo of the camera that started first", fontsize=8)
        self._axes = axes
        self._al = {"info": info, "origin": origin, "off": r.zero + origin, "r": r}
        self._draw_segments()

    def _draw_segments(self) -> None:
        """(Re)draw the green segments on every camera axis and update the photo counts."""
        al = self._al
        if al is None:
            return
        segs = self._segs()
        if self._sel is not None and not (0 <= self._sel < len(segs)):
            self._sel = None
        for ax, inf in zip(self._axes, al["info"]):
            for p in inf["spans"]:
                p.remove()
            inf["spans"] = []
            for j, (a, b) in enumerate(segs):
                sel = j == self._sel
                rect = Rectangle((a - al["off"], 0), b - a, 1, transform=ax.get_xaxis_transform(),
                                 facecolor=_GREEN_SEL if sel else _GREEN, edgecolor="#2e7d32" if sel else "none",
                                 lw=0.8, zorder=0)
                ax.add_patch(rect)
                inf["spans"].append(rect)
        self._update_counts()

    def _counts(self) -> list[tuple[str, int, int]]:
        """(camera name, photos in the green segments, photos) for every camera shown."""
        al = self._al
        if al is None:
            return []
        segs = self._segs()
        out = []
        for inf in al["info"]:
            row = inf["row"]
            k = int(eng.in_segments(row.t + al["r"].zero, segs).sum())
            out.append((row.name, k, row.n))
        return out

    def _update_counts(self) -> None:
        al = self._al
        counts = self._counts()
        if al is not None:
            for inf, (_nm, k, n) in zip(al["info"], counts):
                txt = f"{k} of {n} photos in green (moving)"
                if inf["nosig"]:
                    txt += f";  {inf['nosig']} photos without a signal value (grey ticks)"
                inf["count"].set_text(txt)
        segs = self._segs()
        if "segment_info" in self._vars:
            tot = sum(b - a for a, b in segs)
            lines = [f"{len(segs)} moving segments, {tot:.0f} s in all"]
            lines += [f"  {nm}: {k} of {n} photos moving, {n - k} paused" for nm, k, n in counts]
            self._vars["segment_info"].set("\n".join(lines))
        self._update_sel_entries()

    # -- mouse on the plots ------------------------------------------------------

    def _on_draw(self, _event) -> None:
        if self._al is not None and self._mpl is not None:
            self._bg = self._mpl.copy_from_bbox(self._fig.bbox)

    def _edge_at(self, event):
        """(segment index, 0 = start / 1 = end) of the edge under the mouse, or None."""
        if self._al is None or event.inaxes not in self._axes or event.x is None:
            return None
        ax = event.inaxes
        best = None
        for j, (a, b) in enumerate(self._segs()):
            for e, t in ((0, a), (1, b)):
                px = ax.transData.transform((t - self._al["off"], 0))[0]
                d = abs(px - event.x)
                if d <= _EDGE_PX and (best is None or d < best[0]):
                    best = (d, j, e)
        return None if best is None else (best[1], best[2])

    def _segment_at(self, xdata: float) -> int | None:
        if self._al is None or xdata is None:
            return None
        t = xdata + self._al["off"]
        for j, (a, b) in enumerate(self._segs()):
            if a <= t <= b:
                return j
        return None

    def _hide_cross(self) -> None:
        if self._al is None or self._bg is None or self._mpl is None:
            return
        self._mpl.restore_region(self._bg)
        self._mpl.blit(self._fig.bbox)

    def _show_cross(self, event) -> None:
        """Thin cross at the mouse, and the photo of every camera nearest to that time (blitted)."""
        al = self._al
        if al is None or self._bg is None:
            return
        x = event.xdata
        self._mpl.restore_region(self._bg)
        for ax, inf in zip(self._axes, al["info"]):
            inf["vl"].set_xdata([x, x])
            inf["vl"].set_visible(True)
            inf["hl"].set_visible(ax is event.inaxes)
            if ax is event.inaxes:
                inf["hl"].set_ydata([event.ydata, event.ydata])
            txt = ""
            xs = inf["xs"]
            if len(xs):
                j = int(np.clip(np.searchsorted(xs, x), 0, len(xs) - 1))
                if j > 0 and abs(xs[j - 1] - x) < abs(xs[j] - x):
                    j -= 1
                k = int(inf["order"][j])
                name = os.path.basename(inf["files"][k]) if inf["files"] else f"photo {k}"
                txt = f"{name}  #{k}  t = {inf['x'][k]:.1f} s ({inf['x'][k] - x:+.1f})"
                if inf["sig"] is not None and not np.isfinite(inf["sig"][k]):
                    txt += "  no signal"
            inf["hover"].set_text(txt)
            inf["hover"].set_visible(bool(txt))
            for a in (inf["vl"], inf["hl"], inf["hover"]):
                if a.get_visible():
                    ax.draw_artist(a)
        self._mpl.blit(self._fig.bbox)

    def _on_scroll(self, event) -> None:
        ax = event.inaxes
        if ax not in self._axes or event.xdata is None:
            return
        f = 0.8 if event.button == "up" else 1.25
        key = (event.key or "").lower()
        if "shift" not in key:
            ax.set_xlim([event.xdata - (event.xdata - v) * f for v in ax.get_xlim()])
        if "control" not in key and "ctrl" not in key:
            ax.set_ylim([event.ydata - (event.ydata - v) * f for v in ax.get_ylim()])
        self._mpl.draw_idle()

    def _on_press(self, event) -> None:
        ax = event.inaxes
        if ax not in self._axes or event.button != 1:
            return
        try:
            self._mpl.get_tk_widget().focus_set()
        except tk.TclError:
            pass
        if event.dblclick:
            if self._extent is not None and len(self._extent) == len(self._axes):
                for a, (xl, yl) in zip(self._axes, self._extent):
                    a.set_xlim(xl)
                    a.set_ylim(yl)
                self._mpl.draw_idle()
            self._pan = {"active": False}
            return
        if self._al is not None and "shift" in (event.key or "").lower() and event.xdata is not None:
            self._pan = {"active": False, "new": event.xdata, "rects": [
                a.add_patch(Rectangle((event.xdata, 0), 0, 1, transform=a.get_xaxis_transform(),
                                      facecolor=_GREEN_SEL, alpha=0.7, zorder=1)) for a in self._axes]}
            self._mpl.draw_idle()
            return
        edge = self._edge_at(event)
        if edge is not None:
            self._pan = {"active": False, "edge": edge}
            if self._sel != edge[0]:
                self._sel = edge[0]
                self._draw_segments()
                self._mpl.draw_idle()
            return
        inv = ax.transData.inverted()
        self._pan = {"active": True, "ax": ax, "inv": inv, "d0": inv.transform((event.x, event.y)),
                     "xlim0": ax.get_xlim(), "ylim0": ax.get_ylim(), "moved": False, "x0": event.x,
                     "y0": event.y}

    def _on_motion(self, event) -> None:
        st = self._pan
        if st.get("new") is not None:
            if event.xdata is not None and event.inaxes in self._axes:
                a, b = sorted((st["new"], event.xdata))
                for r_ in st["rects"]:
                    r_.set_x(a)
                    r_.set_width(b - a)
                st["last"] = event.xdata
                self._mpl.draw_idle()
            return
        if st.get("edge") is not None:
            if event.xdata is not None and event.inaxes in self._axes:
                self._move_edge(st["edge"], event.xdata + self._al["off"])
            return
        if st.get("active") and event.x is not None:
            if abs(event.x - st["x0"]) + abs(event.y - st["y0"]) > 3:
                st["moved"] = True
            if st["moved"]:
                d = st["inv"].transform((event.x, event.y))
                dx, dy = d[0] - st["d0"][0], d[1] - st["d0"][1]
                st["ax"].set_xlim(st["xlim0"][0] - dx, st["xlim0"][1] - dx)
                st["ax"].set_ylim(st["ylim0"][0] - dy, st["ylim0"][1] - dy)
                self._mpl.draw_idle()
            return
        if self._al is None:
            return
        w = self._mpl.get_tk_widget()
        if event.inaxes in self._axes and event.xdata is not None:
            try:
                w.configure(cursor="sb_h_double_arrow" if self._edge_at(event) is not None else "crosshair")
            except tk.TclError:
                pass
            self._show_cross(event)
        else:
            try:
                w.configure(cursor="")
            except tk.TclError:
                pass
            self._hide_cross()

    def _on_release(self, event) -> None:
        st = self._pan
        self._pan = {"active": False}
        if st.get("new") is not None:
            for r_ in st["rects"]:
                r_.remove()
            x1 = event.xdata if event.xdata is not None else st.get("last")
            if x1 is not None and abs(x1 - st["new"]) > 0:
                a, b = sorted((st["new"], x1))
                off = self._al["off"]
                self._set_segments(self._segs() + [[a + off, b + off]], select_t=0.5 * (a + b) + off)
            else:
                self._mpl.draw_idle()
            return
        if st.get("edge") is not None:
            self._set_segments(self._segs(), keep_sel=True)
            return
        if st.get("active") and not st.get("moved") and self._al is not None:
            j = self._segment_at(event.xdata)
            if j != self._sel:
                self._sel = j
                self._draw_segments()
                self._mpl.draw_idle()

    def _move_edge(self, edge, t: float) -> None:
        """Drag one edge of a segment to clock time t (for all cameras at once)."""
        j, e = edge
        segs = self._trial["segments"]
        if segs is None or not (0 <= j < len(segs)):
            return
        a, b = segs[j]
        if e == 0:
            a = min(t, b - 0.1)
        else:
            b = max(t, a + 0.1)
        segs[j] = [a, b]
        for inf in self._al["info"]:
            rect = inf["spans"][j]
            rect.set_x(a - self._al["off"])
            rect.set_width(b - a)
        self._update_counts()
        self._mpl.draw_idle()

    # -- moving segments: editing ---------------------------------------------------

    def _set_segments(self, segs, keep_sel: bool = False, select_t: float | None = None) -> None:
        """New segments (clock s): merged, redrawn, counted. Kept at once (no Apply needed: they change no
        output pin), so they stay when the inspector is closed and are saved with the project."""
        old = self._segs()
        sel_t = None
        if keep_sel and self._sel is not None and self._sel < len(old):
            sel_t = 0.5 * (old[self._sel][0] + old[self._sel][1])
        if select_t is not None:
            sel_t = select_t
        self._trial["segments"] = eng.merge_segments(segs)
        self._applied["segments"] = [list(x) for x in self._trial["segments"]]
        self._sel = None
        if sel_t is not None:
            for j, (a, b) in enumerate(self._trial["segments"]):
                if a <= sel_t <= b:
                    self._sel = j
        self._draw_segments()
        if self._mpl is not None:
            self._mpl.draw_idle()
        self._update_texts()

    def _redetect(self) -> None:
        if self._preview is None:
            return
        self._read_moving_vars()
        segs, thr, cam = self._detect(self._preview, self._trial)
        if segs is None:
            messagebox.showwarning(self.DISPLAY_NAME, "No camera has a signal (signal_k) to find the moving "
                                   "segments from.", parent=self._dlg_parent())
            return
        self._vars["detect_info"].set(f"found on {self._trial['names'][cam]}, threshold {thr:.3g} px")
        self._applied["moving"] = dict(self._trial["moving"])
        self._set_segments(segs)

    def _add_segment(self) -> None:
        """A new segment in the middle of the time shown, 10 % of its width (then drag its edges)."""
        if self._al is None:
            self._tabs.select(0)
            self._redraw(keep_view=False)
            if self._al is None:
                return
        x0, x1 = self._axes[0].get_xlim()
        c = 0.5 * (x0 + x1) + self._al["off"]
        w = 0.05 * (x1 - x0)
        self._set_segments(self._segs() + [[c - w, c + w]], select_t=c)

    def _delete_segment(self) -> None:
        if self._sel is None or not (0 <= self._sel < len(self._segs())):
            messagebox.showinfo(self.DISPLAY_NAME, "Click a green segment first (it turns darker), then delete it.",
                                parent=self._dlg_parent())
            return
        a, b = self._segs()[self._sel]
        off = self._al["off"] if self._al is not None else 0.0
        n_in = sum(int(eng.in_segments(row.t + self._al["r"].zero, [[a, b]]).sum())
                   for row in (inf["row"] for inf in self._al["info"])) if self._al is not None else 0
        if not messagebox.askyesno(
                self.DISPLAY_NAME, f"Delete moving segment {self._sel + 1} ({a - off:.1f} .. {b - off:.1f} s, "
                f"{b - a:.1f} s, {n_in} photos of all cameras)?\nIts photos then count as paused.",
                parent=self._dlg_parent()):
            return
        segs = [s for j, s in enumerate(self._segs()) if j != self._sel]
        self._sel = None
        self._set_segments(segs)

    def _update_sel_entries(self) -> None:
        if "sel_start" not in self._vars:
            return
        segs = self._segs()
        if self._al is not None and self._sel is not None and 0 <= self._sel < len(segs):
            a, b = segs[self._sel]
            off = self._al["off"]
            self._vars["sel_start"].set(f"{a - off:.2f}")
            self._vars["sel_end"].set(f"{b - off:.2f}")
            self._vars["sel_info"].set(f"segment {self._sel + 1} of {len(segs)}, {b - a:.1f} s")
        else:
            self._vars["sel_start"].set("")
            self._vars["sel_end"].set("")
            self._vars["sel_info"].set("click a green segment to select it")

    def _on_sel_entry(self) -> None:
        segs = self._segs()
        if self._al is None or self._sel is None or not (0 <= self._sel < len(segs)):
            return
        try:
            a = float(self._vars["sel_start"].get()) + self._al["off"]
            b = float(self._vars["sel_end"].get()) + self._al["off"]
        except ValueError:
            return
        if b <= a or [a, b] == segs[self._sel]:
            return
        segs = [list(s) for s in segs]
        segs[self._sel] = [a, b]
        self._set_segments(segs, select_t=0.5 * (a + b))

    def _draw_check(self, ax, r: eng.TimelineResult) -> None:
        any_ = False
        for row, i in zip(r.cams, r.cam_index):
            if row.t is None or not row.fits:
                continue
            c = _COLORS[i % len(_COLORS)]
            x = self._x(row.t)
            if row.source == "clock" and row.t_motion is not None:
                ax.plot(x, row.t_motion - row.t, lw=0.8, color=c, label=f"{row.name}: motion - clock")
                any_ = True
            elif row.source == "motion":
                for f in row.fits:
                    if not f.used:
                        continue
                    any_ = True
                    # the fit's times minus the camera's (mean) times
                    ft = self._fit_times(r, row, f)
                    if ft is not None:
                        ax.plot(x, ft - row.t, lw=0.8, color=c, ls="--",
                                label=f"{row.name}: fit to {r.cams[f.ref].name} - mean")
                ax.fill_between(x, row.t_lo - row.t, row.t_hi - row.t, color=c, alpha=0.12)
        if not any_:
            ax.text(0.5, 0.5, "No camera was matched by motion.", ha="center", va="center", transform=ax.transAxes)
            return
        ax.axhline(0, color="#888888", lw=0.6)
        ax.set_xlabel(self._xlabel())
        ax.set_ylabel("s")
        ax.legend(fontsize=7, loc="upper left")

    def _fit_times(self, r, row, f) -> np.ndarray | None:
        """Times of one motion fit (zero applied), rebuilt from the camera's inputs."""
        cams, _idx = self._cams(self._trial)
        cam = next((c for c in cams if c.name == row.name), None)
        if cam is None:
            return None
        rel = eng.relative_times(cam, eng.TimelineParams.from_dict(self._trial["params"]))
        if rel is None:
            return None
        ok = np.isfinite(rel)
        return f.a + f.s * (rel - rel[ok][0])

    def _draw_times(self, ax, r: eng.TimelineResult) -> None:
        for row, i in zip(r.cams, r.cam_index):
            if row.t is None:
                continue
            c = _COLORS[i % len(_COLORS)]
            k = np.arange(row.n)
            ok = np.flatnonzero(np.isfinite(row.t))
            if len(ok) < 2:
                continue
            a, b = ok[0], ok[-1]
            line = row.t[a] + (row.t[b] - row.t[a]) * (k - a) / max(b - a, 1)
            ax.plot(k, row.t - line, lw=0.8, color=c, label=f"{row.name} ({row.source})")
            if row.t_lo is not None:
                ax.fill_between(k, row.t_lo - line, row.t_hi - line, color=c, alpha=0.12)
        ax.set_xlabel("photo index")
        ax.set_ylabel("t - straight line (s)")
        ax.legend(fontsize=7, loc="upper left")

    def close_inspector(self) -> None:
        super().close_inspector()
        self._fig = self._ax = self._mpl = self._tabs = None
        self._axes, self._al, self._bg, self._sel = [], None, None, None
        self._howto_var = None
        self._cam_widgets = []
        self._vars = {}

    def _open_help(self, section: str | None = None) -> None:
        popup = getattr(self, "_help_popup", None)
        if popup is None or not popup.winfo_exists():
            popup = tk.Toplevel(self.canvas.winfo_toplevel())
            popup.title(f"{self.DISPLAY_NAME} - Help")
            popup.geometry("820x760")
            body = tk.Frame(popup, bg="#f8f8f8", padx=10, pady=8)
            body.pack(fill="both", expand=True)
            txt = tk.Text(body, font=("Courier", 9), bg="#f8f8f8", fg="#222222", wrap=tk.WORD, relief=tk.FLAT)
            vsb = ttk.Scrollbar(body, orient="vertical", command=txt.yview)
            txt.configure(yscrollcommand=vsb.set)
            vsb.pack(side="right", fill="y")
            txt.pack(fill="both", expand=True)
            txt.insert("1.0", _HELP_TEXT)
            txt.tag_configure("heading", font=("Courier", 10, "bold"), foreground="#1f4e8c")
            for m in re.finditer(r"^\d+\. [A-Z].*$", _HELP_TEXT, flags=re.M):
                txt.tag_add("heading", f"1.0+{m.start()}c", f"1.0+{m.end()}c")
            txt.configure(state="disabled")
            tk.Button(body, text="Close", font=("Arial", 9), command=popup.destroy).pack(anchor="e", pady=(8, 0))
            popup.bind("<Escape>", lambda _e: popup.destroy())
            popup._help_text = txt
            self._help_popup = popup
        popup.deiconify()
        popup.lift()
        txt = popup._help_text
        if section:
            idx = txt.search(f"\n{section}", "1.0", stopindex="end")
            if idx:
                txt.yview(f"{idx}+1l")
        else:
            txt.yview("1.0")


# ══ Helpers without Tk ══════════════════════════════════════════════════════

def export_csv(r: eng.TimelineResult, path: str) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        fh.write("camera,photo,t,t_lo,t_hi,clock,source\n")
        for row in r.cams:
            if row.t is None:
                continue
            for k in range(row.n):
                fh.write(f"{row.name},{k},{row.t[k]:.3f},{row.t_lo[k]:.3f},{row.t_hi[k]:.3f},"
                         f"{eng.format_clock(row.t[k] + r.zero)},{row.source}\n")
    os.path.getsize(path)
