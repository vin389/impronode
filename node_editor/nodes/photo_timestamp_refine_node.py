# node_editor/nodes/photo_timestamp_refine_node.py
"""
Photo timestamp refinement node.

Reads only the EXIF date-taken headers of an interval-shot photo sequence
(no image is decoded) and estimates a precise capture time for every photo,
with hard bounds and a 1-sigma uncertainty, using
node_editor.photo_time_engine. One node per camera; several cameras share a
time zero through the t_zero_abs -> time_base pins and are then aligned by
the Time Sync node.

The inspector previews every change immediately; only "Apply" writes to the
output pins (same flow as the Time Sync node).
"""

from __future__ import annotations

import fnmatch
import os
import re
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from node_editor import exif_time
from node_editor.base_node import BaseNode
from node_editor.photo_time_engine import (
    GAP_BEFORE, MANUAL_LOCK, OUTLIER_AUTO, OUTLIER_MANUAL, REF_POINT, ExifTimes, ManualEdits,
    RefineParams, RefineResult, export_csv, export_npz, export_xlsx, flags_to_text,
    format_abs_time, parse_abs_time, parse_tz, refine, segment_table,
)
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory
from node_editor.tooltip import add_tooltip, add_tooltips_by_text

_HELP_TEXT = """
Photo Timestamp Refine -- Help
==============================

Contents
  1. What this node is for
  2. Quick start
  3. The ideas in plain words
  4. Reading the plots
  5. The segment table
  6. Parameters
  7. Time zero, reference points, several cameras
  8. Manual corrections
  9. Outputs and flags
 10. Troubleshooting
 11. Limits
 12. Algorithm details (for the curious)


1. WHAT THIS NODE IS FOR
------------------------
A camera set to shoot every 2 s (e.g. a GoPro time-lapse of a structural
test) stores in each photo's EXIF the time it was taken ("date taken").
That time is too coarse to use directly:

  * Many cameras store whole seconds only. A photo taken at 10:00:05.93
    says "10:00:05". Two photos 2.002 s apart can therefore look 2 s or
    3 s apart -- not because the camera hesitated, but only because of the
    rounding.
  * The real interval is often not the configured one (2.002 s instead
    of 2 s), sometimes it wanders (1.2 ... 2.9 s), and sometimes a shot
    is missed (a gap of 4 s or 6 s).
  * The camera clock itself may be wrong (wrong year, hours off) and may
    drift slowly.

This node works out, for every photo, the most likely real moment it was
taken, and how sure that is:

  t_est              best estimate (seconds, relative to a chosen time zero)
  t_lo ... t_hi      hard limits: the true moment is between these two
  t_sigma            typical error (one standard deviation)

Only the file headers are read (the first ~72 KB of a JPEG); no image is
decoded, so thousands of photos take seconds. The EXIF data is kept in
the project file, so it is not read again next time unless files change.

One node handles ONE camera. For several cameras use one node each and
align them afterwards (see section 7).


2. QUICK START
--------------
 1. Connect the "files" output of an Image Sequence node to "files", or
    leave "files" unconnected and choose the photo folder in the
    inspector (Photos > Folder). A progress window appears while a large
    folder is read; Cancel keeps what was read so far.
 2. Open the inspector (double-click the node). Look at the top plot: a
    flat line at about the shooting interval means stable shooting;
    green bands are stable segments, orange bands unstable ones.
 3. If you know the configured interval, type it into "Nominal dt". It is
    usually found automatically.
 4. Optional: if you know the true time of one or two photos (a clock in
    the picture, a trigger of the data logger), add them as reference
    points. One point fixes the clock offset; two or more also its drift.
 5. Choose the time zero: by default the first photo is t = 0. Select
    another photo by clicking a plot and press "Selected photo = 0 s".
 6. Press Apply. Only then do the output pins change. Everything you
    change before Apply is just a preview.
 7. Optional: Export the applied result as .npz, .csv or .xlsx.


3. THE IDEAS IN PLAIN WORDS
---------------------------
3.1 A record is a time WINDOW, not a time
    "10:00:05" (whole seconds) means: taken somewhere between 10:00:05.000
    and 10:00:05.999. With sub-seconds "10:00:05.79" it means between
    .790 and .800. The width of the window is the RESOLUTION (1 s, 0.01 s,
    0.0001 s ...). Most cameras cut the extra digits off ("floor"); a few
    round them ("round"). Mode "auto" works out which one, when the folder
    has photos both with and without sub-seconds.

3.2 Stable shooting: many windows pin down one straight line
    While the camera shoots steadily, photo number n (counting shot
    slots) is taken at   t = a + T * n   (a = start, T = interval).
    Each photo's window says "the line must pass through here". One window
    is 1 s wide, but hundreds of windows at different places cut the
    possibilities down to a very thin bundle of lines.

    Example: T = 2.002 s, whole-second records. Photos 0..499 all show
    even seconds (0, 2, 4, ...). Photo 500 is really at 1001.0 s and is
    recorded as "1001" -- the first odd second. That single change tells
    us to within a few milliseconds when the line crossed a whole second.
    Two such crossings fix both a and T: the times of ALL photos of that
    segment become known to ~1 ms, although each record alone is only good
    to 1 s.

    The more crossings, the better. If T is exactly a whole number of
    seconds (2.000 s) the line never crosses, and the position inside the
    second cannot be found; such photos are flagged "phase not resolvable"
    (their times relative to each other are still good).

3.3 Missed shots are gaps of whole slots
    If the camera skips a shot, the next photo is 2 x T later. The node
    counts that as one empty slot (n jumps by 2), it does NOT stretch T.
    Missed shots are marked with a red x in the top plot.

3.4 Unstable shooting: neighbours limit each other
    When the interval wanders, there is no line. Each photo then has only
    its own window, plus a physical rule: two neighbouring shots are at
    least dt_min apart and (if no shot was missed) at most dt_max apart.
    A record that is clearly inconsistent with its neighbours is treated
    as corrupted (outlier) and its time comes from the neighbours.

3.5 Hard limits and typical error
    t_lo / t_hi are guaranteed limits as long as the assumptions hold
    (dt_min / dt_max are true physical limits, the camera's jitter in a
    stable segment stays below eps). t_sigma is the typical error: about
    68 % of photos are within +-t_sigma of the truth, practically all
    within +-3 t_sigma.

3.6 The camera clock
    All of the above is in the camera's own clock. A wrong year or a few
    hours of offset do not matter for times relative to the time zero. If
    absolute times matter, or the clock runs fast/slow (drift, in ppm =
    microseconds per second), add reference points (section 7).


4. READING THE PLOTS
--------------------
Mouse: click = select the nearest photo (red vertical line), drag = pan,
wheel = zoom, ctrl+wheel = zoom horizontally only, shift+wheel =
vertically only, double-click = show everything again. Clicking a row of
the segment table zooms to that segment. Background: green = stable
segment, orange = unstable segment.

Top plot -- interval between consecutive photos (dt, seconds)
  grey dots    the difference of the raw records. With whole-second
               records these jump between e.g. 2 and 3 although the
               camera was perfectly steady -- that is only the rounding.
  blue line    the estimated interval. In a stable segment it is flat
               (= T); in an unstable segment it moves.
  red x        a missed shot before this photo (the interval is about
               2T, 3T ...).
  What to look for: a flat blue line in green areas is good. A green area
  with a wildly moving blue line, or an orange area that looks flat, may
  need a different eps or a manual correction.

Bottom plot -- residual: time minus the segment's straight line (seconds)
  Each segment's own line is subtracted, so a perfect stable segment lies
  on 0. (In an unstable segment the line through its first and last
  photo is used, so the points wander; that is normal.)
  light-blue bars  the hard limits t_lo ... t_hi of each photo
  grey dots        the raw record
  blue dots        the estimate t_est
  red circles      outliers (record not used)
  purple diamonds  locked photos and reference points
  What to look for: short blue bars in green areas (good precision);
  isolated red circles (corrupted records found automatically). Long bars
  mean the time of that photo is only known roughly.

Below the plots: details of the selected photo (record, estimate as
absolute time, bounds, sigma, flags).


5. THE SEGMENT TABLE
--------------------
One row per segment, in photo order.
  #            segment number (= seg_id output)
  kind         stable (one straight line fits) or unstable
  first, last  photo indices of the segment (0-based, input order)
  photos       number of photos
  T (s)        stable: the fitted interval; unstable: the average interval
  T range (s)  stable only: the interval is certainly within this range.
               A narrow range (e.g. width 1e-5 s) means a well determined
               segment; a wide one means few whole-second crossings.
  max sigma    largest typical error of a photo in the segment
  missed       number of missed shots (empty slots) found in it
  outliers     number of photos whose record was not used


6. PARAMETERS
-------------
All parameters show their effect immediately in the plots; Apply writes
the result to the outputs. Empty fields mean "automatic".

Nominal dt (s)
  The configured shooting interval (e.g. 2). Only a starting value: the
  true T is fitted and may differ (2.002). The T search range is
  nominal +- 5 %. The nominal_dt input pin overrides this field.

dt min / dt max (s)
  The shortest / longest possible interval between two consecutive shots
  when no shot was missed. Default 0.5 x T and 1.5 x T. They must be TRUE
  physical limits: the hard bounds t_lo / t_hi rely on them. If your
  camera was seen to take shots 1.2 ... 2.9 s apart, 1.0 / 3.0 is a safe
  choice. Too narrow = possibly wrong bounds; too wide = wider bounds.

Jitter tol. eps (s)
  How far a photo of a stable segment may be from the straight line --
  the camera's timing jitter, as a safe upper limit. It decides what
  counts as "stable": smaller = stricter (more unstable photos and
  outliers), larger = more tolerant (but also less precise bounds).
  Automatic: 6 x the jitter measured from sub-second records (at least 3 x
  the record resolution), 0.01 s when there are no sub-seconds.

Min stable photos
  The fewest photos a stable segment may have (default 20; three times
  that when the photos have whole-second records, because short
  whole-second runs can fit a line by chance).

Max missed shots
  A gap of more empty slots than this (default 5) is treated as "the
  camera was stopped" and starts a new segment.

Default time zone
  Used for photos without the EXIF time-zone tag (OffsetTimeOriginal),
  e.g. +08:00. Only matters for absolute times and reference points.

Quantization
  floor / round / auto, see 3.1. Keep "auto" unless you know better.

Stable segments share one T
  The camera's timer runs at the same interval in every stable segment.
  When on, the T range common to all long segments is used to sharpen
  segments that alone saw few whole-second crossings. Only the estimate
  (t_est, t_sigma) uses it; the hard limits never do. Turn it off if the
  interval really changed (e.g. the camera was reconfigured).


7. TIME ZERO, REFERENCE POINTS, SEVERAL CAMERAS
-----------------------------------------------
Time zero
  The outputs are seconds after the time zero. By default that is the
  first photo. "Selected photo = 0 s" uses the photo selected in the
  plots. The absolute time of t = 0 is the t_zero_abs output.

Reference points (clock correction)
  A reference point says "photo X was really taken at <true time>".
  Enter the time as  yyyy-mm-dd hh:mm:ss.ffffff+hh:mm  (the time zone part
  is optional), its uncertainty in seconds, and press "Add for selected
  photo".
    1 point   corrects the clock offset (e.g. wrong year, hours off).
    2+ points also correct the drift (a clock running fast or slow); the
              table then shows each point's residual -- a residual much
              larger than its +- points to a wrong reference time.
  Choose points far apart in time for a good drift estimate.

Several cameras
  Use one node per camera. Pick the time zero in ONE camera's node and
  connect its t_zero_abs output to the time_base input of every other
  camera's node: all cameras then count seconds from the same instant.
  This works best when every camera has reference points (or the clocks
  were synchronised); remaining small offsets can then be found with the
  Time Sync node (t1/x1/t2/x2 -> t2_sync).


8. MANUAL CORRECTIONS
---------------------
Select a photo by clicking a plot, with "Go to index", or with < / >.
All corrections are listed, saved with the project and kept on every
recompute; remove one with "Remove selected".

  Outlier on/off   do not use this photo's record (e.g. you know the file
                   was copied with a wrong date); its time then comes from
                   its neighbours. Press again to undo.
  Never outlier    never treat this photo as an outlier automatically.
  Break before     force a segment boundary just before this photo (e.g.
                   you know the camera was restarted there).
  Lock time        fix this photo's time (to +-1 ms): seconds in the
                   current output frame, or an absolute time.
  Force stable /   treat a range of photos (indices From .. To) as one
  Force unstable   stable segment, or as unstable.


9. OUTPUTS AND FLAGS
--------------------
All arrays have one value per photo, in the order of the input files (so
index i matches frame i of the Image Sequence node), except dt_est.

  t_est      float64  estimated time (s) after the time zero
  t_lo/t_hi  float64  hard lower / upper limit of the true time
  t_sigma    float64  typical error (1 standard deviation), see 12
  dt_est     float64  np.diff(t_est), length N-1
  seg_id     int      segment number (row of the segment table)
  flags      int      bit mask, see below
  slot       int      shot-slot number: consecutive photos differ by 1,
                      a missed shot makes it jump by 2 (or more)
  t_zero_abs string   absolute time of t = 0,
                      'yyyy-mm-dd hh:mm:ss.ffffff+hh:mm'
  files      list     the photo paths, in the order of the outputs (e.g.
                      for Common Timeline's files_k)

flags -- add up these values; test one with (flags & value) != 0:
     1  has sub-seconds          128  reference point
     2  stable segment           256  no EXIF time (time from neighbours)
     4  unstable segment         512  sub-seconds ignored (all equal / 0)
     8  missed shot before       1024 manual segment break
    16  locked by hand           2048 phase not resolvable (see 3.2)
    32  outlier (automatic)
    64  outlier (by hand)
  Example: stable = (flags & 2) > 0 gives a mask of the stable photos.

Export (after Apply): .npz has all arrays plus the file names and the
absolute times; .csv / .xlsx are readable tables with times as
yyyy-mm-dd hh:mm:ss.ffffff, the flags as text, and (xlsx) a segment sheet.


10. TROUBLESHOOTING
-------------------
Everything is "unstable"
  - The nominal dt may be wrong by more than 5 %: type the right value.
  - eps may be too small for this camera: enter a larger one (e.g. 0.02).
  - T exactly a whole number of seconds with whole-second records gives
    little information; the photos still get correct (wider) limits.

A clearly steady stretch is split into several segments
  Usually two missed shots close together or a corrupted record. Turn on
  "Stable segments share one T", or force the range stable.

Many outliers in a stable segment
  eps is too small (the camera jitters more than assumed): increase it.

The estimated T differs from the setting (2.002 instead of 2)
  Normal: the camera's timer is not exact. Trust the fitted value.

Absolute times are wrong by hours / years
  The camera clock was set wrong, or the time zone is missing. Add one
  reference point, or set "Default time zone".

Reference point residuals are large
  A wrong true time was typed, or the wrong photo was selected.

"Reading cancelled"
  Recompute (or press Re-read EXIF); already read headers are reused.

Bounds are wide (t_hi - t_lo near 1 s) for whole-second photos
  Expected in unstable segments, near segment boundaries (up to 20 photos
  next to an unstable stretch only get limits from their neighbours,
  because a jittery whole-second photo can fit a line by chance), and in
  "phase not resolvable" segments.


11. LIMITS
----------
  - The hard limits rely on dt_min / dt_max being true limits and on the
    jitter in stable segments staying below eps.
  - A corrupted record that happens to move a photo exactly into the slot
    of a missed neighbouring shot cannot be told from a valid record.
  - With whole-second records and T exactly a whole number of seconds the
    position inside the second stays unknown (flag 2048).
  - The file order must be the shooting order (Image Sequence sorts by
    name; a warning appears if records go backwards).


12. ALGORITHM DETAILS (FOR THE CURIOUS)
--------------------------------------
Record model: rec_i with resolution res_i means the capture lies in
[rec_i, rec_i + res_i) (floor) or [rec_i - res_i/2, rec_i + res_i/2)
(round). Sub-seconds that are equal for all photos are ignored; trailing
zeros shared by all values do not count as resolution.

Stable segments: t_i = a + T * n_i. Each photo is a strip in the (a, T)
plane; their intersection is a convex polygon, kept exactly by clipping
with half-planes (no LP solver needed). Fine records are widened by eps;
whole-second records are kept strictly half-open during segmentation, so
a line lying on the whole-second grid cannot accept either neighbouring
second for every photo. Segments are grown forward, checked backward,
trimmed at soft boundaries, and outliers are found by testing whether
removing one photo (the new one or one of the last few) restores
feasibility with a look-ahead.
  Estimate: the polygon centroid or a least-squares fit of the record
  midpoints kept inside the polygon, whichever is tighter, then combined
  with the photo's own record by inverse variance.
  Hard limits: the extreme line values over the polygon (records widened
  by eps), plus eps, intersected with the photo's own window.
  t_sigma: from the fit covariance, the jitter estimated from the
  residuals and the record; capped by (t_hi - t_lo)/sqrt(12).

Unstable photos: own window plus dt_min <= t[i+1] - t[i] <= dt_max (only
where the records do not allow a missed shot). One forward and one
backward sweep give the tightest limits on such a chain. Contradictions
are resolved by the smallest set of "missed shot here" / "this record is
corrupted" explanations. t_est is the middle of the limits; t_sigma =
(t_hi - t_lo)/sqrt(12) (uniform distribution).

Clock: true = c0 + c1 * camera time, from the reference points by
weighted least squares (1 point: c1 = 1). Its uncertainty is added to
t_sigma.
"""

_QUANT_CHOICES = ("auto", "floor", "round")
_DEFAULT_PATTERN = "*.jpg;*.jpeg"


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _fmt(v, nd=4) -> str:
    try:
        if v is None or not np.isfinite(v):
            return "-"
    except TypeError:
        return "-"
    return f"{v:.{nd}f}"


class _ReadProgress:
    """Modal progress window for long EXIF reads, shown only when the work
    takes longer than `delay` seconds. compute() runs on the UI thread, so the
    window is kept alive with update() calls; it grabs input so nothing else
    in the editor can start while the read is running. Cancel stops the read."""

    def __init__(self, parent, title: str, on_status=None, delay: float = 0.4):
        self._parent = parent
        self._title = title
        self._on_status = on_status
        self._delay = delay
        self._t0 = time.perf_counter()
        self._drawn = 0.0
        self.cancelled = False
        self.win: tk.Toplevel | None = None
        self._bar = None
        self._var = None

    def _show(self) -> None:
        try:
            top = self._parent.winfo_toplevel()
            win = tk.Toplevel(top)
        except tk.TclError:
            return
        win.title(self._title)
        win.resizable(False, False)
        win.transient(top)
        win.protocol("WM_DELETE_WINDOW", self._cancel)
        body = tk.Frame(win, padx=14, pady=12)
        body.pack(fill="both", expand=True)
        self._var = tk.StringVar(value="")
        tk.Label(body, textvariable=self._var, font=("Arial", 9), anchor="w", justify="left",
                 width=46).pack(fill="x")
        self._bar = ttk.Progressbar(body, mode="determinate", length=340, maximum=1.0)
        self._bar.pack(fill="x", pady=(8, 8))
        cancel = tk.Button(body, text="Cancel", width=10, command=self._cancel)
        cancel.pack(anchor="e")
        add_tooltip(cancel, "Stop reading. The headers read so far are kept, so the next read "
                            "continues where this one stopped.")
        try:
            win.update_idletasks()
            x = top.winfo_rootx() + max(0, (top.winfo_width() - win.winfo_width()) // 2)
            y = top.winfo_rooty() + max(0, (top.winfo_height() - win.winfo_height()) // 3)
            win.geometry(f"+{x}+{y}")
            win.grab_set()
        except tk.TclError:
            pass
        self.win = win

    def _cancel(self) -> None:
        self.cancelled = True

    def step(self, done: int, total: int, what: str = "Reading EXIF headers") -> bool:
        """Report progress; returns False once the user pressed Cancel."""
        now = time.perf_counter()
        elapsed = now - self._t0
        just_shown = False
        if self.win is None and elapsed >= self._delay and done < total:
            self._show()
            just_shown = self.win is not None
        if just_shown or now - self._drawn >= 0.05 or done >= total:
            self._drawn = now
            rate = done / elapsed if elapsed > 0 else 0.0
            left = (total - done) / rate if rate > 0 else 0.0
            text = f"{what}: {done} / {total} files"
            if done < total and elapsed > 1.0:
                text += f"\n{rate:.0f} files/s, about {left:.0f} s left"
            if self._on_status is not None:
                self._on_status(f"{what.lower()}\n{done} / {total}")
            if self.win is not None:
                try:
                    self._var.set(text)
                    self._bar["value"] = done / max(total, 1)
                    self.win.update()
                except tk.TclError:
                    self.win = None
        return not self.cancelled

    def message(self, text: str) -> None:
        if self.win is not None:
            try:
                self._var.set(text)
                self._bar["value"] = 1.0
                self.win.update()
            except tk.TclError:
                self.win = None

    def close(self) -> None:
        if self.win is not None:
            try:
                self.win.grab_release()
                self.win.destroy()
            except tk.TclError:
                pass
        self.win = None


class PhotoTimestampRefineNode(BaseNode):
    """Precise capture time of every photo from its EXIF date taken."""

    NODE_TYPE = "photo_timestamp_refine"
    DISPLAY_NAME = "Photo Timestamp Refine"
    CATEGORY = "process"
    SEARCH_KEYWORDS = ("exif", "date taken", "timestamp", "capture time", "time-lapse", "interval",
                       "subsec", "clock drift", "camera time", "time sync")
    HELP_TEXT = _HELP_TEXT

    NODE_WIDTH = 170
    NODE_HEIGHT = 100

    # ══ Construction ════════════════════════════════════════════════

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        # Applied state: the only thing that reaches the output pins.
        self._applied: dict = {"params": RefineParams().to_dict(), "edits": ManualEdits().to_dict(),
                               "folder": "", "pattern": _DEFAULT_PATTERN}
        # Trial state, edited in the inspector and previewed immediately.
        self._trial: dict = self._copy_state(self._applied)

        self._exif_cache: dict = {}            # path -> {"sig", "datetime", "subsec", "offset"}
        self._files_from_pin: list[str] | None = None
        self._nominal_from_pin: float | None = None
        self._time_base: str | None = None
        self._ex: ExifTimes | None = None
        self._ex_key: tuple | None = None
        self._result: RefineResult | None = None        # applied
        self._preview: RefineResult | None = None       # trial
        self._preview_error: str = ""
        self._selected: int | None = None

        self._status_item: int | None = None
        self._vars: dict = {}
        self._fig = None
        self._axes: list = []
        self._mpl: FigureCanvasTkAgg | None = None
        self._pan: dict = {"active": False}
        self._extent: dict = {}
        self._seg_tree: ttk.Treeview | None = None
        self._edit_list: tk.Listbox | None = None
        self._ref_tree: ttk.Treeview | None = None
        self._photo_var: tk.StringVar | None = None
        self._busy = False
        self._last_outputs: dict = {}

    @staticmethod
    def _copy_state(state: dict) -> dict:
        return {"params": dict(state["params"]),
                "edits": ManualEdits.from_dict(state["edits"]).to_dict(),
                "folder": state.get("folder", ""), "pattern": state.get("pattern", _DEFAULT_PATTERN)}

    # ══ Pins ════════════════════════════════════════════════════════

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[
                PinDef("files", PinType.STRING, "files", optional=True),
                PinDef("nominal_dt", PinType.SCALAR, "nominal_dt", optional=True),
                PinDef("time_base", PinType.STRING, "time_base", optional=True),
            ],
            outputs=[
                PinDef("t_est", PinType.ARRAY, "t_est", dtype="float64"),
                PinDef("t_lo", PinType.ARRAY, "t_lo", dtype="float64"),
                PinDef("t_hi", PinType.ARRAY, "t_hi", dtype="float64"),
                PinDef("t_sigma", PinType.ARRAY, "t_sigma", dtype="float64"),
                PinDef("dt_est", PinType.ARRAY, "dt_est", dtype="float64"),
                PinDef("seg_id", PinType.ARRAY, "seg_id"),
                PinDef("flags", PinType.ARRAY, "flags"),
                PinDef("slot", PinType.ARRAY, "slot"),
                PinDef("t_zero_abs", PinType.STRING, "t_zero_abs"),
                PinDef("files", PinType.STRING, "files"),
            ],
        )

    # ══ File list / EXIF ════════════════════════════════════════════

    @staticmethod
    def _normalize_files(value) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value if str(v).strip()]
        if isinstance(value, np.ndarray):
            return [str(v) for v in value.ravel().tolist()]
        text = str(value).strip()
        if not text:
            return None
        parts = [p.strip() for p in re.split(r"[\r\n;]+", text) if p.strip()]
        return parts

    def _resolve_folder(self, folder: str) -> str:
        if not folder:
            return ""
        p = Path(folder).expanduser()
        if not p.is_absolute():
            base = get_project_directory()
            if base is not None:
                p = base / p
        return str(p)

    def _folder_files(self, folder: str, pattern: str) -> list[str]:
        folder = self._resolve_folder(folder)
        if not folder or not os.path.isdir(folder):
            return []
        pats = [x.strip().lower() for x in (pattern or _DEFAULT_PATTERN).split(";") if x.strip()]
        names = [n for n in os.listdir(folder)
                 if any(fnmatch.fnmatch(n.lower(), pt) for pt in pats)
                 and os.path.isfile(os.path.join(folder, n))]
        names.sort(key=_natural_key)
        return [os.path.join(folder, n) for n in names]

    def _file_list(self, state: dict) -> list[str]:
        files = self._files_from_pin
        if files is None:
            files = self._folder_files(state.get("folder", ""), state.get("pattern", ""))
        expanded: list[str] = []
        for f in files:
            if os.path.isdir(f):          # a folder on the pin: use the pattern
                expanded.extend(self._folder_files(f, state.get("pattern", "")))
            else:
                expanded.append(f)
        return expanded

    def _progress_parent(self):
        if self.is_inspector_open():
            return self._inspector_win
        return self.canvas

    def _new_progress(self) -> "_ReadProgress":
        return _ReadProgress(self._progress_parent(), f"{self.DISPLAY_NAME} - reading photos",
                             on_status=self._set_status)

    def _load_exif(self, files: list[str], force: bool = False,
                   progress: "_ReadProgress | None" = None) -> ExifTimes:
        key = tuple(files)
        if not force and self._ex is not None and self._ex_key == key:
            return self._ex
        if force:
            for f in files:
                self._exif_cache.pop(f, None)
        own = progress is None
        if own:
            progress = self._new_progress()
        try:
            records = exif_time.read_exif_times(files, cache=self._exif_cache, progress=progress.step)
        finally:
            if own:
                progress.close()
        self._ex = ExifTimes.from_records(files, records)
        self._ex_key = key
        return self._ex

    # ══ Compute ═════════════════════════════════════════════════════

    def _run(self, state: dict) -> RefineResult | None:
        files = self._file_list(state)
        if not files:
            return None
        progress = self._new_progress()
        try:
            ex = self._load_exif(files, progress=progress)
            progress.message(f"Estimating capture times of {len(files)} photos...")
            params = RefineParams.from_dict(state["params"])
            if self._nominal_from_pin:
                params.nominal_dt = self._nominal_from_pin
            return refine(ex, params, ManualEdits.from_dict(state["edits"]), self._time_base)
        finally:
            progress.close()

    def compute(self, inputs: dict) -> dict:
        self._files_from_pin = self._normalize_files(inputs.get("files"))
        nd = inputs.get("nominal_dt")
        try:
            self._nominal_from_pin = float(nd) if nd is not None and float(nd) > 0 else None
        except (TypeError, ValueError):
            self._nominal_from_pin = None
        tb = inputs.get("time_base")
        self._time_base = str(tb).strip() if tb not in (None, "") else None

        if self._busy:
            # The progress window keeps the UI alive while photos are read;
            # do not start a second read from inside it.
            return dict(self._last_outputs)
        self._busy = True
        try:
            self._result = self._run(self._applied)
        except exif_time.ReadCancelled:
            self._result = None
            self._set_status("reading cancelled\n(recompute to continue)")
            self._last_outputs = {}
            return {}
        except Exception as exc:          # keep the graph alive; report on the node
            self._result = None
            self._set_status(f"error: {exc}")
            self._last_outputs = {}
            return {}
        finally:
            self._busy = False
        if self.is_inspector_open():
            self._refresh_preview()
        if self._result is None:
            self._set_status("no photos")
            self._last_outputs = {}
            return {}
        r = self._result
        self._set_status(self._status_text(r))
        self._last_outputs = {
            "t_est": r.t_est, "t_lo": r.t_lo, "t_hi": r.t_hi, "t_sigma": r.t_sigma,
            "dt_est": r.dt_est, "seg_id": r.seg_id, "flags": r.flags, "slot": r.slot,
            "t_zero_abs": r.t_zero_abs, "files": list(self._file_list(self._applied)),
        }
        return dict(self._last_outputs)

    @staticmethod
    def _status_text(r: RefineResult) -> str:
        stable = [s for s in r.segments if s.kind == "stable"]
        txt = f"{len(r.t_est)} photos, {len(stable)} stable seg"
        if stable:
            big = max(stable, key=lambda s: s.count)
            txt += f"\nT = {big.T:.5f} s"
        return txt

    # ══ Serialization ═══════════════════════════════════════════════

    def get_params(self) -> dict:
        rows = []
        for path, e in self._exif_cache.items():
            sig = e.get("sig") or [0, 0]
            rows.append([path, sig[0], sig[1], e.get("datetime", ""), e.get("subsec", ""), e.get("offset", "")])
        return {
            "params": dict(self._applied["params"]),
            "edits": ManualEdits.from_dict(self._applied["edits"]).to_dict(),
            "folder": self._applied.get("folder", ""),
            "pattern": self._applied.get("pattern", _DEFAULT_PATTERN),
            "exif_cache": rows,
        }

    def set_params(self, params: dict) -> None:
        params = params or {}
        self._applied = {
            "params": RefineParams.from_dict(params.get("params")).to_dict(),
            "edits": ManualEdits.from_dict(params.get("edits")).to_dict(),
            "folder": str(params.get("folder", "") or ""),
            "pattern": str(params.get("pattern", _DEFAULT_PATTERN) or _DEFAULT_PATTERN),
        }
        self._trial = self._copy_state(self._applied)
        cache = {}
        for row in params.get("exif_cache") or []:
            if isinstance(row, (list, tuple)) and len(row) == 6:
                path, mt, size, dt, sub, off = row
                entry = {"sig": [mt, size]}
                if dt:
                    entry.update(datetime=dt, subsec=sub, offset=off)
                cache[str(path)] = entry
        self._exif_cache = cache
        self._ex = None
        self._ex_key = None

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
            x + w / 2, y + h - 18, text="not computed", fill="#555555", font=("Arial", 7),
            justify="center", tags=(self.node_id,))
        self._canvas_items.append(self._status_item)

    def on_resize(self, old_width, old_height, new_width, new_height) -> None:
        if self._status_item is not None:
            self.canvas.coords(self._status_item, self.x + new_width / 2, self.y + new_height - 18)

    def _set_status(self, text: str) -> None:
        if self._status_item is not None:
            try:
                self.canvas.itemconfig(self._status_item, text=text)
            except tk.TclError:
                pass

    # ══ Inspector ═══════════════════════════════════════════════════

    def build_inspector(self, parent: tk.Frame) -> None:
        win = self._inspector_win
        if win is not None:
            win.geometry("1280x820")
            for seq in ("<Control-h>", "<Control-H>"):
                win.bind(seq, lambda _e: self._open_help())

        panes = tk.PanedWindow(parent, orient=tk.HORIZONTAL, sashwidth=6, sashrelief=tk.RAISED,
                               showhandle=True)
        panes.pack(fill="both", expand=True)
        left = tk.Frame(panes, bg="#f7f7f7")
        right = tk.Frame(panes, bg="#ffffff")
        panes.add(left, width=390, minsize=300)
        panes.add(right, minsize=420)
        inner = self._make_scrollable(left)

        top = tk.Frame(inner)
        top.pack(fill="x", padx=6, pady=(6, 0))
        help_btn = tk.Button(top, text="Help (Ctrl+H)", command=self._open_help)
        help_btn.pack(side="left")
        start_btn = tk.Button(top, text="Quick start", command=lambda: self._open_help("2. QUICK START"))
        start_btn.pack(side="left", padx=(4, 0))
        add_tooltip(help_btn, "Open the full explanation of this node: what it does, the ideas behind "
                              "it in plain words, how to read the plots, every parameter, outputs, "
                              "troubleshooting.")
        add_tooltip(start_btn, "Open the help at the step-by-step quick start.")

        self._build_source(inner)
        self._build_params(inner)
        self._build_zero(inner)
        self._build_refs(inner)
        self._build_edits(inner)
        self._build_apply(inner)

        rpanes = tk.PanedWindow(right, orient=tk.VERTICAL, sashwidth=6, sashrelief=tk.RAISED,
                                showhandle=True)
        rpanes.pack(fill="both", expand=True)
        pf = tk.LabelFrame(rpanes, text="dt and residuals  (click = select photo, drag = pan, wheel = zoom, "
                                        "ctrl = X, shift = Y, double-click = reset)",
                           font=("Arial", 9), padx=4, pady=4)
        rpanes.add(pf, minsize=260, stretch="always")
        self._help_bar(pf, "How to read these plots", "4. READING THE PLOTS")
        self._build_plots(pf)
        tf = tk.LabelFrame(rpanes, text="Segments  (click a row to zoom)", font=("Arial", 9), padx=4, pady=4)
        rpanes.add(tf, minsize=120)
        self._help_bar(tf, "What the columns mean", "5. THE SEGMENT TABLE")
        self._build_seg_table(tf)
        self._photo_var = tk.StringVar(value="")
        photo_label = tk.Label(right, textvariable=self._photo_var, font=("Consolas", 8), justify="left",
                               anchor="w", bg="#ffffff")
        photo_label.pack(fill="x", padx=6, pady=(2, 4))
        self._add_explanations(inner, pf, tf, photo_label)

        self._refresh_preview()

    def _help_bar(self, parent, text: str, section: str) -> None:
        bar = tk.Frame(parent)
        bar.pack(fill="x")
        b = tk.Button(bar, text=f"? {text}", font=("Arial", 8), relief=tk.FLAT, fg="#1f4e8c",
                      cursor="hand2", command=lambda: self._open_help(section))
        b.pack(side="right")
        add_tooltip(b, f"Open the help at '{section.split('. ', 1)[1].capitalize()}'.")

    # Explanations for the labels, section frames and read-only texts of the
    # inspector (the input boxes and buttons get theirs where they are built).
    _SECTION_TIPS = {
        "Photos": "Which photos to read. Either connect the 'files' pin (e.g. from an Image Sequence "
                  "node) or choose a folder here. Only the EXIF header of each file is read; the "
                  "result is kept in the project, so the next time only changed files are read again.",
        "Parameters": "Settings of the estimation. Every change is shown at once in the plots (preview); "
                      "the output pins change only when you press Apply. Empty fields = automatic.",
        "Time zero": "Which moment is t = 0 in the outputs. All output times are seconds after it.",
        "Reference points": "Known true times of some photos (from a clock visible in the picture, a "
                            "data-logger trigger, ...). They correct the camera clock: 1 point fixes "
                            "its offset (wrong year / hours), 2 or more also its drift (a clock running "
                            "fast or slow). Without them the times are in the camera's own clock, which "
                            "is fine for times relative to the time zero.",
        "Manual corrections": "Override the automatic result for single photos or ranges, e.g. when you "
                              "know a file has a wrong date or the camera was restarted. Select a photo "
                              "by clicking a plot first. Corrections are saved with the project.",
    }
    _LABEL_TIPS = {
        "Folder:": "Folder of the photos (used when the files pin is not connected).",
        "Pattern:": "Which files of the folder are photos, e.g. *.jpg;*.jpeg.",
        "True time:": "The true time of the selected photo, as yyyy-mm-dd hh:mm:ss.ffffff+hh:mm "
                      "(fraction and time zone optional). Example: 2024-05-01 09:30:12.250+08:00",
        "+- (s):": "How exact that true time is, in seconds (e.g. 0.01 when read from a clock with "
                   "1/100 s digits, 0.5 when read from a wall clock).",
        "Go to index:": "Select a photo by its index (0 = first file) or by its file name.",
        "Lock time:": "Fix the selected photo's time by hand: a number = seconds after the current "
                      "time zero (e.g. 12.345), or an absolute time yyyy-mm-dd hh:mm:ss.ffffff.",
        "Range (index):": "A range of photo indices (From .. To) for 'Force stable' / 'Force unstable'.",
        "Corrections:": "All manual corrections currently in effect (preview). Select one and press "
                        "'Remove selected' to undo it.",
        "Export applied:": "Save the APPLIED result (press Apply first) to a file.",
        "Quantization:": "How the camera turned the exact time into the stored digits, see the box.",
    }
    _INFO_TIPS = {
        "source_info": "Summary of what was read: number of photos and of photos with an EXIF time; "
                       "how many sub-second digits the records have (0 digits = whole seconds only); "
                       "the quantization model used; T0 = the interval found (or given); eps = the "
                       "jitter tolerance used; dt in [min, max] = the physical interval limits used.",
        "zero_info": "The current time zero and its absolute time (t_zero_abs output).",
        "clock_info": "Result of the clock correction: the offset c0 (s) and the drift in ppm "
                      "(microseconds per second; +50 ppm = the camera clock gains 0.18 s per hour), "
                      "with their uncertainties.",
        "sel_info": "The selected photo: index, file name, segment and shot slot, and its flags "
                    "(stable / unstable / outlier / missed shot before / ...).",
        "applied_info": "Whether the preview differs from what the output pins currently carry. "
                        "Press Apply to send the preview to the outputs.",
        "warn_info": "Warnings and notes about the current preview, e.g. the quantization model chosen "
                     "automatically, records out of order, or missing reference points.",
    }

    def _add_explanations(self, inner, plot_frame, table_frame, photo_label) -> None:
        add_tooltips_by_text(inner, self._SECTION_TIPS, with_inputs=False)
        add_tooltips_by_text(inner, self._LABEL_TIPS, with_inputs=False)
        names = {str(var): key for key, var in self._vars.items() if isinstance(var, tk.Variable)}
        stack = [inner]
        while stack:
            w = stack.pop()
            stack.extend(w.winfo_children())
            if w.winfo_class() != "Label":
                continue
            key = names.get(str(w.cget("textvariable")))
            if key in self._INFO_TIPS:
                add_tooltip(w, self._INFO_TIPS[key], name=f"{self.NODE_TYPE}__{key}_label")
        add_tooltip(plot_frame, "TOP: interval between consecutive photos. Grey dots = difference of the "
                                "raw records (jumps like 2 / 3 s are only rounding), blue = estimate, "
                                "red x = a missed shot before that photo.\n"
                                "BOTTOM: each photo's time minus its segment's straight line. Light-blue "
                                "bars = hard limits t_lo..t_hi, grey = raw record, blue = estimate, red "
                                "circle = outlier, purple diamond = locked / reference point.\n"
                                "Green background = stable segment, orange = unstable.\n"
                                "Click = select a photo, drag = pan, wheel = zoom, double-click = reset.",
                    name=f"{self.NODE_TYPE}__plots_frame")
        add_tooltip(table_frame, "One row per segment. T = interval (fitted for stable segments, average "
                                 "for unstable ones); T range = the interval is certainly in this range "
                                 "(narrow = well determined); max sigma = largest typical error in the "
                                 "segment; missed = missed shots found; outliers = records not used. "
                                 "Click a row to zoom the plots to that segment.",
                    name=f"{self.NODE_TYPE}__segments_frame")
        if self._seg_tree is not None:
            add_tooltip(self._seg_tree, "Click a row to zoom the plots to that segment. Columns: # = seg_id; "
                                        "kind = stable (one straight line t = a + T*slot fits) or unstable; "
                                        "first / last = photo indices; T (s) = interval; T range = certain "
                                        "limits of T; max sigma = largest typical error (s); missed = missed "
                                        "shots; outliers = records not used.")
        if self._ref_tree is not None:
            add_tooltip(self._ref_tree, "Reference points: photo, its true time, the uncertainty you gave, "
                                        "and the residual = true time minus the corrected estimate. With 2+ "
                                        "points, a residual much larger than its +- means a wrong true time "
                                        "or the wrong photo. Select a row and press Remove to delete it.")
        add_tooltip(photo_label, "The selected photo: raw record and estimated capture time as absolute "
                                 "times, t_est (s after the time zero), the hard limits [t_lo, t_hi], the "
                                 "typical error sigma, and its flags.",
                    name=f"{self.NODE_TYPE}__selected_photo_label")

    def close_inspector(self) -> None:
        super().close_inspector()
        self._fig = None
        self._axes = []
        self._mpl = None
        self._seg_tree = self._edit_list = self._ref_tree = None
        self._photo_var = None
        self._vars = {}

    def _make_scrollable(self, parent: tk.Frame) -> tk.Frame:
        outer = tk.Frame(parent)
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(outer, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas)
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))
        return inner

    @staticmethod
    def _row(parent, label: str, width: int = 16) -> tk.Frame:
        row = tk.Frame(parent)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=label, width=width, anchor="w", font=("Arial", 9)).pack(side="left")
        return row

    # -- Source ----------------------------------------------------------

    def _build_source(self, parent) -> None:
        f = tk.LabelFrame(parent, text="Photos", font=("Arial", 9), padx=6, pady=4)
        f.pack(fill="x", padx=6, pady=(6, 3))
        v = self._vars
        row = self._row(f, "Folder:", 8)
        v["folder"] = tk.StringVar(value=self._trial["folder"])
        folder_entry = tk.Entry(row, textvariable=v["folder"], width=24)
        folder_entry.pack(side="left", fill="x", expand=True)
        browse = tk.Button(row, text="...", width=3, command=self._browse_folder)
        browse.pack(side="left", padx=(3, 0))
        row = self._row(f, "Pattern:", 8)
        v["pattern"] = tk.StringVar(value=self._trial["pattern"])
        pattern_entry = tk.Entry(row, textvariable=v["pattern"], width=16)
        pattern_entry.pack(side="left")
        reload_btn = tk.Button(row, text="Re-read EXIF", command=self._reload_exif)
        reload_btn.pack(side="left", padx=(6, 0))
        for e in (folder_entry, pattern_entry):
            e.bind("<Return>", lambda _e: self._on_source_changed())
            e.bind("<FocusOut>", lambda _e: self._on_source_changed())
        v["source_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=v["source_info"], font=("Arial", 8), fg="#333333", justify="left",
                 anchor="w", wraplength=320).pack(fill="x", pady=(2, 0))
        add_tooltip(folder_entry, "Folder of the photos, used when the files pin is not connected. "
                                  "A relative path is relative to the project folder.")
        add_tooltip(browse, "Choose the photo folder.")
        add_tooltip(pattern_entry, "File-name patterns separated by ';', e.g. *.jpg;*.jpeg. "
                                   "Files are sorted by name (numbers in natural order).")
        add_tooltip(reload_btn, "Read the EXIF headers again (only needed after files were "
                                "replaced with the same size and modification time).")

    def _browse_folder(self) -> None:
        folder = self.ask_directory(parent=self._inspector_win, title="Photo folder")
        if folder:
            self._vars["folder"].set(folder)
            self._on_source_changed()

    def _on_source_changed(self) -> None:
        folder, pattern = self._vars["folder"].get().strip(), self._vars["pattern"].get().strip()
        if folder == self._trial["folder"] and pattern == self._trial["pattern"]:
            return
        self._trial["folder"], self._trial["pattern"] = folder, pattern or _DEFAULT_PATTERN
        self._refresh_preview()

    def _reload_exif(self) -> None:
        for f in self._file_list(self._trial):
            self._exif_cache.pop(f, None)
        self._ex = self._ex_key = None
        self._refresh_preview()

    def _source_info(self) -> str:
        r = self._preview
        src = "files pin" if self._files_from_pin is not None else "folder"
        if r is None:
            return f"Source: {src}. No photos found."
        ex = self._ex
        n = len(r.names)
        n_ok = int(ex.ok.sum()) if ex is not None else n
        digits = {}
        if ex is not None:
            for s, ok in zip(ex.subsec, ex.ok):
                if ok:
                    digits[len(s)] = digits.get(len(s), 0) + 1
        dig = ", ".join(f"{k} digits: {c}" for k, c in sorted(digits.items()))
        tb = f"\ntime_base pin: {self._time_base}" if self._time_base else ""
        return (f"Source: {src}. {n} photos, {n_ok} with EXIF time.\n"
                f"Sub-seconds: {dig or '-'}.  Quantization: {r.quant_mode_used}.\n"
                f"T0 = {r.T0:.5f} s, eps = {r.eps:.4g} s, dt in [{r.dt_min:.3g}, {r.dt_max:.3g}] s{tb}")

    # -- Parameters ------------------------------------------------------------

    _PARAM_FIELDS = (
        ("nominal_dt", "Nominal dt (s):",
         "The shooting interval set in the camera, e.g. 2. Leave empty to find it from the records. "
         "It is only a starting value: the real interval T is fitted (often slightly different, e.g. "
         "2.002 s) within +-5 % of it. The nominal_dt input pin overrides this field."),
        ("dt_min", "dt min (s):",
         "The shortest possible time between two consecutive shots. Empty = 0.5 x T. Must be a TRUE "
         "physical limit, because the hard limits t_lo / t_hi rely on it. Example: shots were seen "
         "1.2 ... 2.9 s apart -> 1.0 is a safe value."),
        ("dt_max", "dt max (s):",
         "The longest possible time between two consecutive shots when NO shot was missed. Empty = "
         "1.5 x T. Must be a true limit (e.g. 3.0 for shots 1.2 ... 2.9 s apart). Larger gaps are "
         "treated as missed shots."),
        ("eps", "Jitter tol. eps (s):",
         "How far a photo may be from the straight line of a stable segment (the camera's timing "
         "jitter, as a safe upper limit). It decides what counts as 'stable': smaller = stricter (more "
         "unstable photos and outliers), larger = more tolerant but less precise. Empty = 6 x the "
         "jitter measured from sub-second records, or 0.01 s for whole-second records. Try 0.02 if a "
         "steady stretch shows many outliers."),
        ("min_stable_len", "Min stable photos:",
         "The fewest photos a stable segment may have (default 20; three times that for whole-second "
         "records, because short whole-second runs can fit a straight line by chance)."),
        ("k_max_gap", "Max missed shots:",
         "If more shots than this are missing in a row (default 5), the camera is assumed to have "
         "stopped and a new segment starts, with its own start time."),
        ("default_tz", "Default time zone:",
         "Time zone of photos whose EXIF has no time-zone tag, e.g. +08:00. Only matters for absolute "
         "times (t_zero_abs, exports) and reference points."),
    )

    def _build_params(self, parent) -> None:
        f = tk.LabelFrame(parent, text="Parameters (previewed at once)", font=("Arial", 9), padx=6, pady=4)
        f.pack(fill="x", padx=6, pady=3)
        v = self._vars
        p = self._trial["params"]
        for key, label, tip in self._PARAM_FIELDS:
            row = self._row(f, label, 17)
            val = p.get(key)
            v[key] = tk.StringVar(value="" if val is None else str(val))
            e = tk.Entry(row, textvariable=v[key], width=12)
            e.pack(side="left")
            e.bind("<Return>", lambda _e: self._on_params_changed())
            e.bind("<FocusOut>", lambda _e: self._on_params_changed())
            add_tooltip(e, tip + "\nPress Enter (or leave the box) to update the preview.")
            add_tooltip(row.winfo_children()[0], tip)
        row = self._row(f, "Quantization:", 17)
        v["quant_mode"] = tk.StringVar(value=p.get("quant_mode", "auto"))
        cb = ttk.Combobox(row, textvariable=v["quant_mode"], values=_QUANT_CHOICES, state="readonly", width=9)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_params_changed())
        add_tooltip(cb, "How the camera turned the exact capture time into the stored digits.\n"
                        "floor: extra digits are cut off (10:00:05.93 is stored as 10:00:05) -- most "
                        "cameras.\nround: rounded to the nearest (stored as 10:00:06).\n"
                        "auto: decided from photos with and without sub-seconds; floor when it cannot "
                        "tell. It only matters for absolute times and when records of different "
                        "resolution are mixed.")
        v["share_T"] = tk.BooleanVar(value=bool(p.get("share_T", True)))
        share_cb = tk.Checkbutton(f, text="Stable segments share one T (estimate only)", variable=v["share_T"],
                                  command=self._on_params_changed, font=("Arial", 9))
        share_cb.pack(anchor="w")
        add_tooltip(share_cb, "The camera's timer runs at the same interval T in every stable segment: "
                              "use the T range common to all long segments to pin the line of a segment "
                              "that alone saw few whole-second rollovers. Affects t_est / t_sigma only; "
                              "the hard bounds t_lo / t_hi always use each segment on its own. Turn off "
                              "if the interval really changed between segments.")

    def _on_params_changed(self) -> None:
        p = dict(self._trial["params"])
        v = self._vars
        floats = ("nominal_dt", "dt_min", "dt_max", "eps")
        ints = ("min_stable_len", "k_max_gap")
        try:
            for k in floats:
                txt = v[k].get().strip()
                p[k] = float(txt) if txt else None
                if p[k] is not None and p[k] <= 0:
                    raise ValueError(k)
            for k in ints:
                p[k] = max(1, int(float(v[k].get().strip() or RefineParams().__dict__[k])))
            tz = v["default_tz"].get().strip() or "+00:00"
            if parse_tz(tz) is None:
                raise ValueError("default_tz")
            p["default_tz"] = tz
            p["quant_mode"] = v["quant_mode"].get()
            p["share_T"] = bool(v["share_T"].get())
        except ValueError as exc:
            self._preview_error = f"Invalid value: {exc}"
            self._update_texts()
            return
        if p != self._trial["params"]:
            self._trial["params"] = p
            self._refresh_preview()

    # -- Time zero -------------------------------------------------------------

    def _build_zero(self, parent) -> None:
        f = tk.LabelFrame(parent, text="Time zero", font=("Arial", 9), padx=6, pady=4)
        f.pack(fill="x", padx=6, pady=3)
        self._vars["zero_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["zero_info"], font=("Arial", 8), justify="left", anchor="w",
                 wraplength=320).pack(fill="x")
        row = tk.Frame(f)
        row.pack(fill="x", pady=(2, 0))
        b = tk.Button(row, text="Selected photo = 0 s", command=self._set_zero_selected)
        b.pack(side="left")
        b2 = tk.Button(row, text="First photo", command=lambda: self._set_zero(None))
        b2.pack(side="left", padx=(6, 0))
        add_tooltip(b, "Make the photo selected in the plots t = 0: all output times become seconds "
                       "after its capture time. Ignored while the time_base pin is connected (then "
                       "another camera's t_zero_abs defines t = 0, so several cameras share one clock).")
        add_tooltip(b2, "Make the first photo t = 0 (the default).")

    def _set_zero_selected(self) -> None:
        name = self._selected_name()
        if name is not None:
            self._set_zero(name)

    def _set_zero(self, name: str | None) -> None:
        self._edits_update(lambda e: setattr(e, "zero_file", name))

    # -- Reference points ------------------------------------------------------

    def _build_refs(self, parent) -> None:
        f = tk.LabelFrame(parent, text="Reference points (clock correction)", font=("Arial", 9), padx=6, pady=4)
        f.pack(fill="x", padx=6, pady=3)
        tree = ttk.Treeview(f, columns=("file", "time", "sigma", "resid"), show="headings", height=4,
                            selectmode="browse")
        for c, t, w in (("file", "photo", 95), ("time", "true time", 160), ("sigma", "+-s", 40),
                        ("resid", "resid s", 60)):
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="w", stretch=(c == "time"))
        tree.pack(fill="x")
        self._ref_tree = tree
        row = self._row(f, "True time:", 9)
        self._vars["ref_time"] = tk.StringVar(value="")
        te = tk.Entry(row, textvariable=self._vars["ref_time"], width=26)
        te.pack(side="left", fill="x", expand=True)
        row = self._row(f, "+- (s):", 9)
        self._vars["ref_sigma"] = tk.StringVar(value="0.01")
        se = tk.Entry(row, textvariable=self._vars["ref_sigma"], width=8)
        se.pack(side="left")
        row = tk.Frame(f)
        row.pack(fill="x", pady=1)
        add_btn = tk.Button(row, text="Add for selected photo", command=self._add_ref)
        add_btn.pack(side="left")
        rm_btn = tk.Button(row, text="Remove", command=self._remove_ref)
        rm_btn.pack(side="left", padx=(4, 0))
        self._vars["clock_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["clock_info"], font=("Arial", 8), justify="left", anchor="w",
                 wraplength=320).pack(fill="x")
        add_tooltip(te, "True time of the selected photo, e.g. read from a clock in the picture or a "
                        "DAQ trigger: yyyy-mm-dd hh:mm:ss.ffffff+hh:mm (time zone optional, default "
                        "time zone otherwise).")
        add_tooltip(se, "Uncertainty of that true time (s).")
        add_tooltip(add_btn, "Add a reference point for the selected photo. 1 point corrects the clock "
                             "offset; 2 or more also the drift.")
        add_tooltip(rm_btn, "Remove the selected reference point.")

    def _add_ref(self) -> None:
        name = self._selected_name()
        text = self._vars["ref_time"].get().strip()
        if name is None:
            self._warn("Select a photo first (click a plot).")
            return
        r = self._preview
        tz = r.tz_min if r is not None else 0
        if parse_abs_time(text, tz) is None:
            self._warn("True time not understood. Use yyyy-mm-dd hh:mm:ss.ffffff[+hh:mm].")
            return
        try:
            sigma = max(0.0, float(self._vars["ref_sigma"].get() or 0))
        except ValueError:
            self._warn("+- must be a number.")
            return

        def change(e: ManualEdits):
            e.ref_points = [x for x in e.ref_points if x.get("file") != name]
            e.ref_points.append({"file": name, "time": text, "sigma": sigma})
        self._edits_update(change)

    def _remove_ref(self) -> None:
        tree = self._ref_tree
        if tree is None or not tree.selection():
            return
        name = tree.item(tree.selection()[0], "values")[0]
        self._edits_update(lambda e: setattr(e, "ref_points", [x for x in e.ref_points if x.get("file") != name]))

    # -- Manual edits ------------------------------------------------------------

    def _build_edits(self, parent) -> None:
        f = tk.LabelFrame(parent, text="Manual corrections (selected photo)", font=("Arial", 9), padx=6, pady=4)
        f.pack(fill="x", padx=6, pady=3)
        self._vars["sel_info"] = tk.StringVar(value="No photo selected.")
        tk.Label(f, textvariable=self._vars["sel_info"], font=("Arial", 8), justify="left", anchor="w",
                 wraplength=320).pack(fill="x")
        row = self._row(f, "Go to index:", 11)
        self._vars["goto"] = tk.StringVar(value="")
        ge = tk.Entry(row, textvariable=self._vars["goto"], width=8)
        ge.pack(side="left")
        ge.bind("<Return>", lambda _e: self._goto())
        prev_b = tk.Button(row, text="<", width=2, command=lambda: self._step(-1))
        prev_b.pack(side="left", padx=(6, 0))
        next_b = tk.Button(row, text=">", width=2, command=lambda: self._step(1))
        next_b.pack(side="left", padx=(2, 0))
        add_tooltip(ge, "Photo index (0-based) or file name; Enter selects it.")
        add_tooltip(prev_b, "Previous photo.")
        add_tooltip(next_b, "Next photo.")

        row = tk.Frame(f)
        row.pack(fill="x", pady=2)
        b_out = tk.Button(row, text="Outlier on/off", command=self._toggle_outlier)
        b_out.pack(side="left")
        b_keep = tk.Button(row, text="Never outlier", command=self._toggle_protect)
        b_keep.pack(side="left", padx=(4, 0))
        b_brk = tk.Button(row, text="Break before", command=self._toggle_break)
        b_brk.pack(side="left", padx=(4, 0))
        add_tooltip(b_out, "Do not trust the selected photo's EXIF time (e.g. the file was copied with "
                           "a wrong date): its time then comes from its neighbours. Press again to "
                           "trust it again.")
        add_tooltip(b_keep, "Always trust the selected photo's record: it is never flagged as an outlier "
                            "automatically (press again to undo).")
        add_tooltip(b_brk, "Start a new segment at the selected photo, e.g. because you know the camera "
                           "was restarted or reconfigured there (press again to undo).")

        row = self._row(f, "Lock time:", 9)
        self._vars["lock"] = tk.StringVar(value="")
        le = tk.Entry(row, textvariable=self._vars["lock"], width=18)
        le.pack(side="left", fill="x", expand=True)
        b_lock = tk.Button(row, text="Lock", command=self._lock)
        b_lock.pack(side="left", padx=(4, 0))
        add_tooltip(le, "Time of the selected photo: seconds in the current output time frame (e.g. "
                        "12.345) or an absolute time yyyy-mm-dd hh:mm:ss.ffffff[+hh:mm].")
        add_tooltip(b_lock, "Lock the selected photo at that time (+-1 ms).")

        row = self._row(f, "Range (index):", 12)
        self._vars["r_from"] = tk.StringVar(value="")
        self._vars["r_to"] = tk.StringVar(value="")
        fe = tk.Entry(row, textvariable=self._vars["r_from"], width=6)
        fe.pack(side="left")
        tk.Label(row, text="to").pack(side="left", padx=2)
        toe = tk.Entry(row, textvariable=self._vars["r_to"], width=6)
        toe.pack(side="left")
        row = tk.Frame(f)
        row.pack(fill="x", pady=2)
        b_fs = tk.Button(row, text="Force stable", command=lambda: self._force("stable"))
        b_fs.pack(side="left")
        b_fu = tk.Button(row, text="Force unstable", command=lambda: self._force("unstable"))
        b_fu.pack(side="left", padx=(4, 0))
        add_tooltip(fe, "First photo index of the range.")
        add_tooltip(toe, "Last photo index of the range.")
        add_tooltip(b_fs, "Treat the photo range as ONE stable segment (one straight line t = a + T*slot), "
                          "even where the automatic search split it. Photos that do not fit become "
                          "outliers.")
        add_tooltip(b_fu, "Treat the photo range as unstable: no straight line; each photo keeps its own "
                          "record, limited by its neighbours through dt min / dt max.")

        tk.Label(f, text="Corrections:", font=("Arial", 8), anchor="w").pack(fill="x", pady=(4, 0))
        lb = tk.Listbox(f, height=6, font=("Consolas", 8), activestyle="none")
        lb.pack(fill="x")
        self._edit_list = lb
        row = tk.Frame(f)
        row.pack(fill="x", pady=2)
        b_rm = tk.Button(row, text="Remove selected", command=self._remove_edit)
        b_rm.pack(side="left")
        b_clr = tk.Button(row, text="Clear all", command=self._clear_edits)
        b_clr.pack(side="left", padx=(4, 0))
        add_tooltip(lb, "All manual corrections; they are saved with the project and kept on recompute.")
        add_tooltip(b_rm, "Remove the correction selected in the list.")
        add_tooltip(b_clr, "Remove every manual correction (reference points and time zero are kept).")

    def _edits_update(self, change) -> None:
        e = ManualEdits.from_dict(self._trial["edits"])
        change(e)
        self._trial["edits"] = e.to_dict()
        self._refresh_preview()

    def _selected_name(self) -> str | None:
        r = self._preview
        if r is None or self._selected is None or not (0 <= self._selected < len(r.names)):
            return None
        return r.names[self._selected]

    def _toggle(self, attr: str) -> None:
        name = self._selected_name()
        if name is None:
            self._warn("Select a photo first (click a plot).")
            return

        def change(e: ManualEdits):
            lst = getattr(e, attr)
            if name in lst:
                lst.remove(name)
            else:
                lst.append(name)
        self._edits_update(change)

    def _toggle_outlier(self) -> None:
        self._toggle("outliers")

    def _toggle_protect(self) -> None:
        self._toggle("not_outliers")

    def _toggle_break(self) -> None:
        self._toggle("breaks_before")

    def _lock(self) -> None:
        name = self._selected_name()
        r = self._preview
        if name is None or r is None:
            self._warn("Select a photo first (click a plot).")
            return
        text = self._vars["lock"].get().strip()
        try:
            rel = float(text)
            abs_text = format_abs_time(r.origin_epoch, r.zero_rel + rel, r.tz_min)
        except ValueError:
            if parse_abs_time(text, r.tz_min) is None:
                self._warn("Lock time not understood.")
                return
            abs_text = text

        def change(e: ManualEdits):
            e.locks[name] = [abs_text, 0.001]
        self._edits_update(change)

    def _index_from_text(self, text: str) -> int | None:
        r = self._preview
        if r is None:
            return None
        text = text.strip()
        if not text:
            return None
        try:
            k = int(float(text))
        except ValueError:
            low = [n.lower() for n in r.names]
            return low.index(text.lower()) if text.lower() in low else None
        return k if 0 <= k < len(r.names) else None

    def _force(self, kind: str) -> None:
        r = self._preview
        a = self._index_from_text(self._vars["r_from"].get())
        b = self._index_from_text(self._vars["r_to"].get())
        if r is None or a is None or b is None:
            self._warn("Enter a valid index range.")
            return
        a, b = min(a, b), max(a, b)

        def change(e: ManualEdits):
            e.force_kind.append([r.names[a], r.names[b], kind])
        self._edits_update(change)

    def _edit_entries(self) -> list[tuple[str, str, object]]:
        e = ManualEdits.from_dict(self._trial["edits"])
        out = []
        for n in e.outliers:
            out.append((f"outlier       {n}", "outliers", n))
        for n in e.not_outliers:
            out.append((f"never outlier {n}", "not_outliers", n))
        for n in e.breaks_before:
            out.append((f"break before  {n}", "breaks_before", n))
        for n, (t, d) in e.locks.items():
            out.append((f"lock          {n} = {t}", "locks", n))
        for i, (a, b, kind) in enumerate(e.force_kind):
            out.append((f"force {kind:8s}{a} .. {b}", "force_kind", i))
        return out

    def _remove_edit(self) -> None:
        lb = self._edit_list
        if lb is None or not lb.curselection():
            return
        _text, attr, key = self._edit_entries()[lb.curselection()[0]]

        def change(e: ManualEdits):
            if attr == "locks":
                e.locks.pop(key, None)
            elif attr == "force_kind":
                del e.force_kind[key]
            else:
                getattr(e, attr).remove(key)
        self._edits_update(change)

    def _clear_edits(self) -> None:
        def change(e: ManualEdits):
            e.outliers, e.not_outliers, e.breaks_before = [], [], []
            e.locks, e.force_kind = {}, []
        self._edits_update(change)

    # -- Apply / export -----------------------------------------------------------

    def _build_apply(self, parent) -> None:
        f = tk.Frame(parent)
        f.pack(fill="x", padx=6, pady=(8, 4))
        b = tk.Button(f, text="Apply", font=("Arial", 9, "bold"), width=12, command=self._on_apply_clicked)
        b.pack(side="left")
        add_tooltip(b, "Send the preview to the output pins. Until you press Apply, changes to "
                       "parameters, time zero, reference points and corrections are only a preview, and "
                       "downstream nodes keep the previous result.")
        self._vars["applied_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["applied_info"], font=("Arial", 8), fg="#555555").pack(
            side="left", padx=(8, 0))
        row = tk.Frame(parent)
        row.pack(fill="x", padx=6, pady=(2, 4))
        tk.Label(row, text="Export applied:", font=("Arial", 8)).pack(side="left")
        for ext in ("npz", "csv", "xlsx"):
            eb = tk.Button(row, text=f".{ext}", width=5, command=lambda x=ext: self._export(x))
            eb.pack(side="left", padx=(4, 0))
            add_tooltip(eb, f"Save the applied result as .{ext} (times as yyyy-mm-dd hh:mm:ss.ffffff in "
                            "the csv / xlsx).")
        self._vars["warn_info"] = tk.StringVar(value="")
        tk.Label(parent, textvariable=self._vars["warn_info"], font=("Arial", 8), fg="#9a4b00", justify="left",
                 anchor="w", wraplength=330).pack(fill="x", padx=6, pady=(0, 6))

    def _on_apply_clicked(self) -> None:
        self._applied = self._copy_state(self._trial)
        self._result = self._preview
        if self._result is not None:
            self._set_status(self._status_text(self._result))
        self._update_texts()
        if self._request_downstream is not None:
            self._request_downstream(self.node_id)

    def _export(self, ext: str) -> None:
        r = self._result
        if r is None:
            self._warn("Nothing applied yet: press Apply first.")
            return
        path = self.ask_save_as_filename(parent=self._inspector_win, title=f"Export .{ext}",
                                         defaultextension=f".{ext}",
                                         filetypes=[(ext.upper(), f"*.{ext}"), ("All files", "*.*")])
        if not path:
            return
        try:
            {"npz": export_npz, "csv": export_csv, "xlsx": export_xlsx}[ext](r, path)
        except Exception as exc:
            messagebox.showerror("Export", f"Export failed: {exc}", parent=self._inspector_win)

    def _warn(self, text: str) -> None:
        messagebox.showwarning(self.DISPLAY_NAME, text, parent=self._inspector_win)

    # -- Plots ------------------------------------------------------------------

    def _build_plots(self, parent) -> None:
        self._fig = Figure(figsize=(7, 5), dpi=100)
        ax1 = self._fig.add_subplot(211)
        ax2 = self._fig.add_subplot(212, sharex=ax1)
        self._fig.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.09, hspace=0.25)
        self._axes = [ax1, ax2]
        self._mpl = FigureCanvasTkAgg(self._fig, master=parent)
        self._mpl.get_tk_widget().pack(fill="both", expand=True)
        self._mpl.mpl_connect("scroll_event", self._on_scroll)
        self._mpl.mpl_connect("button_press_event", self._on_press)
        self._mpl.mpl_connect("motion_notify_event", self._on_drag)
        self._mpl.mpl_connect("button_release_event", self._on_release)

    def _redraw(self, keep_view: bool = True) -> None:
        if self._mpl is None or not self._axes:
            return
        ax1, ax2 = self._axes
        views = [(a.get_xlim(), a.get_ylim()) for a in self._axes] if keep_view and ax1.lines else None
        for a in self._axes:
            a.clear()
        r = self._preview
        if r is None or len(r.t_est) == 0:
            ax1.text(0.5, 0.5, "No photos", ha="center", va="center", transform=ax1.transAxes)
            self._mpl.draw_idle()
            return
        N = len(r.t_est)
        idx = np.arange(N)
        for s in r.segments:
            color = "#d9f1d8" if s.kind == "stable" else "#f7e2bf"
            for a in self._axes:
                a.axvspan(s.start - 0.5, s.stop + 0.5, color=color, alpha=0.6, lw=0)
        # dt[i] is plotted at the later photo i
        ax1.plot(idx[1:], np.diff(r.t_rec), ".", ms=2, color="#9a9a9a", label="record diff")
        ax1.plot(idx[1:], r.dt_est, ".-", ms=2, lw=0.6, color="#1f4e8c", label="estimate")
        gaps = np.flatnonzero(r.flags & GAP_BEFORE)
        gaps = gaps[gaps > 0]
        if len(gaps):
            ax1.plot(gaps, r.dt_est[gaps - 1], "x", ms=5, color="#c0392b", label="missed shot")
        ax1.set_ylabel("dt (s)")
        ax1.legend(loc="upper right", fontsize=7, ncol=3)

        ref = np.where(np.isfinite(r.ref_line), r.ref_line, r.t_est)
        lo, hi = r.t_lo - ref, r.t_hi - ref
        fin = np.isfinite(lo) & np.isfinite(hi)
        ax2.vlines(idx[fin], lo[fin], hi[fin], color="#7fa7d9", lw=0.8, label="bounds")
        ax2.plot(idx, r.t_rec - ref, ".", ms=2, color="#9a9a9a", label="record")
        ax2.plot(idx, r.t_est - ref, ".", ms=2.5, color="#1f4e8c", label="estimate")
        out = np.flatnonzero(r.flags & (OUTLIER_AUTO | OUTLIER_MANUAL))
        if len(out):
            ax2.plot(out, (r.t_est - ref)[out], "o", ms=4, mfc="none", color="#c0392b", label="outlier")
        special = np.flatnonzero(r.flags & (MANUAL_LOCK | REF_POINT))
        if len(special):
            ax2.plot(special, (r.t_est - ref)[special], "D", ms=4, color="#5c3e7e", label="locked / ref")
        ax2.set_xlabel("photo index")
        ax2.set_ylabel("t - segment line (s)")
        ax2.legend(loc="upper right", fontsize=7, ncol=5)

        if self._selected is not None and 0 <= self._selected < N:
            for a in self._axes:
                a.axvline(self._selected, color="#d62728", lw=0.8, alpha=0.8)

        for a in self._axes:
            a.relim()
            a.autoscale_view()
        self._extent = {id(a): (a.get_xlim(), a.get_ylim()) for a in self._axes}
        if views is not None:
            for a, (xl, yl) in zip(self._axes, views):
                a.set_xlim(xl)
                a.set_ylim(yl)
        self._mpl.draw_idle()

    def _axis_at(self, event):
        for a in self._axes:
            if event.inaxes is a:
                return a
        return None

    def _on_scroll(self, event) -> None:
        ax = self._axis_at(event)
        if ax is None or event.xdata is None:
            return
        factor = 0.8 if event.button == "up" else 1.25
        key = (event.key or "").lower()
        if "shift" not in key:
            xl = ax.get_xlim()
            ax.set_xlim([event.xdata - (event.xdata - v) * factor for v in xl])
        if "control" not in key and "ctrl" not in key:
            yl = ax.get_ylim()
            ax.set_ylim([event.ydata - (event.ydata - v) * factor for v in yl])
        self._mpl.draw_idle()

    def _on_press(self, event) -> None:
        ax = self._axis_at(event)
        if ax is None or event.button != 1:
            return
        if event.dblclick:
            for a in self._axes:
                xl, yl = self._extent.get(id(a), (a.get_xlim(), a.get_ylim()))
                a.set_xlim(xl)
                a.set_ylim(yl)
            self._mpl.draw_idle()
            self._pan = {"active": False}
            return
        inv = ax.transData.inverted()
        self._pan = {"active": True, "ax": ax, "inv": inv, "x0": event.x, "y0": event.y,
                     "d0": inv.transform((event.x, event.y)), "xlim0": ax.get_xlim(),
                     "ylim0": ax.get_ylim(), "moved": False}

    def _on_drag(self, event) -> None:
        st = self._pan
        if not st.get("active") or event.x is None:
            return
        if abs(event.x - st["x0"]) + abs(event.y - st["y0"]) > 3:
            st["moved"] = True
        if not st["moved"]:
            return
        d = st["inv"].transform((event.x, event.y))
        dx, dy = d[0] - st["d0"][0], d[1] - st["d0"][1]
        ax = st["ax"]
        ax.set_xlim(st["xlim0"][0] - dx, st["xlim0"][1] - dx)
        ax.set_ylim(st["ylim0"][0] - dy, st["ylim0"][1] - dy)
        self._mpl.draw_idle()

    def _on_release(self, event) -> None:
        st = self._pan
        self._pan = {"active": False}
        if st.get("active") and not st.get("moved") and self._preview is not None:
            x = st["d0"][0]
            self._select(int(round(x)))

    def _select(self, k: int | None) -> None:
        r = self._preview
        if r is None or k is None:
            return
        self._selected = int(min(max(k, 0), len(r.names) - 1))
        self._update_texts()
        self._redraw()

    def _goto(self) -> None:
        k = self._index_from_text(self._vars["goto"].get())
        if k is not None:
            self._select(k)
            self._center_on(k)

    def _step(self, d: int) -> None:
        if self._selected is None:
            self._select(0)
        else:
            self._select(self._selected + d)

    def _center_on(self, k: int) -> None:
        for a in self._axes:
            x0, x1 = a.get_xlim()
            w = x1 - x0
            if not (x0 <= k <= x1):
                a.set_xlim(k - w / 2, k + w / 2)
        if self._mpl is not None:
            self._mpl.draw_idle()

    # -- Segment table --------------------------------------------------------------

    _SEG_COLS = (("seg", "#", 30), ("kind", "kind", 64), ("first", "first", 54), ("last", "last", 54),
                 ("count", "photos", 54), ("T", "T (s)", 90), ("T_rng", "T range (s)", 150),
                 ("max_sigma", "max sigma (s)", 100), ("missed", "missed", 54), ("outliers", "outliers", 60))

    def _build_seg_table(self, parent) -> None:
        tree = ttk.Treeview(parent, columns=[c for c, _t, _w in self._SEG_COLS], show="headings",
                            height=6, selectmode="browse")
        for c, t, w in self._SEG_COLS:
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="e" if c not in ("kind",) else "w", stretch=False)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        tree.bind("<<TreeviewSelect>>", lambda _e: self._on_seg_selected())
        self._seg_tree = tree

    def _fill_seg_table(self) -> None:
        tree = self._seg_tree
        if tree is None:
            return
        tree.delete(*tree.get_children())
        r = self._preview
        if r is None:
            return
        for row in segment_table(r):
            rng = f"[{_fmt(row['T_lo'], 6)}, {_fmt(row['T_hi'], 6)}]" if row["kind"] == "stable" else "-"
            tree.insert("", "end", iid=str(row["seg"]), values=(
                row["seg"], row["kind"], row["first"], row["last"], row["count"], _fmt(row["T"], 6), rng,
                _fmt(row["max_sigma"], 4), row["missed"], row["outliers"]))

    def _on_seg_selected(self) -> None:
        tree, r = self._seg_tree, self._preview
        if tree is None or r is None or not tree.selection():
            return
        s = r.segments[int(tree.selection()[0])]
        pad = max(2, int(0.02 * (s.stop - s.start + 1)))
        ax1, ax2 = self._axes
        ax1.set_xlim(s.start - pad, s.stop + pad)
        for a in self._axes:
            a.relim()
        sl = slice(s.start, s.stop + 1)
        ref = np.where(np.isfinite(r.ref_line), r.ref_line, r.t_est)[sl]
        for a, vals in ((ax1, r.dt_est[max(s.start - 1, 0):s.stop]),
                        (ax2, np.concatenate([(r.t_lo[sl] - ref), (r.t_hi[sl] - ref)]))):
            vals = vals[np.isfinite(vals)]
            if len(vals):
                lo, hi = float(vals.min()), float(vals.max())
                m = 0.1 * (hi - lo) or 0.01
                a.set_ylim(lo - m, hi + m)
        self._mpl.draw_idle()

    # -- Preview / texts ------------------------------------------------------------

    def _refresh_preview(self) -> None:
        if self._busy:
            return
        self._busy = True
        try:
            self._preview = self._run(self._trial)
            self._preview_error = ""
        except exif_time.ReadCancelled:
            self._preview = None
            self._preview_error = "Reading cancelled. Press Re-read EXIF (or change a setting) to continue."
        except Exception as exc:
            self._preview = None
            self._preview_error = f"Error: {exc}"
        finally:
            self._busy = False
        if self._mpl is None:
            return
        self._fill_seg_table()
        self._update_texts()
        self._redraw(keep_view=False)

    def _update_texts(self) -> None:
        v = self._vars
        if not v:
            return
        r = self._preview
        v["source_info"].set(self._source_info())
        e = ManualEdits.from_dict(self._trial["edits"])
        if self._time_base:
            zero = f"t = 0 from the time_base pin: {self._time_base}"
        else:
            zero = f"t = 0 at photo {e.zero_file or '(first photo)'}"
        if r is not None:
            zero += f"\nt_zero_abs = {r.t_zero_abs}"
        v["zero_info"].set(zero)

        if self._ref_tree is not None:
            tree = self._ref_tree
            tree.delete(*tree.get_children())
            resid = r.clock.get("residuals", []) if r is not None else []
            for i, ref in enumerate(e.ref_points):
                res_txt = _fmt(resid[i], 4) if i < len(resid) else "-"
                tree.insert("", "end", values=(ref.get("file"), ref.get("time"), ref.get("sigma"), res_txt))
        if r is not None and r.clock.get("corrected"):
            c1 = r.clock.get("c1", 1.0)
            v["clock_info"].set(f"offset c0 = {r.clock.get('c0', 0):.6f} s (+-{r.clock.get('sigma_c0', 0):.2g}), "
                                f"drift = {(c1 - 1) * 1e6:.2f} ppm (+-{r.clock.get('sigma_c1', 0) * 1e6:.2g})")
        else:
            v["clock_info"].set("No reference points: camera clock (offset / drift not corrected).")

        if self._edit_list is not None:
            self._edit_list.delete(0, tk.END)
            for text, _a, _k in self._edit_entries():
                self._edit_list.insert(tk.END, text)

        if r is not None and self._selected is not None and self._selected < len(r.names):
            k = self._selected
            abs_est = format_abs_time(r.origin_epoch, r.zero_rel + float(r.t_est[k]), r.tz_min)
            abs_rec = format_abs_time(r.origin_epoch, r.zero_rel + float(r.t_rec[k]), r.tz_min) \
                if np.isfinite(r.t_rec[k]) else "(no EXIF)"
            v["sel_info"].set(f"#{k}  {r.names[k]}  seg {r.seg_id[k]}  slot {r.slot[k]}\n"
                              f"{flags_to_text(r.flags[k]) or '-'}")
            if self._photo_var is not None:
                self._photo_var.set(
                f"#{k} {r.names[k]}   record {abs_rec}   estimate {abs_est}\n"
                f"t_est = {_fmt(r.t_est[k], 6)} s   bounds [{_fmt(r.t_lo[k], 6)}, {_fmt(r.t_hi[k], 6)}]   "
                f"sigma = {_fmt(r.t_sigma[k], 6)} s   flags: {flags_to_text(r.flags[k]) or '-'}")
        else:
            v["sel_info"].set("No photo selected (click a plot).")
            if self._photo_var is not None:
                self._photo_var.set("")

        same = (self._trial == self._applied)
        v["applied_info"].set("applied" if same else "preview differs from the applied result")
        warn = list(r.warnings) if r is not None else []
        if self._preview_error:
            warn.insert(0, self._preview_error)
        v["warn_info"].set("\n".join(warn))

    # -- Help -----------------------------------------------------------------------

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
            # section headings in bold, so the long text is easy to scan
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
