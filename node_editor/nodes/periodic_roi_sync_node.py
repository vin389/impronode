# node_editor/nodes/periodic_roi_sync_node.py
"""
Periodic ROI Sync node.

Capture time of every photo of one camera from a region of interest (ROI)
that changes once every known period P -- typically the minute digit of a
clock in the picture (P = 60 s). Digits are never read: only "did the ROI
change between two photos?". The computation is in
node_editor.periodic_roi_sync_engine (no Tk). One node per camera; cameras
that see the same clock get times on the same clock axis.

The inspector follows Photo Timestamp Refine: settings on the left, plot
tabs on the right, every change is only a preview until Apply writes the
output pins. Reading the ROI of thousands of JPEGs is the only slow step:
it runs as a background job (progress, Cancel) only when "Read region" is
pressed, and the crops are cached in an .npz next to the project.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Polygon as MplPolygon

from node_editor import periodic_roi_sync_engine as eng
from node_editor.base_node import BaseNode
from node_editor.job_progress import run_job
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory, get_project_file_path
from node_editor.tooltip import add_tooltip, add_tooltips_by_text

_DEFAULT_PATTERN = "*.jpg;*.jpeg"
CACHE_DIRNAME = ".impronode_cache"

_HELP_TEXT = """
Periodic ROI Sync -- Help
=========================

Contents
  1. What this node is for
  2. Quick start
  3. The ideas in plain words
  4. Reading the plots
  5. Parameters
  6. Which minute? (anchors and t_ref)
  7. Manual corrections
  8. Speed switches
  9. Outputs
 10. Troubleshooting


1. WHAT THIS NODE IS FOR
------------------------
Cameras shooting every ~2 s do not shoot every EXACTLY 2 s (1.99 ... 2.01 s),
and their clocks are not aligned (a GoPro may even say 2016). To
triangulate, every photo needs a time on one common axis.

If a clock is in the picture, its minute digit changes once every 60 s.
This node only asks, for every pair of neighbouring photos, "did the
region around that digit change?". It never reads the digit, so a clock
that is mostly hidden (0924: only part of the minute digit visible behind
a rod) still works, and so does anything else that changes with a known
period (a blinking LED, a counter).

Result: the time of every photo, in the clock's time, with hard limits
t_lo .. t_hi. The changes alone fix the time only up to a whole number of
periods (which minute it is); an anchor or a reference time decides that
(section 6).

One node = one camera. Cameras that see the same clock come out on the
same time axis.


2. QUICK START
--------------
 1. Connect the "files" output of an Image Sequence node, or choose the
    photo folder in "Photos".
 2. "ROI and region" > "Pick ROI ...": drag a rectangle around the part of
    the clock that changes every minute (the visible part of the minute
    digit; a little background is fine, so a clock that moves a bit stays
    inside). Keep people and moving cables out. Right-drag zooms.
 3. Press "Read region". The region of every photo is read once (a
    progress window shows; Cancel keeps what was read). It is cached, so
    this is needed only once; ~8 minutes for 4000 photos on a USB disk
    (reading the files is the slow part).
 4. Look at the "Change timeline" tab: peaks above the red threshold line
    are detected changes. Green = explained by the model, red = not.
 5. Look at the status badges: inliers (e.g. 110/140), width (how well
    the times are known, e.g. 0.2 s), minute (decided or not).
 6. Decide the minute: select a photo where the digits are readable, type
    the minute it shows (e.g. 22:10) in "Clock time", press Add. Or
    connect t_ref.
 7. Press Apply. Only then do the outputs change.


3. THE IDEAS IN PLAIN WORDS
---------------------------
3.1 A change is a time window
    If the ROI changed between photo k-1 and photo k, a minute boundary
    (a multiple of P) happened between their times: t(k-1) < m*P <= t(k).
    That is a 2 s window, not a time -- but there are dozens of them.

3.2 One straight line through all the windows
    t(i) = t0 + T*i (T = the real interval, e.g. 2.0013 s). Every change
    is a strip the line must pass through. A slightly wrong T makes the
    line leave the strips at one end of the test, so many strips together
    pin down t0 and T very precisely (often to 0.1 s), although each strip
    is 2 s wide.

3.3 Robust against missed and false changes
    The scan tries all (phase, T) pairs and keeps the one that explains
    the MOST changes. A missed change costs nothing (there is simply no
    strip there). A false change (a person walking past) just stays
    unexplained and is ignored. A disturbance of ONE photo is already
    suppressed by the step detector (median of w photos before vs. after).

3.4 Hard limits
    All lines that pass through every strip form a small polygon in the
    (t0, T) plane (tab "Feasible region"). Its centre is the estimate, its
    extremes give t_lo / t_hi of every photo.

3.5 Only modulo P
    The changes say WHERE inside a minute each photo is, not WHICH
    minute. Section 6.


4. READING THE PLOTS
--------------------
Mouse in every tab: click = select (the photo boxes below show the photos
behind the point), drag = pan, wheel = zoom (ctrl = horizontal only,
shift = vertical only), double-click = show everything.

Change timeline
  x = photo index, y = change d(i) between photo i-1 and i (bars).
  red line          the threshold
  green triangle    a detected change explained by the model (inlier)
  red x             a detected change NOT explained (false change, or a
                    real one that does not fit -- check its photos)
  grey circle       a change you marked as false
  What to look for: one clear peak every ~P/T photos (30 photos for a
  clock and 2 s). Peaks much more often: the ROI catches something else.

Scan S(phase, T)
  x = phase (seconds within the period of photo 0), y = T (s),
  colour = how many changes that (phase, T) explains. One bright spot =
  well determined. Several equally bright spots or a bright diagonal
  band = ambiguous (too few changes, or T is almost P / whole number).

Feasible region
  The polygon of all lines (t0, T) that pass through every strip
  (t0 = time at the middle change). Small = well determined. The dot is
  the estimate. Only for one piece (a straight line).

Residuals
  One bar per explained change k: from t(k-1) to t(k), minus the minute
  boundary of that change. Every bar must cross 0 (the boundary happened
  between the two photos). Bars spread evenly around 0 = good. Bars that
  drift away from 0 in an arc = the interval was not constant (drift):
  use pieces > 1.

Minute
  t_ref - t for every photo (when t_ref is connected) and anchor
  residuals (diamonds). Dashed lines = +-P/2. All points between them =
  the minute is decided consistently; a jump of P = the reference or an
  anchor is wrong there.

Photo boxes
  The ROI of the selected photo i and of photo i-1 (enlarged), and the
  status of the change at i. "Full photo" shows the whole photo with the
  ROI drawn in.


5. PARAMETERS
-------------
Period P (s)         the ROI changes every P seconds (60 for a minute).
Interval T (s)       nominal photo interval; the scan searches T +- range.
T +- (s)             how far the real interval may be from it (0.02).
Blur (px)            smooth the crop before comparing (noise, JPEG).
Normalize            remove brightness / contrast of each crop first
                     (lights switching, exposure changes).
Step window w        compare the median of w photos before with the
                     median of w after; w = 1 = plain neighbour difference.
                     w = 3 ignores one-photo disturbances. Must be well
                     below P / T.
Threshold            0 = automatic: median + k * MAD of d.
k (auto)             the factor of the automatic threshold.
Min gap (x P/T)      two detections are at least this fraction of a
                     period apart (0.5 = 15 photos for a clock and 2 s).
eps (s)              extra tolerance of every strip (camera jitter).
Pieces               1 = one straight line; 2..n = a continuous line of
                     n pieces (the interval may drift slowly).


6. WHICH MINUTE? (ANCHORS AND t_ref)
------------------------------------
Without help the first photo is put between 0 and P seconds. To get the
clock's real minute:
  * Anchor: select a photo, type what the clock shows in it, press Add.
      22:59      the photo shows minute 22:59: its time is put inside
                 [22:59:00, 23:00:00). The digits only need to be readable
                 in ONE photo (zoom with "Full photo").
      22:59:30   a time (e.g. from another source): the photo is put
                 nearest to it; it must be right within +-P/2.
    One anchor is enough per segment; more anchors are checked against
    each other (Minute tab). Times are seconds of the clock's day.
  * t_ref (input pin): a rough time of every photo in seconds, e.g. EXIF
    times (DJI clocks are right within seconds). The median difference
    picks the minute. The Minute tab shows t_ref - t: the camera clock's
    offset from the clock in the picture.
Anchors win over t_ref.


7. MANUAL CORRECTIONS
---------------------
Select a photo (click a plot), then
  Mark false   the change at this photo is not a real change.
  Add change   the ROI changed here but the detector missed it.
Both are saved with the project. Usually unnecessary: the scan ignores
false changes and missed changes cost nothing.


8. SPEED SWITCHES
-----------------
Read region      manual, background job, cached (.npz in
                 <project folder>/.impronode_cache); JPEGs are never
                 decoded again unless the ROI or the files change.
Decode size      1/1, 1/2, 1/4, 1/8: JPEG decoding at reduced size is much
                 faster; 1/4 is enough for a clock digit.
Live preview     on: every change of a setting recomputes the preview
                 (fast, < 0.1 s, once the crops are read).
                 off: press "Update preview".
Plot every n     draw only every n-th photo in the timeline (all photos
                 are still used).


9. OUTPUTS
----------
t        (N,)  time of every photo (s): clock time if the minute is
               decided (seconds of the clock's day for an anchor typed as
               HH:MM), else in [0, P) for the first photo.
t_lo, t_hi     hard limits of t (the true time is between them, if the
               detected changes are right).
signal   (N,)  the change signal d(i).
changes  (K,)  photo indices of the explained changes.


10. TROUBLESHOOTING
-------------------
* Few or no peaks: ROI misses the digit, or the clock moved (bumped);
  check the photo boxes.
* Peaks every photo: the ROI includes something moving (cable, person);
  make it smaller, increase w.
* Scan has no clear spot: too few changes (short sequence), or T is too
  close to P / whole number; widen T +-, check missed shots (connect
  "slot" from Photo Timestamp Refine).
* Residual bars do not cross 0 in a smooth arc: drift; use pieces 2..4.
* Missed shots (the camera skipped a photo) or a restart (a gap of
  minutes): connect the "slot" and "seg_id" outputs of Photo Timestamp
  Refine to "slot" and "seg_id". Photo i is then at slot x(i), not i, and
  each segment gets its own phase (same interval T); a segment with fewer
  than 2 explained changes continues the main segment over the slot gap.
* The clock moves in the photos (it stands on a part that moves with
  the load): first try a bigger ROI. If that fails, add a track box (a
  part of the clock that does not change every minute): the ROI then
  follows it. On 0924 DJI1 the plain ROI worked better, because a rod in
  front of the clock stays still while the clock moves behind it.
"""


class _FigCanvas(FigureCanvasTkAgg):
    """FigureCanvasTkAgg drawn 1:1 in the widget's pixels. On a Windows screen
    scaled to 125 %, matplotlib 3.10 enlarges the figure by the scaling
    although Tk already works in physical pixels, so the bottom and right of
    every plot were cut off."""

    def _update_device_pixel_ratio(self, event=None):
        pass


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _cache_dir() -> Path | None:
    p = get_project_file_path()
    if p is None:
        d = get_project_directory()
        return None if d is None else Path(d) / CACHE_DIRNAME
    return p.parent / CACHE_DIRNAME


class PeriodicRoiSyncNode(BaseNode):
    """Photo times from an ROI that changes every P seconds (e.g. a clock's minute digit)."""

    NODE_TYPE = "periodic_roi_sync"
    DISPLAY_NAME = "Periodic ROI Sync"
    CATEGORY = "process"
    SEARCH_KEYWORDS = ("clock", "minute", "time sync", "synchronization", "roi", "period", "occluded clock",
                       "time-lapse", "capture time", "clock pattern")
    HELP_TEXT = _HELP_TEXT

    NODE_WIDTH = 170
    NODE_HEIGHT = 100

    TABS = ("Change timeline", "Scan", "Feasible region", "Residuals", "Minute")
    _TAB_HOWTO = {
        "Change timeline": "Bars = change of the ROI between photo i-1 and i; red line = threshold; "
                           "green = explained change, red x = not explained.",
        "Scan": "Colour = number of changes a (phase, T) explains; one bright spot = well determined.",
        "Feasible region": "All lines through every strip; small polygon = times well known; dot = estimate.",
        "Residuals": "Each bar = photos k-1..k minus their minute boundary; every bar must cross 0; "
                     "an arc = drift (use pieces > 1).",
        "Minute": "t_ref - t (dots) and anchors (diamonds); all within the dashed +-P/2 = minute decided.",
    }

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._applied: dict = self._default_state()
        self._trial: dict = self._copy_state(self._applied)
        self._files_from_pin: list[str] | None = None
        self._slot: np.ndarray | None = None
        self._t_ref: np.ndarray | None = None
        self._seg: np.ndarray | None = None
        # crops of the region read (one set, for the trial state after Read region)
        self._crops: np.ndarray | None = None
        self._ok: np.ndarray | None = None
        self._done: np.ndarray | None = None
        self._crop_key: dict | None = None
        self._sig_cache: dict = {}
        self._result: eng.SyncResult | None = None       # applied
        self._preview: eng.SyncResult | None = None      # trial
        self._preview_error = ""
        self._preview_ms = 0.0
        self._selected: int | None = None
        self._last_outputs: dict = {}
        self._job_running = False
        # inspector widgets
        self._status_item: int | None = None
        self._vars: dict = {}
        self._fig = None
        self._ax = None
        self._cbar = None
        self._mpl: FigureCanvasTkAgg | None = None
        self._tabs: ttk.Notebook | None = None
        self._tab_frames: dict = {}
        self._howto_var: tk.StringVar | None = None
        self._pan: dict = {"active": False}
        self._extent = None
        self._box_labels: list = []
        self._box_images: list = []
        self._anchor_list: tk.Listbox | None = None
        self._edit_list: tk.Listbox | None = None
        self._full_win = None

    @staticmethod
    def _default_state() -> dict:
        return {"params": eng.SyncParams().to_dict(), "edits": eng.Edits().to_dict(),
                "folder": "", "pattern": _DEFAULT_PATTERN, "roi": [0, 0, 0, 0], "track": [0, 0, 0, 0],
                "margin": 150.0, "reduce": 4, "region": [0, 0, 0, 0]}

    @staticmethod
    def _copy_state(s: dict) -> dict:
        return {"params": dict(s["params"]), "edits": eng.Edits.from_dict(s["edits"]).to_dict(),
                "folder": s.get("folder", ""), "pattern": s.get("pattern", _DEFAULT_PATTERN),
                "roi": [float(v) for v in s.get("roi", [0, 0, 0, 0])],
                "track": [float(v) for v in s.get("track", [0, 0, 0, 0])],
                "margin": float(s.get("margin", 150.0)), "reduce": int(s.get("reduce", 4)),
                "region": [float(v) for v in s.get("region", [0, 0, 0, 0])]}

    # ══ Pins ════════════════════════════════════════════════════════

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[
                PinDef("files", PinType.STRING, "files", optional=True),
                PinDef("slot", PinType.ARRAY, "slot", optional=True),
                PinDef("seg_id", PinType.ARRAY, "seg_id", optional=True),
                PinDef("t_ref", PinType.ARRAY, "t_ref", optional=True),
            ],
            outputs=[
                PinDef("t", PinType.ARRAY, "t", dtype="float64"),
                PinDef("t_lo", PinType.ARRAY, "t_lo", dtype="float64"),
                PinDef("t_hi", PinType.ARRAY, "t_hi", dtype="float64"),
                PinDef("signal", PinType.ARRAY, "signal", dtype="float64"),
                PinDef("changes", PinType.ARRAY, "changes"),
            ],
        )

    # ══ Files ═══════════════════════════════════════════════════════

    @staticmethod
    def _normalize_files(value) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value if str(v).strip()]
        if isinstance(value, np.ndarray):
            return [str(v) for v in value.ravel().tolist()]
        text = str(value).strip()
        return [p.strip() for p in re.split(r"[\r\n;]+", text) if p.strip()] or None

    @staticmethod
    def _resolve_folder(folder: str) -> str:
        if not folder:
            return ""
        p = Path(folder).expanduser()
        if not p.is_absolute():
            base = get_project_directory()
            if base is not None:
                p = Path(base) / p
        return str(p)

    def _folder_files(self, folder: str, pattern: str) -> list[str]:
        folder = self._resolve_folder(folder)
        if not folder or not os.path.isdir(folder):
            return []
        pats = [x.strip().lower() for x in (pattern or _DEFAULT_PATTERN).split(";") if x.strip()]
        names = [n for n in os.listdir(folder)
                 if any(fnmatch.fnmatch(n.lower(), pt) for pt in pats) and os.path.isfile(os.path.join(folder, n))]
        names.sort(key=_natural_key)
        return [os.path.join(folder, n) for n in names]

    def _file_list(self, state: dict) -> list[str]:
        files = self._files_from_pin
        if files is None:
            files = self._folder_files(state.get("folder", ""), state.get("pattern", ""))
        out: list[str] = []
        for f in files:
            if os.path.isdir(f):
                out.extend(self._folder_files(f, state.get("pattern", "")))
            else:
                out.append(f)
        return out

    # ══ Crops (cache) ═══════════════════════════════════════════════

    @staticmethod
    def _roi_valid(roi) -> bool:
        return eng.rect_valid(roi)

    @staticmethod
    def _inside(inner, outer) -> bool:
        i, o = eng.norm_rect(inner), eng.norm_rect(outer)
        return i[0] >= o[0] - 0.5 and i[1] >= o[1] - 0.5 and i[2] <= o[2] + 0.5 and i[3] <= o[3] + 0.5

    def _cache_path(self, key: dict) -> str | None:
        d = _cache_dir()
        if d is None:
            return None
        stem = get_project_file_path().stem if get_project_file_path() is not None else "project"
        h = hashlib.sha1(repr(sorted(key.items())).encode("utf-8")).hexdigest()[:10]
        return str(d / f"{stem}__{self.node_id}__region_{h}.npz")

    def _region_ok(self, state: dict) -> bool:
        """The region read for this state still contains its ROI and track box
        (so ROI / track box can be changed inside it without reading again)."""
        reg = state.get("region") or [0, 0, 0, 0]
        if not eng.rect_valid(reg) or not self._roi_valid(state["roi"]):
            return False
        if not self._inside(state["roi"], reg):
            return False
        return not eng.rect_valid(state.get("track")) or self._inside(state["track"], reg)

    def _crops_for(self, state: dict, files: list[str], load: bool = True) -> bool:
        """True when complete crops of state's region for these files are in
        memory (loading them from the cache file when allowed)."""
        if not files or not self._region_ok(state):
            return False
        key = eng.crop_cache_key(files, state["region"], state["reduce"])
        if self._crop_key == key and self._done is not None and self._done.all():
            return True
        if not load:
            return False
        got = eng.load_crops(self._cache_path(key) or "", key)
        if got is None:
            return False
        self._crops, self._ok, self._done = got
        self._crop_key = key
        self._sig_cache = {}
        return bool(self._done.all())

    def _roi_stack(self, state: dict, p: eng.SyncParams):
        """(ROI crops (N, h, w), ok (N,), track score (N,) or None), cached."""
        reg, red = state["region"], int(state["reduce"])
        track = state.get("track")
        k = ("roi", repr(sorted(self._crop_key.items())), tuple(state["roi"]),
             tuple(track) if eng.rect_valid(track) else None, round(p.min_track_score, 4))
        hit = self._sig_cache.get(k)
        if hit is not None:
            return hit
        ok = np.asarray(self._ok, bool)
        shifts, score = None, None
        if eng.rect_valid(track):
            tr_r = eng.rect_in_region(track, reg, red)
            shifts, score = eng.track_shifts(self._crops, ok, tr_r, ref=-1)
            ok = ok & (score >= p.min_track_score)
        stack, ok2 = eng.cut_roi(self._crops, ok, eng.rect_in_region(state["roi"], reg, red), shifts)
        out = (stack, ok2, score)
        self._sig_cache = {kk: v for kk, v in self._sig_cache.items() if kk[0] != "roi"}
        self._sig_cache[k] = out
        return out

    def _signals(self, state: dict, p: eng.SyncParams):
        stack, ok, _score = self._roi_stack(state, p)
        k = ("sig", id(stack), round(p.blur, 4), bool(p.normalize), int(p.step_window))
        hit = self._sig_cache.get(k)
        if hit is None:
            hit = eng.change_signals(stack, ok, p.blur, p.normalize, p.step_window)
            self._sig_cache = {kk: v for kk, v in self._sig_cache.items() if kk[0] != "sig"}
            self._sig_cache[k] = hit
        return hit[0], hit[1], ok

    def _solve(self, state: dict, files: list[str]) -> eng.SyncResult:
        p = eng.SyncParams.from_dict(state["params"])
        d_step, d_pair, ok = self._signals(state, p)
        n = len(files)
        slot = self._slot if self._slot is not None and len(self._slot) == n else None
        seg = self._seg if self._seg is not None and len(self._seg) == n else None
        t_ref = self._t_ref if self._t_ref is not None and len(self._t_ref) == n else None
        r = eng.solve(d_step, p, slot, eng.Edits.from_dict(state["edits"]), t_ref, seg, d_pair, ok)
        for name, v in (("t_ref", self._t_ref), ("slot", self._slot), ("seg_id", self._seg)):
            if v is not None and len(v) != n:
                r.notes.append(f"{name} has {len(v)} values for {n} photos: ignored")
        return r

    # ══ Compute ═════════════════════════════════════════════════════

    @staticmethod
    def _as_vector(v) -> np.ndarray | None:
        if v is None:
            return None
        try:
            a = np.asarray(v, float).ravel()
        except (TypeError, ValueError):
            return None
        return a if a.size else None

    def compute(self, inputs: dict) -> dict:
        self._files_from_pin = self._normalize_files(inputs.get("files"))
        self._slot = self._as_vector(inputs.get("slot"))
        self._seg = self._as_vector(inputs.get("seg_id"))
        self._t_ref = self._as_vector(inputs.get("t_ref"))
        if self._job_running:
            return dict(self._last_outputs)
        files = self._file_list(self._applied)
        self._result = None
        if not files:
            self._set_status("no photos")
        elif not self._roi_valid(self._applied["roi"]):
            self._set_status("no ROI\n(open the inspector)")
        elif not self._crops_for(self._applied, files):
            self._set_status("region not read\n(inspector: Read region)")
        else:
            try:
                self._result = self._solve(self._applied, files)
                self._set_status(self._status_text(self._result))
            except Exception as exc:          # keep the graph alive; report on the node
                self._set_status(f"error: {exc}")
        if self.is_inspector_open():
            self._refresh_preview()
        if self._result is None:
            self._last_outputs = {}
            return {}
        r = self._result
        self._last_outputs = {"t": r.t, "t_lo": r.t_lo, "t_hi": r.t_hi, "signal": r.d,
                              "changes": r.detected[r.inlier].astype(np.int64)}
        return dict(self._last_outputs)

    @staticmethod
    def _status_text(r: eng.SyncResult) -> str:
        return (f"inliers {int(r.inlier.sum())}/{len(r.detected)}\nT {r.T:.5f} s, width {r.width:.2f} s\n"
                f"minute: {r.minute_text()}")

    # ══ Serialization ═══════════════════════════════════════════════

    def get_params(self) -> dict:
        return self._copy_state(self._applied)

    def set_params(self, params: dict) -> None:
        s = self._default_state()
        params = params or {}
        s["params"] = eng.SyncParams.from_dict(params.get("params")).to_dict()
        s["edits"] = eng.Edits.from_dict(params.get("edits")).to_dict()
        s["folder"] = str(params.get("folder", "") or "")
        s["pattern"] = str(params.get("pattern", _DEFAULT_PATTERN) or _DEFAULT_PATTERN)
        roi = params.get("roi") or [0, 0, 0, 0]
        s["roi"] = [float(v) for v in list(roi)[:4]] if len(roi) >= 4 else [0, 0, 0, 0]
        s["reduce"] = int(params.get("reduce", 4) or 4)
        for key in ("track", "region"):
            v = params.get(key) or [0, 0, 0, 0]
            s[key] = [float(x) for x in list(v)[:4]] if len(v) >= 4 else [0, 0, 0, 0]
        s["margin"] = float(params.get("margin", 150.0) or 0.0)
        self._applied = s
        self._trial = self._copy_state(s)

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
            x + w / 2, y + h - 24, text="not computed", fill="#555555", font=("Arial", 7),
            justify="center", tags=(self.node_id,))
        self._canvas_items.append(self._status_item)

    def on_resize(self, old_width, old_height, new_width, new_height) -> None:
        if self._status_item is not None:
            self.canvas.coords(self._status_item, self.x + new_width / 2, self.y + new_height - 24)

    def _set_status(self, text: str) -> None:
        if self._status_item is not None:
            try:
                self.canvas.itemconfig(self._status_item, text=text)
            except tk.TclError:
                pass

    def _dlg_parent(self):
        return self._inspector_win if self.is_inspector_open() else self.canvas.winfo_toplevel()

    # ══ Inspector: layout ═══════════════════════════════════════════

    def build_inspector(self, parent: tk.Frame) -> None:
        win = self._inspector_win
        if win is not None:
            win.geometry("1320x860")
            for seq in ("<Control-h>", "<Control-H>"):
                win.bind(seq, lambda _e: self._open_help())
        self._trial = self._copy_state(self._applied)
        panes = tk.PanedWindow(parent, orient=tk.HORIZONTAL, sashwidth=6, sashrelief=tk.RAISED, showhandle=True)
        panes.pack(fill="both", expand=True)
        left = tk.Frame(panes, bg="#f7f7f7")
        right = tk.Frame(panes, bg="#ffffff")
        panes.add(left, width=400, minsize=300)
        panes.add(right, minsize=460)
        inner = self._make_scrollable(left)

        top = tk.Frame(inner)
        top.pack(fill="x", padx=6, pady=(6, 0))
        hb = tk.Button(top, text="Help (Ctrl+H)", command=self._open_help)
        hb.pack(side="left")
        qb = tk.Button(top, text="Quick start", command=lambda: self._open_help("2. QUICK START"))
        qb.pack(side="left", padx=(4, 0))
        add_tooltip(hb, "Open the full explanation: what the node does, the ideas in plain words, how to "
                        "read every plot, all parameters, outputs and troubleshooting.")
        add_tooltip(qb, "Open the help at the step-by-step quick start.")

        self._build_badges(inner)
        self._build_source(inner)
        self._build_roi(inner)
        self._build_detect(inner)
        self._build_model(inner)
        self._build_minute(inner)
        self._build_edits(inner)
        self._build_switches(inner)
        self._build_apply(inner)

        rp = tk.PanedWindow(right, orient=tk.VERTICAL, sashwidth=6, sashrelief=tk.RAISED, showhandle=True)
        rp.pack(fill="both", expand=True)
        pf = tk.LabelFrame(rp, text="Plots  (click = select photo, drag = pan, wheel = zoom, ctrl = X, "
                                    "shift = Y, double-click = reset)", font=("Arial", 9), padx=4, pady=4)
        rp.add(pf, minsize=300, stretch="always")
        self._build_plots(pf)
        bf = tk.LabelFrame(rp, text="Photo boxes  (selected photo i and photo i-1)", font=("Arial", 9),
                           padx=4, pady=4)
        rp.add(bf, minsize=170)
        self._build_boxes(bf)
        add_tooltips_by_text(inner, self._SECTION_TIPS, with_inputs=False)
        add_tooltips_by_text(inner, self._LABEL_TIPS, with_inputs=True)
        self._load_trial_crops()
        self._refresh_preview()

    _SECTION_TIPS = {
        "Photos": "Which photos: connect 'files' (e.g. from Image Sequence) or choose a folder here. "
                  "Photos are sorted by name.",
        "ROI and region": "ROI = the part that changes once per period (e.g. the visible part of a clock's minute "
               "digit), in pixels of the full photo as shown (EXIF rotation applied). Track box (optional) = a "
               "part of the clock that does not change, when the clock moves. Read region reads ROI + track box + "
               "margin from "
               "every photo once (background job) and caches it.",
        "Change detection": "How a change of the ROI between two photos is measured and detected. "
                            "Previewed at once.",
        "Period model": "The period of the ROI, the photo interval, and the time model. Previewed at once.",
        "Which minute": "Changes fix the time only within a period. An anchor (clock time of one photo) or "
                        "the t_ref pin decides which period (minute).",
        "Manual corrections": "Overrule the detector for the selected photo. Saved with the project.",
        "Speed": "Switches that keep the inspector fast.",
    }
    _LABEL_TIPS = {
        "Folder:": "Photo folder (used when the files pin is not connected).",
        "Pattern:": "Which files are photos, e.g. *.jpg;*.jpeg (separate with ';').",
        "ROI x0 y0 x1 y1:": "The ROI: left, top, right, bottom in pixels of the full photo as shown (EXIF "
                            "rotation applied). Easiest with 'Pick ROI ...'.",
        "Track x0 y0 x1 y1:": "Optional track box (0 0 0 0 = no tracking): a part of the clock that does not "
                              "change every minute; the ROI moves with it when the clock moves.",
        "Margin (px):": "How far (full-photo pixels) the clock may move: the region read is the ROI and track "
                        "box plus this margin on every side. Only used with a track box. Default 150.",
        "Blur (px):": "Gaussian blur (sigma, in crop pixels) before comparing crops; removes noise. "
                      "Default 1. Larger = less sensitive to noise and to small changes.",
        "Step window w:": "Median of w photos before vs. w after each boundary. 1 = plain neighbour "
                          "difference; 3 (default) ignores disturbances lasting 1 photo; larger = ignores "
                          "longer ones but must stay well below P/T.",
        "Threshold:": "Detection threshold for d. 0 (default) = automatic: median + k * MAD.",
        "k (auto):": "Factor of the automatic threshold (default 8). Smaller = more detections "
                     "(and more false ones).",
        "Min gap (x P/T):": "Two detections are at least this fraction of a period apart (default 0.5).",
        "Min track match:": "With a track box: photos whose track box matches the reference worse than this "
                            "(normalized correlation, 1 = identical) are not used, e.g. when someone stands in "
                            "front of the clock. Default 0.5.",
        "Period P (s):": "The ROI changes every P seconds. 60 = minute digit of a clock.",
        "Interval T (s):": "Nominal interval between photos (s). Default 2.",
        "T +- (s):": "The real interval is searched in T +- this (s). Default 0.02. Larger = slower scan.",
        "eps (s):": "Tolerance of every change window, seconds: an LCD needs ~0.1-0.3 s to switch, so a photo "
                    "taken just after the minute may still show the old digit. Default 0.25. Larger = more changes "
                    "fit, wider limits.",
        "Pieces:": "1 = one straight line t = t0 + T*i (default). 2..n = a continuous line of n pieces, "
                   "for an interval that drifts slowly.",
        "Clock time:": "What the clock shows in the selected photo. HH:MM = that minute (the photo's time is "
                       "put inside it); HH:MM:SS = a time, the photo is put nearest to it (must be right within "
                       "+-P/2).",
        "Plot every n:": "Draw only every n-th photo in the change timeline (all photos are still used). "
                         "Default 1.",
    }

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

    @staticmethod
    def _row(parent, label: str, width: int = 16) -> tk.Frame:
        row = tk.Frame(parent)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=label, width=width, anchor="w", font=("Arial", 9)).pack(side="left")
        return row

    def _frame(self, parent, text: str) -> tk.LabelFrame:
        f = tk.LabelFrame(parent, text=text, font=("Arial", 9), padx=6, pady=4)
        f.pack(fill="x", padx=6, pady=(6, 0))
        return f

    def _entry(self, parent, key: str, value, width: int = 9, on_change=None) -> tk.Entry:
        var = tk.StringVar(value=str(value))
        self._vars[key] = var
        e = tk.Entry(parent, textvariable=var, width=width)
        e.pack(side="left", padx=(0, 4))
        cb = on_change or self._on_params_changed
        e.bind("<Return>", lambda _e: cb())
        e.bind("<FocusOut>", lambda _e: cb())
        return e

    # -- badges -----------------------------------------------------------------

    def _build_badges(self, parent) -> None:
        f = tk.Frame(parent)
        f.pack(fill="x", padx=6, pady=(6, 0))
        self._vars["badges"] = tk.StringVar(value="")
        lab = tk.Label(f, textvariable=self._vars["badges"], font=("Consolas", 9, "bold"), fg="#1f4e8c",
                       justify="left", anchor="w")
        lab.pack(fill="x")
        add_tooltip(lab, "Status of the preview at a glance: inliers = changes explained / detected; "
                         "width = largest t_hi - t_lo (how well the times are known); minute = whether the "
                         "whole period is decided (anchor / t_ref) or not; time = last compute time.",
                    name=f"{self.NODE_TYPE}__badges_label")

    # -- photos -----------------------------------------------------------------

    def _build_source(self, parent) -> None:
        f = self._frame(parent, "Photos")
        row = self._row(f, "Folder:", 8)
        e = self._entry(row, "folder", self._trial["folder"], 28, self._on_source_changed)
        e.pack_configure(fill="x", expand=True)
        b = tk.Button(row, text="...", width=3, command=self._browse_folder)
        b.pack(side="left")
        add_tooltip(b, "Choose the photo folder.")
        row = self._row(f, "Pattern:", 8)
        self._entry(row, "pattern", self._trial["pattern"], 16, self._on_source_changed)
        self._vars["source_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["source_info"], font=("Arial", 8), fg="#555555", justify="left",
                 anchor="w", wraplength=340).pack(fill="x")

    def _browse_folder(self) -> None:
        d = self.ask_directory(parent=self._inspector_win, title="Photo folder")
        if d:
            self._vars["folder"].set(d)
            self._on_source_changed()

    def _on_source_changed(self) -> None:
        self._trial["folder"] = self._vars["folder"].get().strip()
        self._trial["pattern"] = self._vars["pattern"].get().strip() or _DEFAULT_PATTERN
        self._load_trial_crops()
        self._refresh_preview()

    # -- ROI --------------------------------------------------------------------

    _RECT_KEYS = {"roi": ("roi_x0", "roi_y0", "roi_x1", "roi_y1"),
                  "track": ("tr_x0", "tr_y0", "tr_x1", "tr_y1")}

    def _build_roi(self, parent) -> None:
        f = self._frame(parent, "ROI and region")
        roi, tr = self._trial["roi"], self._trial["track"]
        row = self._row(f, "ROI x0 y0 x1 y1:", 15)
        for k, v in zip(self._RECT_KEYS["roi"], roi):
            self._entry(row, k, int(v), 6, self._on_roi_changed)
        row = self._row(f, "Track x0 y0 x1 y1:", 15)
        for k, v in zip(self._RECT_KEYS["track"], tr):
            self._entry(row, k, int(v), 6, self._on_roi_changed)
        row = self._row(f, "Margin (px):", 15)
        self._entry(row, "margin", int(self._trial["margin"]), 6, self._on_roi_changed)
        tk.Label(row, text="Decode:", font=("Arial", 9)).pack(side="left", padx=(6, 2))
        self._vars["reduce"] = tk.StringVar(value=f"1/{self._trial['reduce']}")
        cb = ttk.Combobox(row, textvariable=self._vars["reduce"], values=["1/1", "1/2", "1/4", "1/8"],
                          width=5, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._on_roi_changed())
        add_tooltip(cb, "JPEG decoded at 1/1 .. 1/8 size when reading the region. 1/4 (default) is enough for a "
                        "clock digit; the time is mostly spent reading the files, so 1/8 gains little.")
        row = tk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        pb = tk.Button(row, text="Pick ROI ...", command=lambda: self._pick_rect("roi"))
        pb.pack(side="left")
        tb = tk.Button(row, text="Pick track box ...", command=lambda: self._pick_rect("track"))
        tb.pack(side="left", padx=(4, 0))
        nb = tk.Button(row, text="No tracking", command=self._no_track)
        nb.pack(side="left", padx=(4, 0))
        row2 = tk.Frame(f)
        row2.pack(fill="x", pady=(4, 0))
        rb = tk.Button(row2, text="Read region", font=("Arial", 9, "bold"), command=self._read_roi)
        rb.pack(side="left")
        add_tooltip(pb, "Open the selected photo (or the first one) and drag a rectangle around the part that "
                        "changes once per period, e.g. the visible part of the minute digit. Keep moving things "
                        "(people, cables) out of it.")
        add_tooltip(tb, "Only if the clock moves in the photos (e.g. it stands on a part that moves with the "
                        "load): drag a rectangle around a part of the clock that does NOT change every minute "
                        "(its frame, the hour digits). The ROI then moves with it. Usually not needed: a "
                        "generous ROI without tracking worked better on 0924 DJI1.")
        add_tooltip(nb, "Switch tracking off (track box = 0 0 0 0).")
        add_tooltip(rb, "Read the region (ROI + track box + margin) of every photo once: background job with "
                        "progress and Cancel (Cancel keeps what was read; press again to continue). Cached in "
                        "<project folder>/.impronode_cache. The ROI and track box can then be changed inside the "
                        "region without reading again.")
        self._vars["roi_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["roi_info"], font=("Arial", 8), fg="#555555", justify="left",
                 anchor="w", wraplength=340).pack(fill="x")

    def _rect_from_vars(self, which: str):
        try:
            v = [float(self._vars[k].get()) for k in self._RECT_KEYS[which]]
        except (ValueError, KeyError):
            return None
        return eng.norm_rect(v) if eng.rect_valid(v) else [0.0, 0.0, 0.0, 0.0]

    def _on_roi_changed(self) -> None:
        roi, tr = self._rect_from_vars("roi"), self._rect_from_vars("track")
        if roi is None or tr is None:
            return
        try:
            margin = max(0.0, float(self._vars["margin"].get()))
        except ValueError:
            margin = self._trial["margin"]
        red = int(self._vars["reduce"].get().split("/")[-1])
        new = (roi, tr, margin, red)
        if new == (self._trial["roi"], self._trial["track"], self._trial["margin"], self._trial["reduce"]):
            return
        if red != self._trial["reduce"]:
            self._trial["region"] = [0, 0, 0, 0]         # another decode size: read again
        self._trial["roi"], self._trial["track"], self._trial["margin"], self._trial["reduce"] = new
        self._load_trial_crops()
        self._refresh_preview()

    def _set_rect_vars(self, which: str, rect) -> None:
        for k, v in zip(self._RECT_KEYS[which], rect):
            self._vars[k].set(str(int(round(v))))

    def _no_track(self) -> None:
        self._set_rect_vars("track", [0, 0, 0, 0])
        self._on_roi_changed()

    def _load_trial_crops(self) -> None:
        files = self._file_list(self._trial)
        self._crops_for(self._trial, files)

    def _read_roi(self) -> None:
        files = self._file_list(self._trial)
        if not files:
            self._warn("No photos: connect 'files' or choose a folder.")
            return
        if not self._roi_valid(self._trial["roi"]):
            self._warn("Choose the ROI first (Pick ROI ...).")
            return
        if not self._region_ok(self._trial):
            self._trial["region"] = eng.read_region(self._trial["roi"], self._trial["track"], self._trial["margin"])
        state = self._copy_state(self._trial)
        region = state["region"]
        key = eng.crop_cache_key(files, region, state["reduce"])
        if self._crop_key != key:
            got = eng.load_crops(self._cache_path(key) or "", key)
            if got is not None:
                self._crops, self._ok, self._done = got
            else:
                self._crops = self._ok = self._done = None
            self._crop_key = key
            self._sig_cache = {}
        if self._done is not None and self._done.all():
            self._refresh_preview()
            return
        path = self._cache_path(key)
        if self._crops is None:
            x0, y0, x1, y1 = eng.rect_in_reduced(region, state["reduce"])
            self._crops = np.zeros((len(files), y1 - y0, x1 - x0), np.uint8)
            self._done = np.zeros(len(files), bool)
            self._ok = np.zeros(len(files), bool)
        crops, done = self._crops, self._done

        def work(job):
            def prog(dn, total, text):
                job.step(dn, total, text, text.split("(")[-1].rstrip(")") if "(" in text else None)
            try:
                return eng.read_crops(files, region, state["reduce"], progress=prog, done=done, crops=crops)
            finally:
                if path:
                    try:
                        eng.save_crops(path, crops, crops.reshape(len(crops), -1).max(1) > 0, done, key)
                    except OSError:
                        pass

        def on_done(res):
            self._crops, self._ok, self._done = res
            self._sig_cache = {}

        def on_finally():
            self._job_running = False
            if self._crop_key == key and self._ok is not None and not self._done.all():
                self._ok = self._done & (self._crops.reshape(len(self._crops), -1).max(1) > 0)
            self._refresh_preview()

        self._job_running = True
        run_job(self, "Periodic ROI Sync - reading the region", work, on_done, on_finally=on_finally)

    # -- ROI / track picker ---------------------------------------------------------

    def _photo_index_for_view(self) -> int:
        return 0 if self._selected is None else int(self._selected)

    def _pick_rect(self, which: str) -> None:
        files = self._file_list(self._trial)
        if not files:
            self._warn("No photos: connect 'files' or choose a folder.")
            return
        k = min(self._photo_index_for_view(), len(files) - 1)
        self._show_full(files[k], pick=which)

    def _show_full(self, path: str, pick: str | None = None) -> None:
        from PIL import Image, ImageTk
        buf = np.fromfile(path, np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_REDUCED_COLOR_4) if buf.size else None
        if img is None:
            self._warn(f"Cannot read {path}")
            return
        full_w, full_h = img.shape[1] * 4, img.shape[0] * 4
        win = tk.Toplevel(self._inspector_win)
        what = {"roi": "the ROI", "track": "the track box"}.get(pick or "", "")
        win.title((f"Pick {what} - " if pick else "") + os.path.basename(path))
        sw, sh = win.winfo_screenwidth() - 120, win.winfo_screenheight() - 220
        st = {"zoom": None, "x0": None, "rect": None, "sel": None}
        hint = ("Drag a rectangle around " + ("the part that changes once per period (minute digit)."
                                              if pick == "roi" else "a part of the clock that does not change "
                                              "every minute (frame, hour digits).")
                + "  Right-drag = zoom into a part first; right-click = whole photo; OK = use it.") if pick else \
            ("Red = ROI, " + ("blue = track box, " if eng.rect_valid(self._trial["track"]) else
                              "no track box (No tracking), ") +
             "grey dashed = region read.  Right-drag = zoom, right-click = whole photo.")
        tk.Label(win, text=hint, font=("Arial", 9), anchor="w", justify="left").pack(fill="x")
        cv = tk.Canvas(win, highlightthickness=0, cursor="crosshair")
        cv.pack()

        def show(view):
            # view = (x0, y0, x1, y1) in full-resolution pixels
            vx0, vy0, vx1, vy1 = view
            sub = img[int(vy0 / 4):int(np.ceil(vy1 / 4)), int(vx0 / 4):int(np.ceil(vx1 / 4))]
            s = min(sw / sub.shape[1], sh / sub.shape[0], 4.0)
            disp = cv2.resize(sub, (max(1, int(sub.shape[1] * s)), max(1, int(sub.shape[0] * s))),
                              interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
            ph = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
            cv.delete("all")
            cv.configure(width=disp.shape[1], height=disp.shape[0])
            cv.create_image(0, 0, image=ph, anchor="nw")
            cv._photo = ph
            st["view"], st["scale"] = view, (vx1 - vx0) / disp.shape[1]

            def draw(rect, color, dash=None):
                if eng.rect_valid(rect):
                    q = [(rect[0] - vx0) / st["scale"], (rect[1] - vy0) / st["scale"],
                         (rect[2] - vx0) / st["scale"], (rect[3] - vy0) / st["scale"]]
                    cv.create_rectangle(*q, outline=color, width=2, dash=dash)
            draw(self._trial.get("region"), "#999999", (3, 3))
            draw(self._trial["track"], "#3b82f6")
            draw(self._trial["roi"], "#ef4444")
            if st["sel"] is not None:
                draw(st["sel"], "#facc15")

        def to_full(e):
            vx0, vy0, _, _ = st["view"]
            return (min(full_w, max(0.0, vx0 + e.x * st["scale"])), min(full_h, max(0.0, vy0 + e.y * st["scale"])))

        def press(e, button):
            st["x0"], st["y0"], st["btn"] = e.x, e.y, button
            st["rect"] = cv.create_rectangle(e.x, e.y, e.x, e.y, outline="#facc15" if button == 1 else "#22c55e",
                                             width=2)

        def drag(e):
            if st["x0"] is not None and st["rect"] is not None:
                cv.coords(st["rect"], st["x0"], st["y0"], e.x, e.y)

        def release(e):
            if st["x0"] is None:
                return
            a = to_full(type("E", (), {"x": st["x0"], "y": st["y0"]}))
            b = to_full(e)
            rect = [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]
            small = abs(e.x - st["x0"]) + abs(e.y - st["y0"]) < 6
            btn, st["x0"] = st["btn"], None
            if btn == 3:
                show([0, 0, full_w, full_h] if small else rect)
            elif pick and not small:
                st["sel"] = rect
                show(st["view"])

        cv.bind("<ButtonPress-1>", lambda e: press(e, 1))
        cv.bind("<ButtonPress-3>", lambda e: press(e, 3))
        cv.bind("<B1-Motion>", drag)
        cv.bind("<B3-Motion>", drag)
        cv.bind("<ButtonRelease-1>", release)
        cv.bind("<ButtonRelease-3>", release)
        # start zoomed on the current rectangles when there are some
        rs = [r for r in (self._trial["roi"], self._trial["track"]) if eng.rect_valid(r)]
        if rs:
            m = 600.0
            show([max(0, min(r[0] for r in rs) - m), max(0, min(r[1] for r in rs) - m),
                  min(full_w, max(r[2] for r in rs) + m), min(full_h, max(r[3] for r in rs) + m)])
        else:
            show([0, 0, full_w, full_h])
        if pick:
            def ok():
                if st["sel"] is not None and eng.rect_valid(st["sel"]):
                    self._set_rect_vars(pick, st["sel"])
                    self._on_roi_changed()
                win.destroy()
            bar = tk.Frame(win)
            bar.pack(fill="x", pady=4)
            tk.Button(bar, text="OK", width=10, command=ok).pack(side="right", padx=6)
            tk.Button(bar, text="Cancel", width=10, command=win.destroy).pack(side="right")
        win.bind("<Escape>", lambda _e: win.destroy())

    # -- detection / model --------------------------------------------------------

    def _build_detect(self, parent) -> None:
        f = self._frame(parent, "Change detection (previewed)")
        p = self._trial["params"]
        for label, key in (("Blur (px):", "blur"), ("Step window w:", "step_window"), ("Threshold:", "threshold"),
                           ("k (auto):", "thr_k"), ("Min gap (x P/T):", "min_gap_frac"),
                           ("Min track match:", "min_track_score")):
            row = self._row(f, label)
            self._entry(row, key, p[key])
        self._vars["normalize"] = tk.BooleanVar(value=bool(p["normalize"]))
        c = tk.Checkbutton(f, text="Normalize brightness / contrast of each crop", variable=self._vars["normalize"],
                           command=self._on_params_changed, font=("Arial", 9))
        c.pack(anchor="w")
        add_tooltip(c, "Remove the mean and divide by the standard deviation of every crop before comparing, "
                       "so lights and exposure changes do not count as changes. Default on.")
        self._vars["baseline"] = tk.BooleanVar(value=bool(p["baseline"]))
        c2 = tk.Checkbutton(f, text="Subtract the running median (one period)", variable=self._vars["baseline"],
                            command=self._on_params_changed, font=("Arial", 9))
        c2.pack(anchor="w")
        add_tooltip(c2, "Subtract the running median of d over one period before thresholding. While the clock "
                        "or something in the ROI moves for a while, d stays high (a plateau); this removes the "
                        "plateau and keeps the short peaks of real changes. Default on.")

    def _build_model(self, parent) -> None:
        f = self._frame(parent, "Period model (previewed)")
        p = self._trial["params"]
        for label, key in (("Period P (s):", "period"), ("Interval T (s):", "t_nominal"), ("T +- (s):", "t_tol"),
                           ("eps (s):", "eps"), ("Pieces:", "n_pieces")):
            row = self._row(f, label)
            self._entry(row, key, p[key])

    def _on_params_changed(self) -> None:
        p = dict(self._trial["params"])
        for key in ("blur", "step_window", "threshold", "thr_k", "min_gap_frac", "min_track_score", "period",
                    "t_nominal", "t_tol", "eps", "n_pieces"):
            if key in self._vars:
                try:
                    v = float(self._vars[key].get())
                except ValueError:
                    continue
                p[key] = int(v) if key in ("step_window", "n_pieces") else v
        for key in ("normalize", "baseline"):
            if key in self._vars:
                p[key] = bool(self._vars[key].get())
        p["step_window"] = max(1, int(p["step_window"]))
        p["n_pieces"] = max(1, int(p["n_pieces"]))
        if p == self._trial["params"]:
            return
        self._trial["params"] = p
        if self._live():
            self._refresh_preview()
        else:
            self._update_texts()

    # -- minute -------------------------------------------------------------------

    def _build_minute(self, parent) -> None:
        f = self._frame(parent, "Which minute (anchors, t_ref)")
        row = self._row(f, "Clock time:", 11)
        self._entry(row, "anchor_time", "", 12, lambda: None)
        b = tk.Button(row, text="Add", command=self._add_anchor)
        b.pack(side="left")
        add_tooltip(b, "Add an anchor: the selected photo shows this clock time. The node then adds the "
                       "whole number of periods that brings that photo closest to it.")
        self._anchor_list = tk.Listbox(f, height=3, font=("Consolas", 8))
        self._anchor_list.pack(fill="x", pady=(2, 0))
        add_tooltip(self._anchor_list, "Anchors: photo index, clock time, residual (clock time - t). A residual "
                                       "near 0 .. +-P/2 is fine; anchors that disagree by ~P point to a wrong "
                                       "reading.")
        rb = tk.Button(f, text="Remove selected", command=self._remove_anchor)
        rb.pack(anchor="w", pady=(2, 0))
        add_tooltip(rb, "Remove the anchor selected in the list.")
        self._vars["minute_info"] = tk.StringVar(value="")
        tk.Label(f, textvariable=self._vars["minute_info"], font=("Arial", 8), fg="#555555", justify="left",
                 anchor="w", wraplength=340).pack(fill="x")

    def _add_anchor(self) -> None:
        if self._selected is None:
            self._warn("Select a photo first (click a plot).")
            return
        try:
            s = eng.parse_clock(self._vars["anchor_time"].get())
        except ValueError:
            self._warn("Clock time: HH:MM, HH:MM:SS or seconds.")
            return
        e = eng.Edits.from_dict(self._trial["edits"])
        e.anchors = [a for a in e.anchors if a[0] != self._selected] + [[int(self._selected), float(s)]]
        self._trial["edits"] = e.to_dict()
        self._refresh_preview()

    def _remove_anchor(self) -> None:
        if self._anchor_list is None:
            return
        sel = self._anchor_list.curselection()
        if not sel:
            return
        e = eng.Edits.from_dict(self._trial["edits"])
        del e.anchors[sel[0]]
        self._trial["edits"] = e.to_dict()
        self._refresh_preview()

    # -- manual corrections ---------------------------------------------------------

    def _build_edits(self, parent) -> None:
        f = self._frame(parent, "Manual corrections (selected photo)")
        row = tk.Frame(f)
        row.pack(fill="x")
        b1 = tk.Button(row, text="Mark false", command=self._mark_false)
        b1.pack(side="left")
        b2 = tk.Button(row, text="Add change", command=self._add_change)
        b2.pack(side="left", padx=(4, 0))
        b3 = tk.Button(row, text="Clear all", command=self._clear_edits)
        b3.pack(side="left", padx=(4, 0))
        b4 = tk.Button(row, text="<", width=2, command=lambda: self._step(-1))
        b4.pack(side="left", padx=(10, 0))
        b5 = tk.Button(row, text=">", width=2, command=lambda: self._step(1))
        b5.pack(side="left")
        b6 = tk.Button(row, text="next change", command=lambda: self._jump_change(1))
        b6.pack(side="left", padx=(4, 0))
        add_tooltip(b1, "The change detected at the selected photo is not a real change (or undo that).")
        add_tooltip(b2, "The ROI really changed at the selected photo but the detector missed it (or undo that).")
        add_tooltip(b3, "Remove every manual change correction (anchors are kept).")
        add_tooltip(b4, "Previous photo.")
        add_tooltip(b5, "Next photo.")
        add_tooltip(b6, "Jump to the next detected change.")
        self._edit_list = tk.Listbox(f, height=2, font=("Consolas", 8))
        self._edit_list.pack(fill="x", pady=(2, 0))
        add_tooltip(self._edit_list, "Current manual corrections (preview).")

    def _toggle_edit(self, field_name: str) -> None:
        if self._selected is None:
            self._warn("Select a photo first (click a plot).")
            return
        e = eng.Edits.from_dict(self._trial["edits"])
        lst = getattr(e, field_name)
        k = int(self._selected)
        if k in lst:
            lst.remove(k)
        else:
            lst.append(k)
        self._trial["edits"] = e.to_dict()
        self._refresh_preview()

    def _mark_false(self) -> None:
        self._toggle_edit("false_changes")

    def _add_change(self) -> None:
        self._toggle_edit("added_changes")

    def _clear_edits(self) -> None:
        e = eng.Edits.from_dict(self._trial["edits"])
        e.false_changes, e.added_changes = [], []
        self._trial["edits"] = e.to_dict()
        self._refresh_preview()

    # -- speed switches ---------------------------------------------------------------

    def _build_switches(self, parent) -> None:
        f = self._frame(parent, "Speed")
        self._vars["live"] = tk.BooleanVar(value=True)
        c = tk.Checkbutton(f, text="Live preview", variable=self._vars["live"], font=("Arial", 9),
                           command=lambda: self._live() and self._refresh_preview())
        c.pack(side="left")
        b = tk.Button(f, text="Update preview", command=self._refresh_preview)
        b.pack(side="left", padx=(6, 0))
        tk.Label(f, text="Plot every n:", font=("Arial", 9)).pack(side="left", padx=(8, 2))
        self._entry(f, "subsample", 1, 4, self._redraw)
        add_tooltip(c, "On (default): every change of a setting recomputes the preview (fast once the ROI is "
                       "read). Off: press Update preview.")
        add_tooltip(b, "Recompute the preview with the current settings.")

    def _live(self) -> bool:
        v = self._vars.get("live")
        return True if v is None else bool(v.get())

    # -- apply / export ---------------------------------------------------------------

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
        for ext in ("csv", "npz"):
            eb = tk.Button(row, text=f".{ext}", width=5, command=lambda x=ext: self._export(x))
            eb.pack(side="left", padx=(4, 0))
            add_tooltip(eb, f"Save the applied result as .{ext}: file, t, t_lo, t_hi, clock time, signal, "
                            "change flag of every photo.")
        self._vars["warn_info"] = tk.StringVar(value="")
        tk.Label(parent, textvariable=self._vars["warn_info"], font=("Arial", 8), fg="#9a4b00", justify="left",
                 anchor="w", wraplength=340).pack(fill="x", padx=6, pady=(0, 6))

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
        files = self._file_list(self._applied)
        try:
            export_result(r, files, path)
        except Exception as exc:
            messagebox.showerror("Export", f"Export failed: {exc}", parent=self._inspector_win)

    def _warn(self, text: str) -> None:
        messagebox.showwarning(self.DISPLAY_NAME, text, parent=self._dlg_parent())

    # ══ Plots ═══════════════════════════════════════════════════════

    def _build_plots(self, parent) -> None:
        self._tabs = ttk.Notebook(parent)
        self._tabs.pack(fill="x")
        for name in self.TABS:
            fr = tk.Frame(self._tabs, height=1)
            self._tabs.add(fr, text=name)
            self._tab_frames[name] = fr
        self._tabs.bind("<<NotebookTabChanged>>", lambda _e: self._redraw(keep_view=False))
        bar = tk.Frame(parent)
        bar.pack(fill="x")
        self._howto_var = tk.StringVar(value="")
        tk.Label(bar, textvariable=self._howto_var, font=("Arial", 8), fg="#333333", anchor="w",
                 justify="left", wraplength=700).pack(side="left", fill="x", expand=True)
        hb = tk.Button(bar, text="? Reading the plots", font=("Arial", 8), relief=tk.FLAT, fg="#1f4e8c",
                       cursor="hand2", command=lambda: self._open_help("4. READING THE PLOTS"))
        hb.pack(side="right")
        add_tooltip(hb, "Open the help at 'Reading the plots': what every plot shows and what to look for.")
        self._fig = Figure(figsize=(5, 3), dpi=100)
        self._ax = self._fig.add_subplot(111)
        self._fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.12)
        self._mpl = _FigCanvas(self._fig, master=parent)
        self._mpl.get_tk_widget().pack(fill="both", expand=True)
        self._mpl.mpl_connect("scroll_event", self._on_scroll)
        self._mpl.mpl_connect("button_press_event", self._on_press)
        self._mpl.mpl_connect("motion_notify_event", self._on_drag)
        self._mpl.mpl_connect("button_release_event", self._on_release)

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
        ax = self._ax
        view = (ax.get_xlim(), ax.get_ylim()) if keep_view and getattr(self, "_drawn_tab", None) == tab else None
        if self._cbar is not None:
            try:
                self._cbar.remove()
            except Exception:
                pass
            self._cbar = None
        self._fig.clf()
        ax = self._ax = self._fig.add_subplot(111)
        self._fig.subplots_adjust(left=0.09, right=0.97, top=0.92, bottom=0.12)
        r = self._preview
        if r is None:
            msg = self._preview_error or "No preview: choose photos and an ROI, then press Read region."
            ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, wrap=True)
            ax.set_xticks([])
            ax.set_yticks([])
            self._drawn_tab = None
            self._mpl.draw_idle()
            return
        getattr(self, "_draw_" + tab.split()[0].lower())(ax, r)
        self._extent = (ax.get_xlim(), ax.get_ylim())
        if view is not None:
            ax.set_xlim(view[0])
            ax.set_ylim(view[1])
        self._drawn_tab = tab
        self._mpl.draw_idle()

    def _sel_line(self, ax, r) -> None:
        if self._selected is not None:
            ax.axvline(self._selected, color="#d62728", lw=0.8, alpha=0.7)

    def _draw_change(self, ax, r: eng.SyncResult) -> None:
        try:
            n = max(1, int(self._vars["subsample"].get()))
        except (KeyError, ValueError):
            n = 1
        i = np.arange(r.n)[::n]
        ax.vlines(i, 0, r.d[::n], color="#4c78a8", lw=0.8)
        ax.axhline(r.thr, color="#d62728", lw=1, ls="--", label=f"threshold {r.thr:.3g}")
        k_in = r.detected[r.inlier]
        k_out = r.detected[~r.inlier]
        ax.plot(k_in, r.d[k_in], "v", color="#2ca02c", ms=6, label=f"explained ({len(k_in)})")
        ax.plot(k_out, r.d[k_out], "x", color="#d62728", ms=8, mew=2, label=f"not explained ({len(k_out)})")
        fc = [k for k in eng.Edits.from_dict(self._trial["edits"]).false_changes if 0 <= k < r.n]
        if fc:
            ax.plot(fc, r.d[fc], "o", mfc="none", color="#7f7f7f", ms=9, label="marked false")
        self._sel_line(ax, r)
        ax.set_xlabel("photo index i")
        ax.set_ylabel("change d(i) between photo i-1 and i")
        ax.set_title("Change timeline")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_xlim(-1, r.n)

    def _draw_scan(self, ax, r: eng.SyncResult) -> None:
        sc = r.scan
        S = sc["S"]
        im = ax.imshow(S, origin="lower", aspect="auto", cmap="viridis",
                       extent=[sc["phis"][0], sc["phis"][-1] + sc["phi_step"], sc["Ts"][0] - sc["T_step"] / 2,
                               sc["Ts"][-1] + sc["T_step"] / 2])
        self._cbar = self._fig.colorbar(im, ax=ax, label="changes explained")
        ax.plot([sc["phi"]], [sc["T"]], "+", color="#ff4040", ms=14, mew=2)
        ax.set_xlabel("phase: time of photo 0 within the period (s)")
        ax.set_ylabel("interval T (s)")
        ax.set_title(f"Scan S(phase, T): best explains {sc['score']} of {sc['K']} changes")

    def _draw_feasible(self, ax, r: eng.SyncResult) -> None:
        if len(r.polygon) < 3:
            ax.text(0.5, 0.5, "No polygon: only for pieces = 1 with every strip satisfied.\n"
                              f"Margin of the fit: {r.delta:.3f} s", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            return
        poly = r.polygon.copy()
        a_mid = float(np.mean(poly[:, 0]))
        poly[:, 0] -= a_mid
        ax.add_patch(MplPolygon(poly, closed=True, fc="#9be39b", ec="#2ca02c", alpha=0.8))
        from node_editor.periodic_roi_sync_engine import _poly_centroid
        a_c, T_c = _poly_centroid(r.polygon)
        ax.plot([a_c - a_mid], [T_c], "o", color="#1f4e8c")
        pad_a = max(np.ptp(poly[:, 0]), 1e-3) * 0.6
        pad_t = max(np.ptp(poly[:, 1]), 1e-7) * 0.6
        ax.set_xlim(poly[:, 0].min() - pad_a, poly[:, 0].max() + pad_a)
        ax.set_ylim(poly[:, 1].min() - pad_t, poly[:, 1].max() + pad_t)
        ax.ticklabel_format(useOffset=False)
        ax.set_xlabel(f"t0 = time at photo {r.xc:.0f} (s, relative to the polygon's middle)")
        ax.set_ylabel("interval T (s)")
        ax.set_title(f"Feasible region: width of t {np.ptp(poly[:, 0]):.3f} s at photo {r.xc:.0f}, "
                     f"T in [{poly[:, 1].min():.5f}, {poly[:, 1].max():.5f}]")

    def _draw_residuals(self, ax, r: eng.SyncResult) -> None:
        P = float(self._trial["params"]["period"])
        res = eng.residuals(r, P)
        if len(res["k"]):
            ax.vlines(res["k"], res["lo"], res["hi"], color="#4c78a8", lw=2)
            ax.plot(res["k"], res["hi"], "_", color="#1f4e8c")
        ax.axhline(0, color="#d62728", lw=1)
        eps = float(self._trial["params"]["eps"])
        ax.axhspan(-eps, eps, color="#f6c6c6", alpha=0.6, zorder=0)
        out = r.detected[~r.inlier]
        if len(out):
            ax.plot(out, np.zeros(len(out)), "x", color="#d62728", ms=7, label="not explained")
            ax.legend(loc="upper right", fontsize=8)
        self._sel_line(ax, r)
        ax.set_xlabel("photo index k of the change")
        ax.set_ylabel("t(k-1) .. t(k) minus the boundary (s)")
        ax.set_title("Residuals: every bar must cross 0 (pink = +-eps); the slow saw-tooth is normal, an arc = drift")
        ax.set_xlim(-1, r.n)

    def _draw_minute(self, ax, r: eng.SyncResult) -> None:
        P = float(self._trial["params"]["period"])
        if r.ref_residual is not None:
            ax.plot(np.arange(r.n), r.ref_residual, ".", ms=2, color="#4c78a8", label="t_ref - t")
        for (k, s), res in zip(eng.Edits.from_dict(self._trial["edits"]).anchors, r.anchor_residual):
            ax.plot([k], [res], "D", color="#9467bd", ms=8)
        if r.ref_residual is not None or r.anchor_residual:
            mid = float(np.nanmedian(r.ref_residual)) if r.ref_residual is not None else float(
                np.median(r.anchor_residual))
            ax.axhline(mid - P / 2, color="#7f7f7f", ls="--")
            ax.axhline(mid + P / 2, color="#7f7f7f", ls="--")
        else:
            ax.text(0.5, 0.5, "Minute not decided: add an anchor (clock time of the selected photo)\n"
                              "or connect t_ref.", ha="center", va="center", transform=ax.transAxes)
        self._sel_line(ax, r)
        ax.set_xlabel("photo index i")
        ax.set_ylabel("reference - t (s)")
        ax.set_title(f"Minute: {r.minute_text()};  first photo at {eng.format_clock(r.t[0])}")
        ax.set_xlim(-1, r.n)

    # -- mouse -----------------------------------------------------------------------

    def _on_scroll(self, event) -> None:
        ax = self._ax
        if event.inaxes is not ax or event.xdata is None:
            return
        f = 0.8 if event.button == "up" else 1.25
        key = (event.key or "").lower()
        if "shift" not in key:
            ax.set_xlim([event.xdata - (event.xdata - v) * f for v in ax.get_xlim()])
        if "control" not in key and "ctrl" not in key:
            ax.set_ylim([event.ydata - (event.ydata - v) * f for v in ax.get_ylim()])
        self._mpl.draw_idle()

    def _on_press(self, event) -> None:
        ax = self._ax
        if event.inaxes is not ax or event.button != 1:
            return
        if event.dblclick:
            if self._extent is not None:
                ax.set_xlim(self._extent[0])
                ax.set_ylim(self._extent[1])
                self._mpl.draw_idle()
            self._pan = {"active": False}
            return
        inv = ax.transData.inverted()
        self._pan = {"active": True, "inv": inv, "x0": event.x, "y0": event.y, "d0": inv.transform((event.x, event.y)),
                     "xlim0": ax.get_xlim(), "ylim0": ax.get_ylim(), "moved": False}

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
        self._ax.set_xlim(st["xlim0"][0] - dx, st["xlim0"][1] - dx)
        self._ax.set_ylim(st["ylim0"][0] - dy, st["ylim0"][1] - dy)
        self._mpl.draw_idle()

    def _on_release(self, event) -> None:
        st = self._pan
        self._pan = {"active": False}
        if not st.get("active") or st.get("moved") or self._preview is None:
            return
        x, y = st["d0"]
        tab = self._tab()
        r = self._preview
        if tab in ("Change timeline", "Minute"):
            k = int(round(x))
            # snap to a detected change within 3 photos
            if len(r.detected):
                j = int(np.argmin(np.abs(r.detected - x)))
                if abs(r.detected[j] - x) <= 3:
                    k = int(r.detected[j])
            self._select(k)
        elif tab == "Residuals":
            if len(r.detected):
                self._select(int(r.detected[int(np.argmin(np.abs(r.detected - x)))]))
        elif tab == "Scan":
            self._scan_info(x, y)

    def _scan_info(self, phi: float, T: float) -> None:
        r = self._preview
        x = self._x_of(r)
        xp, xk = x[r.detected - 1], x[r.detected]
        P = float(self._trial["params"]["period"])
        ex = eng.explained(np.array(phi), np.array(T), xp, xk, P)
        lines = [f"(phase {phi:.2f} s, T {T:.5f} s) explains {int(ex.sum())} of {len(ex)} changes:",
                 "  " + " ".join(f"{k}{'+' if e else 'x'}" for k, e in zip(r.detected[:60], ex[:60]))
                 + (" ..." if len(ex) > 60 else "")]
        self._vars["box_info"].set("\n".join(lines))

    def _x_of(self, r) -> np.ndarray:
        if self._slot is not None and len(self._slot) == r.n:
            return np.asarray(self._slot, float)
        return np.arange(r.n, dtype=float)

    def _select(self, k: int | None) -> None:
        r = self._preview
        if r is None or k is None:
            return
        self._selected = int(min(max(k, 0), r.n - 1))
        self._update_boxes()
        self._redraw()

    def _step(self, d: int) -> None:
        self._select((self._selected or 0) + d)

    def _jump_change(self, d: int) -> None:
        r = self._preview
        if r is None or not len(r.detected):
            return
        cur = -1 if self._selected is None else self._selected
        nxt = r.detected[r.detected > cur] if d > 0 else r.detected[r.detected < cur][::-1]
        if len(nxt):
            self._select(int(nxt[0]))
            ax = self._ax
            x0, x1 = ax.get_xlim()
            if not (x0 <= nxt[0] <= x1):
                w = x1 - x0
                ax.set_xlim(nxt[0] - w / 2, nxt[0] + w / 2)
                self._mpl.draw_idle()

    # ══ Photo boxes ═════════════════════════════════════════════════

    def _build_boxes(self, parent) -> None:
        row = tk.Frame(parent)
        row.pack(fill="x")
        self._box_labels = []
        for cap in ("photo i-1", "photo i (selected)"):
            col = tk.Frame(row)
            col.pack(side="left", padx=4, anchor="n")
            tk.Label(col, text=cap, font=("Arial", 8)).pack()
            lab = tk.Label(col, text=cap, bg="#222222", fg="#dddddd", width=24, height=6)
            lab.pack()
            self._box_labels.append(lab)
        info = tk.Frame(row)
        info.pack(side="left", fill="both", expand=True, padx=6)
        self._vars["box_info"] = tk.StringVar(value="Click a plot to select a photo.")
        tk.Label(info, textvariable=self._vars["box_info"], font=("Consolas", 8), justify="left", anchor="nw",
                 wraplength=520).pack(fill="both", expand=True)
        fb = tk.Button(info, text="Full photo", command=self._full_photo)
        fb.pack(anchor="w")
        add_tooltip(fb, "Show the whole selected photo with the ROI drawn in red (decoded now, at 1/4 size).")
        add_tooltip(self._box_labels[0], "The ROI of photo i-1 (as read, enlarged).")
        add_tooltip(self._box_labels[1], "The ROI of the selected photo i (as read, enlarged). If the clock "
                                         "changed between these two photos, this is a change.")

    def _full_photo(self) -> None:
        files = self._file_list(self._trial)
        if files:
            self._show_full(files[min(self._photo_index_for_view(), len(files) - 1)])

    def _update_boxes(self) -> None:
        if not self._box_labels or self._selected is None:
            return
        from PIL import Image, ImageTk
        k = self._selected
        self._box_images = []
        stack = ok = None
        files = self._file_list(self._trial)
        if self._crops_for(self._trial, files, load=False):
            try:
                stack, ok, _sc = self._roi_stack(self._trial, eng.SyncParams.from_dict(self._trial["params"]))
            except Exception:
                stack = None
        for lab, j in zip(self._box_labels, (k - 1, k)):
            if stack is None or not (0 <= j < len(stack)):
                lab.configure(image="", text="-")
                continue
            if not ok[j]:
                lab.configure(image="", text="not readable /\ntracking failed", width=24, height=6)
                continue
            c = stack[j]
            s = max(1, min(4, int(200 / max(c.shape))))
            c2 = cv2.resize(c, (c.shape[1] * s, c.shape[0] * s), interpolation=cv2.INTER_NEAREST)
            ph = ImageTk.PhotoImage(Image.fromarray(c2))
            self._box_images.append(ph)
            lab.configure(image=ph, text="", width=c2.shape[1], height=c2.shape[0])
        r = self._preview
        lines = [f"photo {k}: {os.path.basename(files[k]) if k < len(files) else ''}"]
        if r is not None:
            lines.append(f"t = {r.t[k]:.3f} s  [{r.t_lo[k]:.3f}, {r.t_hi[k]:.3f}]   clock {eng.format_clock(r.t[k])}")
            lines.append(f"d = {r.d[k]:.3g}  (threshold {r.thr:.3g})")
            hit = np.flatnonzero(r.detected == k)
            if len(hit):
                j = hit[0]
                if r.inlier[j]:
                    lines.append(f"change: EXPLAINED, boundary between t(i-1) = {r.t[k - 1]:.2f} and t(i) = "
                                 f"{r.t[k]:.2f}; margin {r.slack[j]:.3f} s")
                else:
                    lines.append("change: NOT explained (false change, or a real one that does not fit)")
            ed = eng.Edits.from_dict(self._trial["edits"])
            if k in ed.false_changes:
                lines.append("marked false by you")
            if k in ed.added_changes:
                lines.append("added by you")
        self._vars["box_info"].set("\n".join(lines))

    # ══ Preview ═════════════════════════════════════════════════════

    def _refresh_preview(self) -> None:
        files = self._file_list(self._trial)
        self._preview, self._preview_error = None, ""
        if not files:
            self._preview_error = "No photos: connect 'files' or choose a folder."
        elif not self._roi_valid(self._trial["roi"]):
            self._preview_error = "No ROI yet: press 'Pick ROI ...'."
        elif not self._crops_for(self._trial, files, load=False):
            self._preview_error = "The region of the photos is not read yet: press 'Read region'."
        else:
            t0 = time.perf_counter()
            try:
                self._preview = self._solve(self._trial, files)
            except Exception as exc:
                self._preview_error = f"{type(exc).__name__}: {exc}"
            self._preview_ms = (time.perf_counter() - t0) * 1000
        self._update_texts()
        self._redraw()
        self._update_boxes()

    def _update_texts(self) -> None:
        if not self._vars:
            return
        files = self._file_list(self._trial)
        self._vars["source_info"].set(f"{len(files)} photos" + ("  (from the files pin)" if self._files_from_pin
                                                                 is not None else ""))
        reg = self._trial.get("region")
        if self._crops_for(self._trial, files, load=False):
            c = self._crops
            txt = (f"region read: {len(c)} photos, {c.shape[2]} x {c.shape[1]} px each (at 1/{self._trial['reduce']}), "
                   f"{int((~self._ok).sum())} unreadable")
            if eng.rect_valid(self._trial["track"]):
                try:
                    _st, okk, sc = self._roi_stack(self._trial, eng.SyncParams.from_dict(self._trial["params"]))
                    txt += f"; tracking: median match {np.median(sc[self._ok]):.2f}, {int((~okk).sum())} photos not used"
                except Exception:
                    pass
            self._vars["roi_info"].set(txt)
        elif (self._done is not None and files and eng.rect_valid(reg)
              and self._crop_key == eng.crop_cache_key(files, reg, self._trial["reduce"])):
            self._vars["roi_info"].set(f"partly read: {int(self._done.sum())} / {len(self._done)}; "
                                       "press Read region to continue")
        elif eng.rect_valid(reg) and self._roi_valid(self._trial["roi"]) and not self._region_ok(self._trial):
            self._vars["roi_info"].set("the ROI / track box is outside the region read: press Read region")
        else:
            self._vars["roi_info"].set("region not read for this ROI / these photos: press Read region")
        r = self._preview
        if r is not None:
            self._vars["badges"].set(
                f"inliers {int(r.inlier.sum())}/{len(r.detected)}   width {r.width:.2f} s   T {r.T:.5f} s\n"
                f"minute: {r.minute_text()}   segments {len(r.offset_source)}   "
                f"time {self._preview_ms:.0f} ms")
        else:
            self._vars["badges"].set(self._preview_error)
        ed = eng.Edits.from_dict(self._trial["edits"])
        if self._anchor_list is not None:
            self._anchor_list.delete(0, "end")
            res = r.anchor_residual if r is not None else []
            for j, (k, s) in enumerate(ed.anchors):
                rr = f"  residual {res[j]:+.2f} s" if j < len(res) else ""
                self._anchor_list.insert("end", f"photo {k}: {eng.format_clock(s)}{rr}")
        if self._edit_list is not None:
            self._edit_list.delete(0, "end")
            if ed.false_changes:
                self._edit_list.insert("end", "false: " + ", ".join(map(str, ed.false_changes)))
            if ed.added_changes:
                self._edit_list.insert("end", "added: " + ", ".join(map(str, ed.added_changes)))
        m = []
        if self._t_ref is not None:
            m.append(f"t_ref connected ({len(self._t_ref)} values)")
        if r is not None and r.ref_residual is not None:
            m.append(f"median t_ref - t = {np.nanmedian(r.ref_residual):+.2f} s")
        self._vars["minute_info"].set("; ".join(m) or "t_ref not connected")
        same = self._copy_state(self._trial) == self._copy_state(self._applied)
        self._vars["applied_info"].set("outputs = preview" if same and self._result is not None
                                       else "preview differs from the outputs: press Apply")
        notes = list(r.notes) if r is not None else []
        self._vars["warn_info"].set("\n".join(notes))

    def close_inspector(self) -> None:
        super().close_inspector()
        self._fig = self._ax = self._mpl = self._tabs = self._cbar = None
        self._tab_frames = {}
        self._box_labels, self._box_images = [], []
        self._anchor_list = self._edit_list = None
        self._howto_var = None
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

def export_result(r: eng.SyncResult, files: list[str], path: str) -> None:
    changed = np.zeros(r.n, bool)
    changed[r.detected[r.inlier]] = True
    names = [os.path.basename(f) for f in files] if len(files) == r.n else [""] * r.n
    if path.lower().endswith(".npz"):
        with open(path, "wb") as fh:
            np.savez(fh, t=r.t, t_lo=r.t_lo, t_hi=r.t_hi, signal=r.d, changes=r.detected[r.inlier],
                     files=np.array(names), T=r.T, width=r.width, offset_periods=r.offset_periods)
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        fh.write("index,file,t,t_lo,t_hi,clock,signal,change\n")
        for i in range(r.n):
            fh.write(f"{i},{names[i]},{r.t[i]:.4f},{r.t_lo[i]:.4f},{r.t_hi[i]:.4f},{eng.format_clock(r.t[i])},"
                     f"{r.d[i]:.6g},{int(changed[i])}\n")
