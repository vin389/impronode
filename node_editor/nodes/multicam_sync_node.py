# node_editor/nodes/multicam_sync_node.py
r"""
Multi-Camera Sync node: frame timestamps of several cameras on ONE common
timeline, from the motion of the specimen seen by every camera.

THE SYNCHRONIZATION PROBLEM
===========================

Setting
    Several CAMERAS film or photograph the same structural test from
    different angles. Each camera produces one IMAGE SEQUENCE: a video file
    (dynamic tests, e.g. shake-table tests: 29.97 ... 240 fps or more) or a
    folder of image files (static, i.e. very slow, tests: 2, 1, 0.5, 0.333,
    0.25, 0.2 fps ...). The cameras are started and stopped by hand, so
    they start and end several seconds or tens of seconds apart, but every
    one of them covers the test itself.

    For 3D reconstruction (stereo triangulation) we need, for every FRAME k
    of every camera c, the instant it was taken -- its FRAME TIMESTAMP
    t_c[k] -- on a COMMON TIMELINE shared by all cameras: seconds (float)
    after a TIME-ZERO FRAME chosen by the user (one specific frame of one
    specific camera; that camera is the REFERENCE CAMERA). "Time-zero frame"
    is deliberately not called "reference frame": tracking nodes already
    use that name for the frame their templates come from.

Why one time shift per camera is not enough
    If cameras ran at exactly their NOMINAL FRAME INTERVAL dt_nom (= 1 /
    nominal frame rate), t_c[k] = t_c[0] + k * dt_nom and one CLOCK OFFSET
    t_c[0] per camera would do. Real cameras are not that stable:
      clock offset     cameras start at different moments (the one shift
                       we used to look for);
      rate error       steady, but not the nominal interval (2.002 s instead
                       of 2 s, 59.90 instead of 59.94 fps); the error grows
                       with time -- 0.1 % is 3.6 s per hour (drift);
      jitter           intervals vary randomly from frame to frame (58 ... 62
                       fps, 1.8 ... 2.2 s), so frame times WANDER away from
                       any straight line (a random walk);
      dropped frame    a shot is missed (interval about 2 or 3 dt): the
                       true time steps forward by one interval;
      duplicate frame  the shutter fires twice (interval about 0);
      stall            the camera sleeps for some seconds, then goes on.
    So every camera needs its own TIME MAP: a monotonic function from frame
    index to common time, t_c(k), not just one number.

What is known
    1. Metadata, the PRIOR: the nominal interval (typed by the user, or
       guessed from the video's FPS / the photos' EXIF "date taken"). For
       photos, the EXIF times can be refined (Photo Timestamp Refine
       engine) into a much better prior that already contains rate errors,
       missed shots and stalls. Video per-frame time stamps (PTS) are not
       trusted. A prior is only trusted for DIFFERENCES of times within one
       camera; its zero point is unknown.
    2. Motion: the specimen's motion is the same physical event for every
       camera. Mesh tracking turns each image sequence into a MOTION TIME
       SERIES; aligning the patterns of motion of the cameras ties their
       time axes together. That is what we used to do by hand, looking at
       the cycles and guessing the shifts; this node does it automatically
       and shows the result so it can be checked and corrected.

What a test looks like (the SYNC SIGNAL of one camera)
       ------^v--|--^v^V--|-- ^V^V^V---\__|__/\_|_/\/\___|___
    --       HOLD: the specimen does not move; only BASELINE NOISE
             (actuator control noise + measurement noise).
    ^v ^V    CYCLES (small / large): one cycle = a full back-and-forth; a
             PEAK (positive / negative) is a reversal point. Consecutive
             cycles between two holds form a LOADING BLOCK (an ACTIVE
             SEGMENT). Holds come after 1, 2 or 3 cycles, at about zero or
             at a peak. Slow static tests may hold for minutes.
    |        SPIKE: a tracking failure (the target is covered for a moment)
             gives a sudden jump of tens or hundreds of pixels in ONE camera
             only -- unlike real motion, which every camera sees.
    LEAD-IN / LEAD-OUT: frames before / after the test, without motion.

Properties that shape the method
    * The cameras see the motion differently: another scale (distance,
      zoom), another direction (u or v or a mix), possibly MIRRORED (sign).
      Comparisons must ignore scale, offset and (for u / v) the sign. The
      default sync signal sqrt(u^2 + v^2) is never mirrored but depends on
      the zero position: the first tracked frame should show the specimen
      at rest (before the test) in every camera.
    * In a hold nothing moves, so motion says nothing about time there. The
      time map is only MEASURED in loading blocks; holds are bridged by the
      prior. Fortunately frames in holds are unimportant (they are usually
      dropped, see the Mesh Template Track node's "Copy selected frames").
    * Spikes are in one camera only: removed before comparing.
    * Repeated cycles of equal amplitude look alike: a local comparison can
      slip by one whole cycle. Hence a coarse-to-fine order: first the whole
      recording (global offset), then whole loading blocks (BLOCK
      CORRESPONDENCE: block i of camera c <-> block j of the reference),
      then windows inside a block (ANCHORS).

Two stages
    Stage 1, COARSE SYNC (this node, tabs 3 + 4). Goal: SYNC ERROR (the
    difference between a frame's timestamp and the reference camera's time
    of the same instant) below about one frame interval -- often half of
    one; 2 or 3 intervals happen but are rare.
      a. global offset of each camera: cross-correlation of the
         standardized sync signals and of the activity (hold / block) masks;
      b. block correspondence: order-preserving matching of the loading
         blocks (dynamic programming); can be overridden by hand;
      c. anchors: cross-correlation inside every matched block (long blocks
         are split into windows -> several anchors -> drift is followed);
      d. time map: PIECEWISE-LINEAR through the anchors (default; fast and
         good when the clock is steady), or additionally PER-FRAME: every
         frame is placed on the reference signal (residual / velocity) and
         the frame-by-frame estimates are smoothed with a random-walk model
         of the jitter -- follows wandering frame times and missed frames.
    Stage 2, FINE SYNC (tab 5). Assumes stage 1 is right to within a few
    intervals and adjusts every camera by a small extra shift (default
    search +- 1 interval):
      * correlation of the sync signals (no camera parameters needed), or
      * triangulation: the shift that minimizes the reprojection error of
        points seen by the camera and by the reference camera (needs
        camera_matrix, dist_coeffs, rvec, tvec of both, and corresponding
        mesh cells). For rolling-shutter cameras the shift can depend on the
        image row (vertical scan: landscape images, the default when width
        >= height) or column (horizontal scan: portrait images, e.g. a
        camera mounted upright whose video was auto-rotated), or be fully
        per point. The Stereo Sync node does the same for one camera pair
        with external point tracks.

Glossary (terms used in this node, its UI and its help)
    camera (c)              one image sequence (video or image files)
    frame (k)               one image of a sequence; 1-based in the UI
    frame interval dt       time between consecutive frames (s)
    nominal frame interval  the configured / claimed one, dt_nom
    frame rate (fps)        1 / dt; typed and shown as an alternative
    prior                   a camera's own clock for every frame (s)
    time-zero frame         the frame at common time 0
    reference camera        the camera of the time-zero frame
    common timeline         seconds after the time-zero frame
    frame timestamp t_c[k]  a frame's time on the common timeline
    time map                all frame timestamps of one camera
    timing residual         t_c[k] - (t_c[0] + k dt_nom): drift = slope,
                            dropped frame / stall = step, jitter = noise
    motion time series      tracked displacement over time (data)
    sync signal             the scalar series used for syncing (u, v, |u,v|)
    motion plot             the plot of all cameras' sync signals
    hold, loading block, cycle, peak, spike, lead-in, lead-out: see above
    block correspondence    block i of camera c <-> block j of the reference
    anchor                  a matched time pair inside a block
    coarse sync / fine sync stage 1 / stage 2
    sync error              timestamp error relative to the reference camera

Data flow of the node
    Tab 1 Cameras: image sequences (file dialogs, or the files_1..files_6
          input pins), nominal interval ("59.94 fps", "2 s", "60000/1001
          fps", "2" = seconds), prior (nominal / EXIF).
    Tab 2 Tracking: a small mesh per camera, tracked with the same tracker
          and worker as the Mesh Template Track node (or a track file saved
          by that node is loaded).
    Tab 3 Signals: sync signal, spikes, holds / loading blocks.
    Tab 4 Coarse sync: time-zero frame, time map mode, block links, anchors.
    Tab 5 Fine sync: correlation or triangulation.
    Tab 6 Markers: sync markers -- regions on a flashing lamp or a clock that
          every camera sees -- as time series with change events, compared
          on the common timeline to CHECK the sync (node_editor/
          multicam_markers_ui.py, marker_engine.py).
    Tab 7 Results: summary, Apply (only then do the output pins change),
          export .npz / .csv / .xlsx.
    The algorithms are in node_editor/multicam_sync_engine.py (no GUI;
    tests/test_multicam_sync_engine.py checks them on synthetic data).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch

from node_editor import mesh_track_parallel as mtp
from node_editor import multicam_sync_engine as eng
from node_editor import project_data
from node_editor.base_node import BaseNode
from node_editor.interval_text import describe_interval, format_interval, try_parse_interval
from node_editor.multicam_markers_ui import MK_DEFAULTS, MK_TIPS, MarkersMixin
from node_editor.nodes.mesh_template_track_node import (
    MATCH_METHODS, FrameSource, MeshTemplateTrackNode, _tracking_worker, calcTemplateMatchPyr, mesh_centers,
    tracking_details_text,
)
from node_editor.pin_types import PinDef, PinSchema, PinType
from node_editor.project_context import get_project_directory, get_project_file_path
from node_editor.tooltip import add_tooltip, set_tooltips_enabled, tooltip_toggle_var
from node_editor.ui_style import apply_notebook_tab_style
from node_editor.video_frame_reader import VIDEO_EXTS

N_FILE_PINS = 6
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".ppm", ".pgm")
POLL_MS = 250
TASK_POLL_MS = 100
SHOW_PROGRESS_AFTER_S = 0.5      # a background job shows its progress only when it takes longer
READ_AHEAD = 4                   # image files decoded ahead per tracked camera
LIVE_PREVIEW_S = 3.0             # while tracking: plots follow the tracked frames this often (at least)
AUTOSAVE_S = 30.0                # while tracking: the partial result is saved this often
AUTOSAVE_DIRNAME = ".impronode_autosave"
LAMP = {"running": "#2e9d3a", "waiting": "#e67e00", "queued": "#9e9e9e", "stopping": "#c0392b"}
INVALID_BG = "#ffd6d6"
VALID_BG = "#ffffff"
CAM_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf")
BLOCK_SHADE = "#d9f1d8"          # loading blocks: light green
SPIKE_COLOR = "#c0392b"
LINK_COLORS = ("#555555", "#1f4e8c", "#7a4f16", "#5c3e7e")
MESH_BORDER = "#2f7dff"          # mesh region and template borders (blue)
SIGNAL_SEL = "#ff9800"           # templates chosen for the sync signal (orange)
ZOOM_MIN, ZOOM_MAX = 0.02, 40.0  # image view scale (screen px per image px)
CORNER_GRAB_PX = 10              # TL / BR corner handles: grab distance on screen

COMPONENTS = {"mag": "sqrt(u^2 + v^2)", "u": "u (horizontal)", "v": "v (vertical)",
              "principal": "principal direction"}
SHIFT_MODELS = {"auto": "Auto (by image orientation)", "constant": "Constant shift",
                "vertical": "Rolling shutter: vertical scan", "horizontal": "Rolling shutter: horizontal scan",
                "per_point": "Per-point shift"}
X_MODES = ("Frame index", "Camera time (prior)", "Common time (coarse)", "Common time (final)")


class Cancelled(Exception):
    """Raised inside a background job when the user pressed Cancel."""


class _Task:
    """One background job (worker thread). The work function reports with
    progress() -- which returns False once Cancel was pressed -- or checks
    cancelled() / check() between steps."""

    def __init__(self, title: str):
        self.title = title
        self.cancel_event = threading.Event()
        self.done, self.total, self.text = 0, 0, ""
        self.finished, self.result, self.error = False, None, None
        self.t0 = time.time()

    def progress(self, done: int, total: int | None = None, text: str | None = None) -> bool:
        self.done = int(done)
        if total is not None:
            self.total = int(total)
        if text is not None:
            self.text = text
        return not self.cancel_event.is_set()

    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:d}:{seconds % 60:02d}"


# Tooltips of the settings that need tuning. Every one says what the setting
# does, a recommended value, and the risk of a too small and a too large
# value (in that order, on their own lines).
_TIPS = {
    # ── Tracking ──
    "cells": (
        "Rows (M) and columns (N) of the mesh: M x N points are tracked, one at the centre of each cell.\n"
        "Recommended: 3 3 .. 5 5 for syncing, on a part of the specimen that moves as one piece.\n"
        "Too small (1 1): one point only -- a lost or wrong match of it goes straight into the curve.\n"
        "Too large: tracking takes longer (time grows with M x N) without a better sync."),
    "tmpl_w": (
        "Template width (px): the patch around each point that is looked for in the next frame. Set to the "
        "cell width whenever the cells or corners change; can be edited afterwards.\n"
        "Recommended: 21 .. 61 px, with clear texture inside (edges, markers, speckle).\n"
        "Too small: too little texture -- the match jumps to similar-looking spots (noise, wrong matches).\n"
        "Too large: takes in background or parts that move / deform differently; slower."),
    "tmpl_h": (
        "Template height (px). Set to the cell height whenever the cells or corners change.\n"
        "Recommended: like Template width (21 .. 61 px, with clear texture inside).\n"
        "Too small: wrong matches on texture-poor patches.\n"
        "Too large: takes in background or parts that move differently; slower."),
    "search_w": (
        "How far (px, left / right) a point is searched for around where it was in the previous frame.\n"
        "Recommended: about 1.5 .. 2 x the largest motion BETWEEN TWO CONSECUTIVE frames (not over the whole "
        "test), e.g. 20 .. 60 px.\n"
        "Too small: in fast motion the point leaves the search range -- lost or matched wrongly.\n"
        "Too large: slower, and more chance to lock onto a similar-looking spot."),
    "search_h": (
        "Like Search width, up / down (px).\n"
        "Recommended: about 1.5 .. 2 x the largest vertical motion between two consecutive frames.\n"
        "Too small: points are lost in fast vertical motion.\n"
        "Too large: slower, more wrong matches."),
    "levels": (
        "Pyramid levels: the matcher first searches in a reduced image, then refines in finer ones (each "
        "level halves the image).\n"
        "Recommended: 3 (2 .. 4); keep the template at least about 8 px wide on the coarsest level "
        "(template / 2^(levels - 1)).\n"
        "Too small (1): a large motion needs a large search range -- slow.\n"
        "Too large: on the coarsest level the templates are only a few pixels -- unreliable coarse matches."),
    "min_corr": (
        "How similar a match must be to its template (0 .. 1). Below it the point counts as lost in that frame "
        "and is left out of the curve.\n"
        "Recommended: 0.5 (0.4 .. 0.7).\n"
        "Too small: wrong matches (e.g. a covered target matched to something else) are kept and become spikes.\n"
        "Too large: good points are dropped in changing light, blur or deformation -- gaps in the curve."),
    "fine_w": (
        "On the finer pyramid levels the match is only looked for within this many px (left / right) of the "
        "coarser level's result.\n"
        "Recommended: 4 (2 .. 6).\n"
        "Too small: an error of the coarser level cannot be corrected.\n"
        "Too large: slower, and a finer level may jump to another similar spot."),
    "fine_h": (
        "Like Fine radius w, up / down (px).\n"
        "Recommended: 4 (2 .. 6).\n"
        "Too small: coarse-level errors stay.\n"
        "Too large: slower; jumps to similar spots."),
    "sidelobe": (
        "For the reliability (sharpness) score of a match: peaks within this many px of the best match are "
        "ignored when the matcher looks for the second-best peak.\n"
        "Recommended: 2 (1 .. 3).\n"
        "Too small: the best peak's own shoulder counts as a competitor -- good matches look ambiguous.\n"
        "Too large: a really similar spot nearby is ignored -- ambiguous matches look reliable."),
    "method": (
        "Template matching score (OpenCV).\n"
        "Recommended: TM_CCOEFF_NORMED -- not affected by changes of brightness and contrast.\n"
        "TM_CCORR_NORMED is affected by brightness changes more; the TM_SQDIFF methods need steady lighting."),
    "subpixel": (
        "Refine every match to a fraction of a pixel.\n"
        "Recommended: on.\n"
        "Off: positions are whole pixels -- the curve has steps, which hurts small motions and fine sync."),
    "update_template": (
        "Re-cut each template from the frame where its point was last found.\n"
        "Recommended: off -- every template stays the one of the tracking reference frame (no drift).\n"
        "On: follows large rotation, deformation or lighting changes, but small errors add up (drift) over "
        "thousands of frames."),
    "track_parallel": (
        "How many cameras are tracked AT THE SAME TIME when you press Run all (the others wait in the queue "
        "and start as soon as one finishes). Tracking is slow mainly because thousands of images must be read "
        "and decoded; several cameras in parallel use more CPU cores and the disk at once. The worker "
        "processes for the points are shared among the cameras running. Empty = automatic: {auto} on this "
        "computer (about half of the CPU cores, at most 4).\n"
        "Recommended: empty (automatic); 1 when all image files are on ONE slow USB drive or network share.\n"
        "Too small (1): cameras one after another -- longer in total.\n"
        "Too large: more than the CPU cores / the disk can serve -- each camera slows down and the computer "
        "becomes sluggish; on one slow drive it can be slower overall."),
    # ── Signals ──
    "spike_window": (
        "Frames of the spike filter window (odd; an even number is raised by 1). Each frame is compared with "
        "the median of the window around it; a sudden jump in one camera only (e.g. a covered target) is "
        "replaced by that median.\n"
        "Recommended: at least 2 x (frames of the longest spike) + 1, and clearly fewer than the frames of "
        "half a loading cycle. 7 (the default) removes spikes of up to 3 frames.\n"
        "Too small: spikes longer than (window - 1) / 2 frames stay in the curve.\n"
        "Too large: sharp real peaks (few frames, e.g. a slow photo series) are cut off as 'spikes'. A red x "
        "on a real peak in the Motion plot means: window too large (or Spike threshold too small)."),
    "spike_k": (
        "A frame is a spike when it is more than this many robust sigmas away from the median of its window.\n"
        "Recommended: 6 (4 .. 8).\n"
        "Too small: real fast motion (peaks, reversals) is flagged and flattened.\n"
        "Too large: real spikes stay in the curve and can mislead the sync."),
    "activity_window_s": (
        "Length (s) of the moving window in which the signal's range is compared with the baseline noise to "
        "tell motion (loading block) from rest (hold). Empty = automatic (8 intervals or 1/300 of the "
        "recording).\n"
        "Recommended: empty; otherwise about a quarter of a loading cycle, and at least 5 frame intervals.\n"
        "Too small: noise makes holds flicker into short blocks, and blocks break into pieces.\n"
        "Too large: block starts / ends are found too early / late, and short holds disappear."),
    "sensitivity": (
        "How small a motion still counts as a loading block (green in the Motion plot). 1 = default.\n"
        "Recommended: 1 (0.5 .. 2).\n"
        "Too small: small cycles are not shaded green (blocks missing).\n"
        "Too large: holds with actuator / measurement noise are shaded green (holds counted as motion)."),
    "min_hold_s": (
        "Holds shorter than this (s) are merged into the surrounding block. Empty = 1.5 activity windows.\n"
        "Recommended: empty; otherwise somewhat shorter than the shortest real pause of the test.\n"
        "Too small: a short slow-down inside a block (e.g. at a peak) splits it into two blocks.\n"
        "Too large: real short pauses are ignored and two blocks become one (block links get harder)."),
    "min_block_s": (
        "Blocks shorter than this (s) are ignored. Empty = 1 activity window.\n"
        "Recommended: empty; otherwise shorter than the shortest real loading block.\n"
        "Too small: noise bursts or a bump of the camera count as blocks.\n"
        "Too large: short real blocks (e.g. one small cycle) are dropped."),
    # ── Coarse ──
    "jitter": (
        "Per-frame time map only: how much a camera's frame times may wander from a steady clock from one "
        "frame to the next, as a fraction of a frame interval (0.1 = a tenth of an interval).\n"
        "Recommended: 0.1 (0.05 .. 0.3) -- about the jitter seen in the Timing plot.\n"
        "Too small: the map stays nearly straight -- real jitter, missed frames and stalls are not followed.\n"
        "Too large: the map follows the noise of the motion comparison -- frame times wobble."),
    "max_offset": (
        "The first step finds each camera's start-time difference to the reference camera (global offset), "
        "searched within +- this many seconds. Empty = anywhere.\n"
        "Recommended: empty; or about twice the largest start-time difference you expect (e.g. 60 when the "
        "cameras were started within half a minute of each other).\n"
        "Too small: the true offset is outside the range -- the camera is linked wrongly.\n"
        "Too large / empty: a repeated pattern far away can be taken for the right place (then set this, or "
        "type an Offset guess for that camera)."),
    "anchor_window": (
        "Inside each loading block the camera is matched to the reference camera piece by piece: windows of "
        "about this length (s), one anchor (time pair) each. Empty = automatic (40 intervals or 1/30 of the "
        "recording).\n"
        "Recommended: empty; otherwise about 1 .. 3 loading cycles.\n"
        "Too small: a window without a full cycle matches poorly -- weak anchors, or anchors one cycle off.\n"
        "Too large: few anchors -- clock drift and stalls inside a block are followed less."),
    "coarse_min_corr": (
        "An anchor whose window matches the reference camera with a correlation below this (0 .. 1) is not "
        "trusted and not used for the time map (shown as unused in the table).\n"
        "Recommended: 0.5 (0.3 .. 0.8).\n"
        "Too small: poor anchors (e.g. matched one cycle off) bend the time map.\n"
        "Too large: too few anchors are left -- long stretches fall back to a straight line."),
    "peak_prom": (
        "Peaks as anchors: a peak (or valley) must rise at least this fraction of its loading block's range "
        "above its surroundings (0 .. 1). Peaks are timed between frames (a parabola through the top part of "
        "the peak).\n"
        "Recommended: 0.2 (0.1 .. 0.4).\n"
        "Too small: noise wiggles count as peaks -- many weak pairs, some of them wrong.\n"
        "Too large: the smaller cycles' peaks are not used -- fewer anchors."),
    "peak_tol": (
        "Peaks as anchors: a peak of this camera is paired only with a reference peak within this fraction "
        "of the typical peak spacing from where it is expected (after the block's rough alignment). Peaks "
        "without a partner are left out (hollow markers in the Motion plot).\n"
        "Recommended: 0.25 (0.15 .. 0.4).\n"
        "Too small: right pairs are refused when the rough alignment is off by a little -- fewer anchors.\n"
        "Too large: a peak can be paired with the neighbouring cycle's peak (half or one cycle off)."),
    # ── Files of loading blocks ──
    "blk_margin": (
        "Extra frames taken before and after every chosen block (the block limits are found automatically "
        "from the motion and can be a little tight).\n"
        "Recommended: 2 .. 5 for photo series; about half a second of frames for video.\n"
        "Too small (0): the first / last frames of slow motion at a block's start or end can be missed.\n"
        "Too large: frames of the holds before / after are included; blocks close together merge."),
    # ── Fine ──
    "fine_range": (
        "Search range of the extra stage-2 shift, in frame intervals (of the longer of the camera's and the "
        "reference camera's interval).\n"
        "Recommended: 1 (0.5 .. 2) -- stage 1 is normally within one interval.\n"
        "Too small: the true shift is outside the range -- the result sticks to the edge of the range.\n"
        "Too large: slower, and with repeating motion a shift of a whole cycle can win."),
    "fine_model": (
        "Triangulation only. Constant: one shift per camera. Rolling shutter: the shift changes linearly with "
        "the image row (vertical scan) or column (horizontal scan). Auto: vertical scan when the image is "
        "landscape (width >= height), horizontal when portrait (a camera mounted upright, video auto-rotated). "
        "Per-point: an independent shift for every point.\n"
        "Recommended: Auto.\n"
        "Simpler than needed (Constant with a rolling shutter): points high and low in the image keep a "
        "residual time error.\n"
        "More than needed (Per-point): every point's shift is estimated alone -- noisier, needs many good "
        "frames."),
}
_TIPS.update(MK_TIPS)                   # Markers tab


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _numbers(text: str) -> list[float]:
    """All numbers in a text (accepts pasted numpy / list output)."""
    return [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", text or "")]


def _new_camera(i: int) -> dict:
    return {
        "name": f"Camera {i + 1}", "paths": [], "interval": "", "prior": "nominal",
        "track": {"cells": "3 3", "tl": "", "lr": "", "tmpl_w": "31", "tmpl_h": "31",
                  "search_w": "48", "search_h": "48", "levels": "3", "method": "TM_CCOEFF_NORMED",
                  "min_corr": "0.5", "fine_w": "4", "fine_h": "4", "sidelobe": "2", "subpixel": True,
                  "update_template": False, "start": "1", "end": "", "ref": "1"},
        "offset": "", "links": "", "mirror": "auto",
        "signal_cells": None,               # {"mn": [M, N], "idx": [...]}: templates of the sync signal; None = all
        "blocks": "",                       # manual loading blocks, '120-340, 400-600' (frames, 1-based); '' = auto
        "peak_links": "",                   # typed peak links, '2.3:2.2' (block.peak of this : of the reference)
        "anchors_off": [],                  # ids of anchors switched off by the user, e.g. ['p2.3', 'w1.2']
        "cells": "", "cmat": "", "dist": "", "rvec": "", "tvec": "",
        "markers": [],                      # sync-marker regions (Markers tab, multicam_markers_ui.py)
    }


def _default_settings() -> dict:
    return {"signal": eng.SignalParams().to_dict(),
            "zero_cam": 0, "zero_frame": "1", "map_mode": "piecewise", "jitter": "0.1",
            "max_offset": "", "anchor_window": "", "min_corr": "0.5",
            "fine_method": "correlation", "fine_range": "1", "fine_model": "auto",
            "blk_scope": "selected", "blk_text": "all", "blk_margin": "0",
            "anchor_sources": ["windows", "peaks"], "peak_prom": "0.2", "peak_tol": "0.25",
            "markers": dict(MK_DEFAULTS)}


_HELP_TEXT = """
Multi-Camera Sync -- Help
=========================

Contents
  1. What this node is for
  2. Quick start
  3. Words used here
  4. Tabs
  5. Reading the plots
  6. When the automatic result is wrong
  7. Outputs
  8. Limits


1. WHAT THIS NODE IS FOR
------------------------
Several cameras film / photograph the same structural test, but they start
at different times and their frame rates are not exact (rate error, jitter,
missed frames, stalls). This node finds the time of every frame of every
camera on one common timeline (seconds after a time-zero frame you choose),
using the motion of the specimen that all cameras see. See the comment at
the top of multicam_sync_node.py for the full description of the problem.


2. QUICK START
--------------
 1. Cameras tab: Add video... / Add images... once per camera (or connect
    Image Sequence nodes to files_1 .. files_6). Type each camera's nominal
    interval: "59.94 fps", "60000/1001 fps", "2 s" or just "2" (seconds).
 2. Tracking tab: select a camera, press "Drag TL/BR in image" and drag a
    rectangle on the image around a part of the specimen that moves, press
    Run (or "Run all": several cameras are tracked at the same time). A
    small mesh (3 x 3) is enough. The first tracked frame should show the
    specimen at rest, before the test.
 3. Signals tab: check the motion plot: green bands = loading blocks found,
    red x = spikes removed. Adjust the sensitivity if blocks are missing or
    holds are counted as motion.
 4. Coarse sync tab: choose the time-zero frame (camera + frame, or click a
    frame in the plot and press "Use selected frame"). Switch the plot to
    "Common time (coarse)": linked blocks should line up vertically.
 5. Fine sync tab (optional): Correlation needs nothing more; Triangulation
    needs camera parameters and corresponding cells. Press Run fine sync.
 6. Results tab: press Apply. Only then do the output pins change. Export if
    needed.


3. WORDS USED HERE
------------------
camera, frame (1-based in the UI), frame interval (s) / frame rate (fps),
nominal frame interval, prior (a camera's own clock), time-zero frame,
reference camera (the camera of the time-zero frame), common timeline,
frame timestamp, time map, timing residual, sync signal, motion plot,
hold, loading block, cycle, peak, spike, lead-in / lead-out, block
correspondence, anchor, coarse sync (stage 1), fine sync (stage 2), sync
error. The node's source comment explains each one.


4. TABS
-------
Cameras    Sources, names, nominal interval, prior. "Prior: EXIF" reads the
           photos' date taken and refines it (Photo Timestamp Refine engine)
           -- it then already contains missed shots and stalls. The Camera
           menu at the top shows name (width x height, frames).
Tracking   Mesh settings as in the Mesh Template Track node. The template
           size follows the cell size whenever the cells or corners change
           (it can be edited afterwards). "Cameras at once": how many
           cameras are tracked at the same time (empty = automatic); each
           uses worker processes for its points and decodes image files
           ahead in parallel threads. A progress row per camera and the
           "Tracking details" box (processes, auto-tune, time per frame)
           show the run. Load / Save track file uses that node's .npz
           format.
Signals    Sync signal: sqrt(u^2+v^2) (default; never mirrored), u, v, or the
           principal direction. Signal templates: which templates (mesh
           cells) of the selected camera make its curve -- empty = all; or
           choose them in the Image / mesh view (Ctrl+click, Ctrl+drag).
           Loading blocks of the selected camera: type its blocks by hand
           as frame ranges ('120-340, 400-600'), or start from the ones in
           use ('Edit these'); 'Automatic' goes back.
           Files of loading blocks: pick the frames of some / all blocks
           (selected camera, or all cameras through the block links) and
           save their file list, copy them, move them, or move all OTHER
           files away. After a move the camera reads every frame from where
           it is now, so tracking results and timestamps stay valid. Spike filter, activity window, sensitivity,
           minimum hold / block durations (empty = automatic).
Coarse     Time-zero frame; time map mode (piecewise-linear = default, or
           per-frame); per camera: offset guess, block links, mirroring.
           Anchors from: correlation windows, peaks (paired with the
           reference camera's peaks, timed between frames; peaks without a
           partner are left out), block start / end. Peak links: pairs
           typed by hand ('2.3:2.2' = this camera's block 2 peak 3 = the
           reference's block 2 peak 2), or Ctrl+click a peak and then the
           matching reference peak in the Motion plot. Anchor table:
           double-click (or 'Switch off / on') to stop using an anchor.
Fine       Method, search range in frame intervals, shift model, camera
           parameters and corresponding cells (row,col of the mesh; the
           same number of cells, in the same order, for every camera).
Markers    Sync markers: a flashing lamp, a clock -- anything every camera
           sees change at the same instant. Per camera, 'Draw region' and
           drag a box around the marker in the Image / mesh view; give the
           same GROUP name to the regions of the same marker in every
           camera. Measure: change (mean |difference to the previous
           frame|, a peak whenever the region changes -- clocks), brightness
           (a lamp's on / off; events at rises and / or falls), or change /
           whole-frame change (cancels auto exposure). A marker that moves
           in the image (on the shake table) can follow an ANCHOR: 'Draw
           anchor' around a textured patch next to it that never changes
           its look. 'Compute' reads every frame once, in order, and keeps
           only the region values. Events = frames whose change is far
           above the baseline (Event threshold, in robust sigmas). The
           Markers plot shows every region; on the common timeline the
           events of one group should line up with the reference camera's
           (grey dashed lines). 'Check' lists, per group and camera, the
           paired events' time differences (mean / RMS / max, in seconds
           and frame intervals). An event in frame k means the change
           happened between frames k-1 and k: differences up to about one
           frame interval are expected. Partly covered clock digits do not
           matter -- only the moment the display changes is used.
           Output pins: marker_signals (list, one (frames, regions) array
           per camera), marker_events (N x 5: camera, group, region, frame
           (0-based), common time from the APPLIED timestamps, NaN before
           Apply), marker_names (group names; each camera's regions).
Results    Summary, Apply, export.


5. READING THE PLOTS
--------------------
Motion plot: one row per camera (the reference camera first). Green bands
= loading blocks (B1, B2 ...), red x = spikes. "markers" draws a dot on
every data point (tracked frame). "peaks": the peaks of every block,
numbered block.peak; lines join paired peaks to the reference camera's
(filled = used, hollow = not paired / not used). "edit block edges": drag a block's left /
right edge (dotted lines; the cursor turns into <->) to another frame --
that camera's blocks become hand-made (Signals tab). In that mode Shift+drag
over a stretch adds a block (e.g. motion that was not recognized) and
Shift+click inside a block removes it. Thin lines join the first
frames of corresponding blocks. In "Common time" they should be vertical.
The red line in the reference camera = the time-zero frame.
Click = select a frame, drag = pan, wheel = zoom (ctrl = x only, shift = y
only), double-click = reset.
Timing: top = frame interval of every camera (jitter, missed frames as
spikes up); bottom = timing residual (drift = slope, stall = step).
Fine cost: the cost against the extra shift (in frame intervals).
Image / mesh: the preview frame with the mesh region and every template
(blue), the mesh points (yellow) and the tracked points (red). The curve of
a camera in the Motion plot is the median of its tracked points in every
frame (lost points left out, spikes removed afterwards). To use only some
templates: Ctrl+click a template (on / off), Ctrl+drag over several (add),
Ctrl+Shift+drag (remove); chosen ones are orange, "Use all templates"
forgets the choice. Pick points that move like the specimen. Wheel =
zoom at the cursor, drag = pan, double-click or Fit = whole image. With
"Drag TL/BR in image" on: drag from a free spot = new region, drag the TL
or BR corner = move that corner (the cursor changes on a corner); right /
middle drag still pans; Esc or the button again ends it.

While tracking: the plots follow the frames tracked so far (updated every
few seconds; a view you zoomed or panned is kept). A file that cannot be
read (USB drive unplugged, network share down) is WAITED for: the camera's
lamp turns orange and says which file; tracking goes on by itself when the
file is back (Stop ends it). A file that is there but does not decode
counts as a bad frame and is skipped.

Autosave / resume: once the project has been saved, every tracked camera's
partial result is saved every 30 s (and at the end) to the folder
.impronode_autosave next to the project. If the program ends unexpectedly,
opening the project again offers the saved frames (a note, and a yellow
bar in this window): Resume continues tracking exactly where it stopped,
Load only uses the frames as they are, Discard deletes them. "Resume" in
the Tracking tab also continues a result that was stopped with Stop.

Long operations (Read EXIF, fine sync, Apply, export, loading / saving a
track file) run in the background; after 0.5 s a progress window shows
how far they are (e.g. 2233/9000) and offers Cancel. A slow preview update
shows a bar above the plots with Cancel.


6. WHEN THE AUTOMATIC RESULT IS WRONG
-------------------------------------
* Wrong global offset (blocks linked to the wrong blocks): type an offset
  guess (s) for that camera in the Coarse tab: common = camera time + offset.
* Wrong links: type them, e.g. "1:1, 2:2, 3:4" (block of this camera :
  block of the reference camera). "Edit these" copies the links in use
  into the box, so only the wrong pairs need changing.
* Mirrored view with u / v signals: set Mirror to "mirrored".
* Blocks split into pieces: raise "Min. hold"; holds seen as motion: lower
  the sensitivity.


7. OUTPUTS
----------
timestamps    (C, K) frame timestamps (s, common timeline); K = the longest
              camera; NaN beyond a camera's last frame
frame_counts  (C,) frames per camera
intervals     (C,) nominal frame interval per camera
fine_shift    (C,) stage-2 shift included in timestamps
point_shift   (C, Q) per-point stage-2 shifts (rolling shutter / per point)
active        (C, K) -1 not tracked, 0 hold, 1 loading block
signals       (C, K) sync signal (NaN where not tracked)
names         camera names, one per line


8. LIMITS
---------
* The reference camera's own clock (its prior) defines the timeline: its
  jitter is not removed (with photos, use Prior: EXIF).
* Holds carry no timing information; they follow the prior.
* Slow motion seen by a high-speed camera gives little timing information
  per frame; the per-frame mode then smooths more.
"""


# ══ Autosave of running tracking (no Tk) ════════════════════════════════════
#
# While a camera is tracked, its partial result is written every AUTOSAVE_S
# seconds (and once more at the end) to
#     <project folder>/.impronode_autosave/<project>__<node id>__<camera>.npz
# so a crash, a power cut or a closed program loses at most that much work.
# When the project is opened again, a file with more tracked frames than the
# project holds is offered for resuming. Without a saved project there is no
# place for it, so autosave is off until the project is saved.

def autosave_dir() -> Path | None:
    proj = get_project_file_path()
    return None if proj is None else proj.parent / AUTOSAVE_DIRNAME


def camera_signature(paths: list[str]) -> list:
    """Identifies a camera's files (names, not folders: a drive letter may change)."""
    if not paths:
        return [0, "", ""]
    return [len(paths), os.path.basename(paths[0]), os.path.basename(paths[-1])]


def autosave_path(node_id: str, sig: list) -> Path | None:
    d = autosave_dir()
    if d is None:
        return None
    h = hashlib.sha1(json.dumps(sig).encode("utf-8")).hexdigest()[:12]
    return d / f"{get_project_file_path().stem}__{node_id}__{h}.npz"


def snapshot_track(result: dict) -> dict:
    """Copies of a (possibly running) result. 'filled' is copied FIRST: the
    worker writes a frame's data before its flag, so every frame marked
    filled in the copy is complete."""
    filled = np.array(result["filled"], dtype=bool)
    return {"filled": filled, "points": np.array(result["points"]), "status": np.array(result["status"]),
            "confidence": np.array(result["confidence"])}


def write_autosave(path: Path, arrays: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as fh:                   # a file object: np.savez does not append ".npz"
        np.savez(fh, meta_json=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def read_autosave(path: Path, arrays: bool = True) -> tuple[dict, dict]:
    with np.load(str(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        data = {k: np.array(z[k]) for k in ("points", "status", "confidence", "filled")} if arrays else {}
    return meta, data


def find_autosaves(node_id: str) -> list[tuple[Path, dict]]:
    d = autosave_dir()
    if d is None or not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob(f"{get_project_file_path().stem}__{node_id}__*.npz")):
        try:
            out.append((f, read_autosave(f, arrays=False)[0]))
        except Exception:
            continue                              # half-written / foreign file
    return out


def _cfg_from_json(cfg: dict) -> dict:
    """A matcher configuration read back from JSON (lists -> tuples)."""
    out = dict(cfg)
    for k in ("template_size", "search_range", "fine_search_radius"):
        if isinstance(out.get(k), list):
            out[k] = tuple(out[k])
    return out


def _cfg_to_json(cfg: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}


class MultiCamSyncNode(MarkersMixin, BaseNode):
    """Frame timestamps of several cameras on one common timeline, from the specimen's motion."""

    NODE_TYPE = "multicam_sync"
    DISPLAY_NAME = "Multi-Camera Sync"
    CATEGORY = "process"
    SEARCH_KEYWORDS = ("synchronization", "sync", "multi camera", "time shift", "timestamp", "frame rate",
                       "fps", "jitter", "drift", "mesh tracking", "triangulation", "rolling shutter")
    NODE_WIDTH = 200
    NODE_HEIGHT = 120
    HELP_TEXT = _HELP_TEXT

    # ══ Construction ════════════════════════════════════════════════

    def __init__(self, node_id: str, canvas: tk.Canvas):
        super().__init__(node_id, canvas)
        self._cams: list[dict] = []
        self._settings: dict = _default_settings()
        self._pin_files: dict[int, list[str]] = {}
        self._sources: dict[int, tuple] = {}          # c -> (key, FrameSource)
        self._tracks: dict[int, dict] = {}            # c -> tracking result (Mesh Template Track layout)
        self._priors: dict[int, np.ndarray] = {}      # c -> EXIF-refined prior
        self._sizes: dict[int, tuple] = {}            # c -> (width, height)
        self._fps_hint: dict[int, str] = {}           # c -> "file: 59.94 fps" / "EXIF: median 2.002 s"
        # preview (trial) results
        self._eng_cams: list[int] = []                # engine index -> camera index
        self._series: list = []
        self._sigs: list = []
        self._coarse: eng.CoarseResult | None = None
        self._coarse_version = 0
        self._fine: dict[int, tuple] = {}             # c -> (coarse version, FineResult)
        self._preview_error = ""
        self._applied: dict | None = None             # arrays on the output pins
        self._preview_key = None                      # inputs of the current preview (see _adopt_preview)
        self._preview_gen = 0                         # newest preview computation (older ones are dropped)
        self._preview_job: dict | None = None         # running preview computation
        self._preview_dirty = False                   # a preview was requested while a task ran
        self._task: _Task | None = None               # running background job (progress dialog)
        self._runs: dict[int, dict] = {}              # c -> running tracking job {"result", "state"}
        self._run_queue: list[int] = []
        self._last_details = ""                       # text of the 'Tracking details' box
        self._details_done: dict[int, str] = {}       # c -> details of its last finished run
        self._resume_from: dict[int, dict] = {}       # c -> partial result a queued run continues
        self._recover: dict[int, tuple] = {}          # c -> (autosave file, meta) found at load
        self._autosave_lock = threading.Lock()
        self._autosave_written: dict[str, int] = {}   # file -> frames in it (an older save never wins)
        self._live_t = 0.0                            # last live preview while tracking
        self._last_preview_s = 0.0                    # how long the last preview took
        self._selected: tuple | None = None           # (camera, 0-based frame) clicked in the plot
        self._mk_results: dict[int, dict] = {}        # c -> sync-marker signals (Markers tab)
        self._mk_sel = None                           # selected marker region of the shown camera
        self._status_item = None
        self._reset_ui_refs()

    def _reset_ui_refs(self) -> None:
        self._cur = None                               # tk.IntVar: current camera
        self._vars: dict = {}
        self._cam_tree = None
        self._cam_combo = None
        self._mpl = {}                                 # view -> (Figure, FigureCanvasTkAgg)
        self._nav = {}
        self._views = None
        self._img_canvas = None
        self._img_cache = None                         # (camera, frame, PIL image)
        self._img_tk = None
        self._img_geom = None                          # (ox, oy, scale) of the image on the canvas
        self._img_view = None                          # None = fit to the canvas, else (ox, oy, scale)
        self._img_mode = "pan"                         # "pan" or "tlbr" (Drag TL/BR in image)
        self._tlbr_btn = None
        self._img_hint = None
        self._drag = None
        self._info_vars: dict = {}
        self._trees: dict = {}
        self._after_id = None
        self._poll_id = None
        self._task_poll_id = None
        self._task_dlg = None
        self._busy = None                              # preview "updating" bar (right side)
        self._run_rows = None                          # frame with one progress row per tracked camera
        self._run_widgets: dict = {}                   # c -> (progress bar, label)
        self._details_text = None
        self._recover_box = None
        self._help_popup = None
        self._loading_ui = False

    # ══ Pins ════════════════════════════════════════════════════════

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[PinDef(f"files_{i + 1}", PinType.STRING, f"files_{i + 1}", optional=True)
                    for i in range(N_FILE_PINS)],
            outputs=[
                PinDef("timestamps", PinType.ARRAY, "timestamps", dtype="float64"),
                PinDef("frame_counts", PinType.ARRAY, "frame_counts"),
                PinDef("intervals", PinType.ARRAY, "intervals", dtype="float64"),
                PinDef("fine_shift", PinType.ARRAY, "fine_shift", dtype="float64"),
                PinDef("point_shift", PinType.ARRAY, "point_shift", dtype="float64"),
                PinDef("active", PinType.ARRAY, "active"),
                PinDef("signals", PinType.ARRAY, "signals", dtype="float64"),
                PinDef("names", PinType.STRING, "names"),
                PinDef("marker_signals", PinType.ANY, "marker_signals"),
                PinDef("marker_events", PinType.ARRAY, "marker_events", dtype="float64"),
                PinDef("marker_names", PinType.STRING, "marker_names"),
            ],
        )

    # ══ Sources ═════════════════════════════════════════════════════

    @staticmethod
    def _normalize_files(value) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            value = value.ravel().tolist()
        if isinstance(value, (list, tuple)):
            out = [str(v) for v in value if str(v).strip()]
        else:
            out = [p.strip() for p in re.split(r"[\r\n;]+", str(value)) if p.strip()]
        return out or None

    @staticmethod
    def _resolve(path: str) -> str:
        p = Path(path).expanduser()
        if not p.is_absolute():
            base = get_project_directory()
            if base is not None:
                p = base / p
        return str(p)

    @staticmethod
    def _relative(path: str) -> str:
        base = get_project_directory()
        if base is None:
            return path
        try:
            return os.path.relpath(path, str(base))
        except ValueError:                 # another drive
            return path

    def _paths(self, c: int) -> list[str]:
        """Effective files of camera c: the pin's files if connected, else its own."""
        files = self._pin_files.get(c)
        if files is None:
            files = [self._resolve(p) for p in self._cams[c]["paths"]] if c < len(self._cams) else []
        out: list[str] = []
        for f in files:
            if os.path.isdir(f):
                names = sorted((n for n in os.listdir(f) if n.lower().endswith(IMAGE_EXTS)), key=_natural_key)
                out.extend(os.path.join(f, n) for n in names)
            else:
                out.append(f)
        return out

    @staticmethod
    def _kind(paths: list[str]) -> str:
        if len(paths) == 1 and paths[0].lower().endswith(VIDEO_EXTS):
            return "video"
        return "images" if paths else ""

    def _source(self, c: int):
        """FrameSource of camera c (opened once per file list), or None."""
        paths = self._paths(c)
        if not paths:
            return None
        key = tuple(paths)
        held = self._sources.get(c)
        if held is not None and held[0] == key:
            return held[1]
        if held is not None:
            try:
                held[1].close()
            except Exception:
                pass
        try:
            src = FrameSource(self._kind(paths), paths)
        except Exception as exc:
            self._preview_error = f"{self._cam_name(c)}: {exc}"
            return None
        self._sources[c] = (key, src)
        if src.reader is not None:
            self._sizes[c] = (src.reader.width, src.reader.height)
            if src.reader.fps > 0:
                self._fps_hint[c] = f"file: {src.reader.fps:.6g} fps"
        return src

    def _n_frames(self, c: int) -> int:
        src = self._source(c)
        return src.count() if src is not None else 0

    def _cam_label(self, c: int) -> str:
        """'GoPro1 (3840 x 2160, 8901 frames)' for the camera menus."""
        name = self._cam_name(c)
        paths = self._paths(c) if c < len(self._cams) else []
        if not paths:
            return f"{name} (no files)"
        size = self._probe_size(c)
        dims = f"{size[0]} x {size[1]}, " if size else ""
        return f"{name} ({dims}{self._n_frames(c)} frames)"

    def _probe_size(self, c: int):
        """Image size (width, height) without decoding an image: the video's
        header, or the first image file's header (EXIF orientation applied,
        as OpenCV does when it decodes the file)."""
        if c in self._sizes:
            return self._sizes[c]
        src = self._source(c)
        if src is None:
            return None
        if src.reader is not None:
            return self._sizes.get(c)
        try:
            from PIL import Image
            with Image.open(src.paths[0]) as im:
                w, h = im.size
                try:
                    if im.getexif().get(0x0112) in (5, 6, 7, 8):      # rotated by 90 degrees
                        w, h = h, w
                except Exception:
                    pass
        except Exception:
            return None
        self._sizes[c] = (int(w), int(h))
        return self._sizes[c]

    def _cam_name(self, c: int) -> str:
        if 0 <= c < len(self._cams):
            return self._cams[c].get("name") or f"Camera {c + 1}"
        return f"Camera {c + 1}"

    def _interval(self, c: int) -> float | None:
        return try_parse_interval(self._cams[c].get("interval", "")) if c < len(self._cams) else None

    # ══ Compute ═════════════════════════════════════════════════════

    def compute(self, inputs: dict) -> dict:
        changed = False
        for i in range(N_FILE_PINS):
            files = self._normalize_files(inputs.get(f"files_{i + 1}"))
            if files != self._pin_files.get(i):
                changed = True
                if files is None:
                    self._pin_files.pop(i, None)
                else:
                    self._pin_files[i] = files
        while len(self._cams) < (max(self._pin_files) + 1 if self._pin_files else 0):
            self._cams.append(_new_camera(len(self._cams)))
        if changed and self.is_inspector_open():
            self._refresh_camera_list()
            self._schedule_recompute()
        self._update_status()
        return self._outputs()

    def _outputs(self) -> dict:
        a = self._applied
        out = {}
        if a:
            out = {k: a[k] for k in ("timestamps", "frame_counts", "intervals", "fine_shift", "point_shift",
                                     "active", "signals")} | {"names": "\n".join(a.get("names", []))}
        return out | self._mk_outputs()

    # ══ Tracking results -> engine input ════════════════════════════

    def _track_of(self, c: int):
        """Camera c's tracking result: the RUNNING one while it is tracked (so
        plots follow the tracking), else the finished one."""
        run = self._runs.get(c)
        if run is not None and np.count_nonzero(run["result"]["filled"]) >= 1:
            return run["result"]
        return self._tracks.get(c)

    def _series_of(self, c: int) -> eng.CameraSeries | None:
        tr = self._track_of(c)
        dt = self._interval(c)
        if tr is None or dt is None:
            return None
        filled = np.asarray(tr["filled"], bool)
        if filled.sum() < 4:
            return None
        S, M, N = tr["points"].shape[:3]
        rows = np.flatnonzero(filled)
        n_frames = max(self._n_frames(c), int(tr["start"]) - 1 + S)
        prior = None
        if self._cams[c].get("prior") == "exif" and c in self._priors and len(self._priors[c]) == n_frames:
            prior = self._priors[c]
        return eng.CameraSeries(
            name=self._cam_name(c), n_frames=n_frames, dt_nom=dt,
            frames=int(tr["start"]) - 1 + rows,
            points=tr["points"][rows].reshape(len(rows), M * N, 2),
            status=tr["status"][rows].reshape(len(rows), M * N), prior=prior, image_size=self._sizes.get(c),
            signal_points=self._signal_idx(c, (M, N)), manual_blocks=self._manual_blocks(c))

    @staticmethod
    def parse_block_text(text: str) -> list[tuple[int, int]] | None:
        """'120-340, 400-600' (1-based frame numbers, inclusive) -> [(119, 339),
        (399, 599)] (0-based); '' -> None (automatic). ValueError if malformed."""
        text = (text or "").strip()
        if not text:
            return None
        out = []
        for item in re.split(r"[,;\s]+", text):
            if not item:
                continue
            m = re.fullmatch(r"(\d+)-(\d+)", item)
            if not m or int(m.group(1)) < 1 or int(m.group(2)) < int(m.group(1)):
                raise ValueError(f"'{item}' is not first-last (frame numbers, first <= last, e.g. 120-340)")
            out.append((int(m.group(1)) - 1, int(m.group(2)) - 1))
        return out

    @staticmethod
    def block_text(frames: np.ndarray, blocks: list) -> str:
        """Tracked-row blocks -> '120-340, 400-600' (1-based frame numbers)."""
        return ", ".join(f"{int(frames[a]) + 1}-{int(frames[b]) + 1}" for a, b in blocks)

    def _manual_blocks(self, c: int):
        try:
            return self.parse_block_text(self._cams[c].get("blocks", "")) if c < len(self._cams) else None
        except ValueError:
            return None                                    # invalid text: automatic (the box is red)

    def _signal_params(self) -> eng.SignalParams:
        return eng.SignalParams.from_dict(self._settings.get("signal"))

    @staticmethod
    def _float_or_none(text) -> float | None:
        try:
            v = float(str(text).strip())
            return v if np.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    def _coarse_params(self) -> eng.CoarseParams:
        s = self._settings
        zero_cam = int(s.get("zero_cam", 0))
        p = eng.CoarseParams(map_mode=s.get("map_mode", "piecewise"),
                             max_offset_s=self._float_or_none(s.get("max_offset")),
                             anchor_window_s=self._float_or_none(s.get("anchor_window")),
                             min_corr=self._float_or_none(s.get("min_corr")) or 0.5,
                             per_frame_jitter=self._float_or_none(s.get("jitter")) or 0.1)
        if zero_cam in self._eng_cams:
            p.zero_cam = self._eng_cams.index(zero_cam)
        try:
            p.zero_frame = max(0, int(str(s.get("zero_frame", "1")).strip()) - 1)
        except ValueError:
            p.zero_frame = 0
        p.anchor_sources = tuple(s.get("anchor_sources") or ("windows",))
        p.peak_prominence = self._float_or_none(s.get("peak_prom")) or 0.2
        p.peak_tol = self._float_or_none(s.get("peak_tol")) or 0.25
        for e, c in enumerate(self._eng_cams):
            cam = self._cams[c]
            try:
                typed = self.parse_peak_links(cam.get("peak_links", ""))
            except ValueError:
                typed = None
            if typed:
                p.manual_peak_links[e] = typed
            if cam.get("anchors_off"):
                p.anchors_off[e] = set(cam["anchors_off"])
            off = self._float_or_none(cam.get("offset"))
            if off is not None:
                p.manual_offset[e] = off
            links = self._parse_links(cam.get("links", ""))
            if links:
                p.manual_links[e] = links
            if cam.get("mirror") == "normal":
                p.sign[e] = 1
            elif cam.get("mirror") == "mirrored":
                p.sign[e] = -1
        return p

    @staticmethod
    def parse_peak_links(text: str) -> list | None:
        """'2.3:2.2, 3.1:3.1' (block.peak of this camera : block.peak of the
        reference camera, 1-based) -> [((1, 2), (1, 1)), ...] (0-based); None
        if empty; ValueError if malformed."""
        text = (text or "").strip()
        if not text:
            return None
        out = []
        for item in re.split(r"[,;\s]+", text):
            if not item:
                continue
            m = re.fullmatch(r"(\d+)\.(\d+):(\d+)\.(\d+)", item)
            if not m or min(int(g) for g in m.groups()) < 1:
                raise ValueError(f"'{item}' is not block.peak:block.peak (e.g. 2.3:2.2)")
            a, b, c, d = (int(g) - 1 for g in m.groups())
            out.append(((a, b), (c, d)))
        return out

    @staticmethod
    def _parse_links(text: str) -> list[tuple[int, int]] | None:
        """'1:1, 2:3' (1-based block numbers) -> [(0, 0), (1, 2)]; None if
        empty; ValueError if malformed."""
        text = (text or "").strip()
        if not text:
            return None
        out = []
        for item in re.split(r"[,;\s]+", text):
            if not item:
                continue
            m = re.fullmatch(r"(\d+):(\d+)", item)
            if not m or int(m.group(1)) < 1 or int(m.group(2)) < 1:
                raise ValueError(f"'{item}' is not block:block (e.g. 2:3)")
            out.append((int(m.group(1)) - 1, int(m.group(2)) - 1))
        return out

    def _preview_inputs(self) -> dict:
        """Everything the preview needs, collected in the Tk thread, so the
        computation itself (_compute_preview) can run in a worker thread."""
        self._preview_error = ""
        eng_cams, series = [], []
        for c in range(len(self._cams)):
            ser = self._series_of(c)
            if ser is not None:
                eng_cams.append(c)
                series.append(ser)
        snap = {"eng_cams": eng_cams, "series": series, "error": self._preview_error,
                "zero_cam": int(self._settings.get("zero_cam", 0)), "coarse_params": None}
        try:
            snap["sig_params"] = self._signal_params()
            if snap["zero_cam"] in eng_cams:
                held, self._eng_cams = self._eng_cams, eng_cams      # _coarse_params maps camera -> engine index
                try:
                    snap["coarse_params"] = self._coarse_params()
                finally:
                    self._eng_cams = held
        except Exception as exc:
            snap["error"] = f"{type(exc).__name__}: {exc}"
        tracks = tuple((c, id(t["points"]), int(np.count_nonzero(t["filled"])))
                       for c, t in ((c, self._track_of(c)) for c in range(len(self._cams))) if t is not None)
        priors = tuple((c, id(v)) for c, v in sorted(self._priors.items()))
        # What the preview and fine sync depend on: not the mesh settings (only a
        # new tracking result matters), not the number of cameras tracked at once.
        settings = {k: v for k, v in self._settings.items()
                    if k != "track_parallel" and not k.startswith("blk_")}
        cams = [{k: v for k, v in cam.items() if k != "track"} for cam in self._cams]
        snap["key"] = (json.dumps({"s": settings, "c": cams}, sort_keys=True, default=str),
                       tracks, priors, tuple(sorted(self._sizes.items())))
        return snap

    def _compute_preview(self, snap: dict) -> dict:
        """Signals + stage 1 (no Tk; may run in a worker thread)."""
        out = {"eng_cams": snap["eng_cams"], "series": snap["series"], "sigs": [], "coarse": None,
               "error": snap["error"], "key": snap["key"]}
        if "sig_params" not in snap:
            return out
        try:
            sp = snap["sig_params"]
            out["sigs"] = [eng.analyze_signal(ser, sp) for ser in snap["series"]]
            if snap["series"]:
                if snap["coarse_params"] is None:
                    out["error"] = (f"The time-zero camera ({self._cam_name(snap['zero_cam'])}) has no tracking "
                                    "result or no valid interval yet.")
                else:
                    use_sign = sp.component in ("u", "v", "principal")
                    out["coarse"] = eng.coarse_sync(snap["series"], out["sigs"], snap["coarse_params"], use_sign)
        except ValueError as exc:
            out["error"], out["coarse"] = str(exc), None
        except Exception as exc:                 # keep the inspector alive
            out["error"], out["coarse"] = f"{type(exc).__name__}: {exc}", None
        return out

    def _adopt_preview(self, pre: dict) -> None:
        """Make a computed preview the current one (Tk thread). The version
        only changes when the inputs changed, so fine-sync results computed
        for the same inputs stay current."""
        self._eng_cams, self._series, self._sigs = pre["eng_cams"], pre["series"], pre["sigs"]
        self._coarse, self._preview_error = pre["coarse"], pre["error"]
        if pre["key"] != self._preview_key:
            self._preview_key = pre["key"]
            self._coarse_version += 1

    def _recompute(self) -> None:
        """Signals + stage 1 for the current settings (the preview), here and now."""
        self._adopt_preview(self._compute_preview(self._preview_inputs()))

    def _final_times(self, e: int) -> np.ndarray:
        """Final frame timestamps of engine camera e (coarse + fine shift)."""
        cs = self._coarse.cams[e]
        fine = self._fine_of(self._eng_cams[e], current_only=False)
        return cs.t_all + (fine.shift if fine is not None else 0.0)

    def _fine_of(self, c: int, current_only: bool = True):
        held = self._fine.get(c)
        if held is None:
            return None
        if current_only and held[0] != self._coarse_version:
            return None
        return held[1]

    # ══ Stage 2 ═════════════════════════════════════════════════════

    def _camera_model(self, c: int) -> eng.CameraModel | None:
        cam = self._cams[c]
        K, d, r, t = (_numbers(cam.get(k, "")) for k in ("cmat", "dist", "rvec", "tvec"))
        if len(K) != 9 or len(r) != 3 or len(t) != 3 or len(d) not in (0, 4, 5, 8, 12, 14):
            return None
        return eng.CameraModel(np.array(K).reshape(3, 3), np.array(d or [0.0] * 5), np.array(r), np.array(t))

    def _shift_model(self, c: int) -> str:
        m = self._settings.get("fine_model", "auto")
        if m != "auto":
            return m
        w, h = self._sizes.get(c, (1, 0))
        return "vertical" if w >= h else "horizontal"

    def _compute_fine(self, pre: dict, task: _Task | None = None) -> tuple[dict, list[str]]:
        """Stage 2 for every camera but the reference, on the preview `pre`
        (see _compute_preview; no Tk, may run in a worker thread).
        Returns ({camera: FineResult}, messages)."""
        msgs: list[str] = []
        fine: dict = {}
        coarse, series, sigs, eng_cams = pre["coarse"], pre["series"], pre["sigs"], pre["eng_cams"]
        if coarse is None:
            return fine, [pre["error"] or "Stage 1 has no result yet."]
        method = self._settings.get("fine_method", "correlation")
        ref_e = coarse.ref
        ref_c = eng_cams[ref_e]
        if method == "none":
            return fine, ["Fine sync is off."]
        rng = self._float_or_none(self._settings.get("fine_range")) or 1.0
        sr, cr = sigs[ref_e], series[ref_e]
        t_ref = coarse.cams[ref_e].t_all[cr.frames]
        if method == "triangulation":
            K_ref = self._camera_model(ref_c)
            if K_ref is None:
                return fine, [f"{self._cam_name(ref_c)}: camera parameters missing or malformed."]
            try:
                idx_ref = self._cell_indices(ref_c)
            except ValueError as exc:
                return fine, [f"{self._cam_name(ref_c)}: {exc}"]
        todo = [e for e in range(len(eng_cams)) if e != ref_e]
        for i, e in enumerate(todo):
            c = eng_cams[e]
            if task is not None:
                task.progress(i, len(todo), f"Fine sync ({method}): {self._cam_name(c)}")
                task.check()
            cs, sc, ser = coarse.cams[e], sigs[e], series[e]
            t_c = cs.t_all[ser.frames]
            search = rng * max(ser.dt_nom, cr.dt_nom)
            try:
                if method == "correlation":
                    res = eng.fine_sync_correlation(t_ref, sr.x, sr.active, t_c, sc.x, cs.sign, search)
                else:
                    K_c = self._camera_model(c)
                    if K_c is None:
                        msgs.append(f"{self._cam_name(c)}: camera parameters missing or malformed; skipped.")
                        continue
                    idx_c = self._cell_indices(c)
                    if len(idx_c) != len(idx_ref) or not idx_c:
                        msgs.append(f"{self._cam_name(c)}: needs as many corresponding cells as the reference "
                                    f"camera ({len(idx_ref)}); skipped.")
                        continue
                    pts_r = cr.points[:, idx_ref]
                    pts_c = ser.points[:, idx_c]
                    model = self._shift_model(c)
                    coord = None
                    if model in ("vertical", "horizontal"):
                        size = self._sizes.get(c)
                        if size:
                            axis = 1 if model == "vertical" else 0          # image row (v) or column (u)
                            with np.errstate(all="ignore"):
                                coord = np.nanmean(pts_c[..., axis], axis=0) / size[axis] - 0.5
                        else:
                            msgs.append(f"{self._cam_name(c)}: image size unknown; constant shift used.")
                            model = "constant"
                    res = eng.fine_sync_triangulation(t_ref, pts_r, K_ref, t_c, pts_c, K_c, search, model,
                                                      coord, eval_mask=sr.active if sr.active.sum() >= 8 else None)
            except ValueError as exc:
                msgs.append(f"{self._cam_name(c)}: {exc}")
                continue
            fine[c] = res
            if res.message:
                msgs.append(f"{self._cam_name(c)}: {res.message}")
        return fine, msgs

    def _cell_indices(self, c: int) -> list[int]:
        tr = self._track_of(c)
        if tr is None:
            raise ValueError("no tracking result")
        N = tr["points"].shape[2]
        return eng.parse_cells(self._cams[c].get("cells", ""), N)

    # ══ Apply / export ══════════════════════════════════════════════

    def _build_result(self) -> dict | None:
        """Arrays for the output pins from the current preview."""
        if self._coarse is None:
            return None
        C = len(self._cams)
        counts = np.zeros(C, np.int64)
        times = {}
        for e, c in enumerate(self._eng_cams):
            times[c] = self._final_times(e)
            counts[c] = len(times[c])
        K = int(counts.max()) if C else 0
        ts = np.full((C, K), np.nan)
        active = np.full((C, K), -1, np.int8)
        signals = np.full((C, K), np.nan)
        intervals = np.full(C, np.nan)
        fine_shift = np.zeros(C)
        q_max = 0
        for c in times:
            res = self._fine_of(c, current_only=False)
            if res is not None:
                q_max = max(q_max, len(res.point_shift))
        point_shift = np.full((C, q_max), np.nan)
        for e, c in enumerate(self._eng_cams):
            ts[c, :counts[c]] = times[c]
            ser, sig = self._series[e], self._sigs[e]
            active[c, ser.frames] = sig.active.astype(np.int8)
            signals[c, ser.frames] = sig.x
            intervals[c] = ser.dt_nom
            res = self._fine_of(c, current_only=False)
            if res is not None:
                fine_shift[c] = res.shift
                point_shift[c, :len(res.point_shift)] = res.point_shift
        for c in range(C):
            if np.isnan(intervals[c]) and self._interval(c) is not None:
                intervals[c] = self._interval(c)
        return {"timestamps": ts, "frame_counts": counts, "intervals": intervals, "fine_shift": fine_shift,
                "point_shift": point_shift, "active": active, "signals": signals,
                "names": [self._cam_name(c) for c in range(C)],
                "files": [self._paths(c) for c in range(C)]}

    def _on_apply(self) -> None:
        snap = self._preview_inputs()
        self._run_task("Apply", lambda task: self._compute_preview(snap), self._finish_apply)

    def _finish_apply(self, pre: dict) -> None:
        self._adopt_preview(pre)
        res = self._build_result()
        if res is None:
            self._warn(self._preview_error or "Nothing to apply yet: track at least the time-zero camera.")
            return
        stale = [self._cam_name(c) for c in self._fine if self._fine_of(c) is None]
        if stale:
            messagebox.showinfo(self.DISPLAY_NAME, "The fine-sync shifts of " + ", ".join(stale) +
                                " were computed before the last change and are applied as they are. "
                                "Run fine sync again to update them.", parent=self._inspector_win)
        self._applied = res
        self._update_status()
        self._redraw_all()
        if self._request_downstream is not None:
            self._request_downstream(self.node_id)

    def _export(self, ext: str) -> None:
        a = self._applied
        if not a:
            self._warn("Nothing applied yet: press Apply first.")
            return
        path = self.ask_save_as_filename(parent=self._inspector_win, title=f"Export .{ext}",
                                         defaultextension=f".{ext}",
                                         filetypes=[(ext.upper(), f"*.{ext}"), ("All files", "*.*")])
        if not path:
            return

        def work(task: _Task):
            task.progress(0, 0, f"Writing {os.path.basename(path)}")
            export_result(a, path, progress=lambda d, n: task.progress(d, n, f"Writing {os.path.basename(path)}"))
        self._run_task(f"Export .{ext}", work, lambda _r: None, error_title="Export failed")

    # ══ Serialization ═══════════════════════════════════════════════

    def get_params(self) -> dict:
        cams = []
        for c, cam in enumerate(self._cams):
            d = json.loads(json.dumps(cam))
            d["paths"] = [self._relative(self._resolve(p)) for p in cam["paths"]]
            tr = self._tracks.get(c)
            if tr is not None:
                d["track_data"] = project_data.put_arrays(self, f"track_{c}", {
                    "points": tr["points"], "status": tr["status"], "confidence": tr["confidence"],
                    "filled": tr["filled"]})
                d["track_meta"] = {"start": int(tr["start"]), "ref": tr.get("ref"),
                                   "mesh": [int(tr["mesh"][0]), int(tr["mesh"][1])] + [float(v) for v in tr["mesh"][2:]]}
                if tr.get("run_cfg"):
                    d["track_meta"]["run_cfg"] = tr["run_cfg"]
            if c in self._priors:
                d["prior_data"] = project_data.put_array(self, f"prior_{c}", self._priors[c])
            if c in self._sizes:
                d["image_size"] = list(self._sizes[c])
            mk = self._mk_results.get(c)
            if mk is not None:
                d["markers_data"] = project_data.put_arrays(self, f"markers_{c}", {
                    "values": mk["values"], "shift": mk["shift"], "corr": mk["corr"]})
                d["markers_key"] = mk["key"]
            cams.append(d)
        params = {"cameras": cams, "settings": json.loads(json.dumps(self._settings))}
        if self._applied:
            arrays = {k: v for k, v in self._applied.items() if isinstance(v, np.ndarray)}
            params["applied_data"] = project_data.put_arrays(self, "applied", arrays)
            params["applied_names"] = list(self._applied.get("names", []))
        return params

    def set_params(self, params: dict) -> None:
        params = params or {}
        self._cams, self._tracks, self._priors, self._sizes = [], {}, {}, {}
        self._mk_results = {}
        for c, d in enumerate(params.get("cameras") or []):
            cam = _new_camera(c)
            for k, v in d.items():
                if k == "track" and isinstance(v, dict):
                    cam["track"].update(v)
                elif k in cam:
                    cam[k] = v
            self._cams.append(cam)
            arrays = project_data.get_arrays(d.get("track_data"))
            meta = d.get("track_meta") or {}
            if arrays and meta.get("mesh"):
                self._tracks[c] = {"points": arrays["points"], "status": arrays["status"],
                                   "confidence": arrays["confidence"],
                                   "filled": arrays["filled"].astype(bool), "start": int(meta.get("start", 1)),
                                   "ref": meta.get("ref"), "mesh": tuple(meta["mesh"]),
                                   "run_cfg": meta.get("run_cfg")}
            prior = project_data.get_array(d.get("prior_data"))
            if prior is not None:
                self._priors[c] = np.asarray(prior, np.float64)
            if d.get("image_size"):
                self._sizes[c] = tuple(int(v) for v in d["image_size"])
            mk = project_data.get_arrays(d.get("markers_data"))
            if mk and d.get("markers_key"):
                self._mk_results[c] = {"key": d["markers_key"], "values": mk["values"], "shift": mk["shift"],
                                       "corr": mk["corr"]}
        self._settings = _default_settings()
        for k, v in (params.get("settings") or {}).items():
            self._settings[k] = v
        self._mk_settings()                          # projects saved before the Markers tab
        arrays = project_data.get_arrays(params.get("applied_data"))
        if arrays:
            self._applied = dict(arrays)
            self._applied["names"] = list(params.get("applied_names") or [])
        self._scan_autosaves()
        self._update_status()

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
            x + w / 2, y + h - 18, text=self._status_text(), fill="#555555", font=("Arial", 7),
            justify="center", tags=(self.node_id,))
        self._canvas_items.append(self._status_item)

    def on_resize(self, old_width, old_height, new_width, new_height) -> None:
        if self._status_item is not None:
            self.canvas.coords(self._status_item, self.x + new_width / 2, self.y + new_height - 18)

    def _status_text(self) -> str:
        n = len(self._cams)
        tracked = len(self._tracks)
        txt = f"{n} camera(s), {tracked} tracked"
        txt += "\napplied" if self._applied else "\nnot applied"
        if self._runs:
            waiting = sum(1 for r in self._runs.values() if r["state"]["info"].get("waiting"))
            txt += (f"\nWAITING for {waiting} unreachable file(s)" if waiting
                    else f"\ntracking {len(self._runs)} camera(s)...")
        elif self._recover:
            txt += "\ninterrupted tracking found:\nopen to resume"
        return txt

    def _update_status(self) -> None:
        if self._status_item is not None:
            try:
                self.canvas.itemconfig(self._status_item, text=self._status_text())
            except tk.TclError:
                pass

    # ══ Inspector: frame ════════════════════════════════════════════

    def build_inspector(self, parent: tk.Frame) -> None:
        win = self._inspector_win
        if win is not None:
            win.geometry("1400x860")
            for seq in ("<Control-h>", "<Control-H>"):
                win.bind(seq, lambda _e: self._open_help())
        apply_notebook_tab_style(parent)
        self._loading_ui = True
        self._cur = tk.IntVar(master=parent, value=0)

        panes = tk.PanedWindow(parent, orient=tk.HORIZONTAL, sashwidth=6, sashrelief=tk.RAISED, showhandle=True)
        panes.pack(fill="both", expand=True)
        left = tk.Frame(panes)
        right = tk.Frame(panes, bg="#ffffff")
        panes.add(left, width=500, minsize=380)
        panes.add(right, minsize=480)

        top = tk.Frame(left)
        top.pack(fill="x", padx=4, pady=(2, 4))
        tk.Label(top, text="Camera:", font=("Arial", 9, "bold")).pack(side="left")
        self._cam_combo = ttk.Combobox(top, state="readonly", width=20)
        self._cam_combo.pack(side="left", padx=4)
        self._cam_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_camera_selected(self._cam_combo.current()))
        add_tooltip(self._cam_combo, "The camera whose settings the Cameras, Tracking, Coarse and Fine tabs show: "
                                     "name (image width x height, number of frames). Also selected by clicking a "
                                     "row of the camera list.")
        help_btn = tk.Button(top, text="Help (Ctrl+H)", command=self._open_help)
        help_btn.pack(side="right")
        add_tooltip(help_btn, "Open the help: quick start, words used, tabs, plots, corrections, outputs.")
        tip_var = tooltip_toggle_var(top)
        tip_box = tk.Checkbutton(top, text="tooltips", variable=tip_var, font=("Arial", 8),
                                 command=lambda: set_tooltips_enabled(tip_var.get()))
        tip_box.pack(side="right", padx=(0, 4))
        self._cam_combo.pack_forget()                    # the menu takes the width left by the buttons
        self._cam_combo.pack(side="left", padx=4, fill="x", expand=True)
        add_tooltip(tip_box, "Show these help boxes when the mouse rests on a control or its label. Untick it when "
                             "they cover something you need to see. Applies to all nodes and is remembered.")
        lab = top.winfo_children()[0]
        add_tooltip(lab, "The camera whose settings the Cameras, Tracking, Coarse and Fine tabs show.",
                     name=f"{self.NODE_TYPE}__camera_menu_label")

        self._recover_box = tk.Frame(left, bg="#fff3cd", highlightbackground="#e0b000", highlightthickness=1)
        nb = ttk.Notebook(left)
        nb.pack(fill="both", expand=True)
        self._left_nb = nb
        self._tabs = {}
        for key, title in (("cams", "Cameras"), ("track", "Tracking"), ("signal", "Signals"),
                           ("coarse", "Coarse"), ("fine", "Fine"), ("markers", "Markers"), ("result", "Results")):
            f = tk.Frame(nb)
            nb.add(f, text=title)
            self._tabs[key] = self._make_scrollable(f)
        nb.bind("<<NotebookTabChanged>>", lambda _e: self._on_tab_changed(nb))
        self._left_nb = nb

        self._build_cameras_tab(self._tabs["cams"])
        self._build_tracking_tab(self._tabs["track"])
        self._build_signal_tab(self._tabs["signal"])
        self._build_coarse_tab(self._tabs["coarse"])
        self._build_fine_tab(self._tabs["fine"])
        self._build_markers_tab(self._tabs["markers"])
        self._build_result_tab(self._tabs["result"])
        self._build_views(right)
        self._tip_row_labels(parent)

        self._loading_ui = False
        self._refresh_camera_list()
        self._on_camera_selected(0)
        self._update_recover_ui()
        self._update_run_ui()
        self._recompute_and_redraw()

    def close_inspector(self) -> None:
        for attr in ("_after_id", "_task_poll_id"):
            aid = getattr(self, attr, None)
            if aid is not None:
                try:
                    self.canvas.after_cancel(aid)
                except Exception:
                    pass
        self._preview_gen += 1                    # a running preview computation is dropped
        self._preview_job = None
        if self._task is not None:                # its result would need the inspector
            self._task.cancel_event.set()
            self._task = None
        self._close_task_dialog()
        popup = self._help_popup
        super().close_inspector()
        poll = self._poll_id
        self._reset_ui_refs()
        self._poll_id = poll                      # a running track keeps being polled
        if popup is not None:
            try:
                popup.destroy()
            except Exception:
                pass

    def on_destroy(self) -> None:
        self._run_queue = []
        for run in self._runs.values():
            run["state"]["cancel"].set()
        if self._task is not None:
            self._task.cancel_event.set()
        for _key, src in self._sources.values():
            try:
                src.close()
            except Exception:
                pass
        super().on_destroy()

    @staticmethod
    def _tip_row_labels(container) -> None:
        """A label in front of a control ('Cameras at once:' + its box) gets
        the control's tooltip: users rest the mouse on the words, not only on
        the box."""
        stack = [container]
        while stack:
            w = stack.pop()
            kids = w.winfo_children()
            stack.extend(kids)
            if not kids or kids[0].winfo_class() != "Label" or getattr(kids[0], "_impronode_tooltip", None):
                continue
            src = next((getattr(k, "_impronode_tooltip", None) for k in kids[1:]
                        if getattr(k, "_impronode_tooltip", None) is not None), None)
            if src is not None:
                add_tooltip(kids[0], src.text, name=(src.name + "_label") if src.name else None)

    @staticmethod
    def _make_scrollable(parent: tk.Frame) -> tk.Frame:
        canvas = tk.Canvas(parent, highlightthickness=0)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas)
        wid = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(wid, width=e.width))
        return inner

    def _section(self, parent, title: str, tip: str) -> tk.LabelFrame:
        f = tk.LabelFrame(parent, text=title, font=("Arial", 9, "bold"), padx=6, pady=4)
        f.pack(fill="x", padx=4, pady=4)
        add_tooltip(f, tip, name=f"{self.NODE_TYPE}__{re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')}_section")
        return f

    @staticmethod
    def _row(parent, label: str, width: int = 18) -> tk.Frame:
        row = tk.Frame(parent)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=label, width=width, anchor="w", font=("Arial", 9)).pack(side="left")
        return row

    def _entry(self, parent, key: str, label: str, tip: str, width: int = 12, on_change=None,
               validate=None) -> tk.Entry:
        """A labelled entry bound to self._vars[key]. validate(text) -> bool
        paints invalid text red."""
        row = self._row(parent, label)
        var = tk.StringVar(master=parent)
        self._vars[key] = var
        e = tk.Entry(row, textvariable=var, width=width)
        e.pack(side="left", fill="x", expand=True)
        add_tooltip(e, tip, name=f"{self.NODE_TYPE}__{key}_entry")

        def changed(*_):
            if validate is not None:
                e.configure(bg=VALID_BG if validate(var.get()) else INVALID_BG)
            if not self._loading_ui and on_change is not None:
                on_change()
        var.trace_add("write", changed)
        return e

    def _interval_entry(self, parent, key: str, label: str, tip: str, on_change) -> None:
        """Interval / rate entry: arithmetic allowed, unit s / ms / fps / Hz
        (none = seconds); the parsed interval is shown next to it; invalid
        text turns the box red and the label 'invalid'; empty = '---'."""
        row = self._row(parent, label)
        var = tk.StringVar(master=parent)
        self._vars[key] = var
        e = tk.Entry(row, textvariable=var, width=18)
        e.pack(side="left")
        lab = tk.Label(row, text="---", font=("Arial", 8), fg="#555555", anchor="w")
        lab.pack(side="left", padx=4, fill="x", expand=True)
        add_tooltip(e, tip, name=f"{self.NODE_TYPE}__{key}_entry")
        add_tooltip(lab, "The interval the text means, in seconds, and the same as a frame rate.",
                    name=f"{self.NODE_TYPE}__{key}_parsed_label")

        def changed(*_):
            text = var.get().strip()
            v = try_parse_interval(text)
            if not text:
                e.configure(bg=VALID_BG)
                lab.configure(text="---", fg="#555555")
            elif v is None:
                e.configure(bg=INVALID_BG)
                lab.configure(text="invalid", fg="#c62828")
            else:
                e.configure(bg=VALID_BG)
                lab.configure(text=describe_interval(v), fg="#1f4e8c")
            if not self._loading_ui:
                on_change()
        var.trace_add("write", changed)
        self._vars[key + "__refresh"] = changed

    def _info(self, parent, key: str, tip: str, mono: bool = False) -> tk.Label:
        var = tk.StringVar(master=parent, value="")
        self._info_vars[key] = var
        lab = tk.Label(parent, textvariable=var, justify="left", anchor="w", wraplength=430,
                       font=("Consolas", 8) if mono else ("Arial", 8), fg="#333333")
        lab.pack(fill="x", pady=2)
        add_tooltip(lab, tip, name=f"{self.NODE_TYPE}__{key}_label")
        return lab

    def _set_info(self, key: str, text: str) -> None:
        var = self._info_vars.get(key)
        if var is not None:
            var.set(text)

    def _button(self, parent, text: str, cmd, tip: str, side="left") -> tk.Button:
        b = tk.Button(parent, text=text, command=cmd, font=("Arial", 9))
        b.pack(side=side, padx=2, pady=2)
        add_tooltip(b, tip)
        return b

    def _cur_cam(self) -> int:
        try:
            return int(self._cur.get()) if self._cur is not None else 0
        except tk.TclError:
            return 0

    # ══ Tab 1: cameras ══════════════════════════════════════════════

    def _build_cameras_tab(self, f: tk.Frame) -> None:
        s = self._section(f, "Image sequences", "One row per camera. Add a video file or image files per camera, or "
                                                "connect Image Sequence nodes to the files_1 .. files_6 pins (a "
                                                "connected pin replaces the camera's own files).")
        cols = (("name", "camera", 110), ("kind", "kind", 56), ("frames", "frames", 60), ("interval", "interval", 120),
                ("track", "tracked", 70))
        tree = ttk.Treeview(s, columns=[c for c, _t, _w in cols], show="headings", height=6, selectmode="browse")
        for c, t, w in cols:
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="w")
        tree.pack(fill="x")
        tree.bind("<<TreeviewSelect>>", lambda _e: self._on_tree_select())
        add_tooltip(tree, "Cameras: name, video / images, number of frames, nominal interval, and how many frames are "
                          "tracked. Select a row to edit that camera.")
        self._cam_tree = tree
        row = tk.Frame(s)
        row.pack(fill="x")
        self._button(row, "Add video...", self._add_video, "Add a camera from one video file (mp4, mov, avi, ...).")
        self._button(row, "Add images...", self._add_images, "Add a camera from image files (choose all files of "
                                                             "the sequence; they are sorted by name).")
        self._button(row, "Add folder...", self._add_folder, "Add a camera from all image files of a folder. The "
                                                             "camera is named after the folder (e.g. 'GoPro1'); "
                                                             "rename it below if needed.")
        row2 = tk.Frame(s)
        row2.pack(fill="x")
        self._button(row2, "Replace files...", self._replace_files, "Choose other files for the selected camera "
                                                                    "(its settings are kept, its tracking result "
                                                                    "is cleared).")
        self._button(row2, "Remove", self._remove_camera, "Remove the selected camera with its tracking result.")
        self._button(row2, "Up", lambda: self._move_camera(-1), "Move the selected camera up in the list.")
        self._button(row2, "Down", lambda: self._move_camera(1), "Move the selected camera down in the list.")

        s2 = self._section(f, "Selected camera", "Settings of the camera selected above.")
        self._entry(s2, "cam_name", "Name:", "A name for this camera, used in plots, tables and exports.", width=24,
                    on_change=lambda: self._set_cam_field("name", self._vars["cam_name"].get(), redraw=True))
        self._interval_entry(s2, "cam_interval", "Nominal interval:",
                             "The camera's nominal frame interval or frame rate. Arithmetic is allowed. Examples: "
                             "'2' or '2 s' (seconds), '500 ms', '59.94 fps', '60000/1001 fps', "
                             "'(90000-30000)/(2000-1000+1) fps', '30 Hz'. Without a unit the value is an interval "
                             "in seconds.",
                             on_change=lambda: self._set_cam_field("interval", self._vars["cam_interval"].get(),
                                                                   redraw=True))
        row = self._row(s2, "Guess:")
        self._vars["guess"] = tk.StringVar(master=f, value="")
        lab = tk.Label(row, textvariable=self._vars["guess"], font=("Arial", 8), fg="#555555", anchor="w")
        lab.pack(side="left", fill="x", expand=True)
        add_tooltip(lab, "What the files suggest: the frame rate in the video file, or the median interval of the "
                         "photos' EXIF date taken (after 'Read EXIF').")
        self._button(row, "Use", self._use_guess, "Copy the guess into the nominal interval.", side="right")
        row = self._row(s2, "Prior:")
        self._vars["prior"] = tk.StringVar(master=f, value="nominal")
        for val, txt in (("nominal", "nominal interval"), ("exif", "EXIF date taken")):
            rb = tk.Radiobutton(row, text=txt, value=val, variable=self._vars["prior"], font=("Arial", 9),
                                command=lambda: self._set_cam_field("prior", self._vars["prior"].get(), redraw=True))
            rb.pack(side="left")
            add_tooltip(rb, "nominal: frame k is at k x nominal interval in the camera's own clock. EXIF: the photos' "
                            "date taken, refined by the Photo Timestamp Refine engine (whole-second records "
                            "become precise; missed shots and stalls are included). Image files only; press "
                            "'Read EXIF' first.")
        row = tk.Frame(s2)
        row.pack(fill="x")
        self._button(row, "Read EXIF", self._read_exif, "Read the date taken of the selected camera's photos "
                                                        "(file headers only) and refine it into a prior.")
        self._info(s2, "cam_info", "Source of the selected camera: files, frames, image size, prior.", mono=True)

    def _refresh_camera_list(self) -> None:
        tree = self._cam_tree
        names = [self._cam_label(c) for c in range(len(self._cams))]
        if self._cam_combo is not None:
            self._cam_combo.configure(values=names)
            cur = self._cur_cam()
            if names:
                self._cam_combo.current(min(cur, len(names) - 1))
            else:
                self._cam_combo.set("")
        if tree is None:
            return
        tree.delete(*tree.get_children())
        for c in range(len(self._cams)):
            paths = self._paths(c)
            kind = self._kind(paths) + (" (pin)" if c in self._pin_files else "")
            n = self._n_frames(c) if paths else 0
            dt = self._interval(c)
            tracked = self._tracked_text(c)
            tree.insert("", "end", iid=str(c), values=(self._cam_name(c), kind, n,
                                                       format_interval(dt) if dt else "?", tracked))
        cur = self._cur_cam()
        if str(cur) in tree.get_children():
            tree.selection_set(str(cur))
        for combo in (self._vars.get("zero_cam_combo"),):
            if combo is not None:
                combo.configure(values=names)
                zc = int(self._settings.get("zero_cam", 0))
                if names:
                    combo.current(min(zc, len(names) - 1))

    def _tracked_text(self, c: int) -> str:
        tr = self._track_of(c)
        if tr is None:
            return "-"
        n = int(np.count_nonzero(tr["filled"]))
        return f"{n}/{len(tr['filled'])}" if n < len(tr["filled"]) else str(n)

    def _update_tracked_column(self) -> None:
        tree = self._cam_tree
        if tree is None:
            return
        try:
            for c in range(len(self._cams)):
                if str(c) in tree.get_children():
                    tree.set(str(c), "track", self._tracked_text(c))
        except tk.TclError:
            pass

    def _on_tree_select(self) -> None:
        sel = self._cam_tree.selection()
        if sel and int(sel[0]) != self._cur_cam():
            self._on_camera_selected(int(sel[0]))

    def _on_camera_selected(self, c: int) -> None:
        if c is None or c < 0 or c >= len(self._cams):
            c = 0
        if self._cur is None:
            return
        self._cur.set(c)
        self._loading_ui = True
        try:
            if self._cams:
                cam = self._cams[c]
                self._vars["cam_name"].set(cam.get("name", ""))
                self._vars["cam_interval"].set(cam.get("interval", ""))
                self._vars["cam_interval__refresh"]()
                self._vars["prior"].set(cam.get("prior", "nominal"))
                for key, var in self._vars.items():
                    if key.startswith("trk_"):
                        val = cam["track"].get(key[4:], "")
                        var.set(val if not isinstance(var, tk.StringVar) else str(val))
                for key in ("offset", "links", "cells", "cmat", "dist", "rvec", "tvec", "blocks", "peak_links"):
                    self._vars["cam_" + key].set(cam.get(key, ""))
                self._show_signal_cells_text(c)
                self._vars["cam_mirror"].set(cam.get("mirror", "auto"))
            if self._cam_combo is not None and self._cams:
                self._cam_combo.current(c)
            if self._cam_tree is not None and str(c) in self._cam_tree.get_children():
                self._cam_tree.selection_set(str(c))
        finally:
            self._loading_ui = False
        self._img_cache = None
        self._update_cam_texts()
        self._redraw_image()
        self._update_track_texts()
        self._update_blocks_in_use()
        self._update_coarse_texts()
        if self._trees.get("markers") is not None:
            self._mk_sel = None
            self._mk_refresh_list()

    def _set_cam_field(self, key: str, value, redraw: bool = False) -> None:
        if self._loading_ui or not self._cams:
            return
        c = self._cur_cam()
        self._cams[c][key] = value
        if key in ("name", "interval"):
            self._refresh_camera_list()
        self._update_cam_texts()
        if redraw:
            self._schedule_recompute()

    def _add_camera(self, paths: list[str], name: str | None = None) -> None:
        """Add a camera; `name` replaces the default 'Camera N' (made unique
        with ' (2)', ' (3)' ... if another camera has it)."""
        if not paths:
            return
        c = len(self._cams)
        cam = _new_camera(c)
        cam["paths"] = list(paths)
        if name:
            taken = {self._cam_name(i) for i in range(c)}
            unique, k = name, 2
            while unique in taken:
                unique, k = f"{name} ({k})", k + 1
            cam["name"] = unique
        self._cams.append(cam)
        if self._kind(paths) == "video":
            src = self._source(c)
            if src is not None and src.reader is not None and src.reader.fps > 0:
                cam["interval"] = format_interval(1.0 / src.reader.fps)
        self._refresh_camera_list()
        self._on_camera_selected(c)
        self._update_status()
        self._schedule_recompute()

    def _add_video(self) -> None:
        exts = " ".join("*" + e for e in VIDEO_EXTS)
        path = self.ask_open_filename(parent=self._inspector_win, title="Select a video",
                                      filetypes=[("Video", exts), ("All files", "*.*")])
        if path:
            self._add_camera([path])

    def _add_images(self) -> None:
        exts = " ".join("*" + e for e in IMAGE_EXTS)
        paths = self.ask_open_filenames(parent=self._inspector_win, title="Select the image files of one camera",
                                        filetypes=[("Images", exts), ("All files", "*.*")])
        if paths:
            self._add_camera(sorted(paths, key=lambda p: _natural_key(os.path.basename(p))))

    def _add_folder(self) -> None:
        folder = self.ask_directory(parent=self._inspector_win, title="Select the image folder of one camera")
        if folder:
            # The new camera is named after the folder itself (not its full path).
            self._add_camera([folder], name=os.path.basename(os.path.normpath(folder)) or None)

    def _replace_files(self) -> None:
        if not self._cams:
            return
        c = self._cur_cam()
        exts = " ".join("*" + e for e in VIDEO_EXTS + IMAGE_EXTS)
        paths = self.ask_open_filenames(parent=self._inspector_win, title="Select a video or the image files",
                                        filetypes=[("Video / images", exts), ("All files", "*.*")])
        if not paths:
            return
        self._delete_autosave(c)
        self._cams[c]["paths"] = sorted(paths, key=lambda p: _natural_key(os.path.basename(p)))
        self._tracks.pop(c, None)
        self._priors.pop(c, None)
        self._sources.pop(c, None)
        self._refresh_camera_list()
        self._on_camera_selected(c)
        self._schedule_recompute()

    def _remove_camera(self) -> None:
        if not self._cams or self._runs:
            return
        c = self._cur_cam()
        if not messagebox.askokcancel(self.DISPLAY_NAME, f"Remove {self._cam_name(c)} and its tracking result?",
                                      parent=self._inspector_win):
            return
        self._delete_autosave(c)
        self._reindex(lambda i: None if i == c else (i - 1 if i > c else i))
        del self._cams[c]
        self._refresh_camera_list()
        self._on_camera_selected(max(0, c - 1))
        self._update_status()
        self._schedule_recompute()

    def _move_camera(self, d: int) -> None:
        c = self._cur_cam()
        j = c + d
        if self._runs or not (0 <= j < len(self._cams)):
            return
        self._cams[c], self._cams[j] = self._cams[j], self._cams[c]
        self._reindex(lambda i: j if i == c else (c if i == j else i))
        self._refresh_camera_list()
        self._on_camera_selected(j)
        self._schedule_recompute()

    def _reindex(self, f) -> None:
        """Renumber every per-camera dict after a removal / move (f: old -> new or None)."""
        for attr in ("_tracks", "_priors", "_sizes", "_fps_hint", "_sources", "_fine", "_pin_files", "_recover",
                     "_details_done", "_mk_results"):
            d = getattr(self, attr)
            new = {}
            for i, v in d.items():
                k = f(i)
                if k is not None:
                    new[k] = v
            setattr(self, attr, new)
        zc = f(int(self._settings.get("zero_cam", 0)))
        self._settings["zero_cam"] = zc if zc is not None else 0

    def _use_guess(self) -> None:
        c = self._cur_cam()
        hint = self._fps_hint.get(c, "")
        m = re.search(r"([\d.]+(?:e-?\d+)?) (fps|s)", hint)
        if m:
            self._vars["cam_interval"].set(f"{m.group(1)} {m.group(2)}")

    def _read_exif(self) -> None:
        if not self._cams:
            return
        c = self._cur_cam()
        paths = self._paths(c)
        if self._kind(paths) != "images":
            self._warn("EXIF date taken exists for image files only.")
            return
        from node_editor import exif_time
        from node_editor.photo_time_engine import ExifTimes, RefineParams, refine
        dt = self._interval(c)

        def work(task: _Task):
            task.progress(0, len(paths), "Reading the EXIF date taken (file headers only)")
            try:
                records = exif_time.read_exif_times(paths, progress=lambda d, n: task.progress(d, n))
            except exif_time.ReadCancelled:
                raise Cancelled() from None
            task.progress(0, 0, "Refining the timestamps (Photo Timestamp Refine engine)")
            r = refine(ExifTimes.from_records(paths, records), RefineParams(nominal_dt=dt))
            return np.asarray(r.t_est, np.float64)

        def done(t):
            if not np.isfinite(t).any():
                self._warn("No photo has a usable EXIF date taken.")
                return
            idx = np.arange(len(t))
            good = np.isfinite(t)
            t = np.interp(idx, idx[good], t[good])
            self._priors[c] = t - t[0]
            if len(t) > 1:
                self._fps_hint[c] = f"EXIF: median {float(np.median(np.diff(t))):.6g} s"
            self._cams[c]["prior"] = "exif"
            if self._cur_cam() == c:
                self._loading_ui = True
                self._vars["prior"].set("exif")
                self._loading_ui = False
            self._update_cam_texts()
            self._schedule_recompute()
        self._run_task(f"Read EXIF: {self._cam_name(c)}", work, done, error_title="Reading EXIF failed")

    def _update_cam_texts(self) -> None:
        if not self._cams or not self._info_vars:
            self._set_info("cam_info", "No camera yet: Add video... / Add images... / Add folder..., or connect "
                                       "the files_N pins.")
            return
        c = self._cur_cam()
        paths = self._paths(c)
        n = self._n_frames(c) if paths else 0
        lines = []
        if c in self._pin_files:
            lines.append(f"Source: pin files_{c + 1}")
        if paths:
            kind = self._kind(paths)
            lines.append(f"{kind}: {os.path.basename(paths[0])}" + (f" ... {os.path.basename(paths[-1])}"
                                                                     if len(paths) > 1 else ""))
            lines.append(f"{n} frames")
        else:
            lines.append("no files")
        if c in self._sizes:
            lines.append(f"image size {self._sizes[c][0]} x {self._sizes[c][1]}")
        dt = self._interval(c)
        if dt and n:
            lines.append(f"nominal duration {n * dt:.6g} s")
        if self._cams[c].get("prior") == "exif":
            pr = self._priors.get(c)
            lines.append("prior: EXIF" + (f" ({len(pr)} photos)" if pr is not None else
                                          " -- not read yet: press Read EXIF (nominal is used meanwhile)"))
        self._set_info("cam_info", "\n".join(lines))
        if "guess" in self._vars:
            self._vars["guess"].set(self._fps_hint.get(c, "(none)"))

    # ══ Tab 2: tracking ═════════════════════════════════════════════

    _TRACK_FIELDS = (
        ("cells", "Cells (M N):", _TIPS["cells"]),
        ("tl", "Top-left (u v):", "Top-left corner of the mesh region (px). Or press 'Drag TL/BR in image' and "
                                  "drag on the image."),
        ("lr", "Bottom-right (u v):", "Bottom-right corner of the mesh region (px: u = column, v = row). Or press "
                                      "'Drag TL/BR in image' and drag on the image."),
        ("tmpl_w", "Template width:", _TIPS["tmpl_w"]),
        ("tmpl_h", "Template height:", _TIPS["tmpl_h"]),
        ("search_w", "Search width:", _TIPS["search_w"]),
        ("search_h", "Search height:", _TIPS["search_h"]),
        ("levels", "Pyramid levels:", _TIPS["levels"]),
        ("min_corr", "Min. correlation:", _TIPS["min_corr"]),
        ("fine_w", "Fine radius w:", _TIPS["fine_w"]),
        ("fine_h", "Fine radius h:", _TIPS["fine_h"]),
        ("sidelobe", "Sidelobe radius:", _TIPS["sidelobe"]),
        ("start", "Start frame:", "First frame to track (1-based). Should show the specimen at rest."),
        ("end", "End frame:", "Last frame to track (1-based); empty = the last frame."),
        ("ref", "Tracking ref. frame:", "The frame (1-based) on which the mesh is placed and the templates are cut "
                                        "out; tracking runs forward and backward from it. This is the TRACKING "
                                        "reference frame -- not the time-zero frame of the Coarse tab."),
    )

    def _build_tracking_tab(self, f: tk.Frame) -> None:
        s = self._section(f, "Mesh", "A small mesh of points tracked through the selected camera's frames with the "
                                     "Mesh Template Track node's tracker. Its median motion becomes the sync signal.")
        for key, label, tip in self._TRACK_FIELDS:
            e = self._entry(s, "trk_" + key, label, tip, on_change=lambda k=key: self._set_track_field(k))
            if key == "tl":
                self._tlbr_btn = tk.Button(e.master, text="Drag TL/BR in image", font=("Arial", 8),
                                           command=self._toggle_tlbr_mode)
                self._tlbr_btn.pack(side="left", padx=(4, 0))
                add_tooltip(self._tlbr_btn, "Toggle: drag in the Image / mesh view to set the mesh region. Drag "
                                            "from a free spot = a new rectangle (top-left to bottom-right); drag "
                                            "the top-left or bottom-right corner = move that corner only. The "
                                            "cursor shows which. Press again (or Esc) to go back to panning.")
        row = self._row(s, "Method:")
        var = tk.StringVar(master=f, value="TM_CCOEFF_NORMED")
        self._vars["trk_method"] = var
        cb = ttk.Combobox(row, textvariable=var, values=list(MATCH_METHODS), state="readonly", width=22)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._set_track_field("method"))
        add_tooltip(cb, _TIPS["method"])
        for key, txt, tip in (("subpixel", "Sub-pixel", _TIPS["subpixel"]),
                              ("update_template", "Update template every frame", _TIPS["update_template"])):
            bv = tk.BooleanVar(master=f, value=key == "subpixel")
            self._vars["trk_" + key] = bv
            ch = tk.Checkbutton(s, text=txt, variable=bv, font=("Arial", 9),
                                command=lambda k=key: self._set_track_field(k))
            ch.pack(anchor="w")
            add_tooltip(ch, tip)
        row = tk.Frame(s)
        row.pack(fill="x")
        self._button(row, "Fit mesh to image", self._fit_mesh, "Set the mesh region to the whole image.")
        s2 = self._section(f, "Preview frame", "The frame shown in the 'Image / mesh' view.")
        row = self._row(s2, "Frame:")
        self._vars["img_frame"] = tk.StringVar(master=f, value="1")
        e = tk.Entry(row, textvariable=self._vars["img_frame"], width=8)
        e.pack(side="left")
        e.bind("<Return>", lambda _e: self._redraw_image())
        add_tooltip(e, "Frame (1-based) shown in the Image / mesh view; press Enter.")
        self._button(row, "Show", self._redraw_image, "Show this frame in the Image / mesh view.")
        s3 = self._section(f, "Run", "Track the mesh. Several cameras are tracked at the same time (each in its own "
                                     "thread, with worker processes for the points and image files decoded ahead "
                                     "in parallel threads); the others wait in a queue.")
        row = tk.Frame(s3)
        row.pack(fill="x")
        self._button(row, "Run", lambda: self._start_tracking([self._cur_cam()], fresh=True),
                     "Track the selected camera (from the start; Resume continues an unfinished result).")
        self._button(row, "Run all", self._run_all, "Track every camera that has no result yet (several at once, see "
                                                    "'Cameras at once'), and offer to continue unfinished results. "
                                                    "Cameras with a complete result are skipped: Clear them first, "
                                                    "or select one and press Run.")
        self._button(row, "Resume", lambda: self._resume_tracking(self._cur_cam()),
                     "Continue the selected camera's unfinished tracking result (stopped, or recovered after a "
                     "crash) from where it ended, with the settings it was started with.")
        self._button(row, "Stop", self._stop_tracking, "Stop all tracking after the current frame and empty the "
                                                       "queue (the frames tracked so far are kept; Resume "
                                                       "continues them).")
        row = tk.Frame(s3)
        row.pack(fill="x")
        self._button(row, "Load track file...", self._load_track, "Load a tracking result saved by the Mesh "
                                                                  "Template Track node (.npz) for the selected "
                                                                  "camera.")
        self._button(row, "Save track file...", self._save_track, "Save the selected camera's tracking result as a "
                                                                  "Mesh Template Track .npz file.")
        self._button(row, "Clear", self._clear_track, "Delete the selected camera's tracking result (and its "
                                                      "autosave). Afterwards 'Run all' tracks this camera again; "
                                                      "to re-track one camera you can also just press Run.")
        self._info(s3, "track_info", "Tracking state of the selected camera.", mono=True)
        self._entry(s3, "track_parallel", "Cameras at once:", _TIPS["track_parallel"].format(auto=self._auto_parallel()),
                    width=6, on_change=lambda: self._settings.__setitem__(
                        "track_parallel", self._vars["track_parallel"].get().strip()),
                    validate=lambda t: not t.strip() or (t.strip().isdigit() and int(t) >= 1))
        self._vars["track_parallel"].set(str(self._settings.get("track_parallel", "") or ""))
        self._run_rows = tk.Frame(s3)
        self._run_rows.pack(fill="x", pady=(4, 0))
        lab = tk.Label(s3, text="Tracking details", font=("Arial", 8), anchor="w")
        lab.pack(fill="x", pady=(4, 0))
        add_tooltip(lab, "The box below: per camera, how the tracking runs (or ran).")
        self._details_text = tk.Text(s3, height=12, width=56, font=("Consolas", 8), wrap="word", bg="#f4f4f4",
                                     relief=tk.SUNKEN, borderwidth=1)
        self._details_text.pack(fill="x")
        add_tooltip(self._details_text, "Per camera: status, worker processes, auto-tune timings, image read-ahead, "
                                        "time per frame (image decoding and template matching) and frames done.",
                    name=f"{self.NODE_TYPE}__tracking_details_text")
        self._set_details(self._last_details or "Not run yet.")

    def _set_track_field(self, key: str) -> None:
        if self._loading_ui or not self._cams:
            return
        var = self._vars["trk_" + key]
        c = self._cur_cam()
        self._cams[c]["track"][key] = var.get()
        if key in ("cells", "tl", "lr"):
            self._show_signal_cells_text(c)       # a choice made on a mesh of another size is not used
            mesh = self._mesh_of(c)
            if mesh is not None:               # template = cell size, as in the Mesh Template Track node
                tw, th = MeshTemplateTrackNode._auto_template_size(mesh)
                for k, v in (("tmpl_w", tw), ("tmpl_h", th)):
                    if self._vars["trk_" + k].get().strip() != str(v):
                        self._vars["trk_" + k].set(str(v))      # its trace stores it and redraws
        self._redraw_image(reload=False)
        self._update_track_texts()

    def _mesh_of(self, c: int):
        """(M, N, u0, v0, u1, v1) from camera c's cells and corners, or None."""
        t = self._cams[c]["track"]
        cells = _numbers(str(t.get("cells", "")))
        tl, lr = _numbers(str(t.get("tl", ""))), _numbers(str(t.get("lr", "")))
        if len(cells) != 2 or len(tl) != 2 or len(lr) != 2 or min(cells) < 1:
            return None
        if lr[0] <= tl[0] or lr[1] <= tl[1]:
            return None
        return int(round(cells[0])), int(round(cells[1])), tl[0], tl[1], lr[0], lr[1]

    def _track_cfg(self, c: int):
        """Parse camera c's mesh settings -> (cfg dict, error text)."""
        t = self._cams[c]["track"]

        labels = {k: lab.rstrip(":") for k, lab, _tip in self._TRACK_FIELDS}

        def nums(key, n, integer=True, minimum=None):
            vals = _numbers(str(t.get(key, "")))
            name = labels.get(key, key)
            if len(vals) != n:
                hint = (" -- set the mesh region: type it, or press 'Drag TL/BR in image' and drag on the image"
                        if key in ("tl", "lr") else "")
                what = "is empty" if not str(t.get(key, "")).strip() else f"needs {n} number(s)"
                raise ValueError(f"'{name}' {what}{hint}")
            if integer:
                vals = [int(round(v)) for v in vals]
            if minimum is not None and min(vals) < minimum:
                raise ValueError(f"'{name}' must be >= {minimum}")
            return vals
        try:
            M, N = nums("cells", 2, minimum=1)
            tl = nums("tl", 2, integer=False)
            lr = nums("lr", 2, integer=False)
            if lr[0] <= tl[0] or lr[1] <= tl[1]:
                raise ValueError("bottom-right must be right of and below top-left")
            n = self._n_frames(c)
            start = nums("start", 1, minimum=1)[0]
            end = nums("end", 1, minimum=1)[0] if str(t.get("end", "")).strip() else n
            ref = nums("ref", 1, minimum=1)[0]
            if n and (end > n or start > end or ref > n):
                raise ValueError(f"frames must be within 1 .. {n} and start <= end")
            min_corr = _numbers(str(t.get("min_corr", "")))
            if len(min_corr) != 1 or not 0 <= min_corr[0] <= 1:
                raise ValueError("min. correlation must be 0 .. 1")
            cfg = {"template_size": tuple(nums("tmpl_w", 1, minimum=3) + nums("tmpl_h", 1, minimum=3)),
                   "search_range": tuple(nums("search_w", 1, minimum=1) + nums("search_h", 1, minimum=1)),
                   "num_levels": nums("levels", 1, minimum=1)[0],
                   "match_method": MATCH_METHODS.get(t.get("method"), MATCH_METHODS["TM_CCOEFF_NORMED"]),
                   "subpixel": bool(t.get("subpixel", True)), "min_correlation": min_corr[0],
                   "fine_search_radius": tuple(nums("fine_w", 1, minimum=0) + nums("fine_h", 1, minimum=0)),
                   "sidelobe_exclusion_radius": nums("sidelobe", 1, minimum=0)[0]}
        except ValueError as exc:
            return None, str(exc)
        return {"mesh": (M, N, tl[0], tl[1], lr[0], lr[1]), "start": start, "end": end, "ref": ref,
                "update_template": bool(t.get("update_template", False)), "cfg": cfg}, ""

    def _fit_mesh(self) -> None:
        c = self._cur_cam()
        size = self._image_size(c)
        if size is None:
            self._warn("Image size unknown: cannot read a frame of this camera.")
            return
        w, h = size
        self._vars["trk_tl"].set(f"{0.05 * w:.0f} {0.05 * h:.0f}")
        self._vars["trk_lr"].set(f"{0.95 * w:.0f} {0.95 * h:.0f}")

    def _image_size(self, c: int):
        if c in self._sizes:
            return self._sizes[c]
        src = self._source(c)
        if src is None:
            return None
        img = src.read_rgb(0)
        if img is None:
            return None
        self._sizes[c] = (img.shape[1], img.shape[0])
        return self._sizes[c]

    def _run_all(self) -> None:
        """Track every camera without a result; offer to continue unfinished
        ones; say so when there is nothing to do."""
        if not self._cams:
            self._warn("No camera yet: add cameras in the Cameras tab first.")
            return
        busy = set(self._runs) | set(self._run_queue)
        todo = [c for c in range(len(self._cams)) if c not in self._tracks and c not in busy]
        unfinished = [c for c in range(len(self._cams)) if c in self._tracks and c not in busy
                      and not np.asarray(self._tracks[c]["filled"], bool).all()]
        if unfinished:
            names = ", ".join(f"{self._cam_name(c)} ({self._tracked_text(c)} frames)" for c in unfinished)
            if messagebox.askyesno(self.DISPLAY_NAME, f"Unfinished tracking results: {names}.\n\nContinue them "
                                   "too (Resume, from where they ended)?", parent=self._inspector_win):
                for c in unfinished:
                    self._resume_tracking(c)
        if todo:
            self._start_tracking(todo, fresh=True)
        elif not unfinished:
            if busy:
                msg = "Every camera is being tracked or waits in the queue already (see the Run section)."
            else:
                msg = ("Every camera already has a complete tracking result, so 'Run all' has nothing to do.\n\n"
                       "To track one camera again (e.g. with another mesh): select it and press Run. To make "
                       "'Run all' track cameras again: Clear their results first (Tracking tab, Run section).")
            messagebox.showinfo(self.DISPLAY_NAME, msg, parent=self._inspector_win)

    @staticmethod
    def _auto_parallel() -> int:
        return max(1, min(4, ((os.cpu_count() or 2) - 1) // 2))

    def _parallel_limit(self) -> int:
        text = str(self._settings.get("track_parallel", "") or "").strip()
        return int(text) if text.isdigit() and int(text) >= 1 else self._auto_parallel()

    def _start_tracking(self, cams: list[int], fresh: bool = False) -> None:
        """Queue cameras for tracking; fresh = from the start even if a Resume
        was queued for them."""
        if calcTemplateMatchPyr is None:
            self._warn("The tracker (calcTemplateMatchPyr) could not be imported.")
            return
        for c in cams:
            if fresh and c not in self._runs:
                self._resume_from.pop(c, None)
            if 0 <= c < len(self._cams) and c not in self._runs and c not in self._run_queue:
                self._run_queue.append(c)
        self._fill_runs()

    def _fill_runs(self) -> None:
        """Start queued cameras while fewer than 'Cameras at once' are running."""
        limit = self._parallel_limit()
        errors = []
        while self._run_queue and len(self._runs) < limit:
            c = self._run_queue.pop(0)
            err = self._launch_tracking(c, limit)
            if err is not None:
                errors.append(f"{self._cam_name(c)}: {err}")
        if errors:                                # one message for all cameras that could not start
            self._warn("Not started:\n\n" + "\n\n".join(errors))
        if self._runs and self._poll_id is None:
            self._poll_id = self.canvas.after(POLL_MS, self._poll_tracking)
        self._update_status()
        self._update_run_ui()
        self._update_track_texts()

    def _launch_tracking(self, c: int, n_parallel: int) -> str | None:
        src = self._source(c)
        if src is None or not src.count():
            return "no frames"
        base = self._resume_from.pop(c, None)
        if base is not None:                     # continue a partial result with ITS settings
            rc = base["run_cfg"]
            cfg = {"mesh": tuple(rc["mesh"]), "start": int(rc["start"]), "end": int(rc["end"]), "ref": int(rc["ref"]),
                   "update_template": bool(rc["update_template"]), "cfg": _cfg_from_json(rc["cfg"])}
        else:
            cfg, err = self._track_cfg(c)
            if cfg is None:
                return f"cannot start (Tracking tab): {err}"
        M, N, u0, v0, u1, v1 = cfg["mesh"]
        start, end, ref = cfg["start"], cfg["end"], cfg["ref"]
        S = end - start + 1
        if src.count() < end:
            return f"the camera has {src.count()} frames, the run needs frames {start} .. {end}"
        run_cfg = {"mesh": [int(M), int(N), float(u0), float(v0), float(u1), float(v1)], "start": start, "end": end,
                   "ref": ref, "update_template": cfg["update_template"], "cfg": _cfg_to_json(cfg["cfg"])}
        if base is not None:
            arr = snapshot_track(base)
            result = dict(arr, start=start, end=end, ref=ref, mesh=tuple(run_cfg["mesh"]), n_done=0)
        else:
            result = {"points": np.full((S, M, N, 2), np.nan), "status": np.zeros((S, M, N), np.uint8),
                      "confidence": np.full((S, M, N), np.nan), "filled": np.zeros(S, dtype=bool),
                      "start": start, "end": end, "ref": ref, "mesh": cfg["mesh"], "n_done": 0}
        result["run_cfg"] = run_cfg
        job = {"source": src, "seq": list(range(start - 1, end)), "mesh_pts": mesh_centers(M, N, u0, v0, u1, v1),
               "ref_seq": ref - 1, "ref_index": ref - start if start <= ref <= end else None,
               "ref_before": ref < start, "update_template": cfg["update_template"], "cfg": cfg["cfg"],
               "max_processes": max(1, mtp.max_processes() // max(1, n_parallel)), "read_ahead": READ_AHEAD,
               "resume": base is not None}
        state = {"cancel": threading.Event(), "done": 0, "total": S, "finished": False, "error": None,
                 "bad_frames": 0, "t0": time.time(), "info": {"phase": "starting", "tune": {}}}
        src.stop_background()
        self._runs[c] = {"result": result, "state": state, "saved_at": time.time(), "resumed": base is not None}
        self._details_done.pop(c, None)
        threading.Thread(target=_tracking_worker, args=(job, result, state), daemon=True,
                         name=f"multicam-track-{c + 1}").start()
        return None

    def _poll_tracking(self) -> None:
        self._poll_id = None
        finished = [c for c, run in self._runs.items() if run["state"]["finished"]]
        errors = []
        for c in finished:
            run = self._runs.pop(c)
            st, res = run["state"], run["result"]
            res["n_done"] = int(res["filled"].sum())
            if st["error"]:
                end = f"Failed: {st['error']}"
                errors.append(f"{self._cam_name(c)}: tracking failed: {st['error']}")
            elif st["cancel"].is_set():
                end = f"Stopped by user after {st['done']}/{st['total']} frames."
            else:
                end = f"Finished: {st['done']} frames in {_fmt_time(time.time() - st['t0'])}."
            if st["bad_frames"]:
                end += f" {st['bad_frames']} frame(s) could not be read."
            self._details_done[c] = tracking_details_text(st) + "\n" + end + "\n" + self._autosave(c, run)
            if res["n_done"] >= 4:
                self._tracks[c] = res
        now = time.time()
        for c, run in self._runs.items():
            if now - run["saved_at"] >= AUTOSAVE_S:
                run["autosave_note"] = self._autosave(c, run)
        if finished:
            self._fill_runs()
            self._refresh_camera_list()
            self._schedule_recompute()
        elif (self._runs and self.is_inspector_open() and self._preview_job is None and self._task is None
              and self._after_id is None and now - self._live_t >= max(LIVE_PREVIEW_S, 3 * self._last_preview_s)):
            # Live: the plots follow the frames tracked so far.
            self._live_t = now
            self._update_tracked_column()
            self._recompute_and_redraw(quiet=True)
            if self._cur_cam() in self._runs:
                self._redraw_image(reload=False)
        self._update_status()
        self._update_run_ui()
        self._update_track_texts()
        if self._runs:
            self._poll_id = self.canvas.after(POLL_MS, self._poll_tracking)
        for msg in errors:
            self._warn(msg)

    def _stop_tracking(self) -> None:
        self._run_queue = []
        self._resume_from.clear()
        for run in self._runs.values():
            run["state"]["cancel"].set()
        self._update_run_ui()

    def _update_run_ui(self) -> None:
        """One row per running / queued camera (progress bar, frames, elapsed,
        ETA) and the 'Tracking details' box."""
        frame = self._run_rows
        if frame is None:
            return
        shown = list(self._runs) + [c for c in self._run_queue if c not in self._runs]
        try:
            if list(self._run_widgets) != shown:
                for w in frame.winfo_children():
                    w.destroy()
                self._run_widgets = {}
                for c in shown:
                    row = tk.Frame(frame)
                    row.pack(fill="x", pady=1)
                    lamp = tk.Label(row, text="\u25cf", font=("Arial", 11), fg=LAMP["queued"])
                    lamp.pack(side="left")
                    add_tooltip(lamp, "green = tracking, orange = WAITING for an unreachable file (reconnect the "
                                      "drive / network; tracking goes on by itself), grey = queued, red = "
                                      "stopping.")
                    name = tk.Label(row, text=self._cam_name(c), width=13, anchor="w", font=("Arial", 8, "bold"),
                                    fg=CAM_COLORS[c % len(CAM_COLORS)])
                    name.pack(side="left")
                    add_tooltip(name, "The camera this row is about.")
                    bar = ttk.Progressbar(row, mode="determinate", length=130)
                    bar.pack(side="left", padx=4)
                    add_tooltip(bar, "Frames of this camera tracked so far.")
                    lab = tk.Label(row, text="", anchor="w", justify="left", font=("Arial", 8), wraplength=190)
                    lab.pack(side="left", fill="x", expand=True)
                    add_tooltip(lab, "Frames done / to do, time since the start, estimated time left (ETA). "
                                     "WAITING = a file cannot be read: reconnect the drive or network; "
                                     "tracking goes on by itself.")
                    self._run_widgets[c] = (bar, lab, lamp)
            blocks = []
            for c in shown:
                bar, lab, lamp = self._run_widgets[c]
                run = self._runs.get(c)
                if run is None:
                    bar.configure(value=0)
                    lab.configure(text="queued", fg="#333333")
                    lamp.configure(fg=LAMP["queued"])
                    continue
                st = run["state"]
                total, done = max(1, st["total"]), st["done"]
                bar.configure(maximum=total, value=done)
                el = time.time() - st["t0"]
                phase = str(st["info"].get("phase", ""))
                w = st["info"].get("waiting")
                wait = (f"WAITING for {os.path.basename(w['file'])} ({_fmt_time(time.time() - w['since'])}): "
                        "reconnect the drive / network" if w else "")
                if st["cancel"].is_set():
                    lab.configure(text="stopping after the current frame ...", fg="#333333")
                    lamp.configure(fg=LAMP["stopping"])
                elif wait:
                    lab.configure(text=wait, fg="#b35900")
                    lamp.configure(fg=LAMP["waiting"])
                elif phase.startswith("reading the video"):
                    lab.configure(text=f"{phase}   elapsed {_fmt_time(el)}", fg="#333333")
                    lamp.configure(fg=LAMP["running"])
                else:
                    eta = "estimating ..." if done <= 1 else _fmt_time(el * (total - done) / max(1, done - 1))
                    lab.configure(text=f"Frame {done}/{total} ({100 * done // total}%)   elapsed {_fmt_time(el)}"
                                       f"   ETA {eta}", fg="#333333")
                    lamp.configure(fg=LAMP["running"])
                note = run.get("autosave_note") or (
                    "Autosave    : every %d s" % AUTOSAVE_S if autosave_dir() is not None
                    else "Autosave    : off -- save the project once to be able to resume after a crash")
                blocks.append(f"== {self._cam_name(c)} ==" + (" (resumed)" if run.get("resumed") else "") + "\n"
                              + tracking_details_text(st) + "\n" + note)
        except tk.TclError:
            return
        for c, text in self._details_done.items():
            if c not in self._runs and c < len(self._cams):
                blocks.append(f"== {self._cam_name(c)} ==\n{text}")
        if blocks:
            self._set_details("\n\n".join(blocks))

    def _set_details(self, text: str) -> None:
        self._last_details = text
        w = self._details_text
        if w is None:
            return
        try:
            top = w.yview()[0]
            w.configure(state=tk.NORMAL)
            w.delete("1.0", tk.END)
            w.insert("1.0", text)
            w.configure(state=tk.DISABLED)            # read-only (still selectable / copyable)
            w.yview_moveto(top)
        except tk.TclError:
            pass

    def _update_track_texts(self) -> None:
        if not self._info_vars or not self._cams:
            return
        c = self._cur_cam()
        lines = []
        if c in self._runs:
            lines.append("tracking now (see the progress above)")
        elif c in self._run_queue:
            lines.append("queued")
        tr = self._tracks.get(c)
        if tr is not None:
            S, M, N = tr["points"].shape[:3]
            ok = int(np.asarray(tr["filled"]).sum())
            lost = 1.0 - float(np.mean(np.asarray(tr["status"])[np.asarray(tr["filled"], bool)] != 0)) if ok else 0
            lines.append(f"result: frames {tr['start']} .. {tr['start'] + S - 1} ({ok} tracked), mesh {M} x {N}, "
                         f"lost points {100 * lost:.1f} %")
        else:
            lines.append("no tracking result")
        _cfg, err = self._track_cfg(c)
        if err:
            lines.append("settings: " + err)
        self._set_info("track_info", "\n".join(lines))

    def _load_track(self) -> None:
        if not self._cams:
            return
        c = self._cur_cam()
        path = self.ask_open_filename(parent=self._inspector_win, title="Load a Mesh Template Track result",
                                      filetypes=[("Track result", "*.npz"), ("All files", "*.*")])
        if not path:
            return
        self._run_task("Load track file", lambda task: MeshTemplateTrackNode._read_track_file(path),
                       lambda r: self._adopt_track(c, r[1]), error_title="Cannot read the file")

    def _adopt_track(self, c: int, res) -> None:
        if c >= len(self._cams):
            return
        if res is None:
            self._warn("The file has settings only, no tracking result.")
            return
        self._tracks[c] = res
        M, N, u0, v0, u1, v1 = res["mesh"]
        t = self._cams[c]["track"]
        t.update(cells=f"{M} {N}", tl=f"{u0:g} {v0:g}", lr=f"{u1:g} {v1:g}", start=str(res["start"]),
                 end=str(res["end"]), ref=str(res["ref"] or 1))
        self._on_camera_selected(c)
        self._refresh_camera_list()
        self._update_status()
        self._schedule_recompute()

    def _save_track(self) -> None:
        c = self._cur_cam()
        tr = self._tracks.get(c)
        if tr is None:
            self._warn("No tracking result for this camera.")
            return
        path = self.ask_save_as_filename(parent=self._inspector_win, title="Save the tracking result",
                                         defaultextension=".npz", filetypes=[("Track result", "*.npz")])
        if not path:
            return
        S = tr["points"].shape[0]
        mesh = tr["mesh"]
        meta = {"version": 1, "start": int(tr["start"]), "end": int(tr["start"]) + S - 1,
                "ref": int(tr["ref"]) if tr.get("ref") is not None else None,
                "n_done": int(np.asarray(tr["filled"]).sum()),
                "mesh": [int(mesh[0]), int(mesh[1])] + [float(v) for v in mesh[2:]],
                "bad_frames": 0, "n_files": self._n_frames(c)}

        def work(task: _Task):
            task.progress(0, 0, f"Writing {os.path.basename(path)}")
            np.savez_compressed(path, settings_json=np.array(json.dumps({})), points=tr["points"],
                                status=tr["status"], confidence=tr["confidence"], filled=tr["filled"],
                                frames=int(tr["start"]) + np.arange(S), meta_json=np.array(json.dumps(meta)))
        self._run_task("Save track file", work, lambda _r: None, error_title="Cannot save the file")

    def _clear_track(self) -> None:
        c = self._cur_cam()
        if c in self._tracks and messagebox.askokcancel(self.DISPLAY_NAME,
                                                        f"Delete the tracking result of {self._cam_name(c)}?",
                                                        parent=self._inspector_win):
            self._tracks.pop(c, None)
            self._delete_autosave(c)
            self._refresh_camera_list()
            self._update_track_texts()
            self._update_status()
            self._schedule_recompute()

    # ══ Autosave, recovery, resume ══════════════════════════════════

    def _autosave(self, c: int, run: dict) -> str:
        """Write camera c's running result in a background thread. Returns a
        line for the details box."""
        run["saved_at"] = time.time()
        path = autosave_path(self.node_id, camera_signature(self._paths(c)))
        if path is None:
            return "Autosave    : off -- save the project once to be able to resume after a crash"
        res = run["result"]
        arrays = snapshot_track(res)
        n_done = int(np.count_nonzero(arrays["filled"]))
        meta = {"version": 1, "node_id": self.node_id, "camera": self._cam_name(c),
                "sig": camera_signature(self._paths(c)), "start": int(res["start"]), "end": int(res["end"]),
                "ref": int(res["ref"]), "mesh": res["run_cfg"]["mesh"], "run_cfg": res["run_cfg"],
                "n_done": n_done, "total": int(len(arrays["filled"])),
                "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "complete": bool(arrays["filled"].all())}
        key = str(path)

        def write():
            with self._autosave_lock:
                if self._autosave_written.get(key, -1) > n_done:
                    return                        # a newer save got there first
                try:
                    write_autosave(path, arrays, meta)
                    self._autosave_written[key] = n_done
                except Exception as exc:
                    run["autosave_note"] = f"Autosave    : FAILED ({exc})"
        threading.Thread(target=write, daemon=True, name="multicam-autosave").start()
        return f"Autosave    : {n_done} frames at {time.strftime('%H:%M:%S')} -> {AUTOSAVE_DIRNAME}/{path.name}"

    def _delete_autosave(self, c: int) -> None:
        self._recover.pop(c, None)
        if c >= len(self._cams):
            return
        path = autosave_path(self.node_id, camera_signature(self._paths(c)))
        if path is not None:
            with self._autosave_lock:
                self._autosave_written.pop(str(path), None)
                try:
                    path.unlink()
                except OSError:
                    pass
        self._update_recover_ui()

    def _scan_autosaves(self) -> None:
        """After loading: autosave files with more tracked frames than the
        project's results are offered (banner + a note); older ones are
        deleted (the project already has them)."""
        self._recover = {}
        try:
            found = find_autosaves(self.node_id)
        except Exception:
            return
        for path, meta in found:
            c = next((i for i in range(len(self._cams))
                      if camera_signature(self._paths(i)) == meta.get("sig")), None)
            if c is None:
                continue                          # files not reachable now: keep the file for later
            tr = self._tracks.get(c)
            if tr is not None and int(np.count_nonzero(tr["filled"])) >= int(meta.get("n_done", 0)):
                try:
                    path.unlink()                 # the project has it all
                except OSError:
                    pass
                continue
            self._recover[c] = (path, meta)
        if self._recover:
            try:
                self.canvas.after(1500, self._announce_recover)
            except Exception:
                pass

    def _announce_recover(self) -> None:
        if not self._recover or self.is_inspector_open():
            return
        lines = [f"  {self._cam_name(c)}: {m.get('n_done')}/{m.get('total')} frames, saved {m.get('saved')}"
                 for c, (_p, m) in sorted(self._recover.items())]
        name = getattr(self, "node_name", "") or self.DISPLAY_NAME
        if messagebox.askyesno(self.DISPLAY_NAME, f"{name}: tracking was interrupted (crash, power cut, program "
                               "closed) and has been saved automatically:\n\n" + "\n".join(lines) +
                               "\n\nOpen the node now to resume or discard it?",
                               parent=self.canvas.winfo_toplevel()):
            self.open_inspector()

    def _update_recover_ui(self) -> None:
        box = self._recover_box
        if box is None:
            return
        try:
            for w in box.winfo_children():
                w.destroy()
            if not self._recover:
                box.pack_forget()
                return
            tk.Label(box, text="Interrupted tracking was saved automatically:", bg="#fff3cd",
                     font=("Arial", 9, "bold"), anchor="w").pack(fill="x", padx=4, pady=(2, 0))
            for c, (_path, meta) in sorted(self._recover.items()):
                row = tk.Frame(box, bg="#fff3cd")
                row.pack(fill="x", padx=4, pady=1)
                tk.Label(row, text=f"{self._cam_name(c)}: {meta.get('n_done')}/{meta.get('total')} frames, saved "
                                   f"{meta.get('saved')}", bg="#fff3cd", font=("Arial", 8), anchor="w"
                         ).pack(side="left", fill="x", expand=True)
                for text, cmd, tip in (
                        ("Discard", lambda c=c: self._recover_discard(c), "Delete the saved partial result."),
                        ("Load only", lambda c=c: self._recover_load(c, resume=False),
                         "Use the saved frames as this camera's tracking result (Resume continues it later)."),
                        ("Resume", lambda c=c: self._recover_load(c, resume=True),
                         "Load the saved frames and continue tracking from where it stopped.")):
                    b = tk.Button(row, text=text, font=("Arial", 8), command=cmd)
                    b.pack(side="right", padx=1)
                    add_tooltip(b, tip)
            if not box.winfo_ismapped():
                box.pack(fill="x", padx=4, pady=(0, 4), before=self._left_nb)
        except tk.TclError:
            pass

    def _recover_discard(self, c: int) -> None:
        if messagebox.askokcancel(self.DISPLAY_NAME, f"Delete the saved partial tracking of {self._cam_name(c)}?",
                                  parent=self._inspector_win):
            path, _meta = self._recover.pop(c)
            try:
                path.unlink()
            except OSError:
                pass
            self._update_recover_ui()
            self._update_status()

    def _recover_load(self, c: int, resume: bool) -> None:
        path, _meta = self._recover[c]

        def done(r):
            meta, arrays = r
            self._recover.pop(c, None)
            rc = meta["run_cfg"]
            self._tracks[c] = {"points": arrays["points"], "status": arrays["status"],
                               "confidence": arrays["confidence"], "filled": arrays["filled"].astype(bool),
                               "start": int(rc["start"]), "end": int(rc["end"]), "ref": int(rc["ref"]),
                               "mesh": tuple(rc["mesh"]), "run_cfg": rc,
                               "n_done": int(np.count_nonzero(arrays["filled"]))}
            M, N, u0, v0, u1, v1 = rc["mesh"]
            self._cams[c]["track"].update(cells=f"{M} {N}", tl=f"{u0:g} {v0:g}", lr=f"{u1:g} {v1:g}",
                                          start=str(rc["start"]), end=str(rc["end"]), ref=str(rc["ref"]))
            self._update_recover_ui()
            self._refresh_camera_list()
            self._on_camera_selected(c)
            self._update_status()
            self._schedule_recompute()
            if resume:
                self._resume_tracking(c)
        self._run_task("Load the saved tracking", lambda task: read_autosave(path), done,
                       error_title="Cannot read the saved tracking")

    def _resume_tracking(self, c: int) -> None:
        """Continue camera c's unfinished result (see _tracking_worker's resume)."""
        if not (0 <= c < len(self._cams)) or c in self._runs or c in self._run_queue:
            return
        tr = self._tracks.get(c)
        if tr is None:
            self._warn(f"{self._cam_name(c)} has no tracking result to continue: press Run.")
            return
        if np.asarray(tr["filled"], bool).all():
            self._warn(f"The tracking of {self._cam_name(c)} is complete: nothing to continue.")
            return
        if not tr.get("run_cfg"):                 # e.g. loaded from a track file: use the settings shown
            cfg, err = self._track_cfg(c)
            same = (cfg is not None and tuple(cfg["mesh"]) == tuple(tr["mesh"]) and cfg["start"] == tr["start"]
                    and cfg["ref"] == tr["ref"] and cfg["end"] - cfg["start"] + 1 == len(tr["filled"]))
            if not same:
                self._warn("The mesh, frame range or reference frame shown differ from the ones this result was "
                           "tracked with (or are invalid), so it cannot be continued. Press Run to track again.")
                return
            M, N, u0, v0, u1, v1 = cfg["mesh"]
            tr["run_cfg"] = {"mesh": [int(M), int(N), float(u0), float(v0), float(u1), float(v1)],
                             "start": cfg["start"], "end": cfg["end"], "ref": cfg["ref"],
                             "update_template": cfg["update_template"], "cfg": _cfg_to_json(cfg["cfg"])}
        self._resume_from[c] = tr
        self._start_tracking([c])

    # ══ Tab 3: signals ══════════════════════════════════════════════

    _SIGNAL_FIELDS = tuple((key, label, _TIPS[key]) for key, label in (
        ("spike_window", "Spike window:"), ("spike_k", "Spike threshold:"),
        ("activity_window_s", "Activity window (s):"), ("sensitivity", "Sensitivity:"),
        ("min_hold_s", "Min. hold (s):"), ("min_block_s", "Min. block (s):")))

    def _build_signal_tab(self, f: tk.Frame) -> None:
        s = self._section(f, "Sync signal", "The scalar series compared between cameras: the median displacement of "
                                            "the tracked points of each frame.")
        row = self._row(s, "Component:")
        var = tk.StringVar(master=f, value=COMPONENTS["mag"])
        self._vars["sig_component"] = var
        cb = ttk.Combobox(row, textvariable=var, values=list(COMPONENTS.values()), state="readonly", width=24)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._set_signal_field("component"))
        add_tooltip(cb, "sqrt(u^2 + v^2) (default): the distance moved, whatever the direction; never mirrored, but "
                        "the first tracked frame must show the specimen at rest. u / v: horizontal / vertical image "
                        "motion (signed; a mirrored view is detected). Principal direction: the motion along its "
                        "main direction (signed).")
        tip = ("The templates (mesh cells) of the selected camera whose points make its sync signal -- the "
               "curve of the Motion plot -- as row,col (1-based), e.g. '1,1 1,2 2,2'. Empty = all templates. "
               "Easier: in the Image / mesh view, Ctrl+click or Ctrl+drag over templates (they turn orange). "
               "Each frame uses the median of the chosen points that are tracked in it: lost points are left "
               "out, and a remaining spike of the curve is removed by the spike filter below. Choose points "
               "that move like the specimen (not the background or the supports).")
        self._entry(s, "sig_cells", "Signal templates:", tip, width=24, on_change=self._on_signal_cells_text,
                    validate=lambda t: self._parse_signal_cells(self._cur_cam(), t) is not None if self._cams
                    else True)
        row = self._row(s, "")
        self._vars["sig_cells_label"] = tk.StringVar(master=f, value="")
        lab = tk.Label(row, textvariable=self._vars["sig_cells_label"], font=("Arial", 8), fg="#555555", anchor="w")
        lab.pack(side="left", fill="x", expand=True)
        add_tooltip(lab, "How many templates of the selected camera make its sync signal.")
        self._button(row, "Use all", self._use_all_templates, "Use all templates of the selected camera again.",
                     side="right")
        s3 = self._section(f, "Loading blocks of the selected camera", "The green ranges (B1, B2 ...) of the camera "
                                                                        "selected at the top. Empty box = found "
                                                                        "automatically from the motion.")
        self._entry(s3, "cam_blocks", "Blocks (frames):",
                    "This camera's loading blocks typed by hand, as first-last frame numbers (1-based, inclusive), "
                    "e.g. '120-340, 400-600'. They replace the automatic blocks of this camera only; B1, B2 ... "
                    "are numbered by start frame. Empty = automatic.\n"
                    "Easier: press 'Edit these' to start from the blocks in use, or drag the block edges in the "
                    "Motion plot ('edit block edges').\n"
                    "Note: block links (Coarse tab) and block choices refer to block NUMBERS -- check them after "
                    "adding or removing a block.",
                    width=30, on_change=self._on_blocks_text,
                    validate=lambda t: self._block_text_ok(t))
        self._vars["blocks_in_use"] = tk.StringVar(master=f, value="")
        lab = tk.Label(s3, textvariable=self._vars["blocks_in_use"], font=("Consolas", 8), fg="#555555", anchor="w",
                       justify="left", wraplength=420)
        lab.pack(fill="x")
        add_tooltip(lab, "The blocks in use for this camera (frames, 1-based): typed by hand, or automatic.")
        row = tk.Frame(s3)
        row.pack(fill="x")
        self._button(row, "Automatic", self._blocks_auto,
                     "Forget this camera's hand-made blocks: use the automatic ones again.", side="right")
        self._button(row, "Edit these", self._blocks_to_box,
                     "Put the blocks in use into the box above, to change only some of them.", side="right")
        s2 = self._section(f, "Spikes and loading blocks", "How spikes are removed and how frames are split into "
                                                           "holds and loading blocks (green in the motion plot).")
        for key, label, tip in self._SIGNAL_FIELDS:
            self._entry(s2, "sig_" + key, label, tip, on_change=lambda k=key: self._set_signal_field(k),
                        validate=lambda t: not t.strip() or self._float_or_none(t) is not None)
        self._info(f, "signal_info", "Per camera: tracked frames, loading blocks, spikes, baseline noise (px) and "
                                     "the activity threshold (px).", mono=True)
        self._build_block_files(f)
        sp = eng.SignalParams.from_dict(self._settings.get("signal"))
        self._loading_ui = True
        var.set(COMPONENTS.get(sp.component, COMPONENTS["mag"]))
        for key, _l, _t in self._SIGNAL_FIELDS:
            v = getattr(sp, key)
            self._vars["sig_" + key].set("" if v is None else f"{v:g}")
        self._loading_ui = False

    def _build_block_files(self, f: tk.Frame) -> None:
        s = self._section(f, "Files of loading blocks", "Pick out the image files (frames) of some or all loading "
                                                         "blocks (green, B1, B2 ... in the Motion plot): save their "
                                                         "list, copy them, or move them / the others to another "
                                                         "folder.")
        self._vars["blk_scope"] = tk.StringVar(master=f, value=self._settings.get("blk_scope", "selected"))
        for val, txt, tip in (
                ("selected", "Selected camera (its own block numbers)",
                 "Only the camera selected at the top; block numbers as shown in its row of the Motion plot."),
                ("all", "All cameras (block numbers of the reference camera)",
                 "Every camera: you give the reference camera's block numbers, and each other camera takes its "
                 "blocks linked to them (Coarse tab, block links) -- the same part of the test in every camera. "
                 "Blocks without a link are left out (shown below).")):
            rb = tk.Radiobutton(s, text=txt, value=val, variable=self._vars["blk_scope"], font=("Arial", 9),
                                command=lambda: self._set_blk("blk_scope", self._vars["blk_scope"].get()))
            rb.pack(anchor="w")
            add_tooltip(rb, tip)
        self._entry(s, "blk_text", "Blocks:", "Which loading blocks: 'all', or numbers as in the Motion plot (B1 = 1) "
                                              "in the frame-selector syntax: '1 3', '2:4', '1:9:2'.",
                    width=16, on_change=lambda: self._set_blk("blk_text", self._vars["blk_text"].get()),
                    validate=lambda t: self._blk_text_ok(t))
        self._entry(s, "blk_margin", "Extra frames:", _TIPS["blk_margin"], width=6,
                    on_change=lambda: self._set_blk("blk_margin", self._vars["blk_margin"].get()),
                    validate=lambda t: t.strip().isdigit())
        self._loading_ui = True
        for key in ("blk_text", "blk_margin"):
            self._vars[key].set(str(self._settings.get(key, "")))
        self._loading_ui = False
        self._info(s, "blk_info", "What the buttons below would take, per camera: blocks, frames.", mono=True)
        row = tk.Frame(s)
        row.pack(fill="x")
        self._button(row, "Save file list...", self._blk_save_list,
                     "Write the full paths of the chosen frames' image files, one per line, to a .txt file "
                     "(one file per camera when several cameras are chosen). Video: the frame numbers.")
        self._button(row, "Copy block files...", lambda: self._blk_copy_or_move("copy"),
                     "Copy the chosen frames' files to a folder (video: written as JPEG images). The originals "
                     "stay where they are. Several cameras: one subfolder per camera.")
        row = tk.Frame(s)
        row.pack(fill="x")
        self._button(row, "Move block files...", lambda: self._blk_copy_or_move("move_blocks"),
                     "MOVE the chosen frames' files to another folder; the other files stay. Image files only. "
                     "The camera then reads every frame from where it is now (same order), so its tracking "
                     "result and timestamps stay valid.")
        self._button(row, "Move other files...", lambda: self._blk_copy_or_move("move_others"),
                     "Keep the chosen frames' files where they are and MOVE all OTHER files of the camera to "
                     "another folder (e.g. to leave only the test in the folder). Image files only. The camera "
                     "then reads every frame from where it is now (same order), so its tracking result and "
                     "timestamps stay valid.")

    def _set_blk(self, key: str, value) -> None:
        if self._loading_ui:
            return
        self._settings[key] = value             # not part of the preview: no recompute
        self._update_blk_info()

    def _blk_text_ok(self, text: str) -> bool:
        try:
            parse_blocks(text, 10 ** 6)
            return True
        except ValueError:
            return False

    def _blk_selection(self) -> tuple[dict, list[str]]:
        """{camera: (0-based frame indices, 1-based block numbers)} for the
        current choice, and notes for the user. ValueError when it cannot be
        made (message for the user)."""
        if not self._sigs:
            raise ValueError("no loading blocks yet: track the cameras first (Tracking tab)")
        try:
            margin = int(str(self._settings.get("blk_margin", "0")).strip() or 0)
        except ValueError:
            raise ValueError("'Extra frames' must be a whole number") from None
        text = str(self._settings.get("blk_text", "all"))
        out, notes = {}, []
        if self._settings.get("blk_scope", "selected") == "all":
            if self._coarse is None:
                raise ValueError("no stage-1 result yet, so blocks cannot be matched between cameras "
                                 "(Coarse tab)")
            ref = self._coarse.ref
            chosen = parse_blocks(text, len(self._sigs[ref].blocks))
            for e, c in enumerate(self._eng_cams):
                if e == ref:
                    mine = chosen
                else:
                    links = dict((j, i) for i, j in self._coarse.cams[e].links)
                    mine = [links[j] for j in chosen if j in links]
                    lost = [j + 1 for j in chosen if j not in links]
                    if lost:
                        notes.append(f"{self._cam_name(c)}: no block linked to reference block(s) "
                                     f"{', '.join(map(str, lost))}")
                ser, sg = self._series[e], self._sigs[e]
                out[c] = (block_frames(ser.frames, sg.blocks, mine, ser.n_frames, margin), [b + 1 for b in mine])
        else:
            c = self._cur_cam()
            if c not in self._eng_cams:
                raise ValueError(f"{self._cam_name(c)} has no tracking result (or no valid interval) yet")
            e = self._eng_cams.index(c)
            ser, sg = self._series[e], self._sigs[e]
            mine = parse_blocks(text, len(sg.blocks))
            out[c] = (block_frames(ser.frames, sg.blocks, mine, ser.n_frames, margin), [b + 1 for b in mine])
        return out, notes

    def _update_blk_info(self) -> None:
        if "blk_info" not in self._info_vars:
            return
        try:
            sel, notes = self._blk_selection()
        except ValueError as exc:
            self._set_info("blk_info", str(exc))
            return
        lines = []
        for c, (frames, blocks) in sel.items():
            n = self._series[self._eng_cams.index(c)].n_frames
            lines.append(f"{self._cam_name(c)}: blocks {' '.join(map(str, blocks)) or '-'} -> {len(frames)} of "
                         f"{n} frames")
        self._set_info("blk_info", "\n".join(lines + notes))

    def _blk_plan(self):
        """The current selection, or None after telling the user why not."""
        try:
            sel, notes = self._blk_selection()
        except ValueError as exc:
            self._warn(str(exc))
            return None
        sel = {c: v for c, v in sel.items() if v[0]}
        if not sel:
            self._warn("The choice contains no frames.\n\n" + "\n".join(notes))
            return None
        return sel, notes

    @staticmethod
    def _safe_name(name: str) -> str:
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "camera"

    def _blk_save_list(self) -> None:
        plan = self._blk_plan()
        if plan is None:
            return
        sel, notes = plan
        if len(sel) == 1:
            (c, (frames, _b)), = sel.items()
            path = self.ask_save_as_filename(parent=self._inspector_win, title="Save the file list",
                                             initialfile=f"{self._safe_name(self._cam_name(c))}_blocks.txt",
                                             defaultextension=".txt", filetypes=[("Text", "*.txt")])
            if not path:
                return
            targets = {c: path}
        else:
            folder = self.ask_directory("save", parent=self._inspector_win,
                                        title="Folder for the file lists (one per camera)")
            if not folder:
                return
            targets = {c: os.path.join(folder, f"{self._safe_name(self._cam_name(c))}_blocks.txt") for c in sel}
        written = []
        for c, path in targets.items():
            frames, blocks = sel[c]
            paths = self._paths(c)
            if self._kind(paths) == "video":
                lines = [f"# video: {os.path.abspath(paths[0])}", "# frame numbers (1-based)"]
                lines += [str(k + 1) for k in frames]
            else:
                lines = [os.path.abspath(paths[k]) for k in frames if k < len(paths)]
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
                written.append(f"{self._cam_name(c)}: {len(frames)} frames -> {path}")
            except OSError as exc:
                written.append(f"{self._cam_name(c)}: FAILED ({exc})")
        messagebox.showinfo(self.DISPLAY_NAME, "\n".join(written + notes), parent=self._inspector_win)

    def _blk_copy_or_move(self, action: str) -> None:
        """action: 'copy' (block frames), 'move_blocks', 'move_others'."""
        plan = self._blk_plan()
        if plan is None:
            return
        sel, notes = plan
        if action != "copy":
            bad = [self._cam_name(c) for c in sel if self._kind(self._paths(c)) != "images" or c in self._pin_files]
            if bad:
                self._warn("Moving works for cameras with image files that are not given by a files_N pin. Not "
                           "possible for: " + ", ".join(bad) + ".\n\nUse 'Copy block files...' (video frames are "
                           "written as images).")
                return
            if any(c in self._runs or c in self._run_queue for c in sel):
                self._warn("A chosen camera is being tracked: wait until it finishes (or Stop it) before moving "
                           "its files.")
                return
        counts = []
        for c, (frames, _b) in sel.items():
            n = len(self._paths(c))
            k = len(frames) if action != "move_others" else n - len(frames)
            counts.append(f"   {self._cam_name(c)}: {k} file(s)")
        what = {"copy": "COPIED", "move_blocks": "MOVED (the block files)",
                "move_others": "MOVED (all files that are NOT in the chosen blocks)"}[action]
        msg = (f"These files will be {what} to the folder you choose next" +
               (" (one subfolder per camera)" if len(sel) > 1 else "") + ":\n\n" + "\n".join(counts))
        if action != "copy":
            msg += ("\n\nThey will no longer be in their current folder. This camera then reads every frame from "
                    "where it is (same order), so its tracking result and timestamps stay valid. Files whose name "
                    "already exists in the destination are not moved.")
        if notes:
            msg += "\n\n" + "\n".join(notes)
        if not messagebox.askokcancel(self.DISPLAY_NAME, msg + "\n\nContinue?", parent=self._inspector_win,
                                      icon="warning" if action != "copy" else "question"):
            return
        dest = self.ask_directory("save", parent=self._inspector_win, title="Destination folder")
        if not dest:
            return
        dest = os.path.abspath(dest)
        jobs = []
        for c, (frames, _b) in sel.items():
            sub = dest if len(sel) == 1 else os.path.join(dest, self._safe_name(self._cam_name(c)))
            paths = self._paths(c)
            pick = set(frames) if action != "move_others" else set(range(len(paths))) - set(frames)
            jobs.append((c, sub, paths, sorted(pick)))
        same = [self._cam_name(c) for c, sub, paths, pick in jobs
                if any(os.path.normcase(os.path.dirname(os.path.abspath(paths[k]))) == os.path.normcase(sub)
                       for k in pick[:1])]
        if same:
            self._warn("The destination is the folder the files are in already (" + ", ".join(same) + "). "
                       "Choose another folder.")
            return
        if action == "copy":
            self._run_task("Copy block files", lambda task: self._blk_copy_work(task, jobs), self._blk_report,
                           error_title="Copying failed")
        else:
            self._run_task("Move files", lambda task: self._blk_move_work(task, jobs), self._blk_moved,
                           error_title="Moving failed")

    def _blk_copy_work(self, task: _Task, jobs: list) -> list[str]:
        from node_editor import frame_copy
        report = []
        for c, sub, paths, pick in jobs:
            kind = self._kind(paths)
            naming = {"mode": "original", "format": "same" if kind == "images" else "jpg"}
            os.makedirs(sub, exist_ok=True)
            targets = frame_copy.plan_targets(kind, paths, pick, sub, naming)
            state = frame_copy.new_copy_state(len(targets))
            th = threading.Thread(target=frame_copy.copy_worker, args=(kind, paths, targets, state, 95, False),
                                  daemon=True)
            th.start()
            while th.is_alive():
                if not task.progress(state["done"], len(targets), f"Copying {self._cam_name(c)} -> {sub}"):
                    state["cancel"].set()
                th.join(0.1)
            task.check()
            line = f"{self._cam_name(c)}: {len(state['written'])} of {len(targets)} copied -> {sub}"
            if state["errors"] or state["error"]:
                line += f" ({len(state['errors'])} error(s): {(state['errors'] or [state['error']])[0]})"
            report.append(line)
        return report

    def _blk_move_work(self, task: _Task, jobs: list) -> list:
        results = []
        for c, sub, paths, pick in jobs:
            moves = [(paths[k], os.path.join(sub, os.path.basename(paths[k]))) for k in pick]
            res = move_files(moves, lambda d, n, c=c: task.progress(d, n, f"Moving {self._cam_name(c)} -> {sub}"))
            results.append((c, sub, paths, res))
        return results

    def _blk_moved(self, results: list) -> None:
        """After moving: every camera reads each frame from where it is now
        (an explicit file list in the original order)."""
        report = []
        for c, sub, paths, res in results:
            moved = res["moved"]
            if moved:
                self._cams[c]["paths"] = [moved.get(p, p) for p in paths]
                self._sources.pop(c, None)
            line = f"{self._cam_name(c)}: {len(moved)} file(s) moved -> {sub}"
            if res["skipped"]:
                line += f"; {len(res['skipped'])} not moved (the name exists there already)"
            if res["errors"]:
                line += f"; {len(res['errors'])} error(s), e.g. {res['errors'][0]}"
            report.append(line)
        self._refresh_camera_list()
        self._update_cam_texts()
        self._img_cache = None
        self._redraw_image(reload=False)
        self._blk_report(report + ["", "The camera(s) now read every frame from where it is (same order): "
                                       "tracking results and timestamps stay valid. Save the project to keep "
                                       "the new file locations."])

    def _blk_report(self, lines: list[str]) -> None:
        messagebox.showinfo(self.DISPLAY_NAME, "\n".join(lines), parent=self._inspector_win)

    def _block_text_ok(self, text: str) -> bool:
        try:
            self.parse_block_text(text)
            return True
        except ValueError:
            return False

    def _on_blocks_text(self) -> None:
        if self._loading_ui or not self._cams:
            return
        text = self._vars["cam_blocks"].get()
        if not self._block_text_ok(text):
            return                                         # invalid: keep the last valid blocks
        self._cams[self._cur_cam()]["blocks"] = text.strip()
        self._schedule_recompute()

    def _set_blocks_text(self, c: int, text: str) -> None:
        """Set camera c's hand-made blocks (and the box when c is shown)."""
        self._cams[c]["blocks"] = text
        if c == self._cur_cam() and "cam_blocks" in self._vars:
            held, self._loading_ui = self._loading_ui, True
            try:
                self._vars["cam_blocks"].set(text)
            finally:
                self._loading_ui = held
        self._schedule_recompute()

    def _blocks_in_use(self, c: int) -> str:
        if c not in self._eng_cams:
            return ""
        e = self._eng_cams.index(c)
        if e >= len(self._sigs):
            return ""
        return self.block_text(self._series[e].frames, self._sigs[e].blocks)

    def _blocks_to_box(self) -> None:
        if self._cams:
            text = self._blocks_in_use(self._cur_cam())
            if text:
                self._vars["cam_blocks"].set(text)

    def _blocks_auto(self) -> None:
        if self._cams:
            self._set_blocks_text(self._cur_cam(), "")

    def _update_blocks_in_use(self) -> None:
        var = self._vars.get("blocks_in_use")
        if var is None or not self._cams:
            return
        c = self._cur_cam()
        manual = bool(str(self._cams[c].get("blocks", "")).strip())
        var.set(f"in use ({'typed' if manual else 'automatic'}): {self._blocks_in_use(c) or '-'}")

    def _set_signal_field(self, key: str) -> None:
        if self._loading_ui:
            return
        sig = dict(self._settings.get("signal") or {})
        if key == "component":
            label = self._vars["sig_component"].get()
            sig["component"] = next((k for k, v in COMPONENTS.items() if v == label), "mag")
        else:
            v = self._float_or_none(self._vars["sig_" + key].get())
            if v is None and self._vars["sig_" + key].get().strip():
                return                           # invalid text: keep the last valid value
            if key == "spike_window":
                v = int(v) if v else 7
            if key in ("spike_k", "sensitivity") and v is None:
                v = getattr(eng.SignalParams(), key)
            sig[key] = v
        self._settings["signal"] = sig
        self._schedule_recompute()

    # ══ Tab 4: coarse sync ══════════════════════════════════════════

    def _build_coarse_tab(self, f: tk.Frame) -> None:
        s = self._section(f, "Time-zero frame", "The frame at common time 0. Its camera is the reference camera: every "
                                                "other camera is synchronized to it.")
        row = self._row(s, "Camera:")
        combo = ttk.Combobox(row, state="readonly", width=24)
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda _e: self._set_setting("zero_cam", combo.current()))
        add_tooltip(combo, "The camera of the time-zero frame (= the reference camera).")
        self._vars["zero_cam_combo"] = combo
        self._entry(s, "zero_frame", "Frame:", "The time-zero frame's number (1-based) in that camera.",
                    on_change=lambda: self._set_setting("zero_frame", self._vars["zero_frame"].get()),
                    validate=lambda t: t.strip().isdigit() and int(t) >= 1)
        row = tk.Frame(s)
        row.pack(fill="x")
        self._button(row, "Use selected frame", self._use_selected_as_zero,
                     "Make the frame selected in the motion plot (click it) the time-zero frame.")
        self._info(s, "selected_info", "The frame selected by clicking the motion plot.")

        s2 = self._section(f, "Time map", "How each camera's frame timestamps are built from the anchors.")
        self._vars["map_mode"] = tk.StringVar(master=f, value="piecewise")
        for val, txt, tip in (("piecewise", "Piecewise-linear between anchors (default)",
                               "Straight lines between anchors: fast; good for a steady clock (rate error and "
                               "drift are followed).\nRecommended: this, unless the Timing plot shows jitter, "
                               "missed frames or stalls that the straight lines do not follow."),
                              ("per_frame", "Per-frame (adjust every frame)",
                               "On top of the piecewise map, every frame in a loading block is placed on the "
                               "reference signal and the estimates are smoothed: follows jitter, missed frames and "
                               "stalls. Slower; needs clear motion (see Jitter below).")):
            rb = tk.Radiobutton(s2, text=txt, value=val, variable=self._vars["map_mode"], font=("Arial", 9),
                                command=lambda: self._set_setting("map_mode", self._vars["map_mode"].get()))
            rb.pack(anchor="w")
            add_tooltip(rb, tip)
        num = lambda t: not t.strip() or self._float_or_none(t) is not None  # noqa: E731
        self._entry(s2, "jitter", "Jitter (intervals):", _TIPS["jitter"],
                    on_change=lambda: self._set_setting("jitter", self._vars["jitter"].get()), validate=num)
        self._entry(s2, "max_offset", "Max. offset (s):", _TIPS["max_offset"],
                    on_change=lambda: self._set_setting("max_offset", self._vars["max_offset"].get()), validate=num)
        self._entry(s2, "anchor_window", "Anchor window (s):", _TIPS["anchor_window"],
                    on_change=lambda: self._set_setting("anchor_window", self._vars["anchor_window"].get()),
                    validate=num)
        self._entry(s2, "min_corr", "Min. correlation:", _TIPS["coarse_min_corr"],
                    on_change=lambda: self._set_setting("min_corr", self._vars["min_corr"].get()), validate=num)
        row = self._row(s2, "Anchors from:")
        sources = set(self._settings.get("anchor_sources") or ())
        for key, txt, tip in (
                ("windows", "correlation windows",
                 "Pieces (Anchor window long) of every block matched by the shape of the curve. Robust: uses "
                 "every frame.\nRecommended: on."),
                ("peaks", "peaks",
                 "The peaks (and, for u / v signals, the valleys) of every block, paired with the reference "
                 "camera's peaks; peaks without a partner are left out. Timed between frames, so often more "
                 "precise than one frame interval.\nRecommended: on (needs clear cycles)."),
                ("edges", "block start / end",
                 "The first and last frame of every block, paired with the reference block's. Less precise: a "
                 "camera that sees a smaller motion finds its blocks a little later / earlier.\n"
                 "Recommended: off, unless a block has no cycles (e.g. a single push).")):
            v = tk.BooleanVar(master=f, value=key in sources)
            self._vars["src_" + key] = v
            ch = tk.Checkbutton(row, text=txt, variable=v, font=("Arial", 9), command=self._set_anchor_sources)
            ch.pack(side="left")
            add_tooltip(ch, tip)
        self._entry(s2, "peak_prom", "Peak prominence:", _TIPS["peak_prom"],
                    on_change=lambda: self._set_setting("peak_prom", self._vars["peak_prom"].get()), validate=num)
        self._entry(s2, "peak_tol", "Peak match tolerance:", _TIPS["peak_tol"],
                    on_change=lambda: self._set_setting("peak_tol", self._vars["peak_tol"].get()), validate=num)

        s3 = self._section(f, "Selected camera: corrections", "Override the automatic stage 1 for the camera selected "
                                                              "at the top. Empty = automatic.")
        self._entry(s3, "cam_offset", "Offset guess (s):", "Your guess of this camera's start-time difference (s): "
                                                           "common time = camera time + offset. Empty = found "
                                                           "automatically. Type a rough value (a few seconds is "
                                                           "good enough) when the automatic result links the "
                                                           "loading blocks to the wrong blocks of the reference "
                                                           "camera (the thin lines in the motion plot).",
                    on_change=lambda: self._set_cam_field("offset", self._vars["cam_offset"].get(), redraw=True),
                    validate=num)

        def links_ok(t):
            try:
                self._parse_links(t)
                return True
            except ValueError:
                return False
        self._entry(s3, "cam_links", "Block links:", "Which loading block of this camera belongs to which block of the "
                                                     "reference camera, as this:ref pairs, e.g. '1:1, 2:2, 3:4' "
                                                     "(block numbers as in the motion plot, B1, B2 ...).",
                    on_change=lambda: self._set_cam_field("links", self._vars["cam_links"].get(), redraw=True),
                    validate=links_ok)
        row = self._row(s3, "")
        self._vars["auto_links"] = tk.StringVar(master=f, value="")
        lab = tk.Label(row, textvariable=self._vars["auto_links"], font=("Consolas", 8), fg="#555555", anchor="w",
                       justify="left", wraplength=180)
        lab.pack(side="left", fill="x", expand=True)
        add_tooltip(lab, "The links in use for this camera (this:ref). Empty box above = found automatically.")
        self._button(row, "Edit these", self._copy_links_to_box,
                     "Put the links in use into the Block links box, to change only the wrong ones.", side="right")
        lab.pack_forget()                                # the button keeps its room; the text wraps
        lab.pack(side="left", fill="x", expand=True)
        def peak_links_ok(t):
            try:
                self.parse_peak_links(t)
                return True
            except ValueError:
                return False
        self._entry(s3, "cam_peak_links", "Peak links:",
                    "Peak pairs typed by hand: peak of this camera = peak of the reference camera, as "
                    "block.peak:block.peak (1-based, numbers as shown next to the peaks in the Motion plot), e.g. "
                    "'2.3:2.2, 3.1:3.1'. They replace the automatic pairing of those peaks and are always used "
                    "(switch one off in the table below). Easier: Ctrl+click a peak of this camera and then the "
                    "matching peak of the reference camera in the Motion plot.",
                    width=24, on_change=lambda: self._set_cam_field("peak_links", self._vars["cam_peak_links"].get(),
                                                                    redraw=True),
                    validate=peak_links_ok)
        row = self._row(s3, "Mirror:")
        self._vars["cam_mirror"] = tk.StringVar(master=f, value="auto")
        for val in ("auto", "normal", "mirrored"):
            rb = tk.Radiobutton(row, text=val, value=val, variable=self._vars["cam_mirror"], font=("Arial", 9),
                                command=lambda: self._set_cam_field("mirror", self._vars["cam_mirror"].get(),
                                                                    redraw=True))
            rb.pack(side="left")
            add_tooltip(rb, "Whether this camera sees the motion mirrored (signed signals u / v / principal only). "
                            "auto = detected.")
        tree = self._make_tree(f, "anchors", (("block", "block", 42), ("ref", "ref", 36), ("src", "from", 56),
                                              ("id", "id", 44), ("t", "camera time (s)", 92),
                                              ("offset", "offset (s)", 76), ("corr", "score", 46),
                                              ("used", "used", 40)), height=8)
        add_tooltip(tree, "Anchors of the selected camera (time pairs camera time <-> common time): block / reference "
                          "block, where it comes from (window = correlation window, peak, start / end of a block, "
                          "manual = typed peak link), its id, the camera time, the offset there (common - camera "
                          "time), its score (correlation for windows; 0.5 .. 1 for peaks: 1 = exactly where "
                          "expected) and whether it is used for the time map: yes / no (dropped as weak or "
                          "inconsistent) / OFF (switched off by you).\nDouble-click a row to switch it off / on.")
        tree.configure(selectmode="extended")
        tree.bind("<Double-1>", lambda _e: self._toggle_anchors())
        row = tk.Frame(f)
        row.pack(fill="x", padx=4)
        self._button(row, "Switch off / on", self._toggle_anchors,
                     "Switch the selected anchors off (not used for the time map) or back on. Kept with the "
                     "project.")
        self._button(row, "All on", self._anchors_all_on,
                     "Switch every anchor of the selected camera back on.")
        self._info(f, "coarse_info", "Stage-1 summary of every camera.", mono=True)
        self._load_coarse_vars()

    def _set_anchor_sources(self) -> None:
        if self._loading_ui:
            return
        self._settings["anchor_sources"] = [k for k in ("windows", "peaks", "edges")
                                            if self._vars["src_" + k].get()]
        self._schedule_recompute()

    def _make_tree(self, parent, key, cols, height=6) -> ttk.Treeview:
        frame = tk.Frame(parent)
        frame.pack(fill="x", padx=4, pady=2)
        tree = ttk.Treeview(frame, columns=[c for c, _t, _w in cols], show="headings", height=height)
        for c, t, w in cols:
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="e")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        tree.pack(side="left", fill="x", expand=True)
        self._trees[key] = tree
        return tree

    def _load_coarse_vars(self) -> None:
        self._loading_ui = True
        s = self._settings
        for key in ("zero_frame", "jitter", "max_offset", "anchor_window", "min_corr", "peak_prom", "peak_tol"):
            self._vars[key].set(str(s.get(key, "")))
        self._vars["map_mode"].set(s.get("map_mode", "piecewise"))
        self._loading_ui = False

    def _set_setting(self, key: str, value) -> None:
        if self._loading_ui:
            return
        self._settings[key] = value
        self._schedule_recompute()

    def _use_selected_as_zero(self) -> None:
        if self._selected is None:
            self._warn("Click a frame in the motion plot first.")
            return
        c, k = self._selected
        self._settings["zero_cam"] = c
        self._loading_ui = True
        self._vars["zero_cam_combo"].current(c)
        self._vars["zero_frame"].set(str(k + 1))
        self._loading_ui = False
        self._schedule_recompute()

    def _toggle_anchors(self) -> None:
        tree = self._trees.get("anchors")
        if tree is None or not self._cams:
            return
        ids = [iid for iid in tree.selection()]
        if not ids:
            self._warn("Select anchors in the table first.")
            return
        c = self._cur_cam()
        off = set(self._cams[c].get("anchors_off") or [])
        for aid in ids:
            off ^= {aid}
        self._cams[c]["anchors_off"] = sorted(off)
        self._schedule_recompute(0)

    def _anchors_all_on(self) -> None:
        if self._cams:
            self._cams[self._cur_cam()]["anchors_off"] = []
            self._schedule_recompute(0)

    def _copy_links_to_box(self) -> None:
        text = self._links_in_use(self._cur_cam())
        if text:
            self._vars["cam_links"].set(text)

    def _links_in_use(self, c: int) -> str:
        r = self._coarse
        if r is None or c not in self._eng_cams or self._eng_cams.index(c) == r.ref:
            return ""
        return ", ".join(f"{i + 1}:{j + 1}" for i, j in sorted(r.cams[self._eng_cams.index(c)].links))

    def _update_coarse_texts(self) -> None:
        var = self._vars.get("auto_links")
        if var is not None:
            c = self._cur_cam()
            r = self._coarse
            if r is not None and c in self._eng_cams and self._eng_cams.index(c) == r.ref:
                var.set("in use: (reference camera: no links)")
            else:
                text = self._links_in_use(c)
                manual = bool(str(self._cams[c].get("links", "")).strip()) if c < len(self._cams) else False
                var.set(f"in use ({'typed' if manual else 'automatic'}): {text or '-'}")
        tree = self._trees.get("anchors")
        if tree is None:
            return
        tree.delete(*tree.get_children())
        r = self._coarse
        lines = []
        if r is not None:
            c_cur = self._cur_cam()
            for e, c in enumerate(self._eng_cams):
                cs = r.cams[e]
                if e == r.ref:
                    lines.append(f"{self._cam_name(c)}: reference camera")
                    continue
                n_used = int(cs.anchor_used.sum())
                kinds = {}
                for s, u in zip(cs.anchor_src, cs.anchor_used):
                    if u:
                        kinds[s] = kinds.get(s, 0) + 1
                lines.append(f"{self._cam_name(c)}: offset {cs.offset:+.4f} s, rate {cs.slope:.6f}, "
                             f"{'mirrored, ' if cs.sign < 0 else ''}{len(cs.links)} block links, "
                             f"{n_used}/{len(cs.anchor_tau)} anchors used"
                             + (f" ({', '.join(f'{v} {k}' for k, v in sorted(kinds.items()))})" if kinds else ""))
                if c == c_cur:
                    order = np.argsort(cs.anchor_tau, kind="stable")
                    for i in order:
                        b = int(cs.anchor_block[i])
                        rb = cs.anchor_ref[i] if i < len(cs.anchor_ref) else -1
                        off = cs.anchor_off is not None and bool(cs.anchor_off[i])
                        aid = cs.anchor_id[i] if i < len(cs.anchor_id) else f"#{i}"
                        if tree.exists(aid):
                            continue
                        tree.insert("", "end", iid=aid, values=(
                            f"B{b + 1}", f"B{rb + 1}" if rb >= 0 else "-",
                            cs.anchor_src[i] if i < len(cs.anchor_src) else "window", aid,
                            f"{cs.anchor_tau[i]:.3f}", f"{cs.anchor_t[i] - cs.anchor_tau[i]:+.4f}",
                            f"{cs.anchor_corr[i]:.3f}" if np.isfinite(cs.anchor_corr[i]) else "flat",
                            "OFF" if off else ("yes" if cs.anchor_used[i] else "no")))
            lines.extend(r.warnings)
        if self._preview_error:
            lines.append(self._preview_error)
        self._set_info("coarse_info", "\n".join(lines) if lines else "No result yet: track the cameras first.")

    # ══ Tab 5: fine sync ════════════════════════════════════════════

    def _build_fine_tab(self, f: tk.Frame) -> None:
        s = self._section(f, "Method", "Stage 2: a small extra shift per camera, searched within +- the range below "
                                       "around the stage-1 result.")
        self._vars["fine_method"] = tk.StringVar(master=f, value=self._settings.get("fine_method", "correlation"))
        for val, txt, tip in (("none", "None", "No stage 2: the stage-1 timestamps are the result."),
                              ("correlation", "Correlation (sync signals)",
                               "The shift that best correlates the camera's sync signal with the reference camera's. "
                               "No camera parameters needed."),
                              ("triangulation", "Triangulation (reprojection error)",
                               "The shift that minimizes the reprojection error of corresponding points "
                               "triangulated from the camera and the reference camera. Needs camera parameters and "
                               "corresponding cells.")):
            rb = tk.Radiobutton(s, text=txt, value=val, variable=self._vars["fine_method"], font=("Arial", 9),
                                command=lambda: self._set_setting("fine_method", self._vars["fine_method"].get()))
            rb.pack(anchor="w")
            add_tooltip(rb, tip)
        num = lambda t: self._float_or_none(t) is not None and float(t) > 0  # noqa: E731
        self._entry(s, "fine_range", "Search (intervals):", _TIPS["fine_range"],
                    on_change=lambda: self._set_setting("fine_range", self._vars["fine_range"].get()), validate=num)
        self._loading_ui = True
        self._vars["fine_range"].set(str(self._settings.get("fine_range", "1")))
        self._loading_ui = False
        row = self._row(s, "Shift model:")
        var = tk.StringVar(master=f, value=SHIFT_MODELS.get(self._settings.get("fine_model", "auto")))
        self._vars["fine_model"] = var
        cb = ttk.Combobox(row, textvariable=var, values=list(SHIFT_MODELS.values()), state="readonly", width=30)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._set_setting(
            "fine_model", next(k for k, v in SHIFT_MODELS.items() if v == var.get())))
        add_tooltip(cb, _TIPS["fine_model"])

        s2 = self._section(f, "Selected camera: triangulation data", "Camera parameters (as from the Camera "
                                                                     "Calibration node) and the mesh cells that see "
                                                                     "the same physical points as the reference "
                                                                     "camera's cells.")
        self._entry(s2, "cam_cells", "Corresponding cells:", "For triangulation: the mesh cells of THIS camera that see "
                                                             "the same physical points as the listed cells of the "
                                                             "other cameras, as row,col (1-based), in the same order "
                                                             "and the same number in every camera, e.g. '1,1 1,3 "
                                                             "3,2'.",
                    width=24, on_change=lambda: self._set_cam_field("cells", self._vars["cam_cells"].get()))
        for key, label, n in (("cmat", "camera_matrix:", "9"), ("dist", "dist_coeffs:", "4, 5, 8, 12 or 14"),
                              ("rvec", "rvec:", "3"), ("tvec", "tvec:", "3")):
            self._entry(s2, "cam_" + key, label, f"{n} numbers, separated by spaces or commas (pasted numpy output "
                                                 f"works too).",
                        width=24, on_change=lambda k=key: self._set_cam_field(k, self._vars["cam_" + k].get()))
        row = tk.Frame(s2)
        row.pack(fill="x")
        self._button(row, "Load parameters...", self._load_camera_params,
                     "Read camera_matrix, dist_coeffs, rvec, tvec of the selected camera from a .npz / .json / .yaml / "
                     ".xml file (keys such as camera_matrix / cmat / K, dist_coeffs / dvec / dist, rvec, tvec).")
        s3 = self._section(f, "Run", "Stage 2 is computed only when you press Run fine sync (stage 1 updates at "
                                     "once).")
        row = tk.Frame(s3)
        row.pack(fill="x")
        self._button(row, "Run fine sync", self._on_run_fine, "Compute the stage-2 shift of every camera.")
        self._button(row, "Clear", self._on_clear_fine, "Forget the stage-2 shifts.")
        tree = self._make_tree(f, "fine", (("cam", "camera", 90), ("shift", "shift (s)", 70),
                                           ("intv", "intervals", 58), ("model", "model", 66),
                                           ("before", "cost before", 76), ("after", "cost after", 76)), height=6)
        add_tooltip(tree, "Stage-2 result per camera: the extra shift (s and in frame intervals), the model used, "
                          "and the cost at shift 0 and at the result (correlation: 1 - r; triangulation: RMS "
                          "reprojection error in px).")
        self._info(f, "fine_info", "Messages of the last fine sync.", mono=True)

    def _load_camera_params(self) -> None:
        if not self._cams:
            return
        path = self.ask_open_filename(parent=self._inspector_win, title="Camera parameters",
                                      filetypes=[("Parameters", "*.npz *.json *.yaml *.yml *.xml"),
                                                 ("All files", "*.*")])
        if not path:
            return
        try:
            vals = read_camera_params(path)
        except Exception as exc:
            self._warn(f"Cannot read the parameters: {exc}")
            return
        for key, arr in vals.items():
            self._vars["cam_" + key].set(" ".join(f"{v:.12g}" for v in np.asarray(arr).ravel()))

    def _on_run_fine(self) -> None:
        snap = self._preview_inputs()

        def work(task: _Task):
            task.progress(0, 0, "Stage 1 (coarse sync)")
            pre = self._compute_preview(snap)
            task.check()
            fine, msgs = self._compute_fine(pre, task)
            return pre, fine, msgs

        def done(r):
            pre, fine, msgs = r
            self._adopt_preview(pre)
            self._fine = {c: (self._coarse_version, res) for c, res in fine.items()}
            self._set_info("fine_info", "\n".join(msgs) if msgs else "done")
            self._redraw_all()
        self._run_task("Fine sync", work, done)

    def _on_clear_fine(self) -> None:
        self._fine = {}
        self._update_fine_texts()
        self._redraw_all()

    def _update_fine_texts(self) -> None:
        tree = self._trees.get("fine")
        if tree is None:
            return
        tree.delete(*tree.get_children())
        for c in range(len(self._cams)):
            held = self._fine.get(c)
            if held is None:
                continue
            res = held[1]
            dt = self._interval(c) or 1.0
            stale = held[0] != self._coarse_version
            tree.insert("", "end", values=(self._cam_name(c) + (" (old)" if stale else ""), f"{res.shift:+.5f}",
                                           f"{res.shift / dt:+.3f}", res.model, f"{res.cost_before:.4g}",
                                           f"{res.cost_after:.4g}"))

    # ══ Tab 6: results ══════════════════════════════════════════════

    def _build_result_tab(self, f: tk.Frame) -> None:
        tree = self._make_tree(f, "result", (("cam", "camera", 110), ("frames", "frames", 60),
                                             ("first", "first t (s)", 84), ("last", "last t (s)", 84),
                                             ("rate", "mean dt (s)", 90), ("fine", "fine (s)", 70)), height=8)
        add_tooltip(tree, "Preview per camera: frames, timestamp of the first and last frame on the common timeline, "
                          "the mean frame interval found, and the stage-2 shift included.")
        row = tk.Frame(f)
        row.pack(fill="x", padx=4)
        self._button(row, "Apply", self._on_apply, "Send the previewed timestamps to the output pins.")
        row = tk.Frame(f)
        row.pack(fill="x", padx=4)
        for ext in ("npz", "csv", "xlsx"):
            self._button(row, f"Export .{ext}", lambda x=ext: self._export(x),
                         f"Save the APPLIED result as .{ext}: per camera and frame the file, the timestamp, "
                         f"loading block / hold, the sync signal.")
        self._info(f, "result_info", "Whether the output pins carry the current preview.", mono=True)

    def _update_result_texts(self) -> None:
        tree = self._trees.get("result")
        if tree is None:
            return
        tree.delete(*tree.get_children())
        if self._coarse is not None:
            for e, c in enumerate(self._eng_cams):
                t = self._final_times(e)
                fine = self._fine_of(c, current_only=False)
                tree.insert("", "end", values=(self._cam_name(c), len(t), f"{t[0]:.4f}", f"{t[-1]:.4f}",
                                               f"{(t[-1] - t[0]) / max(1, len(t) - 1):.7g}",
                                               f"{fine.shift:+.4f}" if fine is not None else "-"))
        txt = "applied: " + (", ".join(self._applied.get("names", [])) if self._applied else "nothing yet")
        if self._preview_error:
            txt += "\n" + self._preview_error
        self._set_info("result_info", txt)

    # ══ Recompute scheduling ════════════════════════════════════════

    def _schedule_recompute(self, delay: int = 250) -> None:
        if not self.is_inspector_open():
            return
        if self._after_id is not None:
            try:
                self.canvas.after_cancel(self._after_id)
            except Exception:
                pass
        self._after_id = self.canvas.after(delay, self._recompute_and_redraw)

    def _recompute_and_redraw(self, quiet: bool = False) -> None:
        """Recompute the preview in a worker thread (stage 1 can take seconds
        for long videos). A newer request drops an older computation; when it
        takes longer than SHOW_PROGRESS_AFTER_S, a bar above the plots says so
        and offers Cancel (not for the quiet live updates while tracking)."""
        self._after_id = None
        if self._task is not None:                 # the task ends with its own redraw
            self._preview_dirty = True
            return
        snap = self._preview_inputs()
        self._preview_gen += 1
        job = {"gen": self._preview_gen, "t0": time.time(), "done": False, "result": None, "quiet": quiet}
        self._preview_job = job

        def body():
            job["result"] = self._compute_preview(snap)
            job["done"] = True
        th = threading.Thread(target=body, daemon=True, name="multicam-preview")
        th.start()
        th.join(0.05)                              # small jobs: no flicker, no extra poll
        self._poll_preview(job)

    def _poll_preview(self, job: dict) -> None:
        if job["gen"] != self._preview_gen or not self.is_inspector_open():
            return                                 # dropped (newer request or cancelled)
        if job["done"]:
            self._preview_job = None
            self._last_preview_s = time.time() - job["t0"]
            self._show_busy(None)
            self._adopt_preview(job["result"])
            self._redraw_all()
            return
        el = time.time() - job["t0"]
        if el > SHOW_PROGRESS_AFTER_S and not job["quiet"]:
            self._show_busy(f"Updating the preview (stage 1) ...  {el:.1f} s")
        self.canvas.after(TASK_POLL_MS, lambda: self._poll_preview(job))

    def _cancel_preview(self) -> None:
        self._preview_gen += 1
        self._preview_job = None
        self._show_busy("Preview update cancelled: the plots show the previous settings. Change a setting (or "
                        "press Refresh) to update.", cancellable=False)

    def _show_busy(self, text: str | None, cancellable: bool = True) -> None:
        """The bar above the plots: None hides it."""
        b = self._busy
        if b is None:
            return
        try:
            if text is None:
                b["frame"].pack_forget()
                b["bar"].stop()
                return
            b["label"].configure(text=text)
            if cancellable:
                b["bar"].pack(side="left", padx=4)
                b["bar"].start(15)
                b["cancel"].configure(text="Cancel", command=self._cancel_preview)
            else:
                b["bar"].stop()
                b["bar"].pack_forget()
                b["cancel"].configure(text="Refresh", command=self._recompute_and_redraw)
            if not b["frame"].winfo_ismapped():
                b["frame"].pack(fill="x", before=self._views)
        except tk.TclError:
            pass

    # ══ Background jobs with a progress dialog ══════════════════════

    def _run_task(self, title: str, work, on_done, error_title: str | None = None) -> None:
        """Run work(task) in a worker thread; on_done(result) follows in the
        Tk thread (not after Cancel or an error). A modal progress dialog
        with Cancel appears when the job takes longer than
        SHOW_PROGRESS_AFTER_S. One job at a time."""
        if self._task is not None:
            self._warn(f"'{self._task.title}' is still running.")
            return
        if self._after_id is not None:             # a pending preview runs after the job
            try:
                self.canvas.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
            self._preview_dirty = True
        task = _Task(title)
        self._task = task

        def body():
            try:
                task.result = work(task)
            except Cancelled:
                task.cancel_event.set()
            except Exception as exc:
                task.error = f"{type(exc).__name__}: {exc}"
            finally:
                task.finished = True
        th = threading.Thread(target=body, daemon=True, name="multicam-task")
        th.start()
        th.join(0.05)
        self._poll_task(task, on_done, error_title or title)

    def _poll_task(self, task: _Task, on_done, error_title: str) -> None:
        self._task_poll_id = None
        if task is not self._task:                 # dropped (inspector closed)
            return
        if not task.finished:
            if time.time() - task.t0 > SHOW_PROGRESS_AFTER_S:
                self._update_task_dialog(task)
            self._task_poll_id = self.canvas.after(TASK_POLL_MS, lambda: self._poll_task(task, on_done,
                                                                                         error_title))
            return
        self._task = None
        self._close_task_dialog()
        if task.error:
            self._warn(f"{error_title}: {task.error}")
        elif not task.cancelled():
            try:
                on_done(task.result)
            except tk.TclError:
                pass
        if self._preview_dirty:
            self._preview_dirty = False
            self._schedule_recompute(0)

    def _update_task_dialog(self, task: _Task) -> None:
        dlg = self._task_dlg
        parent = self._inspector_win or self.canvas.winfo_toplevel()
        try:
            if dlg is None or not dlg["win"].winfo_exists():
                win = tk.Toplevel(parent)
                win.title(task.title)
                win.transient(parent)
                win.resizable(False, False)
                f = tk.Frame(win, padx=14, pady=10)
                f.pack(fill="both", expand=True)
                head = tk.Label(f, text=task.title, font=("Arial", 10, "bold"), anchor="w")
                head.pack(fill="x")
                text = tk.Label(f, text="", font=("Arial", 9), anchor="w", justify="left", wraplength=380)
                text.pack(fill="x", pady=(4, 2))
                bar = ttk.Progressbar(f, mode="determinate", length=380)
                bar.pack(fill="x", pady=4)
                count = tk.Label(f, text="", font=("Consolas", 9), anchor="w")
                count.pack(fill="x")
                btn = tk.Button(f, text="Cancel", width=10, command=lambda: self._cancel_task(task))
                btn.pack(pady=(8, 0))
                add_tooltip(btn, "Stop this operation. Nothing is changed by a cancelled operation.")
                win.protocol("WM_DELETE_WINDOW", lambda: self._cancel_task(task))
                win.bind("<Escape>", lambda _e: self._cancel_task(task))
                win.update_idletasks()
                px, py = parent.winfo_rootx(), parent.winfo_rooty()
                pw, ph = parent.winfo_width(), parent.winfo_height()
                win.geometry(f"+{px + max(0, (pw - win.winfo_width()) // 2)}+"
                             f"{py + max(0, (ph - win.winfo_height()) // 3)}")
                try:
                    win.grab_set()                 # modal: settings must not change meanwhile
                except tk.TclError:
                    pass
                dlg = self._task_dlg = {"win": win, "text": text, "bar": bar, "count": count, "btn": btn,
                                        "mode": "determinate"}
            el = time.time() - task.t0
            dlg["text"].configure(text=task.text or task.title)
            if task.total > 0:
                if dlg["mode"] != "determinate":
                    dlg["bar"].stop()
                    dlg["bar"].configure(mode="determinate")
                    dlg["mode"] = "determinate"
                dlg["bar"].configure(maximum=task.total, value=task.done)
                eta = (_fmt_time(el * (task.total - task.done) / task.done) if task.done > 0 else "estimating ...")
                dlg["count"].configure(text=f"{task.done}/{task.total} ({100 * task.done // task.total}%)   "
                                            f"elapsed {_fmt_time(el)}   ETA {eta}")
            else:
                if dlg["mode"] != "indeterminate":
                    dlg["bar"].configure(mode="indeterminate")
                    dlg["bar"].start(15)
                    dlg["mode"] = "indeterminate"
                dlg["count"].configure(text=f"elapsed {_fmt_time(el)}")
            if task.cancelled():
                dlg["btn"].configure(state="disabled", text="Cancelling ...")
        except tk.TclError:
            pass

    def _cancel_task(self, task: _Task) -> None:
        task.cancel_event.set()
        if self._task_dlg is not None:
            try:
                self._task_dlg["btn"].configure(state="disabled", text="Cancelling ...")
            except tk.TclError:
                pass

    def _close_task_dialog(self) -> None:
        dlg, self._task_dlg = self._task_dlg, None
        if dlg is not None:
            try:
                dlg["win"].grab_release()
                dlg["win"].destroy()
            except tk.TclError:
                pass

    def _redraw_all(self) -> None:
        if not self.is_inspector_open():
            return
        self._update_cam_texts()
        self._update_track_texts()
        self._update_signal_texts()
        self._update_blocks_in_use()
        self._update_blk_info()
        self._update_coarse_texts()
        self._update_fine_texts()
        self._update_result_texts()
        self._redraw_motion()
        self._redraw_timing()
        self._redraw_fine_plot()
        self._mk_redraw()

    def _update_signal_texts(self) -> None:
        lines = []
        for e, c in enumerate(self._eng_cams):
            sg = self._sigs[e] if e < len(self._sigs) else None
            if sg is None:
                continue
            ser = self._series[e]
            pts = (f"{len(ser.signal_points)} of {ser.points.shape[1]} points" if ser.signal_points is not None
                   else f"all {ser.points.shape[1]} points")
            lines.append(f"{self._cam_name(c)}: {pts}, {len(sg.x)} frames, {len(sg.blocks)} blocks, "
                         f"{int(sg.spike.sum())} spikes, noise {sg.noise:.3g} px, threshold {sg.threshold:.3g} px")
        missing = [self._cam_name(c) for c in range(len(self._cams)) if c not in self._eng_cams]
        if missing:
            lines.append("not used (no tracking result or no valid interval): " + ", ".join(missing))
        self._set_info("signal_info", "\n".join(lines))

    def _on_tab_changed(self, nb) -> None:
        if self._views is None:
            return
        tab = nb.index(nb.select())
        view = {1: "image", 4: "fine", 5: "markers"}.get(tab, "motion")
        self._views.select(self._view_frames[view])
        if view == "image":
            self._redraw_image()

    # ══ Views (right side) ══════════════════════════════════════════

    def _build_views(self, right: tk.Frame) -> None:
        busy = tk.Frame(right, bg="#fff6d5")
        lab = tk.Label(busy, text="", bg="#fff6d5", font=("Arial", 8), anchor="w")
        lab.pack(side="left", fill="x", expand=True, padx=4)
        add_tooltip(lab, "The plots are being recomputed for the changed settings (stage 1 can take seconds for "
                         "long recordings). Until then they show the previous result.")
        btn = tk.Button(busy, text="Cancel", font=("Arial", 8), command=self._cancel_preview)
        btn.pack(side="right", padx=4, pady=1)
        add_tooltip(btn, "Cancel: stop updating the preview (the plots keep the previous result). Refresh: "
                         "compute it again.")
        bar = ttk.Progressbar(busy, mode="indeterminate", length=120)
        add_tooltip(bar, "Moves while the preview is being recomputed.")
        self._busy = {"frame": busy, "label": lab, "bar": bar, "cancel": btn}
        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        self._views = nb
        self._view_frames = {}
        for key, title in (("motion", "Motion plot"), ("timing", "Timing"), ("image", "Image / mesh"),
                           ("fine", "Fine sync cost")):
            fr = tk.Frame(nb, bg="#ffffff")
            nb.add(fr, text=title)
            self._view_frames[key] = fr
        self._mk_build_view(nb)
        fr = self._view_frames["motion"]
        bar = tk.Frame(fr, bg="#ffffff")
        bar.pack(fill="x")
        tk.Label(bar, text="x axis:", bg="#ffffff", font=("Arial", 9)).pack(side="left")
        self._vars["x_mode"] = tk.StringVar(master=fr, value=X_MODES[2])
        cb = ttk.Combobox(bar, textvariable=self._vars["x_mode"], values=list(X_MODES), state="readonly", width=22)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._redraw_motion(keep_view=False))
        add_tooltip(cb, "Frame index or camera time: each camera on its own axis (before syncing). Common time: all "
                        "cameras on the common timeline (after stage 1, or including stage 2); corresponding blocks "
                        "should then line up vertically.")
        self._vars["show_links"] = tk.BooleanVar(master=fr, value=True)
        ch = tk.Checkbutton(bar, text="block links", variable=self._vars["show_links"], bg="#ffffff",
                            command=lambda: self._redraw_motion())
        ch.pack(side="left", padx=6)
        add_tooltip(ch, "Draw thin lines joining the first frames of corresponding loading blocks.")
        self._vars["show_peaks"] = tk.BooleanVar(master=fr, value=True)
        ch = tk.Checkbutton(bar, text="peaks", variable=self._vars["show_peaks"], bg="#ffffff",
                            command=lambda: self._redraw_motion())
        ch.pack(side="left", padx=2)
        add_tooltip(ch, "Show the peaks of every block (numbered block.peak, e.g. 2.3) and the lines joining paired "
                        "peaks to the reference camera's. Filled = paired and used; hollow = not paired or not "
                        "used. Ctrl+click a peak of a camera, then the matching peak of the reference camera, to "
                        "pair them by hand (Coarse tab, 'Peak links'). Needs 'peaks' in Coarse > Anchors from.")
        self._vars["show_markers"] = tk.BooleanVar(master=fr, value=False)
        ch = tk.Checkbutton(bar, text="markers", variable=self._vars["show_markers"], bg="#ffffff",
                            command=lambda: self._redraw_motion())
        ch.pack(side="left", padx=2)
        add_tooltip(ch, "Draw a dot on every data point (every tracked frame) of the curves, to see where the frames "
                        "are -- useful when zoomed in. Slower to draw for very long recordings.")
        self._vars["edit_blocks"] = tk.BooleanVar(master=fr, value=False)
        ch = tk.Checkbutton(bar, text="edit block edges", variable=self._vars["edit_blocks"], bg="#ffffff",
                            command=lambda: self._redraw_motion())
        ch.pack(side="left", padx=2)
        add_tooltip(ch, "When ticked:\n"
                        "- drag the left or right edge of a green block (the cursor turns into <->) to move it to "
                        "another frame;\n"
                        "- Shift+drag over a stretch of a camera's row to ADD a block there (e.g. motion that was "
                        "not recognized; overlapping blocks are merged);\n"
                        "- Shift+click inside a block to REMOVE it (you are asked first).\n"
                        "That camera's blocks then become hand-made (Signals tab, 'Blocks (frames)'; 'Automatic' "
                        "there undoes it). Zoom in to place an edge on an exact frame; tick 'markers' to see the "
                        "frames. Dragging elsewhere still pans. Adding or removing a block renumbers the blocks "
                        "after it: check typed block links and peak links.")
        lab = tk.Label(bar, text="click = select frame, drag = pan, wheel = zoom (ctrl: x, shift: y), "
                                 "double-click = reset", bg="#ffffff", fg="#666666", font=("Arial", 8))
        lab.pack(side="right")
        add_tooltip(lab, "Mouse in the plots: click = select that frame (shown in the Coarse tab; 'Use selected "
                         "frame' makes it the time-zero frame), drag = pan, wheel = zoom (with Ctrl only along x, "
                         "with Shift only along y), double-click = back to the whole recording.")
        self._make_figure("motion", fr)
        self._make_figure("timing", self._view_frames["timing"])
        self._make_figure("fine", self._view_frames["fine"])
        bar = tk.Frame(self._view_frames["image"], bg="#ffffff")
        bar.pack(fill="x")
        self._img_hint = tk.Label(bar, text="", bg="#ffffff", fg="#666666", font=("Arial", 8), anchor="w")
        self._img_hint.pack(side="left", fill="x", expand=True)
        add_tooltip(self._img_hint, "Zoom of the image (screen pixels per image pixel) and what the mouse does in "
                                    "the image now.")
        b = tk.Button(bar, text="Fit", font=("Arial", 8), command=self._img_fit)
        b.pack(side="right", padx=2, pady=1)
        add_tooltip(b, "Show the whole image (same as a double-click on it).")
        b = tk.Button(bar, text="Use all templates", font=("Arial", 8), command=self._use_all_templates)
        b.pack(side="right", padx=2, pady=1)
        add_tooltip(b, "Forget the chosen (orange) templates: the sync signal of this camera is made from all "
                       "templates again.")
        self._img_hint.pack_forget()                     # the buttons keep their room; the hint gets the rest
        self._img_hint.pack(side="left", fill="x", expand=True)
        c = tk.Canvas(self._view_frames["image"], bg="#202020", highlightthickness=0)
        c.pack(fill="both", expand=True)
        c.bind("<Configure>", lambda _e: self._redraw_image(reload=False))
        c.bind("<ButtonPress-1>", self._on_img_press)
        c.bind("<B1-Motion>", self._on_img_drag)
        c.bind("<ButtonRelease-1>", self._on_img_release)
        c.bind("<Double-Button-1>", lambda _e: self._img_fit())
        for btn in ("2", "3"):                      # middle / right drag: pan in any mode
            c.bind(f"<ButtonPress-{btn}>", self._on_img_pan_press)
            c.bind(f"<B{btn}-Motion>", self._on_img_pan_drag)
            c.bind(f"<ButtonRelease-{btn}>", self._on_img_pan_release)
        c.bind("<MouseWheel>", self._on_img_wheel)
        c.bind("<Button-4>", self._on_img_wheel)    # X11 wheel
        c.bind("<Button-5>", self._on_img_wheel)
        c.bind("<Motion>", self._on_img_hover)
        c.bind("<Escape>", lambda _e: self._set_tlbr_mode(False))
        c.bind("<Enter>", lambda _e: c.focus_set())
        add_tooltip(c, "The selected camera's preview frame: the mesh region and every template (blue), the "
                       "mesh points (yellow) and the tracked points (red). Wheel = zoom, drag = pan, "
                       "double-click = fit. With 'Drag TL/BR in image' on, dragging sets the mesh region "
                       "(right / middle drag still pans).\n"
                       "Choosing the templates for the Motion plot's curve (the sync signal): Ctrl+click a "
                       "template = choose / unchoose it; Ctrl+drag = choose every template the rectangle touches; "
                       "Ctrl+Shift+drag = unchoose them. Chosen templates are orange; with none chosen, all are "
                       "used. Lost points (and spikes) are left out either way.", name=f"{self.NODE_TYPE}__image_canvas")
        self._img_canvas = c
        self._update_img_hint()

    def _make_figure(self, key: str, parent) -> None:
        fig = Figure(figsize=(7, 6), dpi=100)
        mpl = FigureCanvasTkAgg(fig, master=parent)
        widget = mpl.get_tk_widget()
        widget.pack(fill="both", expand=True)
        for seq in ("<Configure>", "<Map>"):          # after matplotlib's own handlers (dpi change on <Map>)
            widget.bind(seq, lambda _e: widget.after_idle(lambda: self._fit_figure(key, draw=True)), add="+")
        self._mpl[key] = (fig, mpl)
        nav = {"pan": None, "extent": {}, "link_x": False}
        self._nav[key] = nav
        mpl.mpl_connect("scroll_event", lambda ev: self._on_scroll(key, ev))
        mpl.mpl_connect("button_press_event", lambda ev: self._on_press(key, ev))
        mpl.mpl_connect("motion_notify_event", lambda ev: self._on_drag(key, ev))
        mpl.mpl_connect("button_release_event", lambda ev: self._on_release(key, ev))

    def _fit_figure(self, key: str, draw: bool = False) -> None:
        """Make the figure exactly as large as its widget. With Windows display
        scaling, matplotlib can switch the figure dpi (e.g. 100 -> 125) after
        the last resize event and then render a figure larger than the
        widget, cutting off its right and bottom parts."""
        if key not in self._mpl:
            return
        fig, mpl = self._mpl[key]
        w = mpl.get_tk_widget()
        try:
            pw, ph = w.winfo_width(), w.winfo_height()
        except tk.TclError:                 # inspector closed meanwhile
            return
        if pw > 20 and ph > 20:
            size = (pw / fig.dpi, ph / fig.dpi)
            if np.allclose(fig.get_size_inches(), size, atol=0.01):
                return
            fig.set_size_inches(*size, forward=False)
            if draw:
                mpl.draw_idle()

    # -- generic pan / zoom ----------------------------------------------
    def _axes_to_move(self, key, ax):
        fig, _mpl = self._mpl[key]
        if self._nav[key]["link_x"]:
            return list(fig.axes)
        return [ax]

    def _on_scroll(self, key, ev) -> None:
        ax = ev.inaxes
        if ax is None or ev.xdata is None:
            return
        factor = 0.8 if ev.button == "up" else 1.25
        mods = (ev.key or "").lower()
        if "shift" not in mods:
            for a in self._axes_to_move(key, ax):
                xl = a.get_xlim()
                a.set_xlim([ev.xdata - (ev.xdata - v) * factor for v in xl])
        if "control" not in mods and "ctrl" not in mods:
            yl = ax.get_ylim()
            ax.set_ylim([ev.ydata - (ev.ydata - v) * factor for v in yl])
        self._mpl[key][1].draw_idle()

    EDGE_GRAB_PX = 6

    def _edge_at(self, ax, ev):
        """(engine camera, block index, 0 = start / 1 = end) of the block edge
        under the mouse in a motion-plot row, or None."""
        c = getattr(ax, "_cam", None)
        if c is None or c not in self._eng_cams or not self._vars["edit_blocks"].get():
            return None
        e = self._eng_cams.index(c)
        x = self._x_values(e, self._vars["x_mode"].get())
        best = None
        for bi, (a, b) in enumerate(self._sigs[e].blocks):
            for side, xe in ((0, x[a]), (1, x[b])):
                d = abs(ax.transData.transform((xe, 0))[0] - ev.x)
                if d <= self.EDGE_GRAB_PX and (best is None or d < best[0]):
                    best = (d, (e, bi, side))
        return best[1] if best else None

    def _on_press(self, key, ev) -> None:
        ax = ev.inaxes
        if ax is None or ev.button != 1:
            return
        nav = self._nav[key]
        if (key == "motion" and not ev.dblclick and self._coarse is not None and self._vars["show_peaks"].get()
                and any(m in (ev.key or "").lower() for m in ("control", "ctrl"))):
            self._pick_peak(ax, ev)                      # Ctrl+click: pair two peaks by hand
            return
        if (key == "motion" and not ev.dblclick and self._vars["edit_blocks"].get()
                and "shift" in (ev.key or "").lower() and getattr(ax, "_cam", None) in self._eng_cams):
            # Shift+drag: a new block; Shift+click on a block: remove it
            nav["newblk"] = {"ax": ax, "x0": ev.xdata, "px": ev.x,
                             "span": ax.axvspan(ev.xdata, ev.xdata, color="#ff9800", alpha=0.3, lw=0, zorder=4)}
            return
        if key == "motion" and not ev.dblclick:
            edge = self._edge_at(ax, ev)
            if edge is not None:                         # drag a block edge
                nav["edge"] = {"ax": ax, "edge": edge,
                               "line": ax.axvline(ev.xdata, color="#d84315", lw=1.5, zorder=5)}
                return
        if ev.dblclick:
            for a in self._mpl[key][0].axes:
                ext = nav["extent"].get(id(a))
                if ext:
                    a.set_xlim(ext[0])
                    a.set_ylim(ext[1])
            nav["pan"] = None
            self._mpl[key][1].draw_idle()
            return
        inv = ax.transData.inverted()
        nav["pan"] = {"ax": ax, "inv": inv, "x0": ev.x, "y0": ev.y, "d0": inv.transform((ev.x, ev.y)),
                      "lims": {id(a): (a.get_xlim(), a.get_ylim()) for a in self._mpl[key][0].axes},
                      "moved": False}

    def _on_drag(self, key, ev) -> None:
        nb = self._nav[key].get("newblk")
        if nb is not None:
            if ev.inaxes is nb["ax"] and ev.xdata is not None:
                a, b = sorted((nb["x0"], ev.xdata))
                nb["span"].remove()
                nb["span"] = nb["ax"].axvspan(a, b, color="#ff9800", alpha=0.3, lw=0, zorder=4)
                nb["x1"] = ev.xdata
                self._mpl[key][1].draw_idle()
            return
        ed = self._nav[key].get("edge")
        if ed is not None:
            if ev.inaxes is ed["ax"] and ev.xdata is not None:
                ed["line"].set_xdata([ev.xdata, ev.xdata])
                self._mpl[key][1].draw_idle()
            return
        st = self._nav[key]["pan"]
        if key == "motion" and not st and ev.inaxes is not None:   # hover: show where an edge can be grabbed
            widget = self._mpl[key][1].get_tk_widget()
            cursor = "sb_h_double_arrow" if self._edge_at(ev.inaxes, ev) is not None else ""
            try:
                if widget.cget("cursor") != cursor:
                    widget.configure(cursor=cursor)
            except tk.TclError:
                pass
        if not st or ev.x is None:
            return
        if abs(ev.x - st["x0"]) + abs(ev.y - st["y0"]) > 3:
            st["moved"] = True
        if not st["moved"]:
            return
        d = st["inv"].transform((ev.x, ev.y))
        dx, dy = d[0] - st["d0"][0], d[1] - st["d0"][1]
        for a in self._axes_to_move(key, st["ax"]):
            xl, _yl = st["lims"][id(a)]
            a.set_xlim(xl[0] - dx, xl[1] - dx)
        xl, yl = st["lims"][id(st["ax"])]
        st["ax"].set_ylim(yl[0] - dy, yl[1] - dy)
        self._mpl[key][1].draw_idle()

    def _on_release(self, key, ev) -> None:
        nb = self._nav[key].pop("newblk", None)
        if nb is not None:
            e = self._eng_cams.index(nb["ax"]._cam)
            if ev.x is not None and abs(ev.x - nb["px"]) > 3 and nb.get("x1") is not None:
                self._add_block(e, nb["x0"], nb["x1"])
            else:
                self._remove_block_at(e, nb["x0"])
            return
        ed = self._nav[key].pop("edge", None)
        if ed is not None:
            xv = float(ed["line"].get_xdata()[0])
            self._move_block_edge(*ed["edge"], xv)
            return
        st = self._nav[key]["pan"]
        self._nav[key]["pan"] = None
        if st and not st["moved"] and key == "motion":
            self._select_at(st["ax"], st["d0"][0])
        elif st and not st["moved"] and key == "markers":
            self._mk_select_at(st["ax"], st["d0"][0])

    def _nearest_row(self, e: int, xv: float) -> int:
        """Tracked row of engine camera e nearest to x value xv (plot units)."""
        x = self._x_values(e, self._vars["x_mode"].get())
        j = int(np.clip(np.searchsorted(x, xv), 0, len(x) - 1))
        if j > 0 and abs(x[j - 1] - xv) < abs(x[j] - xv):
            j -= 1
        return j

    def _add_block(self, e: int, xa: float, xb: float) -> None:
        """A new block from x value xa to xb (Shift+drag); overlapping blocks
        are merged with it. The camera's blocks become hand-made."""
        ser, sg = self._series[e], self._sigs[e]
        a, b = sorted((self._nearest_row(e, xa), self._nearest_row(e, xb)))
        rows = [tuple(r) for r in sg.blocks] + [(a, b)]
        frames = [(int(ser.frames[i]), int(ser.frames[j])) for i, j in rows]
        rows = eng.manual_block_rows(ser.frames, frames)          # sorted, overlaps merged
        self._set_blocks_text(self._eng_cams[e], self.block_text(ser.frames, rows))
        self._set_info("selected_info", f"{self._cam_name(self._eng_cams[e])}: block added, frames "
                                        f"{int(ser.frames[a]) + 1}-{int(ser.frames[b]) + 1}")

    def _remove_block_at(self, e: int, xv: float) -> None:
        """Shift+click inside a block: remove it (after asking)."""
        ser, sg = self._series[e], self._sigs[e]
        j = self._nearest_row(e, xv)
        hit = next((bi for bi, (a, b) in enumerate(sg.blocks) if a <= j <= b), None)
        if hit is None:
            self._redraw_motion()
            return
        a, b = sg.blocks[hit]
        c = self._eng_cams[e]
        if not messagebox.askyesno(self.DISPLAY_NAME, f"Remove block B{hit + 1} (frames {int(ser.frames[a]) + 1}-"
                                   f"{int(ser.frames[b]) + 1}) of {self._cam_name(c)}?\n\nThe blocks after it get "
                                   "new numbers: check typed block links and peak links afterwards.",
                                   parent=self._inspector_win):
            self._redraw_motion()
            return
        rows = [r for bi, r in enumerate(sg.blocks) if bi != hit]
        self._set_blocks_text(c, self.block_text(ser.frames, rows))

    def _move_block_edge(self, e: int, bi: int, side: int, xv: float) -> None:
        """Move edge `side` of block `bi` of engine camera e to the tracked
        frame nearest to x value xv; the camera's blocks become hand-made."""
        ser, sg = self._series[e], self._sigs[e]
        x = self._x_values(e, self._vars["x_mode"].get())
        j = int(np.clip(np.searchsorted(x, xv), 0, len(x) - 1))
        if j > 0 and abs(x[j - 1] - xv) < abs(x[j] - xv):
            j -= 1
        rows = [list(b) for b in sg.blocks]
        rows[bi][side] = j
        if rows[bi][0] > rows[bi][1]:                     # dragged past the other edge: a one-frame block
            rows[bi][1 - side] = j
        text = self.block_text(ser.frames, [tuple(r) for r in rows])
        self._set_blocks_text(self._eng_cams[e], text)

    def _remember_extent(self, key) -> None:
        fig, _mpl = self._mpl[key]
        self._nav[key]["extent"] = {id(a): (a.get_xlim(), a.get_ylim()) for a in fig.axes}

    # -- motion plot -------------------------------------------------------
    def _x_values(self, e: int, mode: str) -> np.ndarray:
        ser = self._series[e]
        if mode == X_MODES[0]:
            return ser.frames + 1.0
        if mode == X_MODES[1] or self._coarse is None:
            return ser.prior_times()[ser.frames]
        if mode == X_MODES[2]:
            return self._coarse.cams[e].t_all[ser.frames]
        return self._final_times(e)[ser.frames]

    def _plot_order(self) -> list[int]:
        """Engine indices, the reference camera first."""
        order = list(range(len(self._series)))
        if self._coarse is not None and self._coarse.ref in order:
            order.remove(self._coarse.ref)
            order.insert(0, self._coarse.ref)
        return order

    def _redraw_motion(self, keep_view: bool = True) -> None:
        if "motion" not in self._mpl:
            return
        self._fit_figure("motion")
        fig, mpl = self._mpl["motion"]
        mode = self._vars["x_mode"].get()
        common = mode in X_MODES[2:] and self._coarse is not None
        old = {}
        if keep_view and fig.axes and getattr(self, "_motion_mode", None) == mode:
            # Only views the user zoomed / panned are kept; an untouched view
            # follows the data (e.g. the frames being tracked).
            ext = self._nav["motion"]["extent"]
            old = {getattr(a, "_cam", None): (a.get_xlim(), a.get_ylim()) for a in fig.axes
                   if id(a) not in ext or not (np.allclose(ext[id(a)][0], a.get_xlim())
                                               and np.allclose(ext[id(a)][1], a.get_ylim()))}
        self._motion_mode = mode
        fig.clf()
        order = self._plot_order()
        if not order:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, self._preview_error or "No tracked camera yet.\nCameras tab: add cameras;\n"
                    "Tracking tab: run the tracking.", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            mpl.draw_idle()
            return
        n = len(order)
        axes = []
        for row, e in enumerate(order):
            ax = fig.add_subplot(n, 1, row + 1, sharex=axes[0] if (axes and common) else None)
            ax._cam = self._eng_cams[e]
            axes.append(ax)
            ser, sg = self._series[e], self._sigs[e]
            x = self._x_values(e, mode)
            color = CAM_COLORS[self._eng_cams[e] % len(CAM_COLORS)]
            for bi, (a, b) in enumerate(sg.blocks):
                ax.axvspan(x[a], x[b], color=BLOCK_SHADE, lw=0, zorder=0)
                ax.text(x[a], 1.0, f" B{bi + 1}", transform=ax.get_xaxis_transform(), fontsize=7, va="top",
                        color="#214d2d")
            markers = self._vars["show_markers"].get()
            ax.plot(x, sg.x, "-", lw=0.8, color=color, marker="o" if markers else None, ms=2.5,
                    mfc=color, mec=color)
            if self._vars["edit_blocks"].get():
                for a, b in sg.blocks:                   # grab handles: the block edges
                    for xe in (x[a], x[b]):
                        ax.axvline(xe, color="#2e7d32", lw=1.2, ls=":", zorder=1)
            sp = np.flatnonzero(sg.spike)
            if len(sp):                          # at the cleaned value: a spike must not stretch the y axis
                ax.plot(x[sp], sg.x[sp], "x", ms=5, color=SPIKE_COLOR)
            label = self._cam_name(self._eng_cams[e])
            if ser.signal_points is not None:
                label += f" [{len(ser.signal_points)} pts]"
            if self._coarse is not None and e == self._coarse.ref:
                label += " (ref)"
                k0 = self._coarse_params().zero_frame
                if mode == X_MODES[0]:
                    xz = k0 + 1
                elif mode == X_MODES[1]:
                    xz = ser.prior_times()[min(k0, ser.n_frames - 1)]
                else:
                    xz = 0.0
                ax.axvline(xz, color="#d62728", lw=1.0)
            ax.set_ylabel(label, fontsize=8, color=color)
            ax.tick_params(labelsize=7)
            if self._selected is not None and self._selected[0] == self._eng_cams[e]:
                k = self._selected[1]
                j = np.searchsorted(ser.frames, k)
                if j < len(ser.frames) and ser.frames[j] == k:
                    ax.axvline(x[j], color="#ff7f0e", lw=0.8, ls="--")
        axes[-1].set_xlabel({X_MODES[0]: "frame", X_MODES[1]: "camera time (s)"}.get(mode, "common time (s)"))
        fig.subplots_adjust(left=0.1, right=0.98, top=0.98, bottom=0.07, hspace=0.3)
        for ax in axes:
            ax.relim()
            ax.autoscale_view()
        if self._vars["show_links"].get() and self._coarse is not None:
            self._draw_links(fig, axes, order, mode)
        if self._vars["show_peaks"].get() and self._coarse is not None:
            self._draw_peaks(fig, axes, order, mode)
        self._nav["motion"]["link_x"] = common
        self._remember_extent("motion")
        for ax in axes:
            if ax._cam in old:
                ax.set_xlim(old[ax._cam][0])
                ax.set_ylim(old[ax._cam][1])
        mpl.draw_idle()

    def _draw_links(self, fig, axes, order, mode) -> None:
        """Thin lines joining the first frames of corresponding loading blocks,
        from each plot row to the next (only block starts, to keep it readable)."""
        r = self._coarse
        # group id per (engine camera, block): the reference block it is linked to
        groups: dict[int, dict[int, int]] = {}
        for e in order:
            if e == r.ref:
                groups[e] = {j: j for j in range(len(self._sigs[e].blocks))}
            else:
                groups[e] = {i: j for i, j in r.cams[e].links}
        for row in range(len(order) - 1):
            ea, eb = order[row], order[row + 1]
            inv_b = {g: i for i, g in groups[eb].items()}
            xa, xb = self._x_values(ea, mode), self._x_values(eb, mode)
            for i, g in groups[ea].items():
                if g not in inv_b:
                    continue
                a0 = self._sigs[ea].blocks[i][0]
                b0 = self._sigs[eb].blocks[inv_b[g]][0]
                con = ConnectionPatch(xyA=(xa[a0], 0.0), coordsA=axes[row].get_xaxis_transform(),
                                      xyB=(xb[b0], 1.0), coordsB=axes[row + 1].get_xaxis_transform(),
                                      color=LINK_COLORS[g % len(LINK_COLORS)], lw=0.8, alpha=0.8)
                fig.add_artist(con)

    def _x_of_time(self, e: int, tau, mode: str):
        """x values (in the plot's mode) of camera times tau of engine camera e."""
        ser = self._series[e]
        prior = ser.prior_times()
        tau = np.asarray(tau, dtype=np.float64)
        if mode == X_MODES[0]:
            return np.interp(tau, prior, np.arange(len(prior))) + 1.0
        if mode == X_MODES[1] or self._coarse is None:
            return tau
        t = np.interp(tau, prior, self._coarse.cams[e].t_all)
        if mode == X_MODES[3]:
            fine = self._fine_of(self._eng_cams[e], current_only=False)
            t = t + (fine.shift if fine is not None else 0.0)
        return t

    def _draw_peaks(self, fig, axes, order, mode) -> None:
        """Peaks of every camera's blocks (numbered block.peak) and lines
        joining paired peaks to the reference camera's."""
        r = self._coarse
        ref_ax = axes[order.index(r.ref)] if r.ref in order else None
        ref_off = r.cams[r.ref].offset                      # reference camera time = common time - offset
        pick = getattr(self, "_peak_pick", None)
        used_ref = set()
        for row, e in enumerate(order):
            ax = axes[row]
            ax._peaks = []
            if e == r.ref:
                continue
            cs = r.cams[e]
            color = CAM_COLORS[self._eng_cams[e] % len(CAM_COLORS)]
            used_ids = {aid for aid, u in zip(cs.anchor_id, cs.anchor_used) if u}
            for b, pks in sorted(cs.peaks.items()):
                for k, pk in enumerate(pks):
                    xv = float(self._x_of_time(e, pk["tau"], mode))
                    aid = f"m{b + 1}.{k + 1}" if f"m{b + 1}.{k + 1}" in cs.anchor_id else f"p{b + 1}.{k + 1}"
                    used = pk.get("link") is not None and aid in used_ids
                    ax.plot([xv], [pk["value"]], "^" if pk["sign"] > 0 else "v", ms=6, mec=color,
                            mfc=color if used else "none", zorder=6)
                    ax.annotate(f"{b + 1}.{k + 1}", (xv, pk["value"]), xytext=(2, 4 if pk["sign"] > 0 else -9),
                                textcoords="offset points", fontsize=6, color=color, clip_on=True)
                    ax._peaks.append((xv, pk["value"], self._eng_cams[e], b, k))
                    if pick and pick[:3] == (self._eng_cams[e], b, k):
                        ax.plot([xv], [pk["value"]], "o", ms=12, mfc="none", mec="#ff6f00", mew=2, zorder=7)
                    if ref_ax is not None and pk.get("link") is not None:
                        bj, kj = pk["link"]
                        rp = r.ref_peaks.get(bj, [])
                        if kj < len(rp):
                            xr = float(self._x_of_time(r.ref, rp[kj]["tau"] - ref_off, mode))
                            used_ref.add((bj, kj))
                            fig.add_artist(ConnectionPatch(
                                xyA=(xv, pk["value"]), coordsA=ax.transData, xyB=(xr, rp[kj]["value"]),
                                coordsB=ref_ax.transData, color=color, lw=0.7 if used else 0.5,
                                ls="-" if used else ":", alpha=0.7 if used else 0.5))
        if ref_ax is None:
            return
        e = r.ref
        color = CAM_COLORS[self._eng_cams[e] % len(CAM_COLORS)]
        ref_ax._peaks = []
        for b, pks in sorted(r.ref_peaks.items()):
            for k, pk in enumerate(pks):
                xv = float(self._x_of_time(e, pk["tau"] - ref_off, mode))
                ref_ax.plot([xv], [pk["value"]], "^" if pk["sign"] > 0 else "v", ms=6, mec=color,
                            mfc=color if (b, k) in used_ref else "none", zorder=6)
                ref_ax.annotate(f"{b + 1}.{k + 1}", (xv, pk["value"]), xytext=(2, 4 if pk["sign"] > 0 else -9),
                                textcoords="offset points", fontsize=6, color=color, clip_on=True)
                ref_ax._peaks.append((xv, pk["value"], self._eng_cams[e], b, k))
                if pick and pick[:3] == (self._eng_cams[e], b, k):
                    ref_ax.plot([xv], [pk["value"]], "o", ms=12, mfc="none", mec="#ff6f00", mew=2, zorder=7)

    PEAK_GRAB_PX = 10

    def _peak_at(self, ax, ev):
        best = None
        for xv, yv, c, b, k in getattr(ax, "_peaks", []):
            px, py = ax.transData.transform((xv, yv))
            d = float(np.hypot(px - ev.x, py - ev.y))
            if d <= self.PEAK_GRAB_PX and (best is None or d < best[0]):
                best = (d, (c, b, k))
        return best[1] if best else None

    def _pick_peak(self, ax, ev) -> None:
        """Ctrl+click: first a peak of one camera, then the matching peak of
        the reference camera (or the other way round) -> a typed peak link."""
        hit = self._peak_at(ax, ev)
        if hit is None:
            return
        ref_c = self._eng_cams[self._coarse.ref]
        prev = getattr(self, "_peak_pick", None)
        if prev is None or (prev[0] == ref_c) == (hit[0] == ref_c):
            self._peak_pick = hit
            who = "the reference camera" if hit[0] != ref_c else "a camera"
            self._set_info("selected_info", f"peak {hit[1] + 1}.{hit[2] + 1} of {self._cam_name(hit[0])} chosen: "
                                            f"Ctrl+click the matching peak of {who}.")
            self._redraw_motion()
            return
        cam, ref = (prev, hit) if hit[0] == ref_c else (hit, prev)
        self._peak_pick = None
        c = cam[0]
        try:
            pairs = self.parse_peak_links(self._cams[c].get("peak_links", "")) or []
        except ValueError:
            pairs = []
        pairs = [pp for pp in pairs if pp[0] != (cam[1], cam[2]) and pp[1] != (ref[1], ref[2])]
        pairs.append(((cam[1], cam[2]), (ref[1], ref[2])))
        text = ", ".join(f"{a + 1}.{b + 1}:{x + 1}.{y + 1}" for (a, b), (x, y) in sorted(pairs))
        self._cams[c]["peak_links"] = text
        if c == self._cur_cam() and "cam_peak_links" in self._vars:
            held, self._loading_ui = self._loading_ui, True
            self._vars["cam_peak_links"].set(text)
            self._loading_ui = held
        self._set_info("selected_info", f"{self._cam_name(c)}: peak {cam[1] + 1}.{cam[2] + 1} = reference peak "
                                        f"{ref[1] + 1}.{ref[2] + 1} (Coarse tab, Peak links)")
        self._schedule_recompute(0)

    def _select_at(self, ax, xval: float) -> None:
        c = getattr(ax, "_cam", None)
        if c is None or c not in self._eng_cams:
            return
        e = self._eng_cams.index(c)
        x = self._x_values(e, self._vars["x_mode"].get())
        j = int(np.clip(np.searchsorted(x, xval), 0, len(x) - 1))
        if j > 0 and abs(x[j - 1] - xval) < abs(x[j] - xval):
            j -= 1
        k = int(self._series[e].frames[j])
        self._selected = (c, k)
        txt = f"selected: {self._cam_name(c)}, frame {k + 1}"
        if self._coarse is not None:
            txt += f", t = {self._final_times(e)[k]:.5f} s"
        self._set_info("selected_info", txt)
        self._redraw_motion()

    # -- timing plot ------------------------------------------------------
    def _redraw_timing(self) -> None:
        if "timing" not in self._mpl:
            return
        self._fit_figure("timing")
        fig, mpl = self._mpl["timing"]
        fig.clf()
        if self._coarse is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, self._preview_error or "No stage-1 result yet.", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_axis_off()
            mpl.draw_idle()
            return
        ax1 = fig.add_subplot(211)
        ax2 = fig.add_subplot(212, sharex=ax1)
        for e in self._plot_order():
            c = self._eng_cams[e]
            t = self._final_times(e)
            k = np.arange(1, len(t) + 1)
            color = CAM_COLORS[c % len(CAM_COLORS)]
            dt = self._series[e].dt_nom
            ax1.plot(k[1:], np.diff(t) / dt, ".", ms=1.5, color=color, label=self._cam_name(c))
            ax2.plot(k, eng.timing_residual(t, dt), "-", lw=0.8, color=color, label=self._cam_name(c))
            cs = self._coarse.cams[e]
            if len(cs.anchor_tau):
                prior = self._series[e].prior_times()
                ka = np.interp(cs.anchor_tau, prior, np.arange(len(prior))) + 1
                ra = np.interp(ka - 1, np.arange(len(t)), eng.timing_residual(t, dt))
                used = cs.anchor_used
                ax2.plot(ka[used], ra[used], "o", ms=3, mfc="none", color=color)
        ax1.set_ylabel("dt / nominal dt")
        ax1.legend(fontsize=7, loc="upper right")
        ax2.set_ylabel("timing residual (s)")
        ax2.set_xlabel("frame")
        for a in (ax1, ax2):
            a.tick_params(labelsize=7)
        fig.subplots_adjust(left=0.1, right=0.98, top=0.97, bottom=0.08, hspace=0.15)
        self._nav["timing"]["link_x"] = True
        self._remember_extent("timing")
        mpl.draw_idle()

    # -- fine cost plot ---------------------------------------------------
    def _redraw_fine_plot(self) -> None:
        if "fine" not in self._mpl:
            return
        self._fit_figure("fine")
        fig, mpl = self._mpl["fine"]
        fig.clf()
        ax = fig.add_subplot(111)
        drawn = False
        for c, (_v, res) in self._fine.items():
            if res.cands is None or not len(res.cands):
                continue
            dt = self._interval(c) or 1.0
            color = CAM_COLORS[c % len(CAM_COLORS)]
            ax.plot(res.cands / dt, res.cost, "-", color=color, lw=1, label=f"{self._cam_name(c)} ({res.unit})")
            ax.axvline(res.shift / dt, color=color, lw=0.8, ls="--")
            drawn = True
        if drawn:
            ax.set_xlabel("extra shift (frame intervals)")
            ax.set_ylabel("cost")
            ax.legend(fontsize=7)
        else:
            ax.text(0.5, 0.5, "Fine sync tab: press Run fine sync.", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        self._remember_extent("fine")
        mpl.draw_idle()

    # -- templates chosen for the sync signal -----------------------------
    def _signal_idx(self, c: int, mn) -> np.ndarray | None:
        """Flat point indices of camera c's chosen templates for a mesh of
        mn = (M, N) points; None = all (nothing chosen, or chosen on a mesh
        of another size)."""
        sel = self._cams[c].get("signal_cells") if 0 <= c < len(self._cams) else None
        if not sel or not sel.get("idx") or [int(v) for v in sel.get("mn", [])] != [int(mn[0]), int(mn[1])]:
            return None
        idx = [int(i) for i in sel["idx"] if 0 <= int(i) < mn[0] * mn[1]]
        return np.array(sorted(idx), dtype=np.int64) if idx else None

    def _signal_sel(self, c: int) -> set:
        """Chosen templates of camera c on its CURRENT mesh settings."""
        mesh = self._mesh_of(c)
        if mesh is None:
            return set()
        idx = self._signal_idx(c, mesh[:2])
        return set() if idx is None else set(int(i) for i in idx)

    def _set_signal_sel(self, c: int, idx) -> None:
        mesh = self._mesh_of(c)
        idx = sorted(int(i) for i in idx)
        self._cams[c]["signal_cells"] = ({"mn": [int(mesh[0]), int(mesh[1])], "idx": idx}
                                         if idx and mesh is not None else None)
        if c == self._cur_cam():
            self._show_signal_cells_text(c)
        self._redraw_image(reload=False)
        self._schedule_recompute()

    def _show_signal_cells_text(self, c: int) -> None:
        var = self._vars.get("sig_cells")
        if var is None:
            return
        mesh = self._mesh_of(c)
        sel = sorted(self._signal_sel(c))
        text = " ".join(f"{i // mesh[1] + 1},{i % mesh[1] + 1}" for i in sel) if sel and mesh else ""
        held, self._loading_ui = self._loading_ui, True
        try:
            var.set(text)
        finally:
            self._loading_ui = held
        lab = self._vars.get("sig_cells_label")
        if lab is not None:
            n = mesh[0] * mesh[1] if mesh else 0
            lab.set(f"{self._cam_name(c)}: " + (f"{len(sel)} of {n} templates" if sel
                                                 else (f"all {n} templates" if n else "all templates")))

    def _on_signal_cells_text(self) -> None:
        if self._loading_ui or not self._cams:
            return
        c = self._cur_cam()
        idx = self._parse_signal_cells(c, self._vars["sig_cells"].get())
        if idx is None:
            return                                         # invalid text: keep the last valid choice
        mesh = self._mesh_of(c)
        self._cams[c]["signal_cells"] = ({"mn": [int(mesh[0]), int(mesh[1])], "idx": sorted(idx)}
                                         if idx and mesh is not None else None)
        lab = self._vars.get("sig_cells_label")
        if lab is not None and mesh is not None:
            n = mesh[0] * mesh[1]
            lab.set(f"{self._cam_name(c)}: " + (f"{len(idx)} of {n} templates" if idx else f"all {n} templates"))
        self._redraw_image(reload=False)
        self._schedule_recompute()

    def _parse_signal_cells(self, c: int, text: str):
        """'1,1 2,3' -> set of flat indices; empty -> empty set; None if invalid."""
        if not str(text).strip():
            return set()
        mesh = self._mesh_of(c)
        if mesh is None:
            return None
        try:
            idx = eng.parse_cells(text, mesh[1])
        except ValueError:
            return None
        if any(i >= mesh[0] * mesh[1] for i in idx):
            return None
        return set(idx)

    def _templates_in(self, c: int, u0: float, v0: float, u1: float, v1: float) -> list[int]:
        """Templates of camera c whose rectangle overlaps the image rectangle."""
        mesh = self._mesh_of(c)
        if mesh is None:
            return []
        M, N, a0, b0, a1, b1 = mesh
        tw, th = self._template_size(c, mesh)
        pts = mesh_centers(M, N, a0, b0, a1, b1).reshape(-1, 2)
        lo_u, hi_u, lo_v, hi_v = min(u0, u1), max(u0, u1), min(v0, v1), max(v0, v1)
        hit = ((pts[:, 0] + tw / 2 >= lo_u) & (pts[:, 0] - tw / 2 <= hi_u)
               & (pts[:, 1] + th / 2 >= lo_v) & (pts[:, 1] - th / 2 <= hi_v))
        return [int(i) for i in np.flatnonzero(hit)]

    def _template_at(self, c: int, u: float, v: float) -> int | None:
        """The template under image point (u, v) (the nearest centre when templates overlap)."""
        hits = self._templates_in(c, u, v, u, v)
        mesh = self._mesh_of(c)
        if not hits or mesh is None:
            return None
        pts = mesh_centers(*mesh).reshape(-1, 2)
        return min(hits, key=lambda i: (pts[i, 0] - u) ** 2 + (pts[i, 1] - v) ** 2)

    def _template_size(self, c: int, mesh) -> tuple[float, float]:
        t = self._cams[c]["track"]
        tw, th = _numbers(str(t.get("tmpl_w", ""))), _numbers(str(t.get("tmpl_h", "")))
        if len(tw) == 1 and len(th) == 1 and tw[0] > 0 and th[0] > 0:
            return tw[0], th[0]
        M, N, u0, v0, u1, v1 = mesh
        return (u1 - u0) / N, (v1 - v0) / M

    def _use_all_templates(self) -> None:
        if self._cams:
            self._set_signal_sel(self._cur_cam(), [])

    # -- image / mesh view -------------------------------------------------
    def _redraw_image(self, reload: bool = True) -> None:
        cv = self._img_canvas
        if cv is None or not self._cams:
            return
        c = self._cur_cam()
        try:
            k = max(0, int(self._vars["img_frame"].get()) - 1)
        except (ValueError, KeyError):
            k = 0
        if self._views is not None and self._views.select() != str(self._view_frames["image"]):
            return                                         # not visible: draw when shown
        cache = self._img_cache
        if cache is None or cache[0] != c or cache[1] != k:
            src = self._source(c)
            img = src.read_rgb(k) if src is not None else None
            old = self._img_cache[2].size if self._img_cache is not None and self._img_cache[2] is not None else None
            if img is not None:
                from PIL import Image
                self._sizes[c] = (img.shape[1], img.shape[0])
                self._img_cache = (c, k, Image.fromarray(img))
                if old != self._img_cache[2].size:
                    self._img_view = None                  # another image size: fit it
            else:
                self._img_cache = (c, k, None)
        cv.delete("all")
        pil = self._img_cache[2]
        W, H = max(cv.winfo_width(), 50), max(cv.winfo_height(), 50)
        if pil is None:
            cv.create_text(W / 2, H / 2, text="No image (add files in the Cameras tab)", fill="#dddddd")
            self._img_geom = None
            return
        if self._img_view is None:
            s = min(W / pil.width, H / pil.height)
            ox, oy, s = (W - pil.width * s) / 2, (H - pil.height * s) / 2, s
        else:
            ox, oy, s = self._img_view
        self._img_geom = (ox, oy, s)
        # Only the visible part of the image is cropped and scaled.
        x0, y0 = max(0, int(np.floor(-ox / s))), max(0, int(np.floor(-oy / s)))
        x1, y1 = min(pil.width, int(np.ceil((W - ox) / s))), min(pil.height, int(np.ceil((H - oy) / s)))
        if x1 > x0 and y1 > y0:
            from PIL import Image, ImageTk
            w, h = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
            resample = Image.NEAREST if s >= 3 else Image.BILINEAR
            part = pil.crop((x0, y0, x1, y1)).resize((w, h), resample, reducing_gap=None if s >= 1 else 2.0)
            self._img_tk = ImageTk.PhotoImage(part)
            cv.create_image(ox + x0 * s, oy + y0 * s, image=self._img_tk, anchor="nw")
        self._draw_mesh_overlay(c, k)
        self._draw_marker_overlay(c, k)
        self._update_img_hint()

    def _draw_mesh_overlay(self, c: int, k: int) -> None:
        """Mesh region, every template's border (blue), mesh points (yellow),
        tracked points of frame k (red)."""
        cv = self._img_canvas
        ox, oy, s = self._img_geom
        mesh = self._mesh_of(c)
        t = self._cams[c]["track"]
        if mesh is not None:
            M, N, u0, v0, u1, v1 = mesh
            pts = mesh_centers(M, N, u0, v0, u1, v1).reshape(-1, 2)
            tw, th = _numbers(str(t.get("tmpl_w", ""))), _numbers(str(t.get("tmpl_h", "")))
            chosen = self._signal_sel(c)
            if len(tw) == 1 and len(th) == 1 and tw[0] > 0 and th[0] > 0:
                hw, hh = tw[0] * s / 2, th[0] * s / 2
                for i, (u, v) in enumerate(pts):
                    if i in chosen:
                        continue
                    x, y = ox + u * s, oy + v * s
                    cv.create_rectangle(x - hw, y - hh, x + hw, y + hh, outline=MESH_BORDER, tags="mesh")
                for i in sorted(chosen):                    # on top, so they are not hidden by neighbours
                    x, y = ox + pts[i, 0] * s, oy + pts[i, 1] * s
                    cv.create_rectangle(x - hw, y - hh, x + hw, y + hh, outline=SIGNAL_SEL, width=2,
                                        tags=("mesh", "chosen"))
            cv.create_rectangle(ox + u0 * s, oy + v0 * s, ox + u1 * s, oy + v1 * s, outline=MESH_BORDER, width=2,
                                tags="mesh")
            r = 2 if len(pts) > 400 else 3
            for u, v in pts:
                x, y = ox + u * s, oy + v * s
                cv.create_oval(x - r, y - r, x + r, y + r, outline="#ffe000", tags="mesh")
            if self._img_mode == "tlbr":                   # corner handles
                for (u, v) in ((u0, v0), (u1, v1)):
                    x, y = ox + u * s, oy + v * s
                    cv.create_rectangle(x - 5, y - 5, x + 5, y + 5, outline="#ffffff", fill=MESH_BORDER,
                                        tags="mesh")
        tr = self._track_of(c)
        if tr is not None:
            row = k - (int(tr["start"]) - 1)
            if 0 <= row < tr["points"].shape[0] and tr["filled"][row]:
                for u, v in tr["points"][row].reshape(-1, 2):
                    if np.isfinite(u) and np.isfinite(v):
                        x, y = ox + u * s, oy + v * s
                        cv.create_line(x - 4, y, x + 4, y, fill="#ff3d00")
                        cv.create_line(x, y - 4, x, y + 4, fill="#ff3d00")

    def _update_img_hint(self) -> None:
        lab = getattr(self, "_img_hint", None)
        if lab is None:
            return
        zoom = f"zoom {100 * self._img_geom[2]:.0f} %   " if self._img_geom else ""
        if self._img_mode == "tlbr":
            text = (zoom + "TL/BR mode: drag = new mesh region, drag a corner = move it; right / middle drag = "
                           "pan, wheel = zoom, Esc = end")
        elif self._img_mode in ("mk_region", "mk_anchor"):
            text = (zoom + ("drag = a new MARKER REGION" if self._img_mode == "mk_region" else
                            "drag = the ANCHOR of the selected marker region")
                    + "; right / middle drag = pan, wheel = zoom, Esc = cancel")
        else:
            text = zoom + "wheel = zoom, drag = pan, double-click = fit"
        if self._cams:
            mesh = self._mesh_of(self._cur_cam())
            n = len(self._signal_sel(self._cur_cam()))
            if mesh is not None:
                text += (f"   |   signal: {n} of {mesh[0] * mesh[1]} templates" if n
                         else "   |   signal: all templates") + " (Ctrl+click / Ctrl+drag to choose)"
        try:
            lab.configure(text=text)
        except tk.TclError:
            pass

    def _img_fit(self) -> None:
        self._img_view = None
        self._redraw_image(reload=False)

    def _img_point(self, ev):
        if self._img_geom is None:
            return None
        ox, oy, s = self._img_geom
        return (ev.x - ox) / s, (ev.y - oy) / s

    def _on_img_wheel(self, ev) -> None:
        if self._img_geom is None:
            return
        if getattr(ev, "num", None) == 4 or getattr(ev, "delta", 0) > 0:
            f = 1.25
        elif getattr(ev, "num", None) == 5 or getattr(ev, "delta", 0) < 0:
            f = 0.8
        else:
            return
        ox, oy, s = self._img_geom
        s2 = float(np.clip(s * f, ZOOM_MIN, ZOOM_MAX))
        f = s2 / s
        self._img_view = (ev.x - (ev.x - ox) * f, ev.y - (ev.y - oy) * f, s2)   # the point under the cursor stays
        self._redraw_image(reload=False)

    # -- pan ----------------------------------------------------------------
    def _on_img_pan_press(self, ev) -> None:
        if self._img_geom is None:
            return
        self._drag = {"kind": "pan", "x": ev.x, "y": ev.y, "geom": self._img_geom}
        self._img_canvas.configure(cursor="fleur")

    def _on_img_pan_drag(self, ev) -> None:
        d = self._drag
        if not d or d["kind"] != "pan":
            return
        ox, oy, s = d["geom"]
        self._img_view = (ox + ev.x - d["x"], oy + ev.y - d["y"], s)
        self._redraw_image(reload=False)

    def _on_img_pan_release(self, ev) -> None:
        if self._drag and self._drag["kind"] == "pan":
            self._drag = None
        self._on_img_hover(ev)

    # -- TL / BR mode ---------------------------------------------------------
    def _toggle_tlbr_mode(self) -> None:
        self._set_tlbr_mode(self._img_mode != "tlbr")

    def _set_tlbr_mode(self, on: bool) -> None:
        self._img_mode = "tlbr" if on else "pan"
        btn = self._tlbr_btn
        if btn is not None:
            try:
                btn.configure(relief=tk.SUNKEN if on else tk.RAISED, bg="#cfe3ff" if on else "SystemButtonFace")
            except tk.TclError:
                btn.configure(relief=tk.SUNKEN if on else tk.RAISED)
        if on and self._views is not None:
            self._views.select(self._view_frames["image"])
        if self._img_canvas is not None:
            self._img_canvas.configure(cursor="crosshair" if on else "")
        self._redraw_image(reload=False)

    def _corner_at(self, ev) -> str | None:
        """'tl' / 'br' when the cursor is on that corner of the mesh region."""
        if self._img_geom is None or not self._cams:
            return None
        t = self._cams[self._cur_cam()]["track"]
        tl, lr = _numbers(str(t.get("tl", ""))), _numbers(str(t.get("lr", "")))
        ox, oy, s = self._img_geom
        best = None
        for name, pt in (("tl", tl), ("br", lr)):
            if len(pt) == 2:
                d = np.hypot(ox + pt[0] * s - ev.x, oy + pt[1] * s - ev.y)
                if d <= CORNER_GRAB_PX and (best is None or d < best[1]):
                    best = (name, d)
        return best[0] if best else None

    def _on_img_hover(self, ev) -> None:
        if self._img_canvas is None or (self._drag and self._drag.get("kind") == "pan"):
            return
        if self._img_mode == "tlbr":
            corner = self._corner_at(ev)
            cursor = {"tl": "top_left_corner", "br": "bottom_right_corner"}.get(corner, "crosshair")
        else:
            cursor = ""
        try:
            if self._img_canvas.cget("cursor") != cursor:
                self._img_canvas.configure(cursor=cursor)
        except tk.TclError:
            pass

    @staticmethod
    def _ctrl(ev) -> bool:
        return bool(int(getattr(ev, "state", 0) or 0) & 0x0004)

    @staticmethod
    def _shift(ev) -> bool:
        return bool(int(getattr(ev, "state", 0) or 0) & 0x0001)

    def _on_img_press(self, ev) -> None:
        if self._img_mode in ("mk_region", "mk_anchor"):     # Markers tab: drawing a region / anchor
            self._mk_press(ev)
            return
        if self._ctrl(ev) and self._cams and self._mesh_of(self._cur_cam()) is not None:
            p0 = self._img_point(ev)
            if p0 is not None:                # choose templates for the sync signal
                self._drag = {"kind": "select", "fixed": p0, "item": None, "x": ev.x, "y": ev.y,
                              "remove": self._shift(ev)}
                self._img_canvas.configure(cursor="hand2")
                return
        if self._img_mode != "tlbr":
            self._on_img_pan_press(ev)
            return
        p0 = self._img_point(ev)
        if p0 is None or not self._cams:
            return
        corner = self._corner_at(ev)
        t = self._cams[self._cur_cam()]["track"]
        tl, lr = _numbers(str(t.get("tl", ""))), _numbers(str(t.get("lr", "")))
        if corner == "tl":                    # move TL, keep BR
            self._drag = {"kind": "tl", "fixed": tuple(lr), "item": None}
        elif corner == "br":                  # move BR, keep TL
            self._drag = {"kind": "br", "fixed": tuple(tl), "item": None}
        else:                                 # a new rectangle
            self._drag = {"kind": "rect", "fixed": p0, "item": None}
        self._img_canvas.configure(cursor={"tl": "top_left_corner", "br": "bottom_right_corner"}.get(
            corner, "crosshair"))

    def _on_img_drag(self, ev) -> None:
        d = self._drag
        if not d:
            return
        if d["kind"] == "pan":
            self._on_img_pan_drag(ev)
            return
        if d["item"] is not None:
            self._img_canvas.delete(d["item"])
        ox, oy, s = self._img_geom
        fx, fy = ox + d["fixed"][0] * s, oy + d["fixed"][1] * s
        color = SIGNAL_SEL if d["kind"] == "select" else "#ff3d00"
        d["item"] = self._img_canvas.create_rectangle(fx, fy, ev.x, ev.y, outline=color, dash=(3, 2))

    def _on_img_release(self, ev) -> None:
        d, self._drag = self._drag, None
        if not d:
            return
        if d["kind"] == "pan":
            self._on_img_hover(ev)
            return
        p1 = self._img_point(ev)
        if not p1 or not self._cams:
            return
        if d["kind"] == "select":
            self._finish_select(d, ev, p1)
            self._on_img_hover(ev)
            return
        if d["kind"] == "mkrect":
            self._mk_finish_rect(d, p1)
            return
        (x0, y0), (x1, y1) = d["fixed"], p1
        if abs(x1 - x0) < 4 or abs(y1 - y0) < 4:
            self._redraw_image(reload=False)
            return
        if d["kind"] == "tl" and (x1 >= x0 or y1 >= y0):         # TL must stay above-left of BR
            self._redraw_image(reload=False)
            return
        if d["kind"] == "br" and (x1 <= x0 or y1 <= y0):
            self._redraw_image(reload=False)
            return
        self._vars["trk_tl"].set(f"{min(x0, x1):.0f} {min(y0, y1):.0f}")
        self._vars["trk_lr"].set(f"{max(x0, x1):.0f} {max(y0, y1):.0f}")
        self._on_img_hover(ev)

    def _finish_select(self, d: dict, ev, p1) -> None:
        """Ctrl+click: toggle the template under the mouse. Ctrl+drag: add
        every template the rectangle touches (Ctrl+Shift+drag: remove them)."""
        c = self._cur_cam()
        chosen = self._signal_sel(c)
        if abs(ev.x - d["x"]) < 4 and abs(ev.y - d["y"]) < 4:
            i = self._template_at(c, *p1)
            if i is None:
                self._redraw_image(reload=False)
                return
            chosen ^= {i}
        else:
            hit = set(self._templates_in(c, *d["fixed"], *p1))
            chosen = chosen - hit if d["remove"] else chosen | hit
        self._set_signal_sel(c, chosen)

    # ══ Misc ════════════════════════════════════════════════════════

    def _warn(self, text: str) -> None:
        messagebox.showwarning(self.DISPLAY_NAME, text, parent=self._inspector_win)

    def _open_help(self) -> None:
        popup = self._help_popup
        if popup is None or not popup.winfo_exists():
            popup = tk.Toplevel(self.canvas.winfo_toplevel())
            popup.title(f"{self.DISPLAY_NAME} - Help")
            popup.geometry("820x760")
            txt = tk.Text(popup, font=("Courier", 9), wrap=tk.WORD, relief=tk.FLAT, padx=10, pady=8)
            vsb = ttk.Scrollbar(popup, orient="vertical", command=txt.yview)
            txt.configure(yscrollcommand=vsb.set)
            vsb.pack(side="right", fill="y")
            txt.pack(fill="both", expand=True)
            txt.insert("1.0", _HELP_TEXT)
            txt.tag_configure("heading", font=("Courier", 10, "bold"), foreground="#1f4e8c")
            for m in re.finditer(r"^\d+\. [A-Z].*$", _HELP_TEXT, flags=re.M):
                txt.tag_add("heading", f"1.0+{m.start()}c", f"1.0+{m.end()}c")
            txt.configure(state="disabled")
            popup.bind("<Escape>", lambda _e: popup.destroy())
            self._help_popup = popup
        popup.deiconify()
        popup.lift()


# ══ File helpers (no Tk) ═══════════════════════════════════════════════════

_PARAM_KEYS = {
    "cmat": ("camera_matrix", "cameramatrix", "cmat", "k", "mtx", "intrinsic"),
    "dist": ("dist_coeffs", "distcoeffs", "distortion", "dvec", "dist", "d"),
    "rvec": ("rvec", "rvecs", "r"),
    "tvec": ("tvec", "tvecs", "t"),
}


def read_camera_params(path: str) -> dict:
    """camera_matrix / dist_coeffs / rvec / tvec from .npz, .json or an
    OpenCV .yaml / .yml / .xml file. Returns the keys found ('cmat', 'dist',
    'rvec', 'tvec')."""
    ext = os.path.splitext(path)[1].lower()
    raw: dict = {}
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as z:
            raw = {k: np.asarray(z[k]) for k in z.files}
    elif ext == ".json":
        with open(path, encoding="utf-8") as fh:
            raw = {k: np.asarray(v, dtype=np.float64) for k, v in json.load(fh).items()
                   if isinstance(v, (list, int, float))}
    else:
        import cv2
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        try:
            root = fs.root()
            for name in root.keys():
                node = fs.getNode(name)
                m = node.mat()
                if m is not None:
                    raw[name] = np.asarray(m)
                elif node.isReal() or node.isInt():
                    raw[name] = np.asarray([node.real()])
        finally:
            fs.release()
    low = {k.lower(): v for k, v in raw.items()}
    out = {}
    for key, names in _PARAM_KEYS.items():
        for n in names:
            if n in low:
                out[key] = np.asarray(low[n], dtype=np.float64).ravel()
                break
    if not out:
        raise ValueError("no camera_matrix / dist_coeffs / rvec / tvec keys found")
    return out


def block_frames(frames: np.ndarray, blocks: list, chosen: list[int], n_frames: int, margin: int = 0) -> list[int]:
    """Sorted 0-based frame indices of the chosen loading blocks (indices
    into `blocks`). A block (i0, i1) covers the frames frames[i0] ..
    frames[i1] (tracked-row range -> frame numbers), widened by `margin`
    frames on both sides and clipped to the sequence."""
    out: set[int] = set()
    for b in chosen:
        if not 0 <= b < len(blocks):
            continue
        i0, i1 = blocks[b]
        a = max(0, int(frames[i0]) - margin)
        z = min(n_frames - 1, int(frames[i1]) + margin)
        out.update(range(a, z + 1))
    return sorted(out)


def parse_blocks(text: str, n_blocks: int) -> list[int]:
    """'all' / '' -> every block; else the selector syntax of the frame
    selectors, 1-based ('1 3', '2:4', '1:5:2') -> 0-based block indices.
    ValueError for malformed text or numbers beyond n_blocks."""
    t = (text or "").strip().lower()
    if t in ("", "all", "*"):
        return list(range(n_blocks))
    from node_editor import frame_copy
    sel, dropped = frame_copy.parse_frames(text, n_blocks)
    if dropped:
        raise ValueError(f"there are only {n_blocks} block(s)")
    return sorted(sel)


def move_files(moves: list[tuple[str, str]], progress=None) -> dict:
    """Move (source, target) files. A target that exists already is not
    overwritten (the file stays where it is). Returns {source: new path}
    for the files moved, plus 'skipped' / 'errors' lists under those keys.
    progress(done, total) -> False stops (raises Cancelled)."""
    moved, skipped, errors = {}, [], []
    for i, (src, dst) in enumerate(moves):
        try:
            if os.path.exists(dst):
                skipped.append(src)
            else:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(src, dst)
                moved[src] = dst
        except OSError as exc:
            errors.append(f"{os.path.basename(src)}: {exc}")
        if progress is not None and progress(i + 1, len(moves)) is False:
            raise Cancelled()
    return {"moved": moved, "skipped": skipped, "errors": errors}


def export_result(a: dict, path: str, progress=None) -> None:
    """Applied result -> .npz (all arrays + per-camera time vectors), .csv
    (one row per camera and frame) or .xlsx (a summary sheet + one sheet per
    camera). `progress(rows_done, rows_total)` is called now and then;
    returning False stops (raises Cancelled). The file is written under a
    temporary name and renamed at the end, so a cancelled or failed export
    leaves an existing file untouched."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".npz", ".csv", ".xlsx"):
        raise ValueError(f"unknown format '{ext}'")
    names = list(a.get("names", []))
    counts = np.asarray(a["frame_counts"])
    files = a.get("files") or [[] for _ in names]
    total = int(counts.sum())
    done = [0]

    def tick():
        done[0] += 1
        if progress is not None and done[0] % 500 == 0 and progress(done[0], total) is False:
            raise Cancelled()

    def rows(c):
        n = int(counts[c])
        fl = files[c] if c < len(files) else []
        for k in range(n):
            name = (os.path.basename(fl[k]) if len(fl) > 1 and k < len(fl)
                    else (f"{os.path.basename(fl[0])} #{k + 1}" if fl else ""))
            tick()
            yield (names[c], k + 1, name, float(a["timestamps"][c, k]), int(a["active"][c, k]),
                   float(a["signals"][c, k]))

    tmp = path + ".part"
    try:
        _write_export(a, ext, tmp, names, counts, rows)
        if progress is not None and progress(total, total) is False:
            raise Cancelled()
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _write_export(a: dict, ext: str, path: str, names: list, counts: np.ndarray, rows) -> None:
    if ext == ".npz":
        arrays = {k: v for k, v in a.items() if isinstance(v, np.ndarray)}
        for c in range(len(names)):
            arrays[f"t_cam{c + 1}"] = np.asarray(a["timestamps"][c, :int(counts[c])])
        arrays["names"] = np.array(names, dtype=str)
        with open(path, "wb") as fh:              # a file object: np.savez does not append ".npz"
            np.savez(fh, **arrays)
    elif ext == ".csv":
        import csv
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["camera", "frame", "file", "timestamp_s", "active", "signal"])
            for c in range(len(names)):
                for r in rows(c):
                    w.writerow([r[0], r[1], r[2], f"{r[3]:.9f}", r[4], "" if not np.isfinite(r[5]) else f"{r[5]:.6g}"])
    elif ext == ".xlsx":
        from openpyxl import Workbook
        wb = Workbook()
        ws = wb.active
        ws.title = "Summary"
        ws.append(["camera", "frames", "nominal interval (s)", "fine shift (s)", "first t (s)", "last t (s)"])
        for c in range(len(names)):
            n = int(counts[c])
            t = a["timestamps"][c, :n]
            ws.append([names[c], n, float(a["intervals"][c]), float(a["fine_shift"][c]),
                       float(t[0]) if n else None, float(t[-1]) if n else None])
        for c in range(len(names)):
            sh = wb.create_sheet(re.sub(r"[\[\]:*?/\\]", "_", names[c])[:28] or f"cam{c + 1}")
            sh.append(["frame", "file", "timestamp_s", "active", "signal"])
            for r in rows(c):
                sh.append([r[1], r[2], r[3], r[4], r[5] if np.isfinite(r[5]) else None])
        wb.save(path)
