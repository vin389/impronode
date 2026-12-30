# node_editor/calib_detect_ui.py
"""
Detect tab and Matches view of Camera Calibration 2 (a mixin of
CameraCalibration2Node): common points found AUTOMATICALLY in the cameras'
images (node_editor/autopoints_engine.py).

  ArUco markers   'Detect ArUco' finds the markers in every camera's image;
                  each marker (its centre, or its 4 corners) becomes a
                  shared row named ARUCO_<dictionary>_ID<id>[_C1..C4] with
                  X, Y, Z '? ? ?' (coordinates typed earlier are kept).
                  Detecting again updates the image points (a marker no
                  longer found in a camera loses its image point there).
  Natural features  'Find common features' matches SIFT features between
                  all cameras; the result is a list of SUGGESTIONS (not in
                  the table) shown in the Matches view, where they are
                  accepted (-> shared rows F0001 ..., X, Y, Z '? ? ?') or
                  rejected. Each camera may have a box that limits where
                  features are looked for (e.g. only the structure).

State: self._det_cfg (shared settings), self._feat (suggestions: tracks
{camera: [u, v]}), camera["feat_box"], row["src"] ('aruco' / 'feature';
absent = typed or clicked by hand).
"""

from __future__ import annotations

import math
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from node_editor import autopoints_engine as ap
from node_editor import checker_targets as ct
from node_editor import lines_engine as le
from node_editor.job_progress import run_job
from node_editor.tooltip import add_tooltip

DET_DEFAULTS = {"aruco_dict": "DICT_4X4_50", "aruco_mode": "center", "n_max": "200", "ratio": "0.75",
                "epi_px": "2", "max_width": "2000",
                "ck_size": "10", "ck_contrast": "40", "ck_context": "6", "ck_radius": "", "ck_solid": "1",
                "ck_unmatched": "1",
                "ln_method": "lsd", "ln_min_len": "80", "ln_merge": "1", "ln_scale": "0.8", "ln_sigma": "0.6",
                "ln_angle": "22.5", "ln_density": "0.7", "ln_canny_low": "50", "ln_canny_high": "150",
                "ln_hough_thr": "50", "ln_hough_gap": "5", "ln_kind": "edge", "ln_points": "15", "ln_search": "12"}
# How line points are placed -- for the tooltips (and a paper): the method of
# node_editor/lines_engine.py, sample_segment.
LINE_METHOD_TIP = (
    "Straight edges / lines of the scene (a wall edge, a beam, a painted line) are bent in the image by the lens "
    "distortion; their points let the calibration find it (plumb-line method).\n\n"
    "WHY NOT ON THE DETECTED SEGMENT: a detector returns a STRAIGHT segment (a chord across the bent edge). Points "
    "on the chord are collinear in the distorted image and would tell the calibration 'no distortion here'.\n\n"
    "HOW EACH POINT IS PLACED: 'points / segment' positions are spread along the segment (4 % in from its ends). At "
    "each, a grey-level profile is sampled ACROSS the segment (along its normal, +- 'search' px, every 0.25 px, "
    "image smoothed with sigma 0.8 px, 3 parallel profiles 1 px apart averaged). The point goes to the REAL edge "
    "on that profile: edge = the centroid of the strongest step (its dark / bright direction kept the same along "
    "the whole segment); dark / bright line = the centroid of the line's profile (its centre). Positions without a "
    "clear step are left out. So the points follow the bent edge to a fraction of a pixel (0.2 px in the tests) "
    "and the bend constrains the distortion.\n\n"
    "IN THE SOLVE: each line's points are undistorted with the current camera, a straight line is fitted, and the "
    "points' distances to it (px) are minimized.")
SRC_COLORS = {"feature": "#2ecc40", "aruco": "#00d1ff", "manual": "#ffffff", "checker": "#ff70d0",
              "suggested": "#ffd400", "suggested_checker": "#ff9f1a",
              "used": "#3ddc84", "left out": "#ff4030"}                    # Solve PnP's points
# kind of a suggestion -> (row name prefix, row src)
SUGGESTION_ROWS = {"feature": ("F", "feature"), "checker": ("CT", "checker")}

DET_TIPS = {
    "ln_min_len": (
        "Segments shorter than this (px) are not offered.\n"
        "Recommended: 80 .. 200 -- long edges constrain the distortion most.\n"
        "Too small: hundreds of short pieces of texture clutter the image.\n"
        "Too large: shorter real edges are not offered."),
    "ln_scale": (
        "LSD: the image is scaled by this before detection (OpenCV default 0.8).\n"
        "Recommended: 0.8 (0.5 .. 1).\n"
        "Too small: fine edges vanish.\n"
        "Too large (1): noise and texture give many tiny segments."),
    "ln_sigma": (
        "LSD: Gaussian blur sigma = sigma scale / scale (OpenCV default 0.6).\n"
        "Recommended: 0.6.\n"
        "Too small: noisy, broken segments.\n"
        "Too large: close edges merge, short edges vanish."),
    "ln_angle": (
        "LSD: pixels whose gradient direction differs by less than this (deg) belong to one segment (OpenCV "
        "default 22.5).\n"
        "Recommended: 22.5.\n"
        "Too small: edges break into short pieces.\n"
        "Too large: curved or crossing edges are taken as one straight segment."),
    "ln_density": (
        "LSD: smallest fraction of aligned pixels in a segment's rectangle (OpenCV default 0.7).\n"
        "Recommended: 0.7.\n"
        "Too small: loose, unreliable segments.\n"
        "Too large: faint or textured edges are dropped."),
    "ln_canny_low": (
        "Canny + Hough: lower Canny threshold (grey-level gradient).\n"
        "Recommended: 50 (about a third of the upper one).\n"
        "Too small: noise edges join the real ones.\n"
        "Too large: faint edges break up."),
    "ln_canny_high": (
        "Canny + Hough: upper Canny threshold -- edges start only where the gradient exceeds it.\n"
        "Recommended: 150.\n"
        "Too small: texture and noise become edges.\n"
        "Too large: only the strongest edges are found."),
    "ln_hough_thr": (
        "Canny + Hough: votes (edge pixels on one line) needed for a segment.\n"
        "Recommended: 50 .. 100.\n"
        "Too small: many false segments from texture.\n"
        "Too large: shorter real edges are missed."),
    "ln_hough_gap": (
        "Canny + Hough: largest gap (px) between edge pixels joined into one segment.\n"
        "Recommended: 5 .. 10.\n"
        "Too small: edges with small interruptions break apart.\n"
        "Too large: separate edges on one line are joined."),
    "ln_points": (
        "How many points are put along each selected segment (each on the REAL edge, found across the segment).\n"
        "Recommended: 10 .. 30; at least 3 (fewer cannot show a bend).\n"
        "Too small: the bend by the distortion is sampled coarsely; noise of single points counts more.\n"
        "Too large: little gain; points 1 - 2 px apart are not independent (and weigh the line more)."),
    "ln_search": (
        "Each point is searched for across the segment within +- this many px, so it lands on the real, bent "
        "edge, not on the straight segment.\n"
        "Recommended: about 1.5 x the largest bend you see between the straight segment and the edge (often "
        "8 .. 20 px; more near the image corners with a wide-angle lens).\n"
        "Too small: points stay off the bent edge (they cannot reach it) -- the distortion is underestimated.\n"
        "Too large: a neighbouring edge or line may be found instead.\n"
        "(Each point is placed on the REAL edge found across the segment within this range -- see 'Add selected "
        "as line'.)"),
    "ck_size": (
        "Side of ONE black or white square of a checker target, as it appears in the images (px) -- zoom into a "
        "target in the Image view to measure it. Targets of about 0.5 .. 2 x this size are found.\n"
        "Recommended: the size measured in the camera where the targets look smallest.\n"
        "Too small: texture and noise give false targets; large targets are found less precisely.\n"
        "Too large: small targets are missed (their four squares fall inside one test circle)."),
    "ck_contrast": (
        "Smallest grey-level difference between the black and the white squares (0 .. 255) for a target to "
        "count.\n"
        "Recommended: 40 (20 .. 80); lower in dim light or for far targets.\n"
        "Too small: stains, shadows and texture corners count as targets.\n"
        "Too large: dim, far or slanted targets are missed."),
    "ck_context": (
        "All checker targets look alike, so each is recognized by its SURROUNDINGS: a window of this many times "
        "the target size (wall texture, cracks, bolts) is compared between the cameras.\n"
        "Recommended: 6 (4 .. 10).\n"
        "Too small: the window shows little more than the target itself -- targets get confused.\n"
        "Too large: the window looks different from each camera (perspective, occlusion) -- fewer matches."),
    "ck_radius": (
        "Points already mapped in both cameras (ArUco markers, accepted features, points clicked by hand) PREDICT "
        "where a target must be in the other camera; only targets within this many px of the prediction are "
        "candidates. Empty = 5 x the target size. Without 3 mapped points no prediction is made.\n"
        "Recommended: empty; or about half the spacing between neighbouring targets.\n"
        "Too small: the right target is outside the radius when the prediction is a little off -- missed.\n"
        "Too large: a neighbouring target is a candidate too -- confusions (the context must then decide)."),
    "n_max": (
        "At most this many common features are suggested (those seen by more cameras first, spread over the "
        "image).\n"
        "Recommended: 100 .. 300.\n"
        "Too small: few points, perhaps all in one part of the image -- a weak network.\n"
        "Too large: long to check in the Matches view; more wrong matches slip through."),
    "ratio": (
        "Lowe's ratio test: a feature is matched only when its best match is clearly better than the second best "
        "(distance ratio below this).\n"
        "Recommended: 0.75 (0.6 .. 0.8).\n"
        "Too small: only very distinct features are matched -- few suggestions.\n"
        "Too large: repeated texture (bolts, grid lines, bricks) gives wrong matches."),
    "epi_px": (
        "Geometric check: a match farther than this (px) from its epipolar line (fundamental matrix by RANSAC "
        "between the two cameras) is dropped.\n"
        "Recommended: 2 (1 .. 4); more when the lens distortion is strong and the cameras have no result yet.\n"
        "Too small: right matches are dropped (distortion, noise).\n"
        "Too large: wrong matches along the epipolar line are kept."),
    "max_width": (
        "Features are looked for on a copy of the image shrunk to this width (px); coordinates are scaled back. "
        "0 = full size.\n"
        "Recommended: 1500 .. 2500.\n"
        "Too small: fine texture is lost -- fewer, less precise features.\n"
        "Too large: slow (and many tiny features that do not match between views)."),
}


class DetectMixin:
    """Automatic common points: ArUco markers and natural features."""

    MATCH_EDIT = True             # Matches view: suggestions, Accept / Reject (False: only looking, as in Solve PnP)

    # ── state ───────────────────────────────────────────────────────────────
    def _det_init(self) -> None:
        self._det_cfg = dict(DET_DEFAULTS)
        self._feat = {"tracks": [], "kinds": [], "info": "", "ck_info": ""}
        self._ck_targets = {}                       # camera -> (N, 2) checker targets found (drawn in the image)
        self._segs = {}                             # camera -> (N, 4) line / edge segments found
        self._seg_sel = []                          # selected segment indices (shown camera)
        self._seg_pick = False                      # Image view clicks select segments
        self._feat_state = None
        self._det_ui = {}
        self._match_sel = None

    def _feat_busy(self) -> bool:
        job = getattr(self, "_feat_state", None)
        return job is not None and not job.finished

    def _det_job(self, title: str, work, on_done) -> bool:
        """Run work(job) in the background with the progress dialog (shown after
        0.5 s: what it does now, bar, elapsed / remaining time, performance);
        on_done(result) in the Tk thread. False when something else runs."""
        if self._feat_busy():
            return False
        busy = self._busy()
        if busy:
            messagebox.showinfo(title, f"{busy.capitalize()} is running: wait for it first.", parent=self._dlg_parent())
            return False

        def finish():                                   # always last: after on_done, Cancel or an error
            if self._feat_state is job:
                self._feat_state = None
            self._det_update_checklist()
        job = run_job(self, title, work, on_done, on_finally=finish)
        self._feat_state = job
        return True

    def _det_float(self, key: str, default: float) -> float:
        try:
            return float(self._det_cfg.get(key) or default)
        except (TypeError, ValueError):
            return default

    def _cam_image(self, k: int):
        with self._as_camera(k):
            return self._current_image()

    # ── Detect tab ──────────────────────────────────────────────────────────
    @staticmethod
    def _scrollable(outer) -> tk.Frame:
        """A frame inside a vertically scrolling canvas (the tab is taller than
        small screens); the mouse wheel scrolls it."""
        canvas = tk.Canvas(outer, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas)
        wid = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(wid, width=e.width))

        def wheel(e):
            if canvas.winfo_height() < inner.winfo_reqheight():
                canvas.yview_scroll(-1 if (getattr(e, "delta", 0) > 0 or getattr(e, "num", 0) == 4) else 1, "units")
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            canvas.bind(seq, wheel)
            inner.bind(seq, wheel)
        return inner

    def _build_detect_tab(self, outer) -> None:
        self._det_ui = {}
        cfg = self._det_cfg
        tab = self._scrollable(outer)
        self._det_tab_inner = tab
        tk.Label(tab, font=("Arial", 8), fg="#4a5568", justify="left", anchor="w", wraplength=660, text=(
            "Common points found automatically in the points image of every camera. ArUco markers never "
            "mismatch (each has an ID) and go straight into the table; natural features are SUGGESTIONS -- check "
            "them in the Matches view (right) and accept the good ones.")).pack(fill="x")

        allbox = self._build_detect_all_section(tab)
        box = tk.LabelFrame(tab, text="ArUco markers", font=("Arial", 8, "bold"), padx=4, pady=2)
        box.pack(fill="x", pady=(4, 2))
        r = tk.Frame(box)
        r.pack(fill="x")
        lbl = tk.Label(r, text="Dictionary", font=("Arial", 8))
        lbl.pack(side="left")
        self._det_ui["aruco_dict"] = tk.StringVar(value=cfg["aruco_dict"])
        cb = ttk.Combobox(r, textvariable=self._det_ui["aruco_dict"], values=ap.ARUCO_DICTS, state="readonly",
                          width=20)
        cb.pack(side="left", padx=4)
        tip = ("The ArUco / AprilTag dictionary the printed markers come from (printed on the marker sheet, e.g. "
               "'4x4_50').\nRecommended: the smallest dictionary that has enough IDs (4x4_50: fewest false "
               "detections, readable when small).")
        add_tooltip(lbl, tip)
        add_tooltip(cb, tip)
        self._det_ui["aruco_mode"] = tk.StringVar(value=cfg["aruco_mode"])
        for text, val, tip in (("centre", "center", "One point per marker: the intersection of its diagonals (the "
                                                    "true centre of the square in any perspective)."),
                               ("4 corners", "corners", "Four points per marker (its corners, sub-pixel): four "
                                                        "times the points for the network -- better with few "
                                                        "markers, if they are large in the images.")):
            rb = tk.Radiobutton(r, text=text, value=val, variable=self._det_ui["aruco_mode"], font=("Arial", 8))
            rb.pack(side="left")
            add_tooltip(rb, tip + "\nRecommended: centre for small markers, 4 corners when they are larger than "
                                  "about 40 px.")
        b = tk.Button(r, text="Detect ArUco (all cameras)", font=("Arial", 8, "bold"), command=self._det_aruco)
        b.pack(side="left", padx=(8, 0))
        add_tooltip(b, "Find the markers in every camera's points image. Each marker becomes a shared row (X, Y, Z "
                       "'? ? ?' unless you typed them); detecting again updates the image points.")
        self._det_ui["aruco_info"] = tk.StringVar()
        lab = tk.Label(box, textvariable=self._det_ui["aruco_info"], font=("Arial", 8), fg="#334455", anchor="w",
                       justify="left", wraplength=640)
        lab.pack(fill="x")
        add_tooltip(lab, "Markers found per camera, and how many are seen by two or more cameras (only those help "
                         "the network).")

        fbox = tk.LabelFrame(tab, text="Natural features (suggestions)", font=("Arial", 8, "bold"), padx=4, pady=2)
        fbox.pack(fill="x", pady=(2, 2))
        r = tk.Frame(fbox)
        r.pack(fill="x")
        for key, label, width in (("n_max", "at most", 5), ("ratio", "ratio", 5), ("epi_px", "epipolar px", 4),
                                  ("max_width", "max width", 6)):
            lbl = tk.Label(r, text=label, font=("Arial", 8))
            lbl.pack(side="left")
            self._det_ui[key] = tk.StringVar(value=str(cfg.get(key, "")))
            e = tk.Entry(r, textvariable=self._det_ui[key], width=width, justify="right")
            e.pack(side="left", padx=(2, 8))
            add_tooltip(lbl, DET_TIPS[key])
            add_tooltip(e, DET_TIPS[key])
        r = tk.Frame(fbox)
        r.pack(fill="x", pady=(2, 0))
        cur = self._cams[self._cur]
        self._det_ui["box"] = tk.StringVar(value=self._box_text(cur.get("feat_box")))
        lbl = tk.Label(r, text=f"Box of {cur['name']}:", font=("Arial", 8))
        lbl.pack(side="left")
        lab = tk.Label(r, textvariable=self._det_ui["box"], font=("Consolas", 8), fg="#7a4f16")
        lab.pack(side="left", padx=4)
        tip = ("Features of this camera are looked for only inside this box (drawn dashed orange in the Image view), "
               "e.g. only on the structure -- not the background, people or moving parts.\nRecommended: a box "
               "around the part all cameras see.")
        add_tooltip(lbl, tip)
        add_tooltip(lab, tip)
        for text, cmd, tip in (("Box = visible area", self._det_box_visible,
                                "Zoom and pan the Image view (right) to the area to use, then press this: the box "
                                "becomes the part of the image you see."),
                               ("No box", self._det_box_clear, "Look for features in the whole image.")):
            b = tk.Button(r, text=text, font=("Arial", 8), command=cmd)
            b.pack(side="left", padx=(0, 3))
            add_tooltip(b, tip)
        r = tk.Frame(fbox)
        r.pack(fill="x", pady=(2, 0))
        b = tk.Button(r, text="Find common features", font=("Arial", 8, "bold"), command=self._det_features)
        b.pack(side="left")
        add_tooltip(b, "Match SIFT features between every pair of cameras (points images), check them with the "
                       "epipolar geometry and join them across cameras. The result is a list of suggestions in "
                       "the Matches view; nothing is added to the table yet.")
        b = tk.Button(r, text="Cancel", font=("Arial", 8), command=self._det_cancel)
        b.pack(side="left", padx=4)
        add_tooltip(b, "Stop a running feature search; the previous suggestions stay.")
        for text, cmd, tip in (("Accept all", lambda: self._det_accept(list(range(len(self._feat["tracks"])))),
                                "Add every suggestion to the table (rows F0001 ..., X, Y, Z '? ? ?'). Better: check "
                                "them in the Matches view first."),
                               ("Discard all", self._det_discard_all, "Forget all suggestions (accepted rows stay).")):
            b = tk.Button(r, text=text, font=("Arial", 8), command=cmd)
            b.pack(side="left", padx=(6, 0))
            add_tooltip(b, tip)
        self._det_ui["feat_info"] = tk.StringVar(value=self._feat.get("info", ""))
        lab = tk.Label(fbox, textvariable=self._det_ui["feat_info"], font=("Arial", 8), fg="#334455", anchor="w",
                       justify="left", wraplength=640)
        lab.pack(fill="x")
        add_tooltip(lab, "Features per camera, verified matches per camera pair, and the suggestions left to "
                         "check (Matches view).")
        ck_box = self._build_checker_section(tab)
        ln_box = self._build_lines_section(tab)
        for f in (allbox, ck_box, box, ln_box, fbox):   # order: (all), checker targets, ArUco, lines / edges, features
            f.pack_forget()
            f.pack(fill="x", pady=(2, 2))
        for key in ("n_max", "ratio", "epi_px", "max_width", "aruco_dict", "aruco_mode", "ck_size", "ck_contrast",
                    "ck_context", "ck_radius"):
            self._det_ui[key].trace_add("write", lambda *_a, k=key: self._det_cfg.__setitem__(
                k, self._det_ui[k].get().strip()))

    def _build_detect_all_section(self, tab) -> tk.LabelFrame:
        box = tk.LabelFrame(tab, text="Everything at once", font=("Arial", 8, "bold"), padx=4, pady=2)
        box.pack(fill="x", pady=(4, 2))
        add_tooltip(box, "Run every chosen detection on every camera in one go (the long computations together, "
                         "with one progress window); then review the suggestions in the Matches view, pick line "
                         "segments, and follow 'Next steps' below.")
        r = tk.Frame(box)
        r.pack(fill="x")
        b = tk.Button(r, text="Detect all (all cameras)", font=("Arial", 9, "bold"), bg="#d9f1d8",
                      command=self._det_all)
        b.pack(side="left")
        add_tooltip(b, "In this order, on every camera's points image, with the settings of the groups below:\n"
                       "1. ArUco markers -> rows of the table (they never mismatch);\n"
                       "2. checker targets -> suggestions (the markers just found help to predict where each target "
                       "is in the other cameras);\n"
                       "3. natural features -> suggestions;\n"
                       "4. line / edge segments -> drawn in the Image view, to pick.\n"
                       "Nothing but the ArUco rows changes the table: accept suggestions in the Matches view.")
        self._det_ui["all"] = {}
        for key, text in (("aruco", "ArUco"), ("checker", "checker targets"), ("features", "natural features"),
                          ("lines", "lines / edges")):
            var = tk.BooleanVar(value=self._det_cfg.get(f"all_{key}", "1") not in ("0", ""))
            ch = tk.Checkbutton(r, text=text, variable=var, font=("Arial", 8),
                                command=lambda k=key, v=var: self._det_cfg.__setitem__(f"all_{k}",
                                                                                       "1" if v.get() else "0"))
            ch.pack(side="left")
            add_tooltip(ch, f"Include {text} in 'Detect all'. Recommended: on for the kinds of points your scene "
                            f"has (e.g. off for ArUco when no markers were put up).")
            self._det_ui["all"][key] = var
        b = tk.Button(r, text="Next steps?", font=("Arial", 8), command=self._det_update_checklist)
        b.pack(side="right")
        add_tooltip(b, "Check again what is still missing before the cameras can be solved together.")
        self._det_ui["next"] = tk.StringVar()
        lab = tk.Label(box, textvariable=self._det_ui["next"], font=("Consolas", 8), fg="#333333", anchor="w",
                       justify="left", wraplength=660)
        lab.pack(fill="x", pady=(2, 0))
        add_tooltip(lab, "Next steps: what the joint (Network) solve still needs -- images, common points per "
                         "camera pair, suggestions to review, scale, datum, intrinsics. [x] = to do, [ok] = done, "
                         "[?] = advice.")
        self._det_update_checklist()
        return box

    def _det_all(self) -> None:
        on = {k: v.get() for k, v in self._det_ui["all"].items()}
        if not any(on.values()):
            return
        n = len(self._cams)
        images = [self._cam_image(k) for k in range(n)]
        if sum(img is not None for img in images) < 1:
            messagebox.showinfo("Detect all", "No camera has a points image.", parent=self._dlg_parent())
            return
        names = [c["name"] for c in self._cams]
        boxes = [self._cams[k].get("feat_box") for k in range(n)]
        dict_name, mode = self._det_cfg["aruco_dict"], self._det_cfg["aruco_mode"]
        table_mapped = self._mapped_pairs()
        ck_kw = {"size": self._det_float("ck_size", 20.0), "min_contrast": self._det_float("ck_contrast", 40.0),
                 "context": self._det_float("ck_context", 6.0), "radius": self._det_float("ck_radius", 0.0) or None,
                 "epi_px": max(2.0, self._det_float("epi_px", 2.0)), "ratio": 0.85,
                 "solid": self._det_cfg.get("ck_solid", "1") not in ("0", "")}
        ft_kw = {"n_max": int(self._det_float("n_max", 200)), "ratio": self._det_float("ratio", 0.75),
                 "thr_px": self._det_float("epi_px", 2.0), "max_width": int(self._det_float("max_width", 2000))}
        Ks = []
        for k in range(n):
            res = self._cam_attr(k, "_res")
            Ks.append((np.asarray(res["K"], float), np.asarray(res["D"], float)) if res is not None else (None, None))
        ln_items, ln_kw, ln_merge = self._ln_job_args(list(range(n)))
        pairs = n * (n - 1) // 2
        sizes = {"aruco": n, "checker": 2 * n + pairs, "features": n + pairs, "lines": 2 * n}
        total = sum(sizes[k] for k, v in on.items() if v)

        def work(job):
            out, off = {}, 0
            stage = [0]
            stages = [k for k in ("aruco", "checker", "features", "lines") if on[k]]

            def prog(label, base):
                def p(d, _n, t, m=None):
                    job.step(base + d, total, f"[{stages.index(label) + 1}/{len(stages)}] {t}", m)
                return p
            if on["aruco"]:
                out["aruco"] = self._aruco_work(job, images, names, dict_name, mode, off, total)
                off += sizes["aruco"]
            if on["checker"]:
                mapped = {key: (np.array(v[0]), np.array(v[1])) for key, v in table_mapped.items()}
                found = out.get("aruco", ({}, []))[0]
                for a in range(n):                             # the markers just found help the predictions
                    for b in range(a + 1, n):
                        common = [m for m in found.get(a, {}) if m in found.get(b, {})]
                        if common:
                            pa = np.array([found[a][m] for m in common])
                            pb = np.array([found[b][m] for m in common])
                            if (a, b) in mapped:
                                pa, pb = np.vstack([mapped[(a, b)][0], pa]), np.vstack([mapped[(a, b)][1], pb])
                            mapped[(a, b)] = (pa, pb)
                exclude = [[q for _i, q in ap.detect_aruco(img, dict_name)] if img is not None else []
                           for img in images]
                self._ck_mapped_n = {key: len(v[0]) for key, v in mapped.items()}
                out["checker"] = ct.find_common_targets(images, boxes=boxes, mapped=mapped, exclude=exclude,
                                                        cancelled=job.cancel.is_set, progress=prog("checker", off),
                                                        **ck_kw)
                off += sizes["checker"]
            if on["features"]:
                out["features"] = ap.find_common_features(images, boxes, Ks, cancelled=job.cancel.is_set,
                                                          progress=prog("features", off), **ft_kw)
                off += sizes["features"]
            if on["lines"]:
                out["lines"] = self._lines_work(job, ln_items, ln_kw, ln_merge, off, total)
            del stage
            return out

        def done(out):
            if "aruco" in out:
                self._det_apply_aruco(*out["aruco"])
            if "checker" in out:
                self._det_take("checker", out["checker"], show=False)
            if "features" in out:
                self._det_take("feature", out["features"], show=False)
            if "lines" in out:
                self._ln_take(out["lines"], show=False)
            if self._feat["tracks"] and self._rnb is not None:
                for t in self._rnb.tabs():
                    if self._rnb.tab(t, "text") == "Matches":
                        self._rnb.select(t)
                self._refresh_right()
        self._det_job("Detect all", work, done)

    def _det_checklist(self) -> list:
        """[(state, text)] -- state 'ok', 'todo' or 'info': what the joint
        (Network) solve still needs."""
        from node_editor.nodes.camera_calibration2_node import is_shared_row
        out = []
        n = len(self._cams)
        names = [c["name"] for c in self._cams]
        no_img = [names[k] for k in range(n) if self._cam_image(k) is None]
        out.append(("todo", "no points image: " + ", ".join(no_img) + " (Image tab 'Open image...' or the 'images' "
                            "pin)") if no_img else ("ok", f"all {n} cameras have a points image"))
        if n < 2:
            out.append(("todo", "add a second camera ('Add camera') -- the network needs 2 or more"))
            return out
        rows = [{r["id"]: r for r in self._cam_attr(k, "rows") if is_shared_row(r) and r["use"]
                 and math.isfinite(r["u"]) and math.isfinite(r["v"])} for k in range(n)]
        pairs = [(a, b, sum(1 for i in rows[a] if i in rows[b])) for a in range(n) for b in range(a + 1, n)]
        best = max(pairs, key=lambda t: t[2])
        if best[2] < 6:
            out.append(("todo", f"common points: the best pair ({names[best[0]]} - {names[best[1]]}) shares {best[2]} "
                                f"-- 6 or more are needed to start (accept suggestions, detect ArUco, click points)"))
        else:
            out.append(("ok", "common points per pair: " + ", ".join(f"{names[a]}-{names[b]} {m}" for a, b, m in pairs)))
        for k in range(n):
            seen = sum(1 for i in rows[k] if any(i in rows[j] for j in range(n) if j != k))
            if seen < 5:
                out.append(("todo", f"{names[k]} sees only {seen} point(s) another camera sees too -- 5 or more are "
                                    f"needed to connect it"))
        sug = len(self._feat["tracks"])
        if sug:
            out.append(("todo", f"{sug} suggestion(s) to review in the Matches view (accept the good ones, reject "
                                f"the wrong ones)"))
        segs = sum(1 for k in range(n) if self._segs.get(k) is not None and len(self._segs[k]))
        lines = sum(1 for k in range(n) for r in self._cam_attr(k, "rows") if r["line"])
        if segs and not lines:
            out.append(("info", "line / edge segments were found: pick those that are straight in reality and add "
                                "them as lines (optional; they help to find the distortion)"))
        cfg = getattr(self, "_net_cfg", {})
        known = 0
        for r in self.rows:
            if is_shared_row(r) and all(t and "?" not in t for t in (r["X"], r["Y"], r["Z"])):
                known += 1
        bars = [d for d in cfg.get("distances", []) if not d.get("check")]
        if known >= 3:
            out.append(("ok", f"{known} points with known X, Y, Z: they can fix scale and datum"))
        elif not bars:
            out.append(("todo", "SCALE: add at least one scale bar (Network tab: two points and their measured "
                                "distance), or give 3 points known X, Y, Z"))
        else:
            out.append(("ok", f"scale: {len(bars)} scale bar(s)"))
        if known < 3:
            if all(cfg.get(k) for k in ("d_origin", "d_x", "d_plane")):
                out.append(("ok", f"datum: 3-2-1 with {cfg['d_origin']}, {cfg['d_x']}, {cfg['d_plane']}"))
            elif cfg.get("datum") == "camera":
                out.append(("ok", "datum: the frame of one camera"))
            else:
                out.append(("todo", "DATUM: choose the origin, X-axis and XY-plane points (Network tab, 3-2-1) -- "
                                    "or the frame of one camera"))
        no_res = [names[k] for k in range(n) if self._cam_attr(k, "_res") is None]
        if no_res:
            out.append(("info", "no earlier result (e.g. a chessboard): " + ", ".join(no_res) + " -- their "
                                "intrinsics are solved from the network: keep few of them free (e.g. only fx with "
                                "'Keep fy / fx'), or calibrate them with a chessboard first"))
        if not any(s == "todo" for s, _t in out):
            out.append(("ok", "READY: Network tab -> Solve network"))
        return out

    def _det_update_checklist(self) -> None:
        var = self._det_ui.get("next") if getattr(self, "_det_ui", None) else None
        if var is None:
            return
        mark = {"ok": "[ok]", "todo": "[x] ", "info": "[?] "}
        try:
            var.set("Next steps:\n" + "\n".join(f"{mark[s]} {t}" for s, t in self._det_checklist()))
        except tk.TclError:
            pass

    def _build_checker_section(self, tab) -> None:
        cfg = self._det_cfg
        box = tk.LabelFrame(tab, text="Checker targets (2 x 2 black / white squares)", font=("Arial", 8, "bold"),
                            padx=4, pady=2)
        box.pack(fill="x", pady=(2, 2))
        add_tooltip(box, "A checker target: a square of 2 x 2 black and white squares (like 4 squares of a "
                         "chessboard); its point is the centre where the four squares meet -- an X-corner. Also "
                         "called checkerboard, quadrant or X-corner targets. All look alike (no ID), so each is "
                         "recognized by its surroundings and by its position relative to points already mapped.")
        r = tk.Frame(box)
        r.pack(fill="x")
        for key, label, width in (("ck_size", "square size (px)", 5), ("ck_contrast", "min contrast", 4),
                                  ("ck_context", "context (x size)", 4), ("ck_radius", "search radius (px)", 5)):
            lbl = tk.Label(r, text=label, font=("Arial", 8))
            lbl.pack(side="left")
            self._det_ui[key] = tk.StringVar(value=str(cfg.get(key, "")))
            e = tk.Entry(r, textvariable=self._det_ui[key], width=width, justify="right")
            e.pack(side="left", padx=(2, 8))
            add_tooltip(lbl, DET_TIPS[key])
            add_tooltip(e, DET_TIPS[key])
        r = tk.Frame(box)
        r.pack(fill="x", pady=(2, 0))
        for key, text, tip in (
                ("ck_solid", "solid squares",
                 "Also require SOLID squares: along each square's diagonal the grey level must keep its side out to "
                 "1.05 x the square size (16 samples, 1 may disagree). Corners, bends and junctions of painted "
                 "lines, cracks and texture (a few px wide) fail it; real printed targets pass.\nRecommended: on "
                 "(on the speckle-painted walls it removed 2/3 .. 4/5 of the false targets and kept the real ones); "
                 "off for targets drawn with thin lines."),
                ("ck_unmatched", "list unmatched in the table",
                 "Also add the targets that could NOT be matched with another camera, as points of their camera "
                 "only (rows C2_T0001 ..., 'use' off). Rename one like the matching point of another camera (e.g. "
                 "CT012) to match it by hand.\nRecommended: on; off when the table gets too long (or use the "
                 "Points tab 'show' filter).")):
            var = tk.BooleanVar(value=self._det_cfg.get(key, "1") not in ("0", ""))
            ch = tk.Checkbutton(r, text=text, variable=var, font=("Arial", 8),
                                command=lambda k=key, v=var: self._det_cfg.__setitem__(k, "1" if v.get() else "0"))
            ch.pack(side="right")
            add_tooltip(ch, tip)
        b = tk.Button(r, text="Find checker targets", font=("Arial", 8, "bold"), command=self._det_checkers)
        b.pack(side="left")
        add_tooltip(b, "Find the checker targets in every camera's points image (inside its box, outside ArUco "
                       "markers) and map them between the cameras. Map ArUco markers / accept some features / "
                       "click a few points FIRST: they predict where each target is in the other cameras, which "
                       "makes the mapping much safer.\nThe targets go straight into the Points table with 'use' "
                       "OFF: matched ones as shared points CT001 ... (the same name in every camera), unmatched ones "
                       "(if listed) as points of their camera only, C2_T0001 ... Check the matches in the Matches "
                       "view (pink lines); a wrong one: 'Unlink in this camera' (Points tab); a missed one: rename "
                       "it like its partner. Then 'Use selected'. Detecting again UPDATES the rows (same target = "
                       "within 0.3 x square size): names, use and your edits are kept.")
        b = tk.Button(r, text="Cancel", font=("Arial", 8), command=self._det_cancel)
        b.pack(side="left", padx=4)
        add_tooltip(b, "Stop a running search; the previous suggestions stay.")
        self._det_ui["ck_info"] = tk.StringVar(value=self._feat.get("ck_info", ""))
        lab = tk.Label(box, textvariable=self._det_ui["ck_info"], font=("Arial", 8), fg="#334455", anchor="w",
                       justify="left", wraplength=640)
        lab.pack(fill="x")
        add_tooltip(lab, "Targets found per camera (drawn as pink + in the Image view), how many points already "
                         "mapped could predict their positions, and the matches per camera pair.")
        return box

    def _build_lines_section(self, tab) -> tk.LabelFrame:
        cfg = self._det_cfg
        box = tk.LabelFrame(tab, text="Lines / edges (straight in the real world)", font=("Arial", 8, "bold"),
                            padx=4, pady=2)
        box.pack(fill="x", pady=(2, 2))
        add_tooltip(box, LINE_METHOD_TIP)
        ui = self._det_ui

        def entry(parent, key, label, width):
            lbl = tk.Label(parent, text=label, font=("Arial", 8))
            lbl.pack(side="left")
            ui[key] = tk.StringVar(value=str(cfg.get(key, "")))
            e = tk.Entry(parent, textvariable=ui[key], width=width, justify="right")
            e.pack(side="left", padx=(2, 8))
            add_tooltip(lbl, DET_TIPS[key])
            add_tooltip(e, DET_TIPS[key])
        r = tk.Frame(box)
        r.pack(fill="x")
        lbl = tk.Label(r, text="method", font=("Arial", 8))
        lbl.pack(side="left")
        ui["ln_method"] = tk.StringVar(value=le.METHODS.get(cfg.get("ln_method"), le.METHODS["lsd"]))
        cb = ttk.Combobox(r, textvariable=ui["ln_method"], values=list(le.METHODS.values()), state="readonly",
                          width=27)
        cb.pack(side="left", padx=(2, 8))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._ln_method_changed())
        tip = ("LSD (line segment detector): groups pixels of similar gradient direction; works on most images "
               "without tuning.\nCanny + Hough: Canny edges, then the probabilistic Hough transform; classic, "
               "tunable.\nRecommended: LSD.")
        add_tooltip(lbl, tip)
        add_tooltip(cb, tip)
        entry(r, "ln_min_len", "min length (px)", 5)
        ui["ln_merge"] = tk.BooleanVar(value=cfg.get("ln_merge", "1") not in ("0", "", "False"))
        ch = tk.Checkbutton(r, text="join pieces", variable=ui["ln_merge"], font=("Arial", 8),
                            command=lambda: cfg.__setitem__("ln_merge", "1" if ui["ln_merge"].get() else "0"))
        ch.pack(side="left")
        add_tooltip(ch, "Join pieces of one edge -- broken by noise, or bent by the distortion (directions within "
                        "5 deg, ends close together) -- into one long segment.\nRecommended: on (long segments "
                        "show the bend best).")
        self._ln_lsd = tk.Frame(box)
        for key, label in (("ln_scale", "scale"), ("ln_sigma", "sigma scale"), ("ln_angle", "angle tol (deg)"),
                           ("ln_density", "density")):
            entry(self._ln_lsd, key, label, 5)
        self._ln_hough = tk.Frame(box)
        for key, label in (("ln_canny_low", "Canny low"), ("ln_canny_high", "Canny high"),
                           ("ln_hough_thr", "Hough votes"), ("ln_hough_gap", "max gap (px)")):
            entry(self._ln_hough, key, label, 5)
        r2 = tk.Frame(box)
        r2.pack(fill="x", pady=(2, 0))
        self._ln_row2 = r2
        lbl = tk.Label(r2, text="kind", font=("Arial", 8))
        lbl.pack(side="left")
        ui["ln_kind"] = tk.StringVar(value=le.KINDS.get(cfg.get("ln_kind"), le.KINDS["edge"]))
        cb = ttk.Combobox(r2, textvariable=ui["ln_kind"], values=list(le.KINDS.values()), state="readonly",
                          width=22)
        cb.pack(side="left", padx=(2, 8))
        cb.bind("<<ComboboxSelected>>", lambda _e: cfg.__setitem__(
            "ln_kind", {v: k for k, v in le.KINDS.items()}.get(ui["ln_kind"].get(), "edge")))
        tip = ("What each point is put on, across the segment:\nedge: the strongest dark / bright step (the same "
               "direction of step all along).\ndark line / bright line: the centre of a thin line (a painted "
               "line, a wire, a joint).\nRecommended: edge for object edges; dark / bright line for lines a "
               "few px wide (an edge detector finds BOTH sides of such a line).")
        add_tooltip(lbl, tip)
        add_tooltip(cb, tip)
        entry(r2, "ln_points", "points / segment", 4)
        entry(r2, "ln_search", "search (px)", 4)
        lbl = tk.Label(r2, text="line name", font=("Arial", 8))
        lbl.pack(side="left")
        ui["ln_name"] = tk.StringVar(value="")
        e = tk.Entry(r2, textvariable=ui["ln_name"], width=7)
        e.pack(side="left", padx=2)
        tip = ("Name of the line the selected segments are added to (the 'line' column). Empty = a new name per "
               "segment (L1, L2 ...). Give the SAME name to several segments that are pieces of one straight "
               "3D line (e.g. an edge interrupted by a column).")
        add_tooltip(lbl, tip)
        add_tooltip(e, tip)
        r3 = tk.Frame(box)
        r3.pack(fill="x", pady=(2, 0))
        for text, cmd, tip in (
                ("Detect lines (this camera)", self._ln_detect,
                 "Find straight segments in the shown camera's points image (inside its box). They are drawn "
                 "orange in the Image view; 'Pick segments' to choose some."),
                ("Pick segments", self._ln_toggle_pick,
                 "On: a click in the Image view selects / unselects the nearest segment (yellow) instead of editing "
                 "points. Off again with this button or Esc."),
                ("Add selected as line", self._ln_add, LINE_METHOD_TIP),
                ("Clear", self._ln_clear, "Forget the segments found and the selection.")):
            b = tk.Button(r3, text=text, font=("Arial", 8, "bold" if text.startswith("Detect") else "normal"),
                          command=cmd)
            b.pack(side="left", padx=(0, 3))
            add_tooltip(b, tip)
            if text == "Pick segments":
                ui["ln_pick_btn"] = b
        ui["ln_info"] = tk.StringVar(value="")
        lab = tk.Label(box, textvariable=ui["ln_info"], font=("Arial", 8), fg="#334455", anchor="w", justify="left",
                       wraplength=640)
        lab.pack(fill="x")
        add_tooltip(lab, "Segments found in the shown camera and how many are selected.")
        for key in ("ln_min_len", "ln_scale", "ln_sigma", "ln_angle", "ln_density", "ln_canny_low", "ln_canny_high",
                    "ln_hough_thr", "ln_hough_gap", "ln_points", "ln_search"):
            ui[key].trace_add("write", lambda *_a, k=key: cfg.__setitem__(k, ui[k].get().strip()))
        self._ln_method_changed()
        self._ln_update_info()
        return box

    # ── lines / edges ───────────────────────────────────────────────────────
    def _ln_method(self) -> str:
        return {v: k for k, v in le.METHODS.items()}.get(self._det_ui["ln_method"].get(), "lsd")

    def _ln_method_changed(self) -> None:
        m = self._ln_method()
        self._det_cfg["ln_method"] = m
        for f in (self._ln_lsd, self._ln_hough):
            f.pack_forget()
        (self._ln_lsd if m == "lsd" else self._ln_hough).pack(fill="x", before=self._ln_row2)

    def _ln_update_info(self) -> None:
        var = self._det_ui.get("ln_info")
        if var is None:
            return
        segs = self._segs.get(self._cur)
        if segs is None:
            text = "No segments yet: 'Detect lines (this camera)'."
        else:
            text = (f"{len(segs)} segment(s) in {self._cams[self._cur]['name']}, {len(self._seg_sel)} selected"
                    + ("   -- PICK MODE: click segments in the Image view" if self._seg_pick else ""))
        var.set(text)

    def _ln_job_args(self, cams: list) -> tuple:
        f = self._det_float
        kw = dict(method=self._ln_method(), min_length=f("ln_min_len", 80.0), lsd_scale=f("ln_scale", 0.8),
                  lsd_sigma=f("ln_sigma", 0.6), lsd_angle=f("ln_angle", 22.5), lsd_density=f("ln_density", 0.7),
                  canny_low=f("ln_canny_low", 50), canny_high=f("ln_canny_high", 150),
                  hough_threshold=int(f("ln_hough_thr", 50)), hough_gap=f("ln_hough_gap", 5))
        items = [(k, self._cams[k]["name"], self._cam_image(k), self._cams[k].get("feat_box")) for k in cams]
        merge = bool(self._det_ui["ln_merge"].get()) if "ln_merge" in self._det_ui else \
            self._det_cfg.get("ln_merge", "1") not in ("0", "", "False")
        return items, kw, merge

    @staticmethod
    def _lines_work(job, items: list, kw: dict, merge: bool, offset: int = 0, total: int | None = None) -> dict:
        """{camera: (N, 4) segments} -- worker thread."""
        import time
        out = {}
        total = total or 2 * len(items)
        step = offset
        for k, name, img, box in items:
            if img is None:
                step += 2
                continue
            a = np.asarray(img)
            job.step(step, total, f"{'LSD' if kw['method'] == 'lsd' else 'Canny + Hough'} line segments in {name} "
                                  f"({a.shape[1]} x {a.shape[0]}) ...")
            t0 = time.perf_counter()
            segs = le.detect_segments(img, box=box, **kw)
            dt = max(time.perf_counter() - t0, 1e-6)
            step += 1
            job.step(step, total, f"{name}: {len(segs)} raw segments; joining pieces of the same edge ...",
                     f"detection: {a.shape[0] * a.shape[1] / 1e6 / dt:.1f} Mpx/s, {len(segs) / dt:.0f} segments/s")
            t0 = time.perf_counter()
            if merge:
                segs = le.merge_segments(segs, min_length=kw["min_length"])
            else:
                segs = segs[np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) >= kw["min_length"]]
            step += 1
            job.step(step, total, f"{name}: {len(segs)} segments of {kw['min_length']:g} px or more",
                     f"joining: {len(segs) / max(time.perf_counter() - t0, 1e-6):.0f} segments/s")
            out[k] = segs
        return out

    def _ln_detect(self) -> None:
        if self._current_image() is None:
            messagebox.showinfo("Lines / edges", "This camera has no points image.", parent=self._dlg_parent())
            return
        items, kw, merge = self._ln_job_args([self._cur])
        self._det_job("Detect lines / edges", lambda job: self._lines_work(job, items, kw, merge),
                      self._ln_take)

    def _ln_take(self, segs_by_cam: dict, show: bool = True) -> None:
        self._segs.update(segs_by_cam)
        self._seg_sel = []
        self._ln_update_info()
        if show:
            self._show_board(None)
            if self._rnb is not None:
                self._rnb.select(0)                          # the Image view
        self._redraw_image()

    def _ln_toggle_pick(self, on=None) -> None:
        self._seg_pick = (not self._seg_pick) if on is None else bool(on)
        if self._seg_pick and self._segs.get(self._cur) is None:
            self._seg_pick = False
            messagebox.showinfo("Lines / edges", "Detect lines first.", parent=self._dlg_parent())
        b = self._det_ui.get("ln_pick_btn")
        if b is not None:
            try:
                b.configure(relief=tk.SUNKEN if self._seg_pick else tk.RAISED)
            except tk.TclError:
                pass
        if self._iv is not None:
            self._iv.canvas.bind("<Escape>", lambda _e: self._ln_toggle_pick(False))
        self._ln_update_info()
        self._redraw_image()

    def _ln_click(self, u: float, v: float) -> None:
        segs = self._segs.get(self._cur)
        if segs is None or not len(segs) or self._iv is None or self._iv.view is None:
            return
        d = [le.segment_distance(sg, u, v) for sg in segs]
        i = int(np.argmin(d))
        if d[i] * self._iv.view[2] > 10:                  # more than 10 screen px away: nothing
            return
        if i in self._seg_sel:
            self._seg_sel.remove(i)
        else:
            self._seg_sel.append(i)
        self._ln_update_info()
        self._redraw_image()

    def _ln_clear(self) -> None:
        self._segs.pop(self._cur, None)
        self._seg_sel = []
        self._ln_toggle_pick(False)

    def _ln_add(self) -> None:
        segs = self._segs.get(self._cur)
        if segs is None or not self._seg_sel:
            messagebox.showinfo("Lines / edges", "Select segments first ('Pick segments', then click them in the "
                                                 "Image view).", parent=self._dlg_parent())
            return
        img = self._current_image()
        kind = {v: k for k, v in le.KINDS.items()}.get(self._det_ui["ln_kind"].get(), "edge")
        n = max(3, int(self._det_float("ln_points", 15)))
        search = self._det_float("ln_search", 12.0)
        name = self._det_ui["ln_name"].get().strip()
        used = {r["line"] for r in self.rows if r["line"]}
        added, report = 0, []
        if self._sheet is not None:
            self._sheet.close_editor(commit=True)
        for i in list(self._seg_sel):
            line = name
            if not line:
                k = 1
                while f"L{k}" in used:
                    k += 1
                line = f"L{k}"
            used.add(line)
            pts = le.sample_segment(img, segs[i], n=n, kind=kind, search=search)
            k0 = sum(1 for r in self.rows if r["line"] == line)
            for j, (u, v) in enumerate(pts, start=1):
                from node_editor.nodes.camera_calibration_node import new_row
                r = new_row(self._new_id(), f"{line}_{k0 + j:02d}", u=float(u), v=float(v), line=line)
                r["src"] = "line"
                self.rows.append(r)
            added += len(pts)
            report.append(f"{line}: {len(pts)} of {n} points" + ("" if len(pts) == n else " (no clear edge at the "
                                                                                         "others)"))
        self._seg_sel = []
        self._changed()
        self._ln_update_info()
        var = self._det_ui.get("ln_info")
        if var is not None:
            var.set(var.get() + "\nadded: " + "; ".join(report))

    @staticmethod
    def _box_text(box) -> str:
        return "whole image" if not box else " ".join(f"{v:.0f}" for v in box)

    def _det_box_visible(self) -> None:
        iv = self._iv
        size = self._image_size()
        if iv is None or iv.view is None or size is None:
            messagebox.showinfo("Box", "Show the points image in the Image view first.", parent=self._dlg_parent())
            return
        w, h = iv.canvas.winfo_width(), iv.canvas.winfo_height()
        u0, v0 = iv.to_image(0, 0)
        u1, v1 = iv.to_image(w, h)
        u0, v0 = max(0.0, u0), max(0.0, v0)
        u1, v1 = min(float(size[0]), u1), min(float(size[1]), v1)
        if u1 - u0 < 16 or v1 - v0 < 16:
            return
        self._cams[self._cur]["feat_box"] = [u0, v0, u1, v1]
        self._det_ui["box"].set(self._box_text(self._cams[self._cur]["feat_box"]))
        self._redraw_image()

    def _det_box_clear(self) -> None:
        self._cams[self._cur].pop("feat_box", None)
        self._det_ui["box"].set(self._box_text(None))
        self._redraw_image()

    # ── ArUco ───────────────────────────────────────────────────────────────
    def _det_aruco(self) -> None:
        busy = self._busy()
        if busy:
            messagebox.showinfo("ArUco", f"{busy.capitalize()} is running: wait for it first.", parent=self._dlg_parent())
            return
        images = [self._cam_image(k) for k in range(len(self._cams))]
        names = [c["name"] for c in self._cams]
        dict_name, mode = self._det_cfg["aruco_dict"], self._det_cfg["aruco_mode"]
        self._det_job("Detect ArUco markers", lambda job: self._aruco_work(job, images, names, dict_name, mode),
                      lambda res: self._det_apply_aruco(*res))

    @staticmethod
    def _aruco_work(job, images, names, dict_name, mode, offset: int = 0, total: int | None = None) -> tuple:
        """(found {camera: {name: (u, v)}}, info lines) -- worker thread."""
        import time
        found, info = {}, []
        total = total or len(images)
        for k, img in enumerate(images):
            job.step(offset + k, total, f"ArUco markers ({dict_name}) in {names[k]} ...")
            if img is None:
                info.append(f"{names[k]}: no image")
                continue
            t0 = time.perf_counter()
            try:
                found[k] = ap.aruco_points(img, dict_name, mode)
            except Exception as e:                                  # reported in the UI
                info.append(f"{names[k]}: {type(e).__name__}: {e}")
                continue
            dt = max(time.perf_counter() - t0, 1e-6)
            a = np.asarray(img)
            job.step(offset + k + 1, total, f"{names[k]}: {len(found[k])} marker point(s)",
                     f"ArUco: {a.shape[0] * a.shape[1] / 1e6 / dt:.1f} Mpx/s")
            info.append(f"{names[k]}: {len(found[k])} point(s)")
        return found, info

    def _det_apply_aruco(self, found: dict, info: list) -> None:
        """Detected markers -> shared rows (Tk thread)."""
        dict_name = self._det_cfg["aruco_dict"]
        prefix = ap.aruco_name(dict_name, 0).rsplit("_ID", 1)[0] + "_ID"
        if self._sheet is not None:
            self._sheet.close_editor(commit=True)
        names = sorted({n for pts in found.values() for n in pts})
        have = {r["name"]: r for r in self.rows}
        added = 0
        for n in names:
            if n in have:
                have[n].setdefault("src", "aruco")
                continue
            r = self._new_auto_row(n, "aruco")
            self.rows.append(r)
            added += 1
        self._changed(mark_stale=bool(added))
        for k, pts in found.items():
            with self._as_camera(k):
                for r in self.rows:
                    if r["name"] in pts:
                        r["u"], r["v"] = pts[r["name"]]
                    elif r.get("src") == "aruco" and r["name"].startswith(prefix):
                        r["u"] = r["v"] = math.nan                  # not found in this camera now
                if self._res is not None:
                    self._res["stale"] = True
                self._refresh_all()
        shared = sum(1 for n in names if sum(n in pts for pts in found.values()) >= 2)
        text = "; ".join(info) + f".  {len(names)} marker point(s), {shared} seen by 2+ cameras, {added} new row(s)."
        self._det_ui.get("aruco_info") is not None and self._det_ui["aruco_info"].set(text)
        self._update_face()
        self._push()

    def _new_auto_row(self, name: str, src: str) -> dict:
        from node_editor.nodes.camera_calibration_node import new_row
        r = new_row(self._new_id(), name, "?", "?", "?")
        r["src"] = src
        return r

    # ── natural features ────────────────────────────────────────────────────
    def _det_features(self) -> None:
        if self._feat_busy():
            return
        busy = self._busy()
        if busy:
            messagebox.showinfo("Features", f"{busy.capitalize()} is running: wait for it first.",
                                parent=self._dlg_parent())
            return
        images, boxes, Ks = [], [], []
        for k in range(len(self._cams)):
            images.append(self._cam_image(k))
            boxes.append(self._cams[k].get("feat_box"))
            res = self._cam_attr(k, "_res")
            Ks.append((np.asarray(res["K"], float), np.asarray(res["D"], float)) if res is not None else (None, None))
        if sum(img is not None for img in images) < 2:
            messagebox.showinfo("Features", "At least two cameras need a points image (connect 'images' or 'Open "
                                            "image...' in each camera's Image tab).", parent=self._dlg_parent())
            return
        kw = {"n_max": int(self._det_float("n_max", 200)), "ratio": self._det_float("ratio", 0.75),
              "thr_px": self._det_float("epi_px", 2.0), "max_width": int(self._det_float("max_width", 2000))}
        self._det_start("feature", lambda cancel, prog: ap.find_common_features(
            images, boxes, Ks, cancelled=cancel, progress=prog, **kw))

    def _det_start(self, kind: str, fn) -> None:
        """Run fn(cancelled, progress) in the background (progress dialog); its
        tracks become the suggestions of `kind`."""
        title = "Find checker targets" if kind == "checker" else "Find common features"
        self._det_job(title, lambda job: fn(job.cancel.is_set, lambda d, n, t, m=None: job.step(d, n, t, m)),
                      lambda res: self._det_take(kind, res))

    # ── checker targets ─────────────────────────────────────────────────────
    def _mapped_pairs(self) -> dict:
        """{(a, b): (points in a, the same points in b)} of the table rows with
        image points in both cameras (any source)."""
        n = len(self._cams)
        rows = [{r["id"]: r for r in self._cam_attr(k, "rows") if r["use"] and math.isfinite(r["u"])
                 and math.isfinite(r["v"])} for k in range(n)]
        out = {}
        for a in range(n):
            for b in range(a + 1, n):
                ids = [i for i in rows[a] if i in rows[b]]
                if ids:
                    out[(a, b)] = (np.array([(rows[a][i]["u"], rows[a][i]["v"]) for i in ids]),
                                   np.array([(rows[b][i]["u"], rows[b][i]["v"]) for i in ids]))
        return out

    def _det_checkers(self) -> None:
        if self._feat_busy():
            return
        busy = self._busy()
        if busy:
            messagebox.showinfo("Checker targets", f"{busy.capitalize()} is running: wait for it first.",
                                parent=self._dlg_parent())
            return
        images = [self._cam_image(k) for k in range(len(self._cams))]
        if sum(img is not None for img in images) < 2:
            messagebox.showinfo("Checker targets", "At least two cameras need a points image.",
                                parent=self._dlg_parent())
            return
        boxes = [self._cams[k].get("feat_box") for k in range(len(self._cams))]
        dict_name = self._det_cfg.get("aruco_dict", "DICT_4X4_50")
        exclude = [[q for _i, q in ap.detect_aruco(img, dict_name)] if img is not None else [] for img in images]
        mapped = self._mapped_pairs()
        kw = {"size": self._det_float("ck_size", 20.0), "min_contrast": self._det_float("ck_contrast", 40.0),
              "context": self._det_float("ck_context", 6.0), "radius": self._det_float("ck_radius", 0.0) or None,
              "epi_px": max(2.0, self._det_float("epi_px", 2.0)), "ratio": 0.85,
              "solid": self._det_cfg.get("ck_solid", "1") not in ("0", "")}
        self._ck_mapped_n = {k: len(v[0]) for k, v in mapped.items()}
        self._det_start("checker", lambda cancel, prog: ct.find_common_targets(
            images, boxes=boxes, mapped=mapped, exclude=exclude, cancelled=cancel, progress=prog, **kw))

    def _det_cancel(self) -> None:
        job = self._feat_state
        if job is not None and not job.finished:
            job.cancel.set()

    def _feat_kinds(self) -> list:
        """The kind of every suggestion ('feature' / 'checker')."""
        kinds = self._feat.setdefault("kinds", [])
        n = len(self._feat["tracks"])
        if len(kinds) != n:
            kinds[:] = (kinds + ["feature"] * n)[:n]
        return kinds

    def _det_set_info(self, text: str, kind: str = "feature") -> None:
        var = self._det_ui.get("ck_info" if kind == "checker" else "feat_info")
        if var is not None:
            try:
                var.set(text)
            except tk.TclError:
                pass

    def _det_take(self, kind: str, res: dict, show: bool = True) -> None:
        """A feature / checker-target search's tracks become the suggestions of
        `kind` (the other kind's are kept)."""
        names = [c["name"] for c in self._cams]
        pairs = ", ".join(f"{names[a]}-{names[b]} {n}" for (a, b), n in res["pairs"].items())
        if kind == "checker":                            # checker targets go straight into the table
            self._ck_targets = {c: p for c, p in enumerate(res["targets"])}
            summary = self._ck_to_rows(res, self._det_cfg.get("ck_unmatched", "1") not in ("0", ""))
            mp = getattr(self, "_ck_mapped_n", {})
            pred = ", ".join(f"{names[a]}-{names[b]} {n}" for (a, b), n in mp.items()) or "none"
            self._feat["ck_info"] = ("targets: " + ", ".join(f"{n} {len(p)}" for n, p in zip(names, res["targets"]))
                                     + f"; points already mapped (for predictions): {pred}; matches: {pairs}\n"
                                     + summary)
            self._det_set_info(self._feat["ck_info"], "checker")
            if show and self._rnb is not None:
                for t in self._rnb.tabs():
                    if self._rnb.tab(t, "text") == "Matches":
                        self._rnb.select(t)
            self._refresh_right()
            self._redraw_image()
            return
        keep = [(t, k) for t, k in zip(self._feat["tracks"], self._feat_kinds()) if k != kind]
        new = [{int(c): [float(u), float(v)] for c, (u, v) in t.items()} for t in res["tracks"]]
        self._feat["tracks"] = [t for t, _k in keep] + new
        self._feat["kinds"] = [k for _t, k in keep] + [kind] * len(new)
        if kind == "checker":
            self._ck_targets = {c: p for c, p in enumerate(res["targets"])}
            mp = getattr(self, "_ck_mapped_n", {})
            pred = ", ".join(f"{names[a]}-{names[b]} {n}" for (a, b), n in mp.items()) or "none"
            self._feat["ck_info"] = ("targets: " + ", ".join(f"{n} {len(p)}" for n, p in zip(names, res["targets"]))
                                     + f"; points already mapped (for predictions): {pred}; matches: {pairs}")
        else:
            self._feat["info"] = ("features: " + ", ".join(f"{n} {k}" for n, k in zip(names, res["keypoints"]))
                                  + f"; verified matches: {pairs}")
        self._det_update_info()
        self._match_sel = None
        if show and self._rnb is not None:
            for t in self._rnb.tabs():
                if self._rnb.tab(t, "text") == "Matches":
                    self._rnb.select(t)
        self._refresh_right()
        self._redraw_image()

    def _ck_to_rows(self, res: dict, list_unmatched: bool = True) -> str:
        """Checker targets -> rows of the Points table, 'use' OFF:
          matched across cameras -> ONE shared point (X, Y, Z '? ? ?'), named
            CT001 ..., with its image point in each camera;
          not matched -> a point of its camera only, C<camera>_T0001 ...
        Detecting again updates: a target within 0.3 x square size (>= 2 px) of
        an existing checker row of that camera IS that row (its image point is
        updated; name, use, X / Y / Z kept). A match that joins rows of one
        camera only into a shared point merges them; a match between two
        DIFFERENT shared points is left alone (counted as a conflict)."""
        from node_editor.nodes.camera_calibration2_node import is_shared_row
        from node_editor.nodes.camera_calibration_node import new_row
        n = len(self._cams)
        tol = max(2.0, 0.3 * self._det_float("ck_size", 10.0))
        if self._sheet is not None:
            self._sheet.close_editor(commit=True)
        rows = {k: self._cam_attr(k, "rows") for k in range(n)}

        def near(k, uv):
            best, bd = None, tol
            for r in rows[k]:
                if r.get("src") == "checker" and math.isfinite(r["u"]) and math.isfinite(r["v"]):
                    d = math.hypot(r["u"] - uv[0], r["v"] - uv[1])
                    if d <= bd:
                        best, bd = r, d
            return best
        used = {k: set() for k in range(n)}
        n_new = n_upd = n_merged = n_conflict = n_local = 0
        for t in res["tracks"]:
            hits = {k: near(k, uv) for k, uv in t.items()}
            for k, uv in t.items():
                used[k].add((round(float(uv[0]), 3), round(float(uv[1]), 3)))
            sids = {r["id"] for r in hits.values() if r is not None and is_shared_row(r)}
            if len(sids) > 1:
                n_conflict += 1
                continue
            if sids:
                sid = sids.pop()
            else:
                sid, name = self._new_id(), self._next_name("CT")
                for k in range(n):                      # a shared point is a row in every camera
                    nr = new_row(sid, name, "?", "?", "?", use=False)
                    nr["src"] = "checker"
                    rows[k].append(nr)
                n_new += 1
            for k, uv in t.items():
                target = next((r for r in rows[k] if r["id"] == sid), None)
                if target is None:
                    continue
                h = hits[k]
                if h is not None and h["id"] != sid:    # its own row in this camera: merged into the point
                    target["use"] = h["use"]
                    if h.get("use_by_hand"):
                        target["use_by_hand"] = True
                    rows[k].remove(h)
                    n_merged += 1
                elif h is not None:
                    n_upd += 1
                target["u"], target["v"] = float(uv[0]), float(uv[1])
        names = {r["name"] for k in range(n) for r in rows[k]}
        for k in range(n):
            m = 1
            for uv in res["targets"][k]:
                if (round(float(uv[0]), 3), round(float(uv[1]), 3)) in used[k]:
                    continue
                h = near(k, uv)
                if h is not None:
                    h["u"], h["v"] = float(uv[0]), float(uv[1])
                    n_upd += 1
                    continue
                if not list_unmatched:
                    continue
                while f"C{k + 1}_T{m:04d}" in names:
                    m += 1
                name = f"C{k + 1}_T{m:04d}"
                names.add(name)
                nr = new_row(self._new_id(), name, u=float(uv[0]), v=float(uv[1]), use=False)
                nr["src"] = "checker"
                rows[k].append(nr)
                n_local += 1
        for k in range(n):
            if k != self._cur:
                with self._as_camera(k):
                    self._refresh_all()
        self._changed()
        parts = [f"table: {n_new} new matched point(s) CT..."]
        if n_merged:
            parts.append(f"{n_merged} single-camera row(s) merged into matched points")
        if n_upd:
            parts.append(f"{n_upd} image point(s) updated")
        if n_local:
            parts.append(f"{n_local} unmatched target(s) added as points of one camera (C<camera>_T...)")
        if n_conflict:
            parts.append(f"{n_conflict} match(es) between two DIFFERENT existing points left alone")
        return "; ".join(parts) + ". 'use' is OFF for new rows: check them (Matches view), then 'Use selected'."

    def _det_update_info(self) -> None:
        kinds = self._feat_kinds()
        for kind, key in (("feature", "info"), ("checker", "ck_info")):
            n = kinds.count(kind)
            self._det_set_info(self._feat.get(key, "") + (f"\n{n} suggestion(s) to check in the Matches view."
                                                           if n else ("\nNo suggestions left." if self._feat.get(key)
                                                                      else "")), kind)

    def _det_discard_all(self) -> None:
        self._feat["tracks"], self._feat["kinds"] = [], []
        self._match_sel = None
        self._det_update_info()
        self._refresh_right()
        self._redraw_image()

    def _det_accept(self, idx: list) -> None:
        """Suggestions -> shared rows F0001 ... (X, Y, Z '? ? ?')."""
        tracks, kinds = self._feat["tracks"], self._feat_kinds()
        idx = sorted({i for i in idx if 0 <= i < len(tracks)})
        if not idx:
            return
        if self._sheet is not None:
            self._sheet.close_editor(commit=True)
        new = []
        for i in idx:
            t = tracks[i]
            prefix, src = SUGGESTION_ROWS.get(kinds[i], ("F", "feature"))
            r = self._new_auto_row(self._next_name(prefix), src)
            if self._cur in t:
                r["u"], r["v"] = t[self._cur]
            self.rows.append(r)
            new.append((r["id"], t))
        self._changed()
        for k in range(len(self._cams)):
            if k == self._cur:
                continue
            with self._as_camera(k):
                byid = {r["id"]: r for r in self.rows}
                for rid, t in new:
                    if k in t and rid in byid:
                        byid[rid]["u"], byid[rid]["v"] = t[k]
                self._refresh_all()
        drop = set(idx)
        self._feat["tracks"] = [t for i, t in enumerate(tracks) if i not in drop]
        self._feat["kinds"] = [k for i, k in enumerate(kinds) if i not in drop]
        self._match_sel = None
        self._det_update_info()
        self._refresh_all()
        self._push()

    def _delete_point(self, rid: int) -> None:
        """Delete a shared row in every camera."""
        self.rows = [r for r in self.rows if r["id"] != rid]
        if self._sheet is not None:
            self._sheet.select([])
        self._changed()

    def _feat_drop_camera(self, gone: int) -> None:
        """Camera `gone` was removed: renumber the suggestions."""
        out, kinds = [], []
        for t, kind in zip(self._feat["tracks"], self._feat_kinds()):
            t2 = {(k - 1 if k > gone else k): v for k, v in t.items() if k != gone}
            if len(t2) >= 2:
                out.append(t2)
                kinds.append(kind)
        self._feat["tracks"], self._feat["kinds"] = out, kinds
        self._ck_targets = {}

    # ── image overlay ──────────────────────────────────────────────────────
    def _draw_detect_overlay(self, iv) -> None:
        if self._show is not None or iv.view is None:
            return
        c, ts = iv.canvas, iv.to_screen
        box = self._cams[self._cur].get("feat_box")
        if box:
            c.create_rectangle(*ts(box[0] - 0.5, box[1] - 0.5), *ts(box[2] - 0.5, box[3] - 0.5), outline="#ff9f1a",
                               dash=(6, 4), width=2, tags="ov")
        shown = getattr(self, "_show_kind", lambda _k: True)
        for r in self.rows if shown("arucos") else ():
            if r.get("src") == "aruco" and math.isfinite(r["u"]) and math.isfinite(r["v"]):
                X, Y = ts(r["u"], r["v"])
                c.create_rectangle(X - 7, Y - 7, X + 7, Y + 7, outline=SRC_COLORS["aruco"], width=1, tags="ov")
        segs = self._segs.get(self._cur)
        if segs is not None and (self._seg_pick or shown("lines")):
            sel = set(self._seg_sel)
            for i, sg in enumerate(segs):
                on = i in sel
                c.create_line(*ts(sg[0], sg[1]), *ts(sg[2], sg[3]), fill="#ffeb3b" if on else "#ff9f1a",
                              width=4 if on else (2 if self._seg_pick else 1), tags="ov")
        if self._seg_pick:
            c.create_text(8, 28, anchor="nw", fill="#ffeb3b", font=("Arial", 9, "bold"), tags="ov",
                          text="PICK SEGMENTS: click a segment to select / unselect it (Esc = end)")
        for p in self._ck_targets.get(self._cur, []) if shown("checkers") else ():
            X, Y = ts(*p)
            c.create_line(X - 5, Y, X + 6, Y, fill=SRC_COLORS["checker"], tags="ov")
            c.create_line(X, Y - 5, X, Y + 6, fill=SRC_COLORS["checker"], tags="ov")
        for t, kind in zip(self._feat["tracks"], self._feat_kinds()):
            p = t.get(self._cur)
            if p is not None and shown("checkers" if kind == "checker" else "features"):
                X, Y = ts(*p)
                col = SRC_COLORS["suggested_checker" if kind == "checker" else "suggested"]
                c.create_oval(X - 4, Y - 4, X + 4, Y + 4, outline=col, width=2, tags="ov")

    # ── Matches view ───────────────────────────────────────────────────────
    def _build_matches_view(self, tab) -> None:
        bar = tk.Frame(tab)
        bar.pack(fill="x")
        cams = [f"{k + 1}: {c['name']}" for k, c in enumerate(self._cams)]
        self._det_ui["cam_a"] = tk.StringVar(value=cams[0])
        self._det_ui["cam_b"] = tk.StringVar(value=cams[min(1, len(cams) - 1)])
        for key, label in (("cam_a", "left"), ("cam_b", "right")):
            lbl = tk.Label(bar, text=label, font=("Arial", 8))
            lbl.pack(side="left")
            cb = ttk.Combobox(bar, textvariable=self._det_ui[key], values=cams, state="readonly", width=14)
            cb.pack(side="left", padx=(2, 6))
            cb.bind("<<ComboboxSelected>>", lambda _e, s=(0 if key == "cam_a" else 1): self._match_fit(s))
            tip = "The camera shown on this side. Lines join the same point in the two cameras."
            add_tooltip(lbl, tip)
            add_tooltip(cb, tip)
        if self.MATCH_EDIT:
            var = self._det_ui.get("show_sug") or tk.BooleanVar(value=True)
            self._det_ui["show_sug"] = var
            ch = tk.Checkbutton(bar, text="suggestions", variable=var, font=("Arial", 8), command=self._match_draw)
            ch.pack(side="left")
            add_tooltip(ch, "Show the matches not yet accepted (features yellow, checker targets orange; also needs "
                            "'features' / 'checkers').")
        row = tk.Frame(tab)
        row.pack(fill="x")
        self._pack_view_checks(tab, row, "matches", self._match_draw)
        bar2 = tk.Frame(tab)
        bar2.pack(fill="x")
        for text, cmd, tip in (("Accept (a)", self._match_accept, "Add the selected suggestion to the table."),
                               ("Reject (r)", self._match_reject,
                                "Selected suggestion: forget it. Selected table row: delete it in every camera "
                                "(asks first for ArUco and hand-made rows)."),
                               ("Accept all shown", self._match_accept_shown,
                                "Add every suggestion seen by these two cameras to the table."),
                               ("Fit both images", lambda: self._match_fit(None),
                                "Show both whole images again (undo all panning and zooming). A double-click on one "
                                "image fits only that one.")):
            if not self.MATCH_EDIT and cmd in (self._match_accept, self._match_reject, self._match_accept_shown):
                continue
            b = tk.Button(bar2, text=text, font=("Arial", 8), command=cmd)
            b.pack(side="left", padx=(0, 3))
            add_tooltip(b, tip)
        self._det_ui["match_info"] = tk.StringVar()
        lab = tk.Label(bar2, textvariable=self._det_ui["match_info"], font=("Arial", 8), fg="#555555", anchor="w")
        lab.pack(side="left", padx=6, fill="x", expand=True)
        add_tooltip(lab, "The selected point: its kind, name and positions.")
        c = tk.Canvas(tab, bg="#1b1b24", highlightthickness=0)
        c.pack(fill="both", expand=True)
        c.bind("<Configure>", lambda _e: self._match_draw())
        c.bind("<ButtonPress-1>", self._match_press)
        c.bind("<B1-Motion>", self._match_drag)
        c.bind("<ButtonRelease-1>", self._match_release)
        c.bind("<Double-Button-1>", lambda e: self._match_fit(self._match_side(e.x)))
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            c.bind(seq, self._match_wheel)
        c.bind("<Enter>", lambda _e: c.focus_set())
        for key, fn in (("a", self._match_accept), ("r", self._match_reject),
                        ("<Delete>", self._match_reject)) if self.MATCH_EDIT else ():
            c.bind(key if key.startswith("<") else f"<KeyPress-{key}>", lambda _e, f=fn: f())
        add_tooltip(c, "Two cameras side by side. Each image pans and zooms on its own: drag = pan, wheel = zoom at "
                       "the mouse, double-click = whole image ('Fit both images' for both). Lines always join the same "
                       "point in the two images (a line whose end is outside its image is hidden until it comes "
                       "back). Click a point (or near it) to select it"
                       + ("; a = accept, r / Delete = reject" if self.MATCH_EDIT else "") + ". A wrong "
                       "match usually shows as a line that does not run like its neighbours.")
        self._det_ui["match_canvas"] = c
        self._match_photos = []
        self._match_geom = None
        self._match_view = [None, None]               # per side (ox, oy, scale) on the canvas; None = fit
        self._match_drag_state = None

    # -- pan / zoom of the two images --------------------------------------
    def _match_side(self, x: float) -> int:
        c = self._det_ui.get("match_canvas")
        return 0 if c is None or x < c.winfo_width() / 2 else 1

    def _match_fit(self, side) -> None:
        """Whole image(s) again: side 0 / 1, or None = both."""
        for s in ((0, 1) if side is None else (side,)):
            self._match_view[s] = None
        self._match_draw()

    def _match_press(self, e) -> None:
        geom = self._match_geom or [None, None]
        side = self._match_side(e.x)
        self._match_drag_state = {"x": e.x, "y": e.y, "side": side, "view": geom[side], "moved": False}

    def _match_drag(self, e) -> None:
        st = self._match_drag_state
        if st is None or st["view"] is None:
            return
        dx, dy = e.x - st["x"], e.y - st["y"]
        if not st["moved"] and abs(dx) + abs(dy) <= 3:
            return
        st["moved"] = True
        ox, oy, s = st["view"]
        self._match_view[st["side"]] = (ox + dx, oy + dy, s)
        self._match_draw()

    def _match_release(self, e) -> None:
        st, self._match_drag_state = self._match_drag_state, None
        if st is not None and not st["moved"]:
            self._match_click(e)

    def _match_wheel(self, e) -> str:
        geom = self._match_geom or [None, None]
        side = self._match_side(e.x)
        if geom[side] is None:
            return "break"
        if getattr(e, "num", None) == 4 or getattr(e, "delta", 0) > 0:
            f = 1.25
        elif getattr(e, "num", None) == 5 or getattr(e, "delta", 0) < 0:
            f = 0.8
        else:
            return "break"
        ox, oy, s = geom[side]
        fit = self._match_fit_scale[side] if getattr(self, "_match_fit_scale", None) else s
        s2 = min(max(s * f, 0.5 * fit), 40.0)              # from half the whole image to 40 x
        f = s2 / s
        self._match_view[side] = (e.x - (e.x - ox) * f, e.y - (e.y - oy) * f, s2)   # the point under the mouse stays
        self._match_draw()
        return "break"

    def _match_cams(self) -> tuple:
        def idx(var):
            try:
                return int(self._det_ui[var].get().split(":")[0]) - 1
            except (ValueError, KeyError):
                return 0
        return idx("cam_a"), idx("cam_b")

    def _match_items(self) -> list:
        """[(kind, key, pa, pb)] for the shown camera pair."""
        a, b = self._match_cams()
        items = []
        sug = self._det_ui.get("show_sug")
        if sug is None or sug.get():
            for i, (t, kind) in enumerate(zip(self._feat["tracks"], self._feat_kinds())):
                if a in t and b in t and self._shows("matches", "checkers" if kind == "checker" else "features"):
                    items.append(("suggested_checker" if kind == "checker" else "suggested", i, tuple(t[a]),
                                  tuple(t[b])))
        rows_a = {r["id"]: r for r in self._cam_attr(a, "rows")}
        for r in self._cam_attr(b, "rows"):
            ra = rows_a.get(r["id"])
            src = r.get("src") or "manual"
            if ra is None or not self._row_shown(r, "matches"):
                continue
            if all(math.isfinite(x) for x in (ra["u"], ra["v"], r["u"], r["v"])):
                items.append((src, r["id"], (ra["u"], ra["v"]), (r["u"], r["v"])))
        return items

    def _match_draw(self) -> None:
        c = self._det_ui.get("match_canvas")
        if c is None:
            return
        try:
            W, H = c.winfo_width(), c.winfo_height()
        except tk.TclError:
            return
        c.delete("all")
        a, b = self._match_cams()
        if a == b or W < 50 or H < 50:
            c.create_text(W / 2, H / 2, fill="#bbbbbb", text="Choose two different cameras.")
            return
        geom, self._match_photos, self._match_fit_scale = [], [], [1.0, 1.0]
        half = W / 2.0
        for side, k in enumerate((a, b)):
            px0, px1 = side * half, (side + 1) * half                 # this image's half of the canvas
            img = self._cam_image(k)
            if img is None:
                c.create_text((px0 + px1) / 2, H / 2, fill="#bbbbbb", text=f"{self._cams[k]['name']}: no image")
                geom.append(None)
                continue
            arr = np.asarray(img)
            if arr.dtype != np.uint8:
                arr = ap.to_gray(arr)
            h, w = arr.shape[:2]
            fit = min((half - 6) / w, (H - 6) / h)
            self._match_fit_scale[side] = fit
            if self._match_view[side] is None:
                self._match_view[side] = (px0 + (half - w * fit) / 2, (H - h * fit) / 2, fit)
            ox, oy, s = self._match_view[side]
            # Only the visible part is cut and scaled, then clipped to this half
            # (a zoomed-in pixel must not spill into the other image).
            x0, y0 = max(0, int(math.floor((px0 - ox) / s))), max(0, int(math.floor(-oy / s)))
            x1, y1 = min(w, int(math.ceil((px1 - ox) / s))), min(h, int(math.ceil((H - oy) / s)))
            if x1 > x0 and y1 > y0:
                left, top = ox + x0 * s, oy + y0 * s
                pw, ph = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
                pil = Image.fromarray(np.ascontiguousarray(arr[y0:y1, x0:x1])).resize(
                    (pw, ph), Image.NEAREST if s >= 3 else Image.BILINEAR)
                cl, ct_ = int(max(0.0, px0 - left)), int(max(0.0, -top))
                cr, cb = int(max(0.0, left + pw - px1)), int(max(0.0, top + ph - H))
                if pw - cl - cr > 0 and ph - ct_ - cb > 0:
                    pil = pil.crop((cl, ct_, pw - cr, ph - cb))
                    photo = ImageTk.PhotoImage(pil)
                    self._match_photos.append(photo)
                    c.create_image(left + cl, top + ct_, image=photo, anchor="nw")
            c.create_text(px0 + 6, 6, anchor="nw", fill="#ffffff", font=("Arial", 9, "bold"),
                          text=f"{self._cams[k]['name']}   {100 * s / fit:.0f} %")
            geom.append((ox, oy, s))
        c.create_line(half, 0, half, H, fill="#888888", width=2)
        self._match_geom = geom
        if None in geom:
            return
        items = self._match_items()
        self._match_items_cache = items
        sel = self._match_sel
        for kind, key, pa, pb in items:
            col = SRC_COLORS.get(kind, "#ffffff")
            ends = [self._match_screen(side, p) for side, p in ((0, pa), (1, pb))]
            on = sel == (kind.startswith("suggested"), key)
            if ends[0] is not None and ends[1] is not None:          # a line only when both ends are shown
                c.create_line(*ends[0], *ends[1], fill=col, width=3 if on else 1)
            r = 6 if on else 3
            for e in ends:
                if e is not None:
                    c.create_oval(e[0] - r, e[1] - r, e[0] + r, e[1] + r, outline=col, width=2 if on else 1)
        self._match_extras(c, (a, b), items)
        n_sug = sum(1 for it in items if it[0].startswith("suggested"))
        if sel is None:
            self._det_ui["match_info"].set(f"{len(items)} shown" + (f" ({n_sug} suggestions)" if self.MATCH_EDIT else "")
                                           + ". Click a point to select it.")

    def _match_extras(self, c, cams, items) -> None:
        """Matches view: names, projections, '?' axes and grids of both images
        (show checkboxes of the Matches tab)."""
        from node_editor.nodes import camera_calibration_node as cc
        shows = {k: self._shows("matches", k) for k in ("names", "projections", "axes", "grids")}
        if not any(shows.values()):
            return
        ids = {key for kind, key, _pa, _pb in items if not kind.startswith("suggested")}
        rows_b = {r["id"]: r for r in self._cam_attr(cams[1], "rows")}
        gain = self._gain()

        def polyline(side, pl, **kw):
            pl = np.asarray(pl, float).reshape(-1, 2)
            scr = [self._match_screen(side, p) for p in pl]
            for p, q in zip(scr[:-1], scr[1:]):                 # pieces with both ends in this image's half
                if p is not None and q is not None:
                    c.create_line(*p, *q, **kw)
        for side, k in enumerate(cams):
            if shows["names"]:
                for kind, key, pa, pb in items:
                    e = self._match_screen(side, pb if side else pa)
                    if e is not None and key in ids and key in rows_b:
                        c.create_text(e[0] + 5, e[1] - 5, text=rows_b[key]["name"], anchor="sw",
                                      fill=SRC_COLORS.get(kind, "#ffffff"), font=("Arial", 7))
            if not (shows["projections"] or shows["axes"] or shows["grids"]):
                continue
            d = self._cam_view_data(k)
            if d is None:
                continue
            rv, tv = d["pose"]
            if shows["grids"]:
                try:
                    width = max(1, min(5, int(self._grid_width_var.get())))
                except (ValueError, tk.TclError):
                    width = 1
                for g in self._grids:
                    if not g["on"] or g["frame"] != "points":
                        continue
                    try:
                        lines = self._grid_lines(g, (rv, tv), d["K"], d["D"], d["size"])
                    except ValueError:
                        continue
                    for pl in lines:
                        for run in cc.visible_runs(pl, d["size"]):
                            polyline(side, run, fill=cc.GRID_COLORS.get(g["color"], "#00e5ff"), width=width)
            for kind, key, pa, pb in items:
                if key not in ids:
                    continue
                if shows["projections"] and key in d["proj"]:
                    p, q = np.asarray(pb if side else pa, float), d["proj"][key]
                    e0, e1 = self._match_screen(side, p), self._match_screen(side, p + (q - p) * gain)
                    if e0 is not None and e1 is not None:
                        c.create_line(*e0, *e1, fill=cc.PROJ_COLOR, width=2)
                    e = self._match_screen(side, q)
                    if e is not None:
                        c.create_oval(e[0] - 4, e[1] - 4, e[0] + 4, e[1] + 4, outline=cc.PROJ_COLOR, width=1.5)
                if shows["axes"] and key in d["obj"] and d["obj"][key][1] is not None:
                    o, ax = d["obj"][key][:2]
                    if np.all(np.isfinite(o)):
                        objs = [v[0] for v in d["obj"].values() if np.all(np.isfinite(v[0]))]
                        px = cc.project_in_front(cc.axis_segment(o, ax, objs), rv, tv, d["K"], d["D"])
                        if px is not None:
                            polyline(side, px, fill=cc.KIND_COLORS["unknown"], width=1, dash=(3, 4))

    def _match_screen(self, side: int, p):
        """Canvas position of image point p on `side`, or None when it is
        outside that image's half of the canvas."""
        g = (self._match_geom or [None, None])[side]
        c = self._det_ui.get("match_canvas")
        if g is None or c is None:
            return None
        x, y = g[0] + (p[0] + 0.5) * g[2], g[1] + (p[1] + 0.5) * g[2]
        half = c.winfo_width() / 2.0
        if not (side * half <= x < (side + 1) * half and 0 <= y < c.winfo_height()):
            return None
        return x, y

    def _match_click(self, e) -> None:
        geom = self._match_geom
        if not geom or None in geom:
            return
        best, best_d = None, 12.0
        for kind, key, pa, pb in getattr(self, "_match_items_cache", []):
            for side, p in ((0, pa), (1, pb)):
                q = self._match_screen(side, p)
                if q is None:
                    continue
                d = math.hypot(q[0] - e.x, q[1] - e.y)
                if d < best_d:
                    best, best_d = (kind, key, pa, pb), d
        if best is None:
            self._match_sel = None
        else:
            kind, key, pa, pb = best
            self._match_sel = (kind.startswith("suggested"), key)
            name = ("suggested checker target" if kind == "suggested_checker" else "suggested feature"
                    if kind == "suggested" else next(
                (r["name"] for r in self.rows if r["id"] == key), "?"))
            self._det_ui["match_info"].set(f"{kind}: {name}   left ({pa[0]:.1f}, {pa[1]:.1f})   right "
                                           f"({pb[0]:.1f}, {pb[1]:.1f})")
        self._match_draw()

    def _match_accept(self) -> None:
        sel = self._match_sel
        if sel is not None and sel[0]:
            self._det_accept([sel[1]])
            self._match_draw()

    def _match_accept_shown(self) -> None:
        a, b = self._match_cams()
        self._det_accept([i for i, t in enumerate(self._feat["tracks"]) if a in t and b in t])
        self._match_draw()

    def _match_reject(self) -> None:
        sel = self._match_sel
        if sel is None:
            return
        if sel[0]:
            kinds = self._feat_kinds()
            del self._feat["tracks"][sel[1]]
            del kinds[sel[1]]
            self._det_update_info()
        else:
            r = next((r for r in self.rows if r["id"] == sel[1]), None)
            if r is None:
                return
            if r.get("src") != "feature" and not messagebox.askyesno(
                    "Reject", f"Delete row {r['name']} in every camera?", parent=self._dlg_parent()):
                return
            self._delete_point(sel[1])
        self._match_sel = None
        self._match_draw()
        self._redraw_image()

    # ── project ─────────────────────────────────────────────────────────────
    def _det_params(self) -> dict:
        return {"cfg": dict(self._det_cfg),
                "tracks": [{str(k): v for k, v in t.items()} for t in self._feat["tracks"]],
                "kinds": list(self._feat_kinds()), "ck_info": self._feat.get("ck_info", ""),
                "info": self._feat.get("info", "")}

    def _det_load(self, d) -> None:
        self._det_init()
        if not isinstance(d, dict):
            return
        for k, v in (d.get("cfg") or {}).items():
            if k in self._det_cfg:
                self._det_cfg[k] = str(v)
        try:
            self._feat = {"tracks": [{int(k): [float(x) for x in v] for k, v in t.items()}
                                     for t in d.get("tracks", [])], "info": str(d.get("info", "")),
                          "kinds": [str(k) for k in d.get("kinds", [])], "ck_info": str(d.get("ck_info", ""))}
            self._feat_kinds()
        except (TypeError, ValueError, AttributeError):
            self._feat = {"tracks": [], "kinds": [], "info": "", "ck_info": ""}
