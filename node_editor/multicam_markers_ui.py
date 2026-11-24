# node_editor/multicam_markers_ui.py
"""
Markers tab of the Multi-Camera Sync node (a mixin of MultiCamSyncNode):
SYNC MARKERS -- small image regions on a sync signal every camera sees (a
flashing lamp, a seven-segment clock) -- turned into one time series per
region, with change events, shown together on the common timeline to CHECK
the synchronization. The maths is in node_editor/marker_engine.py.

Data
  camera["markers"]  list of regions of that camera:
      {"group": name shared by the cameras (the same physical marker),
       "box": [u0, v0, u1, v1] (image px, on frame "ref"),
       "measure": change | brightness | change_rel, "edges": both | rise | fall,
       "track": follow the anchor, "anchor": [u0, v0, u1, v1] or None,
       "ref": 0-based frame the boxes were drawn on}
  settings["markers"] blur, k_sigma, min_gap, search, tol (strings)
  self._mk_results   c -> {"key", "values" (n, R), "shift" (n, R, 2), "corr" (n, R)}
                     a result is current while its key (files + regions +
                     blur + search) matches; group / edges / event settings
                     only change the events, computed on the fly.
Output pins (always the current results):
  marker_signals  list, one (n_frames, n_regions) array per camera (None = none)
  marker_events   (N, 5): camera, group, region, frame (0-based), common time
                  (s; from the APPLIED timestamps, NaN before Apply)
  marker_names    text: the group names (group index order) and every
                  camera's regions (region index order)
"""

from __future__ import annotations

import json
import math
import tkinter as tk
from tkinter import ttk

import numpy as np

from node_editor import marker_engine as me
from node_editor.tooltip import add_tooltip

MK_COLOR = "#00e676"          # region border in the image
MK_SEL_COLOR = "#ffeb3b"      # selected region
MK_ANCHOR_COLOR = "#40c4ff"   # anchor border (dashed)
MK_EVENT_COLOR = "#d00000"
MK_REF_LINE = "#9e9e9e"
MAX_REF_LINES = 3000          # reference event lines drawn at most (per group)

MK_DEFAULTS = {"blur": "1", "k_sigma": "6", "min_gap": "3", "search": "40", "tol": ""}

MK_TIPS = {
    "mk_blur": (
        "Gaussian blur (sigma, px) of each region before its signal is computed: smooths image noise and "
        "video compression blocks.\n"
        "Recommended: 1 (0.5 .. 2).\n"
        "Too small (0): noise and compression artifacts raise the baseline -- weak changes are lost in it.\n"
        "Too large: fine changes (a thin digit segment) are smeared out and give a weaker peak."),
    "mk_k_sigma": (
        "A frame is a change EVENT when its change is more than this many robust sigmas above the "
        "region's baseline (median + k x 1.4826 x MAD).\n"
        "Recommended: 6 (4 .. 10).\n"
        "Too small: noise, compression and small light changes become false events.\n"
        "Too large: weak real changes (a dim flash, a partly covered digit) are missed."),
    "mk_min_gap": (
        "Frames above the threshold closer than this many frames form ONE event (at the largest change).\n"
        "Recommended: 3 for video; 1 .. 2 for slow photo series. Keep it below the frames between two real "
        "changes (e.g. between a flash going on and going off).\n"
        "Too small: one change spread over 2 .. 3 frames (motion blur, a slow lamp) counts several times.\n"
        "Too large: two real changes close together (on, then off) merge into one event."),
    "mk_search": (
        "Only for regions that follow an anchor: the anchor is looked for within +- this many px of where "
        "it was in the previous frame.\n"
        "Recommended: about 2 x the largest motion of the marker BETWEEN TWO CONSECUTIVE frames, e.g. "
        "20 .. 60 px.\n"
        "Too small: in fast motion the anchor leaves the search window -- the region stops following.\n"
        "Too large: slower, and the anchor may lock onto a similar-looking spot."),
    "mk_tol": (
        "Check: an event of a camera is paired with the reference camera's event of the same group only "
        "when they are at most this many seconds apart on the common timeline. Empty = automatic (half the "
        "median spacing of the reference camera's events).\n"
        "Recommended: empty; or about half the time between two flashes / clock changes.\n"
        "Too small: right pairs are refused when the sync is off a little -- the check looks better than "
        "it is (fewer pairs).\n"
        "Too large: an event can be paired with the neighbouring flash / change (a whole period off)."),
}


class MarkersMixin:
    """Markers tab, image overlay, Markers plot and output pins."""

    # ── data ────────────────────────────────────────────────────────────────
    def _mk_settings(self) -> dict:
        s = self._settings.setdefault("markers", dict(MK_DEFAULTS))
        for k, v in MK_DEFAULTS.items():
            s.setdefault(k, v)
        return s

    def _mk_float(self, key: str, default: float) -> float:
        try:
            return float(self._mk_settings().get(key, "") or default)
        except (TypeError, ValueError):
            return default

    def _mk_regions(self, c: int) -> list:
        if not 0 <= c < len(self._cams):
            return []
        return self._cams[c].setdefault("markers", [])

    def _mk_key(self, c: int) -> str:
        """What a camera's signals depend on: files, region geometry, measure,
        blur and search (not the group names, edges or event settings)."""
        regs = [{k: rg.get(k) for k in ("box", "measure", "track", "anchor", "ref")} for rg in self._mk_regions(c)]
        return json.dumps({"files": [self._relative(p) for p in self._paths(c)], "regions": regs,
                           "blur": self._mk_settings()["blur"], "search": self._mk_settings()["search"]},
                          sort_keys=True)

    def _mk_result(self, c: int):
        """The camera's computed signals when they are current, else None."""
        res = getattr(self, "_mk_results", {}).get(c)
        return res if res is not None and res.get("key") == self._mk_key(c) else None

    def _mk_groups(self) -> list:
        """Group names in order of first appearance (camera, then region order)."""
        out = []
        for c in range(len(self._cams)):
            for rg in self._mk_regions(c):
                if rg.get("group") and rg["group"] not in out:
                    out.append(rg["group"])
        return out

    def _mk_events(self, c: int, r: int) -> tuple:
        """(frames, strength, threshold) of region r of camera c (current result)."""
        res = self._mk_result(c)
        regs = self._mk_regions(c)
        if res is None or r >= res["values"].shape[1] or r >= len(regs):
            return np.zeros(0, np.int64), np.zeros(0), math.nan
        rg = regs[r]
        return me.detect_events(res["values"][:, r], rg.get("measure", "change"),
                                self._mk_float("k_sigma", 6.0), int(self._mk_float("min_gap", 3.0)),
                                rg.get("edges", "both"))

    def _mk_times(self, c: int, n: int, mode: str):
        """Times of camera c's frames 0..n-1 in an x-axis mode, or None
        (not available: e.g. common time of a camera without coarse sync)."""
        from node_editor.nodes.multicam_sync_node import X_MODES
        k = np.arange(n, dtype=np.float64)
        if mode == X_MODES[0]:
            return k + 1.0
        t = None
        if c in self._eng_cams:
            e = self._eng_cams.index(c)
            if mode == X_MODES[1]:
                t = self._series[e].prior_times()
            elif self._coarse is not None:
                t = self._coarse.cams[e].t_all if mode == X_MODES[2] else self._final_times(e)
        elif mode == X_MODES[1]:
            if c in self._priors and len(self._priors[c]) >= n:
                t = self._priors[c]
            elif self._interval(c) is not None:
                t = k * self._interval(c)
        if t is None:
            return None
        out = np.full(n, np.nan)
        m = min(n, len(t))
        out[:m] = np.asarray(t, np.float64)[:m]
        return out

    # ── tab ─────────────────────────────────────────────────────────────────
    def _build_markers_tab(self, f: tk.Frame) -> None:
        self._mk_sel = None
        s = self._section(f, "Regions of the selected camera",
                          "Sync markers: small regions on a signal every camera sees -- a flashing lamp, a clock. "
                          "Each region gives one time series (Markers plot); regions with the same GROUP name in "
                          "different cameras are the same physical marker and are compared on the common timeline.")
        cols = (("group", "group", 80), ("measure", "measure", 80), ("edges", "edges", 50), ("follow", "follows", 60),
                ("box", "box (px)", 140))
        tree = ttk.Treeview(s, columns=[c for c, _t, _w in cols], show="headings", height=5, selectmode="browse")
        for c, t, w in cols:
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="w")
        tree.pack(fill="x")
        tree.bind("<<TreeviewSelect>>", lambda _e: self._mk_on_select())
        add_tooltip(tree, "The selected camera's marker regions: group name, what is measured, which brightness "
                          "edges count as events, whether the region follows an anchor, and its box (left top right "
                          "bottom). Select a row to edit it below; it is drawn yellow in the image.",
                    name=f"{self.NODE_TYPE}__markers_tree")
        self._trees["markers"] = tree
        row = tk.Frame(s)
        row.pack(fill="x")
        self._button(row, "Draw region", lambda: self._mk_set_mode("mk_region"),
                     "Then drag a rectangle in the image (Image / mesh view) around the marker: the lamp, or the "
                     "clock digits that change. Right / middle drag pans, Esc ends.")
        self._button(row, "Draw anchor", lambda: self._mk_set_mode("mk_anchor"),
                     "For a marker that MOVES in the image: drag a rectangle around a textured patch next to it "
                     "whose look never changes (lamp housing, clock frame, a bolt). The selected region then "
                     "follows that anchor. The marker itself cannot be followed: its look changes on purpose.")
        self._button(row, "Remove", self._mk_remove, "Remove the selected region.")
        ed = self._section(f, "Selected region", "Settings of the region selected in the list above.")
        self._entry(ed, "mk_group", "Group:", "Name of the physical marker, the same in every camera that sees it "
                                              "(e.g. 'flash', 'clock'). Regions of one group are compared with "
                                              "each other on the common timeline.", on_change=self._mk_edit)
        r = self._row(ed, "Measure:")
        self._vars["mk_measure"] = tk.StringVar(master=f, value=me.MEASURES["change"])
        cb = ttk.Combobox(r, textvariable=self._vars["mk_measure"], values=list(me.MEASURES.values()),
                          state="readonly", width=28)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._mk_edit())
        add_tooltip(cb, "change: mean |difference to the previous frame| -- a peak whenever the region changes "
                        "(flash on or off, a digit changes).\nbrightness: mean grey level -- shows on / off of a lamp; "
                        "events at its rises / falls.\nchange / whole-frame change: cancels changes of the whole "
                        "image (auto exposure, room light), but also a flash that lights the whole scene.\n"
                        "Recommended: change for clocks; brightness for a lamp.",
                    name=f"{self.NODE_TYPE}__mk_measure_combo")
        r = self._row(ed, "Edges:")
        self._vars["mk_edges"] = tk.StringVar(master=f, value=me.EDGES["both"])
        cb = ttk.Combobox(r, textvariable=self._vars["mk_edges"], values=list(me.EDGES.values()), state="readonly",
                          width=28)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._mk_edit())
        add_tooltip(cb, "Brightness only: which changes count as events -- the lamp going on (rise), off (fall), "
                        "or both.\nRecommended: rise only for a flashing lamp (its onset is the sharpest); both "
                        "for other markers.", name=f"{self.NODE_TYPE}__mk_edges_combo")
        self._vars["mk_track"] = tk.BooleanVar(master=f, value=False)
        ch = tk.Checkbutton(ed, text="Follow the anchor (the marker moves in the image)", variable=self._vars["mk_track"],
                            command=self._mk_edit, font=("Arial", 9))
        ch.pack(anchor="w")
        add_tooltip(ch, "On: the region moves with its anchor ('Draw anchor'), found in every frame by template "
                        "matching -- for a lamp or clock on the shake table or held by hand.\nOff: the region stays "
                        "at the same image position (camera and marker fixed).\nRecommended: off whenever the "
                        "marker does not move in the image (faster, nothing can be lost).")
        fr = self._section(f, "Frame", "The frame shown in the Image / mesh view (the same as in the Tracking tab).")
        r = self._row(fr, "Frame:")
        e = tk.Entry(r, textvariable=self._vars["img_frame"], width=8)
        e.pack(side="left")
        e.bind("<Return>", lambda _e: self._mk_show_image())
        add_tooltip(e, "Frame (1-based) shown in the Image / mesh view; Enter = show it. Regions and anchors are "
                       "drawn on this frame.", name=f"{self.NODE_TYPE}__mk_frame_entry")
        self._button(r, "◀", lambda: self._mk_step(-1), "Previous frame.")
        self._button(r, "▶", lambda: self._mk_step(1), "Next frame.")
        self._button(r, "Show", self._mk_show_image, "Show this frame in the Image / mesh view.")
        st = self._section(f, "Signals and events", "How the region signals and their change events are computed "
                                                    "(the same for every camera).")
        sv = self._mk_settings()
        for key, label in (("blur", "Blur (px):"), ("k_sigma", "Event threshold:"), ("min_gap", "Event gap (frames):"),
                           ("search", "Anchor search (px):"), ("tol", "Check pairs within (s):")):
            self._entry(st, "mk_" + key, label, MK_TIPS["mk_" + key], width=10,
                        on_change=lambda k=key: self._mk_setting(k))
            self._vars["mk_" + key].set(str(sv.get(key, "")))
        run = self._section(f, "Compute", "Read every frame of the cameras once, in order, and compute the signal of "
                                          "every region. Only the region values are kept (little memory, any "
                                          "length of recording).")
        row = tk.Frame(run)
        row.pack(fill="x")
        self._button(row, "Compute this camera", lambda: self._mk_compute([self._cur_cam()]),
                     "Compute the signals of the selected camera's regions.")
        self._button(row, "Compute all", lambda: self._mk_compute(list(range(len(self._cams)))),
                     "Compute the signals of every camera that has regions and whose signals are missing or out of "
                     "date.")
        self._info(run, "mk_status", "Per camera: regions, frames computed, events found, or why not computed.")
        chk = self._section(f, "Check on the common timeline",
                            "Every event of a camera is paired with the nearest event of the same group of the "
                            "REFERENCE camera (the time-zero camera, else the first one with that group). The "
                            "differences are the sync errors at those moments. An event in frame k means the "
                            "change happened between frames k-1 and k, so each event time is uncertain by up to one "
                            "frame interval: differences up to about one interval are expected.")
        self._info(chk, "mk_check", "Sync check per group: events of every camera paired with the reference camera's; "
                                    "mean / RMS / largest time difference in seconds and in frame intervals. Uses "
                                    "the final common time (coarse + fine) of the preview.", mono=True)
        self._mk_refresh_list()

    # ── region list / editing ───────────────────────────────────────────────
    def _mk_refresh_list(self) -> None:
        tree = self._trees.get("markers")
        if tree is None:
            return
        tree.delete(*tree.get_children())
        regs = self._mk_regions(self._cur_cam()) if self._cams else []
        for i, rg in enumerate(regs):
            box = " ".join(f"{v:.0f}" for v in rg.get("box", []))
            follow = "anchor" if rg.get("track") and rg.get("anchor") else ("(no anchor)" if rg.get("track") else "-")
            tree.insert("", "end", iid=str(i), values=(rg.get("group", ""), rg.get("measure", "change"),
                                                       rg.get("edges", "both") if rg.get("measure") == "brightness"
                                                       else "", follow, box))
        if self._mk_sel is None or self._mk_sel >= len(regs):
            self._mk_sel = 0 if regs else None             # the first region is selected by default
        if self._mk_sel is not None:
            tree.selection_set(str(self._mk_sel))
        self._mk_load_fields()

    def _mk_on_select(self) -> None:
        tree = self._trees.get("markers")
        sel = tree.selection() if tree is not None else ()
        new = int(sel[0]) if sel else None
        if new != self._mk_sel:
            self._mk_sel = new
            self._mk_load_fields()
            self._redraw_image(reload=False)

    def _mk_load_fields(self) -> None:
        regs = self._mk_regions(self._cur_cam()) if self._cams else []
        rg = regs[self._mk_sel] if self._mk_sel is not None and self._mk_sel < len(regs) else None
        old = self._loading_ui
        self._loading_ui = True
        try:
            self._vars["mk_group"].set(rg.get("group", "") if rg else "")
            self._vars["mk_measure"].set(me.MEASURES.get(rg.get("measure", "change"), me.MEASURES["change"]) if rg
                                         else me.MEASURES["change"])
            self._vars["mk_edges"].set(me.EDGES.get(rg.get("edges", "both"), me.EDGES["both"]) if rg
                                       else me.EDGES["both"])
            self._vars["mk_track"].set(bool(rg.get("track")) if rg else False)
        finally:
            self._loading_ui = old

    def _mk_edit(self) -> None:
        if self._loading_ui or self._mk_sel is None:
            return
        regs = self._mk_regions(self._cur_cam())
        if self._mk_sel >= len(regs):
            return
        rg = regs[self._mk_sel]
        rg["group"] = self._vars["mk_group"].get().strip() or rg.get("group", "")
        inv_m = {v: k for k, v in me.MEASURES.items()}
        inv_e = {v: k for k, v in me.EDGES.items()}
        rg["measure"] = inv_m.get(self._vars["mk_measure"].get(), "change")
        rg["edges"] = inv_e.get(self._vars["mk_edges"].get(), "both")
        rg["track"] = bool(self._vars["mk_track"].get())
        tree = self._trees.get("markers")
        sel = self._mk_sel
        self._mk_refresh_list()
        if tree is not None and sel is not None:
            tree.selection_set(str(sel))
        self._mk_changed()

    def _mk_setting(self, key: str) -> None:
        if self._loading_ui:
            return
        self._mk_settings()[key] = self._vars["mk_" + key].get().strip()
        self._mk_changed()

    def _mk_changed(self) -> None:
        """Regions or settings changed: update the drawings and the pins."""
        self._redraw_image(reload=False)
        self._mk_redraw()
        if self._request_downstream is not None:
            self._request_downstream(self.node_id)

    def _mk_remove(self) -> None:
        regs = self._mk_regions(self._cur_cam())
        if self._mk_sel is None or self._mk_sel >= len(regs):
            self._warn("Select a region in the list first.")
            return
        del regs[self._mk_sel]
        self._mk_sel = None
        self._mk_refresh_list()
        self._mk_changed()

    def _mk_unique_group(self) -> str:
        used = {rg.get("group") for rg in self._mk_regions(self._cur_cam())}
        for g in self._mk_groups():                    # a group the camera does not have yet comes first
            if g not in used:
                return g
        k = 1
        while f"M{k}" in used or f"M{k}" in self._mk_groups():
            k += 1
        return f"M{k}"

    # ── image ───────────────────────────────────────────────────────────────
    def _mk_frame(self) -> int:
        try:
            return max(0, int(self._vars["img_frame"].get()) - 1)
        except (ValueError, KeyError, tk.TclError):
            return 0

    def _mk_show_image(self) -> None:
        if self._views is not None:
            self._views.select(self._view_frames["image"])
        self._redraw_image()

    def _mk_step(self, d: int) -> None:
        n = self._n_frames(self._cur_cam()) if self._cams else 0
        k = min(max(0, self._mk_frame() + d), max(0, n - 1))
        self._vars["img_frame"].set(str(k + 1))
        self._mk_show_image()

    def _mk_set_mode(self, mode: str) -> None:
        if not self._cams:
            self._warn("Add a camera first (Cameras tab).")
            return
        if mode == "mk_anchor" and self._mk_sel is None:
            self._warn("Select the region the anchor belongs to first (list above).")
            return
        self._set_tlbr_mode(False)
        self._img_mode = mode
        if self._views is not None:
            self._views.select(self._view_frames["image"])
        if self._img_canvas is not None:
            self._img_canvas.configure(cursor="crosshair")
        self._redraw_image(reload=False)

    def _mk_press(self, ev) -> None:
        p0 = self._img_point(ev)
        if p0 is not None:
            self._drag = {"kind": "mkrect", "fixed": p0, "item": None}

    def _mk_finish_rect(self, d: dict, p1) -> None:
        (x0, y0), (x1, y1) = d["fixed"], p1
        mode = self._img_mode
        self._img_mode = "pan"
        if self._img_canvas is not None:
            self._img_canvas.configure(cursor="")
        if abs(x1 - x0) < 3 or abs(y1 - y0) < 3:
            self._redraw_image(reload=False)
            return
        box = [round(min(x0, x1), 1), round(min(y0, y1), 1), round(max(x0, x1), 1), round(max(y0, y1), 1)]
        regs = self._mk_regions(self._cur_cam())
        k = self._mk_frame()
        if mode == "mk_anchor" and self._mk_sel is not None and self._mk_sel < len(regs):
            rg = regs[self._mk_sel]
            rg["anchor"], rg["track"], rg["ref"] = box, True, k
        else:
            regs.append({"group": self._mk_unique_group(), "box": box, "measure": "change", "edges": "both",
                         "track": False, "anchor": None, "ref": k})
            self._mk_sel = len(regs) - 1
        self._mk_refresh_list()
        self._mk_changed()

    def _draw_marker_overlay(self, c: int, k: int) -> None:
        cv = self._img_canvas
        if cv is None or self._img_geom is None:
            return
        ox, oy, s = self._img_geom
        res = self._mk_result(c)
        for i, rg in enumerate(self._mk_regions(c)):
            du = dv = 0.0
            if res is not None and rg.get("track") and k < res["shift"].shape[0] and i < res["shift"].shape[1]:
                du, dv = res["shift"][k, i]
            u0, v0, u1, v1 = rg["box"]
            sel = i == self._mk_sel and c == self._cur_cam()
            col = MK_SEL_COLOR if sel else MK_COLOR
            cv.create_rectangle(ox + (u0 + du) * s, oy + (v0 + dv) * s, ox + (u1 + du) * s, oy + (v1 + dv) * s,
                                outline=col, width=3 if sel else 2, tags="mk")
            cv.create_text(ox + (u0 + du) * s + 2, oy + (v0 + dv) * s - 2, anchor="sw", text=rg.get("group", ""),
                           fill=col, font=("Arial", 9, "bold"), tags="mk")
            if rg.get("anchor") and rg.get("track"):
                a0, b0, a1, b1 = rg["anchor"]
                cv.create_rectangle(ox + (a0 + du) * s, oy + (b0 + dv) * s, ox + (a1 + du) * s, oy + (b1 + dv) * s,
                                    outline=MK_ANCHOR_COLOR, dash=(4, 3), width=2, tags="mk")

    # ── computing ───────────────────────────────────────────────────────────
    def _mk_engine_regions(self, c: int) -> list:
        """Engine regions of camera c; anchor templates are cut from the frame
        they were drawn on (read here, in the Tk thread). ValueError if one
        cannot be read."""
        src = self._source(c)
        out, frames = [], {}
        for rg in self._mk_regions(c):
            anchor, tmpl = None, None
            if rg.get("track") and rg.get("anchor"):
                k = int(rg.get("ref", 0))
                if k not in frames:
                    frames[k] = src.read_rgb(k) if src is not None else None
                tmpl = me.cut_template(frames[k], rg["anchor"])
                if tmpl is None:
                    raise ValueError(f"{self._cam_name(c)}, region {rg.get('group')}: the anchor's frame {k + 1} "
                                     f"cannot be read, or the anchor is too small")
                anchor = tuple(rg["anchor"])
            out.append(me.MarkerRegion(box=tuple(rg["box"]), measure=rg.get("measure", "change"), anchor=anchor,
                                       template=tmpl))
        return out

    def _mk_compute(self, cams: list) -> None:
        cams = [c for c in cams if self._mk_regions(c)]
        if len(cams) > 1:
            cams = [c for c in cams if self._mk_result(c) is None] or cams
        if not cams:
            self._warn("No marker regions: 'Draw region' and drag a rectangle in the image first.")
            return
        jobs = []
        try:
            for c in cams:
                paths = self._paths(c)
                if not paths:
                    raise ValueError(f"{self._cam_name(c)} has no files.")
                jobs.append((c, self._kind(paths), paths, self._mk_engine_regions(c), self._n_frames(c),
                             self._mk_key(c)))
        except ValueError as exc:
            self._warn(str(exc))
            return
        blur, search = self._mk_float("blur", 1.0), self._mk_float("search", 40.0)
        names = {c: self._cam_name(c) for c in cams}

        def work(task):
            total = sum(max(1, j[4]) for j in jobs)
            done, out = 0, {}
            for c, kind, paths, regions, n_hint, key in jobs:
                def prog(d, n, base=done, name=names[c]):
                    task.progress(base + d, max(total, base + n), f"{name}: frame {d} of {n}")
                sig = me.compute_signals(kind, paths, regions, blur=blur, search=search, n_hint=n_hint,
                                         progress=prog, cancelled=task.cancelled)
                done += max(n_hint, sig.n_frames)
                out[c] = {"key": key, "values": sig.values, "shift": sig.shift, "corr": sig.corr,
                          "unreadable": len(sig.unreadable)}
            return out

        def done_cb(out):
            self._mk_results.update(out)
            self._mk_changed()
        self._run_task("Marker signals", work, done_cb, error_title="Marker signals failed")

    # ── views ───────────────────────────────────────────────────────────────
    def _mk_build_view(self, nb) -> None:
        from node_editor.nodes.multicam_sync_node import X_MODES
        fr = tk.Frame(nb, bg="#ffffff")
        nb.add(fr, text="Markers plot")
        self._view_frames["markers"] = fr
        bar = tk.Frame(fr, bg="#ffffff")
        bar.pack(fill="x")
        tk.Label(bar, text="x axis:", bg="#ffffff", font=("Arial", 9)).pack(side="left")
        self._vars["mk_x_mode"] = tk.StringVar(master=fr, value=X_MODES[3])
        cb = ttk.Combobox(bar, textvariable=self._vars["mk_x_mode"], values=list(X_MODES), state="readonly", width=22)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._mk_redraw_plot())
        add_tooltip(cb, "Frame index or camera time: every camera on its own axis. Common time: all cameras on the "
                        "common timeline (after coarse sync, or including fine sync) -- events of the same group "
                        "should then line up with the grey dashed lines (the reference camera's events).",
                    name=f"{self.NODE_TYPE}__mk_x_mode_combo")
        glab = tk.Label(bar, text="group:", bg="#ffffff", font=("Arial", 9))
        glab.pack(side="left", padx=(6, 0))
        self._vars["mk_group_view"] = tk.StringVar(master=fr, value="all groups")
        cb = ttk.Combobox(bar, textvariable=self._vars["mk_group_view"], values=["all groups"], state="readonly",
                          width=14)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._mk_redraw_plot())
        tip = "Show the regions of one group only (one row per camera), or all of them."
        add_tooltip(cb, tip, name=f"{self.NODE_TYPE}__mk_group_combo")
        add_tooltip(glab, tip, name=f"{self.NODE_TYPE}__mk_group_label")
        self._mk_group_combo = cb
        lab = tk.Label(bar, text="click = show frame, drag = pan, wheel = zoom",
                       bg="#ffffff", fg="#666666", font=("Arial", 8))
        lab.pack(side="right")
        add_tooltip(lab, "Mouse in the plot: click = show that camera's frame in the Image / mesh view, drag = pan "
                         "(all rows together), wheel = zoom (Ctrl: only x, Shift: only y), double-click = whole "
                         "recording. Red triangles = events; grey dashed lines = the reference camera's events of "
                         "the group; dotted line = event threshold.")
        self._make_figure("markers", fr)
        self._nav["markers"]["link_x"] = True

    def _mk_rows(self) -> list:
        g = self._vars["mk_group_view"].get() if "mk_group_view" in self._vars else "all groups"
        return [(c, r, rg) for c in range(len(self._cams)) for r, rg in enumerate(self._mk_regions(c))
                if g == "all groups" or rg.get("group") == g]

    def _mk_ref_cam(self, group: str):
        cams = [c for c in range(len(self._cams)) if any(rg.get("group") == group for rg in self._mk_regions(c))]
        if not cams:
            return None
        z = int(self._settings.get("zero_cam", 0))
        return z if z in cams else cams[0]

    def _mk_group_events(self, group: str, mode: str) -> dict:
        """c -> (event frames, their times in mode) of the group's region in
        camera c (first region of that group), current results only."""
        out = {}
        for c in range(len(self._cams)):
            res = self._mk_result(c)
            r = next((i for i, rg in enumerate(self._mk_regions(c)) if rg.get("group") == group), None)
            if res is None or r is None:
                continue
            frames, _s, _t = self._mk_events(c, r)
            t = self._mk_times(c, res["values"].shape[0], mode)
            out[c] = (frames, None if t is None else t[frames])
        return out

    def _mk_redraw(self) -> None:
        self._mk_update_status()
        self._mk_update_check()
        self._mk_redraw_plot()

    def _mk_redraw_plot(self) -> None:
        if "markers" not in self._mpl:
            return
        from node_editor.nodes.multicam_sync_node import CAM_COLORS, X_MODES
        combo = getattr(self, "_mk_group_combo", None)
        if combo is not None:
            try:
                combo.configure(values=["all groups"] + self._mk_groups())
            except tk.TclError:
                pass
        self._fit_figure("markers")
        fig, mpl = self._mpl["markers"]
        mode = self._vars["mk_x_mode"].get()
        fig.clf()
        rows = self._mk_rows()
        if not rows:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "No marker regions yet.\nMarkers tab: 'Draw region', drag a rectangle in the image,\n"
                    "then 'Compute all'.", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            mpl.draw_idle()
            return
        common = mode in X_MODES[2:]
        ref_lines = {}
        if common:
            for g in {rg.get("group") for _c, _r, rg in rows}:
                rc = self._mk_ref_cam(g)
                ev = self._mk_group_events(g, mode).get(rc)
                if ev is not None and ev[1] is not None:
                    ref_lines[g] = (rc, ev[1][np.isfinite(ev[1])][:MAX_REF_LINES])
        axes = fig.subplots(len(rows), 1, sharex=True, squeeze=False)[:, 0]
        for ax, (c, r, rg) in zip(axes, rows):
            ax._cam, ax._mk_row = c, (c, r)
            ax.set_ylabel(f"{self._cam_name(c)}\n{rg.get('group', '')}", fontsize=7, rotation=0, ha="right",
                          va="center")
            ax.tick_params(labelsize=7)
            res = self._mk_result(c)
            if res is None or r >= res["values"].shape[1]:
                ax.text(0.5, 0.5, "not computed (or out of date): Markers tab > Compute", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="#777777")
                continue
            v = res["values"][:, r]
            x = self._mk_times(c, len(v), mode)
            if x is None:
                ax.text(0.5, 0.5, "no common time for this camera yet (it needs a tracking result and the coarse "
                                  "sync), or no interval", ha="center", va="center", transform=ax.transAxes,
                        fontsize=8, color="#777777")
                continue
            g = rg.get("group")
            if g in ref_lines and ref_lines[g][0] != c:
                for t in ref_lines[g][1]:
                    ax.axvline(t, color=MK_REF_LINE, lw=0.6, ls="--", zorder=1)
            ax.plot(x, v, lw=0.8, color=CAM_COLORS[c % len(CAM_COLORS)], zorder=2)
            frames, _st, thr = self._mk_events(c, r)
            if rg.get("measure") != "brightness" and np.isfinite(thr):
                ax.axhline(thr, color=MK_EVENT_COLOR, lw=0.6, ls=":", zorder=1)
            if len(frames):
                ax.plot(x[frames], v[frames], "v", color=MK_EVENT_COLOR, ms=4, zorder=3)
        axes[-1].set_xlabel(mode, fontsize=8)
        fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.08, hspace=0.12)
        self._remember_extent("markers")
        mpl.draw_idle()

    def _mk_select_at(self, ax, xval: float) -> None:
        cr = getattr(ax, "_mk_row", None)
        if cr is None:
            return
        c, r = cr
        res = self._mk_result(c)
        if res is None:
            return
        x = self._mk_times(c, res["values"].shape[0], self._vars["mk_x_mode"].get())
        if x is None or not np.any(np.isfinite(x)):
            return
        k = int(np.nanargmin(np.abs(x - xval)))
        if c != self._cur_cam():
            self._on_camera_selected(c)
        self._vars["img_frame"].set(str(k + 1))
        self._img_cache = None
        self._set_info("mk_status", self._mk_status_text() + f"\nselected: {self._cam_name(c)}, frame {k + 1}, "
                                                             f"value {res['values'][k, r]:.4g}")
        self._redraw_image()

    def _mk_status_text(self) -> str:
        lines = []
        for c in range(len(self._cams)):
            regs = self._mk_regions(c)
            if not regs:
                continue
            res = self._mk_result(c)
            if res is None:
                state = "not computed" if c not in self._mk_results else "OUT OF DATE (regions / files / blur changed)"
                lines.append(f"{self._cam_name(c)}: {len(regs)} region(s), {state}")
                continue
            n_ev = [len(self._mk_events(c, r)[0]) for r in range(len(regs))]
            lost = ""
            corr = res["corr"]
            if np.any(np.isfinite(corr)):
                n_lost = int(np.sum(np.isfinite(corr).any(axis=1) & np.any(corr < me.MIN_TRACK_CORR, axis=1)))
                lost = f", anchor lost in {n_lost} frame(s)" if n_lost else ", anchors followed"
            bad = f", {res.get('unreadable', 0)} unreadable frame(s)" if res.get("unreadable") else ""
            lines.append(f"{self._cam_name(c)}: {res['values'].shape[0]} frames, events "
                         + ", ".join(f"{rg.get('group')} {n}" for rg, n in zip(regs, n_ev)) + lost + bad)
        return "\n".join(lines) or "No marker regions yet."

    def _mk_update_status(self) -> None:
        self._set_info("mk_status", self._mk_status_text())

    def _mk_update_check(self) -> None:
        from node_editor.nodes.multicam_sync_node import X_MODES
        if self._coarse is None:
            self._set_info("mk_check", "No common timeline yet: track the cameras and let the coarse sync run "
                                       "(Coarse tab); then the events are compared here.")
            return
        try:
            tol = float(self._mk_settings().get("tol") or "nan")
        except ValueError:
            tol = math.nan
        lines = []
        for g in self._mk_groups():
            rc = self._mk_ref_cam(g)
            evs = self._mk_group_events(g, X_MODES[3])
            ref = evs.get(rc)
            if ref is None or ref[1] is None:
                lines.append(f"{g}: the reference camera {self._cam_name(rc)} has no computed signal / common time")
                continue
            lines.append(f"{g}  (reference {self._cam_name(rc)}: {len(ref[0])} events)")
            lines.append(f"  {'camera':<14}{'events':>7}{'pairs':>7}{'mean s':>10}{'rms s':>10}{'max s':>10}"
                         f"{'max frames':>11}")
            for c, (frames, t) in evs.items():
                if c == rc:
                    continue
                if t is None:
                    lines.append(f"  {self._cam_name(c)[:13]:<14}{len(frames):>7}   no common time")
                    continue
                pairs = me.match_events(ref[1], t, None if not np.isfinite(tol) else tol)
                st = me.pair_stats([p[2] for p in pairs])
                dt = self._interval(c) or math.nan
                mx_f = st["max"] / dt if np.isfinite(dt) and dt > 0 else math.nan
                lines.append(f"  {self._cam_name(c)[:13]:<14}{len(frames):>7}{st['n']:>7}{st['mean']:>+10.4f}"
                             f"{st['rms']:>10.4f}{st['max']:>10.4f}{mx_f:>11.2f}")
        self._set_info("mk_check", "\n".join(lines) or "No groups with computed signals yet.")

    # ── output pins / project ───────────────────────────────────────────────
    def _mk_outputs(self) -> dict:
        C = len(self._cams)
        if not any(self._mk_result(c) is not None for c in range(C)):
            return {}
        groups = self._mk_groups()
        a = self._applied or {}
        ts, counts = a.get("timestamps"), a.get("frame_counts")
        sigs, rows = [], []
        for c in range(C):
            res = self._mk_result(c)
            sigs.append(None if res is None else res["values"])
            if res is None:
                continue
            for r, rg in enumerate(self._mk_regions(c)):
                gi = groups.index(rg["group"]) if rg.get("group") in groups else -1
                for k in self._mk_events(c, r)[0]:
                    t = math.nan
                    if ts is not None and c < ts.shape[0] and k < int(counts[c]):
                        t = float(ts[c, k])
                    rows.append((c, gi, r, int(k), t))
        names = ["groups: " + ", ".join(groups)]
        names += [f"camera {c}: " + ", ".join(rg.get("group", "") for rg in self._mk_regions(c)) for c in range(C)]
        return {"marker_signals": sigs, "marker_events": np.array(rows, np.float64).reshape(-1, 5),
                "marker_names": "\n".join(names)}
