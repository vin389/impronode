# node_editor/calib_network_ui.py
"""
Network tab of Camera Calibration 2 (a mixin of CameraCalibration2Node):
all cameras calibrated TOGETHER by a self-calibrating bundle adjustment
(node_editor/network_engine.py) from the shared points -- known, partly
known or unknown ('? ? ?') -- and scale bars (measured distances).

State (shared by all cameras, saved with the project)
  self._net_cfg   distances [{a, b, dist, std, check}] (point NAMES), datum
                  (auto | known | 321 | camera), d_origin / d_x / d_plane
                  (point names), ref_cam, sigma_px, loss, huber
  self._cams[k]["keep_intr"]  camera k keeps the intrinsics of its current
                  result (e.g. a chessboard calibration) fixed
  self._net       the last solution: points {row id: X, Y, Z} with the X / Y /
                  Z texts they were solved for ("sig"), their std, the report,
                  suspicious observations, scale-bar results
After a solve every camera's result (K, D, pose of the points image) is the
network's, and rows with '?' carry the solved coordinates ("net"), so every
per-camera tab (errors, image, 3D, adjust, undistort) shows the network.
"""

from __future__ import annotations

import math
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from node_editor import calib_engine as ce
from node_editor import network_engine as ne
from node_editor.tooltip import add_tooltip

NET_DEFAULTS = {"distances": [], "datum": "auto", "d_origin": "", "d_x": "", "d_plane": "", "ref_cam": 0,
                "sigma_px": "1", "loss": "linear", "huber": "3"}
DATUMS = {"auto": "automatic", "known": "known points (>= 3 with X, Y, Z)",
          "321": "3-2-1: origin, X axis, XY plane", "camera": "frame of one camera"}

NET_TIPS = {
    "sigma_px": (
        "How accurately the image points are clicked (px, one sigma). Image errors are divided by it; the scale "
        "bars by their own std -- so it sets how much the scale bars count against the image points.\n"
        "Recommended: 0.5 for snapped / sub-pixel corners, 1 .. 2 for points clicked by eye.\n"
        "Too small: the scale bars count too little against the image points.\n"
        "Too large: the scale bars are forced too much; the image points' errors grow."),
    "huber": (
        "Huber loss only: image errors larger than this many sigmas count linearly (less), so a few wrong "
        "clicks pull the solution less; they then stand out in the 'Suspicious' list.\n"
        "Recommended: 3 (2 .. 5).\n"
        "Too small: many good points are down-weighted -- a less precise solution.\n"
        "Too large: works like the linear loss -- wrong clicks pull the solution."),
    "dist_std": (
        "Accuracy (one sigma, in the length unit) of the measured distance.\n"
        "Recommended: what the measurement gives, e.g. 0.5 mm for a steel tape over a few metres, 0.05 mm for "
        "a calibrated scale bar.\n"
        "Too small: the network is bent to fit one distance (its errors are blamed on the images).\n"
        "Too large: the distance hardly sets the scale -- the whole result may be scaled wrongly."),
}


class NetworkMixin:
    """Network tab and the joint solve of Camera Calibration 2."""

    # ── state ───────────────────────────────────────────────────────────────
    def _net_init(self) -> None:
        self._net_cfg = {k: (list(v) if isinstance(v, list) else v) for k, v in NET_DEFAULTS.items()}
        self._net = None
        self._net_state = None
        self._net_ui = {}

    def _net_names(self) -> list:
        """Names of the shared rows (points with X / Y / Z)."""
        from node_editor.nodes.camera_calibration2_node import is_shared_row
        return [r["name"] for r in self.rows if is_shared_row(r)]

    def _apply_net(self, rows: list) -> None:
        """Give rows with '?' their solved coordinates ("net") when the network
        solved them for the same X / Y / Z texts; None otherwise."""
        net = getattr(self, "_net", None)
        for r in rows:
            if "?" in (r["X"] + r["Y"] + r["Z"]):
                sol = None
                if net is not None and r["id"] in net["points"] and net["sig"].get(r["id"]) == [r["X"], r["Y"], r["Z"]]:
                    sol = tuple(net["points"][r["id"]])
                r["net"] = sol
            else:
                r.pop("net", None)

    def _net_busy(self) -> bool:
        st = getattr(self, "_net_state", None)
        return st is not None and not st["finished"]

    # ── tab ─────────────────────────────────────────────────────────────────
    def _build_network_tab(self, outer) -> None:
        self._net_ui = {}
        cfg = self._net_cfg
        # scrollable: the tab is taller than small screens
        canvas = tk.Canvas(outer, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        tab = tk.Frame(canvas)
        wid = canvas.create_window((0, 0), window=tab, anchor="nw")
        tab.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(wid, width=e.width))

        def wheel(e):
            canvas.yview_scroll(-1 if (getattr(e, "delta", 0) > 0 or getattr(e, "num", 0) == 4) else 1, "units")
        for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            canvas.bind(seq, wheel)
            tab.bind(seq, wheel)
        tk.Label(tab, font=("Arial", 8), fg="#4a5568", justify="left", anchor="w", wraplength=660, text=(
            "All cameras calibrated TOGETHER (self-calibrating bundle adjustment): poses, the free intrinsics of "
            "every camera, and every unknown coordinate ('?', also '? ? ?') from the shared points. Unknown "
            "points must be seen by 2 or more cameras. The SCALE comes from measured distances (scale bars) or "
            "from known points; the ORIGIN and AXES from the datum below.")).pack(fill="x")

        box = tk.LabelFrame(tab, text="Scale bars (measured distances)", font=("Arial", 8, "bold"), padx=4, pady=2)
        box.pack(fill="x", pady=(4, 2))
        cols = (("a", "point A", 80), ("b", "point B", 80), ("dist", "distance", 80), ("std", "std", 60),
                ("check", "use", 70), ("net", "network", 90), ("diff", "diff", 70))
        tree = ttk.Treeview(box, columns=[c for c, _t, _w in cols], show="headings", height=4, selectmode="browse")
        for c, t, w in cols:
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="w" if c in ("a", "b", "check") else "e")
        tree.pack(fill="x")
        tree.bind("<<TreeviewSelect>>", lambda _e: self._net_on_dist_select())
        add_tooltip(tree, "Measured distances between two points of the table (by name). 'use': scale = the "
                          "distance sets the scale; check = only compared with the network (an independent "
                          "test of the result). network / diff: the solved distance and its difference.")
        self._net_ui["dist_tree"] = tree
        row = tk.Frame(box)
        row.pack(fill="x", pady=(2, 0))
        names = self._net_names()
        self._net_ui["a"], self._net_ui["b"] = tk.StringVar(), tk.StringVar()
        self._net_ui["dist"], self._net_ui["std"] = tk.StringVar(), tk.StringVar(value="1")
        self._net_ui["check"] = tk.BooleanVar(value=False)
        for key, label, tip, width in (("a", "A", "First point of the distance (a row name).", 9),
                                       ("b", "B", "Second point of the distance (a row name).", 9)):
            lbl = tk.Label(row, text=label, font=("Arial", 8))
            lbl.pack(side="left")
            cb = ttk.Combobox(row, textvariable=self._net_ui[key], values=names, width=width)
            cb.pack(side="left", padx=(2, 6))
            add_tooltip(lbl, tip)
            add_tooltip(cb, tip)
        for key, label, tip, width in (
                ("dist", "distance", "The measured distance between A and B, in your length unit (the unit of the "
                                     "X, Y, Z coordinates and of the results).", 8),
                ("std", "std", NET_TIPS["dist_std"], 5)):
            lbl = tk.Label(row, text=label, font=("Arial", 8))
            lbl.pack(side="left")
            e = tk.Entry(row, textvariable=self._net_ui[key], width=width, justify="right")
            e.pack(side="left", padx=(2, 6))
            add_tooltip(lbl, tip)
            add_tooltip(e, tip)
        ch = tk.Checkbutton(row, text="check only", variable=self._net_ui["check"], font=("Arial", 8))
        ch.pack(side="left")
        add_tooltip(ch, "Do not use this distance -- only compare it with the network afterwards (an independent "
                        "check of the scale and shape).\nRecommended: keep one or two distances as checks when you "
                        "have several.")
        row2 = tk.Frame(box)
        row2.pack(fill="x")
        for text, cmd, tip in (("Add", self._net_add_dist, "Add the distance typed above."),
                               ("Update", self._net_update_dist, "Replace the selected distance by the one typed above."),
                               ("Remove", self._net_remove_dist, "Remove the selected distance.")):
            b = tk.Button(row2, text=text, font=("Arial", 8), command=cmd)
            b.pack(side="left", padx=(0, 3))
            add_tooltip(b, tip)

        dbox = tk.LabelFrame(tab, text="Datum (origin, axes, scale)", font=("Arial", 8, "bold"), padx=4, pady=2)
        dbox.pack(fill="x", pady=(2, 2))
        self._net_ui["datum"] = tk.StringVar(value=DATUMS.get(cfg["datum"], DATUMS["auto"]))
        r = tk.Frame(dbox)
        r.pack(fill="x")
        lbl = tk.Label(r, text="Datum:", font=("Arial", 8))
        lbl.pack(side="left")
        cb = ttk.Combobox(r, textvariable=self._net_ui["datum"], values=list(DATUMS.values()), state="readonly",
                          width=32)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._net_store())
        tip = ("Images fix the SHAPE only; where the result lies, how it is turned and how large it is come from:\n"
               "known points: 3 or more rows with X, Y, Z known (not on one line) -- kept fixed.\n"
               "3-2-1: origin = a point, X axis towards a 2nd point, XY plane through a 3rd; scale from the "
               "scale bars.\nframe of one camera: X right, Y down, Z along that camera's view; scale from the "
               "scale bars.\nautomatic: known points when there are 3, else 3-2-1 when its points are chosen, "
               "else the first camera.\nRecommended: known points when you have them; otherwise 3-2-1 with points "
               "far apart.")
        add_tooltip(lbl, tip)
        add_tooltip(cb, tip)
        r = tk.Frame(dbox)
        r.pack(fill="x", pady=(2, 0))
        for key, label, tip in (("d_origin", "origin", "3-2-1: the point at (0, 0, 0)."),
                                ("d_x", "X axis", "3-2-1: the X axis points from the origin towards this point."),
                                ("d_plane", "XY plane", "3-2-1: the XY plane goes through this point (Z = 0 there); "
                                                        "+Y lies on its side. Best far from the X axis.")):
            lbl = tk.Label(r, text=label, font=("Arial", 8))
            lbl.pack(side="left")
            self._net_ui[key] = tk.StringVar(value=cfg.get(key, ""))
            cb = ttk.Combobox(r, textvariable=self._net_ui[key], values=names, width=9)
            cb.pack(side="left", padx=(2, 6))
            cb.bind("<<ComboboxSelected>>", lambda _e: self._net_store())
            cb.bind("<FocusOut>", lambda _e: self._net_store())
            add_tooltip(lbl, tip)
            add_tooltip(cb, tip)
        lbl = tk.Label(r, text="camera", font=("Arial", 8))
        lbl.pack(side="left")
        cams = [f"{k + 1}: {c['name']}" for k, c in enumerate(self._cams)]
        self._net_ui["ref_cam"] = tk.StringVar(value=cams[min(int(cfg.get("ref_cam", 0)), len(cams) - 1)])
        cb = ttk.Combobox(r, textvariable=self._net_ui["ref_cam"], values=cams, state="readonly", width=14)
        cb.pack(side="left", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._net_store())
        tip = "'frame of one camera' datum: this camera's frame is the world."
        add_tooltip(lbl, tip)
        add_tooltip(cb, tip)

        sbox = tk.LabelFrame(tab, text="Settings", font=("Arial", 8, "bold"), padx=4, pady=2)
        sbox.pack(fill="x", pady=(2, 2))
        r = tk.Frame(sbox)
        r.pack(fill="x")
        for key, label, width in (("sigma_px", "image point accuracy (px)", 6), ("huber", "huber (sigmas)", 5)):
            lbl = tk.Label(r, text=label, font=("Arial", 8))
            lbl.pack(side="left")
            self._net_ui[key] = tk.StringVar(value=str(cfg.get(key, "")))
            e = tk.Entry(r, textvariable=self._net_ui[key], width=width, justify="right")
            e.pack(side="left", padx=(2, 8))
            e.bind("<FocusOut>", lambda _e: self._net_store())
            add_tooltip(lbl, NET_TIPS[key])
            add_tooltip(e, NET_TIPS[key])
        lbl = tk.Label(r, text="loss", font=("Arial", 8))
        lbl.pack(side="left")
        self._net_ui["loss"] = tk.StringVar(value=cfg.get("loss", "linear"))
        cb = ttk.Combobox(r, textvariable=self._net_ui["loss"], values=("linear", "huber"), state="readonly", width=7)
        cb.pack(side="left", padx=2)
        cb.bind("<<ComboboxSelected>>", lambda _e: self._net_store())
        tip = ("linear: ordinary least squares.\nhuber: robust -- a few wrong clicks pull the result less.\n"
               "Recommended: huber for the first solve (find wrong clicks in 'Suspicious'), linear for the final "
               "one after removing them.")
        add_tooltip(lbl, tip)
        add_tooltip(cb, tip)

        ibox = tk.LabelFrame(tab, text="Intrinsics per camera", font=("Arial", 8, "bold"), padx=4, pady=2)
        ibox.pack(fill="x", pady=(2, 2))
        tk.Label(ibox, font=("Arial", 8), fg="#4a5568", justify="left", anchor="w", wraplength=640, text=(
            "Ticked: the camera keeps the camera matrix and distortion of its CURRENT result fixed (e.g. from a "
            "chessboard). Unticked: its Solve tab decides -- fixed parameters at their initial values, the others "
            "solved. With few cameras, solve few intrinsics (e.g. only fx with 'Keep fy / fx').")).pack(fill="x")
        self._net_ui["keep"] = []
        for k, cam in enumerate(self._cams):
            var = tk.BooleanVar(value=bool(cam.get("keep_intr", False)))
            has = self._cam_attr(k, "_res") is not None
            ch = tk.Checkbutton(ibox, text=f"{k + 1}: {cam['name']} -- keep the intrinsics of its current result"
                                + ("" if has else " (no result yet)"), variable=var, font=("Arial", 8),
                                command=self._net_store, state="normal" if has else "disabled")
            ch.pack(anchor="w")
            add_tooltip(ch, "Keep this camera's camera matrix and distortion fixed at its current result (solved "
                            "with a chessboard, or an earlier network). Recommended: on whenever the camera was "
                            "calibrated with a chessboard.")
            self._net_ui["keep"].append(var)

        r = tk.Frame(tab)
        r.pack(fill="x", pady=(4, 2))
        b = tk.Button(r, text="Solve network", font=("Arial", 10, "bold"), bg="#d9f1d8", command=self._net_on_solve)
        b.pack(side="left")
        add_tooltip(b, "Solve all cameras together. The result becomes every camera's result (camera matrix, "
                       "distortion, pose); rows with '?' get their solved coordinates in every camera.")
        self._net_ui["solve_btn"] = b
        b = tk.Button(r, text="Cancel", font=("Arial", 8), command=self._net_on_cancel)
        b.pack(side="left", padx=4)
        add_tooltip(b, "Stop a running network solve; the previous results stay.")
        self._net_ui["status"] = tk.StringVar()
        lab = tk.Label(r, textvariable=self._net_ui["status"], font=("Arial", 8), fg="#334455", anchor="w",
                       justify="left", wraplength=480)
        lab.pack(side="left", fill="x", expand=True, padx=6)
        add_tooltip(lab, "State of the last network solve.")

        sus = tk.LabelFrame(tab, text="Suspicious image points (largest errors)", font=("Arial", 8, "bold"), padx=4,
                            pady=2)
        sus.pack(fill="x", pady=(2, 2))
        cols = (("cam", "camera", 120), ("pt", "point", 90), ("err", "error px", 70), ("ratio", "x RMS", 60))
        tree = ttk.Treeview(sus, columns=[c for c, _t, _w in cols], show="headings", height=4, selectmode="browse")
        for c, t, w in cols:
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="w" if c in ("cam", "pt") else "e")
        tree.pack(fill="x")
        tree.bind("<Double-Button-1>", lambda _e: self._net_show_suspicious())
        add_tooltip(tree, "Image points whose error is more than 3 x the RMS of all (and above the image point "
                          "accuracy): often a wrong click, or the WRONG point clicked in that camera. Double-click "
                          "= show it in its camera.\nOne wrong click also pulls the same point's errors up in the "
                          "OTHER cameras: when a point is listed several times, the largest is usually the wrong "
                          "one. 'huber' loss makes the culprit stand out more clearly.")
        self._net_ui["sus_tree"] = tree
        r = tk.Frame(sus)
        r.pack(fill="x")
        for text, cmd, tip in (("Show", self._net_show_suspicious, "Switch to that camera and select the row."),
                               ("Don't use in that camera", self._net_drop_suspicious,
                                "Untick 'use' of that row in THAT camera only (the point stays in the others). "
                                "Solve again afterwards."),
                               ("Delete point", self._net_delete_suspicious,
                                "Delete that point (row) in EVERY camera -- e.g. a wrong automatic feature match. "
                                "Solve again afterwards.")):
            b = tk.Button(r, text=text, font=("Arial", 8), command=cmd)
            b.pack(side="left", padx=(0, 3))
            add_tooltip(b, tip)
        self._net_ui["report"] = tk.Text(tab, height=16, font=("Consolas", 8), wrap="none", relief=tk.FLAT,
                                         bg="#f7f8fa")
        self._net_ui["report"].pack(fill="x", pady=(2, 0))
        add_tooltip(self._net_ui["report"], "Network report: datum, per camera RMS and solved intrinsics with their "
                                            "std, scale bars (given / network / std), sigma0 (about 1 when the image "
                                            "point accuracy is right), point precision.")
        self._net_refresh()

    # ── distances ───────────────────────────────────────────────────────────
    def _net_read_dist(self):
        ui = self._net_ui
        a, b = ui["a"].get().strip(), ui["b"].get().strip()
        try:
            d, s = float(ui["dist"].get()), float(ui["std"].get() or "1")
            if d <= 0 or s <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Scale bar", "distance and std must be numbers above 0.", parent=self._dlg_parent())
            return None
        if not a or not b or a == b:
            messagebox.showerror("Scale bar", "Choose two different points A and B.", parent=self._dlg_parent())
            return None
        return {"a": a, "b": b, "dist": d, "std": s, "check": bool(ui["check"].get())}

    def _net_add_dist(self) -> None:
        d = self._net_read_dist()
        if d is not None:
            self._net_cfg["distances"].append(d)
            self._net_refresh()

    def _net_selected_dist(self):
        tree = self._net_ui.get("dist_tree")
        sel = tree.selection() if tree is not None else ()
        return int(sel[0]) if sel else None

    def _net_update_dist(self) -> None:
        k = self._net_selected_dist()
        d = self._net_read_dist()
        if k is not None and d is not None:
            self._net_cfg["distances"][k] = d
            self._net_refresh()

    def _net_remove_dist(self) -> None:
        k = self._net_selected_dist()
        if k is not None:
            del self._net_cfg["distances"][k]
            self._net_refresh()

    def _net_on_dist_select(self) -> None:
        k = self._net_selected_dist()
        if k is None:
            return
        d = self._net_cfg["distances"][k]
        ui = self._net_ui
        ui["a"].set(d["a"])
        ui["b"].set(d["b"])
        ui["dist"].set(f"{d['dist']:g}")
        ui["std"].set(f"{d['std']:g}")
        ui["check"].set(bool(d.get("check")))

    def _net_store(self) -> None:
        """Copy the tab's fields into the saved configuration."""
        ui, cfg = self._net_ui, self._net_cfg
        if not ui:
            return
        inv = {v: k for k, v in DATUMS.items()}
        cfg["datum"] = inv.get(ui["datum"].get(), "auto")
        for key in ("d_origin", "d_x", "d_plane", "sigma_px", "huber", "loss"):
            cfg[key] = ui[key].get().strip()
        try:
            cfg["ref_cam"] = int(ui["ref_cam"].get().split(":")[0]) - 1
        except ValueError:
            cfg["ref_cam"] = 0
        for k, var in enumerate(ui.get("keep", [])):
            if k < len(self._cams):
                self._cams[k]["keep_intr"] = bool(var.get())

    # ── solving ─────────────────────────────────────────────────────────────
    def _net_problem(self) -> tuple:
        """(NetProblem, row ids by name, per-camera free names). ValueError
        with a message for the user."""
        from node_editor.nodes.camera_calibration2_node import is_shared_row
        self._net_store()
        cfg = self._net_cfg
        cams, free_names = [], []
        dropped = {}                                # camera -> distortion names not kept
        for k in range(len(self._cams)):
            with self._as_camera(k):
                size = self._image_size()
                if size is None:
                    raise ValueError(f"{self._cams[k]['name']}: the image size is unknown (open or connect its image, "
                                     f"or type the size in its Solve tab).")
                keep = bool(self._cams[k].get("keep_intr")) and self._res is not None
                if keep:
                    K, D, free = np.asarray(self._res["K"], float), np.asarray(self._res["D"], float), ()
                    fix_aspect = False
                else:
                    try:
                        prob = self._make_problem([])
                    except ValueError:
                        raise ValueError(f"{self._cams[k]['name']}: an initial value in its Solve tab is not a number.")
                    base_K = np.asarray(self._res["K"], float) if self._res is not None else ce.guess_K(size)
                    base_D = np.asarray(self._res["D"], float) if self._res is not None else np.zeros(0)
                    K, D = ce.merge_initial(base_K, base_D, self._user_initial(), prob)
                    nd = ce.DIST_MODELS[prob.dist_model]
                    # non-zero distortion (current result or typed) beyond this model is not kept: say so
                    user = self._user_initial()
                    dropped[k] = [n for j, n in enumerate(ce.DIST_NAMES[nd:], start=nd)
                                  if (j < len(base_D) and base_D[j] != 0) or (user.get(n) or 0.0) != 0.0]
                    free = tuple(n for n in ce.INTR_NAMES + ce.DIST_NAMES[:nd] if n not in prob.fixed)
                    fix_aspect = prob.fix_aspect
                obs = {}
                for r in self.rows:
                    if (is_shared_row(r) and r["use"] and r["weight"] > 0 and math.isfinite(r["u"])
                            and math.isfinite(r["v"])):
                        obs[r["id"]] = (r["u"], r["v"], r["weight"])
                cams.append(ne.NetCamera(self._cams[k]["name"], tuple(size), K, np.asarray(D, float).ravel(),
                                         free=free, fix_aspect=fix_aspect, obs=obs))
                free_names.append(list(free))
        self._net_dropped = dropped
        ids, known = {}, {}
        for r in self.rows:
            if not is_shared_row(r):
                continue
            ids[r["name"]] = r["id"]
            vals = []
            for text in (r["X"], r["Y"], r["Z"]):
                try:
                    v, unk, _init = ce.parse_object_cell(text) if text else (math.nan, True, None)
                except ValueError:
                    raise ValueError(f"row {r['name']}: '{text}' is not a number, '?' or '?=value'.")
                vals.append(math.nan if unk else v)
            known[r["id"]] = np.array(vals, float)

        def pid(name, what):
            if name not in ids:
                raise ValueError(f"{what}: there is no shared point named '{name}'.")
            return ids[name]
        dists = [ne.NetDistance(pid(d["a"], "scale bar"), pid(d["b"], "scale bar"), float(d["dist"]),
                                float(d.get("std", 1.0)), bool(d.get("check"))) for d in cfg["distances"]]
        dpts = ()
        if cfg["datum"] in ("321", "auto") and all(cfg.get(k) for k in ("d_origin", "d_x", "d_plane")):
            dpts = tuple(pid(cfg[k], "3-2-1 datum") for k in ("d_origin", "d_x", "d_plane"))
        elif cfg["datum"] == "321":
            raise ValueError("3-2-1 datum: choose the origin, X axis and XY plane points.")
        try:
            sigma = float(cfg.get("sigma_px") or 1.0)
            huber = float(cfg.get("huber") or 3.0)
            if sigma <= 0 or huber <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("image point accuracy and huber must be numbers above 0.")
        prob = ne.NetProblem(cams, known=known, distances=dists, datum=cfg["datum"], datum_pts=dpts,
                             ref_cam=int(cfg.get("ref_cam", 0)), sigma_px=sigma, loss=cfg.get("loss", "linear"),
                             huber=huber)
        return prob, ids, free_names

    def _net_on_solve(self) -> None:
        if self._net_busy():
            return
        busy = self._busy()
        if busy:
            messagebox.showinfo("Network", f"{busy.capitalize()} is running: wait for it or stop it first.",
                                parent=self._dlg_parent())
            return
        if self._sheet is not None:
            self._sheet.close_editor(commit=True)
        try:
            prob, ids, free = self._net_problem()
        except ValueError as e:
            messagebox.showerror("Network", str(e), parent=self._dlg_parent())
            return
        cancel = threading.Event()
        state = {"finished": False, "result": None, "error": None, "cancel": cancel, "free": free,
                 "sig": {r["id"]: [r["X"], r["Y"], r["Z"]] for r in self.rows}}

        def work():
            try:
                state["result"] = ne.solve_network(prob, cancel=cancel.is_set)
            except ne.NetworkError as e:
                state["error"] = str(e)
            except Exception as e:                                  # reported in the UI
                state["error"] = f"{type(e).__name__}: {e}"
            finally:
                state["finished"] = True
        self._net_state = state
        self._net_set_status("Solving the network ...")
        threading.Thread(target=work, daemon=True).start()
        self._net_poll()

    def _net_on_cancel(self) -> None:
        st = self._net_state
        if st is not None and not st["finished"]:
            st["cancel"].set()

    def _net_poll(self) -> None:
        st = self._net_state
        if st is None:
            return
        if not st["finished"]:
            try:
                self.canvas.after(60, self._net_poll)
            except tk.TclError:
                pass
            return
        if st["error"]:
            self._net_set_status("Not solved: " + st["error"])
            if st["error"] != "cancelled":
                messagebox.showerror("Network", st["error"], parent=self._dlg_parent())
            return
        self._net_apply(st["result"], st["sig"], st["free"])

    def _net_set_status(self, text: str) -> None:
        var = self._net_ui.get("status")
        if var is not None:
            try:
                var.set(text)
            except tk.TclError:
                pass

    def _net_apply(self, res: ne.NetResult, sig: dict, free: list) -> None:
        """The network's solution becomes every camera's result."""
        self._net = {"points": {pid: [float(v) for v in X] for pid, X in res.points.items()},
                     "std": {pid: [float(v) for v in s] for pid, s in res.point_std.items()},
                     "sig": {pid: sig[pid] for pid in res.points if pid in sig},
                     "report": self._net_report(res), "datum": res.datum,
                     "suspicious": [[c, pid, e, q] for c, pid, e, q in res.suspicious],
                     "distances": [[a, b, g, n, s, ch] for a, b, g, n, s, ch in res.distances],
                     "rms": res.rms, "sigma0": res.sigma0}
        for k in range(len(self._cams)):
            with self._as_camera(k):
                pose = [list(res.rvec[k]), list(res.tvec[k])]
                self._res = {"K": [list(r) for r in res.K[k]], "D": list(res.D[k]), "points_pose": pose,
                             "cb_poses": {}, "unknowns": {}, "free": free[k], "stale": False,
                             "report": f"network (joint) solve, datum {res.datum}: RMS {res.cam_rms[k]:.3f} px over "
                                       f"{res.cam_n[k]} image points",
                             "adjusted": False, "solved_rms": float(res.cam_rms[k])}
                self._res["solved"] = {"K": [list(r) for r in self._res["K"]], "D": list(self._res["D"]),
                                       "points_pose": [list(a) for a in pose], "cb_poses": {}}
                self._world = "points"
                self._refresh_all()
        self._refresh_all()
        self._sync_sliders()
        if self._v3 is not None:
            self._update_3d(refit=True)               # the network's scale and frame are new
        self._net_set_status(f"Solved ({res.datum} datum): RMS {res.rms:.3f} px, sigma0 {res.sigma0:.2f}"
                             + ("" if res.success else " -- NOT converged")
                             + (f"; {len(res.suspicious)} suspicious image point(s)" if res.suspicious else ""))
        self._net_refresh()
        self._push()

    def _net_report(self, res: ne.NetResult) -> str:
        names = {r["id"]: r["name"] for r in self.rows}
        lines = [f"datum: {res.datum}    RMS {res.rms:.4f} px    sigma0 {res.sigma0:.3f} "
                 f"(about 1 when 'image point accuracy' is right)"]
        for k, cam in enumerate(self._cams):
            K = res.K[k]
            sd = res.cam_std[k]
            part = "  ".join(f"{n} {v:.4g} +- {sd[n]:.2g}" for n, v in (
                ("fx", K[0][0]), ("fy", K[1][1]), ("cx", K[0][2]), ("cy", K[1][2])) if n in sd)
            dist = "  ".join(f"{n} {res.D[k][j]:.4g} +- {sd[n]:.2g}" for j, n in enumerate(ce.DIST_NAMES)
                             if n in sd and j < len(res.D[k]))
            weak = [n for n in ("fx", "fy") if n in sd and sd[n] > 0.02 * K[0][0]]
            lines.append(f"{k + 1}: {cam['name']}: RMS {res.cam_rms[k]:.3f} px, {res.cam_n[k]} image points"
                         + (f"\n     solved: {part}" if part else "\n     intrinsics fixed")
                         + (f"\n     {dist}" if dist else "")
                         + (f"\n     WEAK: {', '.join(weak)} uncertain by more than 2 % -- fix them (chessboard) "
                            f"or add points spread in depth and over the image" if weak else ""))
        if res.distances:
            lines.append("scale bars:   A      B        given      network      std     diff")
            for a, b, g, n, s, ch in res.distances:
                lines.append(f"  {'check' if ch else 'scale':5} {names.get(a, a)!s:>6} {names.get(b, b)!s:>6} "
                             f"{g:11.4f} {n:11.4f} {s:8.4f} {n - g:+8.4f}")
        if res.point_std:
            s = np.array([np.linalg.norm(v) for v in res.point_std.values()])
            s = s[s > 0]
            if len(s):
                lines.append(f"points: {len(res.points)} solved; position std median {np.median(s):.4g}, "
                             f"largest {s.max():.4g} (length units)")
        for k, names_k in sorted((getattr(self, "_net_dropped", None) or {}).items()):
            if names_k and k < len(self._cams):
                lines.append(f"NOTE {self._cams[k]['name']}: {', '.join(names_k)} not zero before, but its model does "
                             f"not use them -- not in this result (choose a longer distortion model to keep them).")
        lines.append(res.report)
        return "\n".join(lines)

    def _net_refresh(self) -> None:
        ui = self._net_ui
        tree = ui.get("dist_tree")
        if tree is None:
            return
        try:
            tree.delete(*tree.get_children())
            net_d = {}
            names = {r["id"]: r["name"] for r in self.rows}
            if self._net is not None:
                for a, b, _g, n, _s, _c in self._net["distances"]:
                    net_d[(names.get(a), names.get(b))] = n
            for k, d in enumerate(self._net_cfg["distances"]):
                n = net_d.get((d["a"], d["b"]))
                tree.insert("", "end", iid=str(k), values=(
                    d["a"], d["b"], f"{d['dist']:g}", f"{d['std']:g}", "check" if d.get("check") else "scale",
                    "" if n is None or not math.isfinite(n) else f"{n:.4f}",
                    "" if n is None or not math.isfinite(n) else f"{n - d['dist']:+.4f}"))
            st = ui["sus_tree"]
            st.delete(*st.get_children())
            for k, (c, pid, e, q) in enumerate((self._net or {}).get("suspicious", [])):
                cam = self._cams[c]["name"] if c < len(self._cams) else str(c)
                st.insert("", "end", iid=str(k), values=(cam, names.get(pid, pid), f"{e:.3f}", f"{q:.1f}"))
            rep = ui["report"]
            rep.configure(state="normal")
            rep.delete("1.0", tk.END)
            rep.insert("1.0", (self._net or {}).get("report", "No network solve yet."))
            rep.configure(state="disabled")
        except tk.TclError:
            pass

    def _net_selected_suspicious(self):
        tree = self._net_ui.get("sus_tree")
        sel = tree.selection() if tree is not None else ()
        if not sel or self._net is None:
            return None
        return self._net["suspicious"][int(sel[0])]

    def _net_show_suspicious(self) -> None:
        s = self._net_selected_suspicious()
        if s is None:
            return
        c, pid = s[0], s[1]
        if c != self._cur and not self._switch_camera(c):
            return
        i = next((i for i, r in enumerate(self.rows) if r["id"] == pid), None)
        if i is not None and self._sheet is not None:
            self._sheet.select([i])
            self.on_selection_changed()

    def _net_drop_suspicious(self) -> None:
        s = self._net_selected_suspicious()
        if s is None:
            return
        c, pid = s[0], s[1]
        with self._as_camera(c):
            for r in self.rows:
                if r["id"] == pid:
                    r["use"] = False
            self._refresh_all()
        self._net["suspicious"] = [x for x in self._net["suspicious"] if not (x[0] == c and x[1] == pid)]
        if c == self._cur:
            self._refresh_all()
        self._net_set_status("Point not used in that camera any more: solve the network again.")
        self._net_refresh()

    def _net_delete_suspicious(self) -> None:
        s = self._net_selected_suspicious()
        if s is None:
            return
        pid = s[1]
        r = next((r for r in self.rows if r["id"] == pid), None)
        if r is None:
            return
        if r.get("src") != "feature" and not messagebox.askyesno(
                "Delete point", f"Delete row {r['name']} in every camera?", parent=self._dlg_parent()):
            return
        self._delete_point(pid)
        self._net["suspicious"] = [x for x in self._net["suspicious"] if x[1] != pid]
        self._net_set_status("Point deleted in every camera: solve the network again.")
        self._net_refresh()

    # ── project ─────────────────────────────────────────────────────────────
    def _net_params(self) -> dict:
        net = None
        if self._net is not None:
            net = {k: v for k, v in self._net.items() if k not in ("points", "std", "sig")}
            for k in ("points", "std", "sig"):
                net[k] = {str(pid): v for pid, v in self._net[k].items()}
            net["suspicious"] = [[c, str(pid), e, q] for c, pid, e, q in self._net["suspicious"]]
            net["distances"] = [[str(a), str(b), g, n, s, ch] for a, b, g, n, s, ch in self._net["distances"]]
        return {"cfg": self._net_cfg, "solution": net}

    def _net_load(self, d: dict) -> None:
        self._net_init()
        if not isinstance(d, dict):
            return
        for k, v in (d.get("cfg") or {}).items():
            if k in self._net_cfg:
                self._net_cfg[k] = v
        sol = d.get("solution")
        if isinstance(sol, dict):
            try:
                net = dict(sol)
                for k in ("points", "std", "sig"):
                    net[k] = {int(pid): v for pid, v in (sol.get(k) or {}).items()}
                net["suspicious"] = [[int(c), int(pid), e, q] for c, pid, e, q in sol.get("suspicious", [])]
                net["distances"] = [[int(a), int(b), g, n, s, ch] for a, b, g, n, s, ch in sol.get("distances", [])]
                self._net = net
            except (TypeError, ValueError):
                self._net = None
