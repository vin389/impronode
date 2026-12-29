# node_editor/nodes/surface_fields_node.py
"""
Surface Fields node: displacement and strain fields of tracked surface
meshes, drawn over the photos or on the flattened surface, with statistics
over time and videos. See HELP_TEXT; formulas in
node_editor/surface_field_engine.py.
"""

from __future__ import annotations

import os

import numpy as np

from node_editor import field_filter as ff
from node_editor import field_render as fr
from node_editor import surface_field_engine as sf
from node_editor.field_view_ui import COMMON_PINS, FieldViewNode, Quantity
from node_editor.job_progress import run_job
from node_editor.pin_types import PinDef, PinSchema, PinType

N_SETS = 3

HELP_TEXT = """\
Surface Fields (displacement and strain)
========================================
Computes the 3D displacement and the surface strain of up to 3 tracked
meshes and draws them as colours (like pcolor) and arrows (like quiver).

TWO WAYS TO USE IT
  Compute  connect camParams, img_pts_1..3 and grid_shape_1..3 (from Time
           Resample), press 'Compute fields'. Runs in the background and is
           saved to one file per mesh (<project>__<node>__fields_1.npz ...),
           which is loaded again when the project is opened.
  Load     give existing result files (one per mesh). They need X0 (R, K, 3)
           and disp (S, R, K, 3); t, n_cam, resid_px and strains (euu, evv,
           guv or exx, ezz, gxz) are used when present.

DISPLACEMENT
  Every point seen by any 2 or more cameras. The residual of each camera in
  the initial state is removed first, so a camera that comes or goes does
  not make the point jump. With 3 or more cameras, a camera more than 'gate'
  px off is left out. The initial state is img_pts_0_1..3 when connected
  (Surface Mesh Matcher imgPts), otherwise the first time at which all
  cameras see the surface.
  X, Y, Z = axes of the calibration. u = along the rows of the mesh, v =
  along its columns, n = u x v out of the surface.

STRAIN
  Plane fitted to the displacements of the nodes around each node (gauge
  length = 2 x 'half window' x mesh spacing), then the Green-Lagrange strain:
  a rigid rotation gives no strain. The nodes at the border have no value.
    euu, evv   normal strain along u, v
    guv        engineering shear strain
    e1, e2     principal strains;  gmax = e1 - e2
    eeq        von Mises equivalent strain; the strain through the thickness
               is -nu / (1 - nu) (euu + evv)
  A buckle, bolt or crack inside the window gives a local apparent strain.

FILTERS (against grainy fields)
  A filter changes the pictures, statistics, table, videos and figures. The
  result files and the output pins keep the unfiltered fields; 'Save filtered
  ...' writes filtered copies, which a second Surface Fields node can load.
  Filtered are the displacement vector and euu, evv, guv. The principal,
  maximum shear and equivalent strains are computed from the filtered euu,
  evv, guv: noise makes them too large, and smoothing them afterwards does
  not take that away. 'cameras used' and the error are never filtered.
  Nodes without value stay without value, meshes are filtered separately.
    outliers only     single wrong nodes get the median of their 8
                      neighbours, all others stay exactly as measured
    median            middle value of the window; good first choice
    mean, gaussian    average; gaussian weights near nodes more
    local fit         plane (half window 1) or curved surface (2 or more)
                      fitted to the window; keeps gradients and peaks best
    adaptive          window mean where the window varies no more than the
                      noise, the measured value where it varies more; best
                      with 'noise from first times'
    bilateral         average of the neighbours with a similar value; keeps
                      the border of a yield band sharp
    non-local means   average of places that look alike within 3 x the half
                      window; strong on noise, keeps bands; slowest
    total variation   flat areas with sharp borders; may look like steps.
                      Does not use the half window
  Except 'none', every filter first replaces the outliers ('outlier limit').
  Noise: by default each field gives its own noise. With 'noise from first
  times' it comes from the nearly unloaded specimen; then adaptive, bilateral
  and total variation leave alone what is clearly larger than the noise.
  Time filter: the same node at the times before and after, always the same
  number on both sides (no delay), never across a pause. Applied first.
  Filter on 'displacement': the displacements are filtered and the strain is
  computed again from them with 'half window nodes'. Good when single wrong
  nodes spoil the strains around them.
  'Compare filters' draws the shown field with every filter side by side,
  with the grain that is left (robust spread around the local median).
  A filter also lowers real narrow peaks. Say in a report which one was used,
  and take peak values from the unfiltered field or with a small window.

HELD LOAD
  While the load is held many photos show the same state. 'Save hold
  medians ...' finds these holds, takes the median of each node's
  displacement over all times of a hold, computes the strain again from it
  with 'half window nodes', and writes files with one time per hold. Load
  them in a second Surface Fields node. The loaded results stay as they are.
  This takes random noise away without averaging over neighbours, so peaks
  are kept. It does not remove errors that all photos share (calibration, a
  buckle flattened by the matching). A hold: at least 'photos per hold'
  times without a pause longer than 'hold gap', during which the most moving
  part of the specimen stays within 'hold tolerance'. Track the photos of
  the holds too, not only those taken while the specimen moves. The files
  also have n_photos and drift (second minus first half of the hold).

ARROWS
  For displacements only: the displacement drawn 'length factor' times
  longer. In the photo it is projected into the camera, on the flat view it
  is the (u, v) part. For X, Y, Z, u, v, n only that component is drawn.

PHOTOS
  Connect 'tracks' and give the photo times (photo_t / names or the timeline
  CSV). The colours lie on the moved points, so they follow the specimen.
"""

FILTER_ON = ("strain", "displacement")
BASE = ("euu", "evv", "guv")
STRAIN_KEYS = ("euu", "evv", "guv", "e1", "e2", "gmax", "eeq")


class SurfaceFieldsNode(FieldViewNode):
    """Displacement and strain fields of surface meshes, as colours, arrows and video."""

    NODE_TYPE = "surface_fields"
    DISPLAY_NAME = "Surface Fields"
    SEARCH_KEYWORDS = ("displacement", "strain", "field", "surface strain", "principal strain", "shear", "von Mises",
                       "pcolor", "contour", "quiver", "color map", "heat map", "video", "animation", "visualization")
    HELP_TEXT = HELP_TEXT
    FIRST = "dmag"
    NODE_HEIGHT = 150
    FILL, LINE, INK = "#eefbef", "#4f9a5f", "#2f6b3b"
    QUANTITIES = {
        "dmag": Quantity("displacement, size", "mm", vector=True, tip="length of the 3D displacement."),
        "dX": Quantity("displacement X", "mm", True, True, "RdBu_r", "component along X of the calibration."),
        "dY": Quantity("displacement Y", "mm", True, True, "RdBu_r", "component along Y."),
        "dZ": Quantity("displacement Z", "mm", True, True, "RdBu_r", "component along Z."),
        "du": Quantity("displacement u (along rows)", "mm", True, True, "RdBu_r", "in the surface, along the rows."),
        "dv": Quantity("displacement v (along columns)", "mm", True, True, "RdBu_r",
                       "in the surface, along the columns."),
        "dn": Quantity("displacement n (out of plane)", "mm", True, True, "RdBu_r", "along u x v."),
        "euu": Quantity("strain euu", "%", True, cmap="RdBu_r", tip="normal strain along the rows."),
        "evv": Quantity("strain evv", "%", True, cmap="RdBu_r", tip="normal strain along the columns."),
        "guv": Quantity("shear strain guv", "%", True, cmap="RdBu_r", tip="engineering shear strain."),
        "e1": Quantity("principal strain e1", "%", True, cmap="RdBu_r", tip="largest principal strain."),
        "e2": Quantity("principal strain e2", "%", True, cmap="RdBu_r", tip="smallest principal strain."),
        "gmax": Quantity("maximum shear strain", "%", cmap="turbo", tip="e1 - e2."),
        "eeq": Quantity("equivalent strain", "%", cmap="turbo", tip="von Mises."),
        "resid_px": Quantity("largest reprojection error", "px", cmap="turbo", tip="of the cameras used."),
        "n_cam": Quantity("cameras used", "", tip="number of cameras the 3D point comes from."),
    }
    PATHS = FieldViewNode.PATHS + ("files",)
    MY_DEFAULTS = {"files": "", "gate": "2", "half": "1", "nu": "0.5", "step": "1",
                   "filter": "none", "filter_half": "1", "filter_strength": "1", "filter_outlier": "3",
                   "filter_on": FILTER_ON[0], "filter_quiet": "0", "time_filter": "none", "time_half": "2",
                   "hold_min": "8", "hold_tol": "0.4", "hold_gap": "6"}
    MY_TIPS = {
        "files": "Result files (.npz), one per line and mesh, all with the same times. Written by 'Compute fields', "
                 "or existing results. Empty = <project>__<node>__fields_1.npz ... next to the project.",
        "gate": "Largest reprojection error (px) of a camera at a point. With 3 or more cameras the worst camera is "
                "left out while it is above; a point still above has no value.\nRecommended: 2 (about 10 times the "
                "tracking noise).\nToo small: good points are lost when the calibration is slightly off.\n"
                "Too large: a wrong match moves the 3D point.",
        "half": "Half width of the strain window in mesh nodes: 1 = 3 x 3 nodes, 2 = 5 x 5 ... The gauge length is "
                "2 x this x the mesh spacing.\nRecommended: 1 on a 25 mm mesh, 2 on a 12.5 mm mesh (50 mm gauge).\n"
                "Too small: noisy strains (noise is about tracking noise / gauge length).\n"
                "Too large: local strains are averaged away, a wider border has no value.",
        "nu": "Ratio used for the strain through the thickness in 'equivalent strain' only.\nRecommended: 0.5 for "
              "steel that yields (incompressible), 0.3 for elastic steel, 0.2 for concrete.\n"
              "Too small / too large: only the equivalent strain changes.",
        "step": "Compute every n-th time only.\nRecommended: 10 for a first look, then 1.\n"
                "Too large: short load peaks are missed.",
        "filter": "Takes the grain out of the displacement and strain fields; see Help for each filter.\n"
                  "Recommended: adaptive (half window 2, strength 1.5) or total variation (strength 1), with "
                  "outlier limit 0, noise from first times about 100 and time filter mean, 2 times. Median only "
                  "for strains below about 0.2 %: above it takes real local strain away. Read peaks without filter.",
        "filter_half": "Half width of the filter window in mesh nodes: 1 = 3 x 3 nodes, 2 = 5 x 5 ... Not used by "
                       "'outliers only' and 'total variation'.\nRecommended: 2 for adaptive, 1 for the others.\n"
                       "Too small: grain remains.\nToo large: narrow bands and peaks are averaged away.",
        "filter_strength": "Strength of adaptive, bilateral, non-local means and total variation, relative to the "
                           "noise (see 'noise from first times').\nRecommended: 1.5 for adaptive, 1 for the others.\nToo small: grain remains.\n"
                           "Too large: real bands and peaks are flattened.",
        "filter_outlier": "A node this many times the noise away from the median of its 8 neighbours is replaced by "
                          "that median before the filter works. 0 = no replacing.\nRecommended: 0 for real specimens; 5 when single wrong nodes "
                          "are certain to be errors.\n"
                          "Too small: real peaks are cut.\nToo large: wrong nodes stay and smear into others.",
        "filter_on": "What is filtered for the strains: the strains themselves, or the displacements, from which the "
                     "strain is then computed again with 'half window nodes'. Displacement quantities are always "
                     "filtered directly.\nRecommended: strain; displacement when single wrong nodes spoil the "
                     "strains around them.",
        "filter_quiet": "Where the filters take the noise from. 0 = from each field itself: cracks and buckles then "
                        "count as noise as soon as there are many, and are filtered away. n = from the first n times, "
                        "when the specimen is still nearly unloaded: what is larger than that noise is real and "
                        "stays.\nRecommended: the number of times before the first real load, e.g. 100, with filter "
                        "adaptive or bilateral and outlier limit 0.\nToo small (1 to 5): the noise is uncertain.\n"
                        "Too large: real strain counts as noise.",
        "time_filter": "Filter along the time at each node, before the filter above. Takes out flicker between "
                       "times.\nRecommended: mean with 2 times before / after; none for fast events.",
        "time_half": "Times before and after used by the time filter: 2 = 5 times. Fewer at the ends and next to a "
                     "pause.\nRecommended: 2, much shorter than a load cycle.\nToo small: flicker remains.\n"
                     "Too large: load peaks become lower.",
        "hold_min": "Fewest times (photos of the reference camera) that count as a hold.\nRecommended: 8 or more; "
                    "20 to 40 photos make the noise several times smaller.\nToo small: slow loading is taken for a "
                    "hold and the median is hardly better than one photo.\nToo large: short holds are missed.",
        "hold_tol": "Largest motion (mm) during a hold, of the tenth of the nodes that move most, from the median of "
                    "the hold so far.\nRecommended: 0.4; about 3 times the noise plus the creep during a hold.\n"
                    "Too small: a hold is cut into pieces or missed.\nToo large: times while the load still changes "
                    "are mixed in (see the drift in the message).",
        "hold_gap": "Longest pause (s) between two times of the same hold.\nRecommended: 3 times the photo interval, "
                    "6 s for 2 s photos.\nToo small: one lost photo cuts a hold in two.\nToo large: states before and "
                    "after a pause are mixed when they look alike.",
    }
    PINS = [("in", "cam_params", "Calibration (C, 17 + n) with poses. Needed to compute and to draw on photos."),
            ("in", "img_pts_1..3", "(S, C, N, 2) image points of each mesh at common times: Time Resample "
                                   "img_pts_1..3. Not needed with result files."),
            ("in", "img_pts_0_1..3", "Optional: (C, N, 2) image points of the undeformed state, Surface Mesh Matcher "
                                     "imgPts. Without it the first time at which all cameras see the "
                                     "surface is the undeformed state."),
            ("in", "grid_shape_1..3", "Rows, cols of each mesh."),
            ("in", "t", "(S,) times in seconds: Time Resample 't'."),
            ("in", "tracks", COMMON_PINS["tracks"]), ("in", "photo_t", COMMON_PINS["photo_t"]),
            ("in", "names", COMMON_PINS["names"]),
            ("out", "image", "The picture last drawn, RGB (e.g. for Image Save)."),
            ("out", "disp_1..3", "(S, R, K, 3) displacement in X, Y, Z of each mesh, NaN = none. Not filtered."),
            ("out", "strain_1..3", "(S, R, K, 3) strains euu, evv, guv of each mesh (1 = 100 %). Not "
                                    "filtered."),
            ("out", "t", "(S,) times of the fields in seconds.")]

    def __init__(self, node_id, canvas):
        super().__init__(node_id, canvas)
        self._f: list = []                           # FieldFile per mesh
        self._d: dict = {}
        self._loaded = None
        self._seen: tuple = ()
        self._quiet: dict = {}                       # noise of the first times

    def get_pin_schema(self) -> PinSchema:
        r = range(1, N_SETS + 1)
        ins = [PinDef("cam_params", PinType.ARRAY, "camParams", optional=True)]
        ins += [PinDef(f"img_pts_{i}", PinType.ARRAY, f"img_pts_{i}", optional=True) for i in r]
        ins += [PinDef(f"img_pts_0_{i}", PinType.ARRAY, f"img_pts_0_{i}", optional=True) for i in r]
        ins += [PinDef(f"grid_shape_{i}", PinType.ARRAY, f"grid_shape_{i}", optional=True) for i in r]
        ins += [PinDef("t", PinType.ARRAY, "t", optional=True), PinDef("tracks", PinType.ANY, "tracks", optional=True),
                PinDef("photo_t", PinType.ARRAY, "photo_t", optional=True),
                PinDef("names", PinType.STRING, "names", optional=True)]
        outs = [PinDef("image", PinType.IMAGE, "image")]
        outs += [PinDef(f"disp_{i}", PinType.ARRAY, f"disp_{i}") for i in r]
        outs += [PinDef(f"strain_{i}", PinType.ARRAY, f"strain_{i}") for i in r]
        return PinSchema(inputs=ins, outputs=outs + [PinDef("t", PinType.ARRAY, "t")])

    # ── inputs, files ─────────────────────────────────────────────────────
    def result_paths(self, n: int) -> list:
        lines = [ln for ln in self._vars["files"].get().splitlines() if ln.strip()]
        return [self._abs(ln) for ln in lines] if lines else [
            self.default_file(f"fields_{i + 1}.npz") for i in range(n)]

    def _open_files(self) -> None:
        paths = self.result_paths(N_SETS)
        if not self._vars["files"].get().strip():
            paths = [p for p in paths if os.path.isfile(p)]
        key = tuple((p, os.path.getmtime(p)) for p in paths if os.path.isfile(p))
        if len(key) < len(paths):
            raise ValueError("result file not found: " + next(p for p in paths if not os.path.isfile(p)))
        if key == self._loaded:
            return
        f = [sf.FieldFile(p) for p in paths]
        if len({len(x.t) if x.t is not None else x.S for x in f}) > 1:
            raise ValueError("the result files have different numbers of times")
        self._f, self._loaded = f, key
        self.new_data()

    def compute(self, inputs: dict) -> dict:
        self._last_inputs = dict(inputs)
        try:
            seen = tuple(id(v) for _k, v in sorted(inputs.items())) + (self._vars["timeline_csv"].get(),)
            if seen != self._seen:
                ts = inputs.get("tracks")
                ts = ts if isinstance(ts, dict) and "cams" in ts else None
                cams = sf.cams_of(inputs["cam_params"]) if inputs.get("cam_params") is not None else []
                names = [str(n) for n in ts["names"]] if ts else []
                names += [f"camera {c + 1}" for c in range(len(names), max(len(cams), 1))]
                self._d = {"cams": cams, "names": names[:max(len(cams), 1)],
                           "look": sf.PhotoLookup(ts, self.photo_times(inputs) if ts else None)}
                self._keep, self._seen = list(inputs.values()), seen
                self.new_data()
            self._open_files()
        except Exception as e:                                       # noqa: BLE001
            self._f, self._loaded = [], None
            self._error(e)
            return {}
        if not self._f:
            self._face_var.set("no fields yet\n(inspector: Compute fields)")
            self.set_status("idle", "#888888")
            return {}
        S = self.n_rows(0)
        self._face_var.set(f"{len(self._f)} mesh(es), {sum(self.set_sizes())} points\n{S} times")
        self.set_status("ok", "#2f6b3b")
        out = {"image": self.picture_rgb(), "t": self._f[0].t}
        for i, f in enumerate(self._f[:N_SETS]):
            out[f"disp_{i + 1}"] = f["disp"]
            if all(k in f for k in ("euu", "evv", "guv")):
                if self.cached(("out", i, self._version), lambda f=f: np.stack(
                        [f[k] for k in ("euu", "evv", "guv")], -1), keep=60) is not None:
                    out[f"strain_{i + 1}"] = self._cache[("out", i, self._version)]
        return out

    def run_fields(self, headless: bool = False):
        """Compute displacement and strain of all times and save them."""
        self._sync_texts()
        inp = self._last_inputs
        if inp.get("cam_params") is None or inp.get("img_pts_1") is None:
            raise ValueError("connect camParams and img_pts_1 (Time Resample)")
        cams = sf.cams_of(inp["cam_params"])
        gate, nu = self._num("gate", 0.01), self._num("nu", 0, 0.5)
        half, step = self._num("half", 1, 20, integer=True), self._num("step", 1, integer=True)
        sets = []
        for i in range(1, N_SETS + 1):
            p, g = inp.get(f"img_pts_{i}"), inp.get(f"grid_shape_{i}")
            if p is None:
                continue
            p = np.asarray(p, float)
            p = p[None] if p.ndim == 3 else p
            if p.ndim != 4 or p.shape[1] != len(cams) or p.shape[3] != 2:
                raise ValueError(f"img_pts_{i}: (S, C, N, 2) with C = {len(cams)}; got {p.shape}")
            if g is None:
                raise ValueError(f"connect grid_shape_{i}: strain needs the rows and columns of the mesh")
            g = tuple(int(round(float(v))) for v in np.asarray(g, float).ravel()[:2])
            if g[0] * g[1] != p.shape[2]:
                raise ValueError(f"grid_shape_{i} = {g} does not fit {p.shape[2]} points")
            p0 = inp.get(f"img_pts_0_{i}")
            p0 = p[sf.first_complete(p)] if p0 is None else np.asarray(p0, float)
            if p0.shape != p.shape[1:]:
                raise ValueError(f"img_pts_0_{i} must be {p.shape[1:]}; got {p0.shape}")
            sets.append((p[::step], p0, g))
        S = len(sets[0][0])
        if any(len(s[0]) != S for s in sets):
            raise ValueError("the meshes have different numbers of times")
        t = inp.get("t")
        t = np.asarray(t, float).ravel()[::step] if t is not None else np.arange(S, dtype=float)
        if len(t) != S:
            raise ValueError("t does not have one value per time of img_pts_1")
        lines = [ln for ln in self._vars["files"].get().splitlines() if ln.strip()]
        if lines and len(lines) != len(sets):
            raise ValueError(f"'result files' names {len(lines)} file(s) for {len(sets)} meshes: empty the field to "
                             "use new files next to the project")
        paths = self.result_paths(len(sets))
        if lines and not headless and any(os.path.isfile(p) for p in paths):
            from tkinter import messagebox
            if not messagebox.askyesno(self.DISPLAY_NAME, "Replace the existing result files?\n" + "\n".join(paths),
                                       parent=self._dlg_parent()):
                return None

        def work(job):
            res = []
            for i, (p, p0, g) in enumerate(sets):
                def prog(d, n, i=i):
                    if job is not None:
                        job.step(i * n + d, len(sets) * n, f"displacement, mesh {i + 1}, time {d}/{n}")
                r = sf.displacement(cams, p0, p, gate, prog)
                f = {k: r[k].reshape((S,) + g + r[k].shape[2:]) for k in ("disp", "n_cam", "resid_px", "cam_bits")}
                f["X0"] = r["X0"].reshape(*g, 3)
                f["gauge_nodes"] = np.array(2 * half)
                parts = []
                for a in range(0, S, 100):
                    if job is not None:
                        job.check()
                    parts.append(sf.strain(f["X0"], f["disp"][a:a + 100], half, nu=nu,
                                           min_pts=max(6, int(np.ceil(0.6 * (2 * half + 1) ** 2)))))
                f.update({k: np.concatenate([q[k] for q in parts]) for k in sf.STRAINS})
                res.append(f)
            for f in self._f:                                        # Windows: an open file cannot be replaced
                f.close()
            self._f, self._loaded = [], None
            for path, f in zip(paths, res):
                sf.save_fields(path, t, f)
            return paths

        def done(_p):
            if headless:
                self.compute(inp)
            else:
                self._recompute()
                self.draw()
        if headless:
            done(work(None))
            return paths
        run_job(self, f"{self.DISPLAY_NAME}: compute", work, done)
        return None

    def _recompute(self) -> None:
        if self._request_downstream:
            self._push()
        else:
            self.compute(self._last_inputs)

    def _load(self) -> None:
        p = self.ask_open_filenames("fields", parent=self._dlg_parent(), filetypes=[("field results", "*.npz")])
        if p:
            self._vars["files"].set("\n".join(self._rel(q) for q in p))
            t = self._texts["files"]
            t.delete("1.0", "end")
            t.insert("1.0", self._vars["files"].get())
            self._recompute()
            self.draw()

    # ── inspector ─────────────────────────────────────────────────────────
    def build_extra(self, f) -> None:
        import tkinter as tk
        T, V = self.MY_TIPS, self._vars
        f.section("Fields", "Compute the fields from the image points, or load result files.")
        for key, label in (("gate", "gate px"), ("half", "half window nodes"), ("nu", "nu (thickness)"),
                           ("step", "every n-th time")):
            f.entry(label, V[key], T[key])
        tk.Label(f.parent, text="result files (one per mesh)", font=("Arial", 8)).grid(
            row=f.row, column=0, columnspan=3, sticky="w")
        f.row += 1
        self._texts["files"] = f.text(V["files"], T["files"], height=3)
        f.buttons([("Compute fields", lambda: self._safe(self.run_fields),
                    "Displacement and strain of all times from img_pts_1..3, in the background; saved to the result "
                    "files."),
                   ("Load files ...", lambda: self._safe(self._load), "Choose the result files, one per mesh.")])
        f.section("Filter", "Takes the grain out of the displacement and strain fields.")
        f.combo("filter", V["filter"], ff.FILTERS, T["filter"], self.draw).configure(width=18)
        for key, label in (("filter_half", "filter half window"), ("filter_strength", "strength"),
                           ("filter_outlier", "outlier limit")):
            f.entry(label, V[key], T[key], on_enter=self.draw)
        f.combo("filter on", V["filter_on"], FILTER_ON, T["filter_on"], self.draw).configure(width=18)
        f.entry("noise from first times", V["filter_quiet"], T["filter_quiet"], on_enter=self.draw)
        f.combo("time filter", V["time_filter"], ff.TIME_FILTERS, T["time_filter"], self.draw).configure(width=18)
        f.entry("times before/after", V["time_half"], T["time_half"], on_enter=self.draw)
        f.buttons([("Compare filters", lambda: self._safe(self._compare),
                    "The shown quantity and time with every filter side by side, all with the same colours. 'Draw' "
                    "goes back."),
                   ("Save filtered ...", lambda: self._safe(self._ask_filtered),
                    "Write filtered copies of the result files into a folder, all times, in the background. The "
                    "originals stay as they are.")])
        f.section("Held load", "One result per load hold: the median of all its photos.")
        for key, label in (("hold_min", "photos per hold"), ("hold_tol", "hold tolerance mm"),
                           ("hold_gap", "hold gap s")):
            f.entry(label, V[key], T[key])
        f.buttons([("Save hold medians ...", lambda: self._safe(self._ask_holds),
                    "Find the holds, take the median displacement of each and compute its strain; writes one file per "
                    "mesh with one time per hold into a folder, in the background. The originals stay as they are.")])

    # ── data ──────────────────────────────────────────────────────────────
    def n_cams(self) -> int:
        return max(1, len(self._d.get("cams", []))) if self._f else 0

    def cam_names(self) -> list:
        return self._d["names"]

    def n_rows(self, c: int) -> int:
        return 0 if not self._f else len(self._f[0].t) if self._f[0].t is not None else self._f[0].S

    def row_time(self, c: int, k: int):
        t = self._f[0].t
        return None if t is None else float(t[k])

    def mesh_shapes(self) -> list:
        return [tuple(f.shape) for f in self._f]

    def set_sizes(self) -> list:
        return [f.shape[0] * f.shape[1] for f in self._f]

    def same_for_all_cameras(self, key: str) -> bool:
        return True

    def _axes(self) -> list:
        return self.cached(("axes", self._version), lambda: [sf.surface_axes(f.X0) for f in self._f], keep=60)

    def _strain(self, f, k: int, key: str):
        if key in f:
            return np.asarray(f[key][k], float)
        if not all(q in f for q in ("euu", "evv", "guv")):
            raise ValueError(f"{os.path.basename(f.path)} has no {key}")
        a, b, g = (np.asarray(f[q][k], float) for q in ("euu", "evv", "guv"))
        r = np.hypot((a - b) / 2, g / 2)
        if key == "eeq":                                             # as in the engine, nu = 0.5
            return np.sqrt(4 / 3 * (a * a + b * b + a * b + g * g / 4))
        return {"e1": (a + b) / 2 + r, "e2": (a + b) / 2 - r, "gmax": 2 * r}[key]

    # ── filters ───────────────────────────────────────────────────────────
    def extra_cfg(self, cfg: dict) -> None:
        for key, names in (("filter", ff.FILTERS), ("time_filter", ff.TIME_FILTERS), ("filter_on", FILTER_ON)):
            if cfg[key] not in names:
                raise ValueError(f"unknown {key.replace('_', ' ')} '{cfg[key]}'")
        cfg.update(filter_half=self._num("filter_half", 1, 10, integer=True),
                   filter_strength=self._num("filter_strength", 0.01, 100),
                   filter_outlier=self._num("filter_outlier", 0, 1000),
                   filter_quiet=self._num("filter_quiet", 0, 1e6, integer=True),
                   time_half=self._num("time_half", 1, 100, integer=True),
                   half=self._num("half", 1, 20, integer=True), nu=self._num("nu", 0, 0.5))

    @staticmethod
    def filter_key(cfg: dict) -> tuple:
        """The filter settings that matter; () = not filtered."""
        a = () if cfg["filter"] == "none" else (cfg["filter"], cfg["filter_half"], cfg["filter_strength"],
                                                cfg["filter_outlier"])
        b = () if cfg["time_filter"] == "none" else (cfg["time_filter"], cfg["time_half"])
        return () if not a and not b else (a, b, cfg["filter_on"], cfg["filter_quiet"], cfg["half"],
                                            cfg["nu"])

    def data_key(self, cfg: dict) -> tuple:
        key = cfg["quantity"]
        return super().data_key(cfg) + (() if key in ("resid_px", "n_cam") else self.filter_key(cfg))

    def filter_name(self, cfg: dict) -> str:
        if cfg["quantity"] in ("resid_px", "n_cam") or not self.filter_key(cfg):
            return ""
        out = []
        if cfg["filter"] != "none":
            w = 2 * cfg["filter_half"] + 1
            out.append(cfg["filter"] + ("" if cfg["filter"] in ("outliers only", "total variation") else f" {w}x{w}"))
        if cfg["time_filter"] != "none":
            out.append(f"{cfg['time_filter']} of {2 * cfg['time_half'] + 1} times")
        return "filter: " + " + ".join(out) + (" (displacement)" if cfg["quantity"] in STRAIN_KEYS and
                                               cfg["filter_on"] == FILTER_ON[1] else "")

    def titles(self, cfg: dict, k: int, tail: str = "") -> tuple:
        head, sub = super().titles(cfg, k, tail)
        return head, "    ".join(p for p in (sub, self.filter_name(cfg)) if p)

    def _base(self, i: int, j: int, what: str) -> np.ndarray:
        """(R, K, 3) of mesh i at row j as measured."""
        f = self._f[i]
        if what == "disp":
            return np.asarray(f["disp"][j], float)
        if any(q not in f for q in BASE):
            raise ValueError(f"{os.path.basename(f.path)} has no {BASE[0]}, {BASE[1]}, {BASE[2]} to filter")
        return np.stack([np.asarray(f[q][j], float) for q in BASE], -1)

    def _in_time(self, cfg: dict, i: int, k: int, what: str) -> np.ndarray:
        """Row k after the time filter only."""
        if cfg["time_filter"] == "none":
            return self._base(i, k, what)
        rows = ff.time_window(k, self.n_rows(0), cfg["time_half"], self._f[0].t)
        sigma = self._quiet_noise(cfg, i, what, False) if cfg["time_filter"] == "adaptive" else None
        return ff.filter_time(np.stack([self._base(i, j, what) for j in rows]), cfg["time_filter"], sigma)

    def _quiet_noise(self, cfg: dict, i: int, what: str, timed: bool = True):
        """(m,) noise of mesh i in the first times, after the time filter if timed; None = from each field."""
        n = min(cfg["filter_quiet"], self.n_rows(0))
        if not n:
            return None
        c = cfg if timed else dict(cfg, time_filter="none")
        key = (self._version, n, i, what, *((c["time_filter"], c["time_half"]) if c["time_filter"] != "none" else ()))
        if key not in self._quiet:
            a = [self._in_time(c, i, k, what) for k in np.unique(np.linspace(0, n - 1, 12).astype(int))]
            a = [v for v in a if np.isfinite(v).any() and np.nanmax(np.abs(v)) > 0]     # not the undeformed state itself
            if not a:
                raise ValueError(f"no values in the first {n} times to take the noise from")
            self._quiet[key] = np.median([ff.noise(v) for v in a], 0)
        return self._quiet[key]

    def _filtered(self, cfg: dict, i: int, k: int, what: str) -> np.ndarray:
        """(R, K, 3) of mesh i: 'disp' (mm) or 'strain' (euu, evv, guv), filtered."""
        def get():
            v = self._in_time(cfg, i, k, what)
            if cfg["filter"] == "none":
                return v
            fn = ff.filter_displacement if what == "disp" else ff.filter_field
            return fn(v, cfg["filter"], cfg["filter_half"], cfg["filter_strength"], cfg["filter_outlier"],
                      self._quiet_noise(cfg, i, what))
        return self.cached(("filtered", self._version, self.filter_key(cfg), i, k, what), get, keep=60)

    def _filtered_strain(self, cfg: dict, i: int, k: int) -> dict:
        """All strains of mesh i from the filtered base."""
        if cfg["filter_on"] == FILTER_ON[1]:
            n = (2 * cfg["half"] + 1) ** 2
            f = self._f[i]
            q = sf.strain(f.X0, self._filtered(cfg, i, k, "disp"), cfg["half"], max(6, int(np.ceil(0.6 * n))),
                          cfg["nu"], self._axes()[i])
            if "euu" in f:                                           # no values where the file has none
                miss = ~np.isfinite(f["euu"][k])
                q = {key: np.where(miss, np.nan, v) for key, v in q.items()}
            return q
        return sf.derived_strains(*np.moveaxis(self._filtered(cfg, i, k, "strain"), -1, 0), cfg["nu"])

    def compare(self, cfg: dict, k: int) -> np.ndarray:
        """Picture: the shown quantity at row k with every filter (BGR)."""
        if cfg["quantity"] in ("resid_px", "n_cam"):
            raise ValueError("choose a displacement or a strain: this quantity is not filtered")
        if cfg["view"] not in ("photo", "flat"):
            raise ValueError("choose the photo or the flat view")
        q = self.QUANTITIES[cfg["quantity"]]
        base = dict(cfg, filter="none", time_filter="none", stat="this time")
        lo, hi = self.colour_range(base)
        w = max(100, int(cfg["width"] * 0.6))
        tiles = []
        for name in ff.FILTERS:
            c = dict(cfg, filter=name, stat="this time", vmin=lo, vmax=hi, width=w)
            v, e, left = self.values(c, k)[0], 0, []
            for n, g in zip(self.set_sizes(), self.mesh_shapes()):
                left.append((n, float(ff.noise(v[e:e + n].reshape(*g, 1))[0])))
                e += n
            grain = sum(n * s for n, s in left) / e
            p = self.panel(c, k)
            tiles.append(fr.compose(p["img"], name, subtitle=f"grain {fr.number(grain)} {q.unit}"))
        cols = 5
        tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
        img = np.vstack([np.hstack(tiles[a:a + cols]) for a in range(0, len(tiles), cols)])
        bar = fr.colour_bar(img.shape[0], lo, hi, p["cmap"], q.unit)
        head, sub = FieldViewNode.titles(self, dict(cfg, stat="this time"), k)
        n = 2 * cfg["filter_half"] + 1
        sub += f"    window {n}x{n}, strength {fr.number(cfg['filter_strength'])}, on {cfg['filter_on']}"
        if cfg["time_filter"] != "none":
            sub += f", all with time {cfg['time_filter']}"
        return fr.compose(img, head, bar, None, sub)

    def _compare(self) -> None:
        cfg = self.cfg()
        self._show_picture(self.compare(cfg, self.row(cfg["c"])))

    def save_filtered(self, folder: str, headless: bool = False):
        """Filtered copies of the result files, all times."""
        cfg = self.cfg()
        if not self.filter_key(cfg):
            raise ValueError("choose a filter first")
        paths = [os.path.join(folder, os.path.splitext(os.path.basename(f.path))[0] + "__filtered.npz")
                 for f in self._f]
        if len(set(paths)) < len(paths):
            raise ValueError("two result files have the same name")
        if any(os.path.exists(a) and any(os.path.samefile(a, f.path) for f in self._f) for a in paths):
            raise ValueError("choose another folder: a loaded file would be replaced")
        if not headless and any(os.path.isfile(p) for p in paths):
            from tkinter import messagebox
            if not messagebox.askyesno(self.DISPLAY_NAME, "Replace the existing files?\n" + "\n".join(paths),
                                       parent=self._dlg_parent()):
                return None
        files, S = list(self._f), self.n_rows(0)
        note = self.filter_name(dict(cfg, quantity="euu"))

        def work(job):
            for i, f in enumerate(files):
                out = {"X0": f.X0, "filter": np.array(note)}
                out.update({q: f[q] for q in ("n_cam", "resid_px", "cam_bits", "gauge_nodes") if q in f})
                strains = cfg["filter_on"] == FILTER_ON[1] or all(q in f for q in BASE)
                out["disp"] = np.empty((S, *f.shape, 3), np.float32)
                if strains:
                    out.update({q: np.empty((S, *f.shape), np.float32) for q in sf.STRAINS})
                for k in range(S):
                    out["disp"][k] = self._filtered(cfg, i, k, "disp")
                    if strains:
                        for q, v in self._filtered_strain(cfg, i, k).items():
                            out[q][k] = v
                    if job is not None:
                        job.step(i * S + k + 1, len(files) * S, f"mesh {i + 1}, time {k + 1}/{S}")
                sf.save_fields(paths[i], self._f[0].t if self._f[0].t is not None else np.arange(S), out)
            return paths
        if headless:
            return work(None)
        run_job(self, f"{self.DISPLAY_NAME}: filter", work, lambda p: self._info_var.set("saved\n" + "\n".join(p)))
        return None

    def save_holds(self, folder: str, headless: bool = False):
        """Median of every hold (unfiltered) and its strain, one file per mesh."""
        if not self._f:
            raise ValueError("compute or load the fields first")
        n_min, tol = self._num("hold_min", 2, integer=True), self._num("hold_tol", 1e-6)
        gap, half, nu = self._num("hold_gap", 1e-6), self._num("half", 1, 20, integer=True), self._num("nu", 0, 0.5)
        files = list(self._f)
        paths = [os.path.join(folder, os.path.splitext(os.path.basename(f.path))[0] + "__holds.npz") for f in files]
        if len(set(paths)) < len(paths):
            raise ValueError("two result files have the same name")
        if any(os.path.exists(a) and any(os.path.samefile(a, f.path) for f in files) for a in paths):
            raise ValueError("choose another folder: a loaded file would be replaced")
        if not headless and any(os.path.isfile(p) for p in paths):
            from tkinter import messagebox
            if not messagebox.askyesno(self.DISPLAY_NAME, "Replace the existing files?\n" + "\n".join(paths),
                                       parent=self._dlg_parent()):
                return None
        t = files[0].t
        min_pts = max(6, int(np.ceil(0.6 * (2 * half + 1) ** 2)))

        def work(job):
            if job is not None:
                job.step(0, len(files) + 1, "finding the holds")
            sig = sf.motion_signal(np.concatenate([f["disp"].reshape(len(f["disp"]), -1, 3) for f in files], 1))
            holds = sf.find_holds(t, sig, n_min, tol, gap)
            if not holds:
                raise ValueError(f"no hold with {n_min} or more photos found: were the photos of the holds tracked? "
                                 "Otherwise a larger 'hold tolerance' or 'hold gap' may help")
            count = np.array([len(h) for h in holds])
            note = [f"{len(holds)} holds, {int(np.median(count))} photos each (median)"]
            for i, (f, path) in enumerate(zip(files, paths)):
                if job is not None:
                    job.step(i + 1, len(files) + 1, f"mesh {i + 1} of {len(files)}")
                D, axes = f["disp"], sf.surface_axes(f.X0)
                M = sf.hold_median(D, holds)
                odd, even = (sf.strain(f.X0, sf.hold_median(D, [h[q::2] for h in holds]), half, min_pts, nu, axes)["guv"]
                             for q in (0, 1))
                a, b = (sf.hold_median(D, [h[s] for h, s in zip(holds, part)]) for part in (
                    [np.s_[:len(h) // 2] for h in holds], [np.s_[len(h) // 2:] for h in holds]))
                noise = sf.split_half_noise(odd, even)
                size = np.linalg.norm(b - a, axis=-1)
                drift = float(np.nanmedian(size)) if np.isfinite(size).any() else np.nan
                out = {"X0": f.X0, "disp": M, "drift": b - a, "n_photos": count, "gauge_nodes": np.array(2 * half),
                       "noise_guv": np.array(noise), **sf.strain(f.X0, M, half, min_pts, nu, axes)}
                times = t if t is not None else np.arange(len(D), dtype=float)
                sf.save_fields(path, [np.median(times[h]) for h in holds], out)
                note.append(f"mesh {i + 1}: noise of guv {100 * noise:.3g} %, drift in a hold {drift:.3g} mm")
            return "\n".join(note + ["saved"] + paths)
        if headless:
            self._info_var.set(work(None))
            return paths
        run_job(self, f"{self.DISPLAY_NAME}: hold medians", work, self._info_var.set)
        return None

    def _ask_holds(self) -> None:
        from tkinter import filedialog
        p = filedialog.askdirectory(parent=self._dlg_parent(), title="Folder for the hold medians",
                                    initialdir=os.path.dirname(self._f[0].path) if self._f else None)
        if p:
            self.save_holds(p)

    def _ask_filtered(self) -> None:
        from tkinter import filedialog
        p = filedialog.askdirectory(parent=self._dlg_parent(), title="Folder for the filtered files",
                                    initialdir=os.path.dirname(self._f[0].path) if self._f else None)
        if p:
            self.save_filtered(p)

    def _disp(self, k: int) -> np.ndarray:
        return np.concatenate([np.asarray(f["disp"][k], float).reshape(-1, 3) for f in self._f])

    def _X0(self) -> np.ndarray:
        return np.concatenate([f.X0.reshape(-1, 3) for f in self._f])

    def values(self, cfg: dict, k: int):
        key = cfg["quantity"]
        filtered = bool(self.filter_key(cfg))
        if key in STRAIN_KEYS and filtered:
            return 100 * np.concatenate([self._filtered_strain(cfg, i, k)[key].ravel()
                                         for i in range(len(self._f))]), None
        if key in STRAIN_KEYS:
            return 100 * np.concatenate([self._strain(f, k, key).ravel() for f in self._f]), None
        if key in ("resid_px", "n_cam"):
            if any(key not in f for f in self._f):
                raise ValueError(f"the result files have no {key}")
            v = np.concatenate([np.asarray(f[key][k], float).ravel() for f in self._f])
            return np.where(v > 0, v, np.nan), None
        d = np.concatenate([self._filtered(cfg, i, k, "disp").reshape(-1, 3) for i in range(len(self._f))]
                           ) if filtered else self._disp(k)
        if key == "dmag":
            part, v = d, np.linalg.norm(d, axis=1)
        else:
            if key in ("dX", "dY", "dZ"):
                e = np.tile(np.eye(3)["XYZ".index(key[1])], (len(d), 1))
            else:
                e = np.concatenate([np.tile(A["uvn".index(key[1])], (n, 1))
                                    for (_o, A), n in zip(self._axes(), self.set_sizes())])
            v = (d * e).sum(1)
            part = v[:, None] * e
        return v, self._arrow(cfg, k, part, d)

    def _arrow(self, cfg: dict, k: int, part, d):
        if cfg["view"] == "flat":
            A = np.concatenate([np.tile(A[None, :2], (n, 1, 1)) for (_o, A), n in zip(self._axes(), self.set_sizes())])
            return np.einsum("nij,nj->ni", A, part) * self.flat_signs()
        cams = self._d["cams"]
        if not cams:
            return None
        X = self._X0() + d
        cam = [cams[cfg["c"]]]
        size = max(float(np.nanmax(np.abs(part))) if np.isfinite(part).any() else 1.0, 1e-9)
        h = 1.0 / size                                               # derivative of the projection, short steps
        return (sf.project_all(cam, X + 0.5 * h * part)[0] - sf.project_all(cam, X - 0.5 * h * part)[0]) / h

    def _photo(self, cfg: dict, k: int):
        return self._d["look"].index(cfg["c"], self.row_time(cfg["c"], k), k, self.n_rows(0))

    def photo_points(self, cfg: dict, k: int):
        cams = self._d["cams"]
        if not cams:
            raise ValueError("connect camParams to draw on a photo, or use the flat view")
        d = self._disp(k)
        p = sf.project_all([cams[cfg["c"]]], self._X0() + d)[0]
        return self._d["look"].to_photo(cfg["c"], self._photo(cfg, k), p, cams[cfg["c"]])

    def photo_file(self, cfg: dict, k: int):
        return self._d["look"].path(cfg["c"], self._photo(cfg, k)) if self._d["cams"] else None

    def flat_signs(self) -> tuple:
        return self.cached(("signs", self._version), lambda: sf.flat_signs(
            self._d["cams"], self._X0(), self._main_axes()), keep=60)

    def _main_axes(self) -> np.ndarray:
        """Directions u, v, n of the largest mesh."""
        def get():
            i, e = int(np.argmax(self.set_sizes())), np.cumsum([0, *self.set_sizes()])
            return sf.surface_axes(self._X0()[e[i]:e[i + 1]].reshape(*self.mesh_shapes()[i], 3))[1]
        return self.cached(("main", self._version), get, keep=60)

    def flat_axes(self) -> tuple:
        A, s = self._main_axes(), self.flat_signs()
        return (self.axis_name(A[0], "u"), s[0]), (self.axis_name(A[1], "v"), s[1])

    def flat_points(self, cfg: dict):
        return self.cached(("flat", self._version), lambda: sf.flat_layout(
            self._X0(), self.set_sizes(), self.mesh_shapes(), self.flat_signs()), keep=60)
