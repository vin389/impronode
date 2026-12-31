# ImPro node editor -- conventions for nodes and pins

Every node follows these rules, so nodes connect without converters and a
graph means the same thing everywhere. New nodes follow them; older nodes
are brought in line step by step (the "Existing nodes" notes say what is
still to do). Tests: `tests/test_trigger_convention.py`,
`tests/test_samples_load.py`.

## 1. Pin names

* `snake_case`, short, from the vocabulary below -- the same name for the
  same kind of data in every node.
* One pin carries one quantity. Several cameras / curves / sets go into ONE
  pin with a leading axis (section 4), not into numbered copies.
* Where numbered pins remain, the number is a suffix `name_1`, `name_2` ...

| name          | meaning                                              | shape / type                 |
|---------------|------------------------------------------------------|------------------------------|
| `image`       | one image, RGB (or grey) uint8                       | IMAGE (H, W[, 3])            |
| `images`      | several images                                       | list, or (C, H, W[, 3])      |
| `files`       | image / video file paths                             | STRING / list of paths       |
| `img_size`    | image size                                           | (2,) = [width, height]       |
| `cam_params`  | all parameters of a camera (section 3)               | (17 + n,) or (C, 17 + n)     |
| `obj_pts`     | 3D object / world points                             | (N, 3), NaN = unknown        |
| `img_pts`     | measured image points                                | (N, 2), NaN = not seen       |
| `proj_pts`    | projected image points                               | (N, 2)                       |
| `points`      | general 2D points (picked, tracked)                  | (N, 2)                       |
| `rvec`, `tvec`| one pose, X_cam = R(rvec) X_world + tvec             | (3, 1)                       |
| `t`, `dt`     | time stamps / time step, seconds                     | (N,) / SCALAR                |
| `signal`      | samples of a signal at `t`                           | (N,) or (N, k)               |
| `trig`        | input: run / do it once per trigger event            | TRIGGER                      |
| `reset`       | input: reset once per trigger event                  | TRIGGER                      |
| `trigger`, `*_done` | output: trigger events                         | TRIGGER                      |
| `names`       | names of rows / cameras                              | STRING (one per line) / list |

An output that has the same meaning as an input gets `_out`
(`image_out`, `new_cmat_out`).

## 2. Triggers

A TRIGGER value is an **event number**.

* A source counts its events 1, 2, 3 ... and never goes back to 0
  (`BaseNode.next_trigger(pin)`; `BaseNode.last_trigger(pin)` when nothing
  new happened). One push per event.
* A consumer reacts **once per new value**: `if self.triggered(inputs, "trig"):`.
  `triggered` is true when the value is "on" (not None / 0 / False / "" /
  "off") and differs from the value seen last time.
* So a recompute for another reason (the same number again) never repeats
  an event, and an old 1 -> 0 pulse source still works (0 = no event).
* Never use the level (`bool(value)`) of a trigger, and never compare with a
  fixed 1.0: an event-number source stays non-zero.

Existing nodes: all trigger inputs use `triggered`; Trigger, Batch Runner,
Image Sequence, Image Save, Array Accumulator and Point Tracking send event
numbers.

## 3. Camera parameters: `cam_params`

All parameters of one camera in ONE float64 vector (`node_editor/cam_params.py`,
`pack` / `unpack` / `stack` / `split`):

    0      1       2..4   5..7   8..16              17 ..
    width  height  rvec   tvec   K (3 x 3, by row)  distortion (n = 4, 5, 8, 12 or 14)

* The image size is part of the camera (K means nothing without it).
* Several cameras: (C, 17 + n_max), one row per camera, shorter distortion
  padded with zeros; a row of NaN = a camera without parameters; NaN rvec /
  tvec = a camera without a pose.
* **The distortion is never cut before its last non-zero coefficient.** It
  is variable (k1 k2 p1 p2 k3 k4 k5 k6 s1 s2 s3 s4 tau_x tau_y) and usually
  short; missing coefficients are zero. `pack` / `stack` keep it whole,
  `unpack` drops only trailing zeros (to the shortest OpenCV length 4 / 5 /
  8 / 12 / 14 that keeps every non-zero value, at least 5). No code may
  slice it to a fixed length (`[:5]`, `reshape(8)` ...). A solve whose
  model is shorter than given non-zero initial values says so in its report;
  'Input pins -> initial' widens the model to the last non-zero value.
  Test: `tests/test_cam_params_nodes.py`.
* Nodes take a `cam_params` input (several cameras: one row each). Helper:
  `inputs = cam_params.fill_inputs(inputs[, row, suffix])` fills `cmat`,
  `dvec`, `rvec`, `tvec`, `img_size` (+ suffix) from it; a separately
  connected pin wins (e.g. intrinsics from cam_params, the pose of each
  frame from `rvec` / `tvec`). The separate pins stay for old projects.
  Camera Params Convert converts between the two forms.

Nodes with a `cam_params` input: Solve PnP, Fine Sync, Project Points, Undistortion,
Triangulation (rows 0 / 1, or C cameras with `img_pts` (C, N, 2)), Stereo
Sync (rows 0 / 1), Structural Mesh Viewer, Camera Layout Viewer (rows 0 / 1),
Camera Calibration (`cam_params_in`). Outputs: Camera Calibration,
Camera Calibration 2, Solve PnP, Image/Data Simulator (`cam_params`).

## 4. Several cameras (or curves, sets ...)

* ONE pin, leading axis = camera: `img_pts` (C, N, 2), `cam_params` (C, 17 + n),
  `images` list of C images. Names of the cameras: a `names` pin.
* Rows are ALIGNED: row k is the same point in every camera; a point a camera
  does not see is NaN there.
* Data that is not aligned (each camera has its own, differently long rows)
  is a list with one entry per camera (pin type ANY), e.g. Camera
  Calibration 2's per-camera `obj_pts`, `img_pts`, `pt_err`.
* An input that accepts several cameras also accepts ONE item = camera 1.

Existing nodes with numbered per-camera pins (`img_1` ... `img_6`,
`files_1` ..., `cmat1` / `cmat2` ...) are to be changed when they are
reworked.

## 5. Values

* Missing numbers inside arrays: NaN. `None` means "the pin has no value".
* Image coordinates (u, v): pixels, OpenCV convention -- (0, 0) is the
  CENTRE of the top-left pixel; pixel k covers k - 0.5 .. k + 0.5.
* Images: RGB (or grey) uint8, (H, W[, 3]).
* Time in seconds; angles in rvec in radians, angles shown to the user in
  degrees; lengths in the user's unit (stated in the node).

## 6. Renaming and retiring (old projects must open)

* A renamed node keeps its former type names in `NODE_TYPE_ALIASES`.
* A renamed pin: `INPUT_PIN_ALIASES` / `OUTPUT_PIN_ALIASES` = {old: new};
  `{old: None}` = the pin is gone -- its links are dropped and listed in the
  load report.
* A retired node whose settings do not fit its replacement: a converter
  (e.g. `node_editor/legacy_calib.py` for camera_calib and
  chessboard_calibration -> Camera Calibration) used in the replacement's
  `set_params`; the node sets `legacy_from` / `legacy_notes`, the load
  report shows them, and the original file is copied to
  `<name>.before-conversion.xlsx` before it is first overwritten.
* A node type retired into another one: the replacement lists it in
  `NODE_TYPE_ALIASES` and converts its settings in the classmethod
  `convert_legacy(old_type, params) -> (params, notes)` (None = nothing to
  convert); the file moves to `recycle_bin/` (see its README).
* `HIDDEN_IN_TOOLBOX = True`: the node still loads old projects but is not
  offered for new graphs (e.g. Camera Calibration: Camera Calibration 2
  with one camera does the same).
* `tests/test_samples_load.py` opens every project in `samples/`: none may
  lose a node or a link.

## 7. File paths

* In the project file every path is RELATIVE to the folder of the .xlsx, so
  the project and its data can be moved together. Only a path on another
  drive stays absolute. Module: `node_editor/project_paths.py`.
* `project_io.save_project` / `load_project` do this for all nodes: a node
  may keep absolute paths in its params and gets absolute paths back. The
  converted strings are listed in the params under `$relative_paths` (added
  on save, removed on load). String arrays stored with
  `project_data.put_array(s)` are treated the same way.
* Whole strings (or whole lines of a text) are recognized as paths, not a
  path inside a sentence and not a dict key: keep paths in values of
  their own.
* A node that stores a relative path itself resolves it against
  `project_context.get_project_directory()`, never the working directory.
* Name such params `file`, `files`, `folder`, `path`, `photos`, `..._csv` ...
  so that File > Find Missing Files... recognizes relative paths too.
  Files a node writes: `result_file`, `fixed_file`, `save_path` (they are not
  reported while only the file, not its folder, is missing).
* Result files follow the same rule, relative to the folder of the result
  file: track sets (`mesh_tracking_engine.save_trackset` / `load_trackset`).
  Read them with `load_trackset`, which returns absolute paths.
* File > Find Missing Files... (`missing_paths_ui.py`) lists the paths of all
  nodes that do not exist and replaces a folder in all of them after a check.
* Test: `tests/test_project_paths.py`.

## 8. Tooltips and help in several languages

* Help > Language of Tooltips and Help switches them (English, Traditional
  Chinese). **Only** tooltips and help texts are translated. Node names, pin
  names, labels, buttons and messages stay English: they are identifiers,
  like variable names. Modules: `i18n.py`, `node_help.py`, `tooltip.py`.
* Write tooltips and `HELP_TEXT` in English in the code, as always; the
  translation is looked up when the text is shown. Never put a translation
  into a node, and never compare or store a translated text.
* For every new or changed text add the translation under `node_editor/locale/`
  (UTF-8):
  * `<lang>/tooltips.json`: `"exact"` {English: translation}; a tooltip made
    with values (f-string) goes into `"templates"`, with `{0}` `{1}` ... for
    the values. A changed English tooltip is a new key; delete the old one.
  * `<lang>/help/<NODE_TYPE>.txt`: translation of `HELP_TEXT`. Its first line
    `#source: <hash>` names the English version; after updating the
    translation, change it to the hash the test prints. Numbered headings keep
    their English words (`4. READING THE PLOTS ...`): buttons jump to them.
  * `<lang>/nodes/<NODE_TYPE>.txt`, **also for `en`**: `[what]` (mathematics,
    logic, geometry, data), `[design]` (why, when to use), and `[in name]` /
    `[out name]` for every pin. Shown by right-click on a node > Help...
* Show help in an inspector with `i18n.insert_help(text_widget, HELP_TEXT,
  self.NODE_TYPE)`, or open the whole window with
  `node_help.show_node_help(parent, self)`.
* Traditional Chinese uses the words common in Taiwan (影像, 影格, 矩陣, 列 =
  row, 欄 = column, 預設, 滑鼠); "Recommended / Too small / Too large" =
  建議 / 太小 / 太大.
* A text without a translation is shown in English.
* Test: `tests/test_i18n.py` lists every missing or outdated translation.
