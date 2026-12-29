# Recycle bin

Retired code, kept in the repository (with its git history) instead of being deleted.
Nothing here is loaded by the program: the node toolbox only scans `node_editor/nodes/`.

Files keep their original path under `recycle_bin/`, so restoring one is a plain move back.

## Contents

| File | Was | Replaced by |
|---|---|---|
| `node_editor/nodes/calib_nodes.py` | node **Camera Calibration** (`camera_calib`) | **Camera Calibration** (`camera_calibration`, `node_editor/nodes/camera_calibration_node.py`) |
| `node_editor/nodes/chessboard_calibration_node.py` | node **Chessboard Calibration** (`chessboard_calibration`) | the same node (Chessboard tab, *Search settings...*) |
| `tests/test_camera_calib_node.py` | tests of `calib_nodes.py` | — |
| `node_editor/nodes/linalg.py` | nodes **Matrix mult.** (`matmul`), **Matrix inv.** (`inv`) | **Array Algebra** (op matmul / inv) |
| `node_editor/nodes/undistort_node.py` | node **GetOptimalNewCameraMatrix** | **Undistortion** (`new_cmat_out`, `roi`; alpha in its inspector) |
| `node_editor/nodes/counter.py` | node **Counter** | **Scalar Accumulator** (counts trigger events when `value` is not connected) |
| `node_editor/nodes/demo_addition_3_scalars.py`, `demo_3d_cube.py`, `demo_hermite_interpolation.py` | demo nodes | — (dropped) |

Retired 2026-10-21. The helpers the new node still uses were moved, unchanged, to the
active code: corner detection and image ranking to `node_editor/chessboard_detect.py`,
the number-list parser (`7:9`) to `node_editor/chessboard_search.py` (`parse_number_list`).

Retired 2026-12-02: linalg.py, undistort_node.py, counter.py and the three demo nodes.

Projects that contain these retired nodes still open: each is loaded as its replacement
(`NODE_TYPE_ALIASES`; settings converted by the replacement's `convert_legacy`, or by
`node_editor/legacy_calib.py` for the calibration nodes; renamed pins by
`INPUT_PIN_ALIASES` / `OUTPUT_PIN_ALIASES`), and the load report says so. Only the demo
nodes have no replacement: they are reported as an unknown node type and left out.

## Restoring a file

```
git mv recycle_bin/node_editor/nodes/calib_nodes.py node_editor/nodes/calib_nodes.py
git mv recycle_bin/node_editor/nodes/chessboard_calibration_node.py node_editor/nodes/chessboard_calibration_node.py
git mv recycle_bin/tests/test_camera_calib_node.py tests/test_camera_calib_node.py
```

`chessboard_calibration_node.py` imports `CALIB_FLAG_TIPS` from `calib_nodes.py`, so restore
both together.

## Retiring a file

Move it with `git mv` (not a plain move or delete) to the same path under `recycle_bin/`,
add a row to the table above, and check that nothing active still imports it
(`grep -rn "<module name>" node_editor tests`).
