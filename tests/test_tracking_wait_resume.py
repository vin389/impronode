"""Tracking robustness: waiting for unreachable files, resuming an interrupted
run exactly, autosave + recovery in the Multi-Camera Sync node."""

import os
import threading
import time
import tkinter as tk

import numpy as np
import pytest

from node_editor.nodes.mesh_template_track_node import (
    MATCH_METHODS, FrameSource, _tracking_worker, mesh_centers,
)

CFG = {"template_size": (31, 31), "search_range": (12, 12), "num_levels": 2,
       "match_method": MATCH_METHODS["TM_CCOEFF_NORMED"], "subpixel": True, "min_correlation": 0.3,
       "fine_search_radius": (3, 3), "sidelobe_exclusion_radius": 2}


def _sequence(folder, n=40, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (260, 360)).astype(np.float32), (0, 0), 2.0)
    folder.mkdir()
    paths = []
    for k in range(n):
        dx = 6.0 * np.sin(k / 5.0)
        M = np.float32([[1, 0, dx], [0, 1, 0.5 * dx]])
        img = cv2.warpAffine(tex, M, (360, 260), borderMode=cv2.BORDER_REFLECT)[30:230, 30:330]
        p = str(folder / f"img_{k:04d}.png")
        cv2.imwrite(p, np.clip(img, 0, 255).astype(np.uint8))
        paths.append(p)
    return paths


def _job(paths, ref, update_template, resume=False):
    mesh = mesh_centers(2, 3, 80, 60, 220, 140)
    S = len(paths)
    result = {"points": np.full((S, 2, 3, 2), np.nan), "status": np.zeros((S, 2, 3), np.uint8),
              "confidence": np.full((S, 2, 3), np.nan), "filled": np.zeros(S, dtype=bool)}
    job = {"source": FrameSource("images", paths), "seq": list(range(S)), "mesh_pts": mesh, "ref_seq": ref,
           "ref_index": ref, "ref_before": False, "update_template": update_template, "cfg": dict(CFG),
           "max_processes": 1, "read_ahead": 3, "resume": resume}
    state = {"cancel": threading.Event(), "done": 0, "total": S, "finished": False, "error": None,
             "bad_frames": 0, "t0": time.time(), "info": {"phase": "starting", "tune": {}}}
    return job, result, state


def test_waits_for_an_unreachable_file_then_goes_on(tmp_path):
    paths = _sequence(tmp_path / "s")
    job, result, state = _job(paths, 0, False)
    hidden = paths[25] + ".away"
    os.rename(paths[25], hidden)                     # the "drive" with frame 26 is gone
    th = threading.Thread(target=_tracking_worker, args=(job, result, state), daemon=True)
    th.start()
    t_end = time.time() + 30
    while not state["info"].get("waiting") and time.time() < t_end:
        time.sleep(0.05)
    w = state["info"].get("waiting")
    assert w and w["file"] == paths[25] and w["frame"] == 26
    assert "waiting for file" in state["info"]["phase"]
    time.sleep(1.5)
    assert not state["finished"] and state["done"] <= 26     # it waits, it does not skip
    os.rename(hidden, paths[25])                     # back again
    th.join(30)
    assert state["finished"] and state["error"] is None
    assert state["bad_frames"] == 0 and state["waits"] == 1
    assert result["filled"].all() and "waiting" not in state["info"]
    assert np.isfinite(result["points"]).all()


def test_cancel_while_waiting_ends_the_run(tmp_path):
    paths = _sequence(tmp_path / "s", n=12)
    job, result, state = _job(paths, 0, False)
    os.remove(paths[5])
    th = threading.Thread(target=_tracking_worker, args=(job, result, state), daemon=True)
    th.start()
    t_end = time.time() + 30
    while not state["info"].get("waiting") and time.time() < t_end:
        time.sleep(0.05)
    state["cancel"].set()
    th.join(10)
    assert state["finished"] and not result["filled"][5]


@pytest.mark.parametrize("update_template", [False, True])
def test_resume_gives_the_same_result_as_one_run(tmp_path, update_template):
    paths = _sequence(tmp_path / "s")
    ref = 15                                         # forward pass 16..39, backward pass 14..0
    job, full, state = _job(paths, ref, update_template)
    _tracking_worker(job, full, state)
    assert full["filled"].all()
    # An interrupted run: forward pass done up to frame 27, backward pass not started.
    job, part, state = _job(paths, ref, update_template)
    keep = np.zeros(len(paths), bool)
    keep[ref:28] = True
    for k in ("points", "status", "confidence"):
        part[k][keep] = full[k][keep]
    part["filled"][:] = keep
    job["resume"] = True
    _tracking_worker(job, part, state)
    assert state["error"] is None and part["filled"].all()
    assert np.allclose(part["points"], full["points"], equal_nan=True)
    assert np.array_equal(part["status"], full["status"])


# ── node level ─────────────────────────────────────────────────────────

@pytest.fixture
def root():
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


@pytest.fixture
def project(tmp_path):
    from node_editor.project_context import set_project_file_path
    set_project_file_path(str(tmp_path / "proj.xlsx"))
    yield tmp_path
    set_project_file_path(None)


def _wait(root, cond, timeout=60):
    t_end = time.time() + timeout
    while not cond() and time.time() < t_end:
        root.update()
        time.sleep(0.02)
    root.update()


def test_autosave_recover_and_resume(root, project, monkeypatch):
    from node_editor.nodes import multicam_sync_node as mod
    monkeypatch.setattr(mod.messagebox, "askyesno", lambda *a, **k: False)
    monkeypatch.setattr(mod, "LIVE_PREVIEW_S", 0.3)
    slow = FrameSource.read_gray_timed

    def read_slowly(self, i):                        # ~2 s of tracking: time to watch it live
        time.sleep(0.1)
        return slow(self, i)
    monkeypatch.setattr(FrameSource, "read_gray_timed", read_slowly)
    paths = _sequence(project / "cam", n=60)
    node = mod.MultiCamSyncNode("n1", tk.Canvas(root))
    node.build_body()
    node.open_inspector()
    root.update()
    node._add_camera(paths)
    node._cams[0].update(interval="1 s")
    node._cams[0]["track"].update(cells="2 3", tl="80 60", lr="220 140", search_w="12", search_h="12",
                                  levels="2", min_corr="0.3")
    params_before = node.get_params()                # the project as saved before the run
    node._start_tracking([0], fresh=True)
    saw_live = []
    _wait(root, lambda: (saw_live.append(bool(node._runs) and len(node._series) == 1
                                         and 4 <= len(node._series[0].frames) < 60) or not node._runs))
    assert any(saw_live)                             # the preview followed the frames while still tracking
    _wait(root, lambda: list((project / mod.AUTOSAVE_DIRNAME).glob("*.npz")), timeout=10)
    files = list((project / mod.AUTOSAVE_DIRNAME).glob("proj__n1__*.npz"))
    assert len(files) == 1
    meta, arrays = mod.read_autosave(files[0])
    assert meta["complete"] and meta["n_done"] == 60 and arrays["filled"].all()

    # "Crash": the project still holds the state from before the run, and the
    # autosave holds only part of the frames.
    filled = arrays["filled"].copy()
    filled[35:] = False
    arrays["points"][35:] = np.nan
    meta.update(n_done=35, complete=False)
    mod.write_autosave(files[0], dict(arrays, filled=filled), meta)
    node.close_inspector()
    other = mod.MultiCamSyncNode("n1", tk.Canvas(root))
    other.build_body()
    other.set_params(params_before)
    assert list(other._recover) == [0]
    assert "interrupted" in other._status_text()
    other.open_inspector()
    root.update()
    assert other._recover_box.winfo_ismapped()
    other._recover_load(0, resume=True)
    _wait(root, lambda: other._task is None and not other._runs and not other._run_queue)
    tr = other._tracks[0]
    assert tr["filled"].all()
    assert np.allclose(tr["points"], node._tracks[0]["points"], equal_nan=True)   # exactly where it stopped
    other.close_inspector()

    # Opening a project that already holds the whole result deletes the stale file.
    full = mod.MultiCamSyncNode("n1", tk.Canvas(root))
    full.build_body()
    full.set_params(other.get_params())
    assert full._recover == {} and not files[0].exists()


def test_run_all_resumes_an_unfinished_result_saved_by_an_older_version(root, tmp_path, monkeypatch):
    """A project saved after an interrupted run, by a version without Resume:
    the partial result has no run settings stored. Run all offers to
    continue it; with the mesh settings unchanged it finishes exactly like
    one uninterrupted run."""
    from node_editor.nodes import multicam_sync_node as mod
    asked = []
    monkeypatch.setattr(mod.messagebox, "askyesno", lambda *a, **k: asked.append(a[1]) or True)
    paths = _sequence(tmp_path / "cam", n=50)
    node = mod.MultiCamSyncNode("n1", tk.Canvas(root))
    node.build_body()
    node.open_inspector()
    root.update()
    node._add_camera(paths)
    node._cams[0]["track"].update(cells="2 3", tl="80 60", lr="220 140", search_w="12", search_h="12",
                                  levels="2", min_corr="0.3", ref="20")
    node._start_tracking([0], fresh=True)
    _wait(root, lambda: not node._runs)
    full = {k: np.array(v) for k, v in node._tracks[0].items() if isinstance(v, np.ndarray)}
    params = node.get_params()
    node.close_inspector()
    # What the old version saved: frames 20..34 tracked, no run settings.
    d = params["cameras"][0]
    d["track_meta"].pop("run_cfg", None)
    other = mod.MultiCamSyncNode("n1", tk.Canvas(root))
    other.build_body()
    other.set_params(params)
    tr = other._tracks[0]
    keep = np.zeros(50, bool)
    keep[19:35] = True
    tr["filled"] = keep.copy()
    tr["points"] = np.where(keep[:, None, None, None], tr["points"], np.nan)
    tr["run_cfg"] = None
    other.open_inspector()
    root.update()
    other._run_all()
    assert asked and "Camera 1 (16/50 frames)" in asked[-1]
    _wait(root, lambda: not other._runs and not other._run_queue)
    assert other._tracks[0]["filled"].all()
    assert np.allclose(other._tracks[0]["points"], full["points"], equal_nan=True)
    other.close_inspector()
