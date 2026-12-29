"""Common Timeline: moving segments of the specimen (found, edited, counted)
and moving / copying the photos by them -- only on temporary copies."""

import gc
import os
import threading
import tkinter as tk

import numpy as np
import pytest

from node_editor import common_timeline_engine as ce


def _test_signal(n=900, dt=2.0, seed=0):
    """Ramps (moving) and holds (still) with noise: truth = moving segments."""
    rng = np.random.default_rng(seed)
    t = 1000.0 + dt * np.arange(n)
    x = np.zeros(n)
    truth = []
    level, k = 0.0, 50
    for amp in (3, -4, 5, -6, 7):
        m = 60                                   # 120 s ramp
        x[k:k + m] = level + (amp - level) * np.linspace(0, 1, m)
        truth.append((t[k], t[k + m - 1]))
        level = amp
        x[k + m:] = level
        k += m + 100                             # 200 s hold
    return t, x + rng.normal(0, 0.02, n), truth


def test_detect_moving_finds_ramps_and_holds():
    t, x, truth = _test_signal()
    segs, thr = ce.detect_moving(t, x, ce.MovingParams(pad=0.0))
    assert 0.2 <= thr < 1.0
    assert len(segs) == len(truth)
    for (a, b), (ta, tb) in zip(segs, truth):
        assert abs(a - ta) < 12 and abs(b - tb) < 12      # within a few photos (window 3)
    m = ce.in_segments(t, segs)
    for ta, tb in truth:
        assert m[(t > ta + 10) & (t < tb - 10)].all()


def test_load_reversal_is_not_a_pause():
    """A cycle up and down with a short stop at the peak (speed ~ 0 for a few photos) is ONE moving
    segment; the 3-minute holds before and after are not."""
    t = 2.0 * np.arange(400)
    x = np.zeros(400)
    up = np.linspace(0, 5, 40)
    x[100:140] = up
    x[140:146] = 5.0                                         # 12 s stop at the reversal
    x[146:186] = up[::-1]
    x += np.random.default_rng(3).normal(0, 0.02, 400)
    segs, _thr = ce.detect_moving(t, x, ce.MovingParams(pad=0.0))
    assert len(segs) == 1
    assert abs(segs[0][0] - t[100]) < 10 and abs(segs[0][1] - t[185]) < 10
    segs10, _ = ce.detect_moving(t, x, ce.MovingParams(pad=0.0, min_pause=8.0))
    assert len(segs10) == 2                                  # the stop is split off when min pause is short


def test_merge_and_in_segments():
    assert ce.merge_segments([[5, 7], [1, 3], [2, 4], [9, 8], [6, 6]]) == [[1, 4], [5, 7], [8, 9]]
    m = ce.in_segments(np.array([0.5, 1.0, 2.5, 4.0, 4.5, np.nan]), [[1, 4]])
    assert m.tolist() == [False, True, True, True, False, False]


def _photos(tmp_path, n=10):
    d = tmp_path / "CamA"
    d.mkdir()
    files = []
    for k in range(n):
        p = d / f"P{k:03d}.jpg"
        p.write_bytes(bytes([k]) * 10)
        files.append(str(p))
    return d, files


def test_photo_ops_copy_and_move(tmp_path):
    d, files = _photos(tmp_path)
    moving = np.zeros(10, bool)
    moving[3:7] = True
    ops = ce.plan_photo_ops(files, moving, "copy_moving")
    assert [os.path.basename(s) for s, _ in ops] == ["P003.jpg", "P004.jpg", "P005.jpg", "P006.jpg"]
    assert os.path.dirname(ops[0][1]) == str(tmp_path / "CamA_moving_photos")
    assert ce.check_photo_ops(ops) == []
    done, err = ce.run_photo_ops(ops, "copy_moving")
    assert done == 4 and not err and len(os.listdir(d)) == 10
    assert ce.check_photo_ops(ops)                          # destinations exist now: refused
    ops2 = ce.plan_photo_ops(files, moving, "move_paused")
    done, err = ce.run_photo_ops(ops2, "move_paused")
    assert done == 6 and not err
    assert sorted(os.listdir(d)) == ["P003.jpg", "P004.jpg", "P005.jpg", "P006.jpg"]
    paused = tmp_path / "CamA_paused_photos"
    assert sorted(os.listdir(paused)) == sorted([f"P{k:03d}.jpg" for k in (0, 1, 2, 7, 8, 9)] +
                                                ["photo_ops_log.csv"])
    log = (paused / "photo_ops_log.csv").read_text(encoding="utf-8-sig").splitlines()
    assert log[0] == "operation,source,destination,time" and len(log) == 7
    assert ce.check_photo_ops(ops2)                         # sources are gone now: refused


@pytest.fixture(scope="module")
def root():
    gc.collect()
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def test_node_segments_and_photo_ops(root, tmp_path, monkeypatch):
    from node_editor.nodes import common_timeline_node as ctn
    t, x, truth = _test_signal()
    n = len(t)
    d = tmp_path / "Cam1"
    d.mkdir()
    files = []
    for k in range(n):
        p = d / f"IMG_{k:04d}.jpg"
        p.write_bytes(b"x")
        files.append(str(p))
    rng = np.random.default_rng(1)
    t2 = t[5:] + 0.7                                         # second camera: later start, own photos
    x2 = -2.0 * x[5:] + rng.normal(0, 0.02, len(t2))
    inputs = {"t_1": t, "t_est_1": t - t[0], "signal_1": x, "files_1": files,
              "t_2": t2, "t_est_2": t2 - t2[0], "signal_2": x2}
    node = ctn.CommonTimelineNode("c1", tk.Canvas(root))
    node.build_body()
    node.set_params({"names": ["A", "B"], "moving": {"pad": 0.0}})
    node.compute(inputs)
    segs = node.get_params()["segments"]
    assert len(segs) == len(truth)                           # found when computed, saved with the project
    node.open_inspector()
    try:
        node._tabs.select(0)
        node._redraw(keep_view=False)
        al = node._al
        assert len(node._axes) == 2 and al["origin"] == pytest.approx(t[0])
        assert al["info"][0]["xs"][0] == pytest.approx(0.0)
        counts = node._counts()
        assert counts[0][0] == "A" and counts[0][1] == int(ce.in_segments(t, segs).sum())
        # drag the start of segment 1 two photos earlier (between photos), for every camera
        node._move_edge((0, 0), segs[0][0] - 3.0)
        node._on_release(type("E", (), {"xdata": None})())
        assert node._trial["segments"][0][0] == pytest.approx(segs[0][0] - 3.0)
        assert node._counts()[0][1] == counts[0][1] + 1 or node._counts()[0][1] == counts[0][1] + 2
        # crosshair text: nearest photo file name of camera A
        ev = type("E", (), {"xdata": 10.4, "ydata": 0.0, "inaxes": node._axes[0], "x": 100, "y": 100})()
        node._mpl.draw()
        node._show_cross(ev)
        assert al["info"][0]["hover"].get_text().startswith("IMG_0005.jpg")
        # Shift + drag on the plot adds a segment (for all cameras)
        ax = node._axes[1]
        k0 = len(node._trial["segments"])
        def ev(xd, key=None):
            return type("E", (), {"xdata": xd, "ydata": 0.0, "inaxes": ax, "x": 10, "y": 10, "button": 1,
                                  "dblclick": False, "key": key})()
        node._on_press(ev(5.0, "shift"))
        node._on_motion(ev(25.0, "shift"))
        node._on_release(ev(31.0, "shift"))
        new = [s for s in node._trial["segments"] if abs(s[0] - (t[0] + 5.0)) < 1e-6]
        assert new and new[0][1] == pytest.approx(t[0] + 31.0)
        assert len(node._trial["segments"]) == k0 + 1
        # delete asks first: No keeps it, Yes deletes it
        answers = []
        monkeypatch.setattr(ctn.messagebox, "askyesno", lambda *a, **k: answers.pop(0))
        answers.append(False)
        node._delete_segment()
        assert len(node._trial["segments"]) == k0 + 1
        answers.append(True)
        node._delete_segment()
        assert len(node._trial["segments"]) == k0
        # add, select by entry, delete
        k0 = len(node._trial["segments"])
        node._add_segment()
        assert len(node._trial["segments"]) in (k0, k0 + 1) and node._sel is not None
        node._vars["sel_start"].set("0.0")
        node._vars["sel_end"].set("1.0")
        node._on_sel_entry()
        sel = node._trial["segments"][node._sel]
        assert sel[0] == pytest.approx(t[0]) and sel[1] == pytest.approx(t[0] + 1.0)
        answers.append(True)
        node._delete_segment()
        assert all(s[0] != pytest.approx(t[0]) for s in node._trial["segments"])
        # markers on, other tabs still draw
        node._vars["markers"].set(True)
        for k in range(len(node.TABS)):
            node._tabs.select(k)
            node._redraw()
        # photo operation: plan, then copy (dialogs answered, the job run here)
        plan, skipped = node.photo_ops_plan("copy_moving")
        assert [nm for nm, _ in plan] == ["A"] and skipped and skipped[0].startswith("B")
        moving = ce.in_segments(t, node._trial["segments"])
        assert len(plan[0][1]) == int(moving.sum())
        monkeypatch.setattr(ctn.messagebox, "askyesno", lambda *a, **k: True)
        shown = []
        monkeypatch.setattr(ctn.messagebox, "showinfo", lambda *a, **k: shown.append(a))

        def fake_run_job(_node, _title, work, on_done, **_kw):
            job = type("J", (), {"cancel": threading.Event(), "step": lambda *a, **k: None})()
            on_done(work(job))
        monkeypatch.setattr(ctn, "run_job", fake_run_job)
        assert node._vars["photo_op"].get() == ctn._OPS_LABELS["link_moving"]      # the default
        node._vars["photo_op"].set(ctn._OPS_LABELS["copy_moving"])
        node._photo_ops()
        out = tmp_path / "Cam1_moving_photos"
        assert len([f for f in os.listdir(out) if f.endswith(".jpg")]) == int(moving.sum())
        assert len(os.listdir(d)) == n                       # copy: originals stay
        assert "copied" in shown[-1][1]
        # 4. link: a drive without links -> asked for another folder, links made there
        probes = iter([(None, "no hard link (Incorrect function)"), ("hard", ""), ("hard", "")])
        monkeypatch.setattr(ctn.eng, "link_support", lambda *_a: next(probes))
        alt = tmp_path / "links_here"
        alt.mkdir()
        monkeypatch.setattr(node, "ask_directory", lambda **_k: str(alt))
        node._vars["photo_op"].set(ctn._OPS_LABELS["link_moving"])
        node._photo_ops()
        linked = alt / "Cam1_moving_photos"
        jpgs = [f for f in os.listdir(linked) if f.endswith(".jpg")]
        assert len(jpgs) == int(moving.sum()) and "linked" in shown[-1][1]
        assert os.path.samefile(linked / jpgs[0], d / jpgs[0])
        node._on_apply_clicked()
        assert node.get_params()["segments"] == node._trial["segments"]
    finally:
        node.close_inspector()


def test_photos_without_signal_are_marked(root):
    from node_editor.nodes import common_timeline_node as ctn
    t, x, _truth = _test_signal()
    x = x.copy()
    x[300:340] = np.nan                                      # e.g. match score below Min score
    node = ctn.CommonTimelineNode("c2", tk.Canvas(root))
    node.build_body()
    node.compute({"t_1": t, "t_est_1": t - t[0], "signal_1": x})
    node.open_inspector()
    try:
        node._tabs.select(0)
        node._redraw(keep_view=False)
        inf = node._al["info"][0]
        assert inf["nosig"] == 40
        assert "40 photos without a signal value" in inf["count"].get_text()
        node._mpl.draw()
        ev = type("E", (), {"xdata": float(t[320] - t[0]), "ydata": 0.0, "inaxes": node._axes[0], "x": 1, "y": 1})()
        node._show_cross(ev)
        assert inf["hover"].get_text().endswith("no signal")
    finally:
        node.close_inspector()


def test_edited_segments_survive_closing_and_saving(root):
    """Edits of the moving segments are kept without Apply, stay after the inspector is closed, are in
    get_params (saved with the project) and are not replaced by a new detection when loaded again."""
    from node_editor.nodes import common_timeline_node as ctn
    t, x, _truth = _test_signal()
    inputs = {"t_1": t, "t_est_1": t - t[0], "signal_1": x}
    node = ctn.CommonTimelineNode("c3", tk.Canvas(root))
    node.build_body()
    node.compute(inputs)
    auto = node.get_params()["segments"]
    node.open_inspector()
    try:
        node._tabs.select(0)
        node._redraw(keep_view=False)
        node._move_edge((0, 1), auto[0][1] + 7.0)            # drag the end of segment 1
        node._on_release(type("E", (), {"xdata": None})())
        node._set_segments(node._segs() + [[t[-60], t[-50]]])  # add one
    finally:
        node.close_inspector()
    saved = node.get_params()["segments"]
    assert saved[0][1] == pytest.approx(auto[0][1] + 7.0) and len(saved) == len(auto) + 1
    node.open_inspector()                                    # reopened: still there
    try:
        assert node._trial["segments"] == saved
    finally:
        node.close_inspector()
    node2 = ctn.CommonTimelineNode("c4", tk.Canvas(root))    # the project loaded again
    node2.build_body()
    node2.set_params(node.get_params())
    node2.compute(inputs)
    assert node2.get_params()["segments"] == saved


def test_link_moving_makes_hard_links(tmp_path):
    d, files = _photos(tmp_path)
    moving = np.zeros(10, bool)
    moving[2:5] = True
    ops = ce.plan_photo_ops(files, moving, "link_moving")
    kind, why = ce.link_support(ops[0][0], os.path.dirname(ops[0][1]))
    assert kind == "hard", why                               # the test folder is on NTFS
    assert not os.path.exists(os.path.dirname(ops[0][1]))    # the probe leaves nothing behind
    done, err = ce.run_photo_ops(ops, "link_moving")
    assert done == 3 and not err
    for src, dst in ops:
        assert os.path.samefile(src, dst) and os.stat(dst).st_nlink == 2
    assert len(os.listdir(d)) == 10                          # originals untouched
    log = (tmp_path / "CamA_moving_photos" / "photo_ops_log.csv").read_text(encoding="utf-8-sig")
    assert "link (hard)" in log
    # elsewhere (root): <root>/<camera folder>_moving_photos
    other = tmp_path / "links"
    ops2 = ce.plan_photo_ops(files, moving, "link_moving", root=str(other))
    assert os.path.dirname(ops2[0][1]) == str(other / "CamA_moving_photos")


def test_link_support_reports_a_drive_without_links(tmp_path, monkeypatch):
    d, files = _photos(tmp_path)

    def no(*_a, **_k):
        raise OSError(1, "Incorrect function")
    monkeypatch.setattr(ce.os, "link", no)
    monkeypatch.setattr(ce.os, "symlink", no)
    kind, why = ce.link_support(files[0], str(tmp_path / "CamA_moving_photos"))
    assert kind is None and "no hard link" in why
    assert not (tmp_path / "CamA_moving_photos").exists()
