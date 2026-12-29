"""Common Timeline + Motion Signal: synthetic cameras of one test.

Three cameras photograph the same cyclic motion every ~2 s; two see a clock
(their times are given), one does not and must be placed by its motion
(mirrored, other scale, own clock rate). Motion Signal must recover a known
image shift with sub-pixel precision."""

import gc
import tkinter as tk

import cv2
import numpy as np
import pytest

from node_editor import common_timeline_engine as ce
from node_editor import motion_signal_engine as me


def _motion(t):
    """Cycles of growing amplitude with holds (like a quasi-static test)."""
    amp = 1 + t / 1500.0
    x = amp * np.sin(2 * np.pi * t / 400.0)
    x = np.where(np.sin(2 * np.pi * t / 2400.0) > 0.7, np.round(x, 0), x)     # plateaus
    return x


def _camera(t0, T, n, rng, jitter=0.3):
    k = np.arange(n)
    t_true = t0 + T * k
    tau = 2.0 * k + rng.uniform(0, 0.9, n)            # EXIF-like relative times (1 s steps, wrong rate)
    return t_true, tau, k.astype(float)


def _cams(rng):
    out = []
    for name, t0, T, scale, sign in (("A", 1000.0, 2.0015, 30.0, 1), ("B", 1003.3, 2.0021, 20.0, 1),
                                     ("C", 991.7, 2.0018, 45.0, -1)):
        t_true, tau, slot = _camera(t0, T, 3000, rng)
        sig = sign * scale * _motion(t_true) + rng.normal(0, 0.2, len(t_true)) + 7.0
        sig[rng.choice(len(sig), 10, replace=False)] += 80.0           # tracking spikes
        out.append((name, t_true, tau, slot, sig))
    return out


def test_motion_camera_is_placed_on_the_clock():
    rng = np.random.default_rng(1)
    data = _cams(rng)
    cams = []
    for name, t_true, tau, slot, sig in data:
        clock = t_true if name in ("A", "B") else None
        cams.append(ce.CameraInput(name, tau=tau, slot=slot, clock=clock, signal=sig))
    r = ce.solve(cams, ce.TimelineParams(search=60.0, step=0.5))
    assert [c.source for c in r.cams] == ["clock", "clock", "motion"]
    c = r.cams[2]
    err = c.t - data[2][1]
    assert np.abs(err).max() < 0.6, np.abs(err).max()
    assert np.all(c.t_lo <= data[2][1]) and np.all(c.t_hi >= data[2][1])
    assert all(f.corr < -0.95 for f in c.fits)                          # mirrored
    for k in (0, 1):                                                    # clock cameras checked by motion
        assert abs(r.cams[k].check[0]) < 0.5


def test_zero_photo_and_missing_inputs():
    rng = np.random.default_rng(2)
    data = _cams(rng)
    cams = [ce.CameraInput(n, tau=tau, slot=slot, clock=t if n == "A" else None, signal=s if n != "B" else None)
            for n, t, tau, slot, s in data]
    r = ce.solve(cams, ce.TimelineParams(search=60.0, step=0.5, zero_mode="photo", zero_cam=0, zero_photo=10))
    assert r.cams[0].t[10] == pytest.approx(0.0)
    assert r.cams[1].source == "none" and "signal" in r.cams[1].note
    assert r.cams[2].source == "motion"
    assert r.padded("t").shape == (3, 3000)


def test_params_roundtrip():
    p = ce.TimelineParams(search=10, fit_scale=False, zero_mode="photo", rel_model="tau")
    assert ce.TimelineParams.from_dict(p.to_dict()) == p


def test_motion_signal_recovers_shift():
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur((rng.random((400, 600)) * 255).astype(np.float32), (0, 0), 2.0)
    n = 40
    shifts = np.c_[np.linspace(-6, 9, n), np.linspace(2, -3, n)]       # full-photo px, reduce 2
    crops = np.zeros((n, 160, 260), np.uint8)
    for i, (dx, dy) in enumerate(shifts):
        M = np.float32([[1, 0, dx / 2.0], [0, 1, dy / 2.0]])
        im = cv2.warpAffine(base, M, (600, 400), flags=cv2.INTER_CUBIC)
        crops[i] = np.clip(im[100:260, 150:410], 0, 255).astype(np.uint8)
    ok = np.ones(n, bool)
    box_r = (60, 40, 200, 120)
    r = me.track(crops, ok, box_r, 2, me.MotionParams(ref_photo=0, component="u"))
    assert np.abs((r.u - r.u[0]) - (shifts[:, 0] - shifts[0, 0])).max() < 0.5
    assert np.abs((r.v - r.v[0]) - (shifts[:, 1] - shifts[0, 1])).max() < 0.5
    assert r.good.all()
    assert np.array_equal(r.signal, r.u)
    assert me.MotionParams().component == "mag"
    rm = me.track(crops, ok, box_r, 2, me.MotionParams(ref_photo=0))
    assert np.allclose(rm.signal, np.hypot(rm.u, rm.v)) and np.all(rm.signal >= 0)


@pytest.fixture(scope="module")
def root():
    gc.collect()
    r = tk.Tk()
    r.withdraw()
    yield r
    r.destroy()


def test_common_timeline_node_outputs(root):
    from node_editor.nodes.common_timeline_node import CommonTimelineNode
    cv = tk.Canvas(root)
    node = CommonTimelineNode("node_1", cv)
    node.set_params({"names": ["A", "B", "C"], "params": {"search": 60.0, "step": 0.5}})
    rng = np.random.default_rng(4)
    data = _cams(rng)
    inputs = {}
    for i, (name, t, tau, slot, s) in enumerate(data, 1):
        inputs[f"t_est_{i}"] = tau
        inputs[f"slot_{i}"] = slot
        inputs[f"signal_{i}"] = s
        if name != "C":
            inputs[f"t_{i}"] = t
    out = node.compute(inputs)
    assert out["t"].shape == (3, 3000)
    assert out["names"].splitlines() == ["A", "B", "C"]
    assert np.abs(out["t_3"] - data[2][1]).max() < 0.6
    p = node.get_params()
    node2 = CommonTimelineNode("node_2", cv)
    node2.set_params(p)
    assert node2.get_params() == p


def test_motion_signal_node_and_inspector(root, tmp_path):
    from node_editor import periodic_roi_sync_engine as reng
    from node_editor.nodes.motion_signal_node import MotionSignalNode
    rng = np.random.default_rng(5)
    base = cv2.GaussianBlur((rng.random((200, 300)) * 255).astype(np.float32), (0, 0), 1.5)
    dx = np.round(6 * np.sin(np.arange(30) / 4.0))
    for i in range(30):
        M = np.float32([[1, 0, dx[i]], [0, 1, 0]])
        cv2.imwrite(str(tmp_path / f"P{i:03d}.jpg"), cv2.warpAffine(base, M, (300, 200)).astype(np.uint8))
    cv = tk.Canvas(root)
    node = MotionSignalNode("m1", cv)
    node.build_body()
    box = [100, 60, 200, 140]
    node.set_params({"folder": str(tmp_path), "box": box, "margin": 20, "reduce": 1,
                     "region": me.region_for(box, 20), "params": {"component": "u"}})
    assert node.compute({}) == {}                                     # region not read yet
    files = node._file_list(node._applied)
    node._crops, node._ok, node._done = reng.read_crops(files, node._applied["region"], 1)
    node._crop_key = reng.crop_cache_key(files, node._applied["region"], 1)
    out = node.compute({})
    assert set(out) == {"signal", "u", "v", "score"}
    assert np.abs(out["signal"] - (dx - dx[0])).max() < 0.3
    node.open_inspector()
    try:
        assert node._preview is not None
        node._vars["component"].set("v")
        node._on_params_changed()
        node._on_apply_clicked()
        assert node.get_params()["params"]["component"] == "v"
        for tab in node.TABS:
            node._tabs.select(node.TABS.index(tab))
            node._redraw()
    finally:
        node.close_inspector()


def test_common_timeline_inspector(root):
    from node_editor.nodes.common_timeline_node import CommonTimelineNode
    cv = tk.Canvas(root)
    node = CommonTimelineNode("c1", cv)
    node.build_body()
    node.set_params({"params": {"search": 60.0, "step": 0.5}})
    data = _cams(np.random.default_rng(6))
    inputs = {}
    for i, (name, t, tau, slot, s) in enumerate(data, 1):
        inputs.update({f"t_est_{i}": tau, f"slot_{i}": slot, f"signal_{i}": s})
        if name != "C":
            inputs[f"t_{i}"] = t
    node.compute(inputs)
    node.open_inspector()
    try:
        assert node._preview is not None and node._preview.cams[2].source == "motion"
        for tab in node.TABS:
            node._tabs.select(node.TABS.index(tab))
            node._redraw()
        node._vars["zero_mode"].set("Photo")
        node._on_params_changed()
        assert node._preview.cams[0].t[0] == pytest.approx(0.0)
        node._on_apply_clicked()
        assert node.get_params()["params"]["zero_mode"] == "photo"
    finally:
        node.close_inspector()


def test_short_reference_cannot_pull_a_fit_to_a_wrong_cycle():
    rng = np.random.default_rng(7)
    data = _cams(rng)
    name, t, tau, slot, sig = data[1]
    k = slice(1500, 1560)                                     # 2 minutes of a 400 s cycle: ambiguous
    short = ce.CameraInput("D", tau=tau[k] - tau[k][0], slot=slot[k] - slot[k][0], clock=t[k], signal=sig[k])
    a = ce.CameraInput("A", tau=data[0][2], slot=data[0][3], clock=data[0][1], signal=data[0][4])
    c = ce.CameraInput("C", tau=data[2][2], slot=data[2][3], signal=data[2][4])
    r = ce.solve([a, short, c], ce.TimelineParams(search=600.0, step=0.5))
    assert np.abs(r.cams[2].t - data[2][1]).max() < 0.6
    lead = max(r.cams[2].fits, key=lambda f: f.overlap)
    assert lead.ref == 0 and lead.used
