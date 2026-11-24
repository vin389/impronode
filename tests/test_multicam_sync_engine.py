import numpy as np
import pytest

from node_editor import multicam_sync_engine as eng
from node_editor.interval_text import describe_interval, parse_interval, try_parse_interval
from synth_multicam import make_camera


# ── interval text ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("2", 2.0), ("2 s", 2.0), ("0.5sec", 0.5), ("40 ms", 0.04), ("59.94 fps", 1 / 59.94),
    ("60000/1001 fps", 1001 / 60000), ("(90000-30000)/(2000-1000+1) fps", 1001 / 60000),
    ("30 Hz", 1 / 30), ("1/3", 1 / 3), ("2e-3", 0.002), ("-(-2)", 2.0), ("(1+1)*2 s", 4.0),
])
def test_parse_interval(text, expected):
    assert parse_interval(text) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("text", ["", "abc", "2 min", "0", "-2", "1/0", "(2", "2)", "1..2", "2 ** 3", "2 fps fps"])
def test_parse_interval_invalid(text):
    assert try_parse_interval(text) is None


def test_describe_interval():
    assert describe_interval(None) == "---"
    assert "59.94 fps" in describe_interval(1 / 59.94)


# ── signal and segments ─────────────────────────────────────────────────────

def test_signal_blocks_and_spikes():
    cam, _t = make_camera("A", 0.0, 1.0, n_spikes=5, seed=1)
    sig = eng.analyze_signal(cam, eng.SignalParams(component="mag"))
    assert len(sig.blocks) == 4
    assert sig.spike.sum() >= 5
    assert np.nanmax(np.abs(sig.x)) < 75          # true peak ~73 px; spikes add 60..150 px


# ── stage 1 ─────────────────────────────────────────────────────────────────

def _sync_error(t_est, t_true, ref_true, ref_est):
    """|frame time - reference's estimated time at the same true instant|:
    the reference camera's own clock is only nominal, so absolute errors of
    the reference would hide how well the cameras agree with EACH OTHER."""
    return np.abs(t_est - np.interp(t_true, ref_true, ref_est))


@pytest.mark.parametrize("mode, p95", [("piecewise", 1.5), ("per_frame", 1.0)])
def test_coarse_sync_static_cameras(mode, p95):
    """Three slow cameras (2 s / 1 s / 2 s nominal): different starts, rate
    errors, jitter, missed frames (B: one every 97 frames), a 5 s stall (C),
    a mirrored view (B) and spikes. A missed frame is a 1-interval step of
    the true time against the nominal clock; the piecewise-linear map
    smears steps between anchors (hence the looser limit), the per-frame
    refinement follows them."""
    a, ta = make_camera("A", 3.0, 2.0, rate_err=0.001, jitter=0.03, seed=1)
    b, tb = make_camera("B", -11.3, 1.0, rate_err=-0.0015, jitter=0.1, drop_every=97, scale=(-6.0, 1.0),
                        n_spikes=4, seed=2)
    c, tc = make_camera("C", 7.7, 2.0, jitter=0.1, stall_at=120, stall_s=5.0, scale=(2.0, 8.0), seed=3)
    cams = [a, b, c]
    sp = eng.SignalParams(component="u")
    sigs = [eng.analyze_signal(x, sp) for x in cams]
    k0 = 40
    res = eng.coarse_sync(cams, sigs, eng.CoarseParams(zero_cam=0, zero_frame=k0, map_mode=mode), use_sign=True)
    assert res.ref == 0
    assert res.cams[0].t_all[k0] == 0.0
    assert res.cams[1].sign == -1
    for cam, t_true, cs, sig in zip(cams, (ta, tb, tc), res.cams, sigs):
        err = _sync_error(cs.t_all, t_true, ta, res.cams[0].t_all)[cam.frames[sig.active]] / cam.dt_nom
        # Stage-1 target: within about one frame interval in the loading blocks
        assert np.median(err) < 0.5, (cam.name, np.median(err))
        assert np.percentile(err, 95) < p95, (cam.name, np.percentile(err, 95))


@pytest.mark.parametrize("mode, median, p95", [("piecewise", 1.0, 4.0), ("per_frame", 0.5, 1.0)])
def test_coarse_sync_video_cameras(mode, median, p95):
    """Two 60 fps cameras 12 s apart (both start at rest, before the test).
    Camera A has a rate error and per-frame jitter of +-20 % of an interval:
    its frame times wander away from any straight line (a random walk, ~3
    intervals between anchors), which the piecewise-linear map cannot
    follow; the per-frame refinement does."""
    a, ta = make_camera("A", 0.0, 1 / 59.94, rate_err=0.0005, jitter=0.2, duration=380, seed=4, P=2,
                        scale=(60.0, 20.0))
    b, tb = make_camera("B", 12.0, 1 / 59.94, duration=380, seed=5, P=2, scale=(-30.0, 40.0))
    sigs = [eng.analyze_signal(x, eng.SignalParams()) for x in (a, b)]
    res = eng.coarse_sync([a, b], sigs, eng.CoarseParams(zero_cam=1, zero_frame=0, map_mode=mode))
    assert res.ref == 1
    assert res.cams[1].t_all[0] == 0.0
    err = _sync_error(res.cams[0].t_all, ta, tb, res.cams[1].t_all)[sigs[0].active] / a.dt_nom
    assert np.median(err) < median, np.median(err)
    assert np.percentile(err, 95) < p95, np.percentile(err, 95)


def test_block_matching_skips_extra_blocks():
    bc = [(0, 10), (50, 60), (100, 110)]
    br = [(1, 11), (30, 35), (51, 61), (101, 111)]
    assert eng.match_blocks(bc, br, tol=4.0) == [(0, 0), (1, 2), (2, 3)]


def test_manual_links_and_offset_are_used():
    a, ta = make_camera("A", 0.0, 2.0, seed=1)
    b, tb = make_camera("B", 40.0, 2.0, seed=2)
    sigs = [eng.analyze_signal(x) for x in (a, b)]
    p = eng.CoarseParams(manual_offset={1: 40.0}, manual_links={1: [(0, 0), (1, 1)]})
    res = eng.coarse_sync([a, b], sigs, p)
    assert res.cams[1].offset == 40.0
    assert res.cams[1].links == [(0, 0), (1, 1)]


# ── stage 2 ─────────────────────────────────────────────────────────────────

def test_fine_sync_correlation_finds_small_shift():
    t = np.arange(0, 400, 0.5)
    from synth_multicam import protocol
    x_ref = protocol(t)
    t_c = np.arange(0, 400, 0.5) + 0.1
    x_c = protocol(t_c + 0.3)                # c's samples really belong to t_c + 0.3
    r = eng.fine_sync_correlation(t, x_ref, np.abs(np.gradient(x_ref)) > 1e-3, t_c, x_c, 1, search=1.0)
    assert r.shift == pytest.approx(0.3, abs=0.03)
    assert r.cost_after < r.cost_before


def _stereo_setup():
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    cam1 = eng.CameraModel(K, np.zeros(5), np.zeros(3), np.zeros(3))
    cam2 = eng.CameraModel(K, np.zeros(5), np.array([0.0, -0.4, 0.0]), np.array([1.0, 0.0, 0.2]))
    return cam1, cam2


def _project(cam, X):
    import cv2
    p, _ = cv2.projectPoints(X.reshape(-1, 1, 3), cam.rvec, cam.tvec, cam.K, cam.dist)
    return p.reshape(X.shape[:-1] + (2,))


@pytest.mark.parametrize("model", ["constant", "vertical", "per_point"])
def test_fine_sync_triangulation(model):
    cam1, cam2 = _stereo_setup()
    Q = 5
    base = np.stack([np.linspace(-0.6, 0.6, Q), np.linspace(-0.4, 0.4, Q), np.full(Q, 4.0)], 1)

    def X_at(t):                               # 3D points moving sideways (and a bit in depth)
        s = np.sin(2 * np.pi * 0.2 * t)
        return base[None] + np.stack([0.3 * s, 0.05 * s, 0.1 * s], -1)[:, None, :]

    t_ref = np.arange(0, 30, 1 / 30)
    t_c = np.arange(0, 30, 1 / 30) + 0.004
    true_shift = 0.012
    pts1 = _project(cam1, X_at(t_ref))
    if model == "vertical":
        coord = np.linspace(-0.4, 0.4, Q)
        shifts = true_shift + 0.01 * coord
    else:
        coord = None
        shifts = np.full(Q, true_shift)
    # camera c's frame k is really taken at t_c[k] + shift_q
    pts2 = np.stack([_project(cam2, X_at(t_c + shifts[q])[:, q:q + 1])[:, 0] for q in range(Q)], 1)
    r = eng.fine_sync_triangulation(t_ref, pts1, cam1, t_c, pts2, cam2, search=1 / 30, model=model,
                                    coord=coord, n_steps=41)
    assert r.cost_after < 0.2 * r.cost_before
    assert r.shift == pytest.approx(true_shift, abs=0.002)
    if model != "constant":
        assert np.allclose(r.point_shift, shifts, atol=0.003)


def test_parse_cells():
    assert eng.parse_cells("1,1 2,3", 4) == [0, 6]
    with pytest.raises(ValueError):
        eng.parse_cells("1,5", 4)


def test_sync_signal_uses_only_the_chosen_points():
    from node_editor.multicam_sync_engine import CameraSeries, sync_signal
    S = 50
    t = np.arange(S, dtype=float)
    pts = np.zeros((S, 3, 2))
    pts[:, :, 0] = [100.0, 200.0, 300.0]
    pts[:, 2, 0] += 5.0 * np.sin(t / 4)              # only point 2 moves (u)
    pts[10, 2] = np.nan                              # ... and is lost in frame 10
    cam = CameraSeries("c", S, 1.0, np.arange(S), pts)
    assert np.allclose(sync_signal(cam, "u"), 0.0)   # median of all three: the two still points
    cam.signal_points = np.array([2])
    u = sync_signal(cam, "u")
    assert np.isnan(u[10])                           # a lost point is left out (here: nothing left)
    ok = np.arange(S) != 10
    assert np.allclose(u[ok], (5.0 * np.sin(t / 4))[ok])
    cam.signal_points = np.array([1, 2])
    status = np.ones((S, 3), np.uint8)
    status[20, 1] = 0                                # point 1 lost in frame 20: only point 2 counts there
    cam.status = status
    u = sync_signal(cam, "u")
    assert u[20] == pytest.approx(5.0 * np.sin(20 / 4))


def test_manual_blocks_replace_the_automatic_ones():
    from node_editor.multicam_sync_engine import analyze_signal, manual_block_rows
    frames = np.array([0, 1, 2, 3, 5, 6, 7, 10, 11, 12])     # not every frame tracked
    assert manual_block_rows(frames, [(5, 7)]) == [(4, 6)]
    assert manual_block_rows(frames, [(8, 9)]) == []         # no tracked frame inside: dropped
    assert manual_block_rows(frames, [(10, 12), (1, 3), (2, 6)]) == [(1, 5), (7, 9)]   # sorted, merged
    cam = make_camera("A", 3.0, 2.0, seed=1)[0]
    auto = analyze_signal(cam)
    cam.manual_blocks = [(20, 40), (60, 90)]
    s = analyze_signal(cam)
    assert s.blocks == [(20, 40), (60, 90)] and s.auto_blocks == auto.blocks
    assert s.active.sum() == 21 + 31 and s.active[20] and not s.active[41]


def test_peak_time_between_frames():
    from node_editor.multicam_sync_engine import find_block_peaks
    t = np.arange(0, 40, 2.0)                        # one photo every 2 s
    x = np.sin(2 * np.pi * (t - 1.3) / 20.0)         # peaks at 6.3 s and 26.3 s: between photos
    pk = find_block_peaks(t, x, 0, len(t) - 1, 0.2, signed=True)
    tops = [p["tau"] for p in pk if p["sign"] == 1]
    lows = [p["tau"] for p in pk if p["sign"] == -1]
    assert np.allclose(tops, [6.3, 26.3], atol=0.15)  # far better than the 2 s between photos
    assert np.allclose(lows, [16.3], atol=0.15)
    assert [p["sign"] for p in find_block_peaks(t, x, 0, len(t) - 1, 0.2, signed=False)] == [1, 1]


def test_match_peaks_three_against_two():
    from node_editor.multicam_sync_engine import match_peaks
    pk = lambda *ts: [{"tau": v, "sign": 1, "prom": 1.0} for v in ts]          # noqa: E731
    cam = pk(10.0, 20.0, 30.0)                       # camera time; common = camera + 5
    ref = pk(15.2, 35.1)                             # the reference missed the middle peak
    pairs = match_peaks(cam, ref, shift=5.0, tol=2.5, use_sign=False)
    assert [(i, j) for i, j, _s in pairs] == [(0, 0), (2, 1)]                 # the extra peak is left out
    assert pairs[0][2] == pytest.approx(1 - 0.2 / 2.5)
    assert match_peaks(cam, pk(18.0, 40.0), 5.0, 2.5, False) == []            # nothing close enough
    valley = [{"tau": 25.0, "sign": -1, "prom": 1.0}]
    assert match_peaks(pk(20.0), valley, 5.0, 2.5, use_sign=True) == []       # peak vs valley
    assert match_peaks(pk(20.0), valley, 5.0, 2.5, use_sign=True, sgn=-1) != []   # a mirrored camera


def test_peak_anchors_typed_links_and_switching_off():
    a, ta = make_camera("A", 0.0, 2.0, seed=1)
    b, tb = make_camera("B", 40.0, 1.0, seed=2)
    sigs = [eng.analyze_signal(x) for x in (a, b)]
    res = eng.coarse_sync([a, b], sigs, eng.CoarseParams(anchor_sources=("peaks", "edges")))
    cs = res.cams[1]
    assert {"peak", "start", "end"} <= set(cs.anchor_src) and "window" not in cs.anchor_src
    assert res.ref_peaks and all(len(v) for v in res.ref_peaks.values())
    linked = [pk for pks in cs.peaks.values() for pk in pks if pk["link"] is not None]
    assert linked                                     # paired peaks know their partner
    pid = next(i for i, s in zip(cs.anchor_id, cs.anchor_src) if s == "peak")
    off = eng.coarse_sync([a, b], sigs, eng.CoarseParams(anchor_sources=("peaks",), anchors_off={1: {pid}}))
    k = off.cams[1].anchor_id.index(pid)
    assert off.cams[1].anchor_off[k] and not off.cams[1].anchor_used[k]
    # a typed (manual) link wins over the automatic pairing and is always used, even when wrong-looking
    p = eng.CoarseParams(anchor_sources=("peaks",), manual_peak_links={1: [((0, 0), (0, 1))]})
    man = eng.coarse_sync([a, b], sigs, p).cams[1]
    k = man.anchor_id.index("m1.1")
    assert man.anchor_src[k] == "manual" and man.anchor_used[k]
    assert man.peaks[0][0]["link"] == (0, 1)
    assert "p1.1" not in man.anchor_id               # that peak is not paired automatically as well
