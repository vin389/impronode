"""Periodic ROI Sync engine: photo times from an ROI that changes every P
seconds (node_editor/periodic_roi_sync_engine.py), on synthetic data."""

import numpy as np
import pytest

from node_editor import periodic_roi_sync_engine as eng


def synth(n=3000, T=2.0013, phi=17.3, P=60.0, miss=0.15, n_false=6, jitter=0.0, seed=1, drift=0.0):
    rng = np.random.default_rng(seed)
    x = np.arange(n, dtype=float)
    t = phi + T * x + drift * (x / n) ** 2 + rng.normal(0, jitter, n)
    m = np.floor(t / P)
    true = np.flatnonzero(np.diff(m) > 0) + 1
    d = np.abs(rng.normal(0, 0.05, n))
    d[0] = 0
    seen = true[rng.random(len(true)) > miss]
    d[seen] = 1.0 + rng.random(len(seen))
    false = rng.choice(np.setdiff1d(np.arange(5, n), np.r_[true - 1, true, true + 1]), n_false, replace=False)
    d[false] = 1.5
    return t, d, true, false


def test_line_recovers_times_mod_period():
    t, d, true, false = synth()
    p = eng.SyncParams(eps=0.0)
    r = eng.solve(d, p)
    # without a reference, t is known only modulo P: compare after removing the integer periods
    off = np.round(np.median(t - r.t) / 60.0) * 60.0
    err = t - (r.t + off)
    assert np.max(np.abs(err)) < 0.3
    assert abs(r.T - 2.0013) < 2e-4
    # hard limits contain the truth
    assert np.all(t - off >= r.t_lo - 1e-6) and np.all(t - off <= r.t_hi + 1e-6)
    # false changes are not inliers
    det_in = set(r.detected[r.inlier].tolist())
    assert not (set(false.tolist()) & det_in)
    assert r.width < 1.0


def test_reference_picks_the_minute():
    t, d, *_ = synth(phi=1234.5)
    ref = np.round(t) + 3.0           # a clock 3 s off, whole seconds
    r = eng.solve(d, eng.SyncParams(eps=0.0), t_ref=ref)
    assert r.offset_source == ["t_ref"]
    assert np.max(np.abs(t - r.t)) < 0.3
    assert abs(np.median(r.ref_residual) - 3.0) < 0.6


def test_anchor_picks_the_minute():
    t, d, *_ = synth(phi=497.3)          # same phase as the first test, 8 periods later
    e = eng.Edits(anchors=[[100, float(t[100]) + 10.0]])   # clock read roughly (within P/2)
    r = eng.solve(d, eng.SyncParams(eps=0.0), edits=e)
    assert r.offset_source == ["anchors"]
    assert np.max(np.abs(t - r.t)) < 0.3


def test_false_change_edit_and_added_change():
    t, d, true, false = synth(n_false=0, miss=0.0)
    e = eng.Edits(false_changes=[int(true[3])])
    r = eng.solve(d, eng.SyncParams(eps=0.0), edits=e)
    assert int(true[3]) not in r.detected.tolist()
    d2 = d.copy()
    d2[true[5]] = 0.0
    r2 = eng.solve(d2, eng.SyncParams(), edits=eng.Edits(added_changes=[int(true[5])]))
    assert int(true[5]) in r2.detected[r2.inlier].tolist()


def test_drift_needs_pieces():
    t, d, *_ = synth(drift=8.0, miss=0.0, n_false=0)      # 8 s of bow over the test
    r1 = eng.solve(d, eng.SyncParams(n_pieces=1))
    r4 = eng.solve(d, eng.SyncParams(n_pieces=4))
    off1 = np.round(np.median(t - r1.t) / 60) * 60
    off4 = np.round(np.median(t - r4.t) / 60) * 60
    e1 = np.max(np.abs(t - r1.t - off1))
    e4 = np.max(np.abs(t - r4.t - off4))
    assert e4 < 1.0
    assert e4 < e1


def test_change_signal_ignores_one_photo_disturbance():
    rng = np.random.default_rng(0)
    crops = np.full((40, 10, 10), 100, np.uint8)
    crops[:, :5] = 30
    crops[20:, 5:, :5] = 200          # a lasting change at 20
    crops[10, 2:8, 2:8] = 250         # a one-photo disturbance at 10
    crops = np.clip(crops + rng.normal(0, 2, crops.shape), 0, 255).astype(np.uint8)
    d = eng.change_signal(crops, step_window=3, blur=0)
    assert np.argmax(d) == 20
    assert d[10] < 0.3 * d[20] and d[11] < 0.3 * d[20]


def test_clock_parse_format():
    assert eng.parse_clock("22:59") == 22 * 3600 + 59 * 60
    assert eng.parse_clock("10:00:05.5") == 36005.5
    assert eng.format_clock(36005.5) == "10:00:05.500"


def test_params_roundtrip():
    p = eng.SyncParams(period=30.0, n_pieces=3, normalize=False)
    assert eng.SyncParams.from_dict(p.to_dict()) == p
    e = eng.Edits(false_changes=[5, 3, 5], anchors=[[2, 7.5]])
    assert eng.Edits.from_dict(e.to_dict()).to_dict() == {"false_changes": [3, 5], "added_changes": [],
                                                           "anchors": [[2, 7.5]]}


def test_segments_have_their_own_offset():
    # a camera restarted after photo 1500: new phase, same interval
    t, d, *_ = synth(n=3000, miss=0.1, n_false=3)
    t2 = t.copy()
    t2[1500:] += 373.7                      # gap of 6 minutes and a bit
    m = np.floor(t2 / 60.0)
    d2 = np.abs(np.random.default_rng(5).normal(0, 0.05, len(t)))
    ch = np.flatnonzero(np.diff(m) > 0) + 1
    ch = ch[ch != 1500]
    d2[ch] = 1.2
    seg = (np.arange(3000) >= 1500).astype(int)
    x = np.arange(3000.0)
    x[1500:] += 187                         # the slot counter knows the gap (373.7 / 2.0013 = 186.7)
    e = eng.Edits(anchors=[[10, float(t2[10])], [2000, float(t2[2000]) + 5.0]])
    r = eng.solve(d2, eng.SyncParams(eps=0.0), x=x, seg=seg, edits=e)
    assert r.offset_source == ["anchors", "anchors"]
    assert np.max(np.abs(t2 - r.t)) < 0.6
    assert np.all(t2 >= r.t_lo - 1e-6) and np.all(t2 <= r.t_hi + 1e-6)
    # without the second anchor, the slot gap guesses the minute
    r2 = eng.solve(d2, eng.SyncParams(eps=0.0), x=x, seg=seg, edits=eng.Edits(anchors=[[10, float(t2[10])]]))
    assert r2.offset_source == ["anchors", "slot gap"]
    assert np.max(np.abs(t2 - r2.t)) < 0.6


def test_anchor_minute_reading():
    t, d, *_ = synth(phi=82200.0 + 17.3)              # around 22:50
    k = 500
    shown = np.floor(t[k] / 60.0) * 60.0              # the clock shows HH:MM of photo k
    r = eng.solve(d, eng.SyncParams(eps=0.0), edits=eng.Edits(anchors=[[k, float(shown)]]))
    assert np.max(np.abs(t - r.t)) < 0.3
    assert eng.anchor_shift(59.0, 120.0, 60.0) == 2     # HH:MM: put 59 s into [120, 180)
    assert eng.anchor_shift(59.0, 125.0, 60.0) == 1     # a time: nearest
