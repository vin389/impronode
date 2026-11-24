"""Sync markers (node_editor/marker_engine.py) on synthetic image sequences."""

import cv2
import numpy as np

from node_editor import marker_engine as me

H, W = 120, 160
LAMP = (60, 40, 80, 60)                          # u0 v0 u1 v1
ANCHOR = (90, 35, 120, 65)                       # textured patch next to the lamp
ON = [(10, 14), (30, 34), (50, 54)]              # frames [on, off) of the flashes


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(40, 200, size=(H // 4, W // 4)).astype(np.uint8)
    return cv2.resize(t, (W, H), interpolation=cv2.INTER_NEAREST)


def _frames(n=64, move=False, noise=2.0, seed=1):
    rng = np.random.default_rng(seed)
    base = _texture()
    out = []
    for k in range(n):
        img = base.astype(np.float64).copy()
        u0, v0, u1, v1 = LAMP
        img[v0:v1, u0:u1] = 220 if any(a <= k < b for a, b in ON) else 30
        if move:                                  # the whole scene (lamp + anchor) shifts
            dx, dy = round(6 * np.sin(k / 4)), round(4 * np.cos(k / 5))
            img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
        img += rng.normal(0, noise, img.shape)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def _write(tmp_path, frames, name="cam"):
    d = tmp_path / name
    d.mkdir()
    paths = []
    for k, f in enumerate(frames):
        p = d / f"f{k:04d}.png"
        cv2.imwrite(str(p), f)
        paths.append(str(p))
    return paths


def test_change_and_brightness_events_of_a_flashing_lamp(tmp_path):
    paths = _write(tmp_path, _frames())
    regs = [me.MarkerRegion(LAMP, "change"), me.MarkerRegion(LAMP, "brightness")]
    sig = me.compute_signals("images", paths, regs, blur=1.0)
    assert sig.values.shape == (64, 2) and sig.values[0, 0] == 0.0
    ev, _s, thr = me.detect_events(sig.values[:, 0], "change", 6, 3)
    assert ev.tolist() == [10, 14, 30, 34, 50, 54] and np.isfinite(thr)
    ev, _s, _t = me.detect_events(sig.values[:, 1], "brightness", 6, 3, edges="rise")
    assert ev.tolist() == [10, 30, 50]
    ev, _s, _t = me.detect_events(sig.values[:, 1], "brightness", 6, 3, edges="fall")
    assert ev.tolist() == [14, 34, 54]


def test_moving_marker_follows_its_anchor(tmp_path):
    paths = _write(tmp_path, _frames(move=True))
    gray0 = cv2.imread(paths[0], cv2.IMREAD_GRAYSCALE)
    tmpl = me.cut_template(gray0, ANCHOR)
    tracked = me.MarkerRegion(LAMP, "brightness", anchor=ANCHOR, template=tmpl)
    sig = me.compute_signals("images", paths, [tracked], blur=1.0, search=20)
    assert np.nanmin(sig.corr) > 0.9                                   # the anchor is never lost
    ev, _s, _t = me.detect_events(sig.values[:, 0], "brightness", 6, 3, edges="rise")
    assert ev.tolist() == [10, 30, 50]
    k = 7
    assert np.allclose(sig.shift[k, 0], (round(6 * np.sin(k / 4)) - round(6 * np.sin(0)),
                                        round(4 * np.cos(k / 5)) - round(4 * np.cos(0))), atol=0.3)


def test_video_is_read_in_order(tmp_path):
    frames = _frames(n=40)
    path = str(tmp_path / "lamp.avi")
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
    for f in frames:
        wr.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    wr.release()
    sig = me.compute_signals("video", [path], [me.MarkerRegion(LAMP, "brightness")])
    assert sig.n_frames == 40
    ev, _s, _t = me.detect_events(sig.values[:, 0], "brightness", 6, 3, edges="rise")
    assert ev.tolist() == [10, 30]


def test_no_events_without_change_and_cancel(tmp_path):
    flat = np.full(50, 7.0)
    assert len(me.detect_events(flat, "change")[0]) == 0
    paths = _write(tmp_path, _frames(n=10))
    try:
        me.compute_signals("images", paths, [me.MarkerRegion(LAMP)], cancelled=lambda: True)
        raise AssertionError("not cancelled")
    except me.Cancelled:
        pass


def test_match_events_pairs_nearest_within_half_the_spacing():
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    cam = np.array([1.03, 2.04, 3.6, 9.0])                 # 3.6 pairs with 4.0 (nearer); 9.0 is too far
    pairs = me.match_events(ref, cam)
    assert [(i, j) for i, j, _d in pairs] == [(0, 0), (1, 1), (3, 2)]
    st = me.pair_stats([d for _i, _j, d in pairs[:2]])
    assert st["n"] == 2 and abs(st["mean"] - 0.035) < 1e-9
