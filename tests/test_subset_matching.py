"""Affine and quadratic subset matching: a known warp, a buckle-like field, and their use in the tracker."""
import cv2
import numpy as np
import pytest

pytest.importorskip("numba")
from node_editor import mesh_tracking_engine as mt      # noqa: E402
from node_editor import subset_matching_engine as sm    # noqa: E402
from test_mesh_tracking import _speckle                 # noqa: E402


def _points():
    y, x = np.mgrid[150:760:60, 150:960:60]
    return np.c_[x.ravel(), y.ravel()] + 0.3


def _rms(e):
    return float(np.sqrt(np.nanmean(e ** 2)))


def test_affine_follows_rotation_and_strain():
    ref, p0 = _speckle(), _points()
    A = np.array([[1.004, .03, -8.3], [-.028, .99, 14.7]])
    img = cv2.warpAffine(ref, A, ref.shape[::-1], flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    true = p0 @ A[:, :2].T + A[:, 2]
    start = true + np.random.default_rng(0).uniform(-1, 1, true.shape)
    for order in sm.ORDERS:
        q, cc = sm.refine(sm.prepare(ref), sm.prepare(img), p0, start, 41, order)
        assert np.isfinite(q).all() and cc.min() > .95
        assert _rms(q - true) < 0.03


def test_quadratic_does_not_flatten_a_buckle():
    ref, p0 = _speckle(), _points()

    def d(p):
        return np.stack([4 * np.sin(2 * np.pi * (p[..., 0] + p[..., 1]) / 160) + 2.3,
                         2 * np.cos(2 * np.pi * (p[..., 0] - p[..., 1]) / 160) - 1.6], -1)
    y, x = np.mgrid[0:ref.shape[0], 0:ref.shape[1]].astype(float)
    q = np.stack([x, y], -1)
    s = q.copy()
    for _ in range(40):                                  # the inverse field
        s = q - d(s)
    img = cv2.remap(ref, s[..., 0].astype(np.float32), s[..., 1].astype(np.float32), cv2.INTER_LANCZOS4)
    true = p0 + d(p0)
    a, _c = sm.refine(sm.prepare(ref), sm.prepare(img), p0, true, 31, "affine")
    b, _c = sm.refine(sm.prepare(ref), sm.prepare(img), p0, true, 31, "quadratic")
    assert np.isfinite(a[:, 0]).mean() > .95 and np.isfinite(b[:, 0]).mean() > .95
    assert _rms(b - true) < 0.5 * _rms(a - true)


def test_missing_points_and_unknown_order():
    ref = sm.prepare(_speckle())
    p = np.array([[300.0, 300], [np.nan, np.nan], [3, 3]])      # good, not seen, at the border
    q, cc = sm.refine(ref, ref, p, p, 41, "quadratic")
    assert np.allclose(q[0], p[0], atol=1e-3) and np.isnan(q[1:]).all() and (cc[1:] == 0).all()
    with pytest.raises(ValueError, match="unknown matching"):
        sm.refine(ref, ref, p, p, 41, "cubic")


def test_tracker_matching_option(tmp_path):
    ref, p0 = _speckle(), _points()
    files, true = [], []
    for k in range(4):
        a = np.radians(0.9 * k)
        A = np.array([[np.cos(a), -np.sin(a), 6.0 * k], [np.sin(a), np.cos(a), -5.0 * k]])
        files.append(str(tmp_path / f"{k}.png"))
        cv2.imwrite(files[-1], cv2.warpAffine(ref, A, ref.shape[::-1], flags=cv2.INTER_CUBIC,
                                              borderMode=cv2.BORDER_REFLECT))
        true.append(p0 @ A[:, :2].T + A[:, 2])
    err = {}
    for m in mt.MATCHING:
        s = mt.TrackSettings(template=41, search=25, first_search=30, neighbor_tol=0, matching=m)
        r = mt.track_camera(files, [1, 2, 3], p0, files[0], s)
        err[m] = _rms(r["pts"] - np.array(true[1:]))
        assert np.isfinite(r["pts"]).mean() > .99
    assert err["affine"] < 0.03 and err["quadratic"] < 0.05 and err["template"] > 2 * err["affine"]
    assert mt.TrackSettings().matching == "template"
    with pytest.raises(ValueError, match="unknown matching"):
        mt.track_camera(files, [1], p0, files[0], mt.TrackSettings(matching="x"))
