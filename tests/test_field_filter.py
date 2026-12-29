"""Field filters on a strain field with a known answer."""
import numpy as np
import pytest

from node_editor import field_filter as ff
from node_editor import surface_field_engine as sf

X, Y = np.meshgrid(np.arange(23) * 25.0, np.arange(97) * 25.0)
X0 = np.stack([X, 0 * X, Y], -1)
SMOOTH = [k for k in ff.FILTERS if k not in ("none", "outliers only")]


def exact():
    """Bending, twist and a yield band about 100 mm high."""
    d = np.zeros(X0.shape)
    d[..., 0] = 6 * (Y / 2400) ** 2 + 0.6 * np.tanh((Y - 900) / 50)
    d[..., 2] = -0.0025 * (X - 275) * Y / 600
    return d


def base(d):
    q = sf.strain(X0, d, 1)
    return np.stack([q[k] for k in ("euu", "evv", "guv")], -1).astype(float)


@pytest.fixture(scope="module")
def field():
    rng = np.random.default_rng(1)
    d = exact() + rng.normal(0, 0.05, X0.shape)
    bad = rng.random(X.shape) < 0.01
    d[bad] += rng.normal(0, 1, (bad.sum(), 3))
    d[40:44, 8:11] = np.nan
    v = base(d)
    return v, base(exact()), np.isfinite(v).all(-1)


@pytest.mark.parametrize("kind", ff.FILTERS[1:])
def test_less_noise_same_holes_band_kept(kind, field):
    v, true, ok = field
    f = ff.filter_field(v, kind)
    assert np.array_equal(np.isfinite(f).all(-1), ok)

    def rms(a):
        return np.sqrt(np.mean((a - true)[ok] ** 2))
    assert rms(f) < rms(v) * (0.45 if kind == "outliers only" else 0.35)
    band = ok & (np.abs(Y - 900) < 30)
    assert f[band][:, 2].mean() / true[band][:, 2].mean() > 0.85


@pytest.mark.parametrize("kind", SMOOTH)
def test_constant_and_plane(kind):
    c = np.full((12, 9), 0.7)
    c[3, 4] = np.nan
    f = ff.filter_field(c, kind, 2)
    assert np.isnan(f[3, 4]) and np.nanmax(np.abs(f - c)) < 1e-9
    if kind == "local fit":                                      # exact for a plane, at borders and holes too
        p = 0.01 * np.arange(12)[:, None] - 0.02 * np.arange(9)[None]
        p[5, 5] = np.nan
        for half in (1, 2, 3):
            assert np.nanmax(np.abs(ff.filter_field(p, kind, half, limit=0) - p)) < 1e-9


def test_outliers_only_changes_only_outliers():
    rng = np.random.default_rng(0)
    v = rng.normal(0, 1, (30, 20, 3))
    v[10, 10, 1] = 50
    f = ff.filter_field(v, "outliers only", limit=8)
    assert np.any(f != v, axis=2).sum() == 1 and abs(f[10, 10, 1]) < 3
    assert np.array_equal(ff.filter_field(v, "none"), v)


def test_principal_strain_from_filtered_components_is_less_biased(field):
    v, true, ok = field
    def gmax(a): return sf.derived_strains(*np.moveaxis(a, -1, 0))["gmax"]
    good = np.median((gmax(ff.filter_field(v, "mean")) - gmax(true))[ok])
    late = np.median((ff.filter_field(gmax(v), "mean") - gmax(true))[ok])
    assert abs(good) < 0.5 * abs(late)


def test_time_filter_has_no_lag_and_stops_at_pauses():
    t = np.r_[0:10, 100:110].astype(float)
    assert ff.time_window(5, 20, 2, t) == [3, 4, 5, 6, 7]
    assert ff.time_window(0, 20, 2, t) == [0] and ff.time_window(9, 20, 2, t) == [9]
    assert ff.time_window(8, 20, 2, t) == [7, 8, 9] and ff.time_window(8, 20, 2) == [6, 7, 8, 9, 10]
    ramp = np.arange(5.0)[:, None, None, None] * np.ones((1, 3, 3, 2))
    ramp[4, 0, 0] = np.nan
    ramp[2, 2, 2] = np.nan
    for kind in ff.TIME_FILTERS[1:]:
        f = ff.filter_time(ramp, kind)
        assert np.isnan(f[2, 2]).all() and np.allclose(f[~np.isnan(f)], 2)


def test_tiny_and_empty_meshes():
    for kind in ff.FILTERS:
        assert np.isfinite(ff.filter_field(np.ones((2, 1, 3)), kind, 3)).all()
        assert np.isnan(ff.filter_field(np.full((4, 4, 3), np.nan), kind)).all()


@pytest.mark.parametrize("kind", ff.FILTERS[1:])
def test_filtered_displacement_gives_no_false_strain_at_borders(kind):
    d = 1e-2 * np.stack([X, 0.3 * Y, X - Y], -1)                             # constant strain, steep slope
    d[40:44, 8:11] = np.nan
    f = ff.filter_displacement(d, kind, 2)
    assert np.array_equal(np.isfinite(f), np.isfinite(d)) and np.nanmax(np.abs(f - d)) < 1e-6


def test_adaptive_time_filter_averages_holds_and_keeps_steps():
    rng = np.random.default_rng(3)
    s = 1e-3 * rng.standard_normal((11, *X.shape, 3))
    f = ff.filter_time(s, "adaptive", np.full(3, 1e-3))
    assert f.std() < 0.55 * s[5].std()                                       # hold: close to a mean of 11
    s[6:] += 0.02                                                            # load step right after the middle time
    f = ff.filter_time(s, "adaptive", np.full(3, 1e-3))
    assert abs(f.mean() - s[5].mean()) < 1e-4 and ff.filter_time(s, "mean").mean() > 5e-3
