"""Known geometry -> known errors, displacements and strains."""
import cv2
import numpy as np
import pytest

from node_editor import cam_params as cp
from node_editor import field_render as fr
from node_editor import surface_field_engine as sf


def cameras():
    K = np.array([[3000.0, 0, 2000], [0, 3000, 1500], [0, 0, 1]])
    D = np.array([-0.05, 0.02, 0.0005, -0.0003, 0.0])
    out = []
    for x, y in ((-900, 100), (-500, -300), (600, -200), (1000, 200)):
        C = np.array([x + 500.0, y + 500, -2500])
        z = np.array([500.0, 500, 0]) - C
        z /= np.linalg.norm(z)
        a = np.cross([0, 1.0, 0], z)
        a /= np.linalg.norm(a)
        R = np.stack([a, np.cross(z, a), z])
        out.append(cp.pack((4000, 3000), cv2.Rodrigues(R)[0], -R @ C, K, D))
    return cp.stack(out)


SHAPE = (9, 6)


def mesh():
    j, i = np.meshgrid(np.arange(SHAPE[1]) * 25.0 + 400, np.arange(SHAPE[0]) * 25.0 + 400)
    return np.stack([j, i, 4 * np.sin(j / 200)], -1).reshape(-1, 3)


def test_exact_points_have_no_error_and_known_shift_is_found():
    cams, X = sf.cams_of(cameras()), mesh()
    r = sf.triangulation_errors(cams, sf.project_all(cams, X))
    assert np.allclose(r["xw"], X, atol=1e-5)
    assert np.nanmax(np.abs(r["err"])) < 1e-5 and np.nanmax(r["miss"]) < 1e-5 and np.nanmax(r["shift"]) < 1e-4
    p = sf.project_all(cams, X)
    p[3, :, 0] += 5                                       # one camera wrong
    r = sf.triangulation_errors(cams, p)
    assert np.all(np.argmax(r["shift"], 0) == 3)
    # least squares: no other point has a smaller sum of squares
    best = np.sum(r["err"] ** 2)
    for d in np.eye(3) * 0.01:
        for s in (-1, 1):
            assert np.sum((sf.project_all(cams, r["xw"] + s * d) - p) ** 2) > best


def test_sigma_agrees_with_monte_carlo():
    cams, X = sf.cams_of(cameras()), mesh()[:1].repeat(4000, 0)
    p = sf.project_all(cams, X) + np.random.default_rng(1).normal(0, 0.2, (4, 4000, 2))
    r = sf.triangulation_errors(cams, p, noise_px=0.2, leave_out=False)
    C = np.cov((r["xw"] - X).T)
    assert np.allclose(np.sqrt(np.linalg.eigvalsh(C)), np.sqrt(np.linalg.eigvalsh(r["cov"][0])), rtol=0.06)
    auto = sf.triangulation_errors(cams, p, leave_out=False)["sigma"]      # noise taken from the residuals
    assert np.sqrt(np.mean(auto ** 2)) == pytest.approx(r["sigma"][0], rel=0.06)


def test_rays_meet_the_point_and_pair_points():
    cams, X = sf.cams_of(cameras()), mesh()
    p = sf.project_all(cams, X)
    p[1, :, 1] += 3
    r = sf.triangulation_errors(cams, p)
    v = r["xw"][None] - r["foot"]
    assert np.abs((v * r["dirs"]).sum(-1)).max() < 1e-6
    pairs = sf.pair_points(r["centres"], r["dirs"][:, 0])
    assert len(pairs) == 6 and max(d for *_x, d in pairs) > 0.1


def test_camera_dropout_does_not_move_a_point_and_gate():
    cams, X = sf.cams_of(cameras()), mesh()
    bias = np.random.default_rng(0).normal(0, 1.0, (4, len(X), 2))        # calibration error, the same at all times
    u = np.array([3.0, -2.0, 5.0])
    p0 = sf.project_all(cams, X) + bias
    pts = np.stack([p0, sf.project_all(cams, X + u) + bias, sf.project_all(cams, X + u) + bias,
                    sf.project_all(cams, X + u) + bias])
    pts[2, 0] = pts[2, 2] = np.nan                                         # two cameras lost
    pts[3, 1, :, 0] += 40                                                  # wrong match in camera 2
    r = sf.displacement(cams, p0, pts)
    assert np.nanmax(np.abs(r["disp"][0])) < 1e-4
    for k in (1, 2, 3):
        assert np.allclose(r["disp"][k], u, atol=0.03)
    assert (r["n_cam"][2] == 2).all() and (r["n_cam"][3] == 3).all() and (r["cam_bits"][3] == 0b1101).all()


def test_strain_of_a_known_deformation():
    X = mesh().reshape(*SHAPE, 3)
    X[..., 2] = 0
    F = np.array([[1.01, 0.004, 0], [0.002, 0.995, 0], [0, 0, 1]])
    R = cv2.Rodrigues(np.array([0.1, -0.2, 0.3]))[0]
    d = X @ (R @ F).T - X
    s = sf.strain(X, d[None])
    E = 0.5 * (F.T @ F - np.eye(3))
    mid = (0, 4, 3)
    assert s["euu"][mid] == pytest.approx(E[0, 0], abs=1e-6)
    assert s["evv"][mid] == pytest.approx(E[1, 1], abs=1e-6)
    assert s["guv"][mid] == pytest.approx(2 * E[0, 1], abs=1e-6)
    assert np.isnan(s["euu"][0, 0, 0])
    w = np.linalg.eigvalsh(E[:2, :2])
    assert (s["e2"][mid], s["e1"][mid]) == pytest.approx(tuple(w), abs=1e-6)


def test_neighbour_deviation_and_jitter():
    g = sf.index_grid(SHAPE)
    d = g @ np.array([[0.01, 0.3], [-0.2, 0.02]]) + [5, 6]
    d = d.reshape(-1, 2)
    assert np.nanmax(np.abs(sf.neighbour_deviation(d, SHAPE))) < 1e-9
    d[20] += [2, 0]
    e = sf.neighbour_deviation(d, SHAPE)
    assert e[20] == pytest.approx([2, 0]) and np.isnan(e[0]).all()
    n = np.random.default_rng(0).normal(0, 0.3, (3, 20000))
    assert np.std(sf.time_jitter(*n)) == pytest.approx(0.3, rel=0.03)


def test_group_lines():
    rng = np.random.default_rng(0)
    a = np.concatenate([rng.normal(0, 1, (30, 2)), rng.normal(0, 1, (30, 2)), [[0, 0]], [[500, 500], [501, 500]]])
    b = np.concatenate([rng.normal(0, 1, (30, 2)), rng.normal(300, 1, (30, 2)), [[900, 0]], [[500, 0], [501, 0]]])
    g = fr.group_lines(a, b, 10, 10, 5)
    assert sorted(len(x) for _i, x in g) == [1, 1, 1, 30, 30]              # the wrong mapping (60) keeps its line
    assert (60, 1) in [(i, len(x)) for i, x in g]
    assert sorted(np.concatenate([x for _i, x in g])) == list(range(63))
    x, y = np.meshgrid(np.arange(40.0), np.arange(30.0))
    p = np.c_[x.ravel(), y.ravel()]
    r = fr.auto_radius(p, p, 100, 100, 5)
    assert 0.01 <= r <= 0.0201 and fr.auto_radius(p, p, 100, 100, 5, limit=0.005) == 0.005
    assert len(fr.group_lines(a, b, 10, 10, 1)) == 63 and len(fr.group_lines(a, b, 10, 10, 31)) == 63


def test_flat_layout_unfolds_an_l_shape():
    a = np.stack([*np.meshgrid(np.arange(5) * 10.0, np.arange(7) * 10.0), np.zeros((7, 5))], -1)
    b = a[..., [2, 1, 0]] + [40, 0, 5]                                     # turned by 90 degrees
    q = sf.flat_layout(np.concatenate([a.reshape(-1, 3), b.reshape(-1, 3)]), [35, 35], [(7, 5), (7, 5)])
    assert q[:35, 0].max() < q[35:, 0].min() and np.ptp(q[35:, 0]) == pytest.approx(40)


def test_flat_view_is_turned_like_the_photo_and_first_complete():
    cams, X = sf.cams_of(cameras()), mesh()
    A = np.eye(3)
    assert sf.flat_signs(cams, X, A) == (1, 1)
    assert sf.flat_signs(cams, X, np.diag([1, -1, -1])) == (1, -1)
    p = np.zeros((5, 2, 10, 2))
    p[:2, 1] = np.nan
    assert sf.first_complete(p) == 2


def test_photo_view_maps_pixels(tmp_path):
    im = np.zeros((800, 1200, 3), np.uint8)
    cv2.circle(im, (900, 200), 12, (255, 255, 255), -1)
    f = str(tmp_path / "a.png")
    fr.save_png(f, im)
    for w in (100, 300, 1000):
        v, M = fr.photo_view(f, (600, 100, 1200, 500), w)
        y, x = np.nonzero(v[..., 0] > 127)
        assert np.allclose([x.mean(), y.mean()], fr.apply(M, [900, 200]), atol=0.6)


def test_holds_and_their_median():
    rng = np.random.default_rng(3)
    # load up, hold, load on, hold with a pause in it, unload
    lev = np.r_[np.arange(0, 5, 1.0), np.full(20, 5.0), np.arange(6, 10, 1.0), np.full(24, 10.0), np.arange(9, 0, -1.0)]
    t = np.arange(len(lev)) * 2.0
    t[41:] += 60                                                           # 12 times before the pause, 12 after
    share = np.linspace(0, 1, 60)                                          # fixed at one end, loaded at the other
    clean = np.zeros((len(lev), 60, 3))
    clean[..., 0] = lev[:, None] * share
    d = clean + rng.normal(0, .05, clean.shape)
    d[:, 7] = np.nan
    d[12, 57:] = np.nan                                                    # some of the moving nodes lost once
    h = sf.find_holds(t, sf.motion_signal(d), 8, .4, 6)
    assert [(a[0], a[-1]) for a in h] == [(5, 24), (29, 40), (41, 52)]
    assert [len(a) for a in sf.find_holds(None, sf.motion_signal(d), 8, .4)] == [20, 24]
    assert sf.find_holds(t, sf.motion_signal(d), 30, .4, 6) == []
    lost = d.copy()
    lost[33] = np.nan                                                      # one photo not usable: the hold goes on
    assert [len(a) for a in sf.find_holds(t, sf.motion_signal(lost), 8, .4, 6)] == [20, 11, 12]
    m = sf.hold_median(d, h)
    assert m.shape == (3, 60, 3) and np.isnan(m[:, 7]).all()
    e = np.delete(m - clean[[10, 35, 45]], 7, 1)
    assert np.std(e) < .05 / 2.2
    a, b = (sf.hold_median(d, [q[k::2] for q in h]) for k in (0, 1))
    assert sf.split_half_noise(a, b) == pytest.approx(np.std(e), rel=.3)
