"""Joint (bundle adjustment) calibration of several cameras, network_engine.py."""

import math

import cv2
import numpy as np
import pytest

from node_editor import network_engine as ne

SIZE = (1280, 960)
K_TRUE = [np.array([[1100.0, 0, 640], [0, 1100, 480], [0, 0, 1]]),
          np.array([[1500.0, 0, 630], [0, 1500, 490], [0, 0, 1]]),
          np.array([[900.0, 0, 650], [0, 900, 470], [0, 0, 1]])]
D_TRUE = [np.array([-0.08, 0.02, 0, 0, 0]), np.zeros(5), np.array([0.05, 0, 0, 0, 0])]


def _look_at(C, target=(500, 400, 150)):
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return R, -R @ C


CENTERS = [np.array([-1500.0, -2500, 900]), np.array([500.0, -3200, 1200]), np.array([2600.0, -2000, 700])]


def _scene(noise=0.3, seed=0, wrong=None):
    rng = np.random.default_rng(seed)
    P = rng.uniform([0, 0, 0], [1000, 800, 300], size=(40, 3))
    cams = []
    for c, (K, D, C) in enumerate(zip(K_TRUE, D_TRUE, CENTERS)):
        R, t = _look_at(C)
        rv = cv2.Rodrigues(R)[0]
        px, _ = cv2.projectPoints(P, rv, t, K, D)
        px = px.reshape(-1, 2) + rng.normal(0, noise, (len(P), 2))
        obs = {f"P{i}": (px[i, 0], px[i, 1], 1.0) for i in range(len(P))
               if 0 <= px[i, 0] < SIZE[0] and 0 <= px[i, 1] < SIZE[1] and not (c == 2 and i < 4)}
        cams.append(ne.NetCamera(f"C{c + 1}", SIZE, K.copy(), D.copy(), obs=obs))
    if wrong is not None:                                     # one wrong click
        c, pid = wrong
        u, v, w = cams[c].obs[pid]
        cams[c].obs[pid] = (u + 25, v - 15, w)
    return P, cams


@pytest.mark.parametrize("noise", [0.0, 0.3])
def test_known_points_datum_fixes_everything(noise):
    P, cams = _scene(noise=noise)
    known = {f"P{i}": P[i] for i in range(6)}
    res = ne.solve_network(ne.NetProblem(cams, known=known))
    assert res.datum == "known" and res.success
    for i in range(6, 40):
        e = np.linalg.norm(res.points[f"P{i}"] - P[i])
        assert e < (1e-6 if noise == 0 else 4 * np.linalg.norm(res.point_std[f"P{i}"])), (i, e)
    for c, C in enumerate(CENTERS):
        R = cv2.Rodrigues(np.array(res.rvec[c]))[0]
        assert np.linalg.norm(-R.T @ np.array(res.tvec[c]) - C) < (1e-6 if noise == 0 else 10)
    assert res.rms < 2 * noise + 1e-9 and not res.suspicious
    assert np.all(res.point_std["P0"] == 0)                   # fixed


@pytest.mark.parametrize("noise", [0.0, 0.3])
def test_321_datum_with_a_scale_bar_and_free_focal_lengths(noise):
    P, cams = _scene(noise=noise)
    for cam in cams:
        cam.K = cam.K.copy()
        cam.K[0, 0] *= 1.05                                   # start 5 % off
        cam.K[1, 1] *= 1.05
        cam.free = ("fx",)
        cam.fix_aspect = True
    d = float(np.linalg.norm(P[10] - P[20]))
    prob = ne.NetProblem(cams, distances=[ne.NetDistance("P10", "P20", d, 0.5),
                                          ne.NetDistance("P11", "P30", float(np.linalg.norm(P[11] - P[30])), 0.5,
                                                         check=True)],
                         datum="321", datum_pts=("P0", "P1", "P2"))
    res = ne.solve_network(prob)
    R, O = ne.frame_321(P[0], P[1], P[2])
    truth = {f"P{i}": R @ (P[i] - O) for i in range(40)}
    err = max(np.linalg.norm(res.points[k] - truth[k]) for k in truth if k in res.points)
    assert err < (1e-6 if noise == 0 else 20.0), err         # the datum points' own noise adds here
    assert np.allclose(res.points["P0"], 0, atol=1e-6) and abs(res.points["P1"][1]) < 1e-6
    for c in range(3):
        fx, sd = res.K[c][0][0], res.cam_std[c]["fx"]
        assert abs(fx - K_TRUE[c][0, 0]) < (1e-6 if noise == 0 else 4 * sd), (c, fx, sd)
    check = [x for x in res.distances if x[5]][0]
    assert abs(check[3] - check[2]) < (1e-6 if noise == 0 else 4 * check[4] + 1.0)


def test_a_wrong_click_is_listed_as_suspicious():
    P, cams = _scene(wrong=(1, "P15"))
    res = ne.solve_network(ne.NetProblem(cams, known={f"P{i}": P[i] for i in range(6)}))
    assert res.suspicious and res.suspicious[0][:2] == (1, "P15")


def test_messages_for_missing_scale_and_unconnected_camera():
    P, cams = _scene()
    with pytest.raises(ne.NetworkError, match="scale"):
        ne.solve_network(ne.NetProblem(cams, datum="camera"))
    cams[2].obs = dict(list(cams[2].obs.items())[:3])
    with pytest.raises(ne.NetworkError, match="not connected"):
        ne.solve_network(ne.NetProblem(cams, distances=[ne.NetDistance("P10", "P20", 100.0)], datum="camera"))
