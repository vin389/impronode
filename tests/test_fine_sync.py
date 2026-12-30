"""Fine Sync on a simulated cyclic wall test: three cameras like the 0924 test (one left, two right)."""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from node_editor import fine_sync_engine as fs                # noqa: E402


def look(centre, target):
    z = np.array(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    return cv2.Rodrigues(R)[0].ravel(), -R @ centre


def scene(d2=0.15, d3=-0.20, rate3=0.0, noise=0.02, calib=0.0, minutes=20, seed=0, out_of_plane=3.0):
    """d2, d3: correction (s) that has to be added to the given times of cameras 2 and 3."""
    rng = np.random.default_rng(seed)
    K = np.array([[2670, 0, 2400], [0, 2670, 2700], [0, 0, 1.0]])
    D = np.array([-0.02, 0.01, 0, 0, 0])
    cams = [(K, D, *look(np.array(c, float), (500, 0, 1000)))
            for c in ((-486, -2113, 945), (1489, -1996, 936), (1235, -2107, 965))]
    gx, gz = np.meshgrid(np.linspace(50, 950, 10), np.linspace(50, 2000, 12))
    X0 = np.stack([gx.ravel(), np.zeros(gx.size), gz.ravel()], 1)

    def world(t):
        a = np.interp(t, [0, 60 * minutes], [10, 40]) * np.sin(2 * np.pi * t / 90.0 + 0.4 * np.sin(t / 200))
        X = X0.copy()
        X[:, 0] += a * X0[:, 2] / 2000
        X[:, 2] += -a * (X0[:, 0] - 500) / 2000 * 0.8
        X[:, 1] += out_of_plane * np.sin(t / 300.0) * X0[:, 2] / 2000
        return X
    T = 60.0 * minutes
    given, pts = [], []
    for c, (dt, off, rate) in enumerate(((2.002, 0, 0), (2.002, d2, 0), (1.992, d3, rate3))):
        t = np.arange(0.3 * c, T, dt)
        t = t[~((t > 0.5 * T) & (t < 0.5 * T + 60))]                      # a pause
        true = t + off + rate * (t - T / 2) / (T / 2)
        given.append(t)
        k, d, r, tv = cams[c]
        pts.append(np.stack([cv2.projectPoints(world(x), r, tv, k, d)[0].reshape(-1, 2) for x in true])
                   + rng.normal(0, noise, (len(t), len(X0), 2)))
    if calib:                                                             # the poses used are slightly wrong
        cams = [(k, d, r + rng.normal(0, calib, 3) * (c > 0), tv) for c, (k, d, r, tv) in enumerate(cams)]
    return cams, pts, given


class TestFineSync(unittest.TestCase):
    def test_offsets(self):
        cams, pts, t = scene()
        r = fs.solve(cams, pts, t, 0, "offset")
        self.assertAlmostEqual(r["par"][0, 0], 0.15, delta=0.01)
        self.assertAlmostEqual(r["par"][1, 0], -0.20, delta=0.01)
        self.assertLess(r["median1"], 0.5 * r["median0"])
        self.assertTrue((r["sigma"][:, 0] < 0.02).all())
        np.testing.assert_array_equal(r["new_times"][0], t[0])
        k = int(np.argmin(r["curves"]["common"]))
        self.assertLess(abs(r["curves"]["shift"][k]), 0.06)

    def test_rate_and_calibration_error(self):
        cams, pts, t = scene(rate3=0.10, calib=5e-4, seed=1)
        r = fs.solve(cams, pts, t, 0, "offset+rate")
        self.assertAlmostEqual(r["par"][0, 0], 0.15, delta=0.03)
        self.assertAlmostEqual(r["par"][1, 0], -0.20, delta=0.03)
        self.assertAlmostEqual(r["par"][1, 1], 0.10, delta=0.03)
        err = np.abs(r["par"][:, :2] - [[0.15, 0.0], [-0.20, 0.10]])
        self.assertTrue((err < 4 * r["sigma"][:, :2] + 0.01).all(), (err, r["sigma"]))

    def test_segments(self):
        cams, pts, t = scene(d3=0.0)
        late = t[2] > 600
        t[2] = t[2] - np.where(late, 0.12, -0.08)
        r = fs.solve(cams, pts, t, 0, "offset", seg_cams=[2])
        self.assertEqual(r["par"].shape, (2, 3))
        self.assertTrue((r["par"][0, 1:] == 0).all())
        got = r["par"][1, 0] + r["par"][1, 1:]
        np.testing.assert_allclose(got, [-0.08, 0.12], atol=0.03)
        self.assertAlmostEqual(r["par"][0, 0], 0.15, delta=0.02)
        self.assertEqual(r["sd"].shape, (2, len(r["T"])))
        # a segment whose clock is known (0.004 s) keeps its time, the uncertain one is corrected
        r = fs.solve(cams, pts, t, 0, "offset", seg_cams=[2], seg_sigma={2: np.where(late, 0.29, 0.004)})
        self.assertLess(abs(r["par"][1, 1]), 0.03)

    def test_depth_check_sees_a_common_shift(self):
        cams, pts, t = scene(d2=0.2, d3=0.2)
        cams2 = [t[0], t[1], t[2]]
        for corr, want in ((0.0, 0.2), (0.2, 0.0)):
            tt = [cams2[0], cams2[1] + corr, cams2[2] + corr]
            r = fs.solve(cams, pts, tt, 0, "offset", iterations=1, prior=1e-6)
            c = fs.depth_check(r["T"], r["X"], r["gain"])
            self.assertAlmostEqual(c["shift"], want, delta=0.03)

    def test_two_cameras_and_missing_points(self):
        cams, pts, t = scene()
        pts[1][:, :40] = np.nan
        pts[2][100:300, 40:60] = np.nan
        r = fs.solve(cams, pts, t, 0, "offset")
        self.assertAlmostEqual(r["par"][1, 0], -0.20, delta=0.02)
        r = fs.solve(cams, [pts[0], None, pts[2]], [t[0], None, t[2]], 0, "offset")
        self.assertEqual(r["movers"], [2])
        self.assertAlmostEqual(r["par"][0, 0], -0.20, delta=0.03)
        with self.assertRaises(ValueError):
            fs.solve(cams, [pts[0], None, None], t, 0)


class TestFineSyncNode(unittest.TestCase):
    def test_run_save_reload_and_changed_inputs(self):
        import tempfile
        import tkinter as tk
        from node_editor import cam_params as cp, project_context
        from node_editor.nodes.fine_sync_node import FineSyncNode
        cams, pts, t = scene(minutes=8)
        names = ["A_Left", "B_Right", "C_Right"]
        ts = {"names": names, "set_sizes": [120], "grid_shapes": [[12, 10]], "p0": np.stack([p[0] for p in pts]),
              "corrected": True, "motion": [None] * 3, "extra": {},
              "cams": [{"files": [f"{i}.jpg" for i in range(len(p))], "frames": np.arange(len(p)), "pts": p,
                        "cc": np.ones(p.shape[:2]), "status": np.ones(p.shape[:2], np.int8), "done": len(p),
                        "ref_file": "0.jpg"} for p in pts]}
        rows = cp.stack([cp.pack((4800, 5400), r, tv, k, d) for k, d, r, tv in cams])
        tl = np.full((4, max(map(len, t))), np.nan)                      # timeline rows in another order, plus one more
        for row, c in ((0, 2), (1, 0), (3, 1)):
            tl[row, :len(t[c])] = t[c]
        tl[2, :] = np.arange(tl.shape[1])
        inp = {"tracks": ts, "cam_params": rows, "t": tl, "names": "C_Right\nA_Left\nBack\nB_Right"}
        root = tk.Tk()
        root.withdraw()
        with tempfile.TemporaryDirectory() as d:
            project_context.set_project_file_path(os.path.join(d, "p.xlsx"))
            try:
                n = FineSyncNode("node_1", tk.Canvas(root))
                n.build_body()
                n.set_params({"ref_camera": "A_Left", "model": "offset", "seg_cams": "3", "max_points": "60"})
                np.testing.assert_array_equal(n.compute(inp)["t"], tl)       # not solved yet: passed on
                n.run(headless=True)
                out = n.compute(inp)
                self.assertAlmostEqual(np.nanmedian((out["t"] - tl)[3]), 0.15, delta=0.03)
                self.assertAlmostEqual(np.nanmedian((out["t"] - tl)[0]), -0.20, delta=0.04)
                np.testing.assert_array_equal(out["t"][1:3], tl[1:3])
                top = tk.Toplevel(root)
                n.build_inspector(top)
                root.update()
                self.assertIn("B_Right", n._info_var.get())
                n.close_inspector()
                m = FineSyncNode("node_1", tk.Canvas(root))
                m.build_body()
                m.set_params(n.get_params())
                np.testing.assert_allclose(m.compute(inp)["t"], out["t"])
                tl2 = tl.copy()
                tl2[3] += 0.05
                np.testing.assert_array_equal(m.compute({**inp, "t": tl2})["t"], tl2)       # old result not used
            finally:
                project_context.set_project_file_path(None)
                root.destroy()


if __name__ == "__main__":
    unittest.main()
