"""Solve PnP: poses from surveyed points, wrong points dropped from every camera, node and inspector."""
import os
import sys
import tempfile
import tkinter as tk
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from node_editor import cam_params as cp, pnp_engine as pe, project_context      # noqa: E402
from node_editor.nodes.solve_pnp_node import SolvePnPNode                          # noqa: E402


def look(centre, target):
    z = np.array(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    return cv2.Rodrigues(R)[0].ravel(), -R @ centre


class TestSolvePnP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()                       # one for all tests: a second Tcl start in a process sometimes fails
        cls.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        rng = np.random.default_rng(3)
        self.K = np.array([[2670, 0, 2400], [0, 2670, 2700], [0, 0, 1.0]])
        self.D = np.array([-0.02, 0.01, 0, 0, 0])
        self.centres = [np.array(c, float) for c in ((-486, -2113, 945), (1489, -1996, 936), (1235, -2107, 965))]
        self.pose = [look(c, (500, 0, 1000)) for c in self.centres]
        self.obj = np.c_[rng.uniform(0, 1000, 24), rng.choice([0, 51.0, 200.0], 24), rng.uniform(0, 2000, 24)]
        self.img = [pe.project(self.K, self.D, r, t, self.obj) + rng.normal(0, 0.1, (24, 2)) for r, t in self.pose]
        self.img[1][5] = np.nan
        self.cams = [(self.K, self.D)] * 3

    def test_poses_and_wrong_survey_point(self):
        obj = self.obj.copy()
        obj[7] += [0, 0, 40.0]                                            # wrong coordinate: wrong in every camera
        r = pe.solve_all(self.cams, obj, self.img, np.ones(24, bool), 8.0)
        self.assertEqual(list(r["dropped"]), [7])
        for c, want in zip(r["cams"], self.centres):
            self.assertLess(np.linalg.norm(c["centre"] - want), 1.0)
            self.assertLess(c["rms"], 0.3)
        d, _ray = pe.check_points(self.cams, r["cams"], obj, self.img)
        np.testing.assert_allclose(d[7], [0, 0, -40], atol=1.0)

    def test_leave_one_out(self):
        obj = self.obj.copy()
        obj[7] += [0, 0, 40.0]
        use = np.ones(24, bool)
        use[2] = False
        base = pe.solve_all(self.cams, obj, self.img, use)["cams"]
        rows = pe.leave_one_out(self.cams, obj, self.img, use, base)
        self.assertEqual([r["i"] for r in rows], [i for i in range(24) if i != 2])
        self.assertEqual(max(rows, key=lambda r: r["obj"])["i"], 7)
        w = use.copy()
        w[7] = False                                      # the row must equal a real solve without the point
        c = pe.solve_all(self.cams, obj, self.img, w)["cams"]
        row = next(r for r in rows if r["i"] == 7)
        np.testing.assert_allclose(row["shift"], [np.linalg.norm(a["centre"] - b["centre"]) for a, b in zip(c, base)],
                                   atol=1e-6)
        self.assertEqual(rows[5 - 1]["i"], 5)
        self.assertEqual(rows[4]["shift"][1], 0.0)         # camera 2 does not see point 5
        few = np.zeros(24, bool)
        few[:4] = True
        self.assertTrue(all(r["error"] for r in pe.leave_one_out(self.cams, obj, [self.img[0]] * 3, few,
                                                                [dict(b, used=few) for b in base])))

    def test_tabs(self):
        root = self.root
        with tempfile.TemporaryDirectory() as d:
            project_context.set_project_file_path(os.path.join(d, "p.xlsx"))
            try:
                for n in "AB":
                    cv2.imwrite(os.path.join(d, n + ".png"), np.full((5400, 4800), 120, np.uint8))
                node = SolvePnPNode("node_1", tk.Canvas(root))
                node.build_body()
                rows = cp.stack([cp.pack((4800, 5400), np.zeros(3), np.zeros(3), self.K, self.D)] * 3)
                node.set_params({"cameras": "A ; 1 ; A ; A.png\nB ; 2 ; B ; B.png\nC ; 3", "leave_out": "P003"})
                inp = {"cam_params": rows, "obj_pts": self.obj, "img_pts": np.array(self.img)}
                node.compute(inp)
                node.open_inspector()
                node._inspector_win.geometry("1300x850")
                root.update()
                tabs = {node._nb.tab(t, "text"): t for t in node._nb.tabs()}
                self.assertEqual(list(tabs), ["Image", "Errors", "3D", "Undistort", "Sensitivity", "Runs", "Matches"])
                for cam in "ABC":                                       # C has no photo
                    node._cam_var.set(cam)
                    for t in tabs.values():
                        node._nb.select(t)
                        root.update()
                node._cam_var.set("A")
                node._select(5)
                node._nb.select(tabs["Image"])
                root.update()
                self.assertTrue(node._iv.canvas.find_withtag("ov"))
                node._image_click(*self.img[0][9], None)
                self.assertEqual(node._selected_point(), 9)
                node._all_var.set(True)
                node._nb.select(tabs["Errors"])
                root.update()
                self.assertEqual(len(node._bars), 3 * 24 - 1)
                node._run_loo()
                self.assertEqual(len(node._loo_tree.get_children()), 23)
                for col in ("point", "obj", "c1", "note"):
                    node._sort_loo(col)
                self.assertEqual(len(node._pair._match_items()), 23)     # A - B: point 6 not seen by B
                node.compute(inp)                                        # the same result: no new run
                self.assertEqual(len(node._runs), 1)
                self.assertEqual(node._loo_tree.get_children(), ())
                node._vars["leave_out"].set("P003 P008")
                node.compute(inp)
                self.assertEqual([r["used"] for r in node._runs], [23, 22])
                node._runs_tree.selection_set("0")
                node._run_restore()
                self.assertEqual(node._vars["leave_out"].get(), "P003")
                self.assertEqual(int(node._res["use"].sum()), 23)
                m = SolvePnPNode("node_2", tk.Canvas(root))
                m.set_params(node.get_params())
                self.assertEqual(m._runs, node._runs)
                node.compute({})                                         # without a result
                for t in tabs.values():
                    node._nb.select(t)
                    root.update()
                node.close_inspector()
            finally:
                project_context.set_project_file_path(None)

    def test_node_and_inspector(self):
        root = self.root
        with tempfile.TemporaryDirectory() as d:
            project_context.set_project_file_path(os.path.join(d, "p.xlsx"))
            try:
                node = SolvePnPNode("node_1", tk.Canvas(root))
                node.build_body()
                rows = cp.stack([cp.pack((4800, 5400), np.zeros(3), np.zeros(3), self.K, self.D)] * 3)
                node.set_params({"cameras": "A ; 1\nB ; 2\nC ; 3", "leave_out": "", "max_err": "0"})
                img = np.array(self.img)
                out = node.compute({"cam_params": rows, "obj_pts": self.obj, "img_pts": img})
                self.assertEqual(out["cam_params"].shape[0], 3)
                u = cp.unpack(cp.split(out["cam_params"])[2])
                R = cv2.Rodrigues(u["rvec"])[0]
                self.assertLess(np.linalg.norm(-R.T @ np.ravel(u["tvec"]) - self.centres[2]), 1.0)
                self.assertTrue(np.isnan(out["pt_err"][1, 5]))
                top = tk.Toplevel(root)
                node.build_inspector(top)
                root.update()
                node.close_inspector()
                m = SolvePnPNode("node_2", tk.Canvas(root))
                m.set_params(node.get_params())
                self.assertEqual(m.get_params(), node.get_params())
                self.assertEqual(m.compute({}), {})
            finally:
                project_context.set_project_file_path(None)


if __name__ == "__main__":
    unittest.main()
