"""track_split: pieces tracked in processes give the same result as one run, also after a cancel."""
import os
import sys
import tempfile
import threading
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from node_editor import mesh_tracking_engine as mt            # noqa: E402
from node_editor import track_split as ts                     # noqa: E402


class TestTrackSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(1)
        base = cv2.GaussianBlur(rng.integers(0, 255, (500, 600), np.uint8), (0, 0), 2.0)
        base = cv2.normalize(base, None, 0, 255, cv2.NORM_MINMAX)
        cls.files, cls.shift = [], []
        for i in range(13):
            d = (18.0 * np.sin(i / 2.0), 3.0 * np.cos(i / 3.0) - 3.0)
            im = cv2.warpAffine(base, np.array([[1, 0, d[0]], [0, 1, d[1]]], float), (600, 500), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REFLECT)
            f = os.path.join(cls.tmp.name, f"p{i:03d}.png")
            cv2.imwrite(f, im)
            cls.files.append(f)
            cls.shift.append(d)
        gx, gy = np.meshgrid(np.arange(150, 451, 60.0), np.arange(150, 351, 50.0))
        cls.p0 = np.stack([gx.ravel(), gy.ravel()], 1)
        cls.nb = mt.mesh_neighbors([len(cls.p0)], [gx.shape])
        cls.s = mt.TrackSettings(first_search=48)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def jobs(self):
        return [{"files": self.files, "frames": list(range(13)), "p0": self.p0, "ref_file": self.files[0]}, None]

    def test_same_as_one_run_and_resume(self):
        whole = mt.track_camera(self.files, list(range(13)), self.p0, self.files[0], self.s, self.nb)
        parts = os.path.join(self.tmp.name, "r.npz.parts")
        cancel = threading.Event()
        with self.assertRaises(InterruptedError):
            ts.track_split(self.jobs(), self.s, self.nb, 1, parts, piece=4, cancel=cancel,
                           progress=lambda c, d, n: cancel.set())
        self.assertTrue(any(f.endswith(".npz") for f in os.listdir(parts)))
        seen = []
        res, notes = ts.track_split(self.jobs(), self.s, self.nb, 2, parts, piece=4,
                                    progress=lambda c, d, n: seen.append(d))
        self.assertIsNone(res[1])
        self.assertEqual(seen[-1], 13)
        self.assertLess(np.nanmax(np.abs(res[0]["pts"] - whole["pts"])), 0.05)
        want = self.p0[None] + np.array(self.shift)[:, None]
        self.assertLess(np.nanmax(np.abs(res[0]["pts"] - want)), 0.15)
        self.assertIn("0 differ", notes[0])
        ts.clear_parts(parts)
        self.assertFalse(os.path.exists(parts))

    def test_key_frames_refused_and_cut(self):
        s = mt.TrackSettings(key_cc=0.8)
        with self.assertRaises(ValueError):
            ts.track_split(self.jobs(), s, self.nb, 2, os.path.join(self.tmp.name, "x.parts"))
        c = ts.cut(1563, 60)
        self.assertEqual((c[0][0], c[-1][1]), (0, 1563))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(c, c[1:])))


if __name__ == "__main__":
    unittest.main()
