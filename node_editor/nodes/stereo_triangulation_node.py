import tkinter as tk

import cv2
import numpy as np

from node_editor import cam_params as cp
from node_editor.base_node import BaseNode
from node_editor.pin_types import PinSchema, PinDef, PinType
from node_editor.execution import ExecutionMode

def triangulate_views(cams: list, pts: np.ndarray):
    """N-view triangulation. cams: per camera (K, D, rvec, tvec); pts (C, N, 2)
    image points, NaN = not seen. Each point from every camera that sees it
    (at least 2): linear triangulation (DLT, Hartley & Zisserman 2004,
    sec. 12.2) of the undistorted normalised coordinates -- each view gives
    x P3 - P1 = 0 and y P3 - P2 = 0 with P = [R | t]; the 3D point is the
    smallest right singular vector. Returns xw (N, 3) (NaN when seen by fewer
    than 2 cameras), reproj (C, N, 2) and reproj_err = reproj - pts."""
    pts = np.asarray(pts, np.float64).reshape(len(cams), -1, 2)
    C, N = pts.shape[:2]
    A = np.zeros((N, 2 * C, 4))
    seen = np.all(np.isfinite(pts), axis=2)                       # (C, N)
    for c, (K, D, rv, tv) in enumerate(cams):
        R, _ = cv2.Rodrigues(np.asarray(rv, np.float64).reshape(3))
        P = np.hstack([R, np.asarray(tv, np.float64).reshape(3, 1)])
        ok = seen[c]
        if not ok.any():
            continue
        xy = cv2.undistortPointsIter(pts[c][ok].reshape(-1, 1, 2), np.asarray(K, np.float64), np.asarray(D, np.float64),
                                     None, None, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12)).reshape(-1, 2)
        A[ok, 2 * c] = xy[:, :1] * P[2] - P[0]
        A[ok, 2 * c + 1] = xy[:, 1:] * P[2] - P[1]
    _u, _s, vt = np.linalg.svd(A)
    X = vt[:, -1, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        xw = X[:, :3] / X[:, 3:]
    xw[seen.sum(axis=0) < 2] = np.nan
    reproj = np.full((C, N, 2), np.nan)
    ok = np.all(np.isfinite(xw), axis=1)
    for c, (K, D, rv, tv) in enumerate(cams):
        if ok.any():
            pr, _ = cv2.projectPoints(xw[ok], np.asarray(rv, np.float64), np.asarray(tv, np.float64),
                                      np.asarray(K, np.float64), np.asarray(D, np.float64))
            reproj[c, ok] = pr.reshape(-1, 2)
    return xw, reproj, reproj - pts


def triangulatePoints2(
        cmat1, dvec1, rvec1, tvec1, 
        cmat2, dvec2, rvec2, tvec2, 
        imgPoints1, imgPoints2):
    """
    This function triangulates points from given two sets of image 
    coordinates of N points, intrinsic and extrinsic parameters of 
    two cameras.   
    
    Parameters
    ----------
    cmat1 : numpy ndarray, a 3x3 np.float64 numpy matrix
    dvec1 : numpy ndarray, a 1D np.floatr64 numpy matrix
    rvec1 : numpy ndarray, 3-element np.float64 numpy matrix
    tvec1 : numpy ndarray, 3-element np.float64 numpy matrix
    cmat2 : numpy ndarray, a 3x3 np.float64 numpy matrix
    dvec2 : numpy ndarray, a 1D np.floatr64 numpy matrix
    rvec2 : numpy ndarray, 3-element np.float64 numpy matrix
    tvec2 : numpy ndarray, 3-element np.float64 numpy matrix
    imgPoints1 : numpy ndarray, Nx2 2D array of N points 
        image coordinates of N points in camera 1 (in original photo)
    imgPoints2 : numpy ndarray, Nx2 2D array of N points 
        image coordinates of N points in camera 2 (in original photo)

    Returns
    -------
    objPoints : numpy ndarray, Nx3 np.float64 numpy matrix
        object points triangulated, in world coordinate
    objPoints1 : numpy ndarray, Nx3 np.float64 numpy matrix
        object points triangulated, in camera-1 coordinate
    objPoints2 : numpy ndarray, Nx3 np.float64 numpy matrix
        object points triangulated, in camera-2 coordinate
    prjPoints1 : numpy ndarray, Nx2 np.float64 numpy matrix
        projected points in camera-1 image coordinate
    prjPoints2 : numpy ndarray, Nx2 np.float64 numpy matrix
        projected points in camera-2 image coordinate
    prjErrors1 : numpy ndarray, Nx2 np.float64 numpy matrix
        projected errors in camera-1 image coordinate
        i.e., prjPoints1 - imgPoints1
    prjErrors2 : numpy ndarray, Nx2 np.float64 numpy matrix
        projected errors in camera-2 image coordinate
        i.e., prjPoints2 - imgPoints2


    """
    # force reshape and type conversion 
    imgPoints1 = np.array(imgPoints1, dtype=np.float64).reshape(-1,2)
    imgPoints2 = np.array(imgPoints2, dtype=np.float64).reshape(-1,2)
    # initialization (to zero-size arrays)
    objPoints = np.zeros((0))
    prjPoints1 = np.zeros((0))
    prjPoints2 = np.zeros((0))
    prjErrors1 = np.zeros((0))
    prjErrors2 = np.zeros((0))
    # check 
    nPoints = imgPoints1.shape[0]
    if imgPoints2.shape[0] != nPoints:
        print("# Error: triangulatePoints2(): imgPoints1 and 2 have"
              " different number of points.")
        return objPoints, prjPoints1, prjPoints2, prjErrors1, prjErrors2 
    # memory allocation
    objPoints = np.ones((nPoints, 3), dtype=np.float64) * np.nan
#    prjPoints1 = np.ones((nPoints, 2), dtype=np.float64) * np.nan
#    prjPoints2 = np.ones((nPoints, 2), dtype=np.float64) * np.nan
#    prjErrors1 = np.ones((nPoints, 2), dtype=np.float64) * np.nan
#    prjErrors2 = np.ones((nPoints, 2), dtype=np.float64) * np.nan
    prjMat1 = np.zeros((3,4), dtype=np.float64)
    prjMat2 = np.zeros((3,4), dtype=np.float64)
    rctMat1 = np.zeros((3,3), dtype=np.float64)
    rctMat2 = np.zeros((3,3), dtype=np.float64)
    qMat = np.zeros((3,4), dtype=np.float64)
    undPoints1 = np.ones((nPoints, 2), dtype=np.float64) * np.nan
    undPoints2 = np.ones((nPoints, 2), dtype=np.float64) * np.nan
    # Calculate rmat, tvec from coord of left to right 
    r44L = np.eye(4, dtype=np.float64)
    r44R = np.eye(4, dtype=np.float64)
    r44L[0:3,0:3] = cv2.Rodrigues(rvec1)[0]
    r44L[0:3,3] = tvec1.flatten()
    r44R[0:3,0:3] = cv2.Rodrigues(rvec2)[0]
    r44R[0:3,3] = tvec2.flatten()
    r44 = np.matmul(r44R, np.linalg.inv(r44L))
    r33 = r44[0:3,0:3].copy()
    rvec = cv2.Rodrigues(r33)[0]
    tvec = r44[0:3,3].copy()
    # stereo rectify
    rctMat1, rctMat2, prjMat1, prjMat2, qMat, dum1, dum2 = \
        cv2.stereoRectify(cmat1, dvec1, cmat2, dvec2, (1000,1200), r33, tvec)
    # undistortion
    #    cv::undistortPoints(xLC2, uL, camMatrix1, distVect1, rcL, pmL);
    #    cv::undistortPoints(xRC2, uR, camMatrix2, distVect2, rcR, pmR);
    undPoints1 = cv2.undistortPoints(imgPoints1, cmat1, dvec1, undPoints1, 
                                    rctMat1, prjMat1).reshape(-1,2)
    undPoints2 = cv2.undistortPoints(imgPoints2, cmat2, dvec2, undPoints2, 
                                    rctMat2, prjMat2).reshape(-1,2)
    # triangulation 
    objPoints = cv2.triangulatePoints(prjMat1, prjMat2, undPoints1.transpose(), 
                                     undPoints2.transpose())
    # coordinate transformation to cam-1 coord.
    rctInv1 = np.eye(4, dtype=np.float64)
    rctInv1[0:3,0:3] = np.linalg.inv(rctMat1)
    objPoints = np.matmul(rctInv1, objPoints)
    # object points in cam1, cam2, world coordinate
    objPoints1 = objPoints.copy()
    objPoints2 = np.matmul(r44, objPoints1)
    objPoints = np.matmul(np.linalg.inv(r44L), objPoints).transpose()
    objPoints1 = objPoints1.transpose()
    objPoints2 = objPoints2.transpose()
    for iPt in range(objPoints.shape[0]):
        for ix in range(3):
            objPoints[iPt,ix] /= objPoints[iPt,3]
            objPoints1[iPt,ix] /= objPoints1[iPt,3]
            objPoints2[iPt,ix] /= objPoints2[iPt,3]
    objPoints = objPoints[:,0:3]
    objPoints1 = objPoints1[:,0:3]
    objPoints2 = objPoints2[:,0:3]
    # project points 
    prjPoints1 = cv2.projectPoints(objPoints, rvec1, tvec1, cmat1, dvec1)[0].reshape(-1,2)
    prjPoints2 = cv2.projectPoints(objPoints, rvec2, tvec2, cmat2, dvec2)[0].reshape(-1,2)
    # projection errors
    prjErrors1 = prjPoints1 - imgPoints1
    prjErrors2 = prjPoints2 - imgPoints2
    
    return objPoints, objPoints1, objPoints2, prjPoints1, prjPoints2, prjErrors1, prjErrors2


class StereoTriangulationNode(BaseNode):
    """
    Triangulates 3D world points from two calibrated camera views.

    Inputs:
      cmat1, dvec1, rvec1, tvec1, imgPoints1
      cmat2, dvec2, rvec2, tvec2, imgPoints2

    N cameras (several): connect 'cam_params' with C rows and 'img_pts'
    (C, N, 2) -- or (S, C, N, 2) for S photos -> xw (S, N, 3) --, NaN = not seen -- every point from all cameras that see it
    (triangulate_views); outputs 'reproj' / 'reproj_err' (C, N, 2).
    Two cameras the old way: cam_params rows 0 / 1 or the separate pins.
    'gridShape' [rows, cols] (e.g. from Surface Mesh Matcher): 'xwGrid' =
    xw as (S, rows, cols, 3) (S = 1 for one set of photos), the input of the
    Structural Mesh Viewer.

    Outputs:
      xw      : (N, 3) float64 world coordinates
      reproj1 : (N, 2) float64 reprojected points on camera 1
      reproj2 : (N, 2) float64 reprojected points on camera 2
    """

    EXECUTION_MODE = ExecutionMode.SYNC
    NODE_TYPE = "stereo_triangulation"
    INPUT_PIN_ALIASES = {'imgPoints1': 'img_pts1', 'imgPoints2': 'img_pts2'}          # former pin names (CONVENTIONS.md)
    DISPLAY_NAME = "Triangulation"
    SEARCH_KEYWORDS = ("stereo", "triangulation", "multi-view", "3D points", "DLT")
    CATEGORY = "process"
    NODE_WIDTH = 250
    NODE_HEIGHT = 120

    def get_pin_schema(self) -> PinSchema:
        return PinSchema(
            inputs=[
                PinDef("cam_params", PinType.ARRAY, "camParams", optional=True),
                PinDef("img_pts", PinType.ARRAY, "imgPts", optional=True),
                PinDef("cmat1", PinType.ARRAY, "cmat1", optional=True),
                PinDef("dvec1", PinType.ARRAY, "dvec1", optional=True),
                PinDef("rvec1", PinType.ARRAY, "rvec1", optional=True),
                PinDef("tvec1", PinType.ARRAY, "tvec1", optional=True),
                PinDef("img_pts1", PinType.ARRAY, "imgPts1"),
                PinDef("cmat2", PinType.ARRAY, "cmat2", optional=True),
                PinDef("dvec2", PinType.ARRAY, "dvec2", optional=True),
                PinDef("rvec2", PinType.ARRAY, "rvec2", optional=True),
                PinDef("tvec2", PinType.ARRAY, "tvec2", optional=True),
                PinDef("img_pts2", PinType.ARRAY, "imgPts2"),
                PinDef("grid_shape", PinType.ARRAY, "gridShape", optional=True),   # [rows, cols] -> xw_grid
            ],
            outputs=[
                PinDef("xw", PinType.ARRAY, "xw", shape=(-1, 3), dtype="float64"),
                PinDef("reproj1", PinType.ARRAY, "reproj1", shape=(-1, 2), dtype="float64"),
                PinDef("reproj2", PinType.ARRAY, "reproj2", shape=(-1, 2), dtype="float64"),
                PinDef("reprojerr1", PinType.ARRAY, "err1", shape=(-1, 2), dtype="float64"),
                PinDef("reprojerr2", PinType.ARRAY, "err2", shape=(-1, 2), dtype="float64"),
                PinDef("reproj", PinType.ARRAY, "reproj"),           # (C, N, 2), N-camera mode
                PinDef("reproj_err", PinType.ARRAY, "reprojErr"),    # (C, N, 2)
                PinDef("xw_grid", PinType.ARRAY, "xwGrid"),          # (S, rows, cols, 3) with gridShape
            ],
        )

    def build_body(self) -> None:
        x, y, w, h = self.x, self.y, self.width, self.height

        self._body_rect = self.canvas.create_rectangle(
            x, y, x + w, y + h,
            fill="#f4efff", outline="#7d64b8", width=2,
            tags=(self.node_id, "node_body"),
        )
        self._title_item = self.canvas.create_text(
            x + w / 2, y + 13,
            text=self.DISPLAY_NAME,
            font=("Arial", 9, "bold"), fill="#5d478f",
            tags=(self.node_id,),
        )
        hint = tk.Label(
            self.canvas,
#            text="Inputs: cmat/dvec/rvec/tvec/imgPoints x2",
            text="(no hint)",
            font=("Arial", 7), bg="#f4efff", fg="#66508f",
        )
        self.canvas.create_window(
            x + w / 2, y + 38, window=hint,
            tags=(self.node_id,),
        )

        self._status_var = tk.StringVar(value="waiting for inputs")
        status_lbl = tk.Label(
            self.canvas,
            textvariable=self._status_var,
            font=("Arial", 8), bg="#f4efff", fg="#4f7f4f",
        )
        self.canvas.create_window(
            x + w / 2, y + h - 14, window=status_lbl,
            tags=(self.node_id,),
        )

        self._canvas_items += [self._body_rect, self._title_item]

    @staticmethod
    def _coerce_matrix3x3(value) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.size < 9:
            raise ValueError("camera matrix needs at least 9 values")
        return arr.reshape(-1)[:9].reshape(3, 3)

    @staticmethod
    def _coerce_dvec(value) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            raise ValueError("distortion vector is empty")
        return arr

    @staticmethod
    def _coerce_rvec_and_R(value) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size >= 9:
            R = arr[:9].reshape(3, 3)
            rvec, _ = cv2.Rodrigues(R)
            return rvec.reshape(3, 1), R
        if arr.size >= 3:
            rvec = arr[:3].reshape(3, 1)
            R, _ = cv2.Rodrigues(rvec)
            return rvec, R
        raise ValueError("rvec needs 3 values (or 9 for rotation matrix)")

    @staticmethod
    def _coerce_tvec(value) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size < 3:
            raise ValueError("tvec needs at least 3 values")
        return arr[:3].reshape(3, 1)

    @staticmethod
    def _coerce_points2(value) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.size < 2:
            raise ValueError("image points need at least one (x, y) pair")

        if arr.ndim == 1:
            if arr.size % 2 != 0:
                raise ValueError("image points must have even number of values")
            pts = arr.reshape(-1, 2)
        elif arr.ndim == 2:
            if arr.shape[1] == 2:
                pts = arr
            elif arr.shape[0] == 2:
                pts = arr.T
            else:
                flat = arr.reshape(-1)
                if flat.size % 2 != 0:
                    raise ValueError("image points must reshape to Nx2")
                pts = flat.reshape(-1, 2)
        else:
            flat = arr.reshape(-1)
            if flat.size % 2 != 0:
                raise ValueError("image points must reshape to Nx2")
            pts = flat.reshape(-1, 2)

        return np.asarray(pts, dtype=np.float64)

    def compute(self, inputs: dict) -> dict:
        if inputs.get("img_pts") is not None and inputs.get("cam_params") is not None:
            return self._compute_views(inputs)
        # cam_params rows 0 / 1 = cameras 1 / 2 (separate pins win; CONVENTIONS.md)
        inputs = cp.fill_inputs(cp.fill_inputs(inputs, 0, "1"), 1, "2")
        required = [
            "cmat1", "dvec1", "rvec1", "tvec1", "img_pts1",
            "cmat2", "dvec2", "rvec2", "tvec2", "img_pts2",
        ]
        missing = [k for k in required if inputs.get(k) is None]
        if missing:
            self._status_var.set(f"missing: {', '.join(missing[:3])}{'...' if len(missing) > 3 else ''}")
            self.set_status("missing", "#cc6666")
            return {}

        try:
            cmat1 = self._coerce_matrix3x3(inputs["cmat1"])
            dvec1 = self._coerce_dvec(inputs["dvec1"])
            rvec1, R1 = self._coerce_rvec_and_R(inputs["rvec1"])
            tvec1 = self._coerce_tvec(inputs["tvec1"])
            pts1 = self._coerce_points2(inputs["img_pts1"])

            cmat2 = self._coerce_matrix3x3(inputs["cmat2"])
            dvec2 = self._coerce_dvec(inputs["dvec2"])
            rvec2, R2 = self._coerce_rvec_and_R(inputs["rvec2"])
            tvec2 = self._coerce_tvec(inputs["tvec2"])
            pts2 = self._coerce_points2(inputs["img_pts2"])

            n = min(len(pts1), len(pts2))
            if n <= 0:
                raise ValueError("no point pairs available")
            pts1 = pts1[:n]
            pts2 = pts2[:n]

            xw, _, _, reproj1, reproj2, reprojerr1, reprojerr2 = \
                triangulatePoints2(
                    cmat1, dvec1, rvec1, tvec1,
                    cmat2, dvec2, rvec2, tvec2,
                    pts1, pts2,
                )

            valid = np.all(np.isfinite(xw), axis=1)

            self._status_var.set(f"ok: pairs={n} valid={int(np.count_nonzero(valid))}")
            self.set_status("ok", "#55aa55")
            return {
                "xw": xw,
                "reproj1": reproj1,
                "reproj2": reproj2,
                "reprojerr1": reprojerr1,
                "reprojerr2": reprojerr2,
            }

        except Exception as e:
            self._status_var.set(f"error: {e}")
            self.set_status("error", "#cc0000")
            return {}

    def _compute_views(self, inputs: dict) -> dict:
        """N cameras: cam_params (C rows) + img_pts (C, N, 2), NaN = not seen."""
        try:
            rows = cp.split(inputs["cam_params"])
            pts = np.asarray(inputs["img_pts"], np.float64)
            series = pts.ndim == 4                      # (S, C, N, 2): a time series of photos
            if series and pts.shape[1] == len(rows) and pts.shape[3] == 2:
                pts_s = pts
                pts = pts[0]
            if pts.ndim != 3 or pts.shape[2] != 2 or pts.shape[0] != len(rows):
                raise ValueError(f"img_pts must be (C, N, 2) with C = {len(rows)} cameras (rows of cam_params); "
                                 f"got {pts.shape}")
            cams = []
            for k, r in enumerate(rows):
                cam = None if r is None else cp.unpack(r)
                if cam is None or cam["rvec"] is None or cam["tvec"] is None:
                    raise ValueError(f"camera {k + 1} has no parameters / no pose in cam_params")
                cams.append((cam["K"], cam["D"], cam["rvec"], cam["tvec"]))
            if series:
                res = [triangulate_views(cams, p) for p in pts_s]
                xw = np.array([r[0] for r in res])            # (S, N, 3)
                reproj = np.array([r[1] for r in res])        # (S, C, N, 2)
                err = np.array([r[2] for r in res])
            else:
                xw, reproj, err = triangulate_views(cams, pts)
        except Exception as e:
            self._status_var.set(f"error: {e}")
            self.set_status("error", "#cc0000")
            return {}
        n_ok = int(np.count_nonzero(np.all(np.isfinite(xw), axis=-1)))
        self._status_var.set(f"ok: {len(cams)} cameras, " + (f"{len(xw)} photos x " if xw.ndim == 3 else "")
                             + f"points={xw.shape[-2]} triangulated={n_ok}")
        self.set_status("ok", "#55aa55")
        out = {"xw": xw, "reproj": reproj, "reproj_err": err}
        shape = inputs.get("grid_shape")
        if shape is not None:
            # a regular mesh (e.g. Surface Mesh Matcher): xw (N, 3) or (S, N, 3) -> (S, rows, cols, 3),
            # the shape the Structural Mesh Viewer takes (nt, mp, nq, 3)
            try:
                r, c = (int(round(float(v))) for v in np.asarray(shape, float).ravel()[:2])
                xs = xw[None] if xw.ndim == 2 else xw
                out["xw_grid"] = xs.reshape(xs.shape[0], r, c, 3)
            except Exception as e:                       # noqa: BLE001
                self._status_var.set(f"gridShape: {e}")
        if len(cams) >= 2 and xw.ndim == 2:
            out.update(reproj1=reproj[0], reproj2=reproj[1], reprojerr1=err[0], reprojerr2=err[1])
        return out
